from __future__ import annotations

import argparse
import math
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.cluster import HDBSCAN
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score
from umap import UMAP

from common import (
    ProgressBar,
    add_token_usage,
    compact_ws,
    empty_token_usage,
    ensure_dir,
    load_config,
    now_iso,
    read_jsonl,
    rel_to_code,
    stable_id,
    write_json,
    write_jsonl,
)
from embedding_client import embed_texts
from schemas import make_evidence_group, make_evidence_group_review_event, make_semantic_neighbor_record


def score_round(value: float) -> float:
    return round(max(0.0, min(float(value or 0.0), 1.0)), 4)


def optional_round(value: float | None, digits: int = 4) -> float | None:
    if value is None:
        return None
    return round(float(value), digits)


def numeric_stats(values: list[float], digits: int = 4) -> dict[str, float | None]:
    if not values:
        return {"min": None, "p25": None, "median": None, "p75": None, "p90": None, "max": None, "avg": None}
    array = np.asarray(values, dtype=np.float32)
    return {
        "min": optional_round(float(np.min(array)), digits),
        "p25": optional_round(float(np.percentile(array, 25)), digits),
        "median": optional_round(float(np.percentile(array, 50)), digits),
        "p75": optional_round(float(np.percentile(array, 75)), digits),
        "p90": optional_round(float(np.percentile(array, 90)), digits),
        "max": optional_round(float(np.max(array)), digits),
        "avg": optional_round(float(np.mean(array)), digits),
    }


def clamp(min_value: int, value: int, max_value: int) -> int:
    return max(min_value, min(int(value), max_value))


def pair_key(left_unit_id: str, right_unit_id: str) -> tuple[str, str]:
    return tuple(sorted((left_unit_id, right_unit_id)))


def normalize_embedding_matrix(vectors: list[list[float]]) -> np.ndarray:
    if not vectors:
        return np.zeros((0, 0), dtype=np.float32)
    matrix = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0.0] = 1.0
    return matrix / norms


def top_embedding_neighbors(
    unit_index: int,
    matrix: np.ndarray,
    top_k: int,
) -> list[tuple[int, float]]:
    if top_k <= 0 or matrix.size == 0:
        return []
    scores = matrix @ matrix[unit_index]
    scores = scores.astype(np.float32, copy=True)
    scores[unit_index] = -1.0
    positive_indexes = np.where(scores > 0.0)[0]
    if positive_indexes.size == 0:
        return []
    if positive_indexes.size <= top_k:
        ranked_indexes = positive_indexes[np.argsort(scores[positive_indexes])[::-1]]
    else:
        partial_indexes = np.argpartition(scores, -top_k)[-top_k:]
        partial_indexes = partial_indexes[scores[partial_indexes] > 0.0]
        ranked_indexes = partial_indexes[np.argsort(scores[partial_indexes])[::-1]]
    return [
        (int(candidate_index), score_round(float(scores[candidate_index])))
        for candidate_index in ranked_indexes
        if int(candidate_index) != unit_index and float(scores[candidate_index]) > 0.0
    ]


def resolved_probe_k(total_units: int, stage_config: dict[str, Any]) -> int:
    if total_units <= 1:
        return 1
    scaled = round(float(stage_config["probe_k_scale"]) * math.log2(max(total_units, 2)))
    return clamp(int(stage_config["probe_k_min"]), scaled, int(stage_config["probe_k_max"]))


def resolved_intent_probe_k(probe_k: int, stage_config: dict[str, Any]) -> int:
    scaled = round(float(probe_k) * float(stage_config["intent_probe_ratio"]))
    return max(int(stage_config["intent_probe_k_min"]), scaled)


def select_input_units(
    config: dict[str, Any],
    limit: int | None,
    instance_id: str | None,
    unit_id: str | None,
) -> tuple[list[dict[str, Any]], list[str]]:
    paths = config["_output_paths"]
    bug_instances = read_jsonl(paths["bug_instances"])
    if instance_id:
        bug_instances = [item for item in bug_instances if item.get("instance_id") == instance_id]
    if limit is not None:
        bug_instances = bug_instances[:limit]
    selected_instance_ids = [
        str(item.get("instance_id") or "")
        for item in bug_instances
        if str(item.get("instance_id") or "")
    ]
    selected_instance_id_set = set(selected_instance_ids)
    units = [
        item
        for item in read_jsonl(paths["summary_units"])
        if str(item.get("source_instance_id") or "") in selected_instance_id_set
    ]
    if unit_id:
        units = [item for item in units if item.get("unit_id") == unit_id]
    units.sort(
        key=lambda item: (
            str(item.get("source_instance_id") or ""),
            str(item.get("file_path") or ""),
            str(item.get("focus_method_signature") or ""),
            str(item.get("unit_id") or ""),
        )
    )
    return units, selected_instance_ids


def append_review(
    review_events: list[dict[str, Any]],
    unit: dict[str, Any],
    reason: str,
    message: str,
    metadata: dict[str, Any] | None = None,
) -> None:
    review_events.append(
        make_evidence_group_review_event(
            {
                "unit_id": unit.get("unit_id"),
                "instance_id": unit.get("source_instance_id"),
                "dataset": unit.get("dataset"),
                "project_id": unit.get("project_id"),
                "file_path": unit.get("file_path"),
                "reason": reason,
                "message": message,
                "metadata": metadata or {},
            }
        )
    )


def summary_text(unit: dict[str, Any], field_name: str) -> str:
    return compact_ws(str(unit.get(field_name) or ""))


def choose_representative_unit(
    member_unit_ids: list[str],
    adjacency: dict[str, dict[str, float]],
) -> str:
    if len(member_unit_ids) == 1:
        return member_unit_ids[0]
    scored = []
    for unit_id in member_unit_ids:
        neighbors = adjacency.get(unit_id) or {}
        internal_scores = [float(score) for neighbor_id, score in neighbors.items() if neighbor_id in set(member_unit_ids)]
        average = (sum(internal_scores) / len(internal_scores)) if internal_scores else 0.0
        scored.append((average, unit_id))
    scored.sort(key=lambda item: (-item[0], item[1]))
    return scored[0][1]


def connected_components(unit_ids: list[str], adjacency: dict[str, dict[str, float]]) -> list[list[str]]:
    remaining = set(unit_ids)
    components: list[list[str]] = []
    while remaining:
        start = min(remaining)
        queue = [start]
        remaining.remove(start)
        component: list[str] = []
        while queue:
            current = queue.pop()
            component.append(current)
            for neighbor_id in sorted(adjacency.get(current) or {}):
                if neighbor_id not in remaining:
                    continue
                remaining.remove(neighbor_id)
                queue.append(neighbor_id)
        components.append(sorted(component))
    components.sort(key=lambda item: (len(item), item), reverse=True)
    return components


def project_axis_1d(matrix: np.ndarray) -> np.ndarray:
    if matrix.size == 0:
        return np.zeros((0,), dtype=np.float32)
    if matrix.shape[0] == 1:
        return np.zeros((1,), dtype=np.float32)
    centered = matrix - matrix.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    axis = centered @ vt[0]
    axis = axis.astype(np.float32)
    max_abs = float(np.max(np.abs(axis))) if axis.size else 0.0
    if max_abs <= 1e-8:
        return np.zeros_like(axis, dtype=np.float32)
    return axis / max_abs


def final_similarity_score(
    *,
    mechanism_similarity: float,
    intent_similarity: float,
    applicability_similarity: float,
    stage_config: dict[str, Any],
) -> float:
    score_mode = str(stage_config.get("final_score_mode") or "weighted").strip().lower()
    mechanism_weight, intent_weight, applicability_weight = normalized_stage_weights(stage_config)
    if score_mode == "mean":
        return score_round((mechanism_similarity + intent_similarity + applicability_similarity) / 3.0)
    return score_round(
        mechanism_weight * mechanism_similarity
        + intent_weight * intent_similarity
        + applicability_weight * applicability_similarity
    )


def normalized_stage_weights(stage_config: dict[str, Any]) -> tuple[float, float, float]:
    weights = np.array(
        [
            float(stage_config.get("mechanism_weight") or 0.0),
            float(stage_config.get("intent_weight") or 0.0),
            float(stage_config.get("applicability_weight") or 0.0),
        ],
        dtype=np.float32,
    )
    total = float(weights.sum())
    if total <= 1e-8:
        return (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)
    normalized = weights / total
    return (float(normalized[0]), float(normalized[1]), float(normalized[2]))


def build_fused_embedding_matrix(
    mechanism_matrix: np.ndarray,
    intent_matrix: np.ndarray,
    applicability_matrix: np.ndarray,
    stage_config: dict[str, Any],
) -> np.ndarray:
    if mechanism_matrix.size == 0:
        return np.zeros((0, 0), dtype=np.float32)
    mechanism_weight, intent_weight, applicability_weight = normalized_stage_weights(stage_config)
    blocks = [
        mechanism_matrix * np.float32(math.sqrt(max(mechanism_weight, 0.0))),
        intent_matrix * np.float32(math.sqrt(max(intent_weight, 0.0))),
        applicability_matrix * np.float32(math.sqrt(max(applicability_weight, 0.0))),
    ]
    return np.concatenate(blocks, axis=1).astype(np.float32)


def build_weighted_similarity_matrix(
    mechanism_matrix: np.ndarray,
    intent_matrix: np.ndarray,
    applicability_matrix: np.ndarray,
    stage_config: dict[str, Any],
) -> np.ndarray:
    if mechanism_matrix.size == 0:
        return np.zeros((0, 0), dtype=np.float32)
    mechanism_weight, intent_weight, applicability_weight = normalized_stage_weights(stage_config)
    similarity = (
        mechanism_weight * (mechanism_matrix @ mechanism_matrix.T)
        + intent_weight * (intent_matrix @ intent_matrix.T)
        + applicability_weight * (applicability_matrix @ applicability_matrix.T)
    ).astype(np.float32)
    np.fill_diagonal(similarity, 1.0)
    return np.clip(similarity, -1.0, 1.0).astype(np.float32)


def apply_similarity_penalty(
    weighted_similarity_matrix: np.ndarray,
    stage_config: dict[str, Any],
) -> np.ndarray:
    if weighted_similarity_matrix.size == 0:
        return np.zeros((0, 0), dtype=np.float32)
    penalty_power = float(stage_config.get("similarity_penalty_power") or 1.0)
    if penalty_power <= 1.0:
        penalized = weighted_similarity_matrix.astype(np.float32, copy=True)
    else:
        penalized = np.where(
            weighted_similarity_matrix > 0.0,
            np.power(weighted_similarity_matrix, np.float32(penalty_power)),
            weighted_similarity_matrix,
        ).astype(np.float32)
    np.fill_diagonal(penalized, 1.0)
    return np.clip(penalized, -1.0, 1.0).astype(np.float32)


def build_weighted_distance_matrix(weighted_similarity_matrix: np.ndarray) -> np.ndarray:
    if weighted_similarity_matrix.size == 0:
        return np.zeros((0, 0), dtype=np.float32)
    distance = (1.0 - weighted_similarity_matrix).astype(np.float32)
    distance = np.maximum(distance, 0.0).astype(np.float32)
    np.fill_diagonal(distance, 0.0)
    return distance


def build_retained_neighbor_distance_matrix(
    weighted_distance_matrix: np.ndarray,
    active_unit_ids: list[str],
    retained_neighbors_by_unit_id: dict[str, list[dict[str, Any]]],
    stage_config: dict[str, Any],
) -> tuple[np.ndarray, dict[str, Any]]:
    sample_count = int(weighted_distance_matrix.shape[0])
    sparse_graph_enabled = bool(stage_config.get("sparse_graph_enabled", True))
    symmetrization = str(stage_config.get("sparse_graph_symmetrization") or "union").strip().lower()
    if symmetrization not in {"union", "mutual"}:
        symmetrization = "union"
    configured_missing_edge_distance = stage_config.get("sparse_graph_missing_edge_distance")
    missing_edge_distance = 1.0 if configured_missing_edge_distance is None else float(configured_missing_edge_distance)

    if sample_count == 0:
        return np.zeros((0, 0), dtype=np.float32), {
            "enabled": sparse_graph_enabled,
            "source": "empty",
            "symmetrization": symmetrization,
            "missing_edge_distance": missing_edge_distance,
            "directed_edge_count": 0,
            "undirected_edge_count": 0,
            "isolated_unit_count": 0,
        }

    if not sparse_graph_enabled:
        return weighted_distance_matrix.astype(np.float32), {
            "enabled": False,
            "source": "dense_weighted_distance",
            "symmetrization": symmetrization,
            "missing_edge_distance": missing_edge_distance,
            "directed_edge_count": 0,
            "undirected_edge_count": 0,
            "isolated_unit_count": 0,
        }

    unit_index_by_unit_id = {
        unit_id_value: index
        for index, unit_id_value in enumerate(active_unit_ids)
    }
    directed_edges: dict[tuple[int, int], float] = {}
    for unit_id_value, neighbors in retained_neighbors_by_unit_id.items():
        source_index = unit_index_by_unit_id.get(unit_id_value)
        if source_index is None:
            continue
        for neighbor in neighbors:
            neighbor_unit_id = str(neighbor.get("neighbor_unit_id") or "")
            target_index = unit_index_by_unit_id.get(neighbor_unit_id)
            if target_index is None or target_index == source_index:
                continue
            directed_edges[(source_index, target_index)] = float(weighted_distance_matrix[source_index, target_index])

    sparse_distance_matrix = np.full(
        (sample_count, sample_count),
        np.float32(missing_edge_distance),
        dtype=np.float32,
    )
    np.fill_diagonal(sparse_distance_matrix, 0.0)

    touched_indexes: set[int] = set()
    undirected_edge_count = 0
    seen_pairs: set[tuple[int, int]] = set()
    for (source_index, target_index), distance in directed_edges.items():
        pair = (source_index, target_index) if source_index < target_index else (target_index, source_index)
        if pair in seen_pairs:
            continue
        reverse_distance = directed_edges.get((target_index, source_index))
        if symmetrization == "mutual" and reverse_distance is None:
            continue
        edge_distance = min(distance, reverse_distance) if reverse_distance is not None else distance
        sparse_distance_matrix[pair[0], pair[1]] = np.float32(edge_distance)
        sparse_distance_matrix[pair[1], pair[0]] = np.float32(edge_distance)
        touched_indexes.update(pair)
        undirected_edge_count += 1
        seen_pairs.add(pair)

    if undirected_edge_count == 0:
        return weighted_distance_matrix.astype(np.float32), {
            "enabled": True,
            "source": "dense_weighted_distance_fallback",
            "symmetrization": symmetrization,
            "missing_edge_distance": missing_edge_distance,
            "directed_edge_count": len(directed_edges),
            "undirected_edge_count": 0,
            "isolated_unit_count": sample_count,
            "fallback_reason": "no_sparse_edges",
        }

    isolated_unit_count = sample_count - len(touched_indexes)
    return sparse_distance_matrix, {
        "enabled": True,
        "source": "retained_neighbor_sparse_graph",
        "symmetrization": symmetrization,
        "missing_edge_distance": missing_edge_distance,
        "directed_edge_count": len(directed_edges),
        "undirected_edge_count": undirected_edge_count,
        "isolated_unit_count": isolated_unit_count,
    }


def normalize_rows(matrix: np.ndarray) -> np.ndarray:
    if matrix.size == 0:
        return np.zeros_like(matrix, dtype=np.float32)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True).astype(np.float32)
    safe_norms = np.where(norms > 1e-8, norms, 1.0).astype(np.float32)
    normalized = (matrix / safe_norms).astype(np.float32)
    zero_rows = (norms[:, 0] <= 1e-8)
    if np.any(zero_rows):
        normalized[zero_rows] = 0.0
    return normalized


def build_clustering_feature_matrix(fused_matrix: np.ndarray) -> np.ndarray:
    if fused_matrix.size == 0:
        return np.zeros((0, 0), dtype=np.float32)
    return normalize_rows(fused_matrix)


def build_umap_embedding(
    distance_matrix: np.ndarray,
    stage_config: dict[str, Any],
) -> tuple[np.ndarray, dict[str, Any]]:
    sample_count = int(distance_matrix.shape[0])
    if sample_count == 0:
        return np.zeros((0, 0), dtype=np.float32), {
            "enabled": bool(stage_config.get("umap_enabled", True)),
            "n_components": 0,
            "n_neighbors": 0,
            "min_dist": float(stage_config.get("umap_min_dist") or 0.0),
            "random_state": int(stage_config.get("umap_random_state") or 42),
        }
    if sample_count == 1:
        return np.zeros((1, 1), dtype=np.float32), {
            "enabled": bool(stage_config.get("umap_enabled", True)),
            "n_components": 1,
            "n_neighbors": 1,
            "min_dist": float(stage_config.get("umap_min_dist") or 0.0),
            "random_state": int(stage_config.get("umap_random_state") or 42),
        }

    enabled = bool(stage_config.get("umap_enabled", True))
    if not enabled:
        return np.zeros((sample_count, 0), dtype=np.float32), {
            "enabled": False,
            "n_components": 0,
            "n_neighbors": 0,
            "min_dist": float(stage_config.get("umap_min_dist") or 0.0),
            "random_state": int(stage_config.get("umap_random_state") or 42),
        }

    max_components = max(2, min(sample_count - 1, 64))
    n_components = clamp(2, int(stage_config.get("umap_n_components") or 10), max_components)
    n_neighbors = clamp(2, int(stage_config.get("umap_n_neighbors") or 30), sample_count - 1)
    min_dist = float(stage_config.get("umap_min_dist") or 0.0)
    random_state = int(stage_config.get("umap_random_state") or 42)
    n_epochs = int(stage_config.get("umap_n_epochs") or 200)
    init = str(stage_config.get("umap_init") or "random")
    requested_verbose = bool(stage_config.get("umap_verbose", False))
    verbose = requested_verbose
    reducer_kwargs = {
        "n_components": n_components,
        "n_neighbors": n_neighbors,
        "min_dist": min_dist,
        "metric": "precomputed",
        "random_state": random_state,
        "n_epochs": n_epochs,
        "init": init,
        "low_memory": True,
        "n_jobs": 1,
    }
    if requested_verbose:
        reducer_kwargs["verbose"] = True
    try:
        reducer = UMAP(**reducer_kwargs)
    except TypeError:
        verbose = False
        reducer_kwargs.pop("verbose", None)
        reducer = UMAP(**reducer_kwargs)
    embedding = reducer.fit_transform(distance_matrix).astype(np.float32)
    return embedding, {
        "enabled": True,
        "n_components": n_components,
        "n_neighbors": n_neighbors,
        "min_dist": min_dist,
        "random_state": random_state,
        "n_epochs": n_epochs,
        "init": init,
        "verbose": verbose,
        "requested_verbose": requested_verbose,
    }


def run_hdbscan_clustering(
    feature_matrix: np.ndarray,
    stage_config: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    sample_count = int(feature_matrix.shape[0])
    cluster_selection_method = str(stage_config.get("hdbscan_cluster_selection_method") or "leaf")
    requested_cluster_selection_epsilon = float(stage_config.get("hdbscan_cluster_selection_epsilon") or 0.0)
    effective_cluster_selection_epsilon = requested_cluster_selection_epsilon
    # scikit-learn documents that cluster_selection_epsilon has no effect in leaf mode.
    # For 1.8.0 we have observed crashes in the leaf+epsilon path, so normalize it away.
    if cluster_selection_method == "leaf":
        effective_cluster_selection_epsilon = 0.0

    if sample_count == 0:
        return (
            np.zeros((0,), dtype=np.int32),
            np.zeros((0,), dtype=np.float32),
            {
                "algorithm": "hdbscan",
                "cluster_selection_method": cluster_selection_method,
                "min_cluster_size": 0,
                "min_samples": 0,
                "cluster_selection_epsilon": effective_cluster_selection_epsilon,
                "requested_cluster_selection_epsilon": requested_cluster_selection_epsilon,
                "allow_single_cluster": bool(stage_config.get("hdbscan_allow_single_cluster", False)),
                "cluster_count": 0,
                "noise_count": 0,
            },
        )
    if sample_count == 1:
        return (
            np.array([-1], dtype=np.int32),
            np.array([0.0], dtype=np.float32),
            {
                "algorithm": "hdbscan",
                "cluster_selection_method": cluster_selection_method,
                "min_cluster_size": 2,
                "min_samples": 2,
                "cluster_selection_epsilon": effective_cluster_selection_epsilon,
                "requested_cluster_selection_epsilon": requested_cluster_selection_epsilon,
                "allow_single_cluster": bool(stage_config.get("hdbscan_allow_single_cluster", False)),
                "cluster_count": 0,
                "noise_count": 1,
            },
        )

    min_cluster_size = clamp(2, int(stage_config.get("hdbscan_min_cluster_size") or 2), sample_count)
    configured_min_samples = stage_config.get("hdbscan_min_samples")
    if configured_min_samples is None:
        min_samples = min_cluster_size
    else:
        min_samples = clamp(1, int(configured_min_samples), sample_count)

    clusterer = HDBSCAN(
        min_cluster_size=min_cluster_size,
        min_samples=min_samples,
        cluster_selection_epsilon=effective_cluster_selection_epsilon,
        metric="euclidean",
        cluster_selection_method=cluster_selection_method,
        allow_single_cluster=bool(stage_config.get("hdbscan_allow_single_cluster", False)),
        alpha=float(stage_config.get("hdbscan_alpha") or 1.0),
        algorithm="auto",
        n_jobs=int(stage_config.get("hdbscan_n_jobs") or 1),
        copy=True,
    )
    labels = clusterer.fit_predict(feature_matrix).astype(np.int32, copy=False)
    probabilities = np.asarray(clusterer.probabilities_, dtype=np.float32)
    valid_labels = sorted({int(label) for label in labels.tolist() if int(label) >= 0})
    noise_count = int(np.sum(labels < 0))
    return (
        labels,
        probabilities,
        {
            "algorithm": "hdbscan",
            "cluster_selection_method": cluster_selection_method,
            "min_cluster_size": min_cluster_size,
            "min_samples": min_samples,
            "cluster_selection_epsilon": effective_cluster_selection_epsilon,
            "requested_cluster_selection_epsilon": requested_cluster_selection_epsilon,
            "allow_single_cluster": bool(stage_config.get("hdbscan_allow_single_cluster", False)),
            "cluster_count": len(valid_labels),
            "noise_count": noise_count,
        },
    )


def summarize_clustering_quality(
    *,
    fused_matrix: np.ndarray,
    clustering_feature_matrix: np.ndarray,
    labels: np.ndarray,
    label_probabilities: np.ndarray,
    group_sizes: list[int],
    active_unit_count: int,
) -> dict[str, Any]:
    if active_unit_count <= 0:
        return {
            "noise_ratio": None,
            "clustered_unit_ratio": None,
            "singleton_group_ratio": None,
            "largest_group_unit_ratio": None,
            "top_5_group_coverage_ratio": None,
            "top_10_group_coverage_ratio": None,
            "cluster_member_probability_stats": numeric_stats([]),
            "clustered_sample_count": 0,
            "cluster_count_for_metrics": 0,
            "silhouette_score_cosine": None,
            "silhouette_score_clustering_space": None,
            "davies_bouldin_score": None,
            "calinski_harabasz_score": None,
            "within_cluster_cosine_stats": numeric_stats([]),
            "centroid_cosine_similarity_stats": numeric_stats([]),
        }

    noise_count = int(np.sum(labels < 0))
    clustered_mask = labels >= 0
    clustered_indices = np.flatnonzero(clustered_mask)
    clustered_labels = labels[clustered_mask]
    clustered_probabilities = [float(label_probabilities[index]) for index in clustered_indices.tolist()]
    positive_group_sizes = sorted((int(size) for size in group_sizes if int(size) > 0), reverse=True)
    cluster_ids = sorted({int(label) for label in clustered_labels.tolist() if int(label) >= 0})

    silhouette_value = None
    clustering_space_silhouette_value = None
    davies_bouldin_value = None
    calinski_harabasz_value = None
    if clustered_indices.size >= 2 and len(cluster_ids) >= 2 and clustered_indices.size > len(cluster_ids):
        clustered_vectors = fused_matrix[clustered_indices]
        clustered_feature_vectors = clustering_feature_matrix[clustered_indices]
        try:
            silhouette_value = float(silhouette_score(clustered_vectors, clustered_labels, metric="cosine"))
        except Exception:
            silhouette_value = None
        try:
            clustering_space_silhouette_value = float(silhouette_score(clustered_feature_vectors, clustered_labels, metric="euclidean"))
        except Exception:
            clustering_space_silhouette_value = None
        try:
            davies_bouldin_value = float(davies_bouldin_score(clustered_feature_vectors, clustered_labels))
        except Exception:
            davies_bouldin_value = None
        try:
            calinski_harabasz_value = float(calinski_harabasz_score(clustered_feature_vectors, clustered_labels))
        except Exception:
            calinski_harabasz_value = None

    normalized_fused = normalize_rows(fused_matrix)
    within_cluster_cosines: list[float] = []
    centroid_vectors: list[np.ndarray] = []
    for cluster_id in cluster_ids:
        member_indices = np.flatnonzero(labels == cluster_id)
        if member_indices.size == 0:
            continue
        member_vectors = normalized_fused[member_indices]
        if member_indices.size >= 2:
            pairwise = member_vectors @ member_vectors.T
            tri_upper = pairwise[np.triu_indices(member_indices.size, 1)]
            within_cluster_cosines.extend(float(value) for value in tri_upper.tolist())
        centroid = member_vectors.mean(axis=0)
        centroid_norm = float(np.linalg.norm(centroid))
        if centroid_norm > 1e-8:
            centroid = centroid / centroid_norm
        centroid_vectors.append(centroid.astype(np.float32))

    centroid_cosines: list[float] = []
    if len(centroid_vectors) >= 2:
        centroid_matrix = np.stack(centroid_vectors, axis=0)
        centroid_pairwise = centroid_matrix @ centroid_matrix.T
        tri_upper = centroid_pairwise[np.triu_indices(len(centroid_vectors), 1)]
        centroid_cosines.extend(float(value) for value in tri_upper.tolist())

    top_5_coverage = sum(positive_group_sizes[:5]) if positive_group_sizes else 0
    top_10_coverage = sum(positive_group_sizes[:10]) if positive_group_sizes else 0
    largest_group_size = positive_group_sizes[0] if positive_group_sizes else 0

    return {
        "noise_ratio": optional_round(noise_count / active_unit_count, 4),
        "clustered_unit_ratio": optional_round((active_unit_count - noise_count) / active_unit_count, 4),
        "singleton_group_ratio": optional_round(sum(1 for size in positive_group_sizes if size == 1) / len(positive_group_sizes), 4) if positive_group_sizes else None,
        "largest_group_unit_ratio": optional_round(largest_group_size / active_unit_count, 4),
        "top_5_group_coverage_ratio": optional_round(top_5_coverage / active_unit_count, 4),
        "top_10_group_coverage_ratio": optional_round(top_10_coverage / active_unit_count, 4),
        "cluster_member_probability_stats": numeric_stats(clustered_probabilities),
        "clustered_sample_count": int(clustered_indices.size),
        "cluster_count_for_metrics": len(cluster_ids),
        "silhouette_score_cosine": optional_round(silhouette_value, 4),
        "silhouette_score_clustering_space": optional_round(clustering_space_silhouette_value, 4),
        "davies_bouldin_score": optional_round(davies_bouldin_value, 4),
        "calinski_harabasz_score": optional_round(calinski_harabasz_value, 4),
        "within_cluster_cosine_stats": numeric_stats(within_cluster_cosines),
        "centroid_cosine_similarity_stats": numeric_stats(centroid_cosines),
    }


def choose_cluster_representative_unit(
    member_unit_ids: list[str],
    feature_matrix: np.ndarray,
    unit_index_by_unit_id: dict[str, int],
    probabilities_by_unit_id: dict[str, float],
) -> str:
    if len(member_unit_ids) == 1:
        return member_unit_ids[0]
    indices = [unit_index_by_unit_id[unit_id] for unit_id in member_unit_ids]
    member_vectors = feature_matrix[indices]
    centroid = member_vectors.mean(axis=0)
    centroid_norm = float(np.linalg.norm(centroid))
    if centroid_norm > 1e-8:
        centroid = centroid / centroid_norm
    scored: list[tuple[float, float, str]] = []
    for unit_id, unit_index in zip(member_unit_ids, indices):
        similarity = float(feature_matrix[unit_index] @ centroid) if centroid_norm > 1e-8 else 0.0
        scored.append((-similarity, -float(probabilities_by_unit_id.get(unit_id) or 0.0), unit_id))
    scored.sort()
    return scored[0][2]


def choose_field_centroid_text(
    member_unit_ids: list[str],
    summary_by_unit_id: dict[str, dict[str, Any]],
    embedding_matrix: np.ndarray,
    unit_index_by_unit_id: dict[str, int],
    field_name: str,
) -> str:
    if not member_unit_ids:
        return ""
    if len(member_unit_ids) == 1:
        return text_or_blank(summary_by_unit_id[member_unit_ids[0]].get(field_name))
    indices = [unit_index_by_unit_id[unit_id] for unit_id in member_unit_ids]
    member_vectors = embedding_matrix[indices]
    centroid = member_vectors.mean(axis=0)
    centroid_norm = float(np.linalg.norm(centroid))
    if centroid_norm > 1e-8:
        centroid = centroid / centroid_norm
    scored: list[tuple[float, str]] = []
    for unit_id, unit_index in zip(member_unit_ids, indices):
        similarity = float(embedding_matrix[unit_index] @ centroid) if centroid_norm > 1e-8 else 0.0
        scored.append((-similarity, unit_id))
    scored.sort()
    return text_or_blank(summary_by_unit_id[scored[0][1]].get(field_name))


def text_or_blank(value: Any) -> str:
    return compact_ws(str(value or ""))


def render_evidence_group_graph(
    *,
    graph_path: Path,
    stage_config: dict[str, Any],
    active_units: list[dict[str, Any]],
    evidence_groups: list[dict[str, Any]],
    mutual_adjacency: dict[str, dict[str, float]],
    mechanism_matrix: np.ndarray,
    intent_matrix: np.ndarray,
    applicability_matrix: np.ndarray,
    visualization_matrix: np.ndarray | None = None,
    visualization_meta: dict[str, Any] | None = None,
) -> bool:
    if not bool(stage_config.get("graph_enabled", True)):
        return False
    if not active_units:
        return False
    try:
        import matplotlib

        matplotlib.use("Agg")
        from matplotlib import pyplot as plt
        from matplotlib.lines import Line2D
    except Exception:
        return False

    group_id_by_unit_id: dict[str, str] = {}
    group_size_by_unit_id: dict[str, int] = {}
    representative_ids: set[str] = set()
    for group in evidence_groups:
        group_id = str(group.get("group_id") or "")
        member_unit_ids = [str(item) for item in group.get("member_unit_ids") or [] if str(item)]
        representative_unit_id = str(group.get("representative_unit_id") or "")
        if representative_unit_id:
            representative_ids.add(representative_unit_id)
        for unit_id in member_unit_ids:
            group_id_by_unit_id[unit_id] = group_id
            group_size_by_unit_id[unit_id] = len(member_unit_ids)

    using_visualization_embedding = bool(
        visualization_matrix is not None
        and visualization_matrix.ndim == 2
        and visualization_matrix.shape[0] == len(active_units)
        and visualization_matrix.shape[1] > 0
    )
    if using_visualization_embedding:
        coords = np.asarray(visualization_matrix, dtype=np.float32)
        if coords.shape[1] == 1:
            coords = np.concatenate(
                [coords, np.zeros((coords.shape[0], 2), dtype=np.float32)],
                axis=1,
            )
        elif coords.shape[1] == 2:
            coords = np.concatenate(
                [coords, np.zeros((coords.shape[0], 1), dtype=np.float32)],
                axis=1,
            )
        x_axis = coords[:, 0]
        y_axis = coords[:, 1]
        z_axis = coords[:, 2]
        x_label = "umap_1"
        y_label = "umap_2"
        z_label = "umap_3"
    else:
        x_axis = project_axis_1d(mechanism_matrix)
        y_axis = project_axis_1d(intent_matrix)
        z_axis = project_axis_1d(applicability_matrix)
        x_label = "mechanism_pc1"
        y_label = "intent_pc1"
        z_label = "applicability_pc1"

    unit_ids = [str(unit.get("unit_id") or "") for unit in active_units]
    index_by_unit_id = {unit_id: index for index, unit_id in enumerate(unit_ids)}
    ordered_group_ids = [str(group.get("group_id") or "") for group in evidence_groups]

    figure = plt.figure(figsize=(14, 10))
    axis = figure.add_subplot(111, projection="3d")
    cmap = plt.get_cmap("tab20", max(len(ordered_group_ids), 1))
    color_by_group_id = {
        group_id: cmap(index % cmap.N)
        for index, group_id in enumerate(ordered_group_ids)
    }

    for edge_left, neighbors in mutual_adjacency.items():
        left_index = index_by_unit_id.get(edge_left)
        if left_index is None:
            continue
        for edge_right, score in neighbors.items():
            right_index = index_by_unit_id.get(edge_right)
            if right_index is None:
                continue
            if edge_left >= edge_right:
                continue
            same_group = group_id_by_unit_id.get(edge_left) == group_id_by_unit_id.get(edge_right)
            edge_group_id = group_id_by_unit_id.get(edge_left) if same_group else None
            edge_color = color_by_group_id.get(edge_group_id, "#94a3b8")
            line_alpha = 0.50 if same_group else 0.10
            axis.plot(
                [float(x_axis[left_index]), float(x_axis[right_index])],
                [float(y_axis[left_index]), float(y_axis[right_index])],
                [float(z_axis[left_index]), float(z_axis[right_index])],
                color=edge_color,
                linewidth=1.0 + 1.6 * float(score),
                alpha=line_alpha,
                zorder=1,
            )

    legend_handles = []
    for group_index, group in enumerate(evidence_groups):
        group_id = str(group.get("group_id") or "")
        member_unit_ids = [str(item) for item in group.get("member_unit_ids") or [] if str(item)]
        if not member_unit_ids:
            continue
        indexes = [index_by_unit_id[unit_id] for unit_id in member_unit_ids if unit_id in index_by_unit_id]
        if not indexes:
            continue
        color = color_by_group_id[group_id]
        sizes = []
        for unit_id in member_unit_ids:
            degree = len(mutual_adjacency.get(unit_id) or {})
            sizes.append(18 + 8 * degree)
        xs = [float(x_axis[index]) for index in indexes]
        ys = [float(y_axis[index]) for index in indexes]
        zs = [float(z_axis[index]) for index in indexes]
        axis.scatter(
            xs,
            ys,
            zs,
            s=sizes,
            c=["#111111"],
            edgecolors="#111111",
            linewidths=0.35,
            alpha=0.95,
            zorder=3,
        )
        legend_handles.append(
            Line2D(
                [0],
                [0],
                color=color,
                label=f"{group_index + 1}: size={len(member_unit_ids)}",
                linewidth=2.0,
            )
        )

    axis.set_xlabel(x_label, labelpad=10)
    axis.set_ylabel(y_label, labelpad=10)
    axis.set_zlabel(z_label, labelpad=10)
    visualization_title_suffix = ""
    if using_visualization_embedding:
        visualization_source = str((visualization_meta or {}).get("source") or "umap")
        visualization_title_suffix = f" | view={visualization_source}"
    axis.set_title(
        "Evidence Groups 3D Scatter\n"
        f"groups={len(evidence_groups)} units={len(active_units)} edges={sum(len(neighbors) for neighbors in mutual_adjacency.values()) // 2}{visualization_title_suffix}",
        pad=18,
    )
    axis.grid(True, alpha=0.25)
    axis.view_init(elev=23, azim=38)
    if legend_handles:
        axis.legend(
            handles=legend_handles[: min(len(legend_handles), 18)],
            loc="upper left",
            bbox_to_anchor=(1.02, 1.0),
            frameon=False,
            fontsize=7,
            title="evidence groups",
            title_fontsize=8,
        )

    figure.tight_layout()
    ensure_dir(graph_path.parent)
    figure.savefig(graph_path, dpi=180, bbox_inches="tight")
    plt.close(figure)
    return True


def build_evidence_groups(
    config_path: str | None = None,
    limit: int | None = None,
    instance_id: str | None = None,
    unit_id: str | None = None,
) -> dict[str, Any]:
    started = time.perf_counter()
    config = load_config(config_path)
    paths = config["_output_paths"]
    stage_config = config["evidence_group_stage"]
    selected_units, selected_instance_ids = select_input_units(config, limit, instance_id, unit_id)

    review_events: list[dict[str, Any]] = []
    clusterable_units: list[dict[str, Any]] = []
    filtered_units: list[dict[str, Any]] = []
    total_usage = empty_token_usage()
    embedding_provider_counter: Counter[str] = Counter()
    embedding_model_counter: Counter[str] = Counter()
    embedding_batch_count = 0
    embedding_dimensions = 0

    for unit in selected_units:
        if not summary_text(unit, "bug_mechanism_summary"):
            filtered_units.append(unit)
            append_review(review_events, unit, "mechanism_summary_missing", "Skipped because bug_mechanism_summary is empty.")
            continue
        clusterable_units.append(unit)

    summary_by_unit_id = {
        str(unit.get("unit_id") or ""): unit
        for unit in clusterable_units
        if str(unit.get("unit_id") or "")
    }
    unit_ids = sorted(summary_by_unit_id)

    mechanism_text_by_unit_id = {
        unit_id: summary_text(summary_by_unit_id[unit_id], "bug_mechanism_summary")
        for unit_id in unit_ids
    }
    intent_text_by_unit_id = {
        unit_id: summary_text(summary_by_unit_id[unit_id], "injection_intent_summary")
        for unit_id in unit_ids
    }
    applicability_text_by_unit_id = {
        unit_id: summary_text(summary_by_unit_id[unit_id], "applicability_summary")
        for unit_id in unit_ids
    }

    active_unit_ids: list[str] = []
    for unit_id_value in unit_ids:
        if mechanism_text_by_unit_id[unit_id_value]:
            active_unit_ids.append(unit_id_value)
            continue
        unit = summary_by_unit_id[unit_id_value]
        filtered_units.append(unit)
        append_review(
            review_events,
            unit,
            "mechanism_summary_blank",
            "Skipped because bug_mechanism_summary is blank after normalization.",
            {
                "bug_mechanism_summary": mechanism_text_by_unit_id[unit_id_value],
            },
        )

    probe_k = resolved_probe_k(len(active_unit_ids), stage_config)
    intent_probe_k = resolved_intent_probe_k(probe_k, stage_config)

    active_units = [summary_by_unit_id[unit_id_value] for unit_id_value in active_unit_ids]
    unit_index_by_unit_id = {
        str(unit.get("unit_id") or ""): index
        for index, unit in enumerate(active_units)
    }

    if active_units:
        mechanism_vectors, mechanism_meta = embed_texts(
            [mechanism_text_by_unit_id[str(unit.get("unit_id") or "")] for unit in active_units],
            config["_agent_config_path"],
        )
        intent_vectors, intent_meta = embed_texts(
            [intent_text_by_unit_id[str(unit.get("unit_id") or "")] for unit in active_units],
            config["_agent_config_path"],
        )
        applicability_vectors, applicability_meta = embed_texts(
            [applicability_text_by_unit_id[str(unit.get("unit_id") or "")] for unit in active_units],
            config["_agent_config_path"],
        )
        for meta in (mechanism_meta, intent_meta, applicability_meta):
            total_usage = add_token_usage(total_usage, meta.get("usage") or {})
            embedding_provider_counter.update([str(meta.get("provider") or "")])
            embedding_model_counter.update([str(meta.get("model") or "")])
            embedding_batch_count += int(meta.get("batch_count") or 0)
            embedding_dimensions = max(embedding_dimensions, int(meta.get("dimensions") or 0))
        mechanism_matrix = normalize_embedding_matrix(mechanism_vectors)
        intent_matrix = normalize_embedding_matrix(intent_vectors)
        applicability_matrix = normalize_embedding_matrix(applicability_vectors)
    else:
        mechanism_matrix = np.zeros((0, 0), dtype=np.float32)
        intent_matrix = np.zeros((0, 0), dtype=np.float32)
        applicability_matrix = np.zeros((0, 0), dtype=np.float32)
    fused_matrix = build_fused_embedding_matrix(
        mechanism_matrix=mechanism_matrix,
        intent_matrix=intent_matrix,
        applicability_matrix=applicability_matrix,
        stage_config=stage_config,
    )
    weighted_similarity_matrix = build_weighted_similarity_matrix(
        mechanism_matrix=mechanism_matrix,
        intent_matrix=intent_matrix,
        applicability_matrix=applicability_matrix,
        stage_config=stage_config,
    )
    penalized_similarity_matrix = apply_similarity_penalty(weighted_similarity_matrix, stage_config)
    weighted_distance_matrix = build_weighted_distance_matrix(penalized_similarity_matrix)

    semantic_neighbor_records: list[dict[str, Any]] = []
    retained_neighbors_by_unit_id: dict[str, list[dict[str, Any]]] = {}
    progress = ProgressBar("6.5 evidence groups", len(active_unit_ids))

    for index, unit_id_value in enumerate(active_unit_ids, start=1):
        unit = summary_by_unit_id[unit_id_value]
        unit_index = unit_index_by_unit_id[unit_id_value]
        mechanism_candidates = top_embedding_neighbors(unit_index, mechanism_matrix, probe_k)
        intent_candidates = top_embedding_neighbors(unit_index, intent_matrix, intent_probe_k)
        candidate_unit_ids: list[str] = []
        seen: set[str] = set()
        for candidate_index, _ in mechanism_candidates + intent_candidates:
            candidate_unit_id = str(active_units[candidate_index].get("unit_id") or "")
            if candidate_unit_id in seen:
                continue
            seen.add(candidate_unit_id)
            candidate_unit_ids.append(candidate_unit_id)

        scored_candidates: list[dict[str, Any]] = []
        for candidate_unit_id in candidate_unit_ids:
            candidate_index = unit_index_by_unit_id[candidate_unit_id]
            mechanism_similarity = score_round(float(mechanism_matrix[unit_index] @ mechanism_matrix[candidate_index]))
            intent_similarity = score_round(float(intent_matrix[unit_index] @ intent_matrix[candidate_index]))
            applicability_similarity = score_round(float(applicability_matrix[unit_index] @ applicability_matrix[candidate_index]))
            final_score = final_similarity_score(
                mechanism_similarity=mechanism_similarity,
                intent_similarity=intent_similarity,
                applicability_similarity=applicability_similarity,
                stage_config=stage_config,
            )
            scored_candidates.append(
                {
                    "neighbor_unit_id": candidate_unit_id,
                    "mechanism_similarity": mechanism_similarity,
                    "intent_similarity": intent_similarity,
                    "applicability_similarity": applicability_similarity,
                    "final_score": final_score,
                }
            )

        scored_candidates.sort(
            key=lambda item: (
                -float(item["final_score"]),
                -float(item["mechanism_similarity"]),
                item["neighbor_unit_id"],
            )
        )

        retained_neighbors: list[dict[str, Any]] = []
        best_score: float | None = None
        previous_score: float | None = None
        observed_gaps: list[float] = []
        for candidate in scored_candidates:
            mechanism_similarity = float(candidate["mechanism_similarity"])
            final_score = float(candidate["final_score"])
            passes_mechanism_floor = mechanism_similarity >= float(stage_config["mechanism_floor"])
            passes_final_score_floor = final_score >= float(stage_config["final_score_floor"])
            if not passes_mechanism_floor:
                continue
            if not passes_final_score_floor:
                continue
            if best_score is None:
                retained_neighbors.append(candidate)
                best_score = final_score
                previous_score = final_score
                if len(retained_neighbors) >= int(stage_config["max_retained_neighbors"]):
                    break
                continue
            # The second retained neighbor cannot use jump detection yet because no historical gap exists,
            # but it still must satisfy the absolute floors above and this relative-to-best threshold.
            passes_relative_floor = final_score >= float(best_score) - float(stage_config["local_delta"])
            if not passes_relative_floor:
                break
            if previous_score is not None:
                current_gap = float(previous_score) - final_score
                if observed_gaps:
                    average_gap = sum(observed_gaps) / len(observed_gaps)
                    if average_gap > 0.0 and current_gap > float(stage_config["average_gap_multiplier"]) * average_gap:
                        break
            retained_neighbors.append(candidate)
            if previous_score is not None:
                observed_gaps.append(float(previous_score) - final_score)
            previous_score = final_score
            if len(retained_neighbors) >= int(stage_config["max_retained_neighbors"]):
                break

        retained_neighbors_by_unit_id[unit_id_value] = retained_neighbors
        semantic_neighbor_records.append(
            make_semantic_neighbor_record(
                {
                    "unit_id": unit_id_value,
                    "source_instance_id": unit.get("source_instance_id"),
                    "dataset": unit.get("dataset"),
                    "project_id": unit.get("project_id"),
                    "file_path": unit.get("file_path"),
                    "resolved_probe_k": probe_k,
                    "resolved_intent_probe_k": intent_probe_k,
                    "mechanism_candidate_unit_ids": [str(active_units[candidate_index].get("unit_id") or "") for candidate_index, _ in mechanism_candidates],
                    "intent_candidate_unit_ids": [str(active_units[candidate_index].get("unit_id") or "") for candidate_index, _ in intent_candidates],
                    "candidate_unit_ids": candidate_unit_ids,
                    "retained_neighbors": retained_neighbors,
                    "retained_neighbor_count": len(retained_neighbors),
                }
            )
        )
        progress.update(
            current=index,
            detail=f"neighbors={len(semantic_neighbor_records)} review={len(review_events)}",
        )

    progress.close(detail=f"neighbor screening done units={len(active_unit_ids)}")

    clustering_progress_enabled = bool(stage_config.get("clustering_progress_enabled", True))
    clustering_progress = ProgressBar("6.5 clustering", 4) if clustering_progress_enabled else None
    if clustering_progress is not None:
        clustering_progress.update(current=1, detail="building sparse clustering graph")

    mutual_adjacency: dict[str, dict[str, float]] = {unit_id_value: {} for unit_id_value in active_unit_ids}
    mutual_edge_scores: dict[tuple[str, str], float] = {}
    for unit_id_value, neighbors in retained_neighbors_by_unit_id.items():
        for neighbor in neighbors:
            neighbor_unit_id = str(neighbor.get("neighbor_unit_id") or "")
            if not neighbor_unit_id:
                continue
            reverse_neighbors = retained_neighbors_by_unit_id.get(neighbor_unit_id) or []
            reverse_match = next(
                (item for item in reverse_neighbors if str(item.get("neighbor_unit_id") or "") == unit_id_value),
                None,
            )
            if reverse_match is None:
                continue
            key = pair_key(unit_id_value, neighbor_unit_id)
            if key in mutual_edge_scores:
                continue
            average_score = score_round(
                (
                    float(neighbor.get("final_score") or 0.0)
                    + float(reverse_match.get("final_score") or 0.0)
                )
                / 2.0
            )
            mutual_edge_scores[key] = average_score
            mutual_adjacency[unit_id_value][neighbor_unit_id] = average_score
            mutual_adjacency[neighbor_unit_id][unit_id_value] = average_score

    clustering_distance_matrix, clustering_distance_meta = build_retained_neighbor_distance_matrix(
        weighted_distance_matrix=weighted_distance_matrix,
        active_unit_ids=active_unit_ids,
        retained_neighbors_by_unit_id=retained_neighbors_by_unit_id,
        stage_config=stage_config,
    )
    clustering_feature_matrix = build_clustering_feature_matrix(fused_matrix)
    if clustering_progress is not None:
        clustering_progress.update(
            current=2,
            detail=(
                f"preparing visualization source={clustering_distance_meta.get('source')} "
                f"edges={int(clustering_distance_meta.get('undirected_edge_count') or 0)}"
            ),
        )
    umap_meta: dict[str, Any]
    if bool(stage_config.get("graph_enabled", True)):
        visualization_matrix, umap_meta = build_umap_embedding(clustering_distance_matrix, stage_config)
        umap_meta["purpose"] = "visualization_only"
        umap_meta["source"] = (
            str(clustering_distance_meta.get("source") or "retained_neighbor_sparse_graph")
            if bool(umap_meta.get("enabled"))
            else "field_pc1_projection_fallback"
        )
    else:
        visualization_matrix = np.zeros((0, 0), dtype=np.float32)
        umap_meta = {
            "enabled": False,
            "n_components": 0,
            "n_neighbors": 0,
            "min_dist": float(stage_config.get("umap_min_dist") or 0.0),
            "random_state": int(stage_config.get("umap_random_state") or 42),
            "n_epochs": int(stage_config.get("umap_n_epochs") or 200),
            "init": str(stage_config.get("umap_init") or "random"),
            "verbose": False,
            "requested_verbose": bool(stage_config.get("umap_verbose", False)),
            "purpose": "visualization_only",
            "source": "graph_disabled",
        }
    if clustering_progress is not None:
        clustering_progress.update(
            current=3,
            detail=(
                f"running HDBSCAN source=normalized_fused_embedding samples={len(active_unit_ids)} "
                f"features={int(clustering_feature_matrix.shape[1]) if clustering_feature_matrix.ndim == 2 else 0}"
            ),
        )
    labels, label_probabilities, clustering_meta = run_hdbscan_clustering(clustering_feature_matrix, stage_config)
    if clustering_progress is not None:
        clustering_progress.update(
            current=4,
            detail=(
                f"assembling groups clusters={int(clustering_meta.get('cluster_count') or 0)} "
                f"noise={int(clustering_meta.get('noise_count') or 0)}"
            ),
        )
    probabilities_by_unit_id = {
        unit_id_value: float(label_probabilities[index]) for index, unit_id_value in enumerate(active_unit_ids)
    }
    clustered_members: dict[int, list[str]] = defaultdict(list)
    noise_unit_ids: list[str] = []
    for index, unit_id_value in enumerate(active_unit_ids):
        label = int(labels[index]) if index < len(labels) else -1
        if label >= 0:
            clustered_members[label].append(unit_id_value)
        else:
            noise_unit_ids.append(unit_id_value)

    components: list[list[str]] = [sorted(clustered_members[label]) for label in sorted(clustered_members)]
    components.extend([[unit_id_value] for unit_id_value in sorted(noise_unit_ids)])
    evidence_groups: list[dict[str, Any]] = []
    for member_unit_ids in components:
        if len(member_unit_ids) == 1 and not bool(stage_config.get("singleton_enabled", True)):
            unit = summary_by_unit_id[member_unit_ids[0]]
            append_review(
                review_events,
                unit,
                "singleton_suppressed",
                "Singleton evidence group was suppressed by configuration.",
            )
            continue
        representative_unit_id = choose_cluster_representative_unit(
            member_unit_ids,
            fused_matrix,
            unit_index_by_unit_id,
            probabilities_by_unit_id,
        )
        representative = summary_by_unit_id[representative_unit_id]
        member_unit_id_set = set(member_unit_ids)
        internal_edge_scores = [
            score
            for edge, score in mutual_edge_scores.items()
            if edge[0] in member_unit_id_set and edge[1] in member_unit_id_set
        ]
        member_probabilities = [float(probabilities_by_unit_id.get(unit_id) or 0.0) for unit_id in member_unit_ids]
        evidence_groups.append(
            make_evidence_group(
                {
                    "group_id": stable_id("evidence_group", *member_unit_ids),
                    "member_unit_ids": member_unit_ids,
                    "group_size": len(member_unit_ids),
                    "formation_method": f"hdbscan_{str(clustering_meta.get('cluster_selection_method') or 'leaf')}",
                    "representative_unit_id": representative_unit_id,
                    "mechanism_centroid_text": choose_field_centroid_text(
                        member_unit_ids,
                        summary_by_unit_id,
                        mechanism_matrix,
                        unit_index_by_unit_id,
                        "bug_mechanism_summary",
                    ),
                    "intent_centroid_text": choose_field_centroid_text(
                        member_unit_ids,
                        summary_by_unit_id,
                        intent_matrix,
                        unit_index_by_unit_id,
                        "injection_intent_summary",
                    ),
                    "applicability_centroid_text": choose_field_centroid_text(
                        member_unit_ids,
                        summary_by_unit_id,
                        applicability_matrix,
                        unit_index_by_unit_id,
                        "applicability_summary",
                    ),
                    "cohesion_score": score_round(
                        (sum(member_probabilities) / len(member_probabilities)) if member_probabilities else 0.0
                    ),
                    "edge_count": len(internal_edge_scores),
                    "singleton_group": len(member_unit_ids) == 1,
                    "group_status": "singleton" if len(member_unit_ids) == 1 else "clustered",
                }
            )
        )

    graph_generated = render_evidence_group_graph(
        graph_path=paths["evidence_group_graph"],
        stage_config=stage_config,
        active_units=active_units,
        evidence_groups=evidence_groups,
        mutual_adjacency=mutual_adjacency,
        mechanism_matrix=mechanism_matrix,
        intent_matrix=intent_matrix,
        applicability_matrix=applicability_matrix,
        visualization_matrix=visualization_matrix,
        visualization_meta=umap_meta,
    )

    if clustering_progress is not None:
        clustering_progress.close(detail=f"done groups={len(evidence_groups)}")

    semantic_neighbor_records.sort(key=lambda item: str(item.get("unit_id") or ""))
    evidence_groups.sort(
        key=lambda item: (
            -int(item.get("group_size") or 0),
            str(item.get("group_id") or ""),
        )
    )
    review_events.sort(
        key=lambda item: (
            str(item.get("reason") or ""),
            str(item.get("instance_id") or ""),
            str(item.get("unit_id") or ""),
        )
    )

    write_jsonl(paths["semantic_neighbors"], semantic_neighbor_records)
    write_jsonl(paths["evidence_groups"], evidence_groups)
    write_jsonl(paths["evidence_group_review"], review_events)

    retained_neighbor_counts = [int(item.get("retained_neighbor_count") or 0) for item in semantic_neighbor_records]
    group_sizes = [int(item.get("group_size") or 0) for item in evidence_groups]
    clustering_quality = summarize_clustering_quality(
        fused_matrix=fused_matrix,
        clustering_feature_matrix=clustering_feature_matrix,
        labels=labels,
        label_probabilities=label_probabilities,
        group_sizes=group_sizes,
        active_unit_count=len(active_unit_ids),
    )
    manifest = {
        "generated_at": now_iso(),
        "stage": "6.5_evidence_groups",
        "timing": {
            "elapsed_seconds": round(time.perf_counter() - started, 3),
        },
        "agent_usage": {
            "by_provider": dict(sorted(embedding_provider_counter.items())),
            "by_model": dict(sorted(embedding_model_counter.items())),
            "total": total_usage,
        },
        "config_path": rel_to_code(config["_config_path"]),
        "inputs": {
            "bug_instances": rel_to_code(paths["bug_instances"]),
            "summary_units": rel_to_code(paths["summary_units"]),
        },
        "outputs": {
            "semantic_neighbors": rel_to_code(paths["semantic_neighbors"]),
            "evidence_groups": rel_to_code(paths["evidence_groups"]),
            "evidence_group_review": rel_to_code(paths["evidence_group_review"]),
            "evidence_group_graph": rel_to_code(paths["evidence_group_graph"]) if graph_generated else None,
        },
        "run_scope": {
            "instance_id": instance_id,
            "unit_id": unit_id,
            "limit": limit,
        },
        "parameters": {
            "mechanism_weight": stage_config.get("mechanism_weight"),
            "intent_weight": stage_config.get("intent_weight"),
            "applicability_weight": stage_config.get("applicability_weight"),
            "similarity_penalty_power": stage_config.get("similarity_penalty_power", 1.0),
            "final_score_mode": stage_config.get("final_score_mode"),
            "probe_k_min": stage_config.get("probe_k_min"),
            "probe_k_scale": stage_config.get("probe_k_scale"),
            "probe_k_max": stage_config.get("probe_k_max"),
            "intent_probe_ratio": stage_config.get("intent_probe_ratio"),
            "intent_probe_k_min": stage_config.get("intent_probe_k_min"),
            "mechanism_floor": stage_config.get("mechanism_floor"),
            "final_score_floor": stage_config.get("final_score_floor"),
            "local_delta": stage_config.get("local_delta"),
            "average_gap_multiplier": stage_config.get("average_gap_multiplier"),
            "max_retained_neighbors": stage_config.get("max_retained_neighbors"),
            "sparse_graph_enabled": bool(stage_config.get("sparse_graph_enabled", True)),
            "sparse_graph_symmetrization": clustering_distance_meta.get("symmetrization"),
            "sparse_graph_missing_edge_distance": clustering_distance_meta.get("missing_edge_distance"),
            "clustering_distance_source": clustering_distance_meta.get("source"),
            "clustering_feature_source": "normalized_fused_embedding",
            "visualization_feature_source": umap_meta.get("source"),
            "clustering_algorithm": clustering_meta.get("algorithm"),
            "hdbscan_min_cluster_size": clustering_meta.get("min_cluster_size"),
            "hdbscan_min_samples": clustering_meta.get("min_samples"),
            "hdbscan_cluster_selection_method": clustering_meta.get("cluster_selection_method"),
            "hdbscan_cluster_selection_epsilon": clustering_meta.get("cluster_selection_epsilon"),
            "hdbscan_requested_cluster_selection_epsilon": clustering_meta.get("requested_cluster_selection_epsilon"),
            "hdbscan_allow_single_cluster": clustering_meta.get("allow_single_cluster"),
            "umap_enabled": umap_meta.get("enabled"),
            "umap_n_components": umap_meta.get("n_components"),
            "umap_n_neighbors": umap_meta.get("n_neighbors"),
            "umap_min_dist": umap_meta.get("min_dist"),
            "umap_random_state": umap_meta.get("random_state"),
            "umap_n_epochs": umap_meta.get("n_epochs"),
            "umap_init": umap_meta.get("init"),
            "umap_verbose": umap_meta.get("verbose"),
            "umap_requested_verbose": umap_meta.get("requested_verbose"),
            "umap_purpose": umap_meta.get("purpose"),
            "clustering_progress_enabled": clustering_progress_enabled,
            "singleton_enabled": bool(stage_config.get("singleton_enabled", True)),
            "resolved_probe_k": probe_k,
            "resolved_intent_probe_k": intent_probe_k,
            "embedding_dimensions": embedding_dimensions,
            "embedding_batch_count": embedding_batch_count,
        },
        "counts": {
            "selected_instance_count": len(selected_instance_ids),
            "input_summary_unit_count": len(selected_units),
            "clusterable_summary_unit_count": len(active_unit_ids),
            "filtered_summary_unit_count": len(filtered_units),
            "semantic_neighbor_record_count": len(semantic_neighbor_records),
            "evidence_group_count": len(evidence_groups),
            "singleton_group_count": sum(1 for item in evidence_groups if bool(item.get("singleton_group"))),
            "clustered_group_count": sum(1 for item in evidence_groups if not bool(item.get("singleton_group"))),
            "hdbscan_cluster_count": int(clustering_meta.get("cluster_count") or 0),
            "noise_unit_count": int(clustering_meta.get("noise_count") or 0),
            "mutual_edge_count": len(mutual_edge_scores),
            "retained_neighbor_directed_edge_count": int(clustering_distance_meta.get("directed_edge_count") or 0),
            "retained_neighbor_undirected_edge_count": int(clustering_distance_meta.get("undirected_edge_count") or 0),
            "retained_neighbor_isolated_unit_count": int(clustering_distance_meta.get("isolated_unit_count") or 0),
            "review_event_count": len(review_events),
            "graph_generated": int(graph_generated),
        },
        "retained_neighbor_stats": {
            "min": min(retained_neighbor_counts) if retained_neighbor_counts else 0,
            "max": max(retained_neighbor_counts) if retained_neighbor_counts else 0,
            "avg": round((sum(retained_neighbor_counts) / len(retained_neighbor_counts)), 3) if retained_neighbor_counts else 0.0,
        },
        "group_size_stats": {
            "min": min(group_sizes) if group_sizes else 0,
            "max": max(group_sizes) if group_sizes else 0,
            "avg": round((sum(group_sizes) / len(group_sizes)), 3) if group_sizes else 0.0,
        },
        "embedding_stats": {
            "mechanism_blank_count": sum(1 for unit_id_value in unit_ids if not mechanism_text_by_unit_id[unit_id_value]),
            "intent_blank_count": sum(1 for unit_id_value in unit_ids if not intent_text_by_unit_id[unit_id_value]),
            "applicability_blank_count": sum(1 for unit_id_value in unit_ids if not applicability_text_by_unit_id[unit_id_value]),
            "dimensions": embedding_dimensions,
            "batch_count": embedding_batch_count,
        },
        "clustering_quality": clustering_quality,
        "review_reason_counts": dict(sorted(Counter(str(item.get("reason") or "") for item in review_events).items())),
    }
    write_json(paths["evidence_group_manifest"], manifest)
    return manifest


def _format_metric_value(value: Any) -> str:
    if value is None:
        return "None"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def emit_clustering_quality_summary(manifest: dict[str, Any]) -> None:
    clustering_quality = (manifest.get("clustering_quality") or {}) if isinstance(manifest, dict) else {}
    within_cluster_stats = clustering_quality.get("within_cluster_cosine_stats") or {}
    centroid_similarity_stats = clustering_quality.get("centroid_cosine_similarity_stats") or {}
    print("clustering_quality:")
    print(f"- noise_ratio = {_format_metric_value(clustering_quality.get('noise_ratio'))}")
    print(f"- singleton_group_ratio = {_format_metric_value(clustering_quality.get('singleton_group_ratio'))}")
    print(f"- largest_group_unit_ratio = {_format_metric_value(clustering_quality.get('largest_group_unit_ratio'))}")
    print(f"- silhouette_score_cosine = {_format_metric_value(clustering_quality.get('silhouette_score_cosine'))}")
    print(f"- davies_bouldin_score = {_format_metric_value(clustering_quality.get('davies_bouldin_score'))}")
    print(f"- calinski_harabasz_score = {_format_metric_value(clustering_quality.get('calinski_harabasz_score'))}")
    print(f"- within_cluster_cosine avg = {_format_metric_value(within_cluster_stats.get('avg'))}")
    print(f"- centroid_cosine_similarity avg = {_format_metric_value(centroid_similarity_stats.get('avg'))}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Build section 6.5 evidence groups from section 6.4 summary units.")
    parser.add_argument("--config", dest="config_path", default=None)
    parser.add_argument("--limit", dest="limit", type=int, default=None)
    parser.add_argument("--instance-id", dest="instance_id", default=None)
    parser.add_argument("--unit-id", dest="unit_id", default=None)
    args = parser.parse_args()

    manifest = build_evidence_groups(
        config_path=args.config_path,
        limit=args.limit,
        instance_id=args.instance_id,
        unit_id=args.unit_id,
    )
    print(f"selected_instance_count={manifest['counts']['selected_instance_count']}")
    print(f"input_summary_unit_count={manifest['counts']['input_summary_unit_count']}")
    print(f"clusterable_summary_unit_count={manifest['counts']['clusterable_summary_unit_count']}")
    print(f"evidence_group_count={manifest['counts']['evidence_group_count']}")
    print(f"singleton_group_count={manifest['counts']['singleton_group_count']}")
    print(f"mutual_edge_count={manifest['counts']['mutual_edge_count']}")
    print(f"resolved_probe_k={manifest['parameters']['resolved_probe_k']}")
    print(f"resolved_intent_probe_k={manifest['parameters']['resolved_intent_probe_k']}")
    emit_clustering_quality_summary(manifest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

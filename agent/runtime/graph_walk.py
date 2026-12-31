from __future__ import annotations

from collections import Counter, defaultdict, deque
from pathlib import Path
from typing import Any

from agent.runtime.fixed_view_loader import get_method_target, load_runtime_view


DEFAULT_ALLOWED_RELATIONS = {
    "CALLS",
    "CONTAINS",
    "DECLARES",
    "HAS_TEXT",
    "NEXT_CHUNK",
    "SAME_CLASS",
    "SAME_FILE",
    "TESTS",
    "TESTED_BY",
    "USES_TYPE",
}

DEFAULT_SUBGOAL_SPECS: dict[str, dict[str, Any]] = {
    "general_neighbors": {
        "relation_types": sorted(DEFAULT_ALLOWED_RELATIONS),
        "prefer_roles": [],
        "default_direction": "both",
        "default_max_hops": 1,
    },
    "same_class_collaborators": {
        "relation_types": ["CONTAINS", "DECLARES", "SAME_CLASS"],
        "prefer_roles": ["sibling_method", "target_method"],
        "default_direction": "both",
        "default_max_hops": 2,
    },
    "cross_class_collaborators": {
        "relation_types": ["CALLS", "USES_TYPE", "CONTAINS", "DECLARES"],
        "prefer_roles": ["cross_class_method"],
        "default_direction": "both",
        "default_max_hops": 2,
    },
    "related_tests": {
        "relation_types": ["TESTS", "TESTED_BY", "CONTAINS", "DECLARES"],
        "prefer_roles": ["relevant_test"],
        "default_direction": "both",
        "default_max_hops": 2,
    },
    "documentation": {
        "relation_types": ["CONTAINS", "DECLARES", "HAS_TEXT", "NEXT_CHUNK"],
        "prefer_roles": ["readme_text"],
        "default_direction": "both",
        "default_max_hops": 3,
    },
    "class_structure": {
        "relation_types": ["CONTAINS", "DECLARES", "SAME_CLASS", "SAME_FILE"],
        "prefer_roles": ["target_method", "sibling_method"],
        "default_direction": "both",
        "default_max_hops": 3,
    },
}


def _safe_int(value: Any, default: int, *, lower: int = 0, upper: int | None = None) -> int:
    try:
        resolved = int(value)
    except (TypeError, ValueError):
        resolved = int(default)
    resolved = max(resolved, lower)
    if upper is not None:
        resolved = min(resolved, upper)
    return resolved


def _compact_ws(text: Any) -> str:
    return " ".join(str(text or "").split()).strip()


def _unique_list(values: list[str] | None) -> list[str]:
    result: list[str] = []
    seen: set[str] = set()
    for value in values or []:
        token = _compact_ws(value)
        if not token:
            continue
        if token in seen:
            continue
        seen.add(token)
        result.append(token)
    return result


def _sanitize_relation_types(values: list[str] | None) -> list[str]:
    result: list[str] = []
    seen: set[str] = set()
    for value in values or []:
        token = str(value or "").strip().upper()
        if token not in DEFAULT_ALLOWED_RELATIONS or token in seen:
            continue
        seen.add(token)
        result.append(token)
    return result


def _sanitize_direction(value: Any) -> str:
    token = str(value or "both").strip().lower()
    if token not in {"incoming", "outgoing", "both"}:
        return "both"
    return token


def _sanitize_roles(values: list[str] | None) -> list[str]:
    return _unique_list([str(value or "").strip() for value in values or []])


def _graph_runtime(instance_id: str, output_root: str | Path | None = None) -> dict[str, Any]:
    view = load_runtime_view(instance_id, output_root=output_root)
    repo_index = view.get("runtime_repo_context_index") or {}
    symbol_nodes = {
        str(node.get("node_id") or ""): dict(node)
        for node in repo_index.get("symbol_nodes") or []
        if str(node.get("node_id") or "")
    }
    file_nodes = {
        str(node.get("node_id") or ""): dict(node)
        for node in repo_index.get("file_nodes") or []
        if str(node.get("node_id") or "")
    }
    text_nodes = {
        str(node.get("node_id") or ""): dict(node)
        for node in repo_index.get("text_nodes") or []
        if str(node.get("node_id") or "")
    }
    file_node_by_path = {
        str(node.get("file_path") or ""): node_id
        for node_id, node in file_nodes.items()
        if str(node.get("file_path") or "")
    }
    context_units = [dict(unit) for unit in repo_index.get("context_units") or []]
    context_by_id = {
        str(unit.get("context_id") or ""): dict(unit)
        for unit in context_units
        if str(unit.get("context_id") or "")
    }
    adjacency_out: dict[str, list[dict[str, Any]]] = defaultdict(list)
    adjacency_in: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for relation in repo_index.get("relations") or []:
        relation_type = str(relation.get("type") or "").strip().upper()
        from_id = str(relation.get("from_id") or "")
        to_id = str(relation.get("to_id") or "")
        if relation_type not in DEFAULT_ALLOWED_RELATIONS or not from_id or not to_id:
            continue
        snapshot = {"type": relation_type, "from_id": from_id, "to_id": to_id}
        adjacency_out[from_id].append(snapshot)
        adjacency_in[to_id].append(snapshot)
    return {
        "view": view,
        "repo_index": repo_index,
        "symbol_nodes": symbol_nodes,
        "file_nodes": file_nodes,
        "text_nodes": text_nodes,
        "file_node_by_path": file_node_by_path,
        "context_units": context_units,
        "context_by_id": context_by_id,
        "adjacency_out": adjacency_out,
        "adjacency_in": adjacency_in,
    }


def _node_summary(graph: dict[str, Any], node_id: str) -> dict[str, Any]:
    symbol = dict((graph.get("symbol_nodes") or {}).get(node_id) or {})
    if symbol:
        symbol["node_family"] = "symbol"
        return symbol
    file_node = dict((graph.get("file_nodes") or {}).get(node_id) or {})
    if file_node:
        file_node["node_family"] = "file"
        return file_node
    text_node = dict((graph.get("text_nodes") or {}).get(node_id) or {})
    if text_node:
        text_node["node_family"] = "text"
        return text_node
    return {"node_id": node_id, "node_family": "unknown"}


def _relation_edges(
    graph: dict[str, Any],
    node_id: str,
    *,
    relation_types: set[str],
    direction: str,
) -> list[dict[str, Any]]:
    edges: list[dict[str, Any]] = []
    if direction in {"outgoing", "both"}:
        for relation in (graph.get("adjacency_out") or {}).get(node_id, []):
            if str(relation.get("type") or "") not in relation_types:
                continue
            edges.append(
                {
                    "type": str(relation.get("type") or ""),
                    "from_id": str(relation.get("from_id") or ""),
                    "to_id": str(relation.get("to_id") or ""),
                    "traversal_direction": "outgoing",
                    "reversed": False,
                }
            )
    if direction in {"incoming", "both"}:
        for relation in (graph.get("adjacency_in") or {}).get(node_id, []):
            if str(relation.get("type") or "") not in relation_types:
                continue
            edges.append(
                {
                    "type": str(relation.get("type") or ""),
                    "from_id": str(relation.get("to_id") or ""),
                    "to_id": str(relation.get("from_id") or ""),
                    "traversal_direction": "incoming",
                    "reversed": True,
                }
            )
    return edges


def _resolve_seed_node_ids(
    graph: dict[str, Any],
    *,
    method_target: dict[str, Any],
    seed_node_ids: list[str] | None = None,
    seed_context_ids: list[str] | None = None,
) -> list[str]:
    resolved: list[str] = []
    seen: set[str] = set()
    for node_id in seed_node_ids or []:
        token = str(node_id or "").strip()
        if not token or token in seen:
            continue
        if token not in graph.get("symbol_nodes", {}) and token not in graph.get("file_nodes", {}) and token not in graph.get("text_nodes", {}):
            continue
        seen.add(token)
        resolved.append(token)
    for context_id in seed_context_ids or []:
        token = str(context_id or "").strip()
        if not token:
            continue
        context_unit = (graph.get("context_by_id") or {}).get(token) or {}
        symbol_id = str(context_unit.get("symbol_id") or "").strip()
        if symbol_id and symbol_id not in seen:
            if symbol_id in graph.get("symbol_nodes", {}) or symbol_id in graph.get("text_nodes", {}):
                seen.add(symbol_id)
                resolved.append(symbol_id)
                continue
        file_path = str(context_unit.get("file_path") or "").strip()
        file_node_id = str((graph.get("file_node_by_path") or {}).get(file_path) or "").strip()
        if file_node_id and file_node_id not in seen:
            seen.add(file_node_id)
            resolved.append(file_node_id)
    target_symbol_id = str(method_target.get("symbol_id") or "").strip()
    if not resolved and target_symbol_id:
        resolved.append(target_symbol_id)
    return resolved


def _subgoal_config(subgoal: str, relation_types: list[str] | None, direction: str | None, max_hops: int | None) -> dict[str, Any]:
    spec = dict(DEFAULT_SUBGOAL_SPECS.get(subgoal) or DEFAULT_SUBGOAL_SPECS["general_neighbors"])
    resolved_relations = _sanitize_relation_types(relation_types) or list(spec.get("relation_types") or [])
    resolved_direction = _sanitize_direction(direction or spec.get("default_direction") or "both")
    resolved_hops = _safe_int(max_hops, int(spec.get("default_max_hops") or 1), upper=4)
    return {
        "subgoal": subgoal,
        "relation_types": resolved_relations,
        "prefer_roles": _sanitize_roles(spec.get("prefer_roles") or []),
        "direction": resolved_direction,
        "max_hops": resolved_hops,
    }


def _bfs_paths(
    graph: dict[str, Any],
    *,
    seed_node_ids: list[str],
    relation_types: list[str],
    direction: str,
    max_hops: int,
) -> tuple[dict[str, int], dict[str, list[dict[str, Any]]], list[dict[str, Any]]]:
    relation_filter = set(relation_types)
    visited_depth: dict[str, int] = {}
    path_by_node: dict[str, list[dict[str, Any]]] = {}
    traversed_edges: list[dict[str, Any]] = []
    queue: deque[tuple[str, int]] = deque()
    for node_id in seed_node_ids:
        visited_depth[node_id] = 0
        path_by_node[node_id] = []
        queue.append((node_id, 0))
    seen_traversal_edges: set[str] = set()
    while queue:
        current_id, depth = queue.popleft()
        if depth >= max_hops:
            continue
        current_path = list(path_by_node.get(current_id) or [])
        for edge in _relation_edges(
            graph,
            current_id,
            relation_types=relation_filter,
            direction=direction,
        ):
            neighbor_id = str(edge.get("to_id") or "")
            if not neighbor_id:
                continue
            edge_key = f"{edge.get('from_id')}|{edge.get('type')}|{edge.get('to_id')}|{edge.get('traversal_direction')}"
            if edge_key not in seen_traversal_edges:
                seen_traversal_edges.add(edge_key)
                traversed_edges.append(edge)
            next_depth = depth + 1
            if neighbor_id in visited_depth and next_depth >= int(visited_depth.get(neighbor_id) or 0):
                continue
            visited_depth[neighbor_id] = next_depth
            path_by_node[neighbor_id] = current_path + [edge]
            queue.append((neighbor_id, next_depth))
    return visited_depth, path_by_node, traversed_edges


def _context_anchor_node_ids(graph: dict[str, Any], unit: dict[str, Any]) -> list[str]:
    anchors: list[str] = []
    symbol_id = str(unit.get("symbol_id") or "").strip()
    if symbol_id and (
        symbol_id in graph.get("symbol_nodes", {})
        or symbol_id in graph.get("text_nodes", {})
        or symbol_id in graph.get("file_nodes", {})
    ):
        anchors.append(symbol_id)
    file_path = str(unit.get("file_path") or "").strip()
    file_node_id = str((graph.get("file_node_by_path") or {}).get(file_path) or "").strip()
    if file_node_id and file_node_id not in anchors:
        anchors.append(file_node_id)
    return anchors


def _score_context_unit(
    unit: dict[str, Any],
    *,
    prefer_roles: list[str],
    visited_depth: dict[str, int],
    anchors: list[str],
    path_by_node: dict[str, list[dict[str, Any]]],
) -> tuple[float, dict[str, Any]]:
    role = str(unit.get("role") or "").strip()
    role_bonus = 0.0
    if role in prefer_roles:
        role_bonus = 0.45
    elif role == "target_method":
        role_bonus = 0.1
    min_hop = min((int(visited_depth.get(anchor) or 99) for anchor in anchors), default=99)
    hop_bonus = 1.0 / (1.0 + float(min_hop)) if min_hop < 99 else 0.0
    relation_bonus = 0.0
    best_anchor = ""
    best_path: list[dict[str, Any]] = []
    for anchor in anchors:
        path = list(path_by_node.get(anchor) or [])
        if best_anchor and len(path) >= len(best_path):
            continue
        best_anchor = anchor
        best_path = path
    relation_bonus = min(0.25, 0.05 * len(best_path))
    score = role_bonus + hop_bonus + relation_bonus
    return score, {
        "role_bonus": role_bonus,
        "hop_bonus": hop_bonus,
        "relation_bonus": relation_bonus,
        "anchor_node_id": best_anchor,
        "path": best_path,
        "hop_count": len(best_path),
    }


def inspect_graph_node(
    instance_id: str,
    *,
    method_target_id: str,
    node_id: str | None = None,
    context_id: str | None = None,
    relation_types: list[str] | None = None,
    direction: str = "both",
    limit: int = 12,
    output_root: str | Path | None = None,
) -> dict[str, Any]:
    method_target = get_method_target(instance_id, method_target_id, output_root=output_root)
    graph = _graph_runtime(instance_id, output_root=output_root)
    seed_ids = _resolve_seed_node_ids(
        graph,
        method_target=method_target,
        seed_node_ids=[str(node_id or "").strip()] if str(node_id or "").strip() else [],
        seed_context_ids=[str(context_id or "").strip()] if str(context_id or "").strip() else [],
    )
    resolved_node_id = seed_ids[0] if seed_ids else str(method_target.get("symbol_id") or "")
    relation_filter = set(_sanitize_relation_types(relation_types) or sorted(DEFAULT_ALLOWED_RELATIONS))
    resolved_direction = _sanitize_direction(direction)
    neighbor_edges = _relation_edges(
        graph,
        resolved_node_id,
        relation_types=relation_filter,
        direction=resolved_direction,
    )
    relation_histogram = Counter(str(edge.get("type") or "") for edge in neighbor_edges)
    neighbor_nodes = []
    seen_neighbor_ids: set[str] = set()
    for edge in neighbor_edges:
        neighbor_id = str(edge.get("to_id") or "")
        if not neighbor_id or neighbor_id in seen_neighbor_ids:
            continue
        seen_neighbor_ids.add(neighbor_id)
        neighbor_nodes.append(_node_summary(graph, neighbor_id))
    attached_units = []
    for unit in graph.get("context_units") or []:
        anchors = _context_anchor_node_ids(graph, unit)
        if resolved_node_id in anchors:
            attached_units.append(dict(unit))
    attached_units.sort(
        key=lambda unit: (
            str(unit.get("role") or ""),
            str(unit.get("file_path") or ""),
            int(unit.get("start_line") or 0),
        )
    )
    return {
        "instance_id": instance_id,
        "method_target_id": method_target_id,
        "resolved_node_id": resolved_node_id,
        "resolved_from_context_id": str(context_id or ""),
        "direction": resolved_direction,
        "relation_types": sorted(relation_filter),
        "node": _node_summary(graph, resolved_node_id),
        "neighbor_count": len(neighbor_nodes),
        "neighbor_nodes": neighbor_nodes[: max(_safe_int(limit, 12, upper=24), 0)],
        "neighbor_relations": neighbor_edges[: max(_safe_int(limit, 12, upper=24), 0)],
        "relation_histogram": dict(relation_histogram),
        "attached_context_units": attached_units[: max(_safe_int(limit, 12, upper=24), 0)],
    }


def graph_subgoal_search(
    instance_id: str,
    *,
    method_target_id: str,
    subgoal: str = "general_neighbors",
    seed_node_ids: list[str] | None = None,
    seed_context_ids: list[str] | None = None,
    relation_types: list[str] | None = None,
    direction: str | None = None,
    max_hops: int | None = None,
    limit: int = 12,
    output_root: str | Path | None = None,
) -> dict[str, Any]:
    method_target = get_method_target(instance_id, method_target_id, output_root=output_root)
    graph = _graph_runtime(instance_id, output_root=output_root)
    resolved_subgoal = str(subgoal or "general_neighbors").strip()
    config = _subgoal_config(resolved_subgoal, relation_types, direction, max_hops)
    resolved_seed_ids = _resolve_seed_node_ids(
        graph,
        method_target=method_target,
        seed_node_ids=seed_node_ids,
        seed_context_ids=seed_context_ids,
    )
    if not resolved_seed_ids:
        resolved_seed_ids = [str(method_target.get("symbol_id") or "")]
    visited_depth, path_by_node, traversed_edges = _bfs_paths(
        graph,
        seed_node_ids=resolved_seed_ids,
        relation_types=list(config.get("relation_types") or []),
        direction=str(config.get("direction") or "both"),
        max_hops=int(config.get("max_hops") or 1),
    )

    ranked_units: list[tuple[float, dict[str, Any], dict[str, Any]]] = []
    for unit in graph.get("context_units") or []:
        anchors = [anchor for anchor in _context_anchor_node_ids(graph, unit) if anchor in visited_depth]
        if not anchors:
            continue
        score, breakdown = _score_context_unit(
            unit,
            prefer_roles=list(config.get("prefer_roles") or []),
            visited_depth=visited_depth,
            anchors=anchors,
            path_by_node=path_by_node,
        )
        if score <= 0:
            continue
        ranked_units.append((score, dict(unit), breakdown))
    prefer_roles = set(config.get("prefer_roles") or [])
    if prefer_roles and any(str(entry[1].get("role") or "") in prefer_roles for entry in ranked_units):
        ranked_units = [
            entry
            for entry in ranked_units
            if str(entry[1].get("role") or "") in prefer_roles
        ]
    ranked_units.sort(
        key=lambda entry: (
            -float(entry[0]),
            str(entry[1].get("role") or ""),
            str(entry[1].get("file_path") or ""),
            int(entry[1].get("start_line") or 0),
        )
    )

    context_units = []
    path_traces = []
    for score, unit, breakdown in ranked_units[: max(_safe_int(limit, 12, upper=24), 0)]:
        context_units.append(unit)
        path_traces.append(
            {
                "context_id": str(unit.get("context_id") or ""),
                "role": str(unit.get("role") or ""),
                "anchor_node_id": str(breakdown.get("anchor_node_id") or ""),
                "hop_count": int(breakdown.get("hop_count") or 0),
                "score": float(score),
                "score_breakdown": {
                    "role_bonus": float(breakdown.get("role_bonus") or 0.0),
                    "hop_bonus": float(breakdown.get("hop_bonus") or 0.0),
                    "relation_bonus": float(breakdown.get("relation_bonus") or 0.0),
                },
                "path": list(breakdown.get("path") or []),
            }
        )

    visited_symbol_nodes = [
        _node_summary(graph, node_id)
        for node_id in visited_depth
        if node_id in graph.get("symbol_nodes", {})
    ]
    visited_file_nodes = [
        _node_summary(graph, node_id)
        for node_id in visited_depth
        if node_id in graph.get("file_nodes", {})
    ]
    visited_text_nodes = [
        _node_summary(graph, node_id)
        for node_id in visited_depth
        if node_id in graph.get("text_nodes", {})
    ]

    return {
        "instance_id": instance_id,
        "method_target_id": method_target_id,
        "subgoal": resolved_subgoal,
        "seed_node_ids": resolved_seed_ids,
        "seed_context_ids": _unique_list(seed_context_ids or []),
        "resolved_seed_nodes": [_node_summary(graph, node_id) for node_id in resolved_seed_ids],
        "relation_types": list(config.get("relation_types") or []),
        "prefer_roles": list(config.get("prefer_roles") or []),
        "direction": str(config.get("direction") or "both"),
        "max_hops": int(config.get("max_hops") or 1),
        "visited_symbol_nodes": visited_symbol_nodes[: max(_safe_int(limit, 12, upper=24), 0)],
        "visited_file_nodes": visited_file_nodes[: max(_safe_int(limit, 12, upper=24), 0)],
        "visited_text_nodes": visited_text_nodes[: max(_safe_int(limit, 12, upper=24), 0)],
        "relations": traversed_edges[: max(_safe_int(limit * 3, 36, upper=96), 0)],
        "path_traces": path_traces,
        "context_units": context_units,
        "frontier_summary": {
            "visited_node_count": len(visited_depth),
            "visited_symbol_count": len(visited_symbol_nodes),
            "visited_file_count": len(visited_file_nodes),
            "visited_text_count": len(visited_text_nodes),
            "relation_count": len(traversed_edges),
        },
    }


def walk_method_graph(
    instance_id: str,
    *,
    method_target_id: str,
    relation_types: list[str] | None = None,
    max_hops: int = 1,
    limit: int = 20,
    output_root: str | Path | None = None,
) -> dict[str, Any]:
    payload = graph_subgoal_search(
        instance_id,
        method_target_id=method_target_id,
        subgoal="general_neighbors",
        relation_types=relation_types,
        max_hops=max_hops,
        limit=limit,
        output_root=output_root,
    )
    return {
        "instance_id": instance_id,
        "method_target_id": method_target_id,
        "seed_symbol_id": str((payload.get("seed_node_ids") or [""])[0] or ""),
        "relation_types": list(payload.get("relation_types") or []),
        "max_hops": int(payload.get("max_hops") or 1),
        "visited_symbol_nodes": list(payload.get("visited_symbol_nodes") or []),
        "visited_file_nodes": list(payload.get("visited_file_nodes") or []),
        "visited_text_nodes": list(payload.get("visited_text_nodes") or []),
        "relations": list(payload.get("relations") or []),
        "context_units": list(payload.get("context_units") or []),
    }

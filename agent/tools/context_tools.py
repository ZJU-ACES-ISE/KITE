from __future__ import annotations

import re
from collections import defaultdict, deque
from pathlib import Path
from typing import Any

from agent.runtime.fixed_view_loader import get_method_target, load_runtime_view
from agent.runtime.retrieval_engine import (
    retrieve_context_for_instance,
    retrieve_context_for_method_target,
)
from support.defects4j_context import extract_method_name_from_signature


IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def _compact_ws(text: Any) -> str:
    return " ".join(str(text or "").split()).strip()


def _normalize_name(text: Any) -> str:
    return _compact_ws(text).lower()


def _camel_tokens(token: str) -> list[str]:
    pieces = re.findall(r"[A-Z]+(?=[A-Z][a-z]|[0-9]|$)|[A-Z]?[a-z]+|[0-9]+", str(token or ""))
    return [piece.lower() for piece in pieces if piece]


def _semantic_tokens(text: Any) -> set[str]:
    result: set[str] = set()
    for raw in IDENT_RE.findall(str(text or "")):
        normalized = raw.lower()
        if len(normalized) > 2:
            result.add(normalized)
        for piece in _camel_tokens(raw):
            if len(piece) > 2:
                result.add(piece)
    return result


def _ordered_unique(values: list[str] | None) -> list[str]:
    result: list[str] = []
    seen: set[str] = set()
    for value in values or []:
        token = _compact_ws(value)
        key = token.lower()
        if not token or key in seen:
            continue
        seen.add(key)
        result.append(token)
    return result


def _simple_class_name(class_name: str) -> str:
    token = _compact_ws(class_name)
    if "." in token:
        return token.rsplit(".", 1)[-1]
    return token


def _exact_match_boost(
    *,
    class_name: str,
    method_name: str,
    method_signature: str,
    requested_class_names: list[str],
    requested_method_names: list[str],
    requested_method_signatures: list[str],
) -> tuple[float, list[str]]:
    score = 0.0
    reasons: list[str] = []
    normalized_class = _normalize_name(class_name)
    normalized_simple_class = _normalize_name(_simple_class_name(class_name))
    normalized_method = _normalize_name(method_name)
    normalized_signature = _normalize_name(method_signature)
    requested_classes = {_normalize_name(item) for item in requested_class_names if _compact_ws(item)}
    requested_methods = {_normalize_name(item) for item in requested_method_names if _compact_ws(item)}
    requested_signatures = {_normalize_name(item) for item in requested_method_signatures if _compact_ws(item)}
    if normalized_signature and normalized_signature in requested_signatures:
        score += 120.0
        reasons.append("exact_signature")
    if normalized_method and normalized_method in requested_methods:
        score += 90.0
        reasons.append("exact_method")
    if normalized_class and (normalized_class in requested_classes or normalized_simple_class in requested_classes):
        score += 55.0
        reasons.append("exact_class")
    return score, reasons


def _semantic_match_boost(
    *,
    class_name: str,
    method_name: str,
    method_signature: str,
    snippet_text: str,
    semantic_hint: str,
) -> tuple[float, list[str]]:
    hint_tokens = _semantic_tokens(semantic_hint)
    if not hint_tokens:
        return 0.0, []
    score = 0.0
    reasons: list[str] = []
    name_tokens = _semantic_tokens(" ".join([class_name, method_name, method_signature]))
    snippet_tokens = _semantic_tokens(str(snippet_text or "")[:1000])
    name_overlap = len(hint_tokens & name_tokens)
    snippet_overlap = len(hint_tokens & snippet_tokens)
    if name_overlap > 0:
        score += 14.0 + float(name_overlap * 6)
        reasons.append(f"name_overlap:{name_overlap}")
    if snippet_overlap > 0:
        score += 8.0 + float(min(snippet_overlap, 8) * 2)
        reasons.append(f"snippet_overlap:{snippet_overlap}")
    return score, reasons


def retrieve_context(
    instance_id: str,
    *,
    purpose: str = "injection_planning",
    method_target_id: str | None = None,
    target_selector: dict[str, Any] | None = None,
    essential_query: str = "",
    extra_requirements: list[str] | None = None,
    constraints: dict[str, Any] | None = None,
    budget: dict[str, Any] | None = None,
    output_root: str | Path | None = None,
    prefer_ast: bool = False,
) -> tuple[dict[str, Any], Path]:
    if method_target_id:
        return retrieve_context_for_method_target(
            instance_id,
            method_target_id,
            purpose=purpose,
            essential_query=essential_query,
            extra_requirements=extra_requirements,
            constraints=constraints,
            budget=budget,
            output_root=output_root,
            prefer_ast=prefer_ast,
        )
    return retrieve_context_for_instance(
        instance_id,
        purpose=purpose,
        target_selector=target_selector,
        essential_query=essential_query,
        extra_requirements=extra_requirements,
        constraints=constraints,
        budget=budget,
        output_root=output_root,
        prefer_ast=prefer_ast,
    )


def expand_same_class(
    instance_id: str,
    method_target_id: str,
    *,
    method_names: list[str] | None = None,
    method_signatures: list[str] | None = None,
    semantic_hint: str = "",
    limit: int = 8,
    output_root: str | Path | None = None,
) -> dict[str, Any]:
    target = get_method_target(instance_id, method_target_id, output_root=output_root)
    view = load_runtime_view(instance_id, output_root=output_root)
    context_units = list((view.get("runtime_repo_context_index") or {}).get("context_units") or [])
    siblings = [
        unit
        for unit in context_units
        if str(unit.get("file_path") or "") == str(target.get("file_path") or "")
        and str(unit.get("class_name") or "") == str(target.get("class_name") or "")
        and str(unit.get("role") or "") in {"target_method", "sibling_method"}
        and str(unit.get("method_signature") or "") != str(target.get("method_signature") or "")
    ]
    requested_method_names = _ordered_unique(method_names)
    requested_method_signatures = _ordered_unique(method_signatures)
    semantic_text = _compact_ws(semantic_hint)
    ranked_siblings: list[tuple[float, dict[str, Any]]] = []
    exact_match_count = 0
    for unit in siblings:
        signature = str(unit.get("method_signature") or "")
        method_name = extract_method_name_from_signature(signature)
        exact_score, exact_reasons = _exact_match_boost(
            class_name=str(unit.get("class_name") or ""),
            method_name=method_name,
            method_signature=signature,
            requested_class_names=[],
            requested_method_names=requested_method_names,
            requested_method_signatures=requested_method_signatures,
        )
        semantic_score, semantic_reasons = _semantic_match_boost(
            class_name=str(unit.get("class_name") or ""),
            method_name=method_name,
            method_signature=signature,
            snippet_text=str(unit.get("snippet_text") or ""),
            semantic_hint=semantic_text,
        )
        score = exact_score + semantic_score
        if exact_score > 0:
            exact_match_count += 1
        if requested_method_names or requested_method_signatures or semantic_text:
            score += 2.0
        ranked_unit = dict(unit)
        ranked_unit["_match_meta"] = {
            "method_name": method_name,
            "exact_reasons": exact_reasons,
            "semantic_reasons": semantic_reasons,
            "score": score,
        }
        ranked_siblings.append((score, ranked_unit))
    ranked_siblings.sort(
        key=lambda item: (
            -item[0],
            int(item[1].get("start_line") or 0),
            str(item[1].get("method_signature") or ""),
        )
    )
    selected = [item for _, item in ranked_siblings[: max(int(limit), 0)]]
    match_mode = "line_order_fallback"
    if requested_method_names or requested_method_signatures:
        match_mode = "exact_or_semantic_fallback"
    elif semantic_text:
        match_mode = "semantic_rerank"
    return {
        "instance_id": instance_id,
        "method_target_id": method_target_id,
        "target_method_signature": target.get("method_signature"),
        "resolution": {
            "requested_method_names": requested_method_names,
            "requested_method_signatures": requested_method_signatures,
            "semantic_hint": semantic_text,
            "candidate_count": len(siblings),
            "exact_match_count": exact_match_count,
            "match_mode": match_mode,
        },
        "sibling_methods": selected,
    }


def get_related_tests(
    instance_id: str,
    method_target_id: str,
    *,
    class_names: list[str] | None = None,
    method_names: list[str] | None = None,
    method_signatures: list[str] | None = None,
    semantic_hint: str = "",
    limit: int = 8,
    output_root: str | Path | None = None,
) -> dict[str, Any]:
    target = get_method_target(instance_id, method_target_id, output_root=output_root)
    view = load_runtime_view(instance_id, output_root=output_root)
    runtime_repo_context_index = view.get("runtime_repo_context_index") or {}
    target_symbol_id = str(target.get("symbol_id") or "")
    directly_linked_ids: set[str] = set()
    for relation in runtime_repo_context_index.get("relations") or []:
        relation_type = str(relation.get("type") or "")
        from_id = str(relation.get("from_id") or "")
        to_id = str(relation.get("to_id") or "")
        if relation_type == "TESTED_BY" and from_id == target_symbol_id and to_id:
            directly_linked_ids.add(to_id)
        if relation_type == "TESTS" and to_id == target_symbol_id and from_id:
            directly_linked_ids.add(from_id)
    all_units_by_identity: dict[tuple[str, str, str, int, int], dict[str, Any]] = {}
    for unit in runtime_repo_context_index.get("context_units") or []:
        if unit.get("role") != "relevant_test":
            continue
        key = (
            str(unit.get("file_path") or ""),
            str(unit.get("class_name") or ""),
            str(unit.get("method_signature") or ""),
            int(unit.get("start_line") or 0),
            int(unit.get("end_line") or 0),
        )
        if key not in all_units_by_identity:
            all_units_by_identity[key] = dict(unit)
    requested_class_names = _ordered_unique(class_names)
    requested_method_names = _ordered_unique(method_names)
    requested_method_signatures = _ordered_unique(method_signatures)
    semantic_text = _compact_ws(semantic_hint)
    ranked_units: list[tuple[float, dict[str, Any]]] = []
    exact_match_count = 0
    method_level_candidate_count = 0
    for unit in all_units_by_identity.values():
        symbol_id = str(unit.get("symbol_id") or "")
        method_signature = str(unit.get("method_signature") or "")
        method_name = extract_method_name_from_signature(method_signature)
        if method_signature:
            method_level_candidate_count += 1
        exact_score, exact_reasons = _exact_match_boost(
            class_name=str(unit.get("class_name") or ""),
            method_name=method_name,
            method_signature=method_signature,
            requested_class_names=requested_class_names,
            requested_method_names=requested_method_names,
            requested_method_signatures=requested_method_signatures,
        )
        semantic_score, semantic_reasons = _semantic_match_boost(
            class_name=str(unit.get("class_name") or ""),
            method_name=method_name,
            method_signature=method_signature,
            snippet_text=str(unit.get("snippet_text") or ""),
            semantic_hint=semantic_text,
        )
        score = exact_score + semantic_score
        if symbol_id and symbol_id in directly_linked_ids:
            score += 32.0
        else:
            score += 6.0
        if method_signature:
            score += 5.0
        elif requested_method_names or requested_method_signatures or semantic_text:
            score -= 12.0
        if exact_score > 0:
            exact_match_count += 1
        ranked_unit = dict(unit)
        ranked_unit["_match_meta"] = {
            "method_name": method_name,
            "exact_reasons": exact_reasons,
            "semantic_reasons": semantic_reasons,
            "score": score,
            "direct_test_link": bool(symbol_id and symbol_id in directly_linked_ids),
        }
        ranked_units.append((score, ranked_unit))
    ranked_units.sort(
        key=lambda item: (
            -item[0],
            0 if str(item[1].get("method_signature") or "") else 1,
            str(item[1].get("file_path") or ""),
            int(item[1].get("start_line") or 0),
        )
    )
    selected = [item for _, item in ranked_units[: max(int(limit), 0)]]
    match_mode = "legacy_fallback"
    if requested_class_names or requested_method_names or requested_method_signatures:
        match_mode = "exact_or_semantic_fallback"
    elif semantic_text:
        match_mode = "semantic_rerank"
    return {
        "instance_id": instance_id,
        "method_target_id": method_target_id,
        "target_method_signature": target.get("method_signature"),
        "resolution": {
            "requested_class_names": requested_class_names,
            "requested_method_names": requested_method_names,
            "requested_method_signatures": requested_method_signatures,
            "semantic_hint": semantic_text,
            "candidate_count": len(all_units_by_identity),
            "method_level_candidate_count": method_level_candidate_count,
            "exact_match_count": exact_match_count,
            "direct_linked_test_symbol_count": len(directly_linked_ids),
            "match_mode": match_mode,
        },
        "tests": selected,
    }


def expand_text_context(
    instance_id: str,
    *,
    text_node_id: str | None = None,
    context_id: str | None = None,
    hops: int = 1,
    output_root: str | Path | None = None,
) -> dict[str, Any]:
    view = load_runtime_view(instance_id, output_root=output_root)
    runtime_repo_context_index = view.get("runtime_repo_context_index") or {}
    text_nodes = {
        str(node.get("node_id") or ""): dict(node)
        for node in runtime_repo_context_index.get("text_nodes") or []
        if str(node.get("node_id") or "")
    }
    if context_id and not text_node_id:
        for unit in runtime_repo_context_index.get("context_units") or []:
            if str(unit.get("context_id") or "") == context_id:
                candidate = str(unit.get("symbol_id") or "")
                if candidate in text_nodes:
                    text_node_id = candidate
                    break
    if not text_node_id or text_node_id not in text_nodes:
        raise KeyError("A valid text_node_id or context_id is required for text expansion.")
    adjacency: dict[str, set[str]] = defaultdict(set)
    for relation in runtime_repo_context_index.get("relations") or []:
        if str(relation.get("type") or "") != "NEXT_CHUNK":
            continue
        from_id = str(relation.get("from_id") or "")
        to_id = str(relation.get("to_id") or "")
        if from_id in text_nodes and to_id in text_nodes:
            adjacency[from_id].add(to_id)
            adjacency[to_id].add(from_id)
    visited = {text_node_id}
    queue: deque[tuple[str, int]] = deque([(text_node_id, 0)])
    while queue:
        current_id, depth = queue.popleft()
        if depth >= max(int(hops), 0):
            continue
        for next_id in adjacency.get(current_id, set()):
            if next_id in visited:
                continue
            visited.add(next_id)
            queue.append((next_id, depth + 1))
    expanded_nodes = [text_nodes[node_id] for node_id in visited]
    expanded_nodes.sort(
        key=lambda item: (
            str(item.get("file_path") or ""),
            int(item.get("chunk_index") or 0),
            int(item.get("start_line") or 0),
        )
    )
    related_units = [
        dict(unit)
        for unit in runtime_repo_context_index.get("context_units") or []
        if str(unit.get("symbol_id") or "") in visited
    ]
    related_units.sort(
        key=lambda item: (
            str(item.get("file_path") or ""),
            int(item.get("chunk_index") or 0),
            int(item.get("start_line") or 0),
        )
    )
    return {
        "instance_id": instance_id,
        "seed_text_node_id": text_node_id,
        "hops": max(int(hops), 0),
        "text_nodes": expanded_nodes,
        "context_units": related_units,
    }

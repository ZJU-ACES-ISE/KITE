from __future__ import annotations

from pathlib import Path
from typing import Any

from agent.injector.types import ContextItem, TargetHandle, compact_ws
from agent.target_context.cross_class import retrieve_cross_class_context
from agent.runtime.fixed_view_loader import load_runtime_view
from agent.tools.context_tools import expand_same_class, expand_text_context, get_related_tests, retrieve_context
from agent.tools.graph_tools import graph_subgoal_search, inspect_graph_node, walk_method_graph
from agent.tools.memory_tools import (
    list_memory_hotspots,
    list_memory_items,
    list_memory_queries,
    list_memory_trails,
    summarize_working_memory,
)


ALLOWED_GRAPH_RELATIONS = [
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
]

ALLOWED_GRAPH_SUBGOALS = [
    "general_neighbors",
    "same_class_collaborators",
    "cross_class_collaborators",
    "related_tests",
    "documentation",
    "class_structure",
]


def target_context_item(target_handle: TargetHandle) -> ContextItem:
    return ContextItem(
        context_id=f"ctx:target:{target_handle.method_target_id}",
        role="target_method",
        file_path=target_handle.file_path,
        class_name=target_handle.class_name,
        method_signature=target_handle.method_signature,
        start_line=target_handle.start_line,
        end_line=target_handle.end_line,
        snippet_text=target_handle.method_source,
        symbol_id=target_handle.method_target_id,
        file_kind="java_method",
        source="target_handle",
        source_tool="target_context_base",
        retrieval_round=0,
        metadata={},
    )


def merge_context_items(
    target_handle: TargetHandle,
    items: list[ContextItem],
    units: list[dict[str, Any]],
    *,
    source_tool: str,
    retrieval_round: int,
) -> tuple[int, list[str]]:
    existing = {item.identity() for item in items}
    added_count = 0
    added_ids: list[str] = []
    for unit in units:
        context_item = ContextItem.from_runtime_unit(
            unit,
            source_tool=source_tool,
            retrieval_round=retrieval_round,
        )
        if not context_item.role:
            continue
        if (
            context_item.role == "target_method"
            and context_item.file_path == target_handle.file_path
            and context_item.class_name == target_handle.class_name
            and compact_ws(context_item.method_signature) == compact_ws(target_handle.method_signature)
        ):
            continue
        identity = context_item.identity()
        if identity in existing:
            continue
        existing.add(identity)
        items.append(context_item)
        added_count += 1
        if context_item.context_id or context_item.symbol_id:
            added_ids.append(context_item.context_id or context_item.symbol_id)
    items.sort(
        key=lambda item: (
            item.file_path,
            item.start_line,
            item.role,
            item.context_id,
        )
    )
    return added_count, added_ids


def context_counts(items: list[ContextItem]) -> dict[str, int]:
    counts = {
        "same_class": 0,
        "cross_class": 0,
        "relevant_test": 0,
        "readme_text": 0,
    }
    for item in items:
        if item.role == "sibling_method":
            counts["same_class"] += 1
        elif item.role == "cross_class_method":
            counts["cross_class"] += 1
        elif item.role == "relevant_test":
            counts["relevant_test"] += 1
        elif item.role == "readme_text":
            counts["readme_text"] += 1
    counts["related_tests"] = counts["relevant_test"]
    counts["total"] = len(items)
    return counts


def context_summary(
    items: list[ContextItem],
    *,
    max_items_per_role: int = 3,
    max_snippet_chars: int = 220,
) -> dict[str, Any]:
    counts = context_counts(items)
    previews: dict[str, list[dict[str, Any]]] = {}
    for item in items:
        previews.setdefault(item.role, [])
        if len(previews[item.role]) >= max(int(max_items_per_role), 0):
            continue
        previews[item.role].append(
            {
                "context_id": item.context_id,
                "label": item.short_label(),
                "file_path": item.file_path,
                "class_name": item.class_name,
                "method_signature": item.method_signature,
                "start_line": item.start_line,
                "end_line": item.end_line,
                "source_tool": item.source_tool,
                "retrieval_round": item.retrieval_round,
                "snippet_preview": " ".join(str(item.snippet_text or "").split())[: max(int(max_snippet_chars), 0)],
            }
        )
    return {
        "counts": counts,
        "previews": previews,
    }


def available_context_counts(
    target_handle: TargetHandle,
    *,
    output_root: str | Path | None = None,
) -> dict[str, int]:
    runtime_view = load_runtime_view(target_handle.instance_id, output_root=output_root)
    runtime_repo_context_index = runtime_view.get("runtime_repo_context_index") or {}
    counts = {
        "same_class": 0,
        "cross_class": 0,
        "relevant_test": 0,
        "readme_text": 0,
    }
    for unit in runtime_repo_context_index.get("context_units") or []:
        role = str(unit.get("role") or "")
        if (
            role == "sibling_method"
            and str(unit.get("file_path") or "") == target_handle.file_path
            and str(unit.get("class_name") or "") == target_handle.class_name
            and compact_ws(str(unit.get("method_signature") or "")) != compact_ws(target_handle.method_signature)
        ):
            counts["same_class"] += 1
        elif role == "cross_class_method":
            counts["cross_class"] += 1
        elif role == "relevant_test":
            counts["relevant_test"] += 1
        elif role == "readme_text":
            counts["readme_text"] += 1
    counts["related_tests"] = counts["relevant_test"]
    return counts


def text_context_seed_ids(items: list[ContextItem]) -> list[str]:
    result: list[str] = []
    seen: set[str] = set()
    for item in items:
        if item.role != "readme_text":
            continue
        token = item.context_id or item.symbol_id
        if not token or token in seen:
            continue
        seen.add(token)
        result.append(token)
    return result


def build_tool_catalog() -> list[dict[str, Any]]:
    return [
        {
            "tool_name": "expand_cross_class",
            "description": "Pull fixed-version methods from project-local foreign production classes referenced by the target method. Do not request Java/JDK, third-party library, DOM/JUnit, or keyword-like classes; mention those only in semantic_hint.",
            "allowed_kwargs": {
                "class_names": ["fqcn_or_simple_name"],
                "receiver_names": ["target_receiver_name"],
                "method_names": ["called_method_name"],
                "semantic_hint": "string",
                "limit": "int<=10",
            },
        },
        {
            "tool_name": "retrieve_context",
            "description": "Broad fixed-only retrieval over working memory plus runtime repo context. Best when you need a mixed set of sibling methods, tests, and documentation in one shot.",
            "allowed_kwargs": {
                "essential_query": "string",
                "extra_requirements": ["same_class", "relevant_test", "readme_text", "target_method"],
                "constraints": "object",
                "budget": "object",
                "prefer_ast": "boolean",
            },
        },
        {
            "tool_name": "expand_same_class",
            "description": "Pull sibling methods from the same class as the target method. Prefer exact same-class methods when method names or signatures are supplied; otherwise fall back to semantic rerank and then broad sibling expansion.",
            "allowed_kwargs": {
                "method_names": ["same_class_method_name"],
                "method_signatures": ["same_class_method_signature"],
                "semantic_hint": "string",
                "limit": "int<=12",
            },
        },
        {
            "tool_name": "get_related_tests",
            "description": "Pull related tests from the fixed checkout linked to the target method. Prefer exact test classes or methods when hints are supplied; otherwise fall back to semantic rerank and then broad related-test expansion.",
            "allowed_kwargs": {
                "class_names": ["test_class_name_or_fqcn"],
                "method_names": ["test_method_name"],
                "method_signatures": ["test_method_signature"],
                "semantic_hint": "string",
                "limit": "int<=12",
            },
        },
        {
            "tool_name": "walk_method_graph",
            "description": "Legacy broad graph walk around the target method. Prefer graph_subgoal_search or inspect_graph_node when you have a specific graph question.",
            "allowed_kwargs": {
                "relation_types": ALLOWED_GRAPH_RELATIONS,
                "max_hops": "int<=3",
                "limit": "int<=16",
            },
        },
        {
            "tool_name": "inspect_graph_node",
            "description": "Inspect one concrete graph node or one already collected context item, including neighbor relation histogram and attached context units.",
            "allowed_kwargs": {
                "node_id": "graph_node_id",
                "context_id": "existing_context_id",
                "relation_types": ALLOWED_GRAPH_RELATIONS,
                "direction": ["incoming", "outgoing", "both"],
                "limit": "int<=16",
            },
        },
        {
            "tool_name": "graph_subgoal_search",
            "description": "Navigate the runtime relation graph toward a concrete subgoal, using explicit seeds and subgoal-specific relation presets instead of a blind BFS.",
            "allowed_kwargs": {
                "subgoal": ALLOWED_GRAPH_SUBGOALS,
                "seed_context_ids": ["existing_context_id"],
                "seed_node_ids": ["graph_node_id"],
                "relation_types": ALLOWED_GRAPH_RELATIONS,
                "direction": ["incoming", "outgoing", "both"],
                "max_hops": "int<=4",
                "limit": "int<=16",
            },
        },
        {
            "tool_name": "expand_text_context",
            "description": "Expand repository text/document chunks around a previously collected readme_text item. Use only after text seed candidates exist.",
            "allowed_kwargs": {
                "context_id": "existing_readme_context_id",
                "text_node_id": "existing_text_node_id",
                "hops": "int<=2",
            },
        },
        {
            "tool_name": "list_memory_items",
            "description": "Inspect the highest-hit working-memory items already seen for this instance.",
            "allowed_kwargs": {
                "purpose": "string",
                "role": "string",
                "limit": "int<=12",
            },
        },
        {
            "tool_name": "list_memory_queries",
            "description": "Inspect recent working-memory queries for this instance.",
            "allowed_kwargs": {
                "purpose": "string",
                "limit": "int<=12",
            },
        },
        {
            "tool_name": "list_memory_hotspots",
            "description": "Inspect navigation-oriented working-memory hotspots such as reusable seed nodes, file/class hotspots, co-access pairs, and recurring retrieval gaps.",
            "allowed_kwargs": {
                "scope": ["seed_node", "symbol", "file", "class", "role", "gap", "coaccess", "requirement"],
                "limit": "int<=16",
            },
        },
        {
            "tool_name": "list_memory_trails",
            "description": "Inspect recent retrieval trails from working memory, including selected roles, selected files, and prior query intents.",
            "allowed_kwargs": {
                "purpose": "string",
                "limit": "int<=16",
            },
        },
        {
            "tool_name": "summarize_working_memory",
            "description": "Return a compact summary of working-memory coverage plus navigation-state hotspots, reusable seeds, and recurring gap patterns.",
            "allowed_kwargs": {},
        },
    ]


def _safe_int(value: Any, default: int, *, lower: int = 0, upper: int | None = None) -> int:
    try:
        resolved = int(value)
    except (TypeError, ValueError):
        resolved = int(default)
    resolved = max(resolved, lower)
    if upper is not None:
        resolved = min(resolved, upper)
    return resolved


def _sanitize_relation_types(values: Any) -> list[str]:
    result: list[str] = []
    seen: set[str] = set()
    for value in values or []:
        token = str(value or "").strip().upper()
        if token not in ALLOWED_GRAPH_RELATIONS or token in seen:
            continue
        seen.add(token)
        result.append(token)
    return result


def _sanitize_requirements(values: Any) -> list[str]:
    allowed = {"same_class", "relevant_test", "readme_text", "target_method"}
    result: list[str] = []
    seen: set[str] = set()
    for value in values or []:
        token = str(value or "").strip()
        if token not in allowed or token in seen:
            continue
        seen.add(token)
        result.append(token)
    return result


def _sanitize_graph_subgoal(value: Any) -> str:
    token = str(value or "general_neighbors").strip()
    if token not in ALLOWED_GRAPH_SUBGOALS:
        return "general_neighbors"
    return token


def _sanitize_graph_direction(value: Any) -> str:
    token = str(value or "both").strip().lower()
    if token not in {"incoming", "outgoing", "both"}:
        return "both"
    return token


def execute_tool_request(
    request: dict[str, Any],
    *,
    target_handle: TargetHandle,
    accumulated_items: list[ContextItem],
    output_root: str | Path | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    tool_name = str(request.get("tool_name") or "").strip()
    kwargs = dict(request.get("kwargs") or {})

    if tool_name == "retrieve_context":
        extra_requirements = _sanitize_requirements(kwargs.get("extra_requirements"))
        constraints = dict(kwargs.get("constraints") or {})
        constraints.setdefault("fixed_only", True)
        constraints.setdefault("minimum_execution_unit", "method")
        constraints.setdefault("disallow_forbidden_runtime_sources", True)
        budget = dict(kwargs.get("budget") or {})
        if not budget:
            budget = {"max_context_units": 10, "max_chars": 12000}
        package, output_path = retrieve_context(
            target_handle.instance_id,
            purpose=str(kwargs.get("purpose") or "injection_planning"),
            method_target_id=target_handle.method_target_id,
            essential_query=str(kwargs.get("essential_query") or "").strip(),
            extra_requirements=extra_requirements,
            constraints=constraints,
            budget=budget,
            output_root=output_root,
            prefer_ast=bool(kwargs.get("prefer_ast", False)),
        )
        return [dict(unit) for unit in package.get("context_units") or []], {
            "tool_name": tool_name,
            "selected_units": len(package.get("context_units") or []),
            "retrieval_output_path": str(output_path),
            "stats": dict(package.get("stats") or {}),
            "resolved_kwargs": {
                "essential_query": str(kwargs.get("essential_query") or "").strip(),
                "extra_requirements": extra_requirements,
                "constraints": constraints,
                "budget": budget,
                "prefer_ast": bool(kwargs.get("prefer_ast", False)),
            },
        }

    if tool_name == "expand_cross_class":
        limit = _safe_int(kwargs.get("limit"), 4, upper=10)
        class_names = [str(item or "").strip() for item in kwargs.get("class_names") or [] if str(item or "").strip()]
        receiver_names = [str(item or "").strip() for item in kwargs.get("receiver_names") or [] if str(item or "").strip()]
        method_names = [str(item or "").strip() for item in kwargs.get("method_names") or [] if str(item or "").strip()]
        semantic_hint = str(kwargs.get("semantic_hint") or "").strip()
        payload = retrieve_cross_class_context(
            target_handle,
            class_names=class_names or None,
            receiver_names=receiver_names or None,
            semantic_hint=semantic_hint,
            method_names=method_names or None,
            limit=limit,
            output_root=output_root,
        )
        units = [dict(unit) for unit in payload.get("context_units") or []]
        return units, {
            "tool_name": tool_name,
            "selected_units": len(units),
            "cross_class_hints": [dict(item) for item in payload.get("cross_class_hints") or []],
            "skipped_cross_class_hints": [dict(item) for item in payload.get("skipped_cross_class_hints") or []],
            "resolved_kwargs": {
                "class_names": class_names,
                "receiver_names": receiver_names,
                "method_names": method_names,
                "semantic_hint": semantic_hint,
                "limit": limit,
            },
        }

    if tool_name == "expand_same_class":
        limit = _safe_int(kwargs.get("limit"), 4, upper=12)
        method_names = [str(item or "").strip() for item in kwargs.get("method_names") or [] if str(item or "").strip()]
        method_signatures = [str(item or "").strip() for item in kwargs.get("method_signatures") or [] if str(item or "").strip()]
        semantic_hint = str(kwargs.get("semantic_hint") or "").strip()
        payload = expand_same_class(
            target_handle.instance_id,
            target_handle.method_target_id,
            method_names=method_names or None,
            method_signatures=method_signatures or None,
            semantic_hint=semantic_hint,
            limit=limit,
            output_root=output_root,
        )
        units = [dict(unit) for unit in payload.get("sibling_methods") or []]
        return units, {
            "tool_name": tool_name,
            "selected_units": len(units),
            "resolved_kwargs": {
                "method_names": method_names,
                "method_signatures": method_signatures,
                "semantic_hint": semantic_hint,
                "limit": limit,
            },
            "resolution": dict(payload.get("resolution") or {}),
        }

    if tool_name == "get_related_tests":
        limit = _safe_int(kwargs.get("limit"), 4, upper=12)
        class_names = [str(item or "").strip() for item in kwargs.get("class_names") or [] if str(item or "").strip()]
        method_names = [str(item or "").strip() for item in kwargs.get("method_names") or [] if str(item or "").strip()]
        method_signatures = [str(item or "").strip() for item in kwargs.get("method_signatures") or [] if str(item or "").strip()]
        semantic_hint = str(kwargs.get("semantic_hint") or "").strip()
        payload = get_related_tests(
            target_handle.instance_id,
            target_handle.method_target_id,
            class_names=class_names or None,
            method_names=method_names or None,
            method_signatures=method_signatures or None,
            semantic_hint=semantic_hint,
            limit=limit,
            output_root=output_root,
        )
        units = [dict(unit) for unit in payload.get("tests") or []]
        return units, {
            "tool_name": tool_name,
            "selected_units": len(units),
            "resolved_kwargs": {
                "class_names": class_names,
                "method_names": method_names,
                "method_signatures": method_signatures,
                "semantic_hint": semantic_hint,
                "limit": limit,
            },
            "resolution": dict(payload.get("resolution") or {}),
        }

    if tool_name == "walk_method_graph":
        relation_types = _sanitize_relation_types(kwargs.get("relation_types")) or list(ALLOWED_GRAPH_RELATIONS)
        max_hops = _safe_int(kwargs.get("max_hops"), 1, upper=3)
        limit = _safe_int(kwargs.get("limit"), 6, upper=16)
        payload = walk_method_graph(
            target_handle.instance_id,
            target_handle.method_target_id,
            relation_types=relation_types,
            max_hops=max_hops,
            limit=limit,
            output_root=output_root,
        )
        units = [dict(unit) for unit in payload.get("context_units") or []]
        return units, {
            "tool_name": tool_name,
            "selected_units": len(units),
            "visited_symbol_nodes": len(payload.get("visited_symbol_nodes") or []),
            "visited_text_nodes": len(payload.get("visited_text_nodes") or []),
            "relations": len(payload.get("relations") or []),
            "resolved_kwargs": {
                "relation_types": relation_types,
                "max_hops": max_hops,
                "limit": limit,
            },
        }

    if tool_name == "inspect_graph_node":
        relation_types = _sanitize_relation_types(kwargs.get("relation_types")) or list(ALLOWED_GRAPH_RELATIONS)
        direction = _sanitize_graph_direction(kwargs.get("direction"))
        limit = _safe_int(kwargs.get("limit"), 8, upper=16)
        node_id = str(kwargs.get("node_id") or "").strip() or None
        context_id = str(kwargs.get("context_id") or "").strip() or None
        payload = inspect_graph_node(
            target_handle.instance_id,
            target_handle.method_target_id,
            node_id=node_id,
            context_id=context_id,
            relation_types=relation_types,
            direction=direction,
            limit=limit,
            output_root=output_root,
        )
        return [], {
            "tool_name": tool_name,
            "selected_units": 0,
            "graph_inspection": dict(payload),
            "resolved_kwargs": {
                "node_id": node_id or "",
                "context_id": context_id or "",
                "relation_types": relation_types,
                "direction": direction,
                "limit": limit,
            },
        }

    if tool_name == "graph_subgoal_search":
        relation_types = _sanitize_relation_types(kwargs.get("relation_types"))
        direction = _sanitize_graph_direction(kwargs.get("direction"))
        max_hops = _safe_int(kwargs.get("max_hops"), 2, upper=4)
        limit = _safe_int(kwargs.get("limit"), 8, upper=16)
        subgoal = _sanitize_graph_subgoal(kwargs.get("subgoal"))
        seed_context_ids = [
            str(item or "").strip()
            for item in kwargs.get("seed_context_ids") or []
            if str(item or "").strip()
        ]
        seed_node_ids = [
            str(item or "").strip()
            for item in kwargs.get("seed_node_ids") or []
            if str(item or "").strip()
        ]
        payload = graph_subgoal_search(
            target_handle.instance_id,
            target_handle.method_target_id,
            subgoal=subgoal,
            seed_node_ids=seed_node_ids,
            seed_context_ids=seed_context_ids,
            relation_types=relation_types or None,
            direction=direction,
            max_hops=max_hops,
            limit=limit,
            output_root=output_root,
        )
        units = [dict(unit) for unit in payload.get("context_units") or []]
        return units, {
            "tool_name": tool_name,
            "selected_units": len(units),
            "graph_subgoal": subgoal,
            "visited_symbol_nodes": len(payload.get("visited_symbol_nodes") or []),
            "visited_file_nodes": len(payload.get("visited_file_nodes") or []),
            "visited_text_nodes": len(payload.get("visited_text_nodes") or []),
            "relations": len(payload.get("relations") or []),
            "path_traces": len(payload.get("path_traces") or []),
            "resolved_kwargs": {
                "subgoal": subgoal,
                "seed_context_ids": seed_context_ids,
                "seed_node_ids": seed_node_ids,
                "relation_types": list(payload.get("relation_types") or []),
                "direction": str(payload.get("direction") or direction),
                "max_hops": int(payload.get("max_hops") or max_hops),
                "limit": limit,
            },
        }

    if tool_name == "expand_text_context":
        hops = _safe_int(kwargs.get("hops"), 1, upper=2)
        candidate_context_id = str(kwargs.get("context_id") or "").strip()
        candidate_text_node_id = str(kwargs.get("text_node_id") or "").strip()
        if not candidate_context_id and not candidate_text_node_id:
            seeds = text_context_seed_ids(accumulated_items)
            if seeds:
                candidate_context_id = seeds[0]
        if not candidate_context_id and not candidate_text_node_id:
            return [], {
                "tool_name": tool_name,
                "selected_units": 0,
                "skipped": True,
                "reason": "no_text_seed_available",
                "resolved_kwargs": {"hops": hops},
            }
        payload = expand_text_context(
            target_handle.instance_id,
            text_node_id=candidate_text_node_id or None,
            context_id=candidate_context_id or None,
            hops=hops,
            output_root=output_root,
        )
        units = [dict(unit) for unit in payload.get("context_units") or []]
        return units, {
            "tool_name": tool_name,
            "selected_units": len(units),
            "resolved_kwargs": {
                "context_id": candidate_context_id,
                "text_node_id": candidate_text_node_id,
                "hops": hops,
            },
        }

    if tool_name == "list_memory_items":
        limit = _safe_int(kwargs.get("limit"), 8, upper=12)
        purpose = str(kwargs.get("purpose") or "injection_planning").strip() or None
        role = str(kwargs.get("role") or "").strip() or None
        payload = list_memory_items(
            target_handle.instance_id,
            purpose=purpose,
            role=role,
            limit=limit,
            output_root=output_root,
        )
        return [dict(item) for item in payload], {
            "tool_name": tool_name,
            "selected_units": len(payload),
            "resolved_kwargs": {
                "purpose": purpose or "",
                "role": role or "",
                "limit": limit,
            },
        }

    if tool_name == "list_memory_queries":
        limit = _safe_int(kwargs.get("limit"), 8, upper=12)
        purpose = str(kwargs.get("purpose") or "injection_planning").strip() or None
        payload = list_memory_queries(
            target_handle.instance_id,
            purpose=purpose,
            limit=limit,
            output_root=output_root,
        )
        return [], {
            "tool_name": tool_name,
            "selected_units": 0,
            "memory_queries": [dict(item) for item in payload],
            "resolved_kwargs": {
                "purpose": purpose or "",
                "limit": limit,
            },
        }

    if tool_name == "list_memory_hotspots":
        limit = _safe_int(kwargs.get("limit"), 8, upper=16)
        scope = str(kwargs.get("scope") or "seed_node").strip() or "seed_node"
        payload = list_memory_hotspots(
            target_handle.instance_id,
            scope=scope,
            limit=limit,
            output_root=output_root,
        )
        return [], {
            "tool_name": tool_name,
            "selected_units": 0,
            "memory_hotspots": [dict(item) for item in payload],
            "resolved_kwargs": {
                "scope": scope,
                "limit": limit,
            },
        }

    if tool_name == "list_memory_trails":
        limit = _safe_int(kwargs.get("limit"), 8, upper=16)
        purpose = str(kwargs.get("purpose") or "").strip() or None
        payload = list_memory_trails(
            target_handle.instance_id,
            purpose=purpose,
            limit=limit,
            output_root=output_root,
        )
        return [], {
            "tool_name": tool_name,
            "selected_units": 0,
            "memory_trails": [dict(item) for item in payload],
            "resolved_kwargs": {
                "purpose": purpose or "",
                "limit": limit,
            },
        }

    if tool_name == "summarize_working_memory":
        payload = summarize_working_memory(
            target_handle.instance_id,
            output_root=output_root,
        )
        return [], {
            "tool_name": tool_name,
            "selected_units": 0,
            "working_memory_summary": dict(payload),
            "resolved_kwargs": {},
        }

    raise KeyError(f"Unsupported target-context retrieval tool: {tool_name}")

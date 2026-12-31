from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from skill_library_v2.common import write_json

from agent.injector.types import ContextItem, TargetHandle
from skill_library_v2.common import add_token_usage, empty_token_usage

from .agent_recall import TargetContextRecallAgentClient, build_recall_payload
from .base_builder import (
    build_target_context_base,
    materialize_target_context_base,
    target_context_method_dir,
)
from .navigation_memory import (
    build_initial_navigation_memory,
    summarize_navigation_memory,
    update_navigation_memory_after_round,
)
from .tool_runtime import (
    available_context_counts,
    context_summary,
    execute_tool_request,
    merge_context_items,
    target_context_item,
    text_context_seed_ids,
)
from .types import (
    SHARED_SESSION_SCHEMA,
    NavigationHandle,
    NavigationHypothesis,
    NavigationMemory,
    NavigationQuestion,
    NavigationToolHistoryEntry,
    SharedContextSession,
    TargetContextBase,
)


_GRAPH_TOOL_NAMES = {"walk_method_graph", "inspect_graph_node", "graph_subgoal_search"}
_MEMORY_INTROSPECTION_TOOL_NAMES = {
    "list_memory_items",
    "list_memory_queries",
    "list_memory_hotspots",
    "list_memory_trails",
    "summarize_working_memory",
}
_SINGLETON_PER_ROUND_TOOLS = _GRAPH_TOOL_NAMES | _MEMORY_INTROSPECTION_TOOL_NAMES
_GENERIC_NEED_TOKENS = {
    "arg",
    "args",
    "array",
    "body",
    "bool",
    "boolean",
    "buffer",
    "byte",
    "char",
    "condition",
    "constructor",
    "else",
    "false",
    "field",
    "fields",
    "format",
    "additional",
    "behavior",
    "branch",
    "class",
    "collaborator",
    "context",
    "document",
    "documentation",
    "evidence",
    "expectation",
    "expand",
    "flow",
    "graph",
    "helper",
    "information",
    "inspect",
    "local",
    "object",
    "method",
    "methods",
    "more",
    "need",
    "neighbor",
    "related",
    "remaining",
    "required",
    "retrieve",
    "same",
    "semantic",
    "semantics",
    "string",
    "state",
    "support",
    "test",
    "tests",
    "true",
    "understand",
    "value",
    "values",
}
_JAVA_RESERVED_HINTS = {
    "abstract", "assert", "break", "case", "catch", "class", "const", "continue",
    "default", "do", "enum", "extends", "final", "finally", "for", "goto", "if",
    "implements", "import", "instanceof", "interface", "native", "new", "package",
    "private", "protected", "public", "return", "static", "strictfp", "super",
    "switch", "synchronized", "this", "throw", "throws", "transient", "try",
    "void", "volatile", "while",
}
_ROLE_FILTERS_BY_CATEGORY = {
    "same_class": ["sibling_method"],
    "cross_class": ["cross_class_method"],
    "related_tests": ["relevant_test"],
    "documentation": ["readme_text"],
}


def _sanitize_tool_requests(tool_requests: list[dict[str, Any]], *, max_tools_per_round: int) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    seen: set[str] = set()
    seen_singleton_tool_names: set[str] = set()
    for request in tool_requests:
        if len(result) >= max(int(max_tools_per_round), 0):
            break
        tool_name = str(request.get("tool_name") or "").strip()
        if not tool_name:
            continue
        if tool_name in _SINGLETON_PER_ROUND_TOOLS and tool_name in seen_singleton_tool_names:
            continue
        kwargs = dict(request.get("kwargs") or {})
        key = json.dumps(
            {
                "tool_name": tool_name,
                "kwargs": kwargs,
            },
            ensure_ascii=False,
            sort_keys=True,
        )
        if key in seen:
            continue
        seen.add(key)
        result.append(
            {
                "tool_name": tool_name,
                "rationale": str(request.get("rationale") or "").strip(),
                "kwargs": kwargs,
            }
        )
        if tool_name in _SINGLETON_PER_ROUND_TOOLS:
            seen_singleton_tool_names.add(tool_name)
    return result


def _identifier_tokens(text: str) -> list[str]:
    normalized = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", str(text or ""))
    return [token.lower() for token in re.findall(r"[A-Za-z_][A-Za-z0-9_]*", normalized)]


def _semantic_tokens(text: str) -> list[str]:
    result: list[str] = []
    seen: set[str] = set()
    for token in _identifier_tokens(text):
        normalized = token.strip().lower()
        if len(normalized) <= 2 or normalized in _GENERIC_NEED_TOKENS or normalized in seen:
            continue
        seen.add(normalized)
        result.append(normalized)
    return result


def _need_text_blob(need: dict[str, Any]) -> str:
    return " ".join(
        [
            str(need.get("semantic_hint") or ""),
            str(need.get("relation_hint") or ""),
            str(need.get("why_needed") or ""),
        ]
    ).strip()


def _ordered_unique_code_hints(values: list[str]) -> list[str]:
    result: list[str] = []
    seen: set[str] = set()
    for value in values:
        token = str(value or "").strip()
        normalized = token.lower()
        if not token or normalized in seen:
            continue
        seen.add(normalized)
        result.append(token)
    return result


def _code_like_method_hints(text: str) -> list[str]:
    raw = str(text or "")
    hints: list[str] = []
    hints.extend(re.findall(r"#([A-Za-z_][A-Za-z0-9_]*)", raw))
    hints.extend(re.findall(r"\.([A-Za-z_][A-Za-z0-9_]*)\s*(?:\(|\b)", raw))
    hints.extend(re.findall(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(", raw))
    hints.extend(re.findall(r"\b([a-z][A-Za-z0-9_]*[A-Z][A-Za-z0-9_]*)\b", raw))
    filtered: list[str] = []
    for hint in hints:
        normalized = hint.strip().lower()
        if len(normalized) <= 2 or normalized in _GENERIC_NEED_TOKENS or normalized in _JAVA_RESERVED_HINTS:
            continue
        filtered.append(hint.strip())
    return _ordered_unique_code_hints(filtered)


def _test_class_hints(text: str) -> list[str]:
    raw = str(text or "")
    matches = re.findall(r"\b(?:[A-Za-z_][A-Za-z0-9_]*\.)*[A-Za-z_][A-Za-z0-9_]*Test\b", raw)
    return _ordered_unique_code_hints(matches)


def _test_method_hints(text: str) -> list[str]:
    raw = str(text or "")
    matches: list[str] = []
    matches.extend(re.findall(r"#(test[A-Za-z0-9_]*)", raw))
    matches.extend(re.findall(r"\b(test[A-Z0-9_][A-Za-z0-9_]*)\b", raw))
    matches.extend(re.findall(r"\b(test)\s*\(", raw))
    filtered = [item for item in matches if item.lower() not in {"tests"}]
    return _ordered_unique_code_hints(filtered)


def _normalize_need_kind(raw_kind: str) -> str:
    token = str(raw_kind or "").strip().lower().replace("-", "_").replace(" ", "_")
    if token in {"method", "method_context", "helper_method", "sibling_method", "collaborator_method", "same_class_method_context"}:
        return "method"
    if token in {"cross_class_method_context", "foreign_class_method_context", "callee_contract_context"}:
        return "method"
    if token in {"test", "tests", "test_context", "regression_test", "test_expectation_context", "related_test_expectations"}:
        return "test"
    if token in {"doc", "docs", "documentation", "readme", "text", "documentation_context", "readme_context"}:
        return "doc"
    if token in {"class", "class_summary"}:
        return "class_summary"
    if token in {"graph", "graph_fact", "graph_neighbor", "graph_neighbors", "graph_navigation"}:
        return "graph_fact"
    return token or "generic"


def _normalize_scope_hint(raw_scope_hint: str) -> str:
    token = str(raw_scope_hint or "").strip().lower().replace("-", "_").replace(" ", "_")
    if token in {"crossclass", "cross_class", "foreign_class"}:
        return "cross_class"
    if token in {"sameclass", "same_class"}:
        return "same_class"
    if token in {"test", "tests", "related_tests"}:
        return "test"
    if token in {"doc", "documentation", "text"}:
        return "doc"
    return token


def _need_category(need: dict[str, Any]) -> str:
    kind = _normalize_need_kind(str(need.get("kind") or ""))
    if kind == "graph_fact":
        return "graph_neighbors"
    if kind == "test":
        return "related_tests"
    if kind == "doc":
        return "documentation"
    scope_hint = _normalize_scope_hint(str(need.get("scope_hint") or ""))
    if scope_hint == "cross_class":
        return "cross_class"
    if scope_hint == "same_class":
        return "same_class"
    if scope_hint == "test":
        return "related_tests"
    if scope_hint == "doc":
        return "documentation"
    relation = " ".join(
        [
            str(need.get("relation_hint") or ""),
            str(need.get("why_needed") or ""),
        ]
    ).lower()
    if any(token in relation for token in ("test", "assert", "regression")) or kind == "test":
        return "related_tests"
    if any(token in relation for token in ("doc", "readme", "documentation", "text")) or kind == "doc":
        return "documentation"
    if any(token in relation for token in ("same_class", "sibling", "helper", "state flow", "collaborator")):
        return "same_class"
    if kind in {"method", "class_summary"}:
        return "same_class"
    return "generic"


def _desired_roles_for_need(need: dict[str, Any]) -> list[str]:
    category = _need_category(need)
    if category in _ROLE_FILTERS_BY_CATEGORY:
        return list(_ROLE_FILTERS_BY_CATEGORY[category])
    kind = _normalize_need_kind(str(need.get("kind") or ""))
    scope_hint = _normalize_scope_hint(str(need.get("scope_hint") or ""))
    if scope_hint == "cross_class":
        return ["cross_class_method"]
    if kind == "method":
        return ["sibling_method"]
    if kind == "class_summary":
        return ["sibling_method"]
    if kind == "test":
        return ["relevant_test"]
    if kind == "doc":
        return ["readme_text"]
    return []


def _context_item_text(item: ContextItem) -> str:
    return " ".join(
        [
            str(item.role or ""),
            str(item.file_path or ""),
            str(item.class_name or ""),
            str(item.method_signature or ""),
            str(item.snippet_text or "")[:500],
            str((item.metadata or {}).get("receiver_name") or ""),
        ]
    )


def _need_item_score(need: dict[str, Any], item: ContextItem) -> float:
    desired_roles = set(_desired_roles_for_need(need))
    role = str(item.role or "").strip()
    score = 0.0
    if desired_roles and role in desired_roles:
        score += 0.8
        if role == "sibling_method":
            score += 0.05
    category = _need_category(need)
    if category == "same_class" and role == "sibling_method":
        score += 0.12
    elif category == "cross_class" and role == "cross_class_method":
        score += 0.16
    elif category == "related_tests" and role == "relevant_test":
        score += 0.12
    elif category == "documentation" and role == "readme_text":
        score += 0.12

    need_tokens = _semantic_tokens(
        " ".join(
            [
                str(need.get("relation_hint") or ""),
                str(need.get("semantic_hint") or ""),
                str(need.get("why_needed") or ""),
            ]
        )
    )
    if need_tokens:
        item_tokens = set(_semantic_tokens(_context_item_text(item)))
        overlap = len(item_tokens.intersection(need_tokens))
        if overlap > 0:
            score += 0.35 + min(overlap / max(len(need_tokens), 1), 1.0) * 0.35
        elif desired_roles and role in desired_roles:
            score -= 0.25
    return max(score, 0.0)


def _rank_matching_items(
    need: dict[str, Any],
    items: list[ContextItem],
    *,
    limit: int = 3,
    threshold: float = 0.65,
) -> list[ContextItem]:
    ranked: list[tuple[float, ContextItem]] = []
    for item in items:
        score = _need_item_score(need, item)
        if score < threshold:
            continue
        ranked.append((score, item))
    ranked.sort(
        key=lambda pair: (
            -pair[0],
            int(pair[1].retrieval_round or 0) * -1,
            str(pair[1].role or ""),
            str(pair[1].context_id or ""),
        )
    )
    return [item for _, item in ranked[: max(int(limit), 0)]]




def _context_item_key(item: ContextItem) -> str:
    token = str(item.context_id or item.symbol_id or '').strip()
    if token:
        return token
    return '|'.join(
        [
            str(item.role or '').strip(),
            str(item.file_path or '').strip(),
            str(item.class_name or '').strip(),
            str(item.method_signature or '').strip(),
            str(item.start_line or 0),
            str(item.end_line or 0),
        ]
    )


def _simple_name(value: str) -> str:
    token = str(value or '').strip()
    if not token:
        return ''
    return token.rsplit('.', 1)[-1]


def _method_name_from_signature(signature: str) -> str:
    matches = re.findall(r'([A-Za-z_][A-Za-z0-9_]*)\s*\(', str(signature or ''))
    return matches[-1] if matches else ''


def _need_hit_candidates(
    need: dict[str, Any],
    items: list[ContextItem],
    *,
    limit: int = 4,
    threshold: float = 0.6,
) -> list[dict[str, Any]]:
    desired_roles = set(_desired_roles_for_need(need))
    need_text = _need_text_blob(need)
    method_hints = {token.lower() for token in _code_like_method_hints(need_text)}
    test_class_hints = {_simple_name(token).lower() for token in _test_class_hints(need_text)}
    test_method_hints = {token.lower() for token in _test_method_hints(need_text)}

    candidates: list[dict[str, Any]] = []
    for item in items:
        score = _need_item_score(need, item)
        item_method_name = _method_name_from_signature(item.method_signature).lower()
        item_class_simple = _simple_name(item.class_name).lower()
        exact_method_hit = bool(method_hints and item_method_name and item_method_name in method_hints)
        exact_test_class_hit = bool(test_class_hints and item_class_simple and item_class_simple in test_class_hints)
        exact_test_method_hit = bool(test_method_hints and item_method_name and item_method_name in test_method_hints)
        exact_hint_match = exact_method_hit or exact_test_class_hit or exact_test_method_hit
        role_match = item.role in desired_roles if desired_roles else True
        if score < threshold and not exact_hint_match:
            continue
        reasons: list[str] = []
        if exact_method_hit:
            reasons.append('exact_method_hint')
        if exact_test_class_hit:
            reasons.append('exact_test_class_hint')
        if exact_test_method_hit:
            reasons.append('exact_test_method_hint')
        if role_match:
            reasons.append('role_match')
        if score >= 1.0:
            reasons.append('strong_need_overlap')
        elif score >= threshold:
            reasons.append('need_overlap')
        candidates.append(
            {
                'context_id': _context_item_key(item),
                'role': str(item.role or ''),
                'label': item.short_label(),
                'class_name': str(item.class_name or ''),
                'method_signature': str(item.method_signature or ''),
                'file_path': str(item.file_path or ''),
                'start_line': int(item.start_line or 0),
                'end_line': int(item.end_line or 0),
                'source_tool': str(item.source_tool or ''),
                'retrieval_round': int(item.retrieval_round or 0),
                'score': round(float(score), 4),
                'role_match': bool(role_match),
                'exact_hint_match': bool(exact_hint_match),
                'match_reasons': reasons,
            }
        )
    candidates.sort(
        key=lambda item: (
            -int(item.get('exact_hint_match', False)),
            -int(item.get('role_match', False)),
            -float(item.get('score') or 0.0),
            int(item.get('retrieval_round') or 0),
            str(item.get('context_id') or ''),
        )
    )
    for index, candidate in enumerate(candidates, 1):
        candidate['rank'] = index
    return candidates[: max(int(limit), 0)]


def _collect_final_need_hit_trace(
    planner_trace: list[dict[str, Any]],
    items: list[ContextItem],
) -> list[dict[str, Any]]:
    trace: list[dict[str, Any]] = []
    for round_trace in planner_trace:
        resolution_by_need_id = {
            str(entry.get('need_id') or '').strip(): dict(entry)
            for entry in round_trace.get('need_resolution') or []
            if isinstance(entry, dict) and str(entry.get('need_id') or '').strip()
        }
        for raw_need in round_trace.get('context_needs') or []:
            if not isinstance(raw_need, dict):
                continue
            need = {
                'need_id': str(raw_need.get('need_id') or '').strip(),
                'kind': _normalize_need_kind(str(raw_need.get('kind') or '')),
                'scope_hint': _normalize_scope_hint(str(raw_need.get('scope_hint') or '')),
                'why_needed': str(raw_need.get('why_needed') or '').strip(),
                'relation_hint': str(raw_need.get('relation_hint') or '').strip(),
                'semantic_hint': str(raw_need.get('semantic_hint') or '').strip(),
                'priority': float(raw_need.get('priority') or 0.5),
            }
            if not need['need_id']:
                continue
            hits = _need_hit_candidates(need, items)
            resolution = resolution_by_need_id.get(need['need_id']) or {}
            trace.append(
                {
                    'round_index': int(round_trace.get('round_index') or 0),
                    'need_id': need['need_id'],
                    'kind': need['kind'],
                    'category': _need_category(need),
                    'scope_hint': need['scope_hint'],
                    'priority': float(need['priority']),
                    'why_needed': need['why_needed'],
                    'relation_hint': need['relation_hint'],
                    'semantic_hint': need['semantic_hint'],
                    'memory_resolution_status': str(resolution.get('status') or ''),
                    'memory_resolution_source': str(resolution.get('source') or ''),
                    'desired_roles': list(_desired_roles_for_need(need)),
                    'status': 'fulfilled' if hits else 'unfulfilled',
                    'primary_context_id': str(hits[0].get('context_id') or '') if hits else '',
                    'matched_context_ids': [str(hit.get('context_id') or '') for hit in hits if str(hit.get('context_id') or '')],
                    'hit_count': len(hits),
                    'hits': hits,
                }
            )
    return trace


def _build_context_necessity_summary(
    items: list[ContextItem],
    need_hit_trace: list[dict[str, Any]],
) -> dict[str, Any]:
    evidence_by_context_id: dict[str, dict[str, Any]] = {}
    for need_entry in need_hit_trace:
        need_id = str(need_entry.get('need_id') or '').strip()
        category = str(need_entry.get('category') or '').strip()
        for hit in need_entry.get('hits') or []:
            context_id = str(hit.get('context_id') or '').strip()
            if not context_id:
                continue
            evidence = evidence_by_context_id.setdefault(
                context_id,
                {
                    'matched_need_ids': [],
                    'matched_categories': [],
                    'top_hit_count': 0,
                    'exact_hint_hit_count': 0,
                    'max_score': 0.0,
                },
            )
            if need_id and need_id not in evidence['matched_need_ids']:
                evidence['matched_need_ids'].append(need_id)
            if category and category not in evidence['matched_categories']:
                evidence['matched_categories'].append(category)
            if int(hit.get('rank') or 0) == 1:
                evidence['top_hit_count'] += 1
            if bool(hit.get('exact_hint_match')):
                evidence['exact_hint_hit_count'] += 1
            evidence['max_score'] = max(float(evidence.get('max_score') or 0.0), float(hit.get('score') or 0.0))

    required_context_ids: list[str] = []
    supportive_context_ids: list[str] = []
    noise_context_ids: list[str] = []
    item_records: list[dict[str, Any]] = []

    for item in items:
        context_id = _context_item_key(item)
        evidence = dict(evidence_by_context_id.get(context_id) or {})
        matched_need_ids = list(evidence.get('matched_need_ids') or [])
        matched_categories = list(evidence.get('matched_categories') or [])
        top_hit_count = int(evidence.get('top_hit_count') or 0)
        exact_hint_hit_count = int(evidence.get('exact_hint_hit_count') or 0)
        max_score = round(float(evidence.get('max_score') or 0.0), 4)

        if item.role == 'target_method':
            necessity = 'required'
            reason = 'focus_target_method'
        elif not need_hit_trace:
            necessity = 'supportive'
            reason = 'no_declared_needs_available'
        elif top_hit_count > 0:
            necessity = 'required'
            reason = 'primary_hit_for_declared_need'
        elif matched_need_ids:
            necessity = 'supportive'
            reason = 'secondary_hit_for_declared_need'
        else:
            necessity = 'noise'
            reason = 'not_matched_by_any_declared_need'

        if necessity == 'required':
            required_context_ids.append(context_id)
        elif necessity == 'supportive':
            supportive_context_ids.append(context_id)
        else:
            noise_context_ids.append(context_id)

        item_records.append(
            {
                'context_id': context_id,
                'necessity': necessity,
                'reason': reason,
                'role': str(item.role or ''),
                'label': item.short_label(),
                'class_name': str(item.class_name or ''),
                'method_signature': str(item.method_signature or ''),
                'file_path': str(item.file_path or ''),
                'start_line': int(item.start_line or 0),
                'end_line': int(item.end_line or 0),
                'retrieval_round': int(item.retrieval_round or 0),
                'source_tool': str(item.source_tool or ''),
                'matched_need_ids': matched_need_ids,
                'matched_categories': matched_categories,
                'top_hit_count': top_hit_count,
                'exact_hint_hit_count': exact_hint_hit_count,
                'max_need_score': max_score,
            }
        )

    return {
        'counts': {
            'required': len(required_context_ids),
            'supportive': len(supportive_context_ids),
            'noise': len(noise_context_ids),
        },
        'required_context_ids': required_context_ids,
        'supportive_context_ids': supportive_context_ids,
        'noise_context_ids': noise_context_ids,
        'focused_context_ids': required_context_ids + supportive_context_ids,
        'items': item_records,
    }


def _build_augmented_context_summary(
    *,
    items: list[ContextItem],
    planner_trace: list[dict[str, Any]],
) -> dict[str, Any]:
    summary = context_summary(items)
    need_hit_trace = _collect_final_need_hit_trace(planner_trace, items)
    necessity_pruning = _build_context_necessity_summary(items, need_hit_trace)
    summary['need_hit_trace'] = need_hit_trace
    summary['need_hit_overview'] = {
        'need_count': len(need_hit_trace),
        'fulfilled_need_count': sum(1 for item in need_hit_trace if str(item.get('status') or '') == 'fulfilled'),
        'unfulfilled_need_count': sum(1 for item in need_hit_trace if str(item.get('status') or '') != 'fulfilled'),
    }
    summary['necessity_pruning'] = necessity_pruning
    return summary
def _memory_resolution_tool_result(
    *,
    need: dict[str, Any],
    status: str,
    source: str,
    matched_items: list[ContextItem],
    new_context_ids: list[str],
    new_units: int,
    role_filters: list[str],
) -> dict[str, Any]:
    return {
        "tool_name": "resolve_context_need_from_memory",
        "selected_units": len(matched_items),
        "new_units": max(int(new_units), 0),
        "new_context_ids": list(new_context_ids),
        "memory_resolution_status": status,
        "resolved_kwargs": {
            "need_id": str(need.get("need_id") or ""),
            "kind": _normalize_need_kind(str(need.get("kind") or "")),
            "category": _need_category(need),
            "source": source,
            "relation_hint": str(need.get("relation_hint") or ""),
            "semantic_hint": str(need.get("semantic_hint") or ""),
            "role_filters": list(role_filters),
            "matched_context_ids": [
                str(item.context_id or item.symbol_id or "")
                for item in matched_items
                if str(item.context_id or item.symbol_id or "")
            ],
        },
    }


def _resolve_context_needs_via_memory(
    *,
    context_needs: list[dict[str, Any]],
    target_handle: TargetHandle,
    items: list[ContextItem],
    output_root: str | Path | None = None,
) -> dict[str, Any]:
    normalized_needs: list[dict[str, Any]] = []
    need_resolution: list[dict[str, Any]] = []
    memory_tool_results: list[dict[str, Any]] = []
    memory_probe_trace: list[dict[str, Any]] = []
    unresolved_needs: list[dict[str, Any]] = []
    cache: dict[str, list[ContextItem]] = {}

    def cached_working_memory_items(role: str) -> list[ContextItem]:
        key = role or "*"
        if key in cache:
            return cache[key]
        units, _tool_meta = execute_tool_request(
            {
                "tool_name": "list_memory_items",
                "kwargs": {
                    "purpose": "injection_planning",
                    "role": role or "",
                    "limit": 12,
                },
            },
            target_handle=target_handle,
            accumulated_items=items,
            output_root=output_root,
        )
        cache[key] = [
            ContextItem.from_runtime_unit(
                dict(unit),
                source_tool="list_memory_items",
                retrieval_round=0,
            )
            for unit in units
        ]
        return cache[key]

    for index, raw_need in enumerate(context_needs, 1):
        need = {
            "need_id": str(raw_need.get("need_id") or f"need:{index:02d}").strip(),
            "kind": _normalize_need_kind(str(raw_need.get("kind") or "")),
            "scope_hint": _normalize_scope_hint(str(raw_need.get("scope_hint") or "")),
            "why_needed": str(raw_need.get("why_needed") or "").strip(),
            "relation_hint": str(raw_need.get("relation_hint") or "").strip(),
            "semantic_hint": str(raw_need.get("semantic_hint") or "").strip(),
            "priority": float(raw_need.get("priority") or 0.5),
        }
        normalized_needs.append(need)
        desired_roles = _desired_roles_for_need(need)

        accumulated_matches = _rank_matching_items(need, items)
        if accumulated_matches:
            resolution_record = {
                "need_id": need["need_id"],
                "kind": need["kind"],
                "category": _need_category(need),
                "status": "satisfied_in_accumulated_context",
                "source": "accumulated_context",
                "matched_context_ids": [
                    str(item.context_id or item.symbol_id or "")
                    for item in accumulated_matches
                    if str(item.context_id or item.symbol_id or "")
                ],
                "desired_roles": list(desired_roles),
            }
            need_resolution.append(resolution_record)
            memory_tool_results.append(
                _memory_resolution_tool_result(
                    need=need,
                    status=resolution_record["status"],
                    source="accumulated_context",
                    matched_items=accumulated_matches,
                    new_context_ids=[],
                    new_units=0,
                    role_filters=desired_roles,
                )
            )
            continue

        if not desired_roles:
            resolution_record = {
                "need_id": need["need_id"],
                "kind": need["kind"],
                "category": _need_category(need),
                "status": "unresolved",
                "source": "memory_unmapped",
                "matched_context_ids": [],
                "desired_roles": [],
            }
            need_resolution.append(resolution_record)
            unresolved_needs.append(need)
            memory_tool_results.append(
                _memory_resolution_tool_result(
                    need=need,
                    status=resolution_record["status"],
                    source="memory_unmapped",
                    matched_items=[],
                    new_context_ids=[],
                    new_units=0,
                    role_filters=[],
                )
            )
            continue

        role_candidates: list[ContextItem] = []
        for role in desired_roles:
            fetched_items = cached_working_memory_items(role)
            memory_probe_trace.append(
                {
                    "need_id": need["need_id"],
                    "role": role,
                    "candidate_count": len(fetched_items),
                }
            )
            role_candidates.extend(fetched_items)
        ranked_memory_matches = _rank_matching_items(need, role_candidates, threshold=0.6)
        if ranked_memory_matches:
            new_units, new_context_ids = merge_context_items(
                target_handle,
                items,
                [item.to_dict() for item in ranked_memory_matches],
                source_tool="resolve_context_need_from_memory",
                retrieval_round=0,
            )
            resolution_record = {
                "need_id": need["need_id"],
                "kind": need["kind"],
                "category": _need_category(need),
                "status": "satisfied_from_working_memory" if new_units > 0 else "satisfied_in_working_memory_cache",
                "source": "working_memory",
                "matched_context_ids": [
                    str(item.context_id or item.symbol_id or "")
                    for item in ranked_memory_matches
                    if str(item.context_id or item.symbol_id or "")
                ],
                "desired_roles": list(desired_roles),
                "imported_context_ids": list(new_context_ids),
            }
            need_resolution.append(resolution_record)
            memory_tool_results.append(
                _memory_resolution_tool_result(
                    need=need,
                    status=resolution_record["status"],
                    source="working_memory",
                    matched_items=ranked_memory_matches,
                    new_context_ids=new_context_ids,
                    new_units=new_units,
                    role_filters=desired_roles,
                )
            )
            continue

        resolution_record = {
            "need_id": need["need_id"],
            "kind": need["kind"],
            "category": _need_category(need),
            "status": "unresolved",
            "source": "working_memory",
            "matched_context_ids": [],
            "desired_roles": list(desired_roles),
        }
        need_resolution.append(resolution_record)
        unresolved_needs.append(need)
        memory_tool_results.append(
            _memory_resolution_tool_result(
                need=need,
                status=resolution_record["status"],
                source="working_memory",
                matched_items=[],
                new_context_ids=[],
                new_units=0,
                role_filters=desired_roles,
            )
        )

    return {
        "normalized_needs": normalized_needs,
        "need_resolution": need_resolution,
        "memory_probe_trace": memory_probe_trace,
        "memory_tool_results": memory_tool_results,
        "unresolved_needs": unresolved_needs,
    }


def _derive_tool_requests_from_unresolved_needs(
    *,
    unresolved_needs: list[dict[str, Any]],
    items: list[ContextItem],
    available_context_counts: dict[str, int],
    target_context_base: TargetContextBase,
) -> list[dict[str, Any]]:
    requests: list[dict[str, Any]] = []

    def _merge_expand_cross_class_request(
        *,
        need_id: str,
        hinted_classes: list[str],
        hinted_receivers: list[str],
        hinted_methods: list[str],
        semantic_hint: str,
    ) -> None:
        existing: dict[str, Any] | None = None
        for request in requests:
            if str(request.get("tool_name") or "").strip() == "expand_cross_class":
                existing = request
                break
        if existing is None:
            requests.append(
                {
                    "tool_name": "expand_cross_class",
                    "rationale": f"Resolve {need_id}: collect foreign-class methods directly implicated by receiver calls in the target method.",
                    "kwargs": {
                        "class_names": [item for item in hinted_classes if item],
                        "receiver_names": [item for item in hinted_receivers if item],
                        "method_names": [item for item in hinted_methods if item],
                        "semantic_hint": semantic_hint,
                        "limit": 6,
                    },
                }
            )
            return

        kwargs = dict(existing.get("kwargs") or {})
        merged_class_names: list[str] = []
        merged_receiver_names: list[str] = []
        merged_method_names: list[str] = []
        for value in list(kwargs.get("class_names") or []) + list(hinted_classes or []):
            token = str(value or "").strip()
            if token and token not in merged_class_names:
                merged_class_names.append(token)
        for value in list(kwargs.get("receiver_names") or []) + list(hinted_receivers or []):
            token = str(value or "").strip()
            if token and token not in merged_receiver_names:
                merged_receiver_names.append(token)
        for value in list(kwargs.get("method_names") or []) + list(hinted_methods or []):
            token = str(value or "").strip()
            if token and token not in merged_method_names:
                merged_method_names.append(token)
        semantic_parts: list[str] = []
        for value in [str(kwargs.get("semantic_hint") or "").strip(), semantic_hint]:
            token = str(value or "").strip()
            if token and token not in semantic_parts:
                semantic_parts.append(token)
        kwargs["class_names"] = merged_class_names
        kwargs["receiver_names"] = merged_receiver_names
        kwargs["method_names"] = merged_method_names
        kwargs["semantic_hint"] = " | ".join(semantic_parts)
        existing["kwargs"] = kwargs
        rationale = str(existing.get("rationale") or "").strip()
        if need_id and need_id not in rationale:
            existing["rationale"] = f"{rationale} Also cover {need_id}."

    current_counts = context_summary(items).get("counts") or {}
    target_context_id = next(
        (
            str(item.context_id or "")
            for item in items
            if str(item.role or "") == "target_method" and str(item.context_id or "")
        ),
        "",
    )
    sibling_seeds = _seed_context_ids_by_role(items, {"sibling_method"}, limit=2)
    test_seeds = _seed_context_ids_by_role(items, {"relevant_test"}, limit=2)
    cross_class_hints = list((target_context_base.summary or {}).get("target_cross_class_hints") or [])

    for need in sorted(unresolved_needs, key=lambda item: (-float(item.get("priority") or 0.0), item.get("need_id") or "")):
        category = _need_category(need)
        need_text = _need_text_blob(need)
        if category == "cross_class":
            hinted_classes: list[str] = []
            hinted_receivers: list[str] = []
            hinted_methods: list[str] = []
            need_text = " ".join(
                [
                    str(need.get("semantic_hint") or ""),
                    str(need.get("relation_hint") or ""),
                    str(need.get("why_needed") or ""),
                ]
            ).lower()
            for hint in cross_class_hints:
                class_name = str(hint.get("class_name") or "").strip()
                receiver_name = str(hint.get("receiver_name") or "").strip()
                simple_name = str(hint.get("simple_class_name") or "").strip().lower()
                methods = [str(item or "").strip() for item in hint.get("referenced_methods") or [] if str(item or "").strip()]
                if receiver_name and receiver_name.lower() in need_text:
                    hinted_receivers.append(receiver_name)
                    hinted_classes.append(class_name)
                    hinted_methods.extend(methods)
                    continue
                if simple_name and simple_name in need_text:
                    hinted_receivers.append(receiver_name)
                    hinted_classes.append(class_name)
                    hinted_methods.extend(methods)
                    continue
            if not hinted_classes:
                for hint in cross_class_hints:
                    hinted_classes.append(str(hint.get("class_name") or ""))
                    hinted_receivers.append(str(hint.get("receiver_name") or ""))
                    hinted_methods.extend([str(item or "").strip() for item in hint.get("referenced_methods") or [] if str(item or "").strip()])
            hinted_methods.extend(_code_like_method_hints(need_text))
            _merge_expand_cross_class_request(
                need_id=str(need.get("need_id") or "").strip(),
                hinted_classes=hinted_classes,
                hinted_receivers=hinted_receivers,
                hinted_methods=hinted_methods,
                semantic_hint=str(need.get("semantic_hint") or need.get("why_needed") or "").strip(),
            )
            continue
        if category == "same_class":
            precise_method_names = _code_like_method_hints(need_text)
            if precise_method_names:
                requests.append(
                    {
                        "tool_name": "expand_same_class",
                        "rationale": f"Resolve {need.get('need_id')}: target specific same-class methods before broader sibling expansion.",
                        "kwargs": {
                            "method_names": precise_method_names,
                            "semantic_hint": str(need.get("semantic_hint") or need.get("why_needed") or "").strip(),
                            "limit": 6,
                        },
                    }
                )
            elif int(current_counts.get("same_class") or 0) <= 0 and int(available_context_counts.get("same_class") or 0) > 0:
                requests.append(
                    {
                        "tool_name": "expand_same_class",
                        "rationale": f"Resolve {need.get('need_id')}: collect same-class methods before deeper graph navigation.",
                        "kwargs": {
                            "semantic_hint": str(need.get("semantic_hint") or need.get("why_needed") or "").strip(),
                            "limit": 6,
                        },
                    }
                )
            else:
                seed_context_ids = sibling_seeds or ([target_context_id] if target_context_id else [])
                requests.append(
                    {
                        "tool_name": "graph_subgoal_search",
                        "rationale": f"Resolve {need.get('need_id')}: navigate toward same-class collaborators that better match the requested behavior.",
                        "kwargs": {
                            "subgoal": "same_class_collaborators",
                            "seed_context_ids": seed_context_ids,
                            "direction": "both",
                            "max_hops": 2,
                            "limit": 8,
                        },
                    }
                )
            continue
        if category == "related_tests":
            precise_test_class_names = _test_class_hints(need_text)
            precise_test_method_names = _test_method_hints(need_text)
            if precise_test_class_names or precise_test_method_names:
                requests.append(
                    {
                        "tool_name": "get_related_tests",
                        "rationale": f"Resolve {need.get('need_id')}: target specific related test classes or methods before broader regression expansion.",
                        "kwargs": {
                            "class_names": precise_test_class_names,
                            "method_names": precise_test_method_names,
                            "semantic_hint": str(need.get("semantic_hint") or need.get("why_needed") or "").strip(),
                            "limit": 12,
                        },
                    }
                )
            elif int(current_counts.get("related_tests") or 0) <= 0 and int(available_context_counts.get("related_tests") or 0) > 0:
                requests.append(
                    {
                        "tool_name": "get_related_tests",
                        "rationale": f"Resolve {need.get('need_id')}: collect related tests that constrain the target behavior.",
                        "kwargs": {
                            "semantic_hint": str(need.get("semantic_hint") or need.get("why_needed") or "").strip(),
                            "limit": 12,
                        },
                    }
                )
            else:
                seed_context_ids = test_seeds or ([target_context_id] if target_context_id else [])
                requests.append(
                    {
                        "tool_name": "graph_subgoal_search",
                        "rationale": f"Resolve {need.get('need_id')}: navigate from existing seeds toward behavior-constraining tests.",
                        "kwargs": {
                            "subgoal": "related_tests",
                            "seed_context_ids": seed_context_ids,
                            "direction": "both",
                            "max_hops": 2,
                            "limit": 8,
                        },
                    }
                )
            continue
        if category == "documentation":
            text_seeds = text_context_seed_ids(items)
            if text_seeds:
                requests.append(
                    {
                        "tool_name": "expand_text_context",
                        "rationale": f"Resolve {need.get('need_id')}: expand nearby documentation from an existing text seed.",
                        "kwargs": {"context_id": text_seeds[0], "hops": 1},
                    }
                )
            elif int(available_context_counts.get("readme_text") or 0) > 0:
                requests.append(
                    {
                        "tool_name": "retrieve_context",
                        "rationale": f"Resolve {need.get('need_id')}: retrieve documentation context because no text seed is currently available.",
                        "kwargs": {
                            "essential_query": str(need.get("semantic_hint") or need.get("relation_hint") or "repository documentation").strip(),
                            "extra_requirements": ["readme_text"],
                            "budget": {"max_context_units": 4, "max_chars": 4000},
                        },
                    }
                )
            continue
        seed_context_ids = sibling_seeds or test_seeds or ([target_context_id] if target_context_id else [])
        requests.append(
            {
                "tool_name": "inspect_graph_node",
                "rationale": f"Resolve {need.get('need_id')}: inspect a concrete seed before broader graph navigation.",
                "kwargs": {
                    "context_id": seed_context_ids[0] if seed_context_ids else target_context_id,
                    "direction": "both",
                    "limit": 8,
                },
            }
        )
        requests.append(
            {
                "tool_name": "graph_subgoal_search",
                "rationale": f"Resolve {need.get('need_id')}: use graph-guided follow-up for unresolved method-centric context.",
                "kwargs": {
                    "subgoal": "general_neighbors",
                    "seed_context_ids": seed_context_ids,
                    "direction": "both",
                    "max_hops": 2,
                    "limit": 8,
                },
            }
        )
    return requests


def _question_status(summary: dict[str, Any], question_id: str) -> str:
    for item in summary.get("open_questions") or []:
        if str(item.get("question_id") or "") == question_id:
            return str(item.get("status") or "")
    return ""


def _graph_attempt_count(summary: dict[str, Any]) -> int:
    count = 0
    for item in summary.get("recent_tool_history") or []:
        if str(item.get("tool_name") or "") in _GRAPH_TOOL_NAMES:
            count += 1
    return count


def _graph_question_is_open(summary: dict[str, Any]) -> bool:
    return _question_status(summary, "question:graph_neighbors") == "open"


def _graph_ready_for_priority(summary: dict[str, Any], items: list[Any]) -> bool:
    if not _graph_question_is_open(summary):
        return False
    if _graph_attempt_count(summary) >= 2:
        return False
    return len(items) > 1


def _has_graph_tool(requests: list[dict[str, Any]]) -> bool:
    return any(str(item.get("tool_name") or "") in _GRAPH_TOOL_NAMES for item in requests)


def _seed_context_ids_by_role(items: list[Any], roles: set[str], *, limit: int = 2) -> list[str]:
    result: list[str] = []
    seen: set[str] = set()
    ranked_items = sorted(
        list(items),
        key=lambda item: (
            0 if str(item.role or "") in roles else 1,
            int(item.retrieval_round or 0) * -1,
            str(item.role or ""),
            str(item.context_id or ""),
        ),
    )
    for item in ranked_items:
        role = str(item.role or "")
        context_id = str(item.context_id or "").strip()
        if role not in roles or not context_id or context_id in seen:
            continue
        seen.add(context_id)
        result.append(context_id)
        if len(result) >= max(int(limit), 0):
            break
    return result


def _build_graph_priority_requests(
    *,
    summary: dict[str, Any],
    items: list[Any],
) -> list[dict[str, Any]]:
    graph_attempts = _graph_attempt_count(summary)
    documentation_status = _question_status(summary, "question:documentation")
    related_tests_status = _question_status(summary, "question:related_tests")
    same_class_status = _question_status(summary, "question:same_class")
    cross_class_status = _question_status(summary, "question:cross_class")

    documentation_seeds = _seed_context_ids_by_role(items, {"readme_text"}, limit=1)
    sibling_seeds = _seed_context_ids_by_role(items, {"sibling_method"}, limit=2)
    cross_class_seeds = _seed_context_ids_by_role(items, {"cross_class_method"}, limit=2)
    test_seeds = _seed_context_ids_by_role(items, {"relevant_test"}, limit=2)

    inspection_context_id = (
        documentation_seeds[0]
        if documentation_seeds
        else (
            sibling_seeds[0]
            if sibling_seeds
            else (cross_class_seeds[0] if cross_class_seeds else (test_seeds[0] if test_seeds else ""))
        )
    )

    subgoal = "class_structure"
    seed_context_ids = sibling_seeds
    rationale = "Inspect class-local graph neighbors around already collected sibling methods to close the remaining graph-neighbor question."
    if documentation_status == "open" and documentation_seeds:
        subgoal = "documentation"
        seed_context_ids = documentation_seeds
        rationale = "Inspect documentation graph neighbors around the already collected readme context to resolve the remaining graph-neighbor question."
    elif cross_class_status == "open" and cross_class_seeds:
        subgoal = "cross_class_collaborators"
        seed_context_ids = cross_class_seeds
        rationale = "Inspect cross-class graph neighbors around already collected foreign methods to close the remaining graph-neighbor question."
    elif same_class_status == "open" and sibling_seeds:
        subgoal = "same_class_collaborators"
        seed_context_ids = sibling_seeds
        rationale = "Inspect same-class graph neighbors around already collected sibling methods to close the remaining graph-neighbor question."
    elif related_tests_status == "open" and test_seeds:
        subgoal = "related_tests"
        seed_context_ids = test_seeds
        rationale = "Inspect graph links around already collected tests to close the remaining graph-neighbor question."
    elif cross_class_seeds and graph_attempts <= 0:
        subgoal = "cross_class_collaborators"
        seed_context_ids = cross_class_seeds
        rationale = "Start graph navigation from already collected foreign methods so cross-class collaborator paths are inspected before broader same-class expansion."
    elif sibling_seeds:
        subgoal = "class_structure"
        seed_context_ids = sibling_seeds
    elif cross_class_seeds:
        subgoal = "cross_class_collaborators"
        seed_context_ids = cross_class_seeds
    elif test_seeds:
        subgoal = "related_tests"
        seed_context_ids = test_seeds
    elif documentation_seeds:
        subgoal = "documentation"
        seed_context_ids = documentation_seeds
    else:
        subgoal = "general_neighbors"
        seed_context_ids = []
        rationale = "Inspect the target method's remaining graph neighborhood directly because no reusable context seed is available."

    requests: list[dict[str, Any]] = []
    if graph_attempts <= 0 and inspection_context_id:
        requests.append(
            {
                "tool_name": "inspect_graph_node",
                "rationale": "Inspect one concrete collected context handle before graph expansion so the next graph traversal is seed-driven rather than blind.",
                "kwargs": {
                    "context_id": inspection_context_id,
                    "direction": "both",
                    "limit": 8,
                },
            }
        )
    requests.append(
        {
            "tool_name": "graph_subgoal_search",
            "rationale": rationale,
            "kwargs": {
                "subgoal": subgoal,
                "seed_context_ids": seed_context_ids,
                "direction": "both",
                "max_hops": 2 if subgoal != "documentation" else 3,
                "limit": 8,
            },
        }
    )
    return requests


def _apply_graph_priority_policy(
    *,
    tool_requests: list[dict[str, Any]],
    navigation_summary: dict[str, Any],
    items: list[Any],
    round_index: int,
    max_tools_per_round: int,
    decision_ready_to_stop: bool,
    allow_graph_followup: bool,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    trace = {
        "applied": False,
        "reason": "",
        "allow_graph_followup": bool(allow_graph_followup),
        "graph_question_open": _graph_question_is_open(navigation_summary),
        "graph_attempt_count": _graph_attempt_count(navigation_summary),
    }
    if not allow_graph_followup:
        return tool_requests, trace
    if not _graph_ready_for_priority(navigation_summary, items):
        return tool_requests, trace

    graph_priority_requests = _build_graph_priority_requests(
        summary=navigation_summary,
        items=items,
    )
    if not graph_priority_requests:
        return tool_requests, trace

    requests = list(tool_requests)
    has_graph_tool = _has_graph_tool(requests)
    if decision_ready_to_stop and not has_graph_tool:
        requests = graph_priority_requests + requests
        trace["applied"] = True
        trace["reason"] = "override_stop_for_graph_followup"
    elif not has_graph_tool:
        requests = graph_priority_requests + requests
        trace["applied"] = True
        trace["reason"] = "prepend_graph_followup"

    if trace["applied"]:
        non_retrieve_requests = [item for item in requests if str(item.get("tool_name") or "") != "retrieve_context"]
        retrieve_requests = [item for item in requests if str(item.get("tool_name") or "") == "retrieve_context"]
        if len(items) >= 4 and non_retrieve_requests:
            requests = non_retrieve_requests + retrieve_requests
            if retrieve_requests:
                trace["reason"] += "+deprioritize_retrieve_context"
        tool_requests = _sanitize_tool_requests(requests, max_tools_per_round=max_tools_per_round)
        return tool_requests, trace

    return tool_requests, trace


def _apply_bootstrap_context_policy(
    *,
    tool_requests: list[dict[str, Any]],
    items: list[Any],
    available_context_counts: dict[str, int],
    max_tools_per_round: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    trace = {
        "applied": False,
        "reason": "",
    }
    if len(items) > 1:
        return tool_requests, trace
    if not _has_graph_tool(tool_requests):
        return tool_requests, trace

    requests = [item for item in tool_requests if str(item.get("tool_name") or "") not in _GRAPH_TOOL_NAMES]
    bootstrap_requests: list[dict[str, Any]] = []
    if int(available_context_counts.get("same_class") or 0) > 0:
        bootstrap_requests.append(
            {
                "tool_name": "expand_same_class",
                "rationale": "Bootstrap same-class collaborator context before graph-driven follow-up.",
                "kwargs": {"limit": 6},
            }
        )
    if int(available_context_counts.get("related_tests") or 0) > 0:
        bootstrap_requests.append(
            {
                "tool_name": "get_related_tests",
                "rationale": "Bootstrap related test context before graph-driven follow-up.",
                "kwargs": {"limit": 12},
            }
        )
    if bootstrap_requests:
        requests = bootstrap_requests + requests
        trace["applied"] = True
        trace["reason"] = "replace_early_graph_with_bootstrap_context"
    return _sanitize_tool_requests(requests, max_tools_per_round=max_tools_per_round), trace


def _tool_result_has_signal(tool_result: dict[str, Any]) -> bool:
    if int(tool_result.get("new_units") or 0) > 0:
        return True
    tool_name = str(tool_result.get("tool_name") or "")
    if tool_name == "resolve_context_need_from_memory":
        return str(tool_result.get("memory_resolution_status") or "") in {
            "satisfied_in_accumulated_context",
            "satisfied_from_working_memory",
            "satisfied_in_working_memory_cache",
        }
    if tool_name == "inspect_graph_node":
        inspection = dict(tool_result.get("graph_inspection") or {})
        if int(inspection.get("neighbor_count") or 0) > 0:
            return True
        if inspection.get("relation_histogram"):
            return True
        if inspection.get("attached_context_units"):
            return True
    if tool_name == "graph_subgoal_search":
        if int(tool_result.get("path_traces") or 0) > 0:
            return True
        if int(tool_result.get("visited_symbol_nodes") or 0) > 0:
            return True
        if int(tool_result.get("visited_file_nodes") or 0) > 0:
            return True
        if int(tool_result.get("visited_text_nodes") or 0) > 0:
            return True
        if int(tool_result.get("relations") or 0) > 0:
            return True
    if tool_name == "list_memory_hotspots" and tool_result.get("memory_hotspots"):
        return True
    if tool_name == "list_memory_trails" and tool_result.get("memory_trails"):
        return True
    if tool_name == "list_memory_queries" and tool_result.get("memory_queries"):
        return True
    if tool_name == "summarize_working_memory" and tool_result.get("working_memory_summary"):
        return True
    if tool_name in _MEMORY_INTROSPECTION_TOOL_NAMES:
        return True
    return False


def _recent_rounds_for_prompt(planner_trace: list[dict[str, Any]], *, limit: int = 2) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for item in planner_trace[-max(int(limit), 0) :]:
        result.append(
            {
                "round_index": int(item.get("round_index") or 0),
                "reasoning": str(item.get("reasoning") or ""),
                "stop_reason": str(item.get("stop_reason") or ""),
                "missing_context_types": list(item.get("missing_context_types") or []),
                "tool_results": [
                    {
                        "tool_name": str(tool.get("tool_name") or ""),
                        "new_units": int(tool.get("new_units") or 0),
                        "selected_units": int(tool.get("selected_units") or 0),
                        "skipped": bool(tool.get("skipped", False)),
                    }
                    for tool in item.get("tool_results") or []
                    if isinstance(tool, dict)
                ],
                "context_need_resolutions": [
                    {
                        "need_id": str(need.get("need_id") or ""),
                        "kind": str(need.get("kind") or ""),
                        "category": str(need.get("category") or ""),
                        "status": str(need.get("status") or ""),
                        "source": str(need.get("source") or ""),
                    }
                    for need in item.get("need_resolution") or []
                    if isinstance(need, dict)
                ],
                "round_added_units": int(item.get("round_added_units") or 0),
            }
        )
    return result


def _normalize_stop_reason(value: str, *, default: str) -> str:
    token = str(value or "").strip()
    if not token:
        return default
    if " " in token or len(token) > 64:
        return default
    return token


def _build_deterministic_shared_context_session(
    target_context_base: TargetContextBase,
    *,
    output_root: str | Path | None = None,
    same_class_limit: int = 2,
    related_test_limit: int = 2,
    graph_limit: int = 4,
    graph_relation_types: list[str] | None = None,
) -> SharedContextSession:
    from agent.tools.context_tools import expand_same_class, get_related_tests
    from agent.tools.graph_tools import walk_method_graph

    target_handle = target_context_base.target_handle
    items = [target_context_item(target_handle)]
    trace: list[dict[str, Any]] = []
    navigation_memory = build_initial_navigation_memory(
        target_context_base,
        available_context_counts(target_handle, output_root=output_root),
    )

    same_class_payload = expand_same_class(
        target_handle.instance_id,
        target_handle.method_target_id,
        limit=max(int(same_class_limit), 0),
        output_root=output_root,
    )
    same_class_added, _same_class_ids = merge_context_items(
        target_handle,
        items,
        [dict(unit) for unit in same_class_payload.get("sibling_methods") or []],
        source_tool="expand_same_class",
        retrieval_round=0,
    )
    trace.append(
        {
            "tool_name": "expand_same_class",
            "requested_limit": max(int(same_class_limit), 0),
            "selected_units": len(same_class_payload.get("sibling_methods") or []),
            "new_units": same_class_added,
        }
    )

    related_tests_payload = get_related_tests(
        target_handle.instance_id,
        target_handle.method_target_id,
        limit=max(int(related_test_limit), 0),
        output_root=output_root,
    )
    related_tests_added, _related_test_ids = merge_context_items(
        target_handle,
        items,
        [dict(unit) for unit in related_tests_payload.get("tests") or []],
        source_tool="get_related_tests",
        retrieval_round=0,
    )
    trace.append(
        {
            "tool_name": "get_related_tests",
            "requested_limit": max(int(related_test_limit), 0),
            "selected_units": len(related_tests_payload.get("tests") or []),
            "new_units": related_tests_added,
        }
    )

    graph_payload = walk_method_graph(
        target_handle.instance_id,
        target_handle.method_target_id,
        relation_types=graph_relation_types or None,
        max_hops=1,
        limit=max(int(graph_limit), 0),
        output_root=output_root,
    )
    graph_added, _graph_ids = merge_context_items(
        target_handle,
        items,
        [dict(unit) for unit in graph_payload.get("context_units") or []],
        source_tool="walk_method_graph",
        retrieval_round=0,
    )
    trace.append(
        {
            "tool_name": "walk_method_graph",
            "requested_limit": max(int(graph_limit), 0),
            "relation_types": list(graph_relation_types or []),
            "selected_units": len(graph_payload.get("context_units") or []),
            "new_units": graph_added,
            "visited_symbol_nodes": len(graph_payload.get("visited_symbol_nodes") or []),
            "visited_text_nodes": len(graph_payload.get("visited_text_nodes") or []),
            "relations": len(graph_payload.get("relations") or []),
        }
    )
    navigation_memory = update_navigation_memory_after_round(
        navigation_memory,
        round_index=0,
        tool_requests=[],
        tool_results=trace,
        accumulated_items=items,
        available_context_counts=available_context_counts(target_handle, output_root=output_root),
        stop_reason="deterministic_shared_context_built",
        ready_to_stop=True,
        note="Deterministic shared context session built without planner rounds.",
    )

    return SharedContextSession(
        schema_version=SHARED_SESSION_SCHEMA,
        target_handle=target_handle,
        target_context_base=target_context_base,
        context_items=items,
        retrieval_trace=trace,
        planner_trace=[],
        navigation_memory=navigation_memory,
        summary=_build_augmented_context_summary(items=items, planner_trace=[]),
        retrieval_mode="deterministic",
        options={
            "same_class_limit": max(int(same_class_limit), 0),
            "related_test_limit": max(int(related_test_limit), 0),
            "graph_limit": max(int(graph_limit), 0),
            "graph_relation_types": list(graph_relation_types or []),
        },
        notes=[],
        stop_reason="deterministic_shared_context_built",
    )


def _build_agent_shared_context_session(
    target_context_base: TargetContextBase,
    *,
    output_root: str | Path | None = None,
    max_recall_rounds: int = 3,
    max_tools_per_round: int = 3,
    config_path: str | None = None,
) -> SharedContextSession:
    target_handle = target_context_base.target_handle
    items = [target_context_item(target_handle)]
    retrieval_trace: list[dict[str, Any]] = []
    planner_trace: list[dict[str, Any]] = []
    notes: list[str] = []
    stop_reason = ""
    usage_total = empty_token_usage()
    client = TargetContextRecallAgentClient(config_path)
    available_counts = available_context_counts(target_handle, output_root=output_root)
    navigation_memory = build_initial_navigation_memory(
        target_context_base,
        available_counts,
    )

    for round_index in range(1, max(int(max_recall_rounds), 0) + 1):
        navigation_summary_before_round = summarize_navigation_memory(navigation_memory)
        request_payload = build_recall_payload(
            target_context_base=target_context_base,
            available_context_counts=available_counts,
            accumulated_items=items,
            navigation_memory=navigation_summary_before_round,
            recent_rounds=_recent_rounds_for_prompt(planner_trace),
            round_index=round_index,
            max_recall_rounds=max_recall_rounds,
            max_tools_per_round=max_tools_per_round,
        )
        decision, decision_meta = client.decide_next_round(request_payload)
        usage_total = add_token_usage(usage_total, dict(decision_meta.get("usage") or {}))
        model_tool_requests = [item.model_dump(mode="json") for item in decision.tool_requests]
        context_needs = [item.model_dump(mode="json") for item in decision.context_needs]
        need_resolution_state = _resolve_context_needs_via_memory(
            context_needs=context_needs,
            target_handle=target_handle,
            items=items,
            output_root=output_root,
        )
        unresolved_needs = list(need_resolution_state.get("unresolved_needs") or [])
        effective_model_tool_requests = (
            list(model_tool_requests)
            if not context_needs or unresolved_needs
            else []
        )
        derived_requests = _derive_tool_requests_from_unresolved_needs(
            unresolved_needs=unresolved_needs,
            items=items,
            available_context_counts=available_counts,
            target_context_base=target_context_base,
        )
        sanitized_requests = _sanitize_tool_requests(
            derived_requests + effective_model_tool_requests,
            max_tools_per_round=max_tools_per_round,
        )
        sanitized_requests, bootstrap_trace = _apply_bootstrap_context_policy(
            tool_requests=sanitized_requests,
            items=items,
            available_context_counts=available_counts,
            max_tools_per_round=max_tools_per_round,
        )
        sanitized_requests, graph_priority_trace = _apply_graph_priority_policy(
            tool_requests=sanitized_requests,
            navigation_summary=navigation_summary_before_round,
            items=items,
            round_index=round_index,
            max_tools_per_round=max_tools_per_round,
            decision_ready_to_stop=bool(decision.ready_to_stop or not decision.needs_more_context),
            allow_graph_followup=bool(
                list(need_resolution_state.get("unresolved_needs") or [])
                or sanitized_requests
                or _graph_question_is_open(navigation_summary_before_round)
            ),
        )
        round_trace: dict[str, Any] = {
            "round_index": round_index,
            "reasoning": decision.reasoning,
            "missing_context_types": list(decision.missing_context_types or []),
            "sufficient_context_signals": list(decision.sufficient_context_signals or []),
            "needs_more_context": bool(decision.needs_more_context),
            "ready_to_stop": bool(decision.ready_to_stop),
            "stop_reason": str(decision.stop_reason or ""),
            "decision_meta": dict(decision_meta),
            "context_needs": list(need_resolution_state.get("normalized_needs") or []),
            "need_resolution": list(need_resolution_state.get("need_resolution") or []),
            "memory_probe_trace": list(need_resolution_state.get("memory_probe_trace") or []),
            "derived_tool_requests": list(derived_requests),
            "model_tool_requests": list(model_tool_requests),
            "effective_model_tool_requests": list(effective_model_tool_requests),
            "tool_requests": sanitized_requests,
            "bootstrap_trace": bootstrap_trace,
            "graph_priority_trace": graph_priority_trace,
            "tool_results": list(need_resolution_state.get("memory_tool_results") or []),
        }
        if bool(client.config.get("record_full_io", True)):
            round_trace["planner_payload"] = request_payload

        if (
            (decision.ready_to_stop or not decision.needs_more_context)
            and not bool(graph_priority_trace.get("applied"))
            and not sanitized_requests
        ):
            raw_stop_reason = str(decision.stop_reason or "").strip()
            if raw_stop_reason:
                round_trace["model_stop_reason"] = raw_stop_reason
            stop_reason = _normalize_stop_reason(raw_stop_reason, default="agent_converged")
            navigation_memory = update_navigation_memory_after_round(
                navigation_memory,
                round_index=round_index,
                tool_requests=sanitized_requests,
                tool_results=list(round_trace.get("tool_results") or []),
                accumulated_items=items,
                available_context_counts=available_counts,
                stop_reason=stop_reason,
                ready_to_stop=True,
                note=f"Planner converged at round {round_index}.",
            )
            round_trace["navigation_memory_after_round"] = summarize_navigation_memory(navigation_memory)
            planner_trace.append(round_trace)
            break

        round_added_units = sum(int(item.get("new_units") or 0) for item in round_trace["tool_results"])
        round_added_ids: list[str] = []
        for tool_meta in round_trace["tool_results"]:
            for context_id in tool_meta.get("new_context_ids") or []:
                token = str(context_id or "").strip()
                if token and token not in round_added_ids:
                    round_added_ids.append(token)
        for tool_request in sanitized_requests:
            units, tool_meta = execute_tool_request(
                tool_request,
                target_handle=target_handle,
                accumulated_items=items,
                output_root=output_root,
            )
            added_count, added_ids = merge_context_items(
                target_handle,
                items,
                units,
                source_tool=str(tool_meta.get("tool_name") or ""),
                retrieval_round=round_index,
            )
            round_added_units += added_count
            round_added_ids.extend(added_ids)
            tool_meta["new_units"] = added_count
            tool_meta["new_context_ids"] = added_ids
            round_trace["tool_results"].append(tool_meta)

        if (
            bool(decision.needs_more_context)
            and bool(list(need_resolution_state.get("normalized_needs") or []))
            and not sanitized_requests
            and not unresolved_needs
            and round_added_units <= 0
            and not bool(decision.ready_to_stop)
        ):
            stop_reason = "memory_needs_satisfied"
            notes.append("Planner requested additional context, but all declared context needs were already satisfied from memory.")
            round_trace["stop_reason"] = stop_reason
            round_trace["round_added_units"] = round_added_units
            round_trace["round_added_context_ids"] = round_added_ids
            round_trace["round_has_info_signal"] = any(
                _tool_result_has_signal(tool_meta)
                for tool_meta in round_trace["tool_results"]
            )
            round_trace["context_summary_after_round"] = context_summary(items)
            navigation_memory = update_navigation_memory_after_round(
                navigation_memory,
                round_index=round_index,
                tool_requests=sanitized_requests,
                tool_results=list(round_trace.get("tool_results") or []),
                accumulated_items=items,
                available_context_counts=available_counts,
                stop_reason=stop_reason,
                ready_to_stop=True,
                note="Declared context needs were already satisfied from memory.",
            )
            round_trace["navigation_memory_after_round"] = summarize_navigation_memory(navigation_memory)
            retrieval_trace.extend(list(round_trace.get("tool_results") or []))
            planner_trace.append(round_trace)
            break

        round_trace["round_added_units"] = round_added_units
        round_trace["round_added_context_ids"] = round_added_ids
        round_trace["round_has_info_signal"] = any(
            _tool_result_has_signal(tool_meta)
            for tool_meta in round_trace["tool_results"]
        )
        round_trace["context_summary_after_round"] = context_summary(items)
        navigation_memory = update_navigation_memory_after_round(
            navigation_memory,
            round_index=round_index,
            tool_requests=sanitized_requests,
            tool_results=list(round_trace.get("tool_results") or []),
            accumulated_items=items,
            available_context_counts=available_counts,
        )
        round_trace["navigation_memory_after_round"] = summarize_navigation_memory(navigation_memory)
        retrieval_trace.extend(list(round_trace.get("tool_results") or []))
        planner_trace.append(round_trace)

        if round_added_units <= 0 and not bool(round_trace.get("round_has_info_signal")):
            stop_reason = "stagnated"
            notes.append("Agent-planned retrieval produced no new context; forced convergence.")
            navigation_memory = update_navigation_memory_after_round(
                navigation_memory,
                round_index=round_index,
                tool_requests=sanitized_requests,
                tool_results=[],
                accumulated_items=items,
                available_context_counts=available_counts,
                stop_reason=stop_reason,
                note="Forced convergence after zero-gain retrieval round.",
            )
            break

    if not stop_reason:
        stop_reason = "max_recall_rounds_reached"
        navigation_memory = update_navigation_memory_after_round(
            navigation_memory,
            round_index=max(int(max_recall_rounds), 0),
            tool_requests=[],
            tool_results=[],
            accumulated_items=items,
            available_context_counts=available_counts,
            stop_reason=stop_reason,
            note="Reached max recall rounds.",
        )

    return SharedContextSession(
        schema_version=SHARED_SESSION_SCHEMA,
        target_handle=target_handle,
        target_context_base=target_context_base,
        context_items=items,
        retrieval_trace=retrieval_trace,
        planner_trace=planner_trace,
        navigation_memory=navigation_memory,
        summary=_build_augmented_context_summary(items=items, planner_trace=planner_trace),
        retrieval_mode="agent_iterative",
        options={
            "max_recall_rounds": max(int(max_recall_rounds), 0),
            "max_tools_per_round": max(int(max_tools_per_round), 0),
            "planner_provider": client.provider,
            "planner_model": ((client.config.get("openai") or {}).get("model")),
            "planner_usage": usage_total,
            "current_text_seed_ids": text_context_seed_ids(items),
        },
        notes=notes,
        stop_reason=stop_reason,
    )


def build_shared_context_session(
    target_context_base_or_handle: TargetContextBase | TargetHandle | dict[str, Any],
    *,
    output_root: str | Path | None = None,
    same_class_limit: int = 2,
    related_test_limit: int = 2,
    graph_limit: int = 4,
    graph_relation_types: list[str] | None = None,
    materialize_base: bool = False,
    retrieval_mode: str = "agent_iterative",
    max_recall_rounds: int = 3,
    max_tools_per_round: int = 3,
    config_path: str | None = None,
    allow_agent_fallback: bool = True,
) -> SharedContextSession:
    if isinstance(target_context_base_or_handle, TargetContextBase):
        target_context_base = target_context_base_or_handle
    else:
        target_context_base = build_target_context_base(
            target_context_base_or_handle,
            output_root=output_root,
        )

    if materialize_base:
        materialize_target_context_base(target_context_base, output_root=output_root)

    if str(retrieval_mode or "").strip().lower() == "deterministic":
        return _build_deterministic_shared_context_session(
            target_context_base,
            output_root=output_root,
            same_class_limit=same_class_limit,
            related_test_limit=related_test_limit,
            graph_limit=graph_limit,
            graph_relation_types=graph_relation_types,
        )

    try:
        return _build_agent_shared_context_session(
            target_context_base,
            output_root=output_root,
            max_recall_rounds=max_recall_rounds,
            max_tools_per_round=max_tools_per_round,
            config_path=config_path,
        )
    except Exception as exc:
        if not allow_agent_fallback:
            raise
        session = _build_deterministic_shared_context_session(
            target_context_base,
            output_root=output_root,
            same_class_limit=same_class_limit,
            related_test_limit=related_test_limit,
            graph_limit=graph_limit,
            graph_relation_types=graph_relation_types,
        )
        session.retrieval_mode = "deterministic_fallback"
        session.notes.append(f"agent_iterative_failed: {exc}")
        session.options["agent_failure"] = str(exc)
        session.options["requested_retrieval_mode"] = str(retrieval_mode or "")
        session.options["max_recall_rounds"] = max(int(max_recall_rounds), 0)
        session.options["max_tools_per_round"] = max(int(max_tools_per_round), 0)
        session.stop_reason = "agent_failed_fallback_deterministic"
        if session.navigation_memory is not None:
            session.navigation_memory.notes.append(f"agent_iterative_failed: {exc}")
            session.navigation_memory.summary = summarize_navigation_memory(session.navigation_memory)
        return session


def focused_context_items(session: SharedContextSession) -> list[ContextItem]:
    summary = dict(session.summary or {})
    pruning = dict(summary.get("necessity_pruning") or {})
    focused_ids = [
        str(item).strip()
        for item in pruning.get("focused_context_ids") or []
        if str(item).strip()
    ]
    if not focused_ids:
        return list(session.context_items)
    focused_id_set = set(focused_ids)
    items: list[ContextItem] = []
    for item in session.context_items:
        key = _context_item_key(item)
        if key in focused_id_set:
            items.append(item)
    return items or list(session.context_items)

def materialize_shared_context_session(
    session: SharedContextSession,
    *,
    output_root: str | Path | None = None,
) -> Path:
    target_dir = target_context_method_dir(
        session.target_handle,
        output_root=output_root,
    )
    target_dir.mkdir(parents=True, exist_ok=True)
    output_path = target_dir / "shared_context_session.json"
    write_json(output_path, session.to_dict())
    summary = dict(session.summary or {})
    need_hit_trace = summary.get("need_hit_trace")
    if isinstance(need_hit_trace, list):
        write_json(target_dir / "need_hit_trace.json", need_hit_trace)
    necessity_pruning = summary.get("necessity_pruning")
    if isinstance(necessity_pruning, dict):
        write_json(target_dir / "context_necessity.json", necessity_pruning)
    return output_path

def shared_context_session_path(
    target_handle: TargetHandle,
    *,
    output_root: str | Path | None = None,
) -> Path:
    return target_context_method_dir(
        target_handle,
        output_root=output_root,
    ) / "shared_context_session.json"


def _target_context_base_from_payload(payload: dict[str, Any]) -> TargetContextBase:
    from agent.injector.structural_types import TargetForestView, TargetSemanticProfile

    semantic_payload = payload.get("target_semantic_profile")
    return TargetContextBase(
        schema_version=str(payload.get("schema_version") or ""),
        target_handle=TargetHandle.from_payload(dict(payload.get("target_handle") or {})),
        target_forests=[
            TargetForestView.from_payload(item)
            for item in payload.get("target_forests") or []
            if isinstance(item, dict)
        ],
        target_semantic_profile=TargetSemanticProfile.from_payload(dict(semantic_payload))
        if isinstance(semantic_payload, dict)
        else None,
        summary=dict(payload.get("summary") or {}),
    )


def _navigation_memory_from_payload(payload: dict[str, Any] | None) -> NavigationMemory | None:
    if not isinstance(payload, dict) or not payload:
        return None
    return NavigationMemory(
        schema_version=str(payload.get("schema_version") or ""),
        target_handle=TargetHandle.from_payload(dict(payload.get("target_handle") or {})),
        frontier_handles=[
            NavigationHandle(
                handle_id=str(item.get("handle_id") or ""),
                handle_type=str(item.get("handle_type") or ""),
                label=str(item.get("label") or ""),
                status=str(item.get("status") or "frontier"),
                priority=float(item.get("priority") or 0.0),
                discovered_round=int(item.get("discovered_round") or 0),
                discovered_from=[str(value) for value in item.get("discovered_from") or []],
                supporting_context_ids=[str(value) for value in item.get("supporting_context_ids") or []],
                last_round_touched=int(item.get("last_round_touched") or 0),
                why_it_matters=str(item.get("why_it_matters") or ""),
                metadata=dict(item.get("metadata") or {}),
            )
            for item in payload.get("frontier_handles") or []
            if isinstance(item, dict)
        ],
        open_questions=[
            NavigationQuestion(
                question_id=str(item.get("question_id") or ""),
                question=str(item.get("question") or ""),
                question_type=str(item.get("question_type") or ""),
                status=str(item.get("status") or "open"),
                supporting_handle_ids=[str(value) for value in item.get("supporting_handle_ids") or []],
                supporting_context_ids=[str(value) for value in item.get("supporting_context_ids") or []],
                contradicting_context_ids=[str(value) for value in item.get("contradicting_context_ids") or []],
                resolution_note=str(item.get("resolution_note") or ""),
            )
            for item in payload.get("open_questions") or []
            if isinstance(item, dict)
        ],
        hypothesis_board=[
            NavigationHypothesis(
                hypothesis_id=str(item.get("hypothesis_id") or ""),
                statement=str(item.get("statement") or ""),
                status=str(item.get("status") or "open"),
                confidence=float(item.get("confidence") or 0.0),
                evidence_for=[str(value) for value in item.get("evidence_for") or []],
                evidence_against=[str(value) for value in item.get("evidence_against") or []],
                note=str(item.get("note") or ""),
            )
            for item in payload.get("hypothesis_board") or []
            if isinstance(item, dict)
        ],
        tool_history=[
            NavigationToolHistoryEntry(
                entry_id=str(item.get("entry_id") or ""),
                round_index=int(item.get("round_index") or 0),
                tool_name=str(item.get("tool_name") or ""),
                request_fingerprint=str(item.get("request_fingerprint") or ""),
                subgoal=str(item.get("subgoal") or ""),
                outcome=str(item.get("outcome") or ""),
                new_units=int(item.get("new_units") or 0),
                new_roles=[str(value) for value in item.get("new_roles") or []],
                new_context_ids=[str(value) for value in item.get("new_context_ids") or []],
                note=str(item.get("note") or ""),
            )
            for item in payload.get("tool_history") or []
            if isinstance(item, dict)
        ],
        notes=[str(item) for item in payload.get("notes") or []],
        summary=dict(payload.get("summary") or {}),
    )


def shared_context_session_from_payload(payload: dict[str, Any]) -> SharedContextSession:
    if payload.get("schema_version") != SHARED_SESSION_SCHEMA:
        raise ValueError("Incompatible shared context. Rebuild it using the current test selection policy.")
    return SharedContextSession(
        schema_version=str(payload.get("schema_version") or ""),
        target_handle=TargetHandle.from_payload(dict(payload.get("target_handle") or {})),
        target_context_base=_target_context_base_from_payload(dict(payload.get("target_context_base") or {})),
        context_items=[
            ContextItem.from_runtime_unit(
                dict(item),
                source_tool=str(item.get("source_tool") or ""),
                retrieval_round=int(item.get("retrieval_round") or 0),
            )
            for item in payload.get("context_items") or []
            if isinstance(item, dict)
        ],
        retrieval_trace=[dict(item) for item in payload.get("retrieval_trace") or [] if isinstance(item, dict)],
        planner_trace=[dict(item) for item in payload.get("planner_trace") or [] if isinstance(item, dict)],
        navigation_memory=_navigation_memory_from_payload(payload.get("navigation_memory")),
        summary=dict(payload.get("summary") or {}),
        retrieval_mode=str(payload.get("retrieval_mode") or ""),
        options=dict(payload.get("options") or {}),
        notes=[str(item) for item in payload.get("notes") or []],
        stop_reason=str(payload.get("stop_reason") or ""),
    )


def load_shared_context_session(path: str | Path) -> SharedContextSession:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    return shared_context_session_from_payload(dict(payload))


def load_existing_shared_context_session(
    target_handle: TargetHandle,
    *,
    output_root: str | Path | None = None,
) -> tuple[SharedContextSession | None, Path]:
    path = shared_context_session_path(target_handle, output_root=output_root)
    if not path.exists():
        return None, path
    return load_shared_context_session(path), path

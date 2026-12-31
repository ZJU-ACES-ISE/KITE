from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from agent.runtime.fixed_view_loader import get_method_target, load_runtime_view
from agent.runtime.graph_walk import walk_method_graph
from agent.runtime.policy import get_context_profile
from agent.runtime.query_planner import build_method_context_query
from agent.runtime.retrieval_engine import retrieve_context_for_method_target


CODE_ROOT = Path(__file__).resolve().parents[2]
SUPPORT_ROOT = CODE_ROOT / "support"
if str(SUPPORT_ROOT) not in sys.path:
    sys.path.insert(0, str(SUPPORT_ROOT))

from support.defects4j_context import runtime_context_storage_dir  # type: ignore


def _now_stamp() -> str:
    return datetime.now(timezone.utc).isoformat().replace(":", "-")


def _iterative_bundle_output_path(output_root: str | Path | None, instance_id: str, profile_name: str, method_target_id: str) -> Path:
    safe_profile = "".join(ch if ch.isalnum() or ch in {"_", "-", "."} else "_" for ch in profile_name) or "generic"
    safe_method_target = "".join(ch if ch.isalnum() or ch in {"_", "-", "."} else "_" for ch in method_target_id) or "method_target"
    root = Path(output_root) if output_root is not None else CODE_ROOT / "output"
    bundle_dir = runtime_context_storage_dir(root, instance_id) / "bundles"
    bundle_dir.mkdir(parents=True, exist_ok=True)
    return bundle_dir / f"iterative__{safe_profile}__{safe_method_target}__{_now_stamp()}.json"


def _compact_ws(text: str | None) -> str:
    return " ".join(str(text or "").split()).strip()


def _merge_unique(values: list[str]) -> list[str]:
    result: list[str] = []
    seen: set[str] = set()
    for value in values:
        token = _compact_ws(value)
        if not token:
            continue
        key = token.lower()
        if key in seen:
            continue
        seen.add(key)
        result.append(token)
    return result


def _normalized_requirements(profile: dict[str, Any], extra_requirements: list[str] | None = None) -> set[str]:
    return {
        str(item or "").strip().lower()
        for item in list(profile.get("extra_requirements") or []) + list(extra_requirements or [])
        if str(item or "").strip()
    }


def _context_identity(unit: dict[str, Any]) -> tuple[Any, ...]:
    context_id = str(unit.get("context_id") or "")
    if context_id:
        return ("context_id", context_id)
    return (
        str(unit.get("file_path") or ""),
        str(unit.get("role") or ""),
        str(unit.get("class_name") or ""),
        str(unit.get("method_signature") or ""),
        int(unit.get("start_line") or 0),
        int(unit.get("end_line") or 0),
        str(unit.get("snippet_text") or ""),
    )


def _merge_context_units(existing: list[dict[str, Any]], incoming: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    merged = list(existing)
    seen = {_context_identity(unit) for unit in existing}
    added: list[dict[str, Any]] = []
    for unit in incoming:
        identity = _context_identity(unit)
        if identity in seen:
            continue
        seen.add(identity)
        snapshot = dict(unit)
        merged.append(snapshot)
        added.append(snapshot)
    merged.sort(
        key=lambda item: (
            str(item.get("file_path") or ""),
            int(item.get("start_line") or 0),
            str(item.get("role") or ""),
            str(item.get("context_id") or ""),
        )
    )
    return merged, added


def _group_context_units(units: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for unit in units:
        file_path = str(unit.get("file_path") or "<text>")
        grouped.setdefault(file_path, []).append(dict(unit))
    result: list[dict[str, Any]] = []
    for file_path, items in grouped.items():
        items.sort(
            key=lambda item: (
                int(item.get("start_line") or 0),
                str(item.get("role") or ""),
                str(item.get("context_id") or ""),
            )
        )
        result.append(
            {
                "file_path": file_path,
                "units": items,
            }
        )
    result.sort(key=lambda item: str(item.get("file_path") or ""))
    return result


def _match_target_method_unit(runtime_view: dict[str, Any], method_target: dict[str, Any]) -> dict[str, Any] | None:
    runtime_repo_context_index = runtime_view.get("runtime_repo_context_index") or {}
    for unit in runtime_repo_context_index.get("context_units") or []:
        if str(unit.get("role") or "") != "target_method":
            continue
        if str(unit.get("symbol_id") or "") and str(unit.get("symbol_id") or "") == str(method_target.get("symbol_id") or ""):
            return dict(unit)
        if (
            str(unit.get("file_path") or "") == str(method_target.get("file_path") or "")
            and str(unit.get("class_name") or "") == str(method_target.get("class_name") or "")
            and str(unit.get("method_signature") or "") == str(method_target.get("method_signature") or "")
        ):
            return dict(unit)
    return None


def _collect_units_by_role(
    runtime_view: dict[str, Any],
    *,
    roles: set[str],
    file_path: str | None = None,
    class_name: str | None = None,
    exclude_signature: str | None = None,
    limit: int = 8,
) -> list[dict[str, Any]]:
    runtime_repo_context_index = runtime_view.get("runtime_repo_context_index") or {}
    result = []
    for unit in runtime_repo_context_index.get("context_units") or []:
        role = str(unit.get("role") or "")
        if role not in roles:
            continue
        if file_path and str(unit.get("file_path") or "") != file_path:
            continue
        if class_name and str(unit.get("class_name") or "") != class_name:
            continue
        if exclude_signature and str(unit.get("method_signature") or "") == exclude_signature:
            continue
        result.append(dict(unit))
    result.sort(
        key=lambda item: (
            str(item.get("file_path") or ""),
            int(item.get("start_line") or 0),
            str(item.get("method_signature") or ""),
        )
    )
    return result[: max(int(limit), 0)]


def _collect_related_tests(runtime_view: dict[str, Any], method_target: dict[str, Any], limit: int = 10) -> list[dict[str, Any]]:
    runtime_repo_context_index = runtime_view.get("runtime_repo_context_index") or {}
    target_symbol_id = str(method_target.get("symbol_id") or "")
    directly_linked_ids: set[str] = set()
    for relation in runtime_repo_context_index.get("relations") or []:
        relation_type = str(relation.get("type") or "")
        from_id = str(relation.get("from_id") or "")
        to_id = str(relation.get("to_id") or "")
        if relation_type == "TESTED_BY" and from_id == target_symbol_id and to_id:
            directly_linked_ids.add(to_id)
        if relation_type == "TESTS" and to_id == target_symbol_id and from_id:
            directly_linked_ids.add(from_id)
    ranked: list[tuple[int, dict[str, Any]]] = []
    for unit in runtime_repo_context_index.get("context_units") or []:
        role = str(unit.get("role") or "")
        if role != "relevant_test":
            continue
        symbol_id = str(unit.get("symbol_id") or "")
        priority = 2
        if symbol_id and symbol_id in directly_linked_ids:
            priority = -1
        ranked.append((priority, dict(unit)))
    ranked.sort(
        key=lambda item: (
            item[0],
            str(item[1].get("file_path") or ""),
            int(item[1].get("start_line") or 0),
        )
    )
    return [item for _, item in ranked[: max(int(limit), 0)]]


def _candidate_text_seed_ids(runtime_view: dict[str, Any], collected_units: list[dict[str, Any]]) -> list[str]:
    result: list[str] = []
    for unit in collected_units:
        if str(unit.get("role") or "") == "readme_text":
            candidate = str(unit.get("symbol_id") or "")
            if candidate:
                result.append(candidate)
    if result:
        return _merge_unique(result)
    runtime_repo_context_index = runtime_view.get("runtime_repo_context_index") or {}
    fallback = [
        str(node.get("node_id") or "")
        for node in runtime_repo_context_index.get("text_nodes") or []
        if str(node.get("node_id") or "")
    ]
    return _merge_unique(fallback)


def _expand_text_context(runtime_view: dict[str, Any], seed_text_node_id: str, hops: int = 1) -> list[dict[str, Any]]:
    runtime_repo_context_index = runtime_view.get("runtime_repo_context_index") or {}
    text_nodes = {
        str(node.get("node_id") or ""): dict(node)
        for node in runtime_repo_context_index.get("text_nodes") or []
        if str(node.get("node_id") or "")
    }
    if seed_text_node_id not in text_nodes:
        return []
    adjacency: dict[str, set[str]] = {}
    for relation in runtime_repo_context_index.get("relations") or []:
        if str(relation.get("type") or "") != "NEXT_CHUNK":
            continue
        from_id = str(relation.get("from_id") or "")
        to_id = str(relation.get("to_id") or "")
        if from_id not in text_nodes or to_id not in text_nodes:
            continue
        adjacency.setdefault(from_id, set()).add(to_id)
        adjacency.setdefault(to_id, set()).add(from_id)
    visited = {seed_text_node_id}
    frontier = [(seed_text_node_id, 0)]
    while frontier:
        current_id, depth = frontier.pop(0)
        if depth >= max(int(hops), 0):
            continue
        for next_id in adjacency.get(current_id, set()):
            if next_id in visited:
                continue
            visited.add(next_id)
            frontier.append((next_id, depth + 1))
    return [
        dict(unit)
        for unit in runtime_repo_context_index.get("context_units") or []
        if str(unit.get("symbol_id") or "") in visited
    ]


def _available_counts(runtime_view: dict[str, Any], method_target: dict[str, Any]) -> dict[str, int]:
    runtime_repo_context_index = runtime_view.get("runtime_repo_context_index") or {}
    file_path = str(method_target.get("file_path") or "")
    class_name = str(method_target.get("class_name") or "")
    method_signature = str(method_target.get("method_signature") or "")
    counts = {
        "target_method": 0,
        "same_class": 0,
        "relevant_test": 0,
        "readme_text": 0,
    }
    for unit in runtime_repo_context_index.get("context_units") or []:
        role = str(unit.get("role") or "")
        if role == "target_method" and str(unit.get("method_signature") or "") == method_signature:
            counts["target_method"] += 1
        elif (
            role == "sibling_method"
            and str(unit.get("file_path") or "") == file_path
            and str(unit.get("class_name") or "") == class_name
        ):
            counts["same_class"] += 1
        elif role == "relevant_test":
            counts["relevant_test"] += 1
        elif role == "readme_text":
            counts["readme_text"] += 1
    return counts


def _collected_counts(collected_units: list[dict[str, Any]], method_target: dict[str, Any]) -> dict[str, int]:
    file_path = str(method_target.get("file_path") or "")
    class_name = str(method_target.get("class_name") or "")
    method_signature = str(method_target.get("method_signature") or "")
    counts = {
        "target_method": 0,
        "same_class": 0,
        "relevant_test": 0,
        "readme_text": 0,
    }
    for unit in collected_units:
        role = str(unit.get("role") or "")
        if role == "target_method" and str(unit.get("method_signature") or "") == method_signature:
            counts["target_method"] += 1
        elif (
            role == "sibling_method"
            and str(unit.get("file_path") or "") == file_path
            and str(unit.get("class_name") or "") == class_name
        ):
            counts["same_class"] += 1
        elif role == "relevant_test":
            counts["relevant_test"] += 1
        elif role == "readme_text":
            counts["readme_text"] += 1
    return counts


def _required_counts(
    profile: dict[str, Any],
    available_counts: dict[str, int],
    *,
    extra_requirements: list[str] | None = None,
) -> dict[str, int]:
    requirements = _normalized_requirements(profile, extra_requirements)
    iterative_defaults = dict(profile.get("iterative_defaults") or {})
    same_class_limit = int(iterative_defaults.get("same_class_limit") or 8)
    test_limit = int(iterative_defaults.get("test_limit") or 10)
    text_limit = int(iterative_defaults.get("text_limit") or 4)
    return {
        "target_method": 1 if "target_method" in requirements else 0,
        "same_class": min(available_counts.get("same_class", 0), same_class_limit) if "same_class" in requirements else 0,
        "relevant_test": min(available_counts.get("relevant_test", 0), test_limit) if "relevant_test" in requirements else 0,
        "readme_text": min(available_counts.get("readme_text", 0), text_limit)
        if requirements & {"readme", "readme_text", "text_context"}
        else 0,
    }


def _coverage_summary(
    profile: dict[str, Any],
    runtime_view: dict[str, Any],
    method_target: dict[str, Any],
    collected_units: list[dict[str, Any]],
    *,
    extra_requirements: list[str] | None = None,
) -> dict[str, Any]:
    available = _available_counts(runtime_view, method_target)
    required = _required_counts(profile, available, extra_requirements=extra_requirements)
    collected = _collected_counts(collected_units, method_target)
    slots = {}
    missing_slots: list[str] = []
    for slot, required_count in required.items():
        available_count = int(available.get(slot) or 0)
        collected_count = int(collected.get(slot) or 0)
        if required_count <= 0:
            status = "not_required"
            satisfied = True
        elif available_count <= 0:
            status = "unavailable_in_runtime_view"
            satisfied = True
        elif collected_count >= required_count:
            status = "covered"
            satisfied = True
        else:
            status = "missing"
            satisfied = False
            missing_slots.append(slot)
        slots[slot] = {
            "required_count": required_count,
            "available_count": available_count,
            "collected_count": collected_count,
            "satisfied": satisfied,
            "status": status,
            "missing_count": max(required_count - collected_count, 0),
        }
    return {
        "complete": not missing_slots,
        "missing_slots": missing_slots,
        "available_counts": available,
        "required_counts": required,
        "collected_counts": collected,
        "slots": slots,
    }


def _slot_description(slot: str) -> str:
    mapping = {
        "target_method": "the target method implementation",
        "same_class": "same-class neighboring methods",
        "relevant_test": "relevant regression tests",
        "readme_text": "repository documentation snippets",
    }
    return mapping.get(slot, slot)


def _attempt_counts(iteration_trace: list[dict[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for item in iteration_trace:
        for slot in item.get("planner", {}).get("focus_slots") or []:
            counts[slot] = counts.get(slot, 0) + 1
    return counts


def _plan_iteration(
    *,
    instance_id: str,
    method_target_id: str,
    profile_name: str,
    profile: dict[str, Any],
    method_target: dict[str, Any],
    runtime_view: dict[str, Any],
    collected_units: list[dict[str, Any]],
    iteration_trace: list[dict[str, Any]],
    round_index: int,
    essential_query: str = "",
    extra_requirements: list[str] | None = None,
    constraints: dict[str, Any] | None = None,
    budget: dict[str, Any] | None = None,
    output_root: str | Path | None = None,
) -> dict[str, Any]:
    coverage = _coverage_summary(
        profile,
        runtime_view,
        method_target,
        collected_units,
        extra_requirements=extra_requirements,
    )
    if coverage["complete"]:
        return {
            "needs_more_context": False,
            "reasoning": "All required fixed-only context slots are already covered.",
            "coverage": coverage,
        }
    attempts = _attempt_counts(iteration_trace)
    missing_slots = list(coverage.get("missing_slots") or [])
    untried_slots = [slot for slot in missing_slots if attempts.get(slot, 0) == 0]
    focus_slots = untried_slots[:3] if untried_slots else missing_slots[:3]
    if not focus_slots:
        return {
            "needs_more_context": False,
            "reasoning": "No additional fixed-only context slot remains actionable.",
            "coverage": coverage,
        }
    iterative_defaults = dict(profile.get("iterative_defaults") or {})
    text_context_after_round = int(iterative_defaults.get("text_context_after_round") or 2)
    tool_plan = ["retrieve_context"]
    if "same_class" in focus_slots:
        tool_plan.append("expand_same_class")
    if "relevant_test" in focus_slots:
        tool_plan.append("get_related_tests")
    if "readme_text" in focus_slots and (round_index + 1) >= text_context_after_round:
        tool_plan.extend(["walk_method_graph", "expand_text_context"])
    if not untried_slots:
        tool_plan.append("walk_method_graph")
    merged_extra_requirements = _merge_unique(list(profile.get("extra_requirements") or []) + list(extra_requirements or []) + focus_slots)
    missing_text = ", ".join([_slot_description(slot) for slot in focus_slots])
    default_query = (
        f"Retrieve the remaining fixed-only context needed for {method_target.get('method_signature')} "
        f"by focusing on {missing_text}."
    )
    query = build_method_context_query(
        instance_id,
        method_target_id,
        profile_name=profile_name,
        purpose=str(profile.get("purpose") or "injection_planning"),
        essential_query=_compact_ws(essential_query) or default_query,
        extra_requirements=merged_extra_requirements,
        constraints=constraints,
        budget=budget,
        output_root=output_root,
    )
    reasoning = (
        f"Planner round {round_index + 1}: current bundle is still missing {missing_text}. "
        f"Use {', '.join(tool_plan)} to补全这些 fixed-only context slots."
    )
    if not reasoning.isascii():
        reasoning = (
            f"Planner round {round_index + 1}: current bundle is still missing {missing_text}. "
            f"Use {', '.join(tool_plan)} to fill the remaining fixed-only context slots."
        )
    return {
        "needs_more_context": True,
        "reasoning": reasoning,
        "coverage": coverage,
        "focus_slots": focus_slots,
        "tool_plan": _merge_unique(tool_plan),
        "query": query,
    }


def build_iterative_method_context_bundle(
    instance_id: str,
    method_target_id: str,
    *,
    profile_name: str = "repair",
    essential_query: str = "",
    extra_requirements: list[str] | None = None,
    constraints: dict[str, Any] | None = None,
    budget: dict[str, Any] | None = None,
    output_root: str | Path | None = None,
    prefer_ast: bool = False,
    max_refined_query_loop: int | None = None,
) -> tuple[dict[str, Any], Path]:
    profile = get_context_profile(profile_name)
    runtime_view = load_runtime_view(instance_id, output_root=output_root)
    runtime_instance = runtime_view.get("runtime_instance") or {}
    method_target = dict(get_method_target(instance_id, method_target_id, output_root=output_root))
    effective_extra_requirements = _merge_unique(list(extra_requirements or []))
    iterative_defaults = dict(profile.get("iterative_defaults") or {})
    max_rounds = int(max_refined_query_loop or iterative_defaults.get("max_refined_query_loop") or 3)
    max_stagnation_rounds = int(iterative_defaults.get("max_stagnation_rounds") or 1)
    graph_max_hops = int(iterative_defaults.get("graph_max_hops") or 3)
    same_class_limit = int(iterative_defaults.get("same_class_limit") or 8)
    test_limit = int(iterative_defaults.get("test_limit") or 10)
    text_limit = int(iterative_defaults.get("text_limit") or 4)
    graph_limit = int(iterative_defaults.get("graph_limit") or 12)
    target_code = _match_target_method_unit(runtime_view, method_target)
    collected_units: list[dict[str, Any]] = []
    if target_code:
        collected_units, _ = _merge_context_units(collected_units, [target_code])
    else:
        collected_units, _ = _merge_context_units(
            collected_units,
            [
                {
                    "context_id": "",
                    "file_path": method_target.get("file_path"),
                    "class_name": method_target.get("class_name"),
                    "method_signature": method_target.get("method_signature"),
                    "start_line": method_target.get("start_line"),
                    "end_line": method_target.get("end_line"),
                    "role": "target_method",
                    "snippet_text": "",
                }
            ],
        )
    iteration_trace: list[dict[str, Any]] = []
    retrieval_output_paths: list[str] = []
    accumulated_memory_hits: set[str] = set()
    accumulated_repo_hits: set[str] = set()
    stagnation_rounds = 0
    stop_reason = "max_refined_query_loop_reached"
    final_coverage = _coverage_summary(
        profile,
        runtime_view,
        method_target,
        collected_units,
        extra_requirements=effective_extra_requirements,
    )

    for round_index in range(max(max_rounds, 0)):
        plan = _plan_iteration(
            instance_id=instance_id,
            method_target_id=method_target_id,
            profile_name=profile_name,
            profile=profile,
            method_target=method_target,
            runtime_view=runtime_view,
            collected_units=collected_units,
            iteration_trace=iteration_trace,
            round_index=round_index,
            essential_query=essential_query,
            extra_requirements=effective_extra_requirements,
            constraints=constraints,
            budget=budget,
            output_root=output_root,
        )
        coverage_before = dict(plan.get("coverage") or {})
        if not plan.get("needs_more_context"):
            stop_reason = "coverage_complete" if (coverage_before.get("complete")) else "no_actionable_gap"
            final_coverage = coverage_before or final_coverage
            break

        query = dict(plan.get("query") or {})
        retrieval_package, retrieval_output_path = retrieve_context_for_method_target(
            instance_id,
            method_target_id,
            purpose=str(query.get("purpose") or str(profile.get("purpose") or "injection_planning")),
            essential_query=str(query.get("essential_query") or ""),
            extra_requirements=list(query.get("extra_requirements") or []),
            constraints=dict(query.get("constraints") or {}),
            budget=dict(query.get("budget") or {}),
            output_root=output_root,
            prefer_ast=prefer_ast,
        )
        retrieval_output_paths.append(str(retrieval_output_path))
        accumulated_memory_hits.update(str(item) for item in retrieval_package.get("memory_hits") or [] if str(item))
        accumulated_repo_hits.update(str(item) for item in retrieval_package.get("repo_hits") or [] if str(item))

        round_units = [dict(unit) for unit in retrieval_package.get("context_units") or []]
        applied_tools: list[str] = ["retrieve_context"]
        expansion_summary: dict[str, Any] = {}

        if "expand_same_class" in set(plan.get("tool_plan") or []):
            siblings = _collect_units_by_role(
                runtime_view,
                roles={"sibling_method"},
                file_path=str(method_target.get("file_path") or ""),
                class_name=str(method_target.get("class_name") or ""),
                exclude_signature=str(method_target.get("method_signature") or ""),
                limit=same_class_limit,
            )
            round_units.extend(siblings)
            applied_tools.append("expand_same_class")
            expansion_summary["same_class"] = {"returned_units": len(siblings)}

        if "get_related_tests" in set(plan.get("tool_plan") or []):
            tests = _collect_related_tests(runtime_view, method_target, limit=test_limit)
            round_units.extend(tests)
            applied_tools.append("get_related_tests")
            expansion_summary["related_tests"] = {"returned_units": len(tests)}

        if "walk_method_graph" in set(plan.get("tool_plan") or []):
            graph_result = walk_method_graph(
                instance_id,
                method_target_id=method_target_id,
                relation_types=["CONTAINS", "DECLARES", "HAS_TEXT", "NEXT_CHUNK", "SAME_CLASS", "TESTS", "TESTED_BY"],
                max_hops=graph_max_hops,
                limit=graph_limit,
                output_root=output_root,
            )
            graph_units = [dict(unit) for unit in graph_result.get("context_units") or []]
            round_units.extend(graph_units)
            applied_tools.append("walk_method_graph")
            expansion_summary["graph_walk"] = {
                "returned_units": len(graph_units),
                "visited_symbol_nodes": len(graph_result.get("visited_symbol_nodes") or []),
                "visited_text_nodes": len(graph_result.get("visited_text_nodes") or []),
                "relations": len(graph_result.get("relations") or []),
            }

        if "expand_text_context" in set(plan.get("tool_plan") or []):
            text_units: list[dict[str, Any]] = []
            for seed_id in _candidate_text_seed_ids(runtime_view, collected_units + round_units):
                text_units.extend(_expand_text_context(runtime_view, seed_id, hops=1))
                if text_units:
                    break
            text_units = _collect_units_by_role(
                {"runtime_repo_context_index": {"context_units": text_units}},
                roles={"readme_text"},
                limit=text_limit,
            )
            round_units.extend(text_units)
            applied_tools.append("expand_text_context")
            expansion_summary["text_context"] = {"returned_units": len(text_units)}

        previous_count = len(collected_units)
        collected_units, added_units = _merge_context_units(collected_units, round_units)
        final_coverage = _coverage_summary(
            profile,
            runtime_view,
            method_target,
            collected_units,
            extra_requirements=effective_extra_requirements,
        )
        new_context_ids = [str(unit.get("context_id") or "") for unit in added_units if str(unit.get("context_id") or "")]
        if len(collected_units) == previous_count:
            stagnation_rounds += 1
        else:
            stagnation_rounds = 0

        iteration_trace.append(
            {
                "round_index": round_index + 1,
                "planner": {
                    "reasoning": plan.get("reasoning"),
                    "focus_slots": list(plan.get("focus_slots") or []),
                    "tool_plan": list(plan.get("tool_plan") or []),
                    "query": query,
                },
                "retriever": {
                    "applied_tools": _merge_unique(applied_tools),
                    "retrieval_output_path": str(retrieval_output_path),
                    "retrieval_stats": dict(retrieval_package.get("stats") or {}),
                    "memory_hits": list(retrieval_package.get("memory_hits") or []),
                    "repo_hits": list(retrieval_package.get("repo_hits") or []),
                    "new_units": len(added_units),
                    "new_context_ids": new_context_ids,
                    "expansion_summary": expansion_summary,
                },
                "coverage_before": coverage_before,
                "coverage_after": final_coverage,
            }
        )

        if final_coverage.get("complete"):
            stop_reason = "coverage_complete"
            break
        if stagnation_rounds >= max_stagnation_rounds:
            stop_reason = "stagnated"
            break
    else:
        stop_reason = "max_refined_query_loop_reached"

    grouped = _group_context_units(collected_units)
    final_memory_units = len([unit for unit in collected_units if unit.get("_from_memory")])
    final_repo_units = len(collected_units) - final_memory_units
    adjacent_same_class_context = [
        dict(unit)
        for unit in collected_units
        if str(unit.get("role") or "") == "sibling_method"
    ][:same_class_limit]
    related_test_context = [
        dict(unit)
        for unit in collected_units
        if str(unit.get("role") or "") == "relevant_test"
    ][:test_limit]
    text_context = [
        dict(unit)
        for unit in collected_units
        if str(unit.get("role") or "") == "readme_text"
    ][:text_limit]
    bundle = {
        "schema_version": "bugforge.agent.iterative_method_context_bundle.v1",
        "retrieval_mode": "iterative",
        "planner_agent": "context_gap_planner",
        "retriever_agent": "tool_context_retriever",
        "instance_id": instance_id,
        "profile_name": str(profile.get("profile_name") or profile_name),
        "method_target_id": method_target_id,
        "method_target": method_target,
        "target_code": target_code
        or {
            "file_path": method_target.get("file_path"),
            "class_name": method_target.get("class_name"),
            "method_signature": method_target.get("method_signature"),
            "start_line": method_target.get("start_line"),
            "end_line": method_target.get("end_line"),
            "snippet_text": "",
        },
        "retrieval_query": build_method_context_query(
            instance_id,
            method_target_id,
            profile_name=profile_name,
            essential_query=essential_query,
            extra_requirements=effective_extra_requirements,
            constraints=constraints,
            budget=budget,
            output_root=output_root,
        ),
        "retrieval_output_path": retrieval_output_paths[-1] if retrieval_output_paths else "",
        "retrieval_output_paths": retrieval_output_paths,
        "retrieved_context": {
            "selected_context_ids": [str(unit.get("context_id") or "") for unit in collected_units if str(unit.get("context_id") or "")],
            "grouped_by_file": grouped,
            "stats": {
                "selected_units": len(collected_units),
                "memory_units": final_memory_units,
                "repo_units": final_repo_units,
                "retrieval_rounds": len(iteration_trace),
            },
            "memory_hits": sorted(accumulated_memory_hits),
            "repo_hits": sorted(accumulated_repo_hits),
        },
        "adjacent_same_class_context": adjacent_same_class_context,
        "related_test_context": related_test_context,
        "text_context": text_context,
        "coverage": final_coverage,
        "iteration_trace": iteration_trace,
        "loop_policy": {
            "max_refined_query_loop": max_rounds,
            "max_stagnation_rounds": max_stagnation_rounds,
            "graph_max_hops": graph_max_hops,
            "same_class_limit": same_class_limit,
            "test_limit": test_limit,
            "text_limit": text_limit,
            "graph_limit": graph_limit,
        },
        "stop_reason": stop_reason,
        "build_test_commands": runtime_instance.get("build_test_commands") or {},
        "view_policy": runtime_instance.get("view_policy") or {},
        "generated_at": _now_stamp(),
    }
    output_path = _iterative_bundle_output_path(output_root, instance_id, str(profile.get("profile_name") or profile_name), method_target_id)
    output_path.write_text(json.dumps(bundle, ensure_ascii=False, indent=2), encoding="utf-8")
    return bundle, output_path

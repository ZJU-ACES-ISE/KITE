from __future__ import annotations

from agent.structured_output import generate_with_artifacts

import re
from pathlib import Path
from typing import Any

from skill_library_v2.common import write_json

from .baseline_runner import (
    _candidate_record_rank,
    _copy_workspace_seed,
    _evaluate_candidate_record,
    _infer_test_class_name,
    _load_tester_case,
    _parse_failure_feedback,
    _repair_targets_from_feedback,
    _read_failing_tests,
    _restrict_feedback_to_repair_target,
    _round_feedback_summary,
    _run_baseline_round,
    _selectors_for_source,
    _short_text,
    _write_candidate,
)
from .mutation_agent import TesterMutationAgent
from .mutation_feedback import build_mutation_feedback
from .mutation_runner import run_mutation_analysis
from .types import MutationAnalysisResult, MutationGuidedResult, MutationGuidedRoundResult


def _normalize_loop_mode(loop_mode: str) -> str:
    normalized = str(loop_mode or "episode_repair").strip().lower()
    if normalized not in {"episode_repair", "legacy", "stateless"}:
        raise ValueError(f"unsupported_mutation_loop_mode:{loop_mode}")
    return normalized


def _status_priority(status: str) -> int:
    normalized = str(status or "").strip().lower()
    if normalized == "uncovered":
        return 0
    if normalized == "survived":
        return 1
    if normalized == "killed":
        return 2
    return 9


def _write_final_candidate(mutation_dir: Path, source: str) -> Path:
    path = mutation_dir / "final_candidate.java"
    path.write_text(source, encoding="utf-8")
    return path


def _selector_candidates(class_name: str, primary_selector: str) -> list[str]:
    candidates: list[str] = []
    for raw in [class_name, primary_selector]:
        value = str(raw or "").strip()
        if value and value not in candidates:
            candidates.append(value)
    return candidates


def _focus_family_from_entry(entry: dict[str, Any]) -> str:
    operator = str(entry.get("mutation_operator") or entry.get("operator") or "").strip().upper()
    hint = str(entry.get("raw_entry") or entry.get("mutant_hint") or "")
    if "@init()" in hint or "init();" in hint or "tokens.clear()" in hint or "currentOption = null" in hint:
        return "state_reset_or_reinitialization"
    if 'token.startsWith("--")' in hint:
        return "double_hyphen_long_option_routing"
    if '"-".equals(token)' in hint:
        return "single_hyphen_literal_preservation"
    if 'token.startsWith("-")' in hint:
        return "hyphen_prefixed_token_routing"
    if operator == "STD":
        return "state_update_or_cleanup_side_effect"
    if operator == "COR":
        return "branch_routing_or_condition_guard"
    if operator in {"LVR", "ROR"}:
        return "literal_or_boolean_guard"
    return "other_live_mutant_family"


def _build_focus_groups(mutation_feedback: dict[str, Any] | None) -> list[dict[str, Any]]:
    payload = dict(mutation_feedback or {})
    entries = list(payload.get("mutation_feedback_entries") or [])
    if entries:
        grouped: dict[str, dict[str, Any]] = {}
        for entry in entries:
            owner = str(entry.get("owner_method") or "").strip()
            status = str(entry.get("status") or "").strip().lower()
            focus_family = _focus_family_from_entry(entry)
            key = "|".join(
                part for part in [owner or f"line:{entry.get('line_number') or 0}", focus_family] if part
            )
            group = grouped.setdefault(
                key,
                {
                    "focus_hotspot": owner,
                    "focus_family": focus_family,
                    "focus_mutant_ids": [],
                    "focus_mutants": [],
                    "live_hotspots": [],
                    "live_operator_counts": {},
                    "suggested_actions": list(payload.get("suggested_test_actions") or [])[:4],
                    "focus_reason": "grouped_mutation_entries_by_family",
                    "status_priority": 9,
                },
            )
            mut_id = str(entry.get("mutant_id") or "")
            if mut_id and mut_id not in group["focus_mutant_ids"]:
                group["focus_mutant_ids"].append(mut_id)
            operator = str(entry.get("mutation_operator") or "").strip()
            if operator:
                group["live_operator_counts"][operator] = int(group["live_operator_counts"].get(operator) or 0) + 1
            priority = _status_priority(status)
            if priority < int(group.get("status_priority") or 9):
                group["status_priority"] = priority
            group["focus_mutants"].append(
                {
                    "mut_id": mut_id,
                    "status": str(entry.get("status") or ""),
                    "operator": operator,
                    "hotspot": owner,
                    "mutant_hint": str(entry.get("raw_entry") or ""),
                    "focus_family": focus_family,
                }
            )
        groups = list(grouped.values())
        for group in groups:
            hotspot = str(group.get("focus_hotspot") or "")
            if hotspot:
                group["live_hotspots"] = [{"hotspot": hotspot, "live_count": len(group.get("focus_mutant_ids") or [])}]
        groups.sort(
            key=lambda item: (
                int(item.get("status_priority") or 9),
                -len(item.get("focus_mutant_ids") or []),
                str(item.get("focus_family") or ""),
                str(item.get("focus_hotspot") or ""),
            )
        )
        return groups

    live_mutants = list(payload.get("top_live_mutants") or [])
    live_hotspots = list(payload.get("live_hotspots") or [])
    suggested_actions = list(payload.get("suggested_test_actions") or [])
    operator_counts = dict(payload.get("live_operator_counts") or {})
    focus_hotspot = ""
    if live_hotspots:
        focus_hotspot = str((live_hotspots[0] or {}).get("hotspot") or "")
    focused_mutants: list[dict[str, Any]] = []
    if focus_hotspot:
        focused_mutants = [item for item in live_mutants if str(item.get("hotspot") or "") == focus_hotspot][:3]
    if not focused_mutants:
        focused_mutants = live_mutants[:3]
    if not focused_mutants:
        return []
    return [
        {
            "focus_hotspot": focus_hotspot,
            "focus_mutant_ids": [str(item.get("mut_id") or "") for item in focused_mutants if str(item.get("mut_id") or "")],
            "focus_mutants": focused_mutants,
            "live_hotspots": live_hotspots[:3],
            "live_operator_counts": operator_counts,
            "suggested_actions": suggested_actions[:4],
            "focus_reason": "highest_live_hotspot" if focus_hotspot else "top_live_mutants",
            "status_priority": 1,
        }
    ]


def _select_batch_focuses(
    mutation_feedback: dict[str, Any] | None,
    *,
    batch_size: int,
    repair_focus: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    if repair_focus:
        return [dict(repair_focus)]
    groups = _build_focus_groups(mutation_feedback)
    if not groups:
        return []
    return [dict(item) for item in groups[: max(int(batch_size), 1)]]


def _method_names_from_source(source: str, class_name: str) -> list[str]:
    names: list[str] = []
    for selector in _selectors_for_source(source, class_name):
        if "::" not in selector:
            continue
        name = selector.split("::", 1)[1]
        if name and name not in names:
            names.append(name)
    return names


def _extract_method_block(source: str, method_name: str) -> str:
    patterns = [
        rf'(?ms)(^[ \t]*@Test[^\n]*\n(?:^[ \t]*@[^\n]*\n)*)?^[ \t]*(?:public|protected|private)\s+(?:static\s+)?(?:final\s+)?void\s+{re.escape(method_name)}\s*\([^)]*\)\s*(?:throws\s+[A-Za-z0-9_.,\s]+)?\s*\{{',
        rf'(?ms)(^[ \t]*@Test[^\n]*\n(?:^[ \t]*@[^\n]*\n)*)?^[ \t]*(?:public|protected|private)\s+(?:static\s+)?(?:final\s+)?[A-Za-z0-9_<>\[\]]+\s+{re.escape(method_name)}\s*\([^)]*\)\s*(?:throws\s+[A-Za-z0-9_.,\s]+)?\s*\{{',
    ]
    for pattern in patterns:
        match = re.search(pattern, source, flags=re.MULTILINE)
        if not match:
            continue
        start = match.start()
        brace_start = source.find("{", match.end() - 1)
        if brace_start < 0:
            continue
        depth = 0
        idx = brace_start
        while idx < len(source):
            ch = source[idx]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return source[start : idx + 1].strip("\n")
            idx += 1
    return ""


def _unique_method_name(base_name: str, existing_names: set[str]) -> str:
    seed = str(base_name or "").strip() or "testFocusedMutation"
    if seed not in existing_names:
        return seed
    for index in range(2, 100):
        candidate = f"{seed}Focus{index}"
        if candidate not in existing_names:
            return candidate
    return f"{seed}Focus{len(existing_names) + 1}"


def _rename_method_block(method_block: str, old_name: str, new_name: str) -> str:
    if not method_block.strip() or not old_name.strip() or not new_name.strip() or old_name == new_name:
        return method_block
    pattern = re.compile(
        rf'((?:public|protected|private)\s+(?:static\s+)?(?:final\s+)?[A-Za-z0-9_<>\[\]]+\s+){re.escape(old_name)}(\s*\()'
    )
    rewritten, count = pattern.subn(rf'\1{new_name}\2', method_block, count=1)
    if count > 0:
        return rewritten
    fallback = re.compile(rf'\b{re.escape(old_name)}(\s*\()')
    rewritten, count = fallback.subn(rf'{new_name}\1', method_block, count=1)
    return rewritten if count > 0 else method_block


def _merge_method_into_suite(base_source: str, method_block: str, method_name: str) -> tuple[str, bool]:
    if not method_block.strip():
        return base_source, False
    existing_names = set(_method_names_from_source(base_source, ""))
    if method_name and method_name in existing_names:
        return base_source, False
    insert_at = base_source.rfind("}")
    if insert_at < 0:
        return base_source, False
    merged = base_source[:insert_at].rstrip() + "\n\n" + method_block.strip("\n") + "\n}\n"
    return merged, True


def _suite_mutation_selector(source: str, class_name: str, current_selector: str) -> tuple[str, list[str]]:
    class_selector = str(class_name or "").strip()
    selectors = _selectors_for_source(source, class_selector)
    candidates: list[str] = []
    for raw in [class_selector, current_selector, *selectors]:
        value = str(raw or "").strip()
        if value and value not in candidates:
            candidates.append(value)
    primary = class_selector or str(current_selector or "").strip()
    if not primary and candidates:
        primary = candidates[0]
    return primary, candidates


def _relative_test_path_from_source(absolute_test_path: str | Path) -> str:
    text = str(absolute_test_path).replace("\\", "/")
    marker = "/src/test/"
    idx = text.find(marker)
    if idx >= 0:
        return "src/test/" + text[idx + len(marker):]
    raise ValueError(f"unable_to_infer_relative_test_path:{absolute_test_path}")


def _workspace_root_from_test_path(test_path: str | Path) -> Path:
    raw = Path(test_path)
    parts = list(raw.parts)
    for index in range(len(parts) - 1):
        if parts[index] == "src" and parts[index + 1] == "test":
            if index == 0:
                return raw.parent
            return Path(*parts[:index])
    return raw.parent


def _normalize_candidate_to_locked_suite(
    candidate_source: str,
    *,
    locked_relative_test_path: str,
    locked_class_name: str,
) -> tuple[str, str]:
    import re

    source = str(candidate_source or "")
    relative_path = str(locked_relative_test_path or "").strip()
    if not source.strip():
        return source, relative_path

    package_name, _, simple_name = str(locked_class_name or "").rpartition(".")
    locked_simple_name = simple_name or ""

    if package_name:
        package_match = re.search(r'package\s+([A-Za-z0-9_.]+)\s*;', source)
        if package_match and package_match.group(1) != package_name:
            source = re.sub(
                r'package\s+[A-Za-z0-9_.]+\s*;',
                f'package {package_name};',
                source,
                count=1,
            )

    if locked_simple_name:
        class_match = re.search(r'public\s+class\s+([A-Za-z0-9_]+)', source)
        if class_match and class_match.group(1) != locked_simple_name:
            source = re.sub(
                r'public\s+class\s+[A-Za-z0-9_]+',
                f'public class {locked_simple_name}',
                source,
                count=1,
            )

        ctor_pattern = re.compile(rf'(\s+public\s+)([A-Za-z0-9_]+)(\s*\()')
        source = ctor_pattern.sub(
            lambda m: f"{m.group(1)}{locked_simple_name}{m.group(3)}",
            source,
        )

    return source, relative_path


def _improvement_reason(previous: MutationAnalysisResult, current: MutationAnalysisResult) -> str:
    prev_generated_score = float(previous.mutation_score_generated or 0.0)
    curr_generated_score = float(current.mutation_score_generated or 0.0)
    if curr_generated_score > prev_generated_score + 1e-9:
        return "mutation_score_generated_improved"
    if int(current.mutants_killed or 0) > int(previous.mutants_killed or 0):
        return "mutants_killed_increased"
    if int(current.mutants_generated or 0) < int(previous.mutants_generated or 0):
        return "target_scope_mutants_reduced"
    if int(current.uncov_mutant_count or 0) < int(previous.uncov_mutant_count or 0):
        return "uncovered_mutants_reduced"
    if int(current.mutants_live or 0) < int(previous.mutants_live or 0):
        return "live_mutants_reduced"
    prev_score = float(previous.mutation_score_covered or 0.0)
    curr_score = float(current.mutation_score_covered or 0.0)
    if curr_score > prev_score + 1e-9:
        return "mutation_score_covered_improved"
    return ""


def _mutation_state_tuple(result: MutationAnalysisResult) -> tuple[float, int, int, int, float]:
    return (
        round(float(result.mutation_score_generated or 0.0), 6),
        int(result.mutants_killed or 0),
        int(result.mutants_generated or 0),
        -int(result.mutants_live or 0),
        round(float(result.mutation_score_covered or 0.0), 6),
    )


def _is_better_mutation_state(
    previous: MutationAnalysisResult,
    current: MutationAnalysisResult,
    *,
    stop_mode: str = "engineering_strict_stop",
) -> bool:
    normalized_stop_mode = _normalize_stop_mode(stop_mode)
    if normalized_stop_mode == "paper_strict_stop":
        prev_score = float(previous.mutation_score_generated or 0.0)
        curr_score = float(current.mutation_score_generated or 0.0)
        if curr_score > prev_score + 1e-9:
            return True
        if curr_score < prev_score - 1e-9:
            return False
        if int(current.mutants_killed or 0) > int(previous.mutants_killed or 0):
            return True
        if int(current.mutants_generated or 0) > int(previous.mutants_generated or 0):
            return True
        return False
    return _mutation_state_tuple(current) > _mutation_state_tuple(previous)


def _target_method_coverage_preserved(previous: MutationAnalysisResult, current: MutationAnalysisResult) -> bool:
    previous_covered = int(previous.mutants_covered or 0)
    current_covered = int(current.mutants_covered or 0)
    return not (previous_covered > 0 and current_covered <= 0)


def _mutation_promotion_guard(
    previous: MutationAnalysisResult,
    current: MutationAnalysisResult,
    *,
    stop_mode: str = "engineering_strict_stop",
) -> str:
    if _normalize_stop_mode(stop_mode) == "paper_strict_stop":
        return ""
    if not _target_method_coverage_preserved(previous, current):
        return "target_method_became_uncovered"
    if int(current.uncov_mutant_count or 0) > int(previous.uncov_mutant_count or 0):
        return "uncovered_mutants_increased"
    return ""


def _select_survivor_focus(mutation_feedback: dict[str, Any] | None) -> dict[str, Any]:
    groups = _build_focus_groups(mutation_feedback)
    if groups:
        payload = dict(groups[0])
        payload.pop("status_priority", None)
        return payload
    return {
        "focus_hotspot": "",
        "focus_mutant_ids": [],
        "focus_mutants": [],
        "live_hotspots": [],
        "live_operator_counts": {},
        "suggested_actions": [],
        "focus_reason": "empty",
    }


def _should_stop_on_mutation_state(result: MutationAnalysisResult) -> bool:
    generated = int(result.mutants_generated or 0)
    killed = int(result.mutants_killed or 0)
    return generated > 0 and killed >= generated


def _normalize_stop_mode(stop_mode: str) -> str:
    normalized = str(stop_mode or "engineering_strict_stop").strip().lower()
    if normalized not in {"paper_strict_stop", "engineering_strict_stop"}:
        raise ValueError(f"unsupported_mutation_stop_mode:{stop_mode}")
    return normalized


def _stop_condition_satisfied(result: MutationAnalysisResult, *, stop_mode: str) -> bool:
    normalized_stop_mode = _normalize_stop_mode(stop_mode)
    if normalized_stop_mode == "paper_strict_stop":
        return float(result.mutation_score_generated or 0.0) >= 1.0 - 1e-9
    return _should_stop_on_mutation_state(result)


def _new_mutation_episode_state(
    *,
    tester_case_path: str | Path,
    seed_test_path: str | Path,
    seed_selector: str,
    initial_result: MutationAnalysisResult,
    max_rounds: int,
    loop_mode: str,
    stop_mode: str,
    mutation_reuse_mode: str,
) -> dict[str, Any]:
    tester_case = _load_tester_case(tester_case_path)
    target = tester_case.target_handle
    return {
        "schema_version": "bugforge.tester.mutation_episode_state.v1",
        "episode_id": "mutation_guided",
        "max_rounds": int(max_rounds),
        "loop_mode": str(loop_mode or "episode_repair"),
        "stop_mode": str(stop_mode or "engineering_strict_stop"),
        "mutation_reuse_mode": str(mutation_reuse_mode or "fresh"),
        "target": {
            "instance_id": target.instance_id,
            "method_target_id": target.method_target_id,
            "file_path": target.file_path,
            "class_name": target.class_name,
            "method_signature": target.method_signature,
        },
        "canonical_test_path": str(seed_test_path),
        "canonical_test_selector": str(seed_selector or ""),
        "current_mutation_score": float(initial_result.mutation_score_generated or 0.0),
        "current_live_mutants": int(initial_result.mutants_live or 0),
        "current_mutants_covered": int(initial_result.mutants_covered or 0),
        "current_uncovered_mutants": int(initial_result.uncov_mutant_count or 0),
        "best_mutation_score": float(initial_result.mutation_score_generated or 0.0),
        "best_live_mutants": int(initial_result.mutants_live or 0),
        "best_mutants_covered": int(initial_result.mutants_covered or 0),
        "best_uncovered_mutants": int(initial_result.uncov_mutant_count or 0),
        "forbidden_symbols": [],
        "fixed_observed_behaviors": [],
        "last_fixed_feedback": {},
        "last_mutation_feedback": build_mutation_feedback(initial_result, top_k=8),
        "current_survivor_focus": _select_survivor_focus(build_mutation_feedback(initial_result, top_k=8)),
        "round_history": [],
    }


def _mutation_episode_memory_for_prompt(
    episode_state: dict[str, Any],
    *,
    current_candidate_source: str,
) -> dict[str, Any]:
    history = list(episode_state.get("round_history") or [])
    return {
        "episode_id": episode_state.get("episode_id", "mutation_guided"),
        "loop_mode": episode_state.get("loop_mode", "episode_repair"),
        "stop_mode": episode_state.get("stop_mode", "engineering_strict_stop"),
        "canonical_test_path": episode_state.get("canonical_test_path", ""),
        "canonical_test_selector": episode_state.get("canonical_test_selector", ""),
        "current_mutation_score": float(episode_state.get("current_mutation_score") or 0.0),
        "current_live_mutants": int(episode_state.get("current_live_mutants") or 0),
        "current_mutants_covered": int(episode_state.get("current_mutants_covered") or 0),
        "current_uncovered_mutants": int(episode_state.get("current_uncovered_mutants") or 0),
        "best_mutation_score": float(episode_state.get("best_mutation_score") or 0.0),
        "best_live_mutants": int(episode_state.get("best_live_mutants") or 0),
        "best_mutants_covered": int(episode_state.get("best_mutants_covered") or 0),
        "best_uncovered_mutants": int(episode_state.get("best_uncovered_mutants") or 0),
        "current_candidate_source": _short_text(current_candidate_source, 7000),
        "forbidden_symbols": list(episode_state.get("forbidden_symbols") or []),
        "fixed_observed_behaviors": list(episode_state.get("fixed_observed_behaviors") or []),
        "last_fixed_feedback": dict(episode_state.get("last_fixed_feedback") or {}),
        "last_mutation_feedback": dict(episode_state.get("last_mutation_feedback") or {}),
        "current_survivor_focus": dict(episode_state.get("current_survivor_focus") or {}),
        "mutgen_repair_contract": dict((episode_state.get("last_fixed_feedback") or {}).get("mutgen_repair_contract") or {}),
        "round_history_summary": history[-5:],
        "repair_contract": {
            "must_keep_same_test_file": True,
            "must_preserve_fixed_green": True,
            "accepted_candidate_becomes_next_suite": False,
            "accepted_candidate_must_improve_mutation_state": True,
            "must_preserve_target_method_coverage": True,
            "must_not_increase_uncovered_mutants": True,
        },
    }


def _update_mutation_episode_state(
    episode_state: dict[str, Any],
    *,
    round_result: MutationGuidedRoundResult,
    candidate_source: str,
    fixed_feedback: dict[str, Any],
    mutation_feedback: dict[str, Any],
) -> None:
    fixed_summary = _round_feedback_summary(fixed_feedback)
    for symbol in fixed_summary.get("forbidden_symbols") or []:
        if symbol not in episode_state["forbidden_symbols"]:
            episode_state["forbidden_symbols"].append(symbol)
    for observed in fixed_summary.get("fixed_observed_behavior") or []:
        if observed not in episode_state["fixed_observed_behaviors"]:
            episode_state["fixed_observed_behaviors"].append(observed)
    episode_state["last_fixed_feedback"] = fixed_summary
    episode_state["last_mutation_feedback"] = dict(mutation_feedback or {})
    episode_state["current_survivor_focus"] = _select_survivor_focus(mutation_feedback)
    if round_result.promoted and round_result.mutation_result:
        episode_state["canonical_test_path"] = round_result.candidate_test_path
        episode_state["canonical_test_selector"] = round_result.target_test_selector
        episode_state["current_mutation_score"] = float(
            (round_result.mutation_result or {}).get("mutation_score_generated") or 0.0
        )
        episode_state["current_live_mutants"] = int(
            (round_result.mutation_result or {}).get("mutants_live") or 0
        )
        episode_state["current_mutants_covered"] = int(
            (round_result.mutation_result or {}).get("mutants_covered") or 0
        )
        episode_state["current_uncovered_mutants"] = int(
            (round_result.mutation_result or {}).get("uncov_mutant_count") or 0
        )
        if round_result.suite_improved:
            episode_state["best_mutation_score"] = max(
                float(episode_state.get("best_mutation_score") or 0.0),
                float((round_result.mutation_result or {}).get("mutation_score_generated") or 0.0),
            )
            episode_state["best_live_mutants"] = min(
                int(episode_state.get("best_live_mutants") or 0),
                int((round_result.mutation_result or {}).get("mutants_live") or 0),
            )
            episode_state["best_mutants_covered"] = max(
                int(episode_state.get("best_mutants_covered") or 0),
                int((round_result.mutation_result or {}).get("mutants_covered") or 0),
            )
            best_uncovered = int(episode_state.get("best_uncovered_mutants") or 0)
            current_uncovered = int((round_result.mutation_result or {}).get("uncov_mutant_count") or 0)
            episode_state["best_uncovered_mutants"] = min(best_uncovered, current_uncovered)
    episode_state["round_history"].append(
        {
            "round_id": round_result.round_id,
            "generation_mode": round_result.generation_mode,
            "candidate_test_path": round_result.candidate_test_path,
            "target_test_selector": round_result.target_test_selector,
            "selected_action_family": round_result.selected_action_family,
            "target_mutant_ids": list(round_result.target_mutant_ids or []),
            "expected_observable_delta": round_result.expected_observable_delta,
            "focus_summary": round_result.focus_summary,
            "compile_status": round_result.compile_status,
            "test_status": round_result.test_status,
            "has_assertion_failure": round_result.has_assertion_failure,
            "promoted": round_result.promoted,
            "suite_improved": round_result.suite_improved,
            "improvement_reason": round_result.improvement_reason,
            "previous_mutation_score": round_result.previous_mutation_score,
            "current_mutation_score": round_result.current_mutation_score,
            "previous_live_mutants": round_result.previous_live_mutants,
            "current_live_mutants": round_result.current_live_mutants,
            "previous_mutants_covered": round_result.previous_mutants_covered,
            "current_mutants_covered": round_result.current_mutants_covered,
            "previous_uncovered_mutants": round_result.previous_uncovered_mutants,
            "current_uncovered_mutants": round_result.current_uncovered_mutants,
            "target_method_coverage_preserved": round_result.target_method_coverage_preserved,
            "promotion_decision": round_result.promotion_decision,
            "source_excerpt": _short_text(candidate_source, 1200),
            "survivor_focus": dict(episode_state.get("current_survivor_focus") or {}),
            "fixed_feedback": fixed_summary,
            "mutation_feedback": dict(mutation_feedback or {}),
            "issues": list(round_result.issues or []),
            "notes": list(round_result.notes or []),
        }
    )


def _evaluate_suite_source_on_fixed(
    *,
    workspace_seed: str,
    workspace_dir: Path,
    candidate_relative_path: str,
    candidate_source: str,
    class_name: str,
    selector_hint: str,
    config_path: str | None = None,
) -> tuple[Path, dict[str, Any], dict[str, Any], dict[str, Any]]:
    workspace = _copy_workspace_seed(workspace_seed, workspace_dir)
    candidate_path = _write_candidate(workspace, candidate_relative_path, candidate_source)
    fixed_selectors = _selectors_for_source(candidate_source, class_name) or _selectors_for_source(candidate_source, selector_hint)
    compile_gate, test_gate = _run_baseline_round(
        workspace,
        fixed_selectors,
        config_path=config_path,
    )
    fixed_feedback = _parse_failure_feedback(compile_gate, test_gate)
    return candidate_path, compile_gate, test_gate, fixed_feedback


def _initial_generated_scope_result(*, tester_case, initial_result, mutation_dir,
        seed_test_path, max_rounds, test_selector):
    """Optional dataset handling of a positively diagnosed unavailable scope."""
    return None


def run_mutation_guided_strengthening(
    tester_case_path: str | Path,
    *,
    seed_test_path: str | Path,
    seed_workspace_dir: str | Path,
    mutation_dir: str | Path,
    max_rounds: int = 4,
    mutation_batch_size: int = 3,
    plateau_patience: int = 1,
    top_k_live: int = 8,
    config_path: str | None = None,
    loop_mode: str = "episode_repair",
    stop_mode: str = "engineering_strict_stop",
    locked_test_class_name: str = "",
    locked_test_selector: str = "",
    mutation_reuse_mode: str = "fresh",
    workspace_root: str | Path | None = None,
) -> tuple[MutationGuidedResult, Path]:
    tester_case = _load_tester_case(tester_case_path)
    normalized_loop_mode = _normalize_loop_mode(loop_mode)
    normalized_stop_mode = _normalize_stop_mode(stop_mode)
    effective_mutation_dir = Path(mutation_dir)
    effective_mutation_dir.mkdir(parents=True, exist_ok=True)
    effective_batch_size = max(int(mutation_batch_size), 1)
    transient_root = Path(workspace_root).expanduser().resolve() if workspace_root else None

    def mutation_workspace(path: Path) -> Path:
        if transient_root is None:
            return path
        relative = path.resolve().relative_to(effective_mutation_dir.resolve())
        return transient_root / "mutgen" / "strengthening_workspaces" / relative

    baseline_source = Path(seed_test_path).read_text(encoding="utf-8")
    relative_test_path = _relative_test_path_from_source(seed_test_path)
    class_name = str(locked_test_class_name or _infer_test_class_name(baseline_source) or "").strip()
    if not class_name:
        raise RuntimeError("mutation_guided_class_inference_failed")
    primary_selector, selector_candidates = _suite_mutation_selector(
        baseline_source,
        class_name,
        str(locked_test_selector or class_name).strip(),
    )

    initial_round_dir = effective_mutation_dir / "round_01"
    initial_round_dir.mkdir(parents=True, exist_ok=True)
    initial_result = run_mutation_analysis(
        workspace_dir=seed_workspace_dir,
        test_selector=primary_selector,
        selector_candidates=selector_candidates,
        config_path=config_path,
        top_k_live=top_k_live,
        target_handle=tester_case.target_handle,
        mutation_reuse_mode=mutation_reuse_mode,
    )
    initial_feedback = build_mutation_feedback(initial_result, top_k=top_k_live)
    write_json(initial_round_dir / "mutation_result.json", initial_result.to_dict())
    write_json(initial_round_dir / "mutation_feedback.json", initial_feedback)
    unavailable_scope = _initial_generated_scope_result(
        tester_case=tester_case, initial_result=initial_result,
        mutation_dir=effective_mutation_dir, seed_test_path=seed_test_path,
        max_rounds=max_rounds, test_selector=primary_selector)
    if unavailable_scope is not None:
        return unavailable_scope
    if initial_result.status != "passed":
        raise RuntimeError(f"mutgen_initial_mutation_failed:{initial_result.status}:{initial_round_dir}")

    rounds: list[MutationGuidedRoundResult] = [
        MutationGuidedRoundResult(
            round_id="round_01",
            generation_mode="initial_mutation_scan",
            candidate_test_path=str(seed_test_path),
            workspace_dir=str(seed_workspace_dir),
            target_test_selector=str(initial_result.target_test_selector or primary_selector),
            compile_status="passed",
            test_status="passed",
            promoted=True,
            suite_improved=True,
            improvement_reason="baseline_seed",
            previous_mutation_score=float(initial_result.mutation_score_generated or 0.0),
            previous_mutation_score_covered=float(initial_result.mutation_score_covered or 0.0),
            current_mutation_score=float(initial_result.mutation_score_generated or 0.0),
            current_mutation_score_covered=float(initial_result.mutation_score_covered or 0.0),
            previous_live_mutants=int(initial_result.mutants_live or 0),
            current_live_mutants=int(initial_result.mutants_live or 0),
            previous_mutants_covered=int(initial_result.mutants_covered or 0),
            current_mutants_covered=int(initial_result.mutants_covered or 0),
            previous_uncovered_mutants=int(initial_result.uncov_mutant_count or 0),
            current_uncovered_mutants=int(initial_result.uncov_mutant_count or 0),
            target_method_coverage_preserved=True,
            promotion_decision="baseline_seed",
            mutation_result=initial_result.to_dict(),
            notes=list(initial_result.notes or []),
        )
    ]
    current_result = initial_result
    current_source = baseline_source
    current_workspace_seed = str(seed_workspace_dir)
    current_selector = str(initial_result.target_test_selector or primary_selector or class_name)
    best_result = initial_result
    best_round_id = "round_01"
    final_round_id = "round_01"
    accepted_round_count = 1

    episode_state_path = effective_mutation_dir / "mutation_episode_state.json"
    episode_state = _new_mutation_episode_state(
        tester_case_path=tester_case_path,
        seed_test_path=seed_test_path,
        seed_selector=current_selector,
        initial_result=initial_result,
        max_rounds=max_rounds,
        loop_mode=normalized_loop_mode,
        stop_mode=normalized_stop_mode,
        mutation_reuse_mode=mutation_reuse_mode,
    )
    write_json(episode_state_path, episode_state)

    if initial_result.status != "passed":
        final_candidate_path = _write_final_candidate(effective_mutation_dir, current_source)
        result = MutationGuidedResult(
            status="initial_mutation_failed",
            max_rounds=max_rounds,
            completed_rounds=0,
            accepted_round_count=accepted_round_count,
            best_round_id=best_round_id,
            final_round_id=final_round_id,
            final_test_path=str(final_candidate_path),
            final_test_selector=current_selector,
            initial_mutation_score=float(initial_result.mutation_score_generated or 0.0),
            initial_mutation_score_covered=float(initial_result.mutation_score_covered or 0.0),
            best_mutation_score=float(initial_result.mutation_score_generated or 0.0),
            best_mutation_score_covered=float(initial_result.mutation_score_covered or 0.0),
            final_mutation_score=float(initial_result.mutation_score_generated or 0.0),
            final_mutation_score_covered=float(initial_result.mutation_score_covered or 0.0),
            mutation_score_improvement=0.0,
            live_mutants_initial=int(initial_result.mutants_live or 0),
            live_mutants_final=int(initial_result.mutants_live or 0),
            mutants_covered_final=int(initial_result.mutants_covered or 0),
            mutants_killed_final=int(initial_result.mutants_killed or 0),
            uncovered_mutants_final=int(initial_result.uncov_mutant_count or 0),
            plateau_stop=False,
            rounds=rounds,
            notes=list(initial_result.notes or []),
        )
        result_path = effective_mutation_dir / "mutation_guided_result.json"
        write_json(result_path, result.to_dict())
        return result, result_path

    if _stop_condition_satisfied(initial_result, stop_mode=normalized_stop_mode):
        final_candidate_path = _write_final_candidate(effective_mutation_dir, current_source)
        result = MutationGuidedResult(
            status="completed_no_remaining_focus_mutants",
            max_rounds=max_rounds,
            completed_rounds=0,
            accepted_round_count=accepted_round_count,
            best_round_id=best_round_id,
            final_round_id=final_round_id,
            final_test_path=str(final_candidate_path),
            final_test_selector=current_selector,
            initial_mutation_score=float(initial_result.mutation_score_generated or 0.0),
            initial_mutation_score_covered=float(initial_result.mutation_score_covered or 0.0),
            best_mutation_score=float(initial_result.mutation_score_generated or 0.0),
            best_mutation_score_covered=float(initial_result.mutation_score_covered or 0.0),
            final_mutation_score=float(initial_result.mutation_score_generated or 0.0),
            final_mutation_score_covered=float(initial_result.mutation_score_covered or 0.0),
            mutation_score_improvement=0.0,
            live_mutants_initial=int(initial_result.mutants_live or 0),
            live_mutants_final=int(initial_result.mutants_live or 0),
            mutants_covered_final=int(initial_result.mutants_covered or 0),
            mutants_killed_final=int(initial_result.mutants_killed or 0),
            uncovered_mutants_final=int(initial_result.uncov_mutant_count or 0),
            plateau_stop=False,
            rounds=rounds,
            notes=["no_live_or_uncovered_mutants_after_initial_scan"],
        )
        result_path = effective_mutation_dir / "mutation_guided_result.json"
        write_json(result_path, result.to_dict())
        return result, result_path

    agent = TesterMutationAgent(config_path=config_path)
    previous_feedback: dict[str, Any] = {
        "fixed_feedback": {},
        "mutation_feedback": initial_feedback,
        "survivor_focus": _select_survivor_focus(initial_feedback),
    }
    plateau_count = 0

    for repair_index in range(1, max(int(max_rounds), 0) + 1):
        round_index = repair_index + 1
        round_id = f"round_{round_index:02d}"
        round_dir = effective_mutation_dir / round_id
        round_dir.mkdir(parents=True, exist_ok=True)
        current_mutation_feedback = build_mutation_feedback(current_result, top_k=top_k_live)
        batch_focuses = _select_batch_focuses(
            current_mutation_feedback,
            batch_size=effective_batch_size,
        )
        if not batch_focuses:
            batch_focuses = [_select_survivor_focus(current_mutation_feedback)]
        current_focus = dict(batch_focuses[0] or {})
        episode_state["current_survivor_focus"] = current_focus
        write_json(round_dir / "survivor_focus.json", current_focus)
        write_json(round_dir / "batch_focuses.json", batch_focuses)

        round_result = MutationGuidedRoundResult(
            round_id=round_id,
            generation_mode="batch_generate_and_filter",
            batch_size=len(batch_focuses),
        )
        round_result.previous_mutation_score = float(current_result.mutation_score_generated or 0.0)
        round_result.previous_mutation_score_covered = float(current_result.mutation_score_covered or 0.0)
        round_result.previous_live_mutants = int(current_result.mutants_live or 0)
        round_result.previous_mutants_covered = int(current_result.mutants_covered or 0)
        round_result.previous_uncovered_mutants = int(current_result.uncov_mutant_count or 0)

        round_union_source = current_source
        accepted_method_names: list[str] = []
        batch_candidates: list[dict[str, Any]] = []
        t_pass: list[dict[str, Any]] = []
        f_fail: list[dict[str, Any]] = []
        t_fix: list[dict[str, Any]] = []
        rejected_repairs: list[dict[str, Any]] = []
        last_fixed_feedback: dict[str, Any] = {}
        last_feedback_for_prompt = dict(previous_feedback or {})

        for slot_index, slot_focus in enumerate(batch_focuses, start=1):
            slot_dir = round_dir / f"batch_{slot_index:02d}"
            slot_dir.mkdir(parents=True, exist_ok=True)
            if normalized_loop_mode == "legacy":
                generation_mode = "legacy_batch_generate_focused_candidate"
                prompt_source = current_source
                prompt_feedback = last_feedback_for_prompt
                episode_memory = {
                    "episode_id": episode_state.get("episode_id", "mutation_guided"),
                    "loop_mode": "legacy",
                    "ablation_note": "Legacy mutation loop: only the current candidate and previous feedback are visible; cumulative repair memory is hidden.",
                }
            elif normalized_loop_mode == "stateless":
                generation_mode = "stateless_batch_generate_focused_candidate"
                prompt_source = baseline_source
                prompt_feedback = {}
                episode_memory = {
                    "episode_id": episode_state.get("episode_id", "mutation_guided"),
                    "loop_mode": "stateless",
                    "ablation_note": "Stateless mutation loop: previous mutation feedback and cumulative repair memory are intentionally hidden.",
                }
            else:
                generation_mode = "batch_generate_focused_candidate"
                prompt_source = current_source
                prompt_feedback = last_feedback_for_prompt
                episode_memory = _mutation_episode_memory_for_prompt(
                    episode_state,
                    current_candidate_source=prompt_source,
                )

            (response, meta) = generate_with_artifacts(slot_dir, agent.generate,
                tester_case,
                round_index=repair_index,
                generation_mode=generation_mode,
                current_candidate_source=prompt_source,
                mutation_feedback=current_mutation_feedback,
                previous_feedback=prompt_feedback,
                mutation_episode_memory=episode_memory,
                locked_test_file_path=relative_test_path,
                locked_test_class_name=class_name,
                locked_test_selector=current_selector,
                survivor_focus=slot_focus,
                batch_slot_index=slot_index,
                batch_size=len(batch_focuses),
                existing_batch_method_names=accepted_method_names,
            )

            batch_record: dict[str, Any] = {
                "slot_index": slot_index,
                "generation_mode": generation_mode,
                "prompt_payload_path": str(slot_dir / "prompt_payload.json"),
                "focus_hotspot": str(slot_focus.get("focus_hotspot") or ""),
                "focus_mutant_ids": [str(item) for item in list(slot_focus.get("focus_mutant_ids") or []) if str(item).strip()],
                "status": "pending",
                "issues": [],
                "accepted_into_batch_union": False,
                "repaired": False,
                "focused_test_method_name": "",
            }

            accepted_source = ""
            accepted_relative_path = relative_test_path
            accepted_selector_hint = current_selector
            accepted_compile_gate: dict[str, Any] = {}
            accepted_test_gate: dict[str, Any] = {}
            accepted_feedback: dict[str, Any] = {}
            focused_method_name = ""

            if response.should_accept and response.candidate is not None:
                raw_candidate_source = response.candidate.test_source
                candidate_source, candidate_relative_path = _normalize_candidate_to_locked_suite(
                    raw_candidate_source,
                    locked_relative_test_path=relative_test_path,
                    locked_class_name=class_name,
                )
                selector_hint = str(response.candidate.target_test_selector or current_selector or class_name).strip()
                candidate_path, compile_gate, test_gate, fixed_feedback = _evaluate_suite_source_on_fixed(
                    workspace_seed=current_workspace_seed,
                    workspace_dir=mutation_workspace(slot_dir / "workspace"),
                    candidate_relative_path=candidate_relative_path,
                    candidate_source=candidate_source,
                    class_name=class_name,
                    selector_hint=selector_hint,
                    config_path=config_path,
                )
                write_json(slot_dir / "compile_gate.json", compile_gate)
                if test_gate:
                    write_json(slot_dir / "test_gate.json", test_gate)
                batch_record["candidate_test_path"] = str(candidate_path)
                batch_record["compile_status"] = str(compile_gate.get("status") or "not_run")
                batch_record["test_status"] = str(test_gate.get("status") or "not_run") if test_gate else "not_run"
                batch_record["selected_action_family"] = str(response.candidate.selected_action_family or "")
                batch_record["target_mutant_ids"] = [str(item) for item in list(response.candidate.target_mutant_ids or []) if str(item).strip()]
                batch_record["expected_observable_delta"] = str(response.candidate.expected_observable_delta or "")
                batch_record["focus_summary"] = str(response.candidate.focus_summary or "")
                failing_text = _read_failing_tests(test_gate.get("cwd")) if test_gate else ""
                has_assertion_failure = "AssertionFailedError" in failing_text or "ComparisonFailure" in failing_text
                if str(compile_gate.get("status") or "") == "passed" and str(test_gate.get("status") or "not_run") == "passed" and not has_assertion_failure:
                    t_pass.append(
                        {
                            "slot_index": slot_index,
                            "candidate_test_path": str(candidate_path),
                            "compile_status": str(compile_gate.get("status") or "not_run"),
                            "test_status": str(test_gate.get("status") or "not_run") if test_gate else "not_run",
                            "selected_action_family": str(response.candidate.selected_action_family or ""),
                            "target_mutant_ids": [str(item) for item in list(response.candidate.target_mutant_ids or []) if str(item).strip()],
                            "focus_summary": str(response.candidate.focus_summary or ""),
                            "expected_observable_delta": str(response.candidate.expected_observable_delta or ""),
                        }
                    )
                    accepted_source = candidate_source
                    accepted_relative_path = candidate_relative_path
                    accepted_selector_hint = selector_hint
                    accepted_compile_gate = compile_gate
                    accepted_test_gate = test_gate
                    accepted_feedback = fixed_feedback
                    focused_method_name = str(response.candidate.focused_test_method_name or "").strip()
                else:
                    batch_record["issues"].append("fixed_gate_failed")
                    f_fail.append(
                        {
                            "slot_index": slot_index,
                            "candidate_test_path": str(candidate_path),
                            "compile_status": str(compile_gate.get("status") or "not_run"),
                            "test_status": str(test_gate.get("status") or "not_run") if test_gate else "not_run",
                            "feedback": dict(fixed_feedback or {}),
                            "selected_action_family": str(response.candidate.selected_action_family or ""),
                            "target_mutant_ids": [str(item) for item in list(response.candidate.target_mutant_ids or []) if str(item).strip()],
                        }
                    )
                    repair_targets = _repair_targets_from_feedback(dict(fixed_feedback or {}))
                    for repair_case_index, repair_target in enumerate(repair_targets, start=1):
                        repair_generation_mode = "repair_failed_batch_candidate"
                        scoped_feedback = _restrict_feedback_to_repair_target(
                            {
                                "fixed_feedback": fixed_feedback,
                                "mutation_feedback": current_mutation_feedback,
                                "survivor_focus": slot_focus,
                                **dict(fixed_feedback or {}),
                            },
                            repair_target,
                        )
                        (repair_response, repair_meta) = generate_with_artifacts(slot_dir, agent.generate,
                            tester_case,
                            round_index=repair_index,
                            generation_mode=repair_generation_mode,
                            current_candidate_source=candidate_source,
                            mutation_feedback=current_mutation_feedback,
                            previous_feedback=scoped_feedback,
                            mutation_episode_memory=_mutation_episode_memory_for_prompt(
                                episode_state,
                                current_candidate_source=candidate_source,
                            ) if normalized_loop_mode == "episode_repair" else episode_memory,
                            locked_test_file_path=relative_test_path,
                            locked_test_class_name=class_name,
                            locked_test_selector=current_selector,
                            survivor_focus=slot_focus,
                            batch_slot_index=slot_index,
                            batch_size=len(batch_focuses),
                            existing_batch_method_names=accepted_method_names,
                            artifact_prefix=f"repair_{repair_case_index:02d}_",
                        )
                        repair_prompt_path = slot_dir / f"repair_{repair_case_index:02d}_prompt_payload.json"
                        repair_meta_path = slot_dir / f"repair_{repair_case_index:02d}_agent_meta.json"
                        if repair_response.should_accept and repair_response.candidate is not None:
                            repair_source_raw = repair_response.candidate.test_source
                            repair_source, repair_relative_path = _normalize_candidate_to_locked_suite(
                                repair_source_raw,
                                locked_relative_test_path=relative_test_path,
                                locked_class_name=class_name,
                            )
                            repair_selector_hint = str(repair_response.candidate.target_test_selector or selector_hint or current_selector or class_name).strip()
                            repair_path, repair_compile_gate, repair_test_gate, repair_feedback = _evaluate_suite_source_on_fixed(
                                workspace_seed=current_workspace_seed,
                                workspace_dir=mutation_workspace(slot_dir / f"repair_workspace_{repair_case_index:02d}"),
                                candidate_relative_path=repair_relative_path,
                                candidate_source=repair_source,
                                class_name=class_name,
                                selector_hint=repair_selector_hint,
                                config_path=config_path,
                            )
                            write_json(slot_dir / f"repair_{repair_case_index:02d}_compile_gate.json", repair_compile_gate)
                            if repair_test_gate:
                                write_json(slot_dir / f"repair_{repair_case_index:02d}_test_gate.json", repair_test_gate)
                            batch_record["repaired"] = True
                            batch_record["repair_candidate_test_path"] = str(repair_path)
                            batch_record["repair_compile_status"] = str(repair_compile_gate.get("status") or "not_run")
                            batch_record["repair_test_status"] = str(repair_test_gate.get("status") or "not_run") if repair_test_gate else "not_run"
                            repair_failing_text = _read_failing_tests(repair_test_gate.get("cwd")) if repair_test_gate else ""
                            repair_has_assertion_failure = "AssertionFailedError" in repair_failing_text or "ComparisonFailure" in repair_failing_text
                            if str(repair_compile_gate.get("status") or "") == "passed" and str(repair_test_gate.get("status") or "not_run") == "passed" and not repair_has_assertion_failure:
                                t_fix.append(
                                    {
                                        "slot_index": slot_index,
                                        "repair_case_target": dict(repair_target),
                                        "candidate_test_path": str(repair_path),
                                        "compile_status": str(repair_compile_gate.get("status") or "not_run"),
                                        "test_status": str(repair_test_gate.get("status") or "not_run") if repair_test_gate else "not_run",
                                        "selected_action_family": str(response.candidate.selected_action_family or ""),
                                        "target_mutant_ids": [str(item) for item in list(response.candidate.target_mutant_ids or []) if str(item).strip()],
                                    }
                                )
                                accepted_source = repair_source
                                accepted_relative_path = repair_relative_path
                                accepted_selector_hint = repair_selector_hint
                                accepted_compile_gate = repair_compile_gate
                                accepted_test_gate = repair_test_gate
                                accepted_feedback = repair_feedback
                                focused_method_name = str(repair_response.candidate.focused_test_method_name or "").strip()
                                break
                            rejected_repairs.append(
                                {
                                    "slot_index": slot_index,
                                    "repair_case_target": dict(repair_target),
                                    "candidate_test_path": str(repair_path),
                                    "compile_status": str(repair_compile_gate.get("status") or "not_run"),
                                    "test_status": str(repair_test_gate.get("status") or "not_run") if repair_test_gate else "not_run",
                                }
                            )
                        else:
                            rejected_repairs.append(
                                {
                                    "slot_index": slot_index,
                                    "repair_case_target": dict(repair_target),
                                    "candidate_test_path": "",
                                    "compile_status": "skipped",
                                    "test_status": "skipped",
                                    "issue": "repair_agent_returned_no_candidate",
                                }
                            )
                    if not accepted_source:
                        batch_record["issues"].append("repair_fixed_gate_failed")
            else:
                batch_record["issues"].append("agent_returned_no_candidate")

            if accepted_source:
                base_method_names = set(_method_names_from_source(current_source, class_name))
                candidate_method_names = _method_names_from_source(accepted_source, class_name)
                if focused_method_name and focused_method_name not in candidate_method_names:
                    focused_method_name = ""
                if not focused_method_name:
                    for name in candidate_method_names:
                        if name not in base_method_names and name not in accepted_method_names:
                            focused_method_name = name
                            break
                batch_record["focused_test_method_name"] = focused_method_name
                method_block = _extract_method_block(accepted_source, focused_method_name)
                if not focused_method_name or not method_block.strip():
                    batch_record["issues"].append("focused_method_not_extractable")
                else:
                    existing_method_names = set(_method_names_from_source(round_union_source, class_name))
                    original_method_name = focused_method_name
                    if focused_method_name in existing_method_names:
                        renamed_method_name = _unique_method_name(focused_method_name, existing_method_names)
                        renamed_block = _rename_method_block(method_block, focused_method_name, renamed_method_name)
                        if renamed_block != method_block:
                            method_block = renamed_block
                            focused_method_name = renamed_method_name
                            batch_record["focused_test_method_name_original"] = original_method_name
                            batch_record["focused_test_method_name"] = focused_method_name
                    merged_source, merged = _merge_method_into_suite(round_union_source, method_block, focused_method_name)
                    if not merged:
                        batch_record["issues"].append("focused_method_not_merged")
                    else:
                        union_path, union_compile_gate, union_test_gate, union_feedback = _evaluate_suite_source_on_fixed(
                            workspace_seed=current_workspace_seed,
                            workspace_dir=mutation_workspace(slot_dir / "union_workspace"),
                            candidate_relative_path=accepted_relative_path,
                            candidate_source=merged_source,
                            class_name=class_name,
                            selector_hint=accepted_selector_hint,
                            config_path=config_path,
                        )
                        write_json(slot_dir / "union_compile_gate.json", union_compile_gate)
                        if union_test_gate:
                            write_json(slot_dir / "union_test_gate.json", union_test_gate)
                        union_failing_text = _read_failing_tests(union_test_gate.get("cwd")) if union_test_gate else ""
                        union_has_assertion_failure = "AssertionFailedError" in union_failing_text or "ComparisonFailure" in union_failing_text
                        if str(union_compile_gate.get("status") or "") == "passed" and str(union_test_gate.get("status") or "not_run") == "passed" and not union_has_assertion_failure:
                            round_union_source = merged_source
                            accepted_method_names.append(focused_method_name)
                            batch_record["accepted_into_batch_union"] = True
                            batch_record["union_candidate_test_path"] = str(union_path)
                            batch_record["status"] = "accepted_into_batch_union"
                            last_fixed_feedback = union_feedback
                        else:
                            batch_record["issues"].append("batch_union_fixed_gate_failed")
            if batch_record["status"] == "pending":
                batch_record["status"] = "rejected"
            batch_candidates.append(batch_record)

        round_result.batch_candidates = batch_candidates
        round_result.accepted_batch_method_names = list(accepted_method_names)
        round_result.selected_action_family = str(
            next((item.get("selected_action_family") for item in batch_candidates if str(item.get("selected_action_family") or "").strip()), "")
        )
        merged_mutant_ids: list[str] = []
        for item in batch_candidates:
            for mut_id in list(item.get("target_mutant_ids") or []):
                token = str(mut_id or "").strip()
                if token and token not in merged_mutant_ids:
                    merged_mutant_ids.append(token)
        round_result.target_mutant_ids = merged_mutant_ids
        round_result.focus_summary = " | ".join(
            str(item.get("focus_summary") or "").strip()
            for item in batch_candidates
            if str(item.get("focus_summary") or "").strip()
        )[:1200]
        round_result.expected_observable_delta = " | ".join(
            str(item.get("expected_observable_delta") or "").strip()
            for item in batch_candidates
            if str(item.get("expected_observable_delta") or "").strip()
        )[:1200]
        t_pass_path = round_dir / "T_pass.json"
        f_fail_path = round_dir / "F_fail.json"
        t_fix_path = round_dir / "T_fix.json"
        t_final_path = round_dir / "T_final.json"
        round_result.t_pass_path = str(t_pass_path)
        round_result.f_fail_path = str(f_fail_path)
        round_result.t_fix_path = str(t_fix_path)
        round_result.t_final_path = str(t_final_path)
        round_result.t_pass_count = len(t_pass)
        round_result.f_fail_count = len(f_fail)
        round_result.t_fix_count = len(t_fix)
        round_result.t_final_count = len(t_pass) + len(t_fix)
        write_json(t_pass_path, {"round_id": round_id, "items": t_pass})
        write_json(f_fail_path, {"round_id": round_id, "items": f_fail})
        write_json(t_fix_path, {"round_id": round_id, "items": t_fix, "rejected_repairs": rejected_repairs})
        write_json(t_final_path, {"round_id": round_id, "items": t_pass + t_fix})

        if not accepted_method_names:
            round_result.compile_status = "skipped"
            round_result.test_status = "skipped"
            round_result.promotion_decision = "rejected:no_batch_candidate_accepted"
            round_result.issues.append("no_batch_candidate_accepted")
            previous_feedback = {
                "fixed_feedback": last_fixed_feedback,
                "mutation_feedback": current_mutation_feedback,
                "survivor_focus": current_focus,
                "candidate_outcome": {
                    "accepted_into_suite": False,
                    "suite_improved": False,
                    "improvement_reason": "",
                    "promotion_decision": round_result.promotion_decision,
                },
            }
            _update_mutation_episode_state(
                episode_state,
                round_result=round_result,
                candidate_source=current_source,
                fixed_feedback=last_fixed_feedback,
                mutation_feedback=current_mutation_feedback,
            )
            write_json(round_dir / "round_result.json", round_result.to_dict())
            write_json(episode_state_path, episode_state)
            rounds.append(round_result)
            plateau_count += 1
            if plateau_count >= max(int(plateau_patience), 1):
                break
            continue

        final_union_path, final_compile_gate, final_test_gate, final_feedback = _evaluate_suite_source_on_fixed(
            workspace_seed=current_workspace_seed,
            workspace_dir=mutation_workspace(round_dir / "final_union_workspace"),
            candidate_relative_path=relative_test_path,
            candidate_source=round_union_source,
            class_name=class_name,
            selector_hint=current_selector or class_name,
            config_path=config_path,
        )
        write_json(round_dir / "final_union_compile_gate.json", final_compile_gate)
        if final_test_gate:
            write_json(round_dir / "final_union_test_gate.json", final_test_gate)
        final_union_workspace = _workspace_root_from_test_path(final_union_path)
        round_result.candidate_test_path = str(final_union_path)
        round_result.workspace_dir = str(final_union_workspace)
        round_result.compile_status = str(final_compile_gate.get("status") or "not_run")
        round_result.test_status = str(final_test_gate.get("status") or "not_run") if final_test_gate else "not_run"
        final_failing_text = _read_failing_tests(final_test_gate.get("cwd")) if final_test_gate else ""
        round_result.has_assertion_failure = "AssertionFailedError" in final_failing_text or "ComparisonFailure" in final_failing_text

        mutation_selector, mutation_selector_candidates = _suite_mutation_selector(
            round_union_source,
            class_name,
            current_selector or class_name,
        )
        round_result.target_test_selector = mutation_selector

        if round_result.compile_status == "passed" and round_result.test_status == "passed" and not round_result.has_assertion_failure:
            mutation_result = run_mutation_analysis(
                workspace_dir=final_union_workspace,
                test_selector=mutation_selector,
                selector_candidates=mutation_selector_candidates,
                config_path=config_path,
                top_k_live=top_k_live,
                target_handle=tester_case.target_handle,
                mutation_reuse_mode=mutation_reuse_mode,
            )
            mutation_feedback = build_mutation_feedback(mutation_result, top_k=top_k_live)
            write_json(round_dir / "mutation_result.json", mutation_result.to_dict())
            write_json(round_dir / "mutation_feedback.json", mutation_feedback)
            if mutation_result.status != "passed":
                raise RuntimeError(f"mutgen_round_mutation_failed:{mutation_result.status}:{round_dir}")
            round_result.mutation_result = mutation_result.to_dict()
            round_result.current_mutation_score = float(mutation_result.mutation_score_generated or 0.0)
            round_result.current_mutation_score_covered = float(mutation_result.mutation_score_covered or 0.0)
            round_result.current_live_mutants = int(mutation_result.mutants_live or 0)
            round_result.current_mutants_covered = int(mutation_result.mutants_covered or 0)
            round_result.current_uncovered_mutants = int(mutation_result.uncov_mutant_count or 0)
            round_result.target_method_coverage_preserved = _target_method_coverage_preserved(
                current_result,
                mutation_result,
            )
            round_result.improvement_reason = _improvement_reason(current_result, mutation_result)
            better_state = _is_better_mutation_state(
                current_result,
                mutation_result,
                stop_mode=normalized_stop_mode,
            )
            round_result.suite_improved = False
            if mutation_result.status == "passed":
                promotion_guard = _mutation_promotion_guard(
                    current_result,
                    mutation_result,
                    stop_mode=normalized_stop_mode,
                )
                if promotion_guard:
                    round_result.promotion_decision = f"rejected:{promotion_guard}"
                    round_result.issues.append(promotion_guard)
                    plateau_count += 1
                elif better_state:
                    round_result.promoted = True
                    round_result.suite_improved = True
                    round_result.promotion_decision = "promoted:mutation_first_state_improved"
                    current_result = mutation_result
                    current_source = round_union_source
                    current_workspace_seed = str(final_union_workspace)
                    current_selector = str(mutation_result.target_test_selector or mutation_selector or class_name)
                    final_round_id = round_id
                    accepted_round_count += 1
                    plateau_count = 0
                    if _is_better_mutation_state(best_result, mutation_result, stop_mode=normalized_stop_mode):
                        best_result = mutation_result
                        best_round_id = round_id
                else:
                    round_result.promotion_decision = "rejected:mutation_first_no_state_improvement"
                    round_result.issues.append("mutation_first_rejected_no_improvement")
                    plateau_count += 1
            else:
                round_result.promotion_decision = f"rejected:mutation_analysis_failed:{mutation_result.status}"
                round_result.issues.append(f"mutation_analysis_failed:{mutation_result.status}")
                plateau_count += 1
            previous_feedback = {
                "fixed_feedback": final_feedback,
                "mutation_feedback": mutation_feedback if round_result.promoted else current_mutation_feedback,
                "survivor_focus": _select_survivor_focus(mutation_feedback if round_result.promoted else current_mutation_feedback),
                "candidate_outcome": {
                    "accepted_into_suite": round_result.promoted,
                    "suite_improved": round_result.suite_improved,
                    "improvement_reason": round_result.improvement_reason,
                    "promotion_decision": round_result.promotion_decision,
                    "accepted_batch_method_names": list(accepted_method_names),
                },
            }
            _update_mutation_episode_state(
                episode_state,
                round_result=round_result,
                candidate_source=round_union_source if round_result.promoted else current_source,
                fixed_feedback=final_feedback,
                mutation_feedback=mutation_feedback if round_result.promoted else current_mutation_feedback,
            )
        else:
            round_result.promotion_decision = "rejected:final_batch_union_fixed_gate_failed"
            round_result.issues.append("final_batch_union_fixed_gate_failed")
            previous_feedback = {
                "fixed_feedback": final_feedback,
                "mutation_feedback": current_mutation_feedback,
                "survivor_focus": current_focus,
                "candidate_outcome": {
                    "accepted_into_suite": False,
                    "suite_improved": False,
                    "improvement_reason": "",
                    "promotion_decision": round_result.promotion_decision,
                    "accepted_batch_method_names": list(accepted_method_names),
                },
            }
            _update_mutation_episode_state(
                episode_state,
                round_result=round_result,
                candidate_source=round_union_source,
                fixed_feedback=final_feedback,
                mutation_feedback=current_mutation_feedback,
            )
            plateau_count += 1

        write_json(round_dir / "round_result.json", round_result.to_dict())
        write_json(episode_state_path, episode_state)
        rounds.append(round_result)

        if _stop_condition_satisfied(current_result, stop_mode=normalized_stop_mode):
            break
        if plateau_count >= max(int(plateau_patience), 1):
            break

    final_candidate_path = _write_final_candidate(effective_mutation_dir, current_source)
    plateau_stop = plateau_count >= max(int(plateau_patience), 1)
    status = "completed_plateau_stop" if plateau_stop else "completed"
    if _stop_condition_satisfied(current_result, stop_mode=normalized_stop_mode):
        status = "completed_no_remaining_focus_mutants"
    result = MutationGuidedResult(
        status=status,
        max_rounds=max_rounds,
        completed_rounds=max(len(rounds) - 1, 0),
        accepted_round_count=accepted_round_count,
        best_round_id=best_round_id,
        final_round_id=final_round_id,
        final_test_path=str(final_candidate_path),
        final_test_selector=current_selector,
        initial_mutation_score=float(initial_result.mutation_score_generated or 0.0),
        initial_mutation_score_covered=float(initial_result.mutation_score_covered or 0.0),
        best_mutation_score=float(best_result.mutation_score_generated or 0.0),
        best_mutation_score_covered=float(best_result.mutation_score_covered or 0.0),
        final_mutation_score=float(current_result.mutation_score_generated or 0.0),
        final_mutation_score_covered=float(current_result.mutation_score_covered or 0.0),
        mutation_score_improvement=round(float(current_result.mutation_score_generated or 0.0) - float(initial_result.mutation_score_generated or 0.0), 4),
        mutation_score_improvement_covered=round(float(current_result.mutation_score_covered or 0.0) - float(initial_result.mutation_score_covered or 0.0), 4),
        live_mutants_initial=int(initial_result.mutants_live or 0),
        live_mutants_final=int(current_result.mutants_live or 0),
        mutants_covered_final=int(current_result.mutants_covered or 0),
        mutants_killed_final=int(current_result.mutants_killed or 0),
        uncovered_mutants_final=int(current_result.uncov_mutant_count or 0),
        plateau_stop=plateau_stop,
        rounds=rounds,
        notes=list(current_result.notes or []),
    )
    result_path = effective_mutation_dir / "mutation_guided_result.json"
    write_json(result_path, result.to_dict())
    return result, result_path

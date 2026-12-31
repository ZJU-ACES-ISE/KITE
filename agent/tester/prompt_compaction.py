from __future__ import annotations

from typing import Any

from agent.common import compact_prompt_value


def _short_text(value: Any, limit: int = 500) -> str:
    text = " ".join(str(value or "").split())
    if len(text) <= limit:
        return text
    return text[: max(limit - 3, 0)].rstrip() + "..."


def _short_list(values: Any, *, limit: int, item_chars: int = 500) -> list[Any]:
    result: list[Any] = []
    for value in list(values or [])[: max(int(limit), 0)]:
        if isinstance(value, dict):
            result.append(compact_prompt_value(value))
        else:
            text = _short_text(value, item_chars)
            if text:
                result.append(text)
    return result


def _expected_actual_pairs(values: Any) -> list[dict[str, str]]:
    result: list[dict[str, str]] = []
    for value in list(values or [])[:3]:
        if not isinstance(value, dict):
            continue
        expected = _short_text(value.get("expected") or value.get("agent_expected"), 300)
        actual = _short_text(value.get("actual") or value.get("fixed_actual"), 300)
        if expected or actual:
            result.append({"expected": expected, "actual": actual})
    return result


def _failure_summaries(values: Any) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for value in list(values or [])[:4]:
        if not isinstance(value, dict):
            continue
        item = {
            "selector": _short_text(value.get("selector"), 240),
            "message": _short_text(value.get("message"), 500),
            "expected_actual": _expected_actual_pairs(
                value.get("expected_actual_pairs") or value.get("expected_actual")
            ),
        }
        compacted = compact_prompt_value(item)
        if compacted:
            result.append(compacted)
    return result


def _compact_probe(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        return {}
    keys = (
        "round_id",
        "fixed_compile_status",
        "fixed_test_status",
        "injected_compile_status",
        "injected_test_status",
        "discriminative_status",
        "discriminative_outcome",
        "accepted_discriminative_status",
        "variant_killed",
        "effective_kill",
        "promoted_to_canonical",
    )
    result = {key: value.get(key) for key in keys if value.get(key) not in (None, "")}
    result["issues"] = _short_list(value.get("issues"), limit=4, item_chars=300)
    return compact_prompt_value(result)


def _compact_history_gate(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        return {}
    return compact_prompt_value(
        {
            "status": value.get("status"),
            "checked_history_count": value.get("checked_history_count"),
            "failed_history_count": value.get("failed_history_count"),
            "failed_history_plan_ids": _short_list(
                value.get("failed_history_plan_ids"), limit=12, item_chars=160
            ),
        }
    )


def _compact_focus_feedback(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        return {}
    rows: list[dict[str, Any]] = []
    for raw in list(value.get("focus_feedback") or [])[:8]:
        if not isinstance(raw, dict):
            continue
        discriminative_status = raw.get("discriminative_status")
        row = {
            "plan_id": raw.get("plan_id"),
            "mechanism_family": raw.get("mechanism_family"),
            "mechanism_summary": _short_text(raw.get("mechanism_summary"), 320),
            "last_status": raw.get("last_status"),
            "last_failure_signal": _short_text(
                raw.get("last_failure_signal") or raw.get("failure_signal"), 240
            ),
            "discriminative_status": discriminative_status,
            "discriminative_outcome": raw.get("discriminative_outcome"),
            "fixed_test_status": raw.get("fixed_test_status"),
            "injected_test_status": raw.get("injected_test_status"),
            "effective_kill": raw.get("effective_kill"),
            "still_surviving": (
                not bool(raw.get("effective_kill"))
                if discriminative_status not in (None, "")
                else None
            ),
            "issues": _short_list(raw.get("issues"), limit=3, item_chars=240),
        }
        compacted = compact_prompt_value(row)
        if compacted:
            rows.append(compacted)
    return compact_prompt_value(
        {
            "round_id": value.get("round_id"),
            "promoted_to_canonical": value.get("promoted_to_canonical"),
            "focus_feedback": rows,
        }
    )


def _repair_objective(feedback: dict[str, Any]) -> str:
    if feedback.get("compile_error_summary"):
        return "repair the listed compile errors without reintroducing forbidden symbols"
    if feedback.get("expected_actual_pairs") or feedback.get("fixed_observed_behavior"):
        return "align assertions with observed fixed-side behavior or use a stable invariant"
    if feedback.get("failure_summary") or feedback.get("failing_selectors"):
        return "repair the listed failing tests while preserving passing tests"
    probe = feedback.get("baseline_probe") or {}
    if isinstance(probe, dict) and str(probe.get("discriminative_status") or "") == "nondiscriminative_pass_pass":
        return "preserve fixed-valid behavior and strengthen the input or assertion around the injected patch"
    if feedback.get("pooled_focus_feedback"):
        return "target the surviving focus variants while preserving fixed-side correctness"
    return ""


def compact_gate_feedback(
    feedback: dict[str, Any] | None,
    *,
    stage: str = "",
) -> dict[str, Any]:
    """Build the one canonical model-visible view of compile/test feedback."""
    source = dict(feedback or {})
    result: dict[str, Any] = {
        "stage": str(stage or ""),
        "agent_issue": _short_text(source.get("agent_issue"), 240),
        "compile_status": source.get("compile_status"),
        "test_status": source.get("test_status"),
        "compile_failure_categories": _short_list(
            source.get("compile_failure_categories"), limit=6, item_chars=160
        ),
        "compile_error_summary": _short_list(
            source.get("compile_error_summary"), limit=5, item_chars=500
        ),
        "forbidden_symbols": _short_list(
            source.get("forbidden_symbols"), limit=10, item_chars=200
        ),
        "failing_selectors": _short_list(
            source.get("failing_selectors"), limit=4, item_chars=240
        ),
        "failure_signals": _short_list(
            source.get("failure_signals"), limit=6, item_chars=160
        ),
        "expected_actual_pairs": _expected_actual_pairs(source.get("expected_actual_pairs")),
        "failure_summary": _failure_summaries(source.get("failure_summary")),
        "fixed_observed_behavior": _expected_actual_pairs(source.get("fixed_observed_behavior")),
        "repair_case_target": compact_prompt_value(source.get("repair_case_target") or {}),
        "baseline_probe": _compact_probe(source.get("baseline_probe")),
        "history_regression_gate": _compact_history_gate(source.get("history_regression_gate")),
        "pooled_focus_feedback": _compact_focus_feedback(source.get("pooled_focus_feedback")),
        "behavior_delta": compact_prompt_value(source.get("behavior_delta") or {}),
    }
    for key in ("fixed_feedback", "injected_feedback"):
        nested = source.get(key)
        if isinstance(nested, dict):
            result[key] = compact_gate_feedback(nested, stage=key.removesuffix("_feedback"))
    objective = _repair_objective(source)
    if objective:
        result["unresolved_objective"] = objective
    return compact_prompt_value(result)


def compact_suite_memory(suite_memory: dict[str, Any] | None) -> dict[str, Any]:
    source = dict(suite_memory or {})
    recent_steps: list[dict[str, Any]] = []
    for raw in list(source.get("completed_steps") or [])[-3:]:
        if not isinstance(raw, dict):
            continue
        recent_steps.append(
            compact_prompt_value(
                {
                    "plan_id": raw.get("plan_id"),
                    "status": raw.get("status") or raw.get("variant_status"),
                    "effective_kill": raw.get("effective_kill"),
                    "focus_plan_ids": _short_list(raw.get("focus_plan_ids"), limit=8, item_chars=160),
                    "new_kill_plan_ids": _short_list(raw.get("new_kill_plan_ids"), limit=8, item_chars=160),
                }
            )
        )
    current_step = source.get("current_step") or {}
    return compact_prompt_value(
        {
            "loop_mode": source.get("loop_mode"),
            "canonical_relative_path": source.get("canonical_relative_path"),
            "canonical_class_name": source.get("canonical_class_name"),
            "current_canonical_sha1": source.get("current_canonical_sha1"),
            "killed_plan_ids": _short_list(source.get("killed_plan_ids"), limit=20, item_chars=160),
            "surviving_plan_ids": _short_list(source.get("surviving_plan_ids"), limit=20, item_chars=160),
            "history_regression_count": source.get("history_regression_count"),
            "current_step": compact_prompt_value(
                {
                    "plan_id": current_step.get("plan_id") if isinstance(current_step, dict) else "",
                    "focus_plan_ids": (
                        _short_list(current_step.get("focus_plan_ids"), limit=8, item_chars=160)
                        if isinstance(current_step, dict)
                        else []
                    ),
                    "scheduler_mode": current_step.get("scheduler_mode") if isinstance(current_step, dict) else "",
                }
            ),
            "recent_steps": recent_steps,
        }
    )

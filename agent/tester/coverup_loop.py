from __future__ import annotations

from agent.structured_output import generate_with_artifacts

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from skill_library_v2.common import write_json

from .baseline_runner import (
    _candidate_record_rank,
    _evaluate_candidate_record,
    _normalize_baseline_candidates,
    _repair_targets_from_feedback,
    _restrict_feedback_to_repair_target,
)
from .coverup_agent import CoverupAgent
from .coverage_runner import build_initial_coverage_snapshot, measure_candidate_coverage_snapshot
from .coverage_segmenter import build_uncovered_segments
from .types import (
    BaselineGenerationResult,
    BaselineRoundResult,
    CoverageGuidedResult,
    CoverageSegment,
    CoverageSnapshot,
    TesterCase,
)


def run_coverup_preprocess(
    tester_case: TesterCase,
    *,
    preprocess_dir: str | Path,
    workspace_root: str | Path | None = None,
    config_path: str | None = None,
) -> tuple[CoverageGuidedResult, Path]:
    preprocess_path = Path(preprocess_dir)
    preprocess_path.mkdir(parents=True, exist_ok=True)

    snapshot, snapshot_path = build_initial_coverage_snapshot(
        tester_case,
        output_dir=preprocess_path,
        workspace_dir=(Path(workspace_root).expanduser().resolve() / "coverup" / "preprocess_workspace") if workspace_root else None,
        config_path=config_path,
    )
    segments, segments_path = build_uncovered_segments(
        tester_case,
        snapshot,
        output_dir=preprocess_path,
    )
    result = CoverageGuidedResult(
        status="prepared",
        coverage_snapshot_path=str(snapshot_path),
        segments_path=str(segments_path),
        prompt_mode="coverup_v1",
        coverage_snapshot=snapshot.to_dict(),
        segments=[segment.to_dict() for segment in segments],
        notes=[
            "Target-method coverage snapshot and uncovered segment extraction prepared for CoverUp-style generation.",
        ],
    )
    result_path = preprocess_path / "coverup_preprocess_result.json"
    result_path.write_text(json.dumps(result.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
    return result, result_path


def _relative_test_path(tester_case: TesterCase) -> str:
    class_name = str(tester_case.target_handle.class_name or "")
    package_name, _, simple_name = class_name.rpartition(".")
    package_path = package_name.replace(".", "/") if package_name else ""
    test_class_name = "BugForge" + (simple_name or "Target") + "CoverUpTest"
    if package_path:
        return "src/test/java/" + package_path + "/" + test_class_name + ".java"
    return "src/test/java/" + test_class_name + ".java"


def _default_test_class_name(tester_case: TesterCase) -> str:
    class_name = str(tester_case.target_handle.class_name or "")
    package_name, _, simple_name = class_name.rpartition(".")
    test_class_name = "BugForge" + (simple_name or "Target") + "CoverUpTest"
    if package_name:
        return package_name + "." + test_class_name
    return test_class_name


def _empty_feedback() -> dict[str, Any]:
    return {
        "compile_status": "not_run",
        "test_status": "not_run",
        "failure_summary": [],
        "compile_error_summary": [],
        "forbidden_symbols": [],
    }


def _line_gain(previous_snapshot: CoverageSnapshot, next_snapshot: CoverageSnapshot) -> dict[str, Any]:
    prev_lines = set(previous_snapshot.covered_lines or [])
    next_lines = set(next_snapshot.covered_lines or [])
    prev_branch_lines = {int(entry.get("line") or 0) for entry in (previous_snapshot.branch_sites or [])} - {
        int(entry.get("line") or 0) for entry in (previous_snapshot.uncovered_branches or [])
    }
    next_branch_lines = {int(entry.get("line") or 0) for entry in (next_snapshot.branch_sites or [])} - {
        int(entry.get("line") or 0) for entry in (next_snapshot.uncovered_branches or [])
    }
    gained_lines = sorted(next_lines - prev_lines)
    gained_branch_lines = sorted(next_branch_lines - prev_branch_lines)
    return {
        "gained_lines": gained_lines,
        "gained_branch_lines": gained_branch_lines,
        "line_gain_count": len(gained_lines),
        "branch_gain_count": len(gained_branch_lines),
        "coverage_improved": bool(gained_lines or gained_branch_lines),
    }


def _coverup_fixed_runnable(record: dict[str, Any] | None) -> bool:
    if not isinstance(record, dict):
        return False
    compile_status = str(record.get("compile_status") or "not_run")
    test_status = str(record.get("test_status") or "not_run")
    has_assertion_failure = bool(record.get("has_assertion_failure"))
    return compile_status == "passed" and test_status == "passed" and not has_assertion_failure


def _round_result_from_record(
    *,
    round_id: str,
    prompt_payload_path: Path,
    generation_mode: str,
    record: dict[str, Any] | None,
    issues: list[str] | None = None,
    notes: list[str] | None = None,
) -> BaselineRoundResult:
    if record is None:
        return BaselineRoundResult(
            round_id=round_id,
            prompt_payload_path=str(prompt_payload_path),
            prompt_mode="coverup_v1",
            generation_mode=generation_mode,
            compile_status="skipped",
            test_status="skipped",
            target_exercised=False,
            has_assertion_failure=False,
            issues=list(issues or []),
            notes=list(notes or []),
        )
    return BaselineRoundResult(
        round_id=round_id,
        prompt_payload_path=str(prompt_payload_path),
        prompt_mode="coverup_v1",
        generation_mode=generation_mode,
        candidate_test_path=str(record.get("candidate_test_path") or ""),
        workspace_dir=str(record.get("workspace_dir") or ""),
        compile_status=str(record.get("compile_status") or "not_run"),
        test_status=str(record.get("test_status") or "not_run"),
        target_exercised=_coverup_fixed_runnable(record),
        has_assertion_failure=bool(record.get("has_assertion_failure")),
        selected_canonical_candidate_id=str(record.get("candidate_id") or ""),
        candidate_pool_size=1 if record else 0,
        issues=list(issues or []),
        notes=list(notes or []),
    )


def run_coverup_guided_suite(
    tester_case_path: str | Path,
    *,
    output_root: str | Path | None = None,
    max_rounds: int = 5,
    config_path: str | None = None,
    workspace_root: str | Path | None = None,
) -> tuple[dict[str, Any], Path]:
    from .baseline_runner import _load_tester_case
    from .case_builder import tester_method_dir

    tester_case = _load_tester_case(tester_case_path)
    target_dir = tester_method_dir(tester_case.target_handle, output_root=output_root)
    suite_dir = target_dir / "single_suite"
    suite_dir.mkdir(parents=True, exist_ok=True)

    preprocess_result, preprocess_result_path = run_coverup_preprocess(
        tester_case,
        preprocess_dir=suite_dir / "coverup_preprocess",
        workspace_root=workspace_root,
        config_path=config_path,
    )
    tester_case.coverage_guidance = {
        "mode": "coverup_v1",
        "coverage_snapshot_path": str(preprocess_result.coverage_snapshot_path or ""),
        "segments_path": str(preprocess_result.segments_path or ""),
        "coverage_snapshot": dict(preprocess_result.coverage_snapshot or {}),
        "segments": list(preprocess_result.segments or []),
        "notes": list(preprocess_result.notes or []),
    }
    snapshot = CoverageSnapshot(**dict(preprocess_result.coverage_snapshot or {}))
    segments = [CoverageSegment(**dict(item)) for item in list(preprocess_result.segments or [])]
    write_json(suite_dir / "cases" / "baseline_tester_case.json", tester_case.to_dict())

    agent = CoverupAgent(config_path=config_path)
    rounds: list[BaselineRoundResult] = []
    canonical_record: dict[str, Any] | None = None
    canonical_source = ""
    canonical_relative_path = _relative_test_path(tester_case)
    canonical_class_name = _default_test_class_name(tester_case)
    plan_traces: list[dict[str, Any]] = []
    stage_timings: dict[str, Any] = {
        "coverage_guided_preprocess": {
            "stage": "coverage_guided_preprocess",
            "duration_seconds": 0.0,
            "status": "passed",
            "mode": "coverup_v1",
            "result_path": str(preprocess_result_path),
        },
    }

    candidate_workspace_root = (
        Path(workspace_root).expanduser().resolve() / "coverup" / "candidate_workspaces"
        if workspace_root else suite_dir / "coverup_workspaces"
    )

    coverage_loop_started = time.perf_counter()
    previous_feedback: dict[str, Any] = _empty_feedback()
    current_snapshot = snapshot
    completed_rounds = 0
    accepted_round_id = ""
    accepted_test_path = ""
    accepted_workspace_dir = ""
    accepted_selector = ""

    for round_index, segment in enumerate(segments[: max(int(max_rounds), 1)], start=1):
        round_id = f"round_{round_index:02d}"
        round_dir = suite_dir / "coverup" / round_id
        round_dir.mkdir(parents=True, exist_ok=True)
        generation_mode = "generate_segment_test" if not canonical_source else "repair_or_extend_candidate"
        missing_coverage_feedback = {
            "segment_id": segment.segment_id,
            "focus_lines": list(segment.metadata.get("absolute_lines") or []),
            "focus_branch_hints": list(segment.branch_hints or []),
            "focus_reason": str(segment.focus_reason or ""),
            "remaining_uncovered_lines": list(current_snapshot.uncovered_lines or []),
            "remaining_uncovered_branches": list(current_snapshot.uncovered_branches or []),
        }

        (response, meta) = generate_with_artifacts(round_dir, agent.generate,
            tester_case,
            snapshot=current_snapshot,
            segment=segment,
            round_index=round_index,
            generation_mode=generation_mode,
            candidate_source=canonical_source,
            previous_feedback=previous_feedback,
            missing_coverage_feedback=missing_coverage_feedback,
        )
        prompt_payload_path = round_dir / "prompt_payload.json"

        if not response.should_accept or response.candidate is None:
            rounds.append(
                _round_result_from_record(
                    round_id=round_id,
                    prompt_payload_path=prompt_payload_path,
                    generation_mode=generation_mode,
                    record=None,
                    issues=["coverup_agent_returned_no_candidate"],
                )
            )
            previous_feedback = {"agent_issue": "no_candidate"}
            completed_rounds = round_index
            continue

        requested_symbols = list(getattr(response.candidate, "requested_symbols", []) or [])
        if bool(getattr(response.candidate, "needs_more_context", False)) and requested_symbols:
            (response, meta) = generate_with_artifacts(round_dir, agent.generate,
                tester_case,
                snapshot=current_snapshot,
                segment=segment,
                round_index=round_index,
                generation_mode="generate_with_requested_context",
                candidate_source=canonical_source,
                previous_feedback=previous_feedback,
                missing_coverage_feedback=missing_coverage_feedback,
                requested_symbols=requested_symbols,
                artifact_prefix='requested_context_',
            )
            if not response.should_accept or response.candidate is None:
                rounds.append(
                    _round_result_from_record(
                        round_id=round_id,
                        prompt_payload_path=prompt_payload_path,
                        generation_mode="generate_with_requested_context",
                        record=None,
                        issues=["coverup_agent_requested_context_but_still_no_candidate"],
                    )
                )
                previous_feedback = {"agent_issue": "requested_context_no_candidate"}
                completed_rounds = round_index
                continue

        draft = response.candidate
        record = _evaluate_candidate_record(
            tester_case=tester_case,
            candidate_id=f"coverup_candidate_{round_index:02d}",
            candidate_source=str(draft.test_source or ""),
            relative_path=str(draft.test_file_path or "").strip() or canonical_relative_path,
            selector_hint=str(draft.target_test_selector or "").strip(),
            class_name=str(draft.test_class_name or "").strip() or canonical_class_name,
            workspace_dir=candidate_workspace_root / round_id / "candidate_01",
            config_path=config_path,
            role="coverup_candidate",
        )

        round_result = _round_result_from_record(
            round_id=round_id,
            prompt_payload_path=prompt_payload_path,
            generation_mode=generation_mode,
            record=record,
        )

        candidate_snapshot, candidate_snapshot_path, coverage_meta = measure_candidate_coverage_snapshot(
            tester_case,
            workspace_dir=record.get("workspace_dir") or "",
            selector=str(record.get("target_test_selector") or ""),
            output_dir=round_dir / "coverage_measurement",
        )
        gain: dict[str, Any] = {
            "gained_lines": [],
            "gained_branch_lines": [],
            "line_gain_count": 0,
            "branch_gain_count": 0,
            "coverage_improved": False,
        }
        accepted_record: dict[str, Any] | None = None
        accepted_snapshot: CoverageSnapshot | None = None
        accepted_gain: dict[str, Any] = dict(gain)
        accepted_by_coverage = False
        acceptance_reason = ""
        fallback_record = record if _coverup_fixed_runnable(record) else None
        fallback_snapshot = candidate_snapshot
        fallback_gain: dict[str, Any] = dict(gain)
        fallback_reason = "fixed_green_without_coverage_gain"
        repair_feedback = dict(record.get("feedback") or {})

        if candidate_snapshot is None:
            round_result.issues.append("candidate_coverage_measurement_failed")
            round_result.notes.append(str(coverage_meta))
            if fallback_record is None:
                rounds.append(round_result)
                previous_feedback = dict(record.get("feedback") or {})
                completed_rounds = round_index
                continue
            fallback_reason = "fixed_green_without_coverage_measurement"
        else:
            gain = _line_gain(current_snapshot, candidate_snapshot)
            fallback_gain = dict(gain)
            write_json(round_dir / "coverage_gain.json", gain)
            if fallback_record is not None and gain["coverage_improved"]:
                accepted_record = record
                accepted_snapshot = candidate_snapshot
                accepted_gain = dict(gain)
                accepted_by_coverage = True
                acceptance_reason = "coverage_gain"

        if accepted_record is None and _coverup_fixed_runnable(record) and candidate_snapshot is not None:
            repair_feedback = dict(record.get("feedback") or {})
            repair_feedback["missing_coverage_feedback"] = {
                **missing_coverage_feedback,
                **gain,
            }
            (response2, meta2) = generate_with_artifacts(round_dir, agent.generate,
                tester_case,
                snapshot=current_snapshot,
                segment=segment,
                round_index=round_index,
                generation_mode="repair_missing_coverage",
                candidate_source=str(record.get("candidate_source") or ""),
                previous_feedback=repair_feedback,
                missing_coverage_feedback=repair_feedback["missing_coverage_feedback"],
                artifact_prefix='missing_coverage_',
            )
            if response2.should_accept and response2.candidate is not None:
                draft2 = response2.candidate
                record2 = _evaluate_candidate_record(
                    tester_case=tester_case,
                    candidate_id=f"coverup_candidate_{round_index:02d}_repair_01",
                    candidate_source=str(draft2.test_source or ""),
                    relative_path=str(draft2.test_file_path or "").strip() or canonical_relative_path,
                    selector_hint=str(draft2.target_test_selector or "").strip() or str(record.get("target_test_selector") or ""),
                    class_name=str(draft2.test_class_name or "").strip() or canonical_class_name,
                    workspace_dir=candidate_workspace_root / round_id / "repair_01",
                    config_path=config_path,
                    role="coverup_repair_candidate",
                )
                candidate_snapshot2, _candidate_snapshot2_path, coverage_meta2 = measure_candidate_coverage_snapshot(
                    tester_case,
                    workspace_dir=record2.get("workspace_dir") or "",
                    selector=str(record2.get("target_test_selector") or ""),
                    output_dir=round_dir / "coverage_measurement_repair",
                )
                if candidate_snapshot2 is not None:
                    gain2 = _line_gain(current_snapshot, candidate_snapshot2)
                    write_json(round_dir / "coverage_gain_repair.json", gain2)
                    if _coverup_fixed_runnable(record2) and gain2["coverage_improved"]:
                        accepted_record = record2
                        accepted_snapshot = candidate_snapshot2
                        accepted_gain = dict(gain2)
                        accepted_by_coverage = True
                        acceptance_reason = "coverage_gain_after_missing_coverage_repair"
                        repair_feedback = dict(record2.get("feedback") or {})
                    elif _coverup_fixed_runnable(record2) and fallback_record is None:
                        fallback_record = record2
                        fallback_snapshot = candidate_snapshot2
                        fallback_gain = dict(gain2)
                        fallback_reason = "fixed_green_repair_without_coverage_gain"
                else:
                    round_result.notes.append(f"repair_coverage_measurement_failed:{coverage_meta2}")

        if accepted_record is None and not _coverup_fixed_runnable(record):
            repair_targets = _repair_targets_from_feedback(dict(record.get("feedback") or {}))
            for repair_case_index, repair_target in enumerate(repair_targets, start=1):
                scoped_feedback = _restrict_feedback_to_repair_target(dict(record.get("feedback") or {}), repair_target)
                (response_fix, meta_fix) = generate_with_artifacts(round_dir / "repairs" / repair_target.get("repair_case_id", f"repair_{repair_case_index:02d}"), agent.generate,
                    tester_case,
                    snapshot=current_snapshot,
                    segment=segment,
                    round_index=round_index,
                    generation_mode="repair_failed_candidate",
                    candidate_source=str(record.get("candidate_source") or ""),
                    previous_feedback=scoped_feedback,
                    missing_coverage_feedback=missing_coverage_feedback,
                )
                repair_dir = round_dir / "repairs" / repair_target.get("repair_case_id", f"repair_{repair_case_index:02d}")
                repair_dir.mkdir(parents=True, exist_ok=True)
                if not response_fix.should_accept or response_fix.candidate is None:
                    continue
                fix_draft = response_fix.candidate
                record_fix = _evaluate_candidate_record(
                    tester_case=tester_case,
                    candidate_id=f"coverup_candidate_{round_index:02d}_fix_{repair_case_index:02d}",
                    candidate_source=str(fix_draft.test_source or ""),
                    relative_path=str(fix_draft.test_file_path or "").strip() or canonical_relative_path,
                    selector_hint=str(fix_draft.target_test_selector or "").strip() or str(record.get("target_test_selector") or ""),
                    class_name=str(fix_draft.test_class_name or "").strip() or canonical_class_name,
                    workspace_dir=candidate_workspace_root / round_id / f"fix_{repair_case_index:02d}",
                    config_path=config_path,
                    role="coverup_fixed_candidate",
                    repair_case_target=repair_target,
                )
                if not _coverup_fixed_runnable(record_fix):
                    continue
                snapshot_fix, _snapshot_fix_path, coverage_meta_fix = measure_candidate_coverage_snapshot(
                    tester_case,
                    workspace_dir=record_fix.get("workspace_dir") or "",
                    selector=str(record_fix.get("target_test_selector") or ""),
                    output_dir=repair_dir / "coverage_measurement",
                )
                if snapshot_fix is None:
                    round_result.notes.append(f"repair_snapshot_missing:{coverage_meta_fix}")
                    if fallback_record is None:
                        fallback_record = record_fix
                        fallback_snapshot = None
                        fallback_gain = dict(gain)
                        fallback_reason = "fixed_green_repair_without_coverage_measurement"
                    continue
                gain_fix = _line_gain(current_snapshot, snapshot_fix)
                write_json(repair_dir / "coverage_gain.json", gain_fix)
                if gain_fix["coverage_improved"]:
                    accepted_record = record_fix
                    accepted_snapshot = snapshot_fix
                    accepted_gain = dict(gain_fix)
                    accepted_by_coverage = True
                    acceptance_reason = "coverage_gain_after_failed_candidate_repair"
                    repair_feedback = dict(record_fix.get("feedback") or {})
                    break
                if fallback_record is None:
                    fallback_record = record_fix
                    fallback_snapshot = snapshot_fix
                    fallback_gain = dict(gain_fix)
                    fallback_reason = "fixed_green_repair_without_coverage_gain"

        if accepted_record is None and fallback_record is not None:
            accepted_record = fallback_record
            accepted_snapshot = fallback_snapshot
            accepted_gain = dict(fallback_gain)
            accepted_by_coverage = False
            acceptance_reason = fallback_reason

        if accepted_record is not None:
            canonical_record = accepted_record
            canonical_source = str(accepted_record.get("candidate_source") or "")
            canonical_relative_path = str(accepted_record.get("relative_test_path") or canonical_relative_path)
            canonical_class_name = str(accepted_record.get("test_class_name") or canonical_class_name)
            if accepted_by_coverage and accepted_snapshot is not None:
                current_snapshot = accepted_snapshot
            accepted_round_id = round_id
            accepted_test_path = str(accepted_record.get("candidate_test_path") or "")
            accepted_workspace_dir = str(accepted_record.get("workspace_dir") or "")
            accepted_selector = str(accepted_record.get("target_test_selector") or "")
            round_result.candidate_test_path = accepted_test_path
            round_result.workspace_dir = accepted_workspace_dir
            round_result.compile_status = str(accepted_record.get("compile_status") or "")
            round_result.test_status = str(accepted_record.get("test_status") or "")
            round_result.target_exercised = True
            round_result.notes.append(f"coverup_acceptance_reason={acceptance_reason}")
            round_result.notes.append(f"coverage_gain_lines={accepted_gain.get('line_gain_count', 0)}")
            round_result.notes.append(f"coverage_gain_branches={accepted_gain.get('branch_gain_count', 0)}")
            if not accepted_by_coverage:
                round_result.notes.append("fixed_green_candidate_retained_without_coverage_gain")
            previous_feedback = repair_feedback
        else:
            previous_feedback = repair_feedback if repair_feedback else dict(record.get("feedback") or {})
            round_result.issues.append("no_accepted_coverage_gain_candidate")

        rounds.append(round_result)
        plan_traces.append(
            {
                "order": round_index,
                "segment_id": segment.segment_id,
                "focus_lines": list(segment.metadata.get("absolute_lines") or []),
                "focus_reason": str(segment.focus_reason or ""),
                "status": "coverage_accepted" if accepted_by_coverage else ("fixed_green_fallback" if accepted_record is not None else "rejected"),
                "coverage_accepted": accepted_by_coverage,
                "acceptance_reason": acceptance_reason,
                "coverage_snapshot_path": str(candidate_snapshot_path),
                "accepted_test_path": accepted_test_path if accepted_record is not None else "",
            }
        )
        completed_rounds = round_index

        if not current_snapshot.uncovered_lines and not current_snapshot.uncovered_branches:
            break

    baseline_duration = round(time.perf_counter() - coverage_loop_started, 4)
    stage_timings["baseline_tester_generation"] = {
        "stage": "baseline_tester_generation",
        "duration_seconds": baseline_duration,
        "status": "passed" if accepted_test_path else "failed",
        "completed_rounds": completed_rounds,
        "result_path": str(suite_dir / "baseline" / "baseline_result.json"),
        "loop_mode": "coverup_guided",
        "coverup_preprocess_result_path": str(preprocess_result_path),
        "covered_lines_final": list(current_snapshot.covered_lines or []),
        "uncovered_lines_final": list(current_snapshot.uncovered_lines or []),
        "uncovered_branch_count_final": len(list(current_snapshot.uncovered_branches or [])),
    }
    stage_timings["tester_strengthening"] = {
        "stage": "tester_strengthening",
        "duration_seconds": 0.0,
        "status": "skipped",
        "skip_reason": "coverup_baseline_only",
    }

    canonical_compile_passed = bool(canonical_record and str(canonical_record.get("compile_status") or "") == "passed")
    canonical_fixed_test_passed = bool(canonical_record and str(canonical_record.get("test_status") or "") == "passed")
    canonical_target_exercised = _coverup_fixed_runnable(canonical_record)

    baseline_result = BaselineGenerationResult(
        status="accepted" if accepted_test_path else "exhausted_without_valid_test",
        max_rounds=max(int(max_rounds), 1),
        completed_rounds=completed_rounds,
        accepted_round_id=accepted_round_id,
        accepted_test_path=accepted_test_path,
        accepted_workspace_dir=accepted_workspace_dir,
        accepted_test_selectors=[accepted_selector] if accepted_selector else [],
        accepted_test_selector=accepted_selector,
        accepted_test_class_name=canonical_class_name if accepted_test_path else "",
        compile_passed=canonical_compile_passed,
        fixed_test_passed=canonical_fixed_test_passed,
        target_exercised=canonical_target_exercised,
        rounds=rounds,
    )
    baseline_dir = suite_dir / "baseline"
    baseline_dir.mkdir(parents=True, exist_ok=True)
    baseline_result_path = baseline_dir / "baseline_result.json"
    write_json(baseline_result_path, baseline_result.to_dict())

    final_test_suite_path = ""
    final_copy_path = ""
    if canonical_source and canonical_record is not None:
        canonical_path = suite_dir / "canonical" / canonical_relative_path
        canonical_path.parent.mkdir(parents=True, exist_ok=True)
        canonical_path.write_text(canonical_source, encoding="utf-8")
        final_copy = suite_dir / "final_test_suite.java"
        final_copy.write_text(canonical_source, encoding="utf-8")
        final_test_suite_path = str(canonical_path)
        final_copy_path = str(final_copy)

    plan_traces_path = suite_dir / "plan_traces.json"
    write_json(
        plan_traces_path,
        {
            "schema_version": "bugforge.tester.coverup_trace.v1",
            "target_handle": tester_case.target_handle.to_dict(),
            "steps": plan_traces,
        },
    )

    final_status = "coverage_guided_completed" if final_test_suite_path else "coverage_guided_generation_failed"
    result_payload = {
        "schema_version": "bugforge.tester.single_suite_run.v1",
        "target_handle": tester_case.target_handle.to_dict(),
        "baseline_case_path": str(Path(tester_case_path)),
        "baseline_result_path": str(baseline_result_path),
        "baseline_result": baseline_result.to_dict(),
        "variant_results": [],
        "variant_outcome_summary": {
            "effective_kill_count": 0,
            "behavioral_kill_count": 0,
            "timeout_kill_count": 0,
            "infra_hang_count": 0,
            "surviving_count": 0,
            "behavioral_kill_plan_ids": [],
            "effective_kill_plan_ids": [],
            "effective_timeout_kill_plan_ids": [],
            "infra_hang_plan_ids": [],
        },
        "final_status": final_status,
        "status": final_status,
        "suite_mode": "coverup_style",
        "final_test_suite_path": final_test_suite_path,
        "final_test_suite_class_name": canonical_class_name if final_test_suite_path else "",
        "final_test_suite_sha1": "",
        "killed_plan_ids": [],
        "surviving_plan_ids": [],
        "baseline_only_mode": True,
        "real_bug_evaluation_policy": {
            "enabled_in_inner_loop": False,
            "applied_only_as_outer_experiment_evaluation": True,
        },
        "coverup_preprocess": preprocess_result.to_dict(),
        "coverup_final_coverage_snapshot": current_snapshot.to_dict(),
        "stage_timings": stage_timings,
        "plan_traces_path": str(plan_traces_path),
        "final_copy_path": final_copy_path,
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }
    result_path = suite_dir / "tester_run_result.json"
    write_json(result_path, result_payload)
    return result_payload, result_path

from __future__ import annotations

import hashlib
import json
import math
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from skill_library_v2.common import write_json

from agent.injector.phase2_types import InjectionPlanCandidate
from agent.injector.types import TargetHandle

from .baseline_runner import _load_tester_case, _parse_failure_feedback, run_tester_baseline
from .case_builder import (
    _build_local_patch_summary,
    _build_trigger_recipe,
    _case_id,
    _load_json,
    _load_shared_context_session,
    _materialize_fixed_workspace,
    build_tester_case_from_injector,
    tester_method_dir,
)
from .types import (
    MutationAnalysisResult,
    BaselineRoundResult,
    BaselineGenerationResult,
    PooledSyntheticRoundResult,
    PooledSyntheticStrengtheningResult,
    SyntheticVariantFocusItem,
    BaselineGenerationResult,
    TesterCase,
    VariantStrengtheningResult,
)
from .mutation_loop import run_mutation_guided_strengthening
from .mutation_runner import run_mutation_analysis
from .mutation_feedback import build_mutation_feedback
from .mutgen_guidance import strip_java_comments, summarize_target_method
from .mutgen_minimizer import greedy_minimize_test_suite
from .mutgen_pipeline import mutgen_measurement_unavailable_reason, run_mutgen_preprocessing
from .coverup_loop import run_coverup_guided_suite
from .variant_runner import (
    _discriminative_outcome,
    _execute_candidate,
    _infer_test_class_name,
    _is_effective_kill_status,
    _is_kill_discriminative_status,
    _relative_test_path_from_source,
    run_tester_variant_seeded,
)
from .variant_agent import TesterVariantAgent


def _mark_suite_case(tester_case, suite_mode):
    return tester_case


def _safe_fs_name(raw: str) -> str:
    return raw.replace(':', '_').replace('/', '_').replace('\\', '_')


def _resolve_single_suite_final_status(
    *,
    suite_mode: str,
    baseline_only_mode: bool,
    surviving_plan_ids: list[str] | None = None,
) -> str:
    suite_mode_normalized = str(suite_mode or '').strip().lower()
    if suite_mode_normalized == 'mutgen_style':
        return 'mutation_guided_completed'
    if suite_mode_normalized == 'coverup_style':
        return 'coverage_guided_completed' if baseline_only_mode else 'coverage_guided_with_variants'
    if baseline_only_mode:
        return 'baseline_only_completed'
    return 'completed_all_killed' if not (surviving_plan_ids or []) else 'completed_with_survivors'


def _sha1_text(text: str) -> str:
    return hashlib.sha1(text.encode('utf-8')).hexdigest()


def _baseline_result_from_payload(payload: dict[str, Any]) -> BaselineGenerationResult:
    """Rehydrate a persisted baseline result for an exploration resume."""
    rounds: list[BaselineRoundResult] = []
    for raw in list(payload.get('rounds') or []):
        if not isinstance(raw, dict):
            continue
        fields = set(BaselineRoundResult.__dataclass_fields__)
        rounds.append(BaselineRoundResult(**{key: value for key, value in raw.items() if key in fields}))
    fields = set(BaselineGenerationResult.__dataclass_fields__)
    values = {key: value for key, value in payload.items() if key in fields and key != 'rounds'}
    values['rounds'] = rounds
    return BaselineGenerationResult(**values)


def _write_suite_checkpoint(path: Path, payload: dict[str, Any]) -> None:
    """Persist a small, resume-safe marker after tester-suite boundaries."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')


def _is_tester_effective_executor_status(status: str) -> bool:
    return str(status or '').strip() == 'accepted_structural'


def _load_phase2_plan_bundles(
    phase2_result_path: str | Path,
    *,
    max_plan_bundles: int | None = None,
) -> list[dict[str, Any]]:
    phase2_result_path = Path(phase2_result_path)
    phase2_root = phase2_result_path.parent
    injector_root = phase2_root.parent
    executor_root = injector_root / 'executor'

    phase2_result = _load_json(phase2_result_path)
    selected_skills = list(phase2_result.get('selected_skills') or [])
    if max_plan_bundles is not None and int(max_plan_bundles) > 0:
        selected_skills = selected_skills[: int(max_plan_bundles)]
    phase2_artifacts = dict(phase2_result.get('artifacts') or {})
    shared_context_session_path = str(
        phase2_artifacts.get('shared_context_session')
        or phase2_artifacts.get('shared_context_session_path')
        or ''
    )

    selected_plan_by_skill_id: dict[str, str] = {}
    for selected_plan_path in sorted(phase2_root.glob('skills/*/selected_plan.json')):
        payload = _load_json(selected_plan_path)
        skill_id = str(payload.get('skill_id') or '')
        if skill_id:
            selected_plan_by_skill_id[skill_id] = str(selected_plan_path)

    execution_trace_by_selected_plan_path: dict[str, str] = {}
    for request_path in sorted(executor_root.glob('*/request.json')):
        request_payload = _load_json(request_path)
        selected_plan_path = str(request_payload.get('selected_plan_path') or '')
        execution_trace_path = request_path.parent / 'execution_trace.json'
        if selected_plan_path and execution_trace_path.exists():
            execution_trace_by_selected_plan_path[selected_plan_path] = str(execution_trace_path)

    bundles: list[dict[str, Any]] = []
    for order, skill in enumerate(selected_skills, start=1):
        skill_id = str(skill.get('skill_id') or '')
        selected_plan_path = selected_plan_by_skill_id.get(skill_id, '')
        execution_trace_path = execution_trace_by_selected_plan_path.get(selected_plan_path, '')
        if not selected_plan_path or not execution_trace_path:
            continue
        selected_plan_payload = _load_json(selected_plan_path)
        execution_trace_payload = _load_json(execution_trace_path)
        executor_final_status = str(execution_trace_payload.get('final_status') or '')
        if not _is_tester_effective_executor_status(executor_final_status):
            continue
        selected_plan_id = str(selected_plan_payload.get('selected_plan_id') or '')
        plan_payload = dict(selected_plan_payload.get('plan') or {})
        bundles.append(
            {
                'order': order,
                'skill_id': skill_id,
                'skill_name': str(skill.get('skill_name') or ''),
                'aggregated_score': skill.get('aggregated_score'),
                'selected_plan_path': selected_plan_path,
                'execution_trace_path': execution_trace_path,
                'selected_plan_id': selected_plan_id,
                'plan_id': str(plan_payload.get('plan_id') or selected_plan_id),
                'executor_final_status': executor_final_status,
                'selected_plan_payload': selected_plan_payload,
                'execution_trace_payload': execution_trace_payload,
                'shared_context_session_path': shared_context_session_path,
            }
        )
    return bundles


def _write_case(path: Path, tester_case: TesterCase) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json(path, tester_case.to_dict())
    return path


def _infer_fixed_workspace_from_phase2(phase2_result_path: str | Path) -> str:
    phase2_path = Path(phase2_result_path)
    for parent in phase2_path.parents:
        candidate = parent / 'benchmark' / 'workspaces' / 'fixed'
        if (candidate / '.defects4j.config').exists():
            return str(candidate)
    return ''


def _build_baseline_only_seed_case(
    phase2_result_path: str | Path,
    *,
    output_root: str | Path | None = None,
    fixed_workspace_dir: str | Path | None = None,
) -> TesterCase:
    phase2_payload = _load_json(phase2_result_path)
    target_handle = TargetHandle.from_payload(dict(phase2_payload.get('target_handle') or {}))
    artifacts = dict(phase2_payload.get('artifacts') or {})
    session_path_value = str(artifacts.get('shared_context_session') or artifacts.get('shared_context_session_path') or '')
    session, session_path = _load_shared_context_session(session_path_value)
    if session is None:
        raise RuntimeError(f'missing_shared_context_session:{phase2_result_path}')
    fixed_workspace = str(fixed_workspace_dir or '').strip() or _infer_fixed_workspace_from_phase2(phase2_result_path)
    empty_plan = InjectionPlanCandidate(
        plan_id='baseline_only',
        skill_id='',
        target_handle=target_handle,
        primary_unit_id='',
        supporting_unit_ids=[],
        matched_view_ids=[],
        mechanism_intent=None,
        diffs=[],
        behavior_delta=None,
        confidence=0.0,
        compiler_trace={},
    )
    return TesterCase(
        schema_version='bugforge.tester.case.v1',
        case_id=_case_id(target_handle, 'baseline_only'),
        target_handle=target_handle,
        shared_context_session_path=str(session_path),
        shared_context_session=session.to_dict(),
        selected_plan_path='',
        selected_plan=empty_plan,
        execution_trace_path='',
        execution_trace={},
        fixed_workspace_dir=fixed_workspace,
        injected_workspace_dir='',
        mechanism_summary='',
        target_method_source_no_comments='',
        target_method_summary='',
        mutgen_summary_meta={},
        coverage_guidance={},
        behavior_delta=None,
        local_patch_summary=None,
        trigger_recipe=None,
        related_tests=[item for item in session.context_items if str(item.role or '') == 'relevant_test'],
        sibling_methods=[item for item in session.context_items if str(item.role or '') == 'sibling_method'],
        cross_class_context=[item for item in session.context_items if str(item.role or '') in {'cross_class', 'cross_class_method', 'graph_neighbor', 'graph_subgoal'}],
        notes=['single_file_suite_baseline_only_mode=true'],
    )


def _clone_baseline_case(seed_case: TesterCase) -> TesterCase:
    return TesterCase(
        schema_version=seed_case.schema_version,
        case_id=seed_case.case_id,
        target_handle=seed_case.target_handle,
        shared_context_session_path=seed_case.shared_context_session_path,
        shared_context_session=seed_case.shared_context_session,
        selected_plan_path=seed_case.selected_plan_path,
        selected_plan=seed_case.selected_plan,
        execution_trace_path=seed_case.execution_trace_path,
        execution_trace=seed_case.execution_trace,
        fixed_workspace_dir=seed_case.fixed_workspace_dir,
        injected_workspace_dir=seed_case.injected_workspace_dir,
        mechanism_summary='',
        target_method_source_no_comments=seed_case.target_method_source_no_comments,
        target_method_summary=seed_case.target_method_summary,
        mutgen_summary_meta=dict(seed_case.mutgen_summary_meta or {}),
        initial_mutation_feedback=dict(seed_case.initial_mutation_feedback or {}),
        initial_mutation_result=dict(seed_case.initial_mutation_result or {}),
        coverage_guidance=dict(seed_case.coverage_guidance or {}),
        behavior_delta=None,
        local_patch_summary=None,
        trigger_recipe=None,
        related_tests=list(seed_case.related_tests),
        sibling_methods=list(seed_case.sibling_methods),
        cross_class_context=list(seed_case.cross_class_context),
        notes=list(seed_case.notes) + ['single_file_suite_baseline_mode=true'],
    )


def _build_plan_case_from_seed_context(seed_case: TesterCase, bundle: dict[str, Any]) -> TesterCase:
    selected_plan_payload = bundle['selected_plan_payload']
    execution_trace = bundle['execution_trace_payload']
    selected_plan = InjectionPlanCandidate.from_payload(dict(selected_plan_payload.get('plan') or {}))
    patch_summary = _build_local_patch_summary(execution_trace)
    trigger_recipe = _build_trigger_recipe(selected_plan, seed_case.target_handle, patch_summary)
    mechanism_summary = ''
    if selected_plan.mechanism_intent is not None:
        mechanism_summary = str(selected_plan.mechanism_intent.summary or '')
    return TesterCase(
        schema_version='bugforge.tester.case.v1',
        case_id=_case_id(seed_case.target_handle, selected_plan.plan_id),
        target_handle=seed_case.target_handle,
        shared_context_session_path=seed_case.shared_context_session_path,
        shared_context_session=seed_case.shared_context_session,
        selected_plan_path=str(bundle['selected_plan_path']),
        selected_plan=selected_plan,
        execution_trace_path=str(bundle['execution_trace_path']),
        execution_trace=execution_trace,
        fixed_workspace_dir=_materialize_fixed_workspace(selected_plan, execution_trace),
        injected_workspace_dir=str(execution_trace.get('workspace_dir') or ''),
        mechanism_summary=mechanism_summary,
        target_method_source_no_comments=seed_case.target_method_source_no_comments,
        target_method_summary=seed_case.target_method_summary,
        mutgen_summary_meta=dict(seed_case.mutgen_summary_meta or {}),
        coverage_guidance=dict(seed_case.coverage_guidance or {}),
        behavior_delta=selected_plan.behavior_delta.to_dict() if selected_plan.behavior_delta is not None else None,
        local_patch_summary=patch_summary,
        trigger_recipe=trigger_recipe,
        related_tests=list(seed_case.related_tests),
        sibling_methods=list(seed_case.sibling_methods),
        cross_class_context=list(seed_case.cross_class_context),
        notes=list(seed_case.notes) + ['single_file_suite_plan_mode=true'],
    )


def _safe_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except Exception:
        return int(default)


def _compact_variant_focus_from_case(
    *,
    bundle: dict[str, Any],
    tester_case: TesterCase,
) -> SyntheticVariantFocusItem:
    selected_plan = tester_case.selected_plan
    mechanism_family = ""
    if selected_plan.mechanism_intent is not None:
        mechanism_family = str(selected_plan.mechanism_intent.family or "")
    return SyntheticVariantFocusItem(
        plan_id=str(selected_plan.plan_id or bundle.get('plan_id') or ''),
        skill_id=str(bundle.get('skill_id') or selected_plan.skill_id or ''),
        skill_name=str(bundle.get('skill_name') or ''),
        mechanism_family=mechanism_family,
        mechanism_summary=str(tester_case.mechanism_summary or ''),
        behavior_delta=dict(tester_case.behavior_delta or {}),
        local_patch_summary=tester_case.local_patch_summary.to_dict() if tester_case.local_patch_summary else {},
        trigger_recipe=tester_case.trigger_recipe.to_dict() if tester_case.trigger_recipe else {},
        injected_workspace_dir=str(tester_case.injected_workspace_dir or ''),
        fixed_workspace_dir=str(tester_case.fixed_workspace_dir or ''),
        selected_plan_path=str(bundle.get('selected_plan_path') or ''),
        execution_trace_path=str(bundle.get('execution_trace_path') or ''),
        aggregated_score=float(bundle.get('aggregated_score') or 0.0),
    )


def _pooled_scheduler_state(
    *,
    max_rounds_upper_bound: int,
    completed_rounds: int,
    initial_variant_count: int,
    focus_items: list[SyntheticVariantFocusItem],
    recent_rounds: list[PooledSyntheticRoundResult],
    focus_cap_upper_bound: int,
    stagnation_patience: int,
) -> dict[str, Any]:
    unkilled_items = [item for item in focus_items if not bool(item.killed)]
    unkilled_count = len(unkilled_items)
    rounds_remaining = max(int(max_rounds_upper_bound) - int(completed_rounds), 1)
    focus_floor = int(math.ceil(unkilled_count / rounds_remaining)) if unkilled_count > 0 else 0
    recent_window = list(recent_rounds[-2:])
    recent_new_kills = [len(item.new_kill_plan_ids or []) for item in recent_window]
    recent_compile_fail_count = sum(
        1
        for item in recent_window
        if str(item.fixed_compile_status or '') != 'passed'
    )
    recent_history_gate_fail_count = sum(
        1
        for item in recent_window
        if item.history_gate and str(item.history_gate.get('status') or '') == 'failed'
    )
    stagnation_rounds = 0
    for item in reversed(recent_rounds):
        if item.new_kill_plan_ids:
            break
        stagnation_rounds += 1
    adjustment = 0
    scheduler_mode = 'expand'
    if recent_window and sum(recent_new_kills) <= 0:
        scheduler_mode = 'repair'
        adjustment -= 1
    if recent_compile_fail_count > 0:
        scheduler_mode = 'stabilize'
        adjustment -= 1
    if recent_history_gate_fail_count > 0:
        adjustment -= 1
    if recent_window and recent_new_kills and min(recent_new_kills) > 0 and recent_compile_fail_count == 0:
        adjustment += 1
    focus_count = max(focus_floor + adjustment, 1) if unkilled_count > 0 else 0
    focus_cap = max(1, min(int(focus_cap_upper_bound or 0) or max(unkilled_count, 1), max(unkilled_count, 1)))
    focus_count = min(focus_count, focus_cap, max(unkilled_count, 0)) if unkilled_count > 0 else 0
    stop_reason = ''
    should_stop = False
    if unkilled_count <= 0:
        should_stop = True
        stop_reason = 'all_variants_killed'
        scheduler_mode = 'stop'
    elif stagnation_rounds >= max(int(stagnation_patience), 1):
        should_stop = True
        stop_reason = 'stagnation_patience_exhausted'
        scheduler_mode = 'stop'
    elif completed_rounds >= int(max_rounds_upper_bound):
        should_stop = True
        stop_reason = 'round_budget_exhausted'
        scheduler_mode = 'stop'
    return {
        'max_rounds_upper_bound': int(max_rounds_upper_bound),
        'initial_variant_count': int(initial_variant_count),
        'completed_rounds': int(completed_rounds),
        'rounds_remaining': int(rounds_remaining),
        'unkilled_count': int(unkilled_count),
        'focus_floor': int(focus_floor),
        'focus_adjustment': int(adjustment),
        'focus_count': int(focus_count),
        'focus_cap_upper_bound': int(focus_cap_upper_bound),
        'scheduler_mode': scheduler_mode,
        'recent_new_kills': recent_new_kills,
        'recent_compile_fail_count': int(recent_compile_fail_count),
        'recent_history_gate_fail_count': int(recent_history_gate_fail_count),
        'stagnation_rounds': int(stagnation_rounds),
        'stagnation_patience': int(stagnation_patience),
        'should_stop': bool(should_stop),
        'stop_reason': stop_reason,
    }


def _pick_pooled_focus_variants(
    *,
    focus_items: list[SyntheticVariantFocusItem],
    scheduler_state: dict[str, Any],
) -> list[SyntheticVariantFocusItem]:
    unkilled_items = [item for item in focus_items if not bool(item.killed)]
    unkilled_items.sort(
        key=lambda item: (
            int(item.dormant_rounds or 0),
            0 if str(item.last_status or '') in {'', 'new'} else 1,
            0 if str(item.last_failure_signal or '') else 1,
            -float(item.aggregated_score or 0.0),
            str(item.plan_id or ''),
        )
    )
    count = max(int(scheduler_state.get('focus_count') or 0), 0)
    return list(unkilled_items[:count])


def _history_gate_artifacts_from_payload(history_gate_payload: dict[str, Any]) -> list[str]:
    artifacts: list[str] = []
    for row in list(history_gate_payload.get('results') or []):
        candidate_path = str(row.get('candidate_test_path') or '')
        if candidate_path:
            artifacts.append(candidate_path)
    return artifacts


def _pooled_round_variant_summary(
    *,
    focus: SyntheticVariantFocusItem,
    executed: Any,
) -> dict[str, Any]:
    return {
        'plan_id': str(focus.plan_id or ''),
        'skill_id': str(focus.skill_id or ''),
        'skill_name': str(focus.skill_name or ''),
        'mechanism_family': str(focus.mechanism_family or ''),
        'mechanism_summary': str(focus.mechanism_summary or ''),
        'discriminative_status': str(executed.discriminative_status or ''),
        'discriminative_outcome': _discriminative_outcome(str(executed.discriminative_status or '')),
        'effective_kill': bool(_is_effective_kill_status(str(executed.discriminative_status or ''))),
        'fixed_compile_status': str(executed.fixed_compile_status or ''),
        'fixed_test_status': str(executed.fixed_test_status or ''),
        'injected_compile_status': str(executed.injected_compile_status or ''),
        'injected_test_status': str(executed.injected_test_status or ''),
        'issues': list(executed.issues or []),
        'notes': list(executed.notes or []),
        'candidate_test_path': str(executed.candidate_test_path or ''),
        'fixed_workspace_dir': str(executed.fixed_workspace_dir or ''),
        'injected_workspace_dir': str(executed.injected_workspace_dir or ''),
    }


def _build_pooled_focus_feedback(
    *,
    round_id: str,
    focus_batch: list[SyntheticVariantFocusItem],
    variant_rows: list[dict[str, Any]],
    candidate_test_path: str,
    promoted_to_canonical: bool,
    fixed_probe: dict[str, Any] | None,
    history_gate_payload: dict[str, Any] | None,
    scheduler_state: dict[str, Any],
) -> dict[str, Any]:
    row_by_plan_id = {
        str(row.get('plan_id') or ''): dict(row)
        for row in list(variant_rows or [])
        if str(row.get('plan_id') or '')
    }
    focus_feedback: list[dict[str, Any]] = []
    for focus in list(focus_batch or []):
        row = dict(row_by_plan_id.get(str(focus.plan_id or '')) or {})
        discriminative_status = str(row.get('discriminative_status') or focus.last_discriminative_status or '')
        focus_feedback.append(
            {
                'plan_id': str(focus.plan_id or ''),
                'skill_id': str(focus.skill_id or ''),
                'skill_name': str(focus.skill_name or ''),
                'mechanism_family': str(focus.mechanism_family or ''),
                'mechanism_summary': str(focus.mechanism_summary or ''),
                'aggregated_score': float(focus.aggregated_score or 0.0),
                'dormant_rounds': int(focus.dormant_rounds or 0),
                'last_status': str(focus.last_status or ''),
                'last_discriminative_status': str(focus.last_discriminative_status or ''),
                'last_failure_signal': str(focus.last_failure_signal or ''),
                'killed_before_round': bool(focus.killed),
                'round_id': str(round_id or ''),
                'candidate_test_path': str(candidate_test_path or ''),
                'promoted_to_canonical': bool(promoted_to_canonical),
                'history_gate_status': str((history_gate_payload or {}).get('status') or ''),
                'scheduler_mode': str(scheduler_state.get('scheduler_mode') or ''),
                'discriminative_status': discriminative_status,
                'discriminative_outcome': _discriminative_outcome(discriminative_status),
                'effective_kill': bool(row.get('effective_kill')),
                'fixed_compile_status': str(row.get('fixed_compile_status') or ''),
                'fixed_test_status': str(row.get('fixed_test_status') or ''),
                'injected_compile_status': str(row.get('injected_compile_status') or ''),
                'injected_test_status': str(row.get('injected_test_status') or ''),
                'issues': list(row.get('issues') or []),
                'notes': list(row.get('notes') or []),
            }
        )
    return {
        'schema_version': 'bugforge.tester.pooled_focus_feedback.v1',
        'round_id': str(round_id or ''),
        'scheduler_mode': str(scheduler_state.get('scheduler_mode') or ''),
        'focus_count': len(focus_feedback),
        'candidate_test_path': str(candidate_test_path or ''),
        'promoted_to_canonical': bool(promoted_to_canonical),
        'fixed_probe': {
            'candidate_test_path': str((fixed_probe or {}).get('candidate_test_path') or ''),
            'fixed_compile_status': str((fixed_probe or {}).get('fixed_compile_status') or ''),
            'fixed_test_status': str((fixed_probe or {}).get('fixed_test_status') or ''),
        },
        'history_gate_status': str((history_gate_payload or {}).get('status') or ''),
        'focus_feedback': focus_feedback,
        'new_kill_plan_ids': [
            str(row.get('plan_id') or '')
            for row in list(variant_rows or [])
            if bool(row.get('effective_kill')) and str(row.get('plan_id') or '')
        ],
    }


def _execute_candidate_against_focus_batch(
    *,
    focus_batch: list[SyntheticVariantFocusItem],
    relative_test_path: str,
    test_source: str,
    variant_dir: Path,
    round_id: str,
    config_path: str | None = None,
    workspace_root: str | Path | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    variant_rows: list[dict[str, Any]] = []
    fixed_probe: dict[str, Any] | None = None
    for index, focus in enumerate(focus_batch, start=1):
        executed = _execute_candidate(
            fixed_workspace_seed=str(focus.fixed_workspace_dir or ''),
            injected_workspace_seed=str(focus.injected_workspace_dir or ''),
            relative_test_path=relative_test_path,
            test_source=test_source,
            test_selector='',
            variant_dir=variant_dir / f'{index:02d}__{_safe_fs_name(str(focus.plan_id or ""))}',
            round_id=round_id,
            config_path=config_path,
            workspace_dir_root=(
                Path(workspace_root)
                / 'pooled_variant_candidate_workspaces'
                / _safe_fs_name(str(focus.plan_id or f'focus_{index}'))
                if workspace_root
                else None
            ),
        )
        if fixed_probe is None:
            fixed_probe = {
                'candidate_test_path': str(executed.candidate_test_path or ''),
                'fixed_compile_status': str(executed.fixed_compile_status or ''),
                'fixed_test_status': str(executed.fixed_test_status or ''),
                'fixed_compile_gate': dict(executed.fixed_compile_gate or {}),
                'fixed_test_gate': dict(executed.fixed_test_gate or {}),
            }
        variant_rows.append(_pooled_round_variant_summary(focus=focus, executed=executed))
    return variant_rows, fixed_probe


def _build_pooled_variant_result_rows(
    *,
    focus_items: list[SyntheticVariantFocusItem],
    max_rounds_upper_bound: int,
    completed_rounds: int,
    final_test_path: str,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for item in focus_items:
        discriminative_status = str(item.last_discriminative_status or '')
        outcome = _discriminative_outcome(discriminative_status)
        effective_kill = bool(item.killed) and outcome in {'behavioral_kill', 'timeout_kill'}
        rows.append(
            {
                'plan_id': str(item.plan_id or ''),
                'skill_id': str(item.skill_id or ''),
                'skill_name': str(item.skill_name or ''),
                'status': 'accepted_strengthened_test' if bool(item.killed) else 'completed_with_survivor',
                'max_rounds': int(max_rounds_upper_bound),
                'completed_rounds': int(completed_rounds),
                'accepted_round_id': f"round_{int(item.kill_round):02d}" if int(item.kill_round or 0) > 0 else '',
                'accepted_test_path': str(final_test_path or '') if bool(item.killed) else '',
                'variant_killed': bool(item.killed),
                'effective_kill': bool(effective_kill),
                'infra_timeout_only': (not bool(item.killed)) and outcome == 'infra_hang',
                'accepted_discriminative_status': discriminative_status,
                'mechanism_family': str(item.mechanism_family or ''),
                'aggregated_score': float(item.aggregated_score or 0.0),
                'selected_plan_path': str(item.selected_plan_path or ''),
                'execution_trace_path': str(item.execution_trace_path or ''),
                'kill_round': int(item.kill_round or 0),
                'last_status': str(item.last_status or ''),
            }
        )
    return rows


def _run_pooled_synthetic_strengthening(
    *,
    seed_case: TesterCase,
    bundles: list[dict[str, Any]],
    suite_dir: Path,
    canonical_path: Path,
    canonical_relative_path: str,
    canonical_class_name: str,
    suite_memory_path: Path,
    suite_memory: dict[str, Any],
    baseline_loop_mode: str,
    variant_max_rounds: int,
    config_path: str | None,
    workspace_root: str | Path | None = None,
    disable_tester_memory: bool = False,
) -> tuple[PooledSyntheticStrengtheningResult, list[dict[str, Any]], Path, dict[str, Any], list[SyntheticVariantFocusItem]]:
    pooled_dir = suite_dir / 'pooled_variant'
    pooled_dir.mkdir(parents=True, exist_ok=True)
    agent = TesterVariantAgent(config_path=config_path)
    focus_items: list[SyntheticVariantFocusItem] = []
    for bundle in bundles:
        step_case = _build_plan_case_from_seed_context(seed_case, bundle)
        focus_items.append(_compact_variant_focus_from_case(bundle=bundle, tester_case=step_case))

    initial_variant_count = len(focus_items)
    focus_cap_upper_bound = max(1, initial_variant_count) if initial_variant_count > 0 else 1
    stagnation_patience = max(1, int(math.ceil(max(int(variant_max_rounds), 1) / 3)))
    history_entries: list[dict[str, Any]] = []
    round_results: list[PooledSyntheticRoundResult] = []
    plan_traces: list[dict[str, Any]] = []
    killed_plan_ids: list[str] = []
    accepted_round_count = 0
    completed_rounds = 0
    candidate_source = Path(canonical_path).read_text(encoding='utf-8')
    previous_feedback: dict[str, Any] = {}

    while True:
        round_started = time.perf_counter()
        scheduler_state = _pooled_scheduler_state(
            max_rounds_upper_bound=variant_max_rounds,
            completed_rounds=completed_rounds,
            initial_variant_count=initial_variant_count,
            focus_items=focus_items,
            recent_rounds=round_results,
            focus_cap_upper_bound=focus_cap_upper_bound,
            stagnation_patience=stagnation_patience,
        )
        if bool(scheduler_state.get('should_stop')):
            break

        completed_rounds += 1
        round_id = f'round_{completed_rounds:02d}'
        round_dir = pooled_dir / round_id
        round_dir.mkdir(parents=True, exist_ok=True)
        focus_batch = _pick_pooled_focus_variants(focus_items=focus_items, scheduler_state=scheduler_state)
        focus_payload = [item.to_dict() for item in focus_batch]
        history_regression_required = bool(history_entries)
        canonical_sha1_before = str(suite_memory.get('current_canonical_sha1') or '')

        suite_memory['current_step'] = {
            'order': int(completed_rounds),
            'plan_id': '|'.join(str(item.plan_id or '') for item in focus_batch),
            'skill_id': '',
            'skill_name': 'pooled_synthetic_mutation',
            'canonical_sha1_before': canonical_sha1_before,
            'history_regression_required': history_regression_required,
            'scheduler_mode': str(scheduler_state.get('scheduler_mode') or ''),
            'focus_plan_ids': [str(item.plan_id or '') for item in focus_batch],
        }
        _write_suite_memory(suite_memory_path, suite_memory)

        if disable_tester_memory:
            prompt_candidate_source = Path(canonical_path).read_text(encoding='utf-8')
            prompt_previous_feedback: dict[str, Any] = {}
            prompt_variant_episode_memory = {
                'mode': 'pooled_synthetic_mutation_stateless',
                'ablation_note': 'Tester-memory ablation: previous source, feedback, pooled episode memory, and suite memory are hidden.',
            }
            prompt_suite_memory = {
                'loop_mode': 'stateless',
                'ablation_note': 'Tester-memory ablation: suite-level cumulative memory is hidden.',
            }
        else:
            prompt_candidate_source = candidate_source
            prompt_previous_feedback = previous_feedback
            prompt_variant_episode_memory = {
                'mode': 'pooled_synthetic_mutation',
                'completed_rounds': completed_rounds - 1,
                'killed_plan_ids': list(killed_plan_ids),
            }
            prompt_suite_memory = suite_memory

        response, meta = agent.generate(
            seed_case,
            round_index=completed_rounds,
            generation_mode=f"pooled_{scheduler_state.get('scheduler_mode') or 'expand'}",
            candidate_source=prompt_candidate_source,
            previous_feedback=prompt_previous_feedback,
            variant_episode_memory=prompt_variant_episode_memory,
            suite_memory=prompt_suite_memory,
            locked_test_file_path=canonical_relative_path,
            locked_test_class_name=canonical_class_name,
            locked_test_selector='',
            synthetic_focus_batch=focus_payload,
            scheduler_state=scheduler_state,
        )
        write_json(round_dir / 'prompt_payload.json', meta.get('request_payload') or {})
        if meta.get('trace_payload'):
            write_json(round_dir / 'prompt_trace_payload.json', meta.get('trace_payload') or {})
        write_json(
            round_dir / 'agent_meta.json',
            {k: v for k, v in meta.items() if k not in {'request_payload', 'trace_payload'}},
        )

        round_result = PooledSyntheticRoundResult(
            round_id=round_id,
            generation_mode=f"pooled_{scheduler_state.get('scheduler_mode') or 'expand'}",
            scheduler_mode=str(scheduler_state.get('scheduler_mode') or ''),
            rounds_remaining=int(scheduler_state.get('rounds_remaining') or 0),
            focus_floor=int(scheduler_state.get('focus_floor') or 0),
            focus_adjustment=int(scheduler_state.get('focus_adjustment') or 0),
            focus_count=len(focus_batch),
            target_focus_plan_ids=[str(item.plan_id or '') for item in focus_batch],
            prompt_payload_path=str(round_dir / 'prompt_payload.json'),
        )

        if not response.should_accept or response.candidate is None:
            round_result.issues.append('agent_returned_no_candidate')
            round_result.duration_seconds = round(time.perf_counter() - round_started, 4)
            pooled_focus_feedback_payload = _build_pooled_focus_feedback(
                round_id=round_id,
                focus_batch=focus_batch,
                variant_rows=[],
                candidate_test_path='',
                promoted_to_canonical=False,
                fixed_probe=None,
                history_gate_payload=None,
                scheduler_state=scheduler_state,
            )
            round_result.focus_feedback = list(pooled_focus_feedback_payload.get('focus_feedback') or [])
            for item in focus_batch:
                item.dormant_rounds = int(item.dormant_rounds or 0) + 1
                item.last_failure_signal = 'agent_returned_no_candidate'
            round_results.append(round_result)
            step_trace = {
                'order': completed_rounds,
                'plan_id': '|'.join(round_result.target_focus_plan_ids),
                'skill_id': '',
                'skill_name': 'pooled_synthetic_mutation',
                'variant_status': 'agent_returned_no_candidate',
                'variant_killed': False,
                'effective_kill': False,
                'accepted_discriminative_status': '',
                'infra_timeout_only': False,
                'promoted_to_canonical': False,
                'history_regression_required': history_regression_required,
                'history_regression_gate_paths': [],
                'canonical_sha1_before': canonical_sha1_before,
                'canonical_sha1_after': canonical_sha1_before,
                'accepted_test_path': '',
                'duration_seconds': float(round_result.duration_seconds or 0.0),
                'focus_plan_ids': list(round_result.target_focus_plan_ids),
                'new_kill_plan_ids': [],
                'scheduler_mode': str(round_result.scheduler_mode or ''),
                'focus_count': int(round_result.focus_count or 0),
            }
            plan_traces.append(step_trace)
            suite_memory['completed_steps'].append(step_trace)
            suite_memory['current_step'] = {}
            suite_memory['last_pooled_focus_feedback'] = pooled_focus_feedback_payload
            _write_suite_memory(suite_memory_path, suite_memory)
            previous_feedback = {
                'agent_issue': 'no_candidate',
                'pooled_focus_feedback': pooled_focus_feedback_payload,
            }
            continue

        candidate_source = str(response.candidate.test_source or '')
        variant_rows, fixed_probe = _execute_candidate_against_focus_batch(
            focus_batch=focus_batch,
            relative_test_path=canonical_relative_path,
            test_source=candidate_source,
            variant_dir=round_dir / 'batch_exec',
            round_id=round_id,
            config_path=config_path,
            workspace_root=workspace_root,
        )
        round_result.variant_results = variant_rows
        round_result.candidate_test_path = str((fixed_probe or {}).get('candidate_test_path') or '')
        round_result.fixed_compile_status = str((fixed_probe or {}).get('fixed_compile_status') or 'not_run')
        round_result.fixed_test_status = str((fixed_probe or {}).get('fixed_test_status') or 'not_run')
        round_result.fixed_feedback = _parse_failure_feedback(
            dict((fixed_probe or {}).get('fixed_compile_gate') or {}),
            dict((fixed_probe or {}).get('fixed_test_gate') or {}),
        )
        variant_row_by_plan_id = {
            str(row.get('plan_id') or ''): dict(row)
            for row in variant_rows
            if str(row.get('plan_id') or '')
        }
        executed_plan_id_set = set(variant_row_by_plan_id.keys())
        for item in focus_items:
            plan_id = str(item.plan_id or '')
            if plan_id not in executed_plan_id_set:
                continue
            row = dict(variant_row_by_plan_id.get(plan_id) or {})
            discriminative_status = str(row.get('discriminative_status') or '')
            item.last_discriminative_status = discriminative_status
            item.last_status = discriminative_status or item.last_status
            item.last_failure_signal = '' if bool(row.get('effective_kill')) else discriminative_status
        round_result.new_kill_plan_ids = [
            str(row.get('plan_id') or '')
            for row in variant_rows
            if bool(row.get('effective_kill')) and str(row.get('plan_id') or '') not in set(killed_plan_ids)
        ]
        new_kill_plan_id_set = set(round_result.new_kill_plan_ids)

        promoted = False
        history_gate_payload: dict[str, Any] = {}
        if round_result.new_kill_plan_ids and round_result.candidate_test_path:
            gate_ok = True
            if history_entries:
                gate_fn = _build_history_regression_gate(
                    history_entries=history_entries,
                    relative_test_path=canonical_relative_path,
                    workspace_root=workspace_root,
                )
                gate_ok, history_gate_payload = gate_fn(
                    candidate_source,
                    round_id,
                    round_dir / 'history_regression_gate.json',
                )
                round_result.history_gate = history_gate_payload
            if gate_ok and str(round_result.fixed_compile_status) == 'passed' and str(round_result.fixed_test_status) == 'passed':
                canonical_path = _materialize_canonical_source(suite_dir, canonical_relative_path, candidate_source)
                promoted = True
                accepted_round_count += 1
                for item in focus_items:
                    plan_id = str(item.plan_id or '')
                    if plan_id in new_kill_plan_id_set:
                        item.killed = True
                        item.kill_round = completed_rounds
                        item.last_status = 'killed'
                        item.last_failure_signal = ''
                        item.dormant_rounds = 0
                        if plan_id not in killed_plan_ids:
                            killed_plan_ids.append(plan_id)
                            history_entries.append(
                                {
                                    'order': len(history_entries) + 1,
                                    'plan_id': plan_id,
                                    'skill_id': str(item.skill_id or ''),
                                    'skill_name': str(item.skill_name or ''),
                                    'fixed_workspace_dir': str(item.fixed_workspace_dir or ''),
                                    'injected_workspace_dir': str(item.injected_workspace_dir or ''),
                                    'tester_case_path': '',
                                    'variant_result_path': str(round_dir / 'round_result.json'),
                                    'accepted_round_id': round_id,
                                    'accepted_test_path': str(round_result.candidate_test_path or ''),
                                }
                            )
                    elif plan_id in executed_plan_id_set:
                        item.dormant_rounds = int(item.dormant_rounds or 0) + 1
            else:
                for item in focus_items:
                    if str(item.plan_id or '') in executed_plan_id_set:
                        item.dormant_rounds = int(item.dormant_rounds or 0) + 1
        else:
            for item in focus_items:
                if str(item.plan_id or '') in executed_plan_id_set:
                    item.dormant_rounds = int(item.dormant_rounds or 0) + 1

        pooled_focus_feedback_payload = _build_pooled_focus_feedback(
            round_id=round_id,
            focus_batch=focus_batch,
            variant_rows=variant_rows,
            candidate_test_path=str(round_result.candidate_test_path or ''),
            promoted_to_canonical=promoted,
            fixed_probe=fixed_probe,
            history_gate_payload=history_gate_payload,
            scheduler_state=scheduler_state,
        )
        round_result.focus_feedback = list(pooled_focus_feedback_payload.get('focus_feedback') or [])
        round_result.promoted_to_canonical = promoted
        round_result.cumulative_killed_plan_ids = list(killed_plan_ids)
        round_result.surviving_plan_ids_after_round = [
            str(item.plan_id or '')
            for item in focus_items
            if not bool(item.killed)
        ]
        round_result.duration_seconds = round(time.perf_counter() - round_started, 4)
        write_json(round_dir / 'round_result.json', round_result.to_dict())
        round_results.append(round_result)
        step_trace = {
            'order': completed_rounds,
            'plan_id': '|'.join(round_result.target_focus_plan_ids),
            'skill_id': '',
            'skill_name': 'pooled_synthetic_mutation',
            'variant_status': (
                'accepted_strengthened_test'
                if promoted
                else ('rejected_by_history_gate' if round_result.new_kill_plan_ids and history_gate_payload else 'no_effective_kill_in_round')
            ),
            'variant_killed': bool(round_result.new_kill_plan_ids),
            'effective_kill': bool(round_result.new_kill_plan_ids),
            'accepted_discriminative_status': (
                ','.join(
                    sorted(
                        {
                            str((variant_row_by_plan_id.get(plan_id) or {}).get('discriminative_status') or '')
                            for plan_id in round_result.new_kill_plan_ids
                            if str((variant_row_by_plan_id.get(plan_id) or {}).get('discriminative_status') or '')
                        }
                    )
                )
                if round_result.new_kill_plan_ids
                else ''
            ),
            'infra_timeout_only': False,
            'promoted_to_canonical': promoted,
            'history_regression_required': history_regression_required,
            'history_regression_gate_paths': [str(round_dir / 'history_regression_gate.json')] if history_gate_payload else [],
            'canonical_sha1_before': canonical_sha1_before,
            'canonical_sha1_after': _sha1_text(Path(canonical_path).read_text(encoding='utf-8')),
            'accepted_test_path': str(round_result.candidate_test_path or ''),
            'duration_seconds': float(round_result.duration_seconds or 0.0),
            'focus_plan_ids': list(round_result.target_focus_plan_ids),
            'new_kill_plan_ids': list(round_result.new_kill_plan_ids),
            'scheduler_mode': str(round_result.scheduler_mode or ''),
            'focus_count': int(round_result.focus_count or 0),
        }
        plan_traces.append(step_trace)
        suite_memory['canonical_path'] = str(canonical_path)
        suite_memory['current_canonical_sha1'] = _sha1_text(Path(canonical_path).read_text(encoding='utf-8'))
        suite_memory['killed_plan_ids'] = list(killed_plan_ids)
        suite_memory['surviving_plan_ids'] = list(round_result.surviving_plan_ids_after_round)
        suite_memory['history_regression_count'] = len(history_entries)
        suite_memory['last_pooled_focus_feedback'] = pooled_focus_feedback_payload
        suite_memory['completed_steps'].append(
            dict(
                step_trace,
                accepted_round_id=round_id if promoted else '',
            )
        )
        suite_memory['current_step'] = {}
        _write_suite_memory(suite_memory_path, suite_memory)
        previous_feedback = {
            'scheduler_state': scheduler_state,
            'round_result': round_result.to_dict(),
            'fixed_feedback': round_result.fixed_feedback,
            'variant_results': variant_rows,
            'history_regression_gate': history_gate_payload,
            'pooled_focus_feedback': pooled_focus_feedback_payload,
        }

    for item in focus_items:
        if not item.killed:
            item.last_status = item.last_status or 'surviving'

    behavioral_kill_plan_ids: list[str] = []
    timeout_kill_plan_ids: list[str] = []
    infra_hang_plan_ids: list[str] = []
    for item in focus_items:
        plan_id = str(item.plan_id or '')
        outcome = _discriminative_outcome(str(item.last_discriminative_status or ''))
        if bool(item.killed) and outcome == 'behavioral_kill' and plan_id:
            behavioral_kill_plan_ids.append(plan_id)
        elif bool(item.killed) and outcome == 'timeout_kill' and plan_id:
            timeout_kill_plan_ids.append(plan_id)
        elif (not bool(item.killed)) and outcome == 'infra_hang' and plan_id:
            infra_hang_plan_ids.append(plan_id)
    surviving_plan_ids = [str(item.plan_id or '') for item in focus_items if not bool(item.killed)]
    result = PooledSyntheticStrengtheningResult(
        status='completed_all_killed' if not surviving_plan_ids else 'completed_with_survivors',
        max_rounds_upper_bound=int(variant_max_rounds),
        completed_rounds=int(completed_rounds),
        accepted_round_count=int(accepted_round_count),
        final_test_path=str(canonical_path),
        final_test_class_name=str(canonical_class_name or ''),
        initial_variant_count=int(initial_variant_count),
        killed_plan_ids=list(killed_plan_ids),
        surviving_plan_ids=surviving_plan_ids,
        effective_kill_plan_ids=list(behavioral_kill_plan_ids) + list(timeout_kill_plan_ids),
        timeout_kill_plan_ids=timeout_kill_plan_ids,
        behavioral_kill_plan_ids=behavioral_kill_plan_ids,
        infra_hang_plan_ids=infra_hang_plan_ids,
        rounds=round_results,
        notes=['variant_loop_mode=pooled_synthetic_mutation'],
    )
    return result, plan_traces, canonical_path, suite_memory, focus_items


def _materialize_canonical_source(suite_dir: Path, relative_test_path: str, source_text: str) -> Path:
    canonical_path = suite_dir / 'canonical' / relative_test_path
    canonical_path.parent.mkdir(parents=True, exist_ok=True)
    canonical_path.write_text(source_text, encoding='utf-8')
    (suite_dir / 'final_test_suite.java').write_text(source_text, encoding='utf-8')
    write_json(
        suite_dir / 'final_test_suite_manifest.json',
        {
            'relative_test_path': relative_test_path,
            'canonical_test_path': str(canonical_path),
            'final_copy_path': str(suite_dir / 'final_test_suite.java'),
        },
    )
    return canonical_path


def _write_mutgen_single_suite_result(
    *,
    suite_dir: Path,
    seed_case: TesterCase,
    suite_mode_normalized: str,
    baseline_case_path: Path,
    baseline_result_path: Path,
    baseline_result: Any,
    mutation_guidance: dict[str, Any],
    mutgen_preprocess_payload: dict[str, Any],
    stage_timings: dict[str, Any],
    mutation_result_path: str | Path,
    oracle_minimization_payload: dict[str, Any],
    canonical_path: Path,
    canonical_class_name: str,
    suite_source: str,
    result_commit_stage: str,
    last_exact_confirmed_test_suite_path: Path,
    last_exact_confirmed_source: str,
    baseline_fallback_mode: bool = False,
    mutation_measurement_fallback: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], Path]:
    plan_traces_path = suite_dir / 'plan_traces.json'
    write_json(
        plan_traces_path,
        {
            'schema_version': 'bugforge.tester.single_suite_trace.v1',
            'target_handle': seed_case.target_handle.to_dict(),
            'history_regression_policy': {
                'enabled': False,
                'acceptance_rule': 'mutation-guided baseline only',
            },
            'mutation_guided_result_path': str(mutation_result_path),
            'oracle_minimization': oracle_minimization_payload,
            'result_commit_stage': str(result_commit_stage or ''),
            'steps': [],
        },
    )
    mutgen_final_status = _resolve_single_suite_final_status(
        suite_mode=suite_mode_normalized,
        baseline_only_mode=True,
        surviving_plan_ids=[],
    )
    result_payload = {
        'schema_version': 'bugforge.tester.single_suite_run.v1',
        'target_handle': seed_case.target_handle.to_dict(),
        'baseline_case_path': str(baseline_case_path),
        'baseline_result_path': str(baseline_result_path),
        'baseline_result': baseline_result.to_dict(),
        'effective_variant_count': 0,
        'effective_synthetic_bug_count': 0,
        'effective_surviving_count': 0,
        'effective_surviving_plan_ids': [],
        'effective_kill_count': 0,
        'effective_kill_plan_ids': [],
        'variant_results': [],
        'variant_outcome_summary': {
            'effective_kill_count': 0,
            'behavioral_kill_count': 0,
            'timeout_kill_count': 0,
            'infra_hang_count': 0,
            'surviving_count': 0,
            'effective_surviving_count': 0,
            'behavioral_kill_plan_ids': [],
            'effective_kill_plan_ids': [],
            'effective_timeout_kill_plan_ids': [],
            'infra_hang_plan_ids': [],
            'effective_surviving_plan_ids': [],
        },
        'final_status': mutgen_final_status,
        'status': mutgen_final_status,
        'suite_mode': suite_mode_normalized,
        'final_test_suite_path': str(canonical_path),
        'final_test_suite_class_name': canonical_class_name,
        'final_test_suite_sha1': _sha1_text(suite_source),
        'last_exact_confirmed_test_suite_path': str(last_exact_confirmed_test_suite_path),
        'last_exact_confirmed_test_suite_sha1': _sha1_text(last_exact_confirmed_source),
        'mutation_guided_result_path': str(mutation_result_path),
        'result_commit_stage': str(result_commit_stage or ''),
        'killed_plan_ids': [],
        'surviving_plan_ids': [],
        'plan_traces_path': str(plan_traces_path),
        'baseline_fallback_mode': bool(baseline_fallback_mode),
        'baseline_only_mode': True,
        'real_bug_evaluation_policy': {
            'enabled_in_inner_loop': False,
            'applied_only_as_outer_experiment_evaluation': True,
        },
        'mutation_guidance': mutation_guidance,
        'oracle_minimization': oracle_minimization_payload,
        'mutgen_preprocess': mutgen_preprocess_payload,
        'final_copy_path': str(suite_dir / 'final_test_suite.java'),
        'stage_timings': stage_timings,
        'generated_at': datetime.now(timezone.utc).isoformat(),
    }
    if mutation_measurement_fallback is not None:
        result_payload['mutation_measurement_fallback'] = dict(mutation_measurement_fallback)
    result_path = suite_dir / 'tester_run_result.json'
    write_json(result_path, result_payload)
    return result_payload, result_path


def _finalize_mutgen_baseline_after_measurement_failure(
    *,
    suite_dir: Path,
    seed_case: TesterCase,
    baseline_case_path: Path,
    baseline_result_path: Path,
    baseline_result: Any,
    mutgen_preprocess_payload: dict[str, Any],
    stage_timings: dict[str, Any],
    trigger: str,
    trigger_result_path: str | Path,
    failure_result: dict[str, Any],
    failure_reason: str,
    mutation_attempted: bool,
    mutation_duration_seconds: float = 0.0,
) -> tuple[dict[str, Any], Path]:
    baseline_source_path = Path(str(baseline_result.accepted_test_path))
    baseline_source = baseline_source_path.read_text(encoding='utf-8')
    relative_test_path = _relative_test_path_from_source(str(baseline_source_path))
    class_name = _infer_test_class_name(baseline_source)
    canonical_path = _materialize_canonical_source(suite_dir, relative_test_path, baseline_source)
    mutation_dir = suite_dir / 'mutation'
    mutation_dir.mkdir(parents=True, exist_ok=True)
    guided_result_path = mutation_dir / 'mutation_guided_result.json'
    unavailable_notes = [
        'mutation_score_unavailable',
        f'measurement_failure:{failure_reason}',
        f'measurement_failure_trigger:{trigger}',
    ]
    guided_result = {
        'schema_version': 'bugforge.tester.mutation_guided_result.v1',
        'status': 'measurement_unavailable_baseline_fallback',
        'mutation_score_available': False,
        'initial_mutation_score': None,
        'best_mutation_score': None,
        'final_mutation_score': None,
        'mutation_score_improvement': None,
        'final_test_path': str(canonical_path),
        'final_test_selector': str(getattr(baseline_result, 'accepted_test_selector', '') or ''),
        'measurement_failure_trigger': trigger,
        'measurement_failure_reason': failure_reason,
        'measurement_failure_result_path': str(trigger_result_path or ''),
        'mutation_attempted': bool(mutation_attempted),
        'rounds': [],
        'notes': unavailable_notes,
    }
    write_json(guided_result_path, guided_result)
    stage_timings['mutation_guided_strengthening'] = {
        'stage': 'mutation_guided_strengthening',
        'duration_seconds': round(float(mutation_duration_seconds or 0.0), 4),
        'status': 'baseline_fallback_measurement_unavailable' if mutation_attempted else 'skipped_measurement_unavailable',
        'skip_reason': 'mutation_score_measurement_unavailable',
        'rounds': 0,
        'result_path': str(guided_result_path),
        'measurement_failure_result_path': str(trigger_result_path or ''),
        'mutation_score_available': False,
        'notes': unavailable_notes,
    }
    stage_timings['oracle_minimization'] = {
        'stage': 'oracle_minimization',
        'duration_seconds': 0.0,
        'status': 'skipped',
        'granularity': 'ast_aware',
        'skip_reason': 'mutation_score_measurement_unavailable',
    }
    stage_timings['tester_strengthening'] = {
        'stage': 'tester_strengthening',
        'duration_seconds': 0.0,
        'status': 'skipped',
        'plan_count': 0,
        'steps': [],
        'skip_reason': 'mutgen_baseline_final_after_measurement_failure',
    }
    mutation_guidance = {
        'enabled': False,
        'status': 'measurement_unavailable_baseline_fallback',
        'optimization_scope': 'mutation_only_internal',
        'mutation_score_available': False,
        'initial_mutation_score': None,
        'best_mutation_score': None,
        'final_mutation_score': None,
        'mutation_score_improvement': None,
        'final_test_path': str(canonical_path),
        'result_path': str(guided_result_path),
        'measurement_failure_trigger': trigger,
        'measurement_failure_reason': failure_reason,
        'measurement_failure_result_path': str(trigger_result_path or ''),
        'notes': unavailable_notes,
    }
    measurement_fallback = {
        'applied': True,
        'reason': failure_reason,
        'trigger': trigger,
        'trigger_result_path': str(trigger_result_path or ''),
        'mutation_attempted': bool(mutation_attempted),
        'final_test_source': 'accepted_baseline',
        'mutation_score_available': False,
        'failure_result': dict(failure_result or {}),
    }
    return _write_mutgen_single_suite_result(
        suite_dir=suite_dir,
        seed_case=seed_case,
        suite_mode_normalized='mutgen_style',
        baseline_case_path=baseline_case_path,
        baseline_result_path=baseline_result_path,
        baseline_result=baseline_result,
        mutation_guidance=mutation_guidance,
        mutgen_preprocess_payload=mutgen_preprocess_payload,
        stage_timings=stage_timings,
        mutation_result_path=guided_result_path,
        oracle_minimization_payload={
            'enabled': False,
            'status': 'skipped',
            'reason': 'mutation_score_measurement_unavailable',
        },
        canonical_path=canonical_path,
        canonical_class_name=class_name,
        suite_source=baseline_source,
        result_commit_stage='baseline_fallback_mutation_measurement_unavailable',
        last_exact_confirmed_test_suite_path=canonical_path,
        last_exact_confirmed_source=baseline_source,
        baseline_fallback_mode=True,
        mutation_measurement_fallback=measurement_fallback,
    )


def _attach_target_method_summary(
    tester_case: TesterCase,
    *,
    suite_dir: Path,
    config_path: str | None = None,
    summary_mode: str = 'default',
    consumer_method: str = 'generic',
) -> TesterCase:
    summary_cache_dir = suite_dir / 'target_method_summary'
    legacy_cache_dir = suite_dir / 'mutgen_summary'
    if not (summary_cache_dir / 'target_method_summary.json').exists() and (
        legacy_cache_dir / 'target_method_summary.json'
    ).exists():
        summary_cache_dir = legacy_cache_dir
    summary_payload, _summary_path = summarize_target_method(
        tester_case,
        cache_dir=summary_cache_dir,
        config_path=config_path,
        consumer_method=consumer_method,
    )
    tester_case.target_method_source_no_comments = str(
        summary_payload.get('source_without_comments') or strip_java_comments(tester_case.target_handle.method_source)
    )
    summary_mode_normalized = str(summary_mode or 'default').strip().lower()
    if summary_mode_normalized == 'paper_strict_summary':
        tester_case.target_method_summary = str(
            summary_payload.get('paper_strict_summary')
            or summary_payload.get('summary')
            or ''
        )
    else:
        tester_case.target_method_summary = str(summary_payload.get('summary') or '')
    tester_case.mutgen_summary_meta = dict(summary_payload.get('agent_meta') or {})
    tester_case.mutgen_summary_meta['summary_mode'] = summary_mode_normalized
    tester_case.mutgen_summary_meta['paper_strict_summary'] = str(summary_payload.get('paper_strict_summary') or '')
    tester_case.mutgen_summary_meta['consumer_method'] = str(consumer_method or 'generic')
    tester_case.notes = list(tester_case.notes) + [
        f'target_method_semantic_summary=llm:{str(consumer_method or "generic")}',
    ]
    return tester_case


def _attach_chatunitest_input(tester_case: TesterCase) -> TesterCase:
    """Prepare static focal-class context without related test examples."""
    tester_case.target_method_source_no_comments = str(
        strip_java_comments(tester_case.target_handle.method_source) or ''
    )
    tester_case.target_method_summary = ''
    tester_case.related_tests = []
    tester_case.mutgen_summary_meta = {}
    tester_case.notes = list(tester_case.notes) + [
        'chatunitest_context_source=static_ast_dependency_recall',
        'chatunitest_related_tests=excluded',
        'chatunitest_auxiliary_summary=disabled',
    ]
    return tester_case


def _attach_direct_llm_input(tester_case: TesterCase) -> TesterCase:
    """Keep Direct LLM source-driven without an auxiliary summary call."""
    tester_case.target_method_source_no_comments = str(
        strip_java_comments(tester_case.target_handle.method_source) or ''
    )
    tester_case.target_method_summary = ''
    tester_case.mutgen_summary_meta = {}
    tester_case.notes = list(tester_case.notes) + [
        'direct_llm_auxiliary_summary=disabled',
    ]
    return tester_case


def _attach_source_only_summary(
    tester_case: TesterCase,
    *,
    summary_mode: str = 'default',
) -> TesterCase:
    summary_mode_normalized = str(summary_mode or 'default').strip().lower()
    stripped_source = strip_java_comments(tester_case.target_handle.method_source)
    tester_case.target_method_source_no_comments = str(stripped_source or '')
    tester_case.target_method_summary = ''
    tester_case.mutgen_summary_meta = {
        'provider': 'deterministic_local',
        'generation_mode': 'source_only_no_llm',
        'summary_mode': summary_mode_normalized,
        'paper_strict_summary': '',
        'skipped_reason': 'coverup_style_does_not_require_target_method_summary',
    }
    return tester_case


def _variant_result_outcome(result: dict[str, Any]) -> str:
    status = str(result.get('status') or '')
    discriminative_status = str(result.get('accepted_discriminative_status') or '')
    effective_kill = bool(result.get('effective_kill'))
    infra_timeout_only = bool(result.get('infra_timeout_only'))
    if infra_timeout_only:
        return 'infra_hang'
    if effective_kill:
        if discriminative_status == 'candidate_kills_variant':
            return 'behavioral_kill'
        if discriminative_status in {'injected_test_timeout_kill', 'injected_test_timeout'}:
            return 'timeout_kill'
    if status == 'accepted_strengthened_test' and bool(result.get('variant_killed')):
        return 'accepted_non_effective_kill'
    return 'surviving'


def _write_suite_memory(path: Path, suite_memory: dict[str, Any]) -> None:
    suite_memory['updated_at'] = datetime.now(timezone.utc).isoformat()
    write_json(path, suite_memory)


def _restore_completed_plan_traces(
    *,
    suite_dir: Path,
    suite_memory: dict[str, Any],
    trace_payload: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    """Restore legacy completed steps when an interrupted run predates traces.

    Older parameter-exploration runs persisted ``suite_memory.json`` and each
    plan's case/result files but did not write ``plan_traces.json`` after every
    plan.  A later checkpoint resume must recover the tester-case path from
    those deterministic per-plan artifacts; otherwise history regression
    checks receive empty workspace seeds and incorrectly fail.
    """
    traces = [
        dict(item)
        for item in list((trace_payload or {}).get('steps') or [])
        if isinstance(item, dict)
    ]
    traces_by_plan = {
        str(item.get('plan_id') or ''): item
        for item in traces
        if str(item.get('plan_id') or '')
    }
    for completed in list(suite_memory.get('completed_steps') or []):
        if not isinstance(completed, dict):
            continue
        plan_id = str(completed.get('plan_id') or '')
        if not plan_id:
            continue
        order = int(completed.get('order') or 0)
        slug = f"{order:02d}__{_safe_fs_name(plan_id)}"
        case_path = suite_dir / 'cases' / f'{slug}.json'
        result_path = suite_dir / 'plan_steps' / slug / 'variant_result.json'
        if not case_path.is_file() or not result_path.is_file():
            continue
        try:
            result = _load_json(result_path)
        except Exception:
            continue
        if not isinstance(result, dict):
            continue
        trace = dict(traces_by_plan.get(plan_id) or {})
        trace.update(
            {
                'order': order,
                'plan_id': plan_id,
                'skill_id': str(completed.get('skill_id') or trace.get('skill_id') or ''),
                'skill_name': str(completed.get('skill_name') or trace.get('skill_name') or ''),
                'tester_case_path': str(case_path),
                'variant_result_path': str(result_path),
                'variant_status': str(
                    completed.get('variant_status')
                    or trace.get('variant_status')
                    or result.get('status')
                    or ''
                ),
                'variant_killed': bool(
                    completed.get('variant_killed', result.get('variant_killed', False))
                ),
                'effective_kill': bool(
                    completed.get('effective_kill', result.get('effective_kill', False))
                ),
                'accepted_discriminative_status': str(
                    completed.get('accepted_discriminative_status')
                    or trace.get('accepted_discriminative_status')
                    or result.get('accepted_discriminative_status')
                    or ''
                ),
                'infra_timeout_only': bool(
                    completed.get('infra_timeout_only', result.get('infra_timeout_only', False))
                ),
                'promoted_to_canonical': bool(completed.get('promoted_to_canonical', False)),
                'history_regression_required': bool(
                    completed.get('history_regression_required', False)
                ),
                'history_regression_gate_paths': list(
                    completed.get('history_regression_gate_paths')
                    or trace.get('history_regression_gate_paths')
                    or []
                ),
                'canonical_sha1_before': str(completed.get('canonical_sha1_before') or ''),
                'canonical_sha1_after': str(completed.get('canonical_sha1_after') or ''),
                'accepted_test_path': str(
                    completed.get('accepted_test_path')
                    or result.get('accepted_test_path')
                    or ''
                ),
                'accepted_round_id': str(
                    completed.get('accepted_round_id')
                    or result.get('accepted_round_id')
                    or ''
                ),
            }
        )
        if plan_id in traces_by_plan:
            traces[traces.index(traces_by_plan[plan_id])] = trace
        else:
            traces.append(trace)
        traces_by_plan[plan_id] = trace
    return sorted(traces, key=lambda item: (int(item.get('order') or 0), str(item.get('plan_id') or '')))


def _new_suite_memory(
    *,
    target_handle: TargetHandle,
    loop_mode: str,
    canonical_relative_path: str,
    canonical_class_name: str,
    canonical_path: Path,
    canonical_source: str,
    baseline_result_path: Path,
    baseline_result: Any,
) -> dict[str, Any]:
    return {
        'schema_version': 'bugforge.tester.suite_memory.v1',
        'target_handle': target_handle.to_dict(),
        'loop_mode': str(loop_mode or 'episode_repair'),
        'canonical_relative_path': canonical_relative_path,
        'canonical_class_name': canonical_class_name,
        'canonical_path': str(canonical_path),
        'current_canonical_sha1': _sha1_text(canonical_source),
        'baseline': {
            'result_path': str(baseline_result_path),
            'status': str(getattr(baseline_result, 'status', '') or ''),
            'accepted_round_id': str(getattr(baseline_result, 'accepted_round_id', '') or ''),
            'accepted_test_path': str(getattr(baseline_result, 'accepted_test_path', '') or ''),
        },
        'killed_plan_ids': [],
        'surviving_plan_ids': [],
        'history_regression_count': 0,
        'completed_steps': [],
        'current_step': {},
        'created_at': datetime.now(timezone.utc).isoformat(),
    }


def _fallback_relative_test_path(target_handle: TargetHandle) -> str:
    class_name = str(target_handle.class_name or '')
    package_name, _, simple_name = class_name.rpartition('.')
    package_path = package_name.replace('.', '/') if package_name else ''
    test_class_name = 'BugForge' + (simple_name or 'Target') + 'BaselineFallbackTest'
    if package_path:
        return 'src/test/java/' + package_path + '/' + test_class_name + '.java'
    return 'src/test/java/' + test_class_name + '.java'


def _fallback_test_source(target_handle: TargetHandle) -> str:
    class_name = str(target_handle.class_name or '')
    package_name, _, simple_name = class_name.rpartition('.')
    test_class_name = 'BugForge' + (simple_name or 'Target') + 'BaselineFallbackTest'
    package_decl = f'package {package_name};\n\n' if package_name else ''
    return (
        package_decl
        + 'import org.junit.Test;\n\n'
        + f'public class {test_class_name} {{\n'
        + '    @Test\n'
        + '    public void testGeneratedBaselineFallback() throws Exception {\n'
        + '    }\n'
        + '}\n'
    )


def _build_history_regression_gate(
    *,
    history_entries: list[dict[str, Any]],
    relative_test_path: str,
    workspace_root: str | Path | None = None,
):
    def _gate(test_source: str, round_id: str, artifact_path: Path) -> tuple[bool, dict[str, Any]]:
        artifact_path.parent.mkdir(parents=True, exist_ok=True)
        gate_dir = artifact_path.parent / f'{artifact_path.stem}_workspaces'
        gate_scope = artifact_path.parent.name
        if gate_scope.startswith('round_'):
            gate_scope = artifact_path.parent.parent.name
        transient_gate_dir = (
            Path(workspace_root)
            / 'history_regression_gate_workspaces'
            / _safe_fs_name(gate_scope)
            if workspace_root
            else None
        )
        results: list[dict[str, Any]] = []
        failed_history: list[dict[str, Any]] = []

        for index, entry in enumerate(history_entries, start=1):
            plan_id = str(entry.get('plan_id') or '')
            safe_plan_id = _safe_fs_name(plan_id or f'plan_{index}')
            result = _execute_candidate(
                fixed_workspace_seed=str(entry.get('fixed_workspace_dir') or ''),
                injected_workspace_seed=str(entry.get('injected_workspace_dir') or ''),
                relative_test_path=relative_test_path,
                test_source=test_source,
                test_selector='',
                variant_dir=gate_dir / f'{index:02d}__{safe_plan_id}',
                round_id=round_id,
                workspace_dir_root=(
                    transient_gate_dir / f'{index:02d}__{safe_plan_id}'
                    if transient_gate_dir is not None
                    else None
                ),
            )
            payload = {
                'order': index,
                'plan_id': plan_id,
                'skill_id': str(entry.get('skill_id') or ''),
                'skill_name': str(entry.get('skill_name') or ''),
                'discriminative_status': result.discriminative_status,
                'fixed_compile_status': result.fixed_compile_status,
                'fixed_test_status': result.fixed_test_status,
                'injected_compile_status': result.injected_compile_status,
                'injected_test_status': result.injected_test_status,
                'candidate_test_path': result.candidate_test_path,
                'fixed_workspace_dir': result.fixed_workspace_dir,
                'injected_workspace_dir': result.injected_workspace_dir,
            }
            results.append(payload)
            if not _is_kill_discriminative_status(result.discriminative_status):
                failed_history.append(payload)

        gate_payload = {
            'schema_version': 'bugforge.tester.history_regression_gate.v1',
            'round_id': round_id,
            'status': 'passed' if not failed_history else 'failed',
            'checked_history_count': len(history_entries),
            'failed_history_count': len(failed_history),
            'failed_history_plan_ids': [str(item.get('plan_id') or '') for item in failed_history],
            'results': results,
        }
        write_json(artifact_path, gate_payload)
        return not failed_history, gate_payload

    return _gate


def _baseline_round_number(round_id: str) -> int:
    try:
        return int(str(round_id or '').rsplit('_', 1)[-1])
    except Exception:
        return 0


def _load_reused_baseline_result(
    source_path: str | Path,
    *,
    max_rounds: int,
) -> BaselineGenerationResult:
    """Read an exploration baseline and retain the requested upper-bound prefix."""
    payload = _load_json(source_path)
    cap = max(int(max_rounds), 1)
    rounds = list(payload.get('rounds') or [])
    prefix = rounds[:cap]
    source_status = str(payload.get('status') or '')
    source_accepted_round = _baseline_round_number(str(payload.get('accepted_round_id') or ''))
    accepted_in_prefix = (
        source_status == 'accepted'
        and bool(payload.get('accepted_test_path'))
        and source_accepted_round > 0
        and source_accepted_round <= cap
    )
    return BaselineGenerationResult(
        status='accepted' if accepted_in_prefix else 'exhausted_without_valid_test',
        max_rounds=cap,
        completed_rounds=len(prefix),
        accepted_round_id=str(payload.get('accepted_round_id') or '') if accepted_in_prefix else '',
        accepted_test_path=str(payload.get('accepted_test_path') or '') if accepted_in_prefix else '',
        accepted_workspace_dir=str(payload.get('accepted_workspace_dir') or '') if accepted_in_prefix else '',
        accepted_test_selectors=list(payload.get('accepted_test_selectors') or []) if accepted_in_prefix else [],
        accepted_test_selector=str(payload.get('accepted_test_selector') or '') if accepted_in_prefix else '',
        accepted_test_class_name=str(payload.get('accepted_test_class_name') or '') if accepted_in_prefix else '',
        compile_passed=bool(payload.get('compile_passed')) if accepted_in_prefix else False,
        fixed_test_passed=bool(payload.get('fixed_test_passed')) if accepted_in_prefix else False,
        target_exercised=any(bool(item.get('target_exercised')) for item in prefix if isinstance(item, dict)),
        rounds=prefix,
    )


def run_tester_suite(
    *,
    phase2_result_path: str | Path,
    fixed_workspace_dir: str | Path | None = None,
    output_root: str | Path | None = None,
    workspace_root: str | Path | None = None,
    baseline_max_rounds: int = 5,
    baseline_loop_mode: str = 'episode_repair',
    variant_max_rounds: int = 5,
    mutation_max_rounds: int = 4,
    mutation_plateau_patience: int = 1,
    mutation_topk_live: int = 8,
    mutation_reuse_mode: str = 'fresh',
    config_path: str | None = None,
    same_class_limit: int = 2,
    related_test_limit: int = 4,
    graph_limit: int = 4,
    retrieval_mode: str = 'agent_iterative',
    max_recall_rounds: int = 3,
    max_tools_per_round: int = 3,
    allow_agent_fallback: bool = True,
    suite_mode: str = 'default',
    variant_loop_strategy: str = '',
    disable_injection_enhancement: bool = False,
    disable_tester_memory: bool = False,
    baseline_allow_candidate_repair: bool = True,
    baseline_allow_fallback_test: bool = False,
    max_plan_bundles: int | None = None,
    reuse_baseline_case_path: str | Path | None = None,
    reuse_baseline_result_path: str | Path | None = None,
    strict_reused_baseline: bool = False,
    skip_variant_strengthening: bool = False,
    parameter_exploration: bool = False,
    temporary_workspace_mode: bool = False,
    resume: bool = False,
) -> tuple[dict[str, Any], Path]:
    suite_mode_normalized = str(suite_mode or "default").strip().lower()
    baseline_allow_fallback_test = False
    effective_baseline_loop_mode = 'stateless' if disable_tester_memory else baseline_loop_mode
    variant_loop_strategy_normalized = str(
        variant_loop_strategy or os.environ.get('BUGFORGE_VARIANT_LOOP_STRATEGY') or ''
    ).strip().lower()
    summary_mode = 'paper_strict_summary' if suite_mode_normalized == 'mutgen_style' else 'default'
    baseline_prompt_mode = (
        'mutgen_paper_strict'
        if suite_mode_normalized == 'mutgen_style'
        else (
            'coverup_v1'
            if suite_mode_normalized == 'coverup_style'
            else (
                'kite_default'
                if suite_mode_normalized == 'kite'
                else (
                    'chatunitest_iterative'
                    if suite_mode_normalized == 'chatunitest_style'
                    else ('direct_llm_one_shot' if suite_mode_normalized == 'direct_llm' else 'generic_default')
                )
            )
        )
    )
    baseline_candidate_batch_size = 3 if suite_mode_normalized == 'mutgen_style' else 1
    mutation_stop_mode = 'paper_strict_stop' if suite_mode_normalized == 'mutgen_style' else 'engineering_strict_stop'
    minimization_mode = 'ast_aware' if suite_mode_normalized == 'mutgen_style' else 'statement_assertion'
    bundles = (
        []
        if suite_mode_normalized in {
            "mutgen_style",
            "coverup_style",
            "direct_llm",
            "chatunitest_style",
        } or disable_injection_enhancement
        else _load_phase2_plan_bundles(
            phase2_result_path,
            max_plan_bundles=max_plan_bundles,
        )
    )
    baseline_only_mode = not bundles

    if strict_reused_baseline and not (reuse_baseline_case_path and reuse_baseline_result_path):
        raise RuntimeError('strict_baseline_reuse_requires_case_and_result')
    reused_baseline = bool(reuse_baseline_case_path and reuse_baseline_result_path)
    seed_reuse: dict[str, Any] = {}
    if reused_baseline:
        seed_case = _load_tester_case(str(reuse_baseline_case_path))
        expected_target = dict(_load_json(phase2_result_path).get('target_handle') or {})
        actual_target = seed_case.target_handle.to_dict()
        for identity_key in ('instance_id', 'method_target_id'):
            if expected_target.get(identity_key) != actual_target.get(identity_key):
                raise RuntimeError(f'baseline_seed_identity_mismatch:{identity_key}')
        if parameter_exploration and fixed_workspace_dir:
            seed_case.fixed_workspace_dir = str(fixed_workspace_dir)
        seed_reuse = {
            'enabled': True,
            'strict': bool(strict_reused_baseline),
            'source_case_path': str(Path(reuse_baseline_case_path).resolve()),
            'source_result_path': str(Path(reuse_baseline_result_path).resolve()),
            'source_result_sha256': hashlib.sha256(Path(reuse_baseline_result_path).read_bytes()).hexdigest(),
            'baseline_max_rounds': int(baseline_max_rounds),
            'baseline_regenerated': False,
        }
        seed_case_path = Path('')
    elif baseline_only_mode:
        seed_case = _build_baseline_only_seed_case(
            phase2_result_path,
            output_root=output_root,
            fixed_workspace_dir=fixed_workspace_dir,
        )
        seed_case_path = _write_case(
            tester_method_dir(seed_case.target_handle, output_root=output_root) / 'case' / 'tester_case.json',
            seed_case,
        )
    else:
        first_bundle = bundles[0]
        seed_case, seed_case_path = build_tester_case_from_injector(
            selected_plan_path=first_bundle['selected_plan_path'],
            execution_trace_path=first_bundle['execution_trace_path'],
            output_root=output_root,
            same_class_limit=same_class_limit,
            related_test_limit=related_test_limit,
            graph_limit=graph_limit,
            retrieval_mode=retrieval_mode,
            max_recall_rounds=max_recall_rounds,
            max_tools_per_round=max_tools_per_round,
            config_path=config_path,
            allow_agent_fallback=allow_agent_fallback,
            shared_context_session_path=str(first_bundle.get('shared_context_session_path') or ''),
            reuse_shared_context=True,
        )
    suite_dir = tester_method_dir(seed_case.target_handle, output_root=output_root) / 'single_suite'
    suite_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = suite_dir / 'tester_suite_checkpoint.json'
    checkpoint_enabled = bool(parameter_exploration)
    transient_workspace_root = (
        Path(workspace_root)
        if workspace_root and (parameter_exploration or temporary_workspace_mode)
        else None
    )
    if checkpoint_enabled and not (resume and checkpoint_path.is_file()):
        _write_suite_checkpoint(
            checkpoint_path,
            {
                'schema_version': 'bugforge.tester.suite_checkpoint.v1',
                'status': 'running',
                'phase': 'baseline_preparation',
                'suite_mode': suite_mode_normalized,
                'baseline_max_rounds': int(baseline_max_rounds),
                'variant_max_rounds': int(variant_max_rounds),
                'plan_count': len(bundles),
                'completed_plan_ids': [],
                'current_plan_id': '',
                'baseline_result_path': '',
                'workspace_root': str(transient_workspace_root or ''),
                'updated_at': datetime.now(timezone.utc).isoformat(),
            },
        )

    seed_case = _mark_suite_case(seed_case, suite_mode_normalized)
    baseline_case = _clone_baseline_case(seed_case)
    if suite_mode_normalized == 'mutgen_style':
        baseline_case = _attach_target_method_summary(
            baseline_case,
            suite_dir=suite_dir,
            config_path=config_path,
            summary_mode=summary_mode,
            consumer_method='mutgen',
        )
    elif suite_mode_normalized == 'kite' and reused_baseline and parameter_exploration:
        if not baseline_case.target_method_summary:
            raise RuntimeError('reused_baseline_method_summary_missing')
    elif suite_mode_normalized == 'kite':
        baseline_case = _attach_target_method_summary(
            baseline_case,
            suite_dir=suite_dir,
            config_path=config_path,
            summary_mode='default',
            consumer_method='kite',
        )
    elif suite_mode_normalized == 'chatunitest_style':
        baseline_case = _attach_chatunitest_input(baseline_case)
    elif suite_mode_normalized == 'direct_llm':
        baseline_case = _attach_direct_llm_input(baseline_case)
    elif suite_mode_normalized == 'coverup_style':
        baseline_case = _attach_source_only_summary(
            baseline_case,
            summary_mode=summary_mode,
        )
    else:
        baseline_case = _attach_target_method_summary(
            baseline_case,
            suite_dir=suite_dir,
            config_path=config_path,
            summary_mode=summary_mode,
            consumer_method='generic',
        )
    coverup_preprocess_payload: dict[str, Any] = {}
    coverup_preprocess_result_path = ""
    mutgen_preprocess_payload: dict[str, Any] = {}
    mutgen_preprocess_result_path = ""
    if suite_mode_normalized == 'mutgen_style':
        preprocess_result, preprocess_result_path = run_mutgen_preprocessing(
            baseline_case,
            preprocess_dir=suite_dir / 'mutation_preprocess',
            config_path=config_path,
            workspace_root=transient_workspace_root,
            top_k_live=mutation_topk_live,
            mutation_reuse_mode=mutation_reuse_mode,
        )
        baseline_case.initial_mutation_feedback = dict(preprocess_result.mutation_feedback or {})
        baseline_case.initial_mutation_result = dict(preprocess_result.mutation_result or {})
        mutgen_preprocess_payload = preprocess_result.to_dict()
        mutgen_preprocess_result_path = str(preprocess_result_path)
    baseline_case_path = _write_case(suite_dir / 'cases' / 'baseline_tester_case.json', baseline_case)
    if suite_mode_normalized == 'coverup_style':
        return run_coverup_guided_suite(
            baseline_case_path,
            output_root=output_root,
            max_rounds=baseline_max_rounds,
            config_path=config_path,
            workspace_root=transient_workspace_root,
        )
    baseline_started = time.perf_counter()
    persisted_baseline_path = suite_dir / 'baseline' / 'baseline_result.json'
    resumed_baseline = bool(
        resume
        and checkpoint_enabled
        and not reused_baseline
        and persisted_baseline_path.is_file()
    )
    if resumed_baseline:
        baseline_result_path = persisted_baseline_path
        baseline_result = _baseline_result_from_payload(_load_json(baseline_result_path))
    elif reused_baseline:
        baseline_result = _load_reused_baseline_result(
            str(reuse_baseline_result_path),
            max_rounds=baseline_max_rounds,
        )
        baseline_result_path = suite_dir / 'baseline' / 'baseline_result.json'
        baseline_result_path.parent.mkdir(parents=True, exist_ok=True)
        seed_reuse['baseline_prefix_status'] = str(baseline_result.status)
        seed_reuse['accepted_round_id'] = str(baseline_result.accepted_round_id)
        seed_reuse['completed_rounds'] = int(baseline_result.completed_rounds)
        if baseline_result.accepted_test_path:
            source_test_path = Path(baseline_result.accepted_test_path)
            if strict_reused_baseline and not source_test_path.is_file():
                raise RuntimeError(f'reused_baseline_test_missing:{source_test_path}')
            if source_test_path.is_file():
                seed_reuse['accepted_test_sha256'] = hashlib.sha256(source_test_path.read_bytes()).hexdigest()
                source = source_test_path.read_text(encoding='utf-8')
                relative = _relative_test_path_from_source(str(source_test_path))
                copied = _materialize_canonical_source(suite_dir, relative, source)
                baseline_result.accepted_test_path = str(copied)
        write_json(baseline_result_path, baseline_result.to_dict())
    else:
        baseline_result, baseline_result_path = run_tester_baseline(
            baseline_case_path,
            output_root=output_root,
            max_rounds=baseline_max_rounds,
            config_path=config_path,
            loop_mode=effective_baseline_loop_mode,
            prompt_mode=baseline_prompt_mode,
            candidate_batch_size=baseline_candidate_batch_size,
            allow_candidate_repair=baseline_allow_candidate_repair,
            workspace_root=(transient_workspace_root if parameter_exploration or temporary_workspace_mode else None),
        )
    baseline_duration = 0.0 if resumed_baseline else round(time.perf_counter() - baseline_started, 4)
    stage_timings: dict[str, Any] = {
        'coverage_guided_preprocess': {
            'stage': 'coverage_guided_preprocess',
            'duration_seconds': 0.0,
            'status': 'passed' if suite_mode_normalized == 'coverup_style' else 'skipped',
            'mode': 'coverup_v1' if suite_mode_normalized == 'coverup_style' else 'not_applicable',
            'result_path': str(coverup_preprocess_result_path or ''),
        },
        'baseline_tester_generation': {
            'stage': 'baseline_tester_generation',
            'mode': 'reused_exploration_baseline_prefix' if reused_baseline else ('resumed' if resumed_baseline else 'generated'),
            'seed_reuse': dict(seed_reuse),
            'duration_seconds': baseline_duration,
            'status': 'passed' if baseline_result.status == 'accepted' and baseline_result.accepted_test_path else 'failed',
            'completed_rounds': int(baseline_result.completed_rounds or 0),
            'result_path': str(baseline_result_path),
            'loop_mode': str(effective_baseline_loop_mode or 'episode_repair'),
            'allow_candidate_repair': bool(baseline_allow_candidate_repair),
            'allow_fallback_test': bool(baseline_allow_fallback_test),
            'mutgen_preprocess_result_path': str(mutgen_preprocess_result_path or ''),
            'coverup_preprocess_result_path': str(coverup_preprocess_result_path or ''),
            'disable_tester_memory': bool(disable_tester_memory),
        },
        'mutation_guided_strengthening': {
            'stage': 'mutation_guided_strengthening',
            'duration_seconds': 0.0,
            'status': 'skipped',
            'rounds': 0,
            'optimization_scope': 'mutation_only_internal',
            'external_real_bug_evaluation_is_out_of_loop': True,
        },
        'oracle_minimization': {
            'stage': 'oracle_minimization',
            'duration_seconds': 0.0,
            'status': 'skipped',
            'granularity': minimization_mode,
        },
        'tester_strengthening': {
            'stage': 'tester_strengthening',
            'duration_seconds': 0.0,
            'status': 'skipped',
            'plan_count': len(bundles),
            'steps': [],
        },
    }
    if checkpoint_enabled:
        _write_suite_checkpoint(
            checkpoint_path,
            {
                'schema_version': 'bugforge.tester.suite_checkpoint.v1',
                'status': 'running',
                'phase': 'baseline_completed',
                'suite_mode': suite_mode_normalized,
                'baseline_max_rounds': int(baseline_max_rounds),
                'variant_max_rounds': int(variant_max_rounds),
                'plan_count': len(bundles),
                'completed_plan_ids': [],
                'current_plan_id': '',
                'baseline_result_path': str(baseline_result_path),
                'baseline_status': str(baseline_result.status),
                'resumed_baseline': resumed_baseline,
                'workspace_root': str(transient_workspace_root or ''),
                'stage_timings': stage_timings,
                'updated_at': datetime.now(timezone.utc).isoformat(),
            },
        )

    plan_traces: list[dict[str, Any]] = []
    variant_results: list[dict[str, Any]] = []
    killed_plan_ids: list[str] = []
    surviving_plan_ids: list[str] = []
    history_entries: list[dict[str, Any]] = []
    mutation_guidance: dict[str, Any] = {
        'enabled': False,
        'rounds': 0,
        'optimization_scope': 'mutation_only_internal',
        'external_real_bug_evaluation_is_out_of_loop': True,
    }

    if baseline_result.status != 'accepted' or not baseline_result.accepted_test_path:
        if not baseline_allow_fallback_test or (reused_baseline and strict_reused_baseline):
            plan_traces_path = suite_dir / 'plan_traces.json'
            write_json(
                plan_traces_path,
                {
                    'schema_version': 'bugforge.tester.single_suite_trace.v1',
                    'target_handle': seed_case.target_handle.to_dict(),
                    'history_regression_policy': {
                        'enabled': False,
                        'acceptance_rule': 'baseline generation failed before variant strengthening',
                    },
                    'steps': [],
                },
            )
            stage_timings['baseline_tester_generation']['status'] = 'failed'
            stage_timings['baseline_tester_generation']['fallback_disabled'] = True
            stage_timings['tester_strengthening']['status'] = 'skipped'
            stage_timings['tester_strengthening']['skip_reason'] = 'baseline_generation_not_accepted'
            result_payload = {
                'schema_version': 'bugforge.tester.single_suite_run.v1',
                'target_handle': seed_case.target_handle.to_dict(),
                'baseline_case_path': str(baseline_case_path),
                'baseline_result_path': str(baseline_result_path),
                'baseline_result': baseline_result.to_dict(),
                'effective_variant_count': len(bundles),
                'effective_synthetic_bug_count': len(bundles),
                'effective_surviving_count': len(bundles),
                'effective_surviving_plan_ids': [str(bundle['plan_id']) for bundle in bundles],
                'effective_kill_count': 0,
                'effective_kill_plan_ids': [],
                'variant_results': [],
                'variant_outcome_summary': {
                    'effective_kill_count': 0,
                    'behavioral_kill_count': 0,
                    'timeout_kill_count': 0,
                    'infra_hang_count': 0,
                    'surviving_count': len(bundles),
                    'effective_surviving_count': len(bundles),
                    'behavioral_kill_plan_ids': [],
                    'effective_kill_plan_ids': [],
                    'effective_timeout_kill_plan_ids': [],
                    'infra_hang_plan_ids': [],
                    'effective_surviving_plan_ids': [str(bundle['plan_id']) for bundle in bundles],
                },
                'final_status': 'baseline_generation_failed',
                'status': 'baseline_generation_failed',
                'suite_mode': suite_mode_normalized,
                'final_test_suite_path': '',
                'final_test_suite_class_name': '',
                'final_test_suite_sha1': '',
                'killed_plan_ids': [],
                'surviving_plan_ids': [str(bundle['plan_id']) for bundle in bundles],
                'plan_traces_path': str(plan_traces_path),
                'baseline_fallback_mode': False,
                'baseline_fallback_disabled': True,
                'baseline_only_mode': baseline_only_mode,
                'reused_baseline': bool(reused_baseline),
                'strict_reused_baseline': bool(strict_reused_baseline),
                'ablation_config': {
                    'disable_injection_enhancement': bool(disable_injection_enhancement),
                    'disable_tester_memory': bool(disable_tester_memory),
                    'effective_baseline_loop_mode': str(effective_baseline_loop_mode or 'episode_repair'),
                    'baseline_allow_candidate_repair': bool(baseline_allow_candidate_repair),
                    'baseline_allow_fallback_test': bool(baseline_allow_fallback_test),
                },
                'real_bug_evaluation_policy': {
                    'enabled_in_inner_loop': False,
                    'applied_only_as_outer_experiment_evaluation': True,
                },
                'mutation_guidance': mutation_guidance,
                'mutgen_preprocess': mutgen_preprocess_payload,
                'coverup_preprocess': coverup_preprocess_payload,
                'final_copy_path': '',
                'stage_timings': stage_timings,
                'generated_at': datetime.now(timezone.utc).isoformat(),
            }
            result_path = suite_dir / 'tester_run_result.json'
            result_payload['seed_reuse'] = dict(seed_reuse)
            write_json(result_path, result_payload)
            if checkpoint_enabled:
                _write_suite_checkpoint(
                    checkpoint_path,
                    {
                        'schema_version': 'bugforge.tester.suite_checkpoint.v1',
                        'status': 'failed',
                        'phase': 'baseline_failed',
                        'baseline_result_path': str(baseline_result_path),
                        'baseline_status': str(baseline_result.status),
                        'completed_plan_ids': [],
                        'current_plan_id': '',
                        'workspace_root': str(transient_workspace_root or ''),
                        'updated_at': datetime.now(timezone.utc).isoformat(),
                    },
                )
            return result_payload, result_path

        fallback_relative_path = _fallback_relative_test_path(seed_case.target_handle)
        fallback_source = _fallback_test_source(seed_case.target_handle)
        fallback_path = _materialize_canonical_source(suite_dir, fallback_relative_path, fallback_source)
        fallback_class_name = _infer_test_class_name(fallback_source)
        plan_traces_path = suite_dir / 'plan_traces.json'
        write_json(
            plan_traces_path,
            {
                'schema_version': 'bugforge.tester.single_suite_trace.v1',
                'target_handle': seed_case.target_handle.to_dict(),
                'history_regression_policy': {
                    'enabled': False,
                    'acceptance_rule': 'baseline generation failed before variant strengthening',
                },
                'steps': [],
            },
        )
        stage_timings['baseline_tester_generation']['status'] = 'fallback'
        stage_timings['baseline_tester_generation']['fallback_test_path'] = str(fallback_path)
        stage_timings['tester_strengthening']['status'] = 'skipped'
        stage_timings['tester_strengthening']['skip_reason'] = 'baseline_generation_not_accepted'
        result_payload = {
            'schema_version': 'bugforge.tester.single_suite_run.v1',
            'target_handle': seed_case.target_handle.to_dict(),
            'baseline_case_path': str(baseline_case_path),
            'baseline_result_path': str(baseline_result_path),
            'baseline_result': baseline_result.to_dict(),
            'effective_variant_count': len(bundles),
            'effective_synthetic_bug_count': len(bundles),
            'effective_surviving_count': len(bundles),
            'effective_surviving_plan_ids': [str(bundle['plan_id']) for bundle in bundles],
            'effective_kill_count': 0,
            'effective_kill_plan_ids': [],
            'variant_results': [],
            'variant_outcome_summary': {
                'effective_kill_count': 0,
                'behavioral_kill_count': 0,
                'timeout_kill_count': 0,
                'infra_hang_count': 0,
                'surviving_count': len(bundles),
                'effective_surviving_count': len(bundles),
                'behavioral_kill_plan_ids': [],
                'effective_kill_plan_ids': [],
                'effective_timeout_kill_plan_ids': [],
                'infra_hang_plan_ids': [],
                'effective_surviving_plan_ids': [str(bundle['plan_id']) for bundle in bundles],
            },
            'final_status': 'baseline_fallback_completed',
            'status': 'baseline_fallback_completed',
            'suite_mode': suite_mode_normalized,
            'final_test_suite_path': str(fallback_path),
            'final_test_suite_class_name': fallback_class_name,
            'final_test_suite_sha1': _sha1_text(fallback_source),
            'killed_plan_ids': [],
            'surviving_plan_ids': [str(bundle['plan_id']) for bundle in bundles],
            'plan_traces_path': str(plan_traces_path),
            'baseline_fallback_mode': True,
            'baseline_only_mode': baseline_only_mode,
            'reused_baseline': bool(reused_baseline),
            'strict_reused_baseline': bool(strict_reused_baseline),
            'ablation_config': {
                'disable_injection_enhancement': bool(disable_injection_enhancement),
                'disable_tester_memory': bool(disable_tester_memory),
                'effective_baseline_loop_mode': str(effective_baseline_loop_mode or 'episode_repair'),
            },
            'real_bug_evaluation_policy': {
                'enabled_in_inner_loop': False,
                'applied_only_as_outer_experiment_evaluation': True,
            },
            'mutation_guidance': mutation_guidance,
            'mutgen_preprocess': mutgen_preprocess_payload,
            'coverup_preprocess': coverup_preprocess_payload,
            'final_copy_path': str(suite_dir / 'final_test_suite.java'),
            'stage_timings': stage_timings,
            'generated_at': datetime.now(timezone.utc).isoformat(),
        }
        result_path = suite_dir / 'tester_run_result.json'
        write_json(result_path, result_payload)
        if checkpoint_enabled:
            _write_suite_checkpoint(
                checkpoint_path,
                {
                    'schema_version': 'bugforge.tester.suite_checkpoint.v1',
                    'status': 'completed',
                    'phase': 'baseline_fallback_completed',
                    'baseline_result_path': str(baseline_result_path),
                    'baseline_status': str(baseline_result.status),
                    'completed_plan_ids': [],
                    'current_plan_id': '',
                    'workspace_root': str(transient_workspace_root or ''),
                    'updated_at': datetime.now(timezone.utc).isoformat(),
                },
            )
        return result_payload, result_path

    if suite_mode_normalized == 'mutgen_style' and mutgen_preprocess_payload.get('status') == 'measurement_unavailable':
        failure_result = dict(mutgen_preprocess_payload.get('mutation_result') or {})
        failure_reason = mutgen_measurement_unavailable_reason(failure_result) or 'mutation_score_measurement_unavailable'
        return _finalize_mutgen_baseline_after_measurement_failure(
            suite_dir=suite_dir,
            seed_case=seed_case,
            baseline_case_path=baseline_case_path,
            baseline_result_path=baseline_result_path,
            baseline_result=baseline_result,
            mutgen_preprocess_payload=mutgen_preprocess_payload,
            stage_timings=stage_timings,
            trigger='preprocessing',
            trigger_result_path=mutgen_preprocess_result_path,
            failure_result=failure_result,
            failure_reason=failure_reason,
            mutation_attempted=False,
        )

    if suite_mode_normalized == 'mutgen_style':
        mutation_dir = suite_dir / 'mutation'
        mutation_dir.mkdir(parents=True, exist_ok=True)
        mutation_started = time.perf_counter()
        selectors = list(getattr(baseline_result, 'accepted_test_selectors', []) or [])
        mutation_selector = str(getattr(baseline_result, 'accepted_test_selector', '') or '').strip()
        if not mutation_selector and selectors:
            mutation_selector = str(selectors[0] or '').strip()
        try:
            mutation_result, mutation_result_path = run_mutation_guided_strengthening(
                baseline_case_path,
                seed_test_path=str(baseline_result.accepted_test_path),
                seed_workspace_dir=str(getattr(baseline_result, 'accepted_workspace_dir', '') or ''),
                mutation_dir=mutation_dir,
                max_rounds=mutation_max_rounds,
                plateau_patience=mutation_plateau_patience,
                top_k_live=mutation_topk_live,
                config_path=config_path,
                loop_mode=effective_baseline_loop_mode,
                stop_mode=mutation_stop_mode,
                locked_test_class_name=_infer_test_class_name(Path(str(baseline_result.accepted_test_path)).read_text(encoding='utf-8')),
                locked_test_selector=mutation_selector,
                mutation_reuse_mode=mutation_reuse_mode,
                workspace_root=transient_workspace_root,
            )
        except RuntimeError as exc:
            message = str(exc)
            if not message.startswith(('mutgen_initial_mutation_failed:', 'mutgen_round_mutation_failed:')):
                raise
            result_dir = Path(message.rpartition(':')[2])
            failed_result_path = result_dir / 'mutation_result.json'
            try:
                failure_result = json.loads(failed_result_path.read_text(encoding='utf-8'))
            except (OSError, json.JSONDecodeError):
                raise
            failure_reason = mutgen_measurement_unavailable_reason(failure_result)
            if not failure_reason:
                raise
            return _finalize_mutgen_baseline_after_measurement_failure(
                suite_dir=suite_dir,
                seed_case=seed_case,
                baseline_case_path=baseline_case_path,
                baseline_result_path=baseline_result_path,
                baseline_result=baseline_result,
                mutgen_preprocess_payload=mutgen_preprocess_payload,
                stage_timings=stage_timings,
                trigger='mutation_guided_iteration',
                trigger_result_path=failed_result_path,
                failure_result=failure_result,
                failure_reason=failure_reason,
                mutation_attempted=True,
                mutation_duration_seconds=time.perf_counter() - mutation_started,
            )
        stage_timings['mutation_guided_strengthening'] = {
            'stage': 'mutation_guided_strengthening',
            'duration_seconds': round(time.perf_counter() - mutation_started, 4),
            'status': str(mutation_result.status or 'missing'),
            'rounds': int(len(mutation_result.rounds or [])),
            'optimization_scope': 'mutation_only_internal',
            'external_real_bug_evaluation_is_out_of_loop': True,
            'accepted_round_count': int(mutation_result.accepted_round_count or 0),
            'final_round_id': str(mutation_result.final_round_id or ''),
            'result_path': str(mutation_result_path),
            'initial_mutation_score': float(mutation_result.initial_mutation_score or 0.0),
            'best_mutation_score': float(mutation_result.best_mutation_score or 0.0),
            'final_mutation_score': float(mutation_result.final_mutation_score or 0.0),
            'mutation_score_improvement': float(mutation_result.mutation_score_improvement or 0.0),
            'live_mutants_initial': int(mutation_result.live_mutants_initial or 0),
            'live_mutants_final': int(mutation_result.live_mutants_final or 0),
            'plateau_stop': bool(mutation_result.plateau_stop),
            'target_test_selector': str(mutation_result.final_test_selector or mutation_selector),
            'final_test_path': str(mutation_result.final_test_path or ''),
            'mutation_reuse_mode': str(mutation_reuse_mode or 'fresh'),
            'notes': list(mutation_result.notes or []),
        }
        mutation_guidance = {
            'enabled': True,
            'optimization_scope': 'mutation_only_internal',
            'external_real_bug_evaluation_is_out_of_loop': True,
            'rounds': int(len(mutation_result.rounds or [])),
            'accepted_round_count': int(mutation_result.accepted_round_count or 0),
            'final_round_id': str(mutation_result.final_round_id or ''),
            'best_mutation_score': float(mutation_result.best_mutation_score or 0.0),
            'final_mutation_score': float(mutation_result.final_mutation_score or 0.0),
            'mutation_score_improvement': float(mutation_result.mutation_score_improvement or 0.0),
            'live_mutants_initial': int(mutation_result.live_mutants_initial or 0),
            'live_mutants_final': int(mutation_result.live_mutants_final or 0),
            'mutation_feedback_path': str(mutation_dir / 'round_01' / 'mutation_feedback.json'),
            'target_test_selector': str(mutation_result.final_test_selector or mutation_selector),
            'workspace_dir': str(mutation_dir),
            'result_path': str(mutation_result_path),
            'mutation_reuse_mode': str(mutation_reuse_mode or 'fresh'),
            'plateau_stop': bool(mutation_result.plateau_stop),
            'notes': list(mutation_result.notes or []),
        }
        oracle_minimization_payload: dict[str, Any] = {
            'enabled': True,
            'granularity': minimization_mode,
            'status': 'skipped',
        }
        final_mutation_test_path = str(mutation_result.final_test_path or '')
        if final_mutation_test_path and Path(final_mutation_test_path).exists():
            final_mutation_source = Path(final_mutation_test_path).read_text(encoding='utf-8')
            canonical_relative_path = _relative_test_path_from_source(str(baseline_result.accepted_test_path))
            canonical_class_name = _infer_test_class_name(final_mutation_source)
            exact_canonical_path = _materialize_canonical_source(suite_dir, canonical_relative_path, final_mutation_source)
            result_payload, result_path = _write_mutgen_single_suite_result(
                suite_dir=suite_dir,
                seed_case=seed_case,
                suite_mode_normalized=suite_mode_normalized,
                baseline_case_path=Path(baseline_case_path),
                baseline_result_path=Path(baseline_result_path),
                baseline_result=baseline_result,
                mutation_guidance=mutation_guidance,
                mutgen_preprocess_payload=mutgen_preprocess_payload,
                stage_timings=stage_timings,
                mutation_result_path=mutation_result_path,
                oracle_minimization_payload=oracle_minimization_payload,
                canonical_path=exact_canonical_path,
                canonical_class_name=canonical_class_name,
                suite_source=final_mutation_source,
                result_commit_stage='exact_confirmed_pre_minimization',
                last_exact_confirmed_test_suite_path=exact_canonical_path,
                last_exact_confirmed_source=final_mutation_source,
            )
            minimized_source = final_mutation_source
            minimization_started = time.perf_counter()
            try:
                minimized_source, oracle_minimization_payload = greedy_minimize_test_suite(
                    tester_case=baseline_case,
                    suite_source=final_mutation_source,
                    relative_test_path=canonical_relative_path,
                    class_name=canonical_class_name,
                    selector_hint=str(mutation_result.final_test_selector or mutation_selector),
                    mutation_dir=mutation_dir,
                    baseline_result=MutationAnalysisResult(
                        status='passed',
                        workspace_dir='',
                        mutants_generated=int(mutation_result.rounds[0].mutation_result.get('mutants_generated') or 0) if mutation_result.rounds else 0,
                        mutants_retained=int(mutation_result.rounds[0].mutation_result.get('mutants_retained') or 0) if mutation_result.rounds else 0,
                        mutants_covered=int(mutation_result.mutants_covered_final or 0),
                        mutants_killed=int(mutation_result.mutants_killed_final or 0),
                        mutants_live=int(mutation_result.live_mutants_final or 0),
                        mutation_score_covered=float(mutation_result.rounds[-1].mutation_result.get('mutation_score_covered') or 0.0) if mutation_result.rounds else 0.0,
                        mutation_score_generated=float(mutation_result.final_mutation_score or 0.0),
                        uncov_mutant_count=int(mutation_result.uncovered_mutants_final or 0),
                        fail_mutant_count=0,
                        exc_mutant_count=0,
                        time_mutant_count=0,
                        target_test_selector=str(mutation_result.final_test_selector or mutation_selector),
                    ),
                    config_path=config_path,
                    workspace_root=transient_workspace_root,
                    top_k_live=mutation_topk_live,
                    minimization_mode=minimization_mode,
                )
                stage_timings['oracle_minimization'] = {
                    'stage': 'oracle_minimization',
                    'duration_seconds': round(time.perf_counter() - minimization_started, 4),
                    'status': str(oracle_minimization_payload.get('status') or 'completed'),
                    'granularity': 'assertion_statement',
                    'removed_methods': list(oracle_minimization_payload.get('removed_methods') or []),
                    'removed_assertions': list(oracle_minimization_payload.get('removed_assertions') or []),
                    'kept_methods': list(oracle_minimization_payload.get('kept_methods') or []),
                }
                write_json(mutation_dir / 'minimization' / 'minimization_result.json', oracle_minimization_payload)
            except Exception as exc:
                oracle_minimization_payload = {
                    'enabled': True,
                    'granularity': 'assertion_statement',
                    'status': 'failed',
                    'error': str(exc),
                }
                stage_timings['oracle_minimization'] = {
                    'stage': 'oracle_minimization',
                    'duration_seconds': round(time.perf_counter() - minimization_started, 4),
                    'status': 'failed',
                    'granularity': minimization_mode,
                    'error': str(exc),
                }
                write_json(mutation_dir / 'minimization' / 'minimization_result.json', oracle_minimization_payload)
                raise RuntimeError(f'mutgen_minimization_failed:{exc}') from exc
            canonical_class_name = _infer_test_class_name(minimized_source) or canonical_class_name
            canonical_path = _materialize_canonical_source(suite_dir, canonical_relative_path, minimized_source)
            result_payload, result_path = _write_mutgen_single_suite_result(
                suite_dir=suite_dir,
                seed_case=seed_case,
                suite_mode_normalized=suite_mode_normalized,
                baseline_case_path=Path(baseline_case_path),
                baseline_result_path=Path(baseline_result_path),
                baseline_result=baseline_result,
                mutation_guidance=mutation_guidance,
                mutgen_preprocess_payload=mutgen_preprocess_payload,
                stage_timings=stage_timings,
                mutation_result_path=mutation_result_path,
                oracle_minimization_payload=oracle_minimization_payload,
                canonical_path=canonical_path,
                canonical_class_name=canonical_class_name,
                suite_source=minimized_source,
                result_commit_stage='post_minimization',
                last_exact_confirmed_test_suite_path=canonical_path,
                last_exact_confirmed_source=minimized_source,
            )
            return result_payload, result_path
    baseline_source = Path(str(baseline_result.accepted_test_path)).read_text(encoding='utf-8')
    canonical_relative_path = _relative_test_path_from_source(str(baseline_result.accepted_test_path))
    canonical_class_name = _infer_test_class_name(baseline_source)
    canonical_path = _materialize_canonical_source(suite_dir, canonical_relative_path, baseline_source)
    suite_memory_path = suite_dir / 'suite_memory.json'
    persisted_suite_memory = (
        _load_json(suite_memory_path)
        if resume and checkpoint_enabled and suite_memory_path.is_file()
        else {}
    )
    persisted_canonical_path = Path(str(persisted_suite_memory.get('canonical_path') or ''))
    if persisted_suite_memory and persisted_canonical_path.is_file():
        suite_memory = dict(persisted_suite_memory)
        canonical_path = persisted_canonical_path
        canonical_relative_path = str(
            suite_memory.get('canonical_relative_path') or canonical_relative_path
        )
        canonical_class_name = str(
            suite_memory.get('canonical_class_name') or canonical_class_name
        )
        baseline_source = canonical_path.read_text(encoding='utf-8')
    else:
        suite_memory = _new_suite_memory(
            target_handle=seed_case.target_handle,
            loop_mode=effective_baseline_loop_mode,
            canonical_relative_path=canonical_relative_path,
            canonical_class_name=canonical_class_name,
            canonical_path=canonical_path,
            canonical_source=baseline_source,
            baseline_result_path=Path(baseline_result_path),
            baseline_result=baseline_result,
        )
    _write_suite_memory(suite_memory_path, suite_memory)
    if disable_tester_memory:
        suite_memory['memory_ablation'] = {
            'enabled': True,
            'policy': 'hide previous candidate source, previous feedback, episode memory, and suite memory from tester prompts',
        }
        _write_suite_memory(suite_memory_path, suite_memory)

    completed_plan_ids: set[str] = set()
    if persisted_suite_memory:
        prior_trace_payload = (
            _load_json(suite_dir / 'plan_traces.json')
            if (suite_dir / 'plan_traces.json').is_file()
            else {}
        )
        plan_traces = _restore_completed_plan_traces(
            suite_dir=suite_dir,
            suite_memory=persisted_suite_memory,
            trace_payload=prior_trace_payload,
        )
        completed_plan_ids = {
            str(item.get('plan_id') or '')
            for item in list(persisted_suite_memory.get('completed_steps') or [])
            if isinstance(item, dict)
            and str(item.get('plan_id') or '')
            and any(
                str(trace.get('plan_id') or '') == str(item.get('plan_id') or '')
                and Path(str(trace.get('variant_result_path') or '')).is_file()
                for trace in plan_traces
            )
        }
        for trace in plan_traces:
            prior_result_path = Path(str(trace.get('variant_result_path') or ''))
            if prior_result_path.is_file():
                try:
                    variant_results.append(_load_json(prior_result_path))
                except Exception:
                    pass
        for item in list(persisted_suite_memory.get('completed_steps') or []):
            if not isinstance(item, dict):
                continue
            plan_id = str(item.get('plan_id') or '')
            if not plan_id:
                continue
            trace = next((row for row in plan_traces if str(row.get('plan_id') or '') == plan_id), {})
            if bool(item.get('variant_killed')):
                killed_plan_ids.append(plan_id)
                case_path = Path(str(trace.get('tester_case_path') or ''))
                prior_case = _load_tester_case(str(case_path)) if case_path.is_file() else None
                history_entries.append(
                    {
                        'order': int(item.get('order') or 0),
                        'plan_id': plan_id,
                        'skill_id': str(item.get('skill_id') or ''),
                        'skill_name': str(item.get('skill_name') or ''),
                        'fixed_workspace_dir': str(prior_case.fixed_workspace_dir or '') if prior_case else '',
                        'injected_workspace_dir': str(prior_case.injected_workspace_dir or '') if prior_case else '',
                        'tester_case_path': str(case_path),
                        'variant_result_path': str(trace.get('variant_result_path') or ''),
                        'accepted_round_id': str(item.get('accepted_round_id') or ''),
                        'accepted_test_path': str(item.get('accepted_test_path') or ''),
                    }
                )
            else:
                surviving_plan_ids.append(plan_id)

    strengthening_started = time.perf_counter()
    strengthening_steps: list[dict[str, Any]] = []
    if persisted_suite_memory:
        strengthening_steps = [
            {
                'order': int(trace.get('order') or 0),
                'plan_id': str(trace.get('plan_id') or ''),
                'skill_id': str(trace.get('skill_id') or ''),
                'skill_name': str(trace.get('skill_name') or ''),
                'duration_seconds': float(trace.get('duration_seconds') or 0.0),
                'status': str(trace.get('variant_status') or ''),
                'variant_killed': bool(trace.get('variant_killed')),
                'effective_kill': bool(trace.get('effective_kill')),
                'accepted_discriminative_status': str(trace.get('accepted_discriminative_status') or ''),
                'infra_timeout_only': bool(trace.get('infra_timeout_only')),
                'variant_result_path': str(trace.get('variant_result_path') or ''),
            }
            for trace in plan_traces
            if str(trace.get('plan_id') or '')
        ]
    use_pooled_variant_loop = (
        suite_mode_normalized in {'default', 'kite'}
        and not baseline_only_mode
        and not skip_variant_strengthening
        and variant_max_rounds > 0
        and variant_loop_strategy_normalized != 'per_plan'
    )
    if use_pooled_variant_loop:
        pooled_result, pooled_plan_traces, canonical_path, suite_memory, focus_items = _run_pooled_synthetic_strengthening(
            seed_case=seed_case,
            bundles=bundles,
            suite_dir=suite_dir,
            canonical_path=canonical_path,
            canonical_relative_path=canonical_relative_path,
            canonical_class_name=canonical_class_name,
            suite_memory_path=suite_memory_path,
            suite_memory=suite_memory,
            baseline_loop_mode=effective_baseline_loop_mode,
            variant_max_rounds=variant_max_rounds,
            config_path=config_path,
            disable_tester_memory=bool(disable_tester_memory),
            workspace_root=(transient_workspace_root if parameter_exploration or temporary_workspace_mode else None),
        )
        plan_traces = list(pooled_plan_traces)
        canonical_class_name = str(pooled_result.final_test_class_name or canonical_class_name)
        variant_results = _build_pooled_variant_result_rows(
            focus_items=focus_items,
            max_rounds_upper_bound=int(pooled_result.max_rounds_upper_bound or 0),
            completed_rounds=int(pooled_result.completed_rounds or 0),
            final_test_path=str(pooled_result.final_test_path or ''),
        )
        killed_plan_ids = list(pooled_result.killed_plan_ids or [])
        surviving_plan_ids = list(pooled_result.surviving_plan_ids or [])
        strengthening_steps = [
            {
                'order': int(index),
                'plan_id': '|'.join(list(round_result.target_focus_plan_ids or [])),
                'skill_id': '',
                'skill_name': 'pooled_synthetic_mutation',
                'duration_seconds': float(round_result.duration_seconds or 0.0),
                'status': (
                    'accepted_strengthened_test'
                    if bool(round_result.promoted_to_canonical)
                    else ('rejected_by_history_gate' if dict(round_result.history_gate or {}) else 'no_effective_kill_in_round')
                ),
                'variant_killed': bool(round_result.new_kill_plan_ids),
                'effective_kill': bool(round_result.new_kill_plan_ids),
                'accepted_discriminative_status': (
                    ','.join(
                        sorted(
                            {
                                str(row.get('discriminative_status') or '')
                                for row in list(round_result.variant_results or [])
                                if bool(row.get('effective_kill')) and str(row.get('discriminative_status') or '')
                            }
                        )
                    )
                    if round_result.new_kill_plan_ids
                    else ''
                ),
                'infra_timeout_only': False,
                'variant_result_path': str(suite_dir / 'pooled_variant' / str(round_result.round_id or '') / 'round_result.json'),
                'focus_plan_ids': list(round_result.target_focus_plan_ids or []),
                'new_kill_plan_ids': list(round_result.new_kill_plan_ids or []),
            }
            for index, round_result in enumerate(list(pooled_result.rounds or []), start=1)
        ]
    else:
        for bundle in ([] if skip_variant_strengthening else bundles):
            plan_id = str(bundle['plan_id'])
            if plan_id in completed_plan_ids:
                continue
            step_slug = f"{int(bundle['order']):02d}__{_safe_fs_name(plan_id)}"
            seed_source_before = Path(canonical_path).read_text(encoding='utf-8')
            seed_sha_before = _sha1_text(seed_source_before)
            if (parameter_exploration or temporary_workspace_mode) and transient_workspace_root:
                # Immutable prepared workspaces are inputs only. Each plan
                # executes against private copies owned by this experiment.
                from agent.workspace_copy import copy_workspace_tree
                execution = dict(bundle['execution_trace_payload'])
                original_injected = Path(str(execution.get('workspace_dir') or ''))
                original_fixed = Path(str(seed_case.fixed_workspace_dir or ''))
                if not original_injected.is_dir() or not original_fixed.is_dir():
                    raise RuntimeError(f'exploration_plan_workspace_missing:{plan_id}')
                plan_workspace = transient_workspace_root / 'plan_seeds' / step_slug
                injected_copy = plan_workspace / 'workspaces' / 'injected'
                fixed_copy = plan_workspace / ('fixed_' + _safe_fs_name(plan_id))
                if not injected_copy.exists():
                    copy_workspace_tree(original_injected, injected_copy)
                if not fixed_copy.exists():
                    copy_workspace_tree(original_fixed, fixed_copy)
                execution['workspace_dir'] = str(injected_copy)
                execution['base_checkout_dir'] = str(fixed_copy)
                bundle = {**bundle, 'execution_trace_payload': execution}
            step_case = _build_plan_case_from_seed_context(seed_case, bundle)
            step_case_path = _write_case(suite_dir / 'cases' / f'{step_slug}.json', step_case)
            history_gate = None
            if history_entries:
                history_gate = _build_history_regression_gate(
                    history_entries=history_entries,
                    relative_test_path=canonical_relative_path,
                    workspace_root=(transient_workspace_root if parameter_exploration or temporary_workspace_mode else None),
                )
            suite_memory['current_step'] = {
                'order': int(bundle['order']),
                'plan_id': plan_id,
                'skill_id': str(bundle['skill_id']),
                'skill_name': str(bundle['skill_name']),
                'canonical_sha1_before': seed_sha_before,
                'history_regression_required': bool(history_entries),
            }
            suite_memory['current_canonical_sha1'] = seed_sha_before
            suite_memory['canonical_path'] = str(canonical_path)
            suite_memory['history_regression_count'] = len(history_entries)
            _write_suite_memory(suite_memory_path, suite_memory)
            if checkpoint_enabled:
                _write_suite_checkpoint(
                    checkpoint_path,
                    {
                        'schema_version': 'bugforge.tester.suite_checkpoint.v1',
                        'status': 'running',
                        'phase': 'variant_started',
                        'suite_mode': suite_mode_normalized,
                        'baseline_result_path': str(baseline_result_path),
                        'baseline_status': str(baseline_result.status),
                        'completed_plan_ids': sorted(completed_plan_ids),
                        'current_plan_id': plan_id,
                        'current_plan_order': int(bundle['order']),
                        'workspace_root': str(transient_workspace_root or ''),
                        'updated_at': datetime.now(timezone.utc).isoformat(),
                    },
                )
            variant_started = time.perf_counter()
            variant_result, variant_result_path = run_tester_variant_seeded(
                step_case_path,
                seed_test_path=canonical_path,
                output_root=output_root,
                max_rounds=variant_max_rounds,
                config_path=config_path,
                variant_dir=suite_dir / 'plan_steps' / step_slug,
                locked_relative_test_path=canonical_relative_path,
                locked_test_class_name=canonical_class_name,
                locked_test_selector='',
                acceptance_gate=history_gate,
                loop_mode=effective_baseline_loop_mode,
                suite_memory=suite_memory,
                workspace_root=(transient_workspace_root / 'variants' if transient_workspace_root else None),
            )
            variant_duration = round(time.perf_counter() - variant_started, 4)
            variant_results.append(variant_result.to_dict())
            strengthening_steps.append(
                {
                    'order': int(bundle['order']),
                    'plan_id': plan_id,
                    'skill_id': str(bundle['skill_id']),
                    'skill_name': str(bundle['skill_name']),
                    'duration_seconds': variant_duration,
                    'status': variant_result.status,
                    'variant_killed': bool(variant_result.variant_killed),
                    'effective_kill': bool(variant_result.effective_kill),
                    'accepted_discriminative_status': str(variant_result.accepted_discriminative_status or ''),
                    'infra_timeout_only': bool(variant_result.infra_timeout_only),
                    'variant_result_path': str(variant_result_path),
                }
            )

            promoted_to_canonical = False
            history_regression_required = bool(history_entries)
            history_regression_gate_paths = sorted(
                str(path)
                for path in (suite_dir / 'plan_steps' / step_slug).glob('**/*history_regression_gate.json')
            )
            if variant_result.variant_killed:
                killed_plan_ids.append(plan_id)
                if variant_result.status == 'accepted_strengthened_test' and variant_result.accepted_test_path:
                    strengthened_source = Path(str(variant_result.accepted_test_path)).read_text(encoding='utf-8')
                    canonical_path = _materialize_canonical_source(suite_dir, canonical_relative_path, strengthened_source)
                    promoted_to_canonical = True
                history_entries.append(
                    {
                        'order': int(bundle['order']),
                        'plan_id': plan_id,
                        'skill_id': str(bundle['skill_id']),
                        'skill_name': str(bundle['skill_name']),
                        'fixed_workspace_dir': step_case.fixed_workspace_dir,
                        'injected_workspace_dir': step_case.injected_workspace_dir,
                        'tester_case_path': str(step_case_path),
                        'variant_result_path': str(variant_result_path),
                        'accepted_round_id': str(variant_result.accepted_round_id or ''),
                        'accepted_test_path': str(variant_result.accepted_test_path or ''),
                    }
                )
            else:
                surviving_plan_ids.append(plan_id)

            seed_source_after = Path(canonical_path).read_text(encoding='utf-8')
            plan_traces.append(
                {
                    'order': int(bundle['order']),
                    'plan_id': plan_id,
                    'skill_id': str(bundle['skill_id']),
                    'skill_name': str(bundle['skill_name']),
                    'aggregated_score': bundle.get('aggregated_score'),
                    'selected_plan_path': str(bundle['selected_plan_path']),
                    'execution_trace_path': str(bundle['execution_trace_path']),
                    'tester_case_path': str(step_case_path),
                    'variant_result_path': str(variant_result_path),
                    'variant_status': variant_result.status,
                    'variant_killed': bool(variant_result.variant_killed),
                    'effective_kill': bool(variant_result.effective_kill),
                    'accepted_discriminative_status': str(variant_result.accepted_discriminative_status or ''),
                    'infra_timeout_only': bool(variant_result.infra_timeout_only),
                    'promoted_to_canonical': promoted_to_canonical,
                    'history_regression_required': history_regression_required,
                    'history_regression_gate_paths': history_regression_gate_paths,
                    'canonical_sha1_before': seed_sha_before,
                    'canonical_sha1_after': _sha1_text(seed_source_after),
                    'accepted_test_path': str(variant_result.accepted_test_path or ''),
                    'duration_seconds': variant_duration,
                }
            )
            completed_plan_ids.add(plan_id)
            write_json(
                suite_dir / 'plan_traces.json',
                {
                    'schema_version': 'bugforge.tester.single_suite_trace.v1',
                    'target_handle': seed_case.target_handle.to_dict(),
                    'history_regression_policy': {
                        'enabled': True,
                        'acceptance_rule': 'new canonical candidate must still kill every previously killed injected variant',
                    },
                    'suite_memory_path': str(suite_memory_path),
                    'steps': plan_traces,
                    'checkpoint_partial': True,
                    'updated_at': datetime.now(timezone.utc).isoformat(),
                },
            )
            suite_memory['canonical_path'] = str(canonical_path)
            suite_memory['current_canonical_sha1'] = _sha1_text(seed_source_after)
            suite_memory['killed_plan_ids'] = list(killed_plan_ids)
            suite_memory['surviving_plan_ids'] = list(surviving_plan_ids)
            suite_memory['history_regression_count'] = len(history_entries)
            suite_memory['completed_steps'].append(
                {
                    'order': int(bundle['order']),
                    'plan_id': plan_id,
                    'skill_id': str(bundle['skill_id']),
                    'skill_name': str(bundle['skill_name']),
                    'variant_status': variant_result.status,
                    'variant_killed': bool(variant_result.variant_killed),
                    'effective_kill': bool(variant_result.effective_kill),
                    'accepted_discriminative_status': str(variant_result.accepted_discriminative_status or ''),
                    'infra_timeout_only': bool(variant_result.infra_timeout_only),
                    'promoted_to_canonical': promoted_to_canonical,
                    'accepted_round_id': str(variant_result.accepted_round_id or ''),
                    'canonical_sha1_before': seed_sha_before,
                    'canonical_sha1_after': _sha1_text(seed_source_after),
                    'history_regression_required': history_regression_required,
                    'history_regression_gate_paths': history_regression_gate_paths,
                }
            )
            suite_memory['current_step'] = {}
            _write_suite_memory(suite_memory_path, suite_memory)
            if checkpoint_enabled:
                _write_suite_checkpoint(
                    checkpoint_path,
                    {
                        'schema_version': 'bugforge.tester.suite_checkpoint.v1',
                        'status': 'running',
                        'phase': 'variant_completed',
                        'suite_mode': suite_mode_normalized,
                        'baseline_result_path': str(baseline_result_path),
                        'baseline_status': str(baseline_result.status),
                        'completed_plan_ids': sorted(completed_plan_ids),
                        'current_plan_id': '',
                        'last_completed_plan_id': plan_id,
                        'workspace_root': str(transient_workspace_root or ''),
                        'updated_at': datetime.now(timezone.utc).isoformat(),
                    },
                )

    stage_timings['tester_strengthening'] = {
        'stage': 'tester_strengthening',
        'duration_seconds': round(time.perf_counter() - strengthening_started, 4),
        'status': 'skipped' if skip_variant_strengthening else 'passed',
        'plan_count': len(bundles),
        'killed_count': len(killed_plan_ids),
        'surviving_count': len(surviving_plan_ids),
        'steps': strengthening_steps,
    }
    if skip_variant_strengthening:
        stage_timings['tester_strengthening']['skip_reason'] = 'explicit_matrix_exploration_seed'
    plan_traces_path = suite_dir / 'plan_traces.json'
    write_json(
        plan_traces_path,
        {
            'schema_version': 'bugforge.tester.single_suite_trace.v1',
            'target_handle': seed_case.target_handle.to_dict(),
            'history_regression_policy': {
                'enabled': True,
                'acceptance_rule': 'new canonical candidate must still kill every previously killed injected variant',
            },
            'suite_memory_path': str(suite_memory_path),
            'steps': plan_traces,
            'checkpoint_partial': False,
        },
    )

    final_source = Path(canonical_path).read_text(encoding='utf-8')
    behavioral_kill_plan_ids: list[str] = []
    timeout_kill_plan_ids: list[str] = []
    infra_hang_plan_ids: list[str] = []
    for item in variant_results:
        plan_id = str(item.get('plan_id') or '')
        outcome = _variant_result_outcome(item)
        if outcome == 'behavioral_kill' and plan_id:
            behavioral_kill_plan_ids.append(plan_id)
        elif outcome == 'timeout_kill' and plan_id:
            timeout_kill_plan_ids.append(plan_id)
        elif outcome == 'infra_hang' and plan_id:
            infra_hang_plan_ids.append(plan_id)
    effective_kill_plan_ids = behavioral_kill_plan_ids + timeout_kill_plan_ids
    final_status = _resolve_single_suite_final_status(
        suite_mode=suite_mode_normalized,
        baseline_only_mode=baseline_only_mode,
        surviving_plan_ids=surviving_plan_ids,
    )
    result_payload = {
        'schema_version': 'bugforge.tester.single_suite_run.v1',
        'target_handle': seed_case.target_handle.to_dict(),
        'baseline_case_path': str(baseline_case_path),
        'baseline_result_path': str(baseline_result_path),
        'baseline_result': baseline_result.to_dict(),
        'effective_variant_count': len(killed_plan_ids) + len(surviving_plan_ids),
        'effective_synthetic_bug_count': len(killed_plan_ids) + len(surviving_plan_ids),
        'effective_surviving_count': len(surviving_plan_ids),
        'effective_surviving_plan_ids': surviving_plan_ids,
        'effective_kill_count': len(effective_kill_plan_ids),
        'effective_kill_plan_ids': effective_kill_plan_ids,
        'variant_results': variant_results,
        'variant_outcome_summary': {
            'effective_kill_count': len(effective_kill_plan_ids),
            'behavioral_kill_count': len(behavioral_kill_plan_ids),
            'timeout_kill_count': len(timeout_kill_plan_ids),
            'infra_hang_count': len(infra_hang_plan_ids),
            'surviving_count': len(surviving_plan_ids),
            'effective_surviving_count': len(surviving_plan_ids),
            'behavioral_kill_plan_ids': behavioral_kill_plan_ids,
            'effective_kill_plan_ids': effective_kill_plan_ids,
            'effective_timeout_kill_plan_ids': timeout_kill_plan_ids,
            'infra_hang_plan_ids': infra_hang_plan_ids,
            'effective_surviving_plan_ids': surviving_plan_ids,
        },
        'final_status': final_status,
        'status': final_status,
        'suite_mode': suite_mode_normalized,
        'final_test_suite_path': str(canonical_path),
        'final_test_suite_class_name': canonical_class_name,
        'final_test_suite_sha1': _sha1_text(final_source),
        'killed_plan_ids': killed_plan_ids,
        'surviving_plan_ids': surviving_plan_ids,
        'history_regression_policy': {
            'enabled': not baseline_only_mode,
            'acceptance_rule': 'new canonical candidate must still kill every previously killed injected variant',
        },
        'baseline_only_mode': baseline_only_mode,
        'ablation_config': {
            'disable_injection_enhancement': bool(disable_injection_enhancement),
            'disable_tester_memory': bool(disable_tester_memory),
            'skip_variant_strengthening': bool(skip_variant_strengthening),
            'effective_baseline_loop_mode': str(effective_baseline_loop_mode or 'episode_repair'),
        },
        'real_bug_evaluation_policy': {
            'enabled_in_inner_loop': False,
            'applied_only_as_outer_experiment_evaluation': True,
        },
        'mutation_guidance': mutation_guidance,
        'mutgen_preprocess': mutgen_preprocess_payload,
        'coverup_preprocess': coverup_preprocess_payload,
        'stage_timings': stage_timings,
        'plan_traces_path': str(plan_traces_path),
        'suite_memory_path': str(suite_memory_path),
        'final_copy_path': str(suite_dir / 'final_test_suite.java'),
        'generated_at': datetime.now(timezone.utc).isoformat(),
    }
    result_path = suite_dir / 'tester_run_result.json'
    result_payload['seed_reuse'] = dict(seed_reuse)
    write_json(result_path, result_payload)
    if checkpoint_enabled:
        _write_suite_checkpoint(
            checkpoint_path,
            {
                'schema_version': 'bugforge.tester.suite_checkpoint.v1',
                'status': 'completed',
                'phase': 'tester_suite_completed',
                'suite_mode': suite_mode_normalized,
                'baseline_result_path': str(baseline_result_path),
                'baseline_status': str(baseline_result.status),
                'completed_plan_ids': sorted(completed_plan_ids),
                'current_plan_id': '',
                'final_result_path': str(result_path),
                'workspace_root': str(transient_workspace_root or ''),
                'updated_at': datetime.now(timezone.utc).isoformat(),
            },
        )
    return result_payload, result_path

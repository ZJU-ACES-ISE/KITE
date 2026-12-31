from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

from agent.injector.phase2_types import InjectionPlanCandidate
from agent.injector.types import ContextItem, TargetHandle
from agent.target_context import (
    build_shared_context_session,
    build_target_context_base,
    focused_context_items,
    load_shared_context_session,
    materialize_shared_context_session,
)
from agent.target_context.types import SharedContextSession
from skill_library_v2.common import write_json

from agent.workspace_copy import copy_workspace_tree

from .types import LocalPatchSummary, TesterCase, TriggerRecipe


def _safe_fs_name(raw: str) -> str:
    return raw.replace(':', '_').replace('/', '_').replace('\\', '_')


def tester_method_dir(target_handle: TargetHandle, *, output_root: str | Path | None = None) -> Path:
    root = Path(output_root) if output_root else Path(__file__).resolve().parents[2] / 'output'
    instance_slug = _safe_fs_name(target_handle.instance_id)
    method_slug = _safe_fs_name(target_handle.method_target_id)
    path = root / instance_slug / 'tester' / method_slug
    path.mkdir(parents=True, exist_ok=True)
    return path


def _load_json(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding='utf-8'))


def _extract_context_items(session: SharedContextSession, roles: set[str]) -> list[ContextItem]:
    items: list[ContextItem] = []
    for item in focused_context_items(session):
        if str(item.role or '') in roles:
            items.append(item)
    return items


def _load_shared_context_session(path: str | Path | None) -> tuple[SharedContextSession | None, Path]:
    if not path:
        return None, Path('')
    candidate = Path(path)
    if not candidate.exists():
        return None, candidate
    return load_shared_context_session(candidate), candidate


def _build_local_patch_summary(execution_trace: dict[str, Any]) -> LocalPatchSummary | None:
    patch = execution_trace.get('patch') or {}
    if not isinstance(patch, dict) or not patch:
        return None
    span = patch.get('span') or {}
    return LocalPatchSummary(
        file_path=str(patch.get('file_path') or ''),
        before_text=str(patch.get('before_text') or ''),
        after_text=str(patch.get('after_text') or ''),
        unified_diff=str(patch.get('unified_diff') or ''),
        absolute_start_line=int(span.get('start_line') or 0),
        absolute_end_line=int(span.get('end_line') or 0),
        metadata=dict(patch.get('metadata') or {}),
    )


def _materialize_fixed_workspace(selected_plan: InjectionPlanCandidate, execution_trace: dict[str, Any]) -> str:
    injected_workspace_raw = str(execution_trace.get('workspace_dir') or '')
    if not injected_workspace_raw:
        return ''
    injected_workspace_dir = Path(injected_workspace_raw)
    cache_dir = injected_workspace_dir.parent.parent
    fixed_dir = cache_dir / f"fixed_{_safe_fs_name(selected_plan.plan_id)}"
    if fixed_dir.exists():
        return str(fixed_dir)
    base_checkout_dir = Path(str(execution_trace.get('base_checkout_dir') or ''))
    if base_checkout_dir.exists():
        copy_workspace_tree(base_checkout_dir, fixed_dir)
        return str(fixed_dir)
    return ''


def _case_id(target_handle: TargetHandle, plan_id: str) -> str:
    digest = hashlib.sha1(f"{target_handle.instance_id}|{target_handle.method_target_id}|{plan_id}".encode('utf-8')).hexdigest()[:12]
    return f"tcase:{digest}"


def _compact(text: str) -> str:
    return re.sub(r'\s+', ' ', str(text or '')).strip()


def _append_unique(items: list[str], value: str) -> None:
    normalized = _compact(value)
    if normalized and normalized not in items:
        items.append(normalized)


def _build_trigger_recipe(
    selected_plan: InjectionPlanCandidate,
    target_handle: TargetHandle,
    patch_summary: LocalPatchSummary | None,
) -> TriggerRecipe | None:
    if patch_summary is None:
        return None

    method_signature = str(target_handle.method_signature or '')
    method_source = str(target_handle.method_source or '')
    before_text = str(patch_summary.before_text or '')
    after_text = str(patch_summary.after_text or '')
    behavior_delta = selected_plan.behavior_delta.to_dict() if selected_plan.behavior_delta is not None else {}
    mechanism_summary = ''
    if selected_plan.mechanism_intent is not None:
        mechanism_summary = str(selected_plan.mechanism_intent.summary or '')

    entry_conditions: list[str] = []
    required_input_shapes: list[str] = []
    likely_observables: list[str] = []
    anti_patterns: list[str] = []

    combined_text = ' '.join([method_signature, method_source, before_text, after_text])

    if 'stopAtNonOption' in combined_text:
        _append_unique(entry_conditions, 'Use the boolean parse overload intentionally. Prefer parser.parse(options, args, true) when you want to exercise the stopAtNonOption branch changed by this patch.')
        _append_unique(anti_patterns, 'Avoid parser.parse(options, args) if the patch only changes behavior when stopAtNonOption=true.')

    if 'burstToken' in method_signature or 'for (int i = 1; i < tokenLength; i' in method_source or 'token.charAt(i)' in method_source:
        _append_unique(required_input_shapes, 'Use at least one short-option token longer than 2 characters so parsing enters burstToken(...) instead of the 2-character option path.')
        _append_unique(anti_patterns, 'Avoid only length-2 tokens such as -z when the target behavior lives inside burstToken(...).')

    if 'process(token.substring(i))' in before_text or 'process(token.substring(i))' in after_text:
        _append_unique(likely_observables, 'Assert the exact trailing args sequence after the first non-option tail, not only whether an option exists.')

    if 'tokens.add(token.substring(i))' in after_text or 'tokens.add(token);' in after_text:
        _append_unique(likely_observables, 'Check whether literal token fragments are preserved in getArgs(), including content order and leading hyphens.')

    if 'token.substring(i + 1)' in before_text or 'token.substring(i + 1)' in after_text or 'token.substring(i)' in after_text:
        _append_unique(likely_observables, 'Check exact attached option value boundaries, for example VALUE vs tVALUE vs -tVALUE.')

    if 'currentOption.hasArg()' in before_text or 'currentOption.hasArg()' in after_text:
        _append_unique(entry_conditions, 'Exercise a path where currentOption state matters at the patched branch. Decide explicitly whether you need it to be null, arg-taking, or non-arg before the branch executes.')
        _append_unique(likely_observables, 'A useful kill may be a thrown NullPointerException/ParseException, but only if the candidate definitely reaches the patched branch.')

    if '!stopAtNonOption' in before_text or '!stopAtNonOption' in after_text:
        _append_unique(entry_conditions, 'Vary the parse(..., stopAtNonOption) flag deliberately. This patch changes a branch that depends on that boolean.')

    after_value = _compact((behavior_delta or {}).get('after_value') or '')
    before_value = _compact((behavior_delta or {}).get('before_value') or '')
    probe_observation = _compact(((behavior_delta or {}).get('probe') or {}).get('observation') or '')
    if before_value:
        _append_unique(likely_observables, f'Fixed-side expectation: {before_value}')
    if after_value:
        _append_unique(likely_observables, f'Injected-side expectation: {after_value}')
    if probe_observation:
        _append_unique(likely_observables, f'Probe hint: {probe_observation}')

    rationale_parts = []
    if mechanism_summary:
        rationale_parts.append(_compact(mechanism_summary))
    rationale_parts.append('Prefer candidates that satisfy the branch-entry conditions before strengthening assertions.')
    rationale = ' '.join(part for part in rationale_parts if part).strip()

    if not (entry_conditions or required_input_shapes or likely_observables or anti_patterns):
        return None

    anchor_lines = []
    for value in [patch_summary.absolute_start_line, patch_summary.absolute_end_line]:
        if value > 0 and value not in anchor_lines:
            anchor_lines.append(value)

    return TriggerRecipe(
        rationale=rationale,
        entry_conditions=entry_conditions,
        required_input_shapes=required_input_shapes,
        likely_observables=likely_observables,
        anti_patterns=anti_patterns,
        anchor_lines=anchor_lines,
    )


def build_tester_case_from_injector(
    *,
    selected_plan_path: str | Path,
    execution_trace_path: str | Path,
    output_root: str | Path | None = None,
    same_class_limit: int = 2,
    related_test_limit: int = 4,
    graph_limit: int = 4,
    retrieval_mode: str = 'agent_iterative',
    max_recall_rounds: int = 3,
    max_tools_per_round: int = 3,
    config_path: str | None = None,
    allow_agent_fallback: bool = True,
    shared_context_session_path: str | Path | None = None,
    reuse_shared_context: bool = True,
) -> tuple[TesterCase, Path]:
    selected_plan_payload = _load_json(selected_plan_path)
    execution_trace = _load_json(execution_trace_path)
    if execution_trace.get("final_status") == "rejected_semantic":
        raise ValueError("A semantically rejected injection cannot be used for test enhancement.")
    selected_plan = InjectionPlanCandidate.from_payload(dict(selected_plan_payload.get('plan') or {}))
    target_handle = selected_plan.target_handle

    session: SharedContextSession | None = None
    session_path = Path('')
    if reuse_shared_context:
        session, session_path = _load_shared_context_session(shared_context_session_path)
    if session is None:
        base = build_target_context_base(target_handle, output_root=output_root)
        session = build_shared_context_session(
            base,
            output_root=output_root,
            same_class_limit=same_class_limit,
            related_test_limit=related_test_limit,
            graph_limit=graph_limit,
            materialize_base=True,
            retrieval_mode=retrieval_mode,
            max_recall_rounds=max_recall_rounds,
            max_tools_per_round=max_tools_per_round,
            config_path=config_path,
            allow_agent_fallback=allow_agent_fallback,
        )
        session_path = materialize_shared_context_session(session, output_root=output_root)
    patch_summary = _build_local_patch_summary(execution_trace)
    trigger_recipe = _build_trigger_recipe(selected_plan, target_handle, patch_summary)
    fixed_workspace_dir = _materialize_fixed_workspace(selected_plan, execution_trace)
    mechanism_summary = ''
    if selected_plan.mechanism_intent is not None:
        mechanism_summary = str(selected_plan.mechanism_intent.summary or '')

    tester_case = TesterCase(
        schema_version='bugforge.tester.case.v1',
        case_id=_case_id(target_handle, selected_plan.plan_id),
        target_handle=target_handle,
        shared_context_session_path=str(session_path),
        shared_context_session=session.to_dict(),
        selected_plan_path=str(selected_plan_path),
        selected_plan=selected_plan,
        execution_trace_path=str(execution_trace_path),
        execution_trace=execution_trace,
        fixed_workspace_dir=fixed_workspace_dir,
        injected_workspace_dir=str(execution_trace.get('workspace_dir') or ''),
        mechanism_summary=mechanism_summary,
        target_method_source_no_comments='',
        target_method_summary='',
        mutgen_summary_meta={},
        initial_mutation_feedback={},
        initial_mutation_result={},
        behavior_delta=selected_plan.behavior_delta.to_dict() if selected_plan.behavior_delta is not None else None,
        local_patch_summary=patch_summary,
        trigger_recipe=trigger_recipe,
        related_tests=_extract_context_items(session, {'relevant_test'}),
        sibling_methods=_extract_context_items(session, {'sibling_method'}),
        cross_class_context=_extract_context_items(session, {'cross_class', 'cross_class_method', 'graph_neighbor', 'graph_subgoal'}),
        notes=[
            'baseline_max_rounds=5',
            'variant_max_rounds=5',
            'baseline_accept_condition=no_compile_error_no_runtime_error_no_assertion_failure',
            'variant_accept_condition=detect_injected_bug',
        ],
    )

    target_dir = tester_method_dir(target_handle, output_root=output_root)
    case_dir = target_dir / 'case'
    case_dir.mkdir(parents=True, exist_ok=True)
    case_path = case_dir / 'tester_case.json'
    write_json(case_path, tester_case.to_dict())
    return tester_case, case_path

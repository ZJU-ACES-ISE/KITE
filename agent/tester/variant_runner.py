from __future__ import annotations

import hashlib
import json
import re
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

from skill_library_v2.common import write_json

from .structured_generation import StructuredGenerationError, write_generation_artifacts

from agent.common import load_agent_config
from agent.injector.executor.compile_gate import build_defects4j_command, build_gate_env, resolve_defects4j_root, run_gate
from agent.workspace_copy import copy_workspace_tree

from .baseline_runner import (
    _no_candidate_feedback,
    _append_unique,
    _load_tester_case,
    _parse_failure_feedback,
    _read_failing_tests,
    _round_feedback_summary,
    _short_text,
    _write_candidate,
)
from .case_builder import tester_method_dir
from .prompt_compaction import compact_suite_memory
from .types import VariantRoundResult, VariantStrengtheningResult
from .variant_agent import TesterVariantAgent

AcceptanceGate = Callable[[str, str, Path], tuple[bool, dict[str, Any]]]


TIMEOUT_KILL_DISCRIMINATIVE_STATUSES = {'injected_test_timeout_kill', 'injected_test_timeout'}
INFRA_HANG_DISCRIMINATIVE_STATUSES = {'fixed_test_infra_hang', 'injected_test_infra_hang'}
KILL_DISCRIMINATIVE_STATUSES = {'candidate_kills_variant', *TIMEOUT_KILL_DISCRIMINATIVE_STATUSES}


def _is_kill_discriminative_status(status: str) -> bool:
    return str(status or '') in KILL_DISCRIMINATIVE_STATUSES


def _gate_metadata(gate: dict[str, Any] | None) -> dict[str, Any]:
    if not isinstance(gate, dict):
        return {}
    metadata = gate.get('metadata')
    return dict(metadata) if isinstance(metadata, dict) else {}


def _is_infra_timeout_gate(gate: dict[str, Any] | None) -> bool:
    if str((gate or {}).get('status') or '') != 'timeout':
        return False
    metadata = _gate_metadata(gate)
    timeout_scope = str(metadata.get('timeout_scope') or '')
    cleanup_ok = bool(metadata.get('timeout_cleanup_ok'))
    kill_strategy = str(metadata.get('timeout_kill_strategy') or '')
    if timeout_scope == 'process_group' and cleanup_ok and kill_strategy.startswith('process_group_'):
        return False
    return True


def _discriminative_outcome(status: str) -> str:
    normalized = str(status or '')
    if normalized == 'candidate_kills_variant':
        return 'behavioral_kill'
    if normalized in TIMEOUT_KILL_DISCRIMINATIVE_STATUSES:
        return 'timeout_kill'
    if normalized in INFRA_HANG_DISCRIMINATIVE_STATUSES:
        return 'infra_hang'
    return 'none'


def _is_effective_kill_status(status: str) -> bool:
    return _discriminative_outcome(status) in {'behavioral_kill', 'timeout_kill'}


def _has_infra_hang_only(*, baseline_probe: VariantRoundResult, rounds: list[VariantRoundResult]) -> bool:
    if _is_effective_kill_status(baseline_probe.discriminative_status):
        return False
    if any(_is_effective_kill_status(item.discriminative_status) for item in rounds):
        return False
    return _discriminative_outcome(baseline_probe.discriminative_status) == 'infra_hang' or any(
        _discriminative_outcome(item.discriminative_status) == 'infra_hang'
        for item in rounds
    )


def _is_retryable_variant_agent_failure(exc: Exception) -> bool:
    if not isinstance(exc, RuntimeError):
        return False
    return str(exc).startswith('tester_variant_agent_empty_or_invalid_response:')


def _load_baseline_result(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding='utf-8'))


def _read_text(path: str | Path) -> str:
    return Path(path).read_text(encoding='utf-8')


def _infer_selector(source: str) -> str:
    package_match = re.search(r'package\s+([A-Za-z0-9_.]+)\s*;', source)
    class_match = re.search(r'class\s+([A-Za-z0-9_]+)', source)
    method_match = re.search(r'public\s+void\s+([A-Za-z0-9_]+)\s*\(', source)
    if not (package_match and class_match and method_match):
        return ''
    return f"{package_match.group(1)}.{class_match.group(1)}::{method_match.group(1)}"


def _infer_test_class_name(source: str) -> str:
    package_match = re.search(r'package\s+([A-Za-z0-9_.]+)\s*;', source)
    class_match = re.search(r'class\s+([A-Za-z0-9_]+)', source)
    if not (package_match and class_match):
        return ''
    return f"{package_match.group(1)}.{class_match.group(1)}"


_FAILING_TESTS_COUNT_RE = re.compile(r'Failing tests:\s*(\d+)')


def _normalize_test_gate_status(gate: dict[str, Any]) -> dict[str, Any]:
    payload = dict(gate or {})
    status = str(payload.get('status') or '')
    if status == 'timeout':
        return payload
    text = '\n'.join(
        [
            str(payload.get('stdout_excerpt') or ''),
            str(payload.get('test_stdout') or ''),
            str(payload.get('failing_tests_text') or ''),
        ]
    )
    match = _FAILING_TESTS_COUNT_RE.search(text)
    if match and int(match.group(1)) > 0:
        payload['status'] = 'failed'
    return payload


def _infer_test_method_names(source: str) -> list[str]:
    names: list[str] = []
    patterns = [
        r'public\s+void\s+(test[A-Za-z0-9_]*)\s*\(',
        r'@Test(?:\s*\([^)]*\))?\s*(?:public\s+)?void\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(',
    ]
    for pattern in patterns:
        for match in re.finditer(pattern, source, flags=re.MULTILINE):
            name = match.group(1)
            if name not in names:
                names.append(name)
    return names


def _selectors_for_source(source: str, test_selector: str = '') -> list[str]:
    selector = str(test_selector or '').strip()
    if '#' in selector and '::' not in selector:
        selector = selector.replace('#', '::', 1)
    if '::' in selector:
        return [selector]
    class_name = selector or _infer_test_class_name(source)
    methods = _infer_test_method_names(source)
    if class_name and methods:
        return [f'{class_name}::{method}' for method in methods]
    # Defects4J -t expects Class::method. Passing only a class name yields
    # "Wrong format for single test" in older projects such as Jsoup.
    return []


def _relative_test_path_from_source(absolute_test_path: str | Path) -> str:
    text = str(absolute_test_path).replace('\\', '/')
    marker = '/src/test/'
    idx = text.find(marker)
    if idx >= 0:
        return 'src/test/' + text[idx + len(marker):]
    raise ValueError(f'unable_to_infer_relative_test_path:{absolute_test_path}')


def _merge_test_gates(test_gates: list[dict[str, Any]], *, selectors: list[str], workspace_dir: Path) -> dict[str, Any]:
    if not test_gates:
        return {}
    normalized_gates = [_normalize_test_gate_status(gate) for gate in test_gates]
    timed_out = [gate for gate in normalized_gates if str(gate.get('status') or '') == 'timeout']
    failed = [
        gate
        for gate in normalized_gates
        if str(gate.get('status') or '') not in {'passed', 'timeout'}
    ]
    merged = dict(timed_out[0] if timed_out else (failed[0] if failed else normalized_gates[-1]))
    if timed_out:
        merged['status'] = 'timeout'
    elif failed:
        merged['status'] = 'failed'
    else:
        merged['status'] = 'passed'
    merged['selectors'] = selectors
    merged['test_results'] = [
        {
            'selector': selector,
            'status': gate.get('status'),
            'stdout_excerpt': gate.get('stdout_excerpt'),
            'stderr_excerpt': gate.get('stderr_excerpt'),
            'failing_tests_text': gate.get('failing_tests_text'),
            'duration_seconds': gate.get('duration_seconds'),
        }
        for selector, gate in zip(selectors, normalized_gates)
    ]
    merged['cwd'] = str(workspace_dir)
    return merged


def _run_test_in_workspace(
    workspace_dir: Path,
    test_selectors: list[str],
    *,
    config_path: str | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    env = build_gate_env({})
    config = load_agent_config(config_path)
    test_timeout_seconds = int(config.get("defects4j_test_timeout_seconds") or 120)
    defects4j_root = resolve_defects4j_root({})
    compile_gate = run_gate(
        'compile',
        build_defects4j_command('compile', defects4j_root=defects4j_root),
        cwd=workspace_dir,
        env=env,
    )
    test_gate: dict[str, Any] = {}
    selectors = [selector for selector in test_selectors if selector]
    if compile_gate.status == 'passed' and selectors:
        test_gates: list[dict[str, Any]] = []
        for selector in selectors:
            result = run_gate(
                'variant_test',
                build_defects4j_command('test', '-t', selector, defects4j_root=defects4j_root),
                cwd=workspace_dir,
                env=env,
                timeout_seconds=test_timeout_seconds,
            )
            gate_payload = result.to_dict()
            gate_payload['failing_tests_text'] = _read_failing_tests(workspace_dir)
            test_gates.append(gate_payload)
        test_gate = _merge_test_gates(test_gates, selectors=selectors, workspace_dir=workspace_dir)
    return compile_gate.to_dict(), test_gate


def _copy_workspace(src_dir: str, dst_dir: Path) -> Path:
    raw_src = str(src_dir or '').strip()
    if not raw_src:
        raise RuntimeError('workspace_seed_missing')
    src = Path(raw_src)
    if not src.is_dir():
        raise RuntimeError(f'workspace_seed_not_found:{src}')
    if not (src / '.defects4j.config').exists():
        raise RuntimeError(f'workspace_seed_not_defects4j_checkout:{src}')
    resolved_src = src.resolve()
    resolved_dst = dst_dir.resolve()
    if resolved_src == resolved_dst or resolved_src in resolved_dst.parents:
        raise RuntimeError(f'refusing_recursive_workspace_copy:{resolved_src}->{resolved_dst}')
    if dst_dir.exists():
        shutil.rmtree(dst_dir)
    copy_workspace_tree(src, dst_dir)
    return dst_dir


def _classify_discriminative(
    *,
    fixed_compile: dict[str, Any],
    fixed_test: dict[str, Any],
    injected_compile: dict[str, Any],
    injected_test: dict[str, Any],
) -> str:
    if str(fixed_compile.get('status') or '') != 'passed':
        return 'fixed_compile_failed'
    fixed_test_status = str(fixed_test.get('status') or '') if fixed_test else ''
    injected_test_status = str(injected_test.get('status') or '') if injected_test else ''
    if fixed_test and fixed_test_status == 'timeout':
        return 'fixed_test_infra_hang' if _is_infra_timeout_gate(fixed_test) else 'fixed_test_timeout'
    if fixed_test and fixed_test_status != 'passed':
        return 'fixed_test_failed'
    if str(injected_compile.get('status') or '') != 'passed':
        return 'injected_compile_failed'
    if injected_test and injected_test_status == 'timeout':
        return 'injected_test_infra_hang' if _is_infra_timeout_gate(injected_test) else 'injected_test_timeout_kill'
    if injected_test and injected_test_status == 'failed':
        return 'candidate_kills_variant'
    if injected_test and fixed_test:
        if fixed_test_status == 'passed' and injected_test_status == 'passed':
            return 'nondiscriminative_pass_pass'
        if fixed_test_status == 'failed' and injected_test_status == 'failed':
            return 'invalid_fail_fail'
    return 'not_run'


def _execute_candidate(
    *,
    fixed_workspace_seed: str,
    injected_workspace_seed: str,
    relative_test_path: str,
    test_source: str,
    test_selector: str,
    variant_dir: Path,
    round_id: str,
    config_path: str | None = None,
    workspace_dir_root: str | Path | None = None,
) -> VariantRoundResult:
    workspace_base = Path(workspace_dir_root) if workspace_dir_root else variant_dir / 'workspaces'
    fixed_workspace_dir = _copy_workspace(fixed_workspace_seed, workspace_base / round_id / 'fixed')
    injected_workspace_dir = _copy_workspace(injected_workspace_seed, workspace_base / round_id / 'injected')
    fixed_candidate_path = _write_candidate(fixed_workspace_dir, relative_test_path, test_source)
    _write_candidate(injected_workspace_dir, relative_test_path, test_source)

    test_selectors = _selectors_for_source(test_source, test_selector)
    fixed_compile_gate, fixed_test_gate = _run_test_in_workspace(
        fixed_workspace_dir,
        test_selectors,
        config_path=config_path,
    )
    injected_compile_gate, injected_test_gate = _run_test_in_workspace(
        injected_workspace_dir,
        test_selectors,
        config_path=config_path,
    )
    discriminative_status = _classify_discriminative(
        fixed_compile=fixed_compile_gate,
        fixed_test=fixed_test_gate,
        injected_compile=injected_compile_gate,
        injected_test=injected_test_gate,
    )
    return VariantRoundResult(
        round_id=round_id,
        seed_test_path='',
        candidate_test_path=str(fixed_candidate_path),
        fixed_workspace_dir=str(fixed_workspace_dir),
        injected_workspace_dir=str(injected_workspace_dir),
        fixed_compile_status=str(fixed_compile_gate.get('status') or 'not_run'),
        fixed_test_status=str(fixed_test_gate.get('status') or 'not_run') if fixed_test_gate else 'not_run',
        injected_compile_status=str(injected_compile_gate.get('status') or 'not_run'),
        injected_test_status=str(injected_test_gate.get('status') or 'not_run') if injected_test_gate else 'not_run',
        discriminative_status=discriminative_status,
        fixed_compile_gate=fixed_compile_gate,
        fixed_test_gate=fixed_test_gate,
        injected_compile_gate=injected_compile_gate,
        injected_test_gate=injected_test_gate,
    )


def _normalize_loop_mode(loop_mode: str) -> str:
    normalized = str(loop_mode or 'episode_repair').strip().lower()
    if normalized not in {'episode_repair', 'legacy', 'stateless'}:
        raise ValueError(f'unsupported_tester_loop_mode:{loop_mode}')
    return normalized


def _plan_summary(tester_case: Any) -> dict[str, Any]:
    plan = tester_case.selected_plan
    return {
        'plan_id': str(getattr(plan, 'plan_id', '') or ''),
        'skill_id': str(getattr(plan, 'skill_id', '') or ''),
        'mechanism_summary': str(tester_case.mechanism_summary or ''),
        'behavior_delta': tester_case.behavior_delta or {},
    }


def _variant_round_summary(result: VariantRoundResult) -> dict[str, Any]:
    return {
        'round_id': result.round_id,
        'candidate_test_path': result.candidate_test_path,
        'fixed_compile_status': result.fixed_compile_status,
        'fixed_test_status': result.fixed_test_status,
        'injected_compile_status': result.injected_compile_status,
        'injected_test_status': result.injected_test_status,
        'discriminative_status': result.discriminative_status,
        'discriminative_outcome': _discriminative_outcome(result.discriminative_status),
        'issues': list(result.issues),
        'notes': list(result.notes),
    }


def _gate_feedback_summary(
    *,
    fixed_feedback: dict[str, Any],
    injected_feedback: dict[str, Any],
    history_gate: dict[str, Any] | None = None,
) -> dict[str, Any]:
    summary = {
        'fixed_feedback': _round_feedback_summary(fixed_feedback),
        'injected_feedback': _round_feedback_summary(injected_feedback),
    }
    if history_gate:
        summary['history_regression_gate'] = {
            'status': history_gate.get('status'),
            'checked_history_count': history_gate.get('checked_history_count'),
            'failed_history_count': history_gate.get('failed_history_count'),
            'failed_history_plan_ids': history_gate.get('failed_history_plan_ids') or [],
        }
    return summary


def _new_variant_episode_state(
    tester_case: Any,
    *,
    max_rounds: int,
    baseline_probe: VariantRoundResult,
    suite_memory: dict[str, Any] | None,
) -> dict[str, Any]:
    target = tester_case.target_handle
    return {
        'schema_version': 'bugforge.tester.variant_episode_state.v1',
        'episode_id': f"variant:{tester_case.selected_plan.plan_id}",
        'max_rounds': int(max_rounds),
        'target': {
            'instance_id': target.instance_id,
            'method_target_id': target.method_target_id,
            'file_path': target.file_path,
            'class_name': target.class_name,
            'method_signature': target.method_signature,
        },
        'plan': _plan_summary(tester_case),
        'generation_policy': {
            'round_01': 'strengthen_existing_suite',
            'round_02_plus': 'repair_strengthened_candidate',
            'accept_condition': [
                'fixed_compile_pass',
                'fixed_test_pass',
                'injected_test_fail',
                'history_regression_pass',
            ],
        },
        'baseline_probe': _variant_round_summary(baseline_probe),
        'suite_memory_summary': _suite_memory_summary(suite_memory or {}),
        'current_candidate': {},
        'best_candidate': {},
        'round_history': [],
        'cumulative_constraints': [
            'Keep one canonical Java test file and one canonical test class.',
            'Repair the previous candidate within this plan episode instead of starting over.',
            'Do not reintroduce APIs or symbols that failed compilation in prior rounds.',
            'If fixed-side feedback reports expected/actual mismatch, treat fixed_actual as ground truth.',
            'If the candidate passes both fixed and injected workspaces, preserve fixed-valid assertions and change inputs to hit the injected patch harder.',
        ],
        'forbidden_symbols': [],
        'fixed_observed_behaviors': [],
        'last_gate_feedback': {},
    }


def _suite_memory_summary(suite_memory: dict[str, Any]) -> dict[str, Any]:
    return compact_suite_memory(suite_memory)


def _variant_episode_memory_for_prompt(
    episode_state: dict[str, Any],
    *,
    current_candidate_source: str,
) -> dict[str, Any]:
    history = list(episode_state.get('round_history') or [])
    current_candidate = dict(episode_state.get('current_candidate') or {})
    latest_history = dict(history[-1]) if history else {}
    dynamic_constraints = list(episode_state.get('cumulative_constraints') or [])[5:]
    return {
        'episode_id': episode_state.get('episode_id', ''),
        'loop_mode': episode_state.get('loop_mode', 'episode_repair'),
        'candidate_sha256': (
            hashlib.sha256(current_candidate_source.encode('utf-8')).hexdigest()
            if current_candidate_source
            else ''
        ),
        'current_status': {
            key: current_candidate.get(key)
            for key in (
                'round_id',
                'fixed_compile_status',
                'fixed_test_status',
                'injected_compile_status',
                'injected_test_status',
                'discriminative_status',
            )
        },
        'latest_delta': {
            'round_id': latest_history.get('round_id'),
            'generation_mode': latest_history.get('generation_mode'),
            'discriminative_status': latest_history.get('discriminative_status'),
        },
        'new_constraints': dynamic_constraints[-4:],
        'forbidden_symbols': list(episode_state.get('forbidden_symbols') or [])[:12],
        'fixed_observed_behaviors': [
            {
                'expected': item.get('agent_expected') or item.get('expected'),
                'actual': item.get('fixed_actual') or item.get('actual'),
            }
            for item in list(episode_state.get('fixed_observed_behaviors') or [])[:4]
            if isinstance(item, dict)
        ],
    }


def _variant_candidate_rank(result: VariantRoundResult) -> int:
    if _is_kill_discriminative_status(result.discriminative_status):
        return 5
    if (
        result.fixed_compile_status == 'passed'
        and result.fixed_test_status == 'passed'
        and result.injected_compile_status == 'passed'
        and result.injected_test_status == 'passed'
    ):
        return 4
    if result.fixed_compile_status == 'passed' and result.fixed_test_status == 'passed':
        return 3
    if result.fixed_compile_status == 'passed':
        return 2
    if result.candidate_test_path:
        return 1
    return 0


def _update_variant_episode_state(
    episode_state: dict[str, Any],
    *,
    round_id: str,
    generation_mode: str,
    result: VariantRoundResult,
    candidate_source: str,
    fixed_feedback: dict[str, Any],
    injected_feedback: dict[str, Any],
    history_gate: dict[str, Any] | None = None,
) -> None:
    feedback_summary = _gate_feedback_summary(
        fixed_feedback=fixed_feedback,
        injected_feedback=injected_feedback,
        history_gate=history_gate,
    )
    for source in (feedback_summary['fixed_feedback'], feedback_summary['injected_feedback']):
        for symbol in source.get('forbidden_symbols') or []:
            _append_unique(episode_state['forbidden_symbols'], symbol)
        for category in source.get('compile_failure_categories') or []:
            if category == 'incomplete_java_test_class':
                _append_unique(
                    episode_state['cumulative_constraints'],
                    'A prior candidate was not a complete Java class; keep package/import/class wrapper in all future rounds.',
                )
            if category == 'unavailable_symbol':
                _append_unique(
                    episode_state['cumulative_constraints'],
                    'A prior candidate used unavailable symbols; use only APIs visible in provided context or existing tests.',
                )
    for observed in feedback_summary['fixed_feedback'].get('fixed_observed_behavior') or []:
        _append_unique(episode_state['fixed_observed_behaviors'], observed)
    if feedback_summary['fixed_feedback'].get('fixed_observed_behavior'):
        _append_unique(
            episode_state['cumulative_constraints'],
            'A prior fixed-version assertion failed; do not keep the old expected value when fixed_actual is known.',
        )
    if result.discriminative_status == 'nondiscriminative_pass_pass':
        _append_unique(
            episode_state['cumulative_constraints'],
            'A prior candidate passed both fixed and injected workspaces; preserve fixed-valid assertions and strengthen the input/observable around the local patch.',
        )
    if history_gate and str(history_gate.get('status') or '') != 'passed':
        _append_unique(
            episode_state['cumulative_constraints'],
            'A prior candidate killed the current variant but failed history regression; preserve every previously killed plan in the canonical suite.',
        )

    episode_state['current_candidate'] = {
        **_variant_round_summary(result),
        'generation_mode': generation_mode,
        'source_excerpt': _short_text(candidate_source, 1200),
    }
    current_best = episode_state.get('best_candidate') or {}
    if _variant_candidate_rank(result) >= int(current_best.get('rank') or 0):
        episode_state['best_candidate'] = {
            'rank': _variant_candidate_rank(result),
            **_variant_round_summary(result),
            'generation_mode': generation_mode,
            'source_excerpt': _short_text(candidate_source, 1200),
        }
    episode_state['last_gate_feedback'] = feedback_summary
    episode_state['round_history'].append(
        {
            **_variant_round_summary(result),
            'generation_mode': generation_mode,
            'feedback_summary': feedback_summary,
        }
    )


def _recover_history_regression(*, tester_case, baseline_source, candidate_source, executed,
        acceptance_gate, fixed_seed, injected_seed, relative_test_path, class_selector,
        effective_variant_dir, round_id, config_path, variant_workspace_root):
    return None


def _prepare_variant_memory(*, tester_case, memory, accepted_source, loop_mode):
    return memory


def _append_recovery_feedback(*, tester_case, feedback, round_dir):
    return feedback


def run_tester_variant_seeded(
    tester_case_path: str | Path,
    *,
    seed_test_path: str | Path,
    output_root: str | Path | None = None,
    max_rounds: int = 5,
    config_path: str | None = None,
    variant_dir: str | Path | None = None,
    locked_relative_test_path: str = '',
    locked_test_class_name: str = '',
    locked_test_selector: str = '',
    acceptance_gate: AcceptanceGate | None = None,
    loop_mode: str = 'episode_repair',
    suite_memory: dict[str, Any] | None = None,
    workspace_root: str | Path | None = None,
) -> tuple[VariantStrengtheningResult, Path]:
    tester_case = _load_tester_case(tester_case_path)
    normalized_loop_mode = _normalize_loop_mode(loop_mode)

    baseline_test_path = str(seed_test_path)
    if not baseline_test_path:
        raise RuntimeError('seed_test_path_missing')
    baseline_source = _read_text(baseline_test_path)
    class_name = locked_test_class_name or _infer_test_class_name(baseline_source)
    if not class_name:
        raise RuntimeError('baseline_class_inference_failed')
    class_selector = locked_test_selector or class_name

    fixed_seed = str(tester_case.fixed_workspace_dir or '')
    injected_seed = str(tester_case.injected_workspace_dir or '')
    if not fixed_seed or not injected_seed:
        raise RuntimeError('tester_case_missing_workspace_seed')

    target_dir = tester_method_dir(tester_case.target_handle, output_root=output_root)
    effective_variant_dir = Path(variant_dir) if variant_dir else (target_dir / 'variants' / tester_case.selected_plan.plan_id.replace(':', '_'))
    effective_variant_dir.mkdir(parents=True, exist_ok=True)
    variant_workspace_root = None
    if workspace_root:
        variant_key = hashlib.sha1(str(effective_variant_dir).encode('utf-8')).hexdigest()[:16]
        variant_workspace_root = Path(workspace_root) / 'variant_workspaces' / variant_key
        variant_workspace_root.mkdir(parents=True, exist_ok=True)

    relative_test_path = locked_relative_test_path or _relative_test_path_from_source(baseline_test_path)

    baseline_probe = _execute_candidate(
        fixed_workspace_seed=fixed_seed,
        injected_workspace_seed=injected_seed,
        relative_test_path=relative_test_path,
        test_source=baseline_source,
        test_selector=class_selector,
        variant_dir=effective_variant_dir,
        round_id='baseline_probe',
        config_path=config_path,
        workspace_dir_root=variant_workspace_root,
    )
    write_json(effective_variant_dir / 'baseline_probe_result.json', baseline_probe.to_dict())

    episode_state_path = effective_variant_dir / 'variant_episode_state.json'
    episode_state = _new_variant_episode_state(
        tester_case,
        max_rounds=max_rounds,
        baseline_probe=baseline_probe,
        suite_memory=suite_memory or {},
    )
    episode_state['loop_mode'] = normalized_loop_mode
    write_json(episode_state_path, episode_state)

    baseline_history_gate: dict[str, Any] = {}
    if _is_kill_discriminative_status(baseline_probe.discriminative_status):
        gate_accepted = True
        if acceptance_gate is not None:
            gate_accepted, baseline_history_gate = acceptance_gate(
                baseline_source,
                'baseline_probe',
                effective_variant_dir / 'baseline_probe_history_regression_gate.json',
            )
        if not gate_accepted:
            baseline_probe.issues.append('history_regression_failed')
            baseline_probe.notes.append('baseline seed kills current variant but loses a historical kill')
            write_json(effective_variant_dir / 'baseline_probe_result.json', baseline_probe.to_dict())
        else:
            if baseline_history_gate:
                baseline_probe.notes.append('history_regression_passed')
                write_json(effective_variant_dir / 'baseline_probe_result.json', baseline_probe.to_dict())
            result = VariantStrengtheningResult(
                plan_id=tester_case.selected_plan.plan_id,
                status='killed_by_baseline',
                max_rounds=max_rounds,
                completed_rounds=0,
                accepted_round_id='baseline_probe',
                accepted_test_path=baseline_probe.candidate_test_path,
                variant_killed=True,
                effective_kill=_is_effective_kill_status(baseline_probe.discriminative_status),
                infra_timeout_only=False,
                accepted_discriminative_status=baseline_probe.discriminative_status,
                rounds=[],
            )
            result_path = effective_variant_dir / 'variant_result.json'
            episode_state['status'] = 'killed_by_baseline'
            episode_state['accepted_round_id'] = 'baseline_probe'
            episode_state['accepted_test_path'] = baseline_probe.candidate_test_path
            if baseline_history_gate:
                episode_state['baseline_probe_history_regression_gate'] = baseline_history_gate
            write_json(episode_state_path, episode_state)
            write_json(result_path, result.to_dict())
            return result, result_path

    agent = TesterVariantAgent(config_path=config_path)
    previous_source = baseline_source
    previous_feedback = {
        'baseline_probe': baseline_probe.to_dict(),
        'fixed_feedback': _parse_failure_feedback(baseline_probe.fixed_compile_gate, baseline_probe.fixed_test_gate),
        'injected_feedback': _parse_failure_feedback(baseline_probe.injected_compile_gate, baseline_probe.injected_test_gate),
        'behavior_delta': tester_case.behavior_delta or {},
    }
    if baseline_history_gate:
        previous_feedback['history_regression_gate'] = baseline_history_gate

    rounds: list[VariantRoundResult] = []

    for round_index in range(1, max(int(max_rounds), 1) + 1):
        round_id = f'round_{round_index:02d}'
        round_dir = effective_variant_dir / round_id
        round_dir.mkdir(parents=True, exist_ok=True)
        use_episode_repair = normalized_loop_mode == 'episode_repair'
        use_legacy = normalized_loop_mode == 'legacy'
        if use_episode_repair:
            generation_mode = 'strengthen_existing_suite' if round_index == 1 else 'repair_strengthened_candidate'
            prompt_candidate_source = previous_source
            prompt_previous_feedback = previous_feedback
            variant_episode_memory = _variant_episode_memory_for_prompt(
                episode_state,
                current_candidate_source=previous_source,
            )
            prompt_suite_memory = _suite_memory_summary(suite_memory or {})
        elif use_legacy:
            generation_mode = 'legacy_strengthen_iteration'
            prompt_candidate_source = previous_source
            prompt_previous_feedback = previous_feedback
            variant_episode_memory = {
                'episode_id': episode_state.get('episode_id', ''),
                'loop_mode': 'legacy',
                'ablation_note': 'Legacy loop: only previous candidate source and previous feedback are visible; cumulative episode memory is hidden.',
            }
            prompt_suite_memory = {
                'loop_mode': 'legacy',
                'ablation_note': 'Suite-level cumulative memory is hidden in legacy mode.',
            }
        else:
            generation_mode = 'stateless_strengthen_attempt'
            prompt_candidate_source = baseline_source
            prompt_previous_feedback = {}
            variant_episode_memory = {
                'episode_id': episode_state.get('episode_id', ''),
                'loop_mode': 'stateless',
                'ablation_note': 'Stateless ablation: previous source, feedback, cumulative memory, and suite memory are intentionally hidden.',
            }
            prompt_suite_memory = {
                'loop_mode': 'stateless',
                'ablation_note': 'Suite-level cumulative memory is hidden in stateless mode.',
            }

        prompt_suite_memory = _prepare_variant_memory(tester_case=tester_case, memory=prompt_suite_memory,
            accepted_source=baseline_source, loop_mode=normalized_loop_mode)
        try:
            response, meta = agent.generate(
                tester_case,
                round_index=round_index,
                generation_mode=generation_mode,
                candidate_source=prompt_candidate_source,
                previous_feedback=prompt_previous_feedback,
                variant_episode_memory=variant_episode_memory,
                suite_memory=prompt_suite_memory,
                locked_test_file_path=relative_test_path,
                locked_test_class_name=class_name,
                locked_test_selector=class_selector,
            )
        except Exception as exc:
            metadata = getattr(exc, "agent_meta", None)
            if isinstance(metadata, dict):
                write_generation_artifacts(round_dir, metadata)
            if not _is_retryable_variant_agent_failure(exc):
                raise
            if not isinstance(metadata, dict):
                write_json(round_dir / 'agent_meta.json', {
                    'status': 'retryable_failure', 'generation_mode': generation_mode, 'error': str(exc),
                })
            result = VariantRoundResult(round_id=round_id, seed_test_path=baseline_test_path)
            result.issues.append('agent_retryable_failure')
            result.notes.append(str(exc))
            result.discriminative_status = 'agent_retryable_failure'
            rounds.append(result)
            write_json(round_dir / 'round_result.json', result.to_dict())
            _update_variant_episode_state(
                episode_state,
                round_id=round_id,
                generation_mode=generation_mode,
                result=result,
                candidate_source='',
                fixed_feedback={},
                injected_feedback={},
            )
            episode_state['status'] = 'degraded_agent_retryable'
            episode_state['accepted_round_id'] = ''
            episode_state['accepted_test_path'] = ''
            write_json(episode_state_path, episode_state)
            result_obj = VariantStrengtheningResult(
                plan_id=tester_case.selected_plan.plan_id,
                status='degraded_agent_retryable',
                max_rounds=max_rounds,
                completed_rounds=len(rounds),
                accepted_round_id='',
                accepted_test_path='',
                variant_killed=False,
                effective_kill=False,
                infra_timeout_only=False,
                accepted_discriminative_status='',
                rounds=rounds,
            )
            result_path = effective_variant_dir / 'variant_result.json'
            write_json(result_path, result_obj.to_dict())
            return result_obj, result_path
        write_generation_artifacts(round_dir, meta)

        result = VariantRoundResult(round_id=round_id, seed_test_path=baseline_test_path)
        if not response.should_accept or response.candidate is None:
            result.issues.append('agent_returned_no_candidate')
            result.discriminative_status = 'agent_no_candidate'
            rounds.append(result)
            previous_feedback = _no_candidate_feedback(tester_case=tester_case, previous_feedback=previous_feedback, response=response)
            _update_variant_episode_state(
                episode_state,
                round_id=round_id,
                generation_mode=generation_mode,
                result=result,
                candidate_source='',
                fixed_feedback={},
                injected_feedback={},
            )
            write_json(episode_state_path, episode_state)
            continue

        candidate_source = response.candidate.test_source
        executed = _execute_candidate(
            fixed_workspace_seed=fixed_seed,
            injected_workspace_seed=injected_seed,
            relative_test_path=relative_test_path,
            test_source=candidate_source,
            test_selector=class_selector,
            variant_dir=effective_variant_dir,
            round_id=round_id,
            config_path=config_path,
            workspace_dir_root=variant_workspace_root,
        )
        executed.seed_test_path = baseline_test_path
        rounds.append(executed)
        write_json(round_dir / 'round_result.json', executed.to_dict())

        history_gate: dict[str, Any] = {}
        if _is_kill_discriminative_status(executed.discriminative_status):
            gate_accepted = True
            if acceptance_gate is not None:
                gate_accepted, history_gate = acceptance_gate(
                    candidate_source,
                    round_id,
                    round_dir / 'history_regression_gate.json',
                )
            if not gate_accepted and history_gate.get('status') == 'failed' and int(history_gate.get('failed_history_count') or 0) > 0:
                recovered = _recover_history_regression(tester_case=tester_case,
                    baseline_source=baseline_source, candidate_source=candidate_source, executed=executed,
                    acceptance_gate=acceptance_gate, fixed_seed=fixed_seed, injected_seed=injected_seed,
                    relative_test_path=relative_test_path, class_selector=class_selector,
                    effective_variant_dir=effective_variant_dir, round_id=round_id,
                    config_path=config_path, variant_workspace_root=variant_workspace_root)
                if recovered is not None:
                    candidate_source, executed, history_gate = recovered
                    executed.seed_test_path = baseline_test_path
                    rounds[-1] = executed
                    gate_accepted = True
            if gate_accepted:
                if history_gate:
                    executed.notes.append('history_regression_passed')
                    write_json(round_dir / 'round_result.json', executed.to_dict())
                accepted_fixed_feedback = _parse_failure_feedback(executed.fixed_compile_gate, executed.fixed_test_gate)
                accepted_injected_feedback = _parse_failure_feedback(
                    executed.injected_compile_gate,
                    executed.injected_test_gate,
                )
                _update_variant_episode_state(
                    episode_state,
                    round_id=round_id,
                    generation_mode=generation_mode,
                    result=executed,
                    candidate_source=candidate_source,
                    fixed_feedback=accepted_fixed_feedback,
                    injected_feedback=accepted_injected_feedback,
                    history_gate=history_gate,
                )
                result_obj = VariantStrengtheningResult(
                    plan_id=tester_case.selected_plan.plan_id,
                    status='accepted_strengthened_test',
                    max_rounds=max_rounds,
                    completed_rounds=round_index,
                    accepted_round_id=round_id,
                    accepted_test_path=executed.candidate_test_path,
                    variant_killed=True,
                    effective_kill=_is_effective_kill_status(executed.discriminative_status),
                    infra_timeout_only=False,
                    accepted_discriminative_status=executed.discriminative_status,
                    rounds=rounds,
                )
                result_path = effective_variant_dir / 'variant_result.json'
                episode_state['status'] = 'accepted_strengthened_test'
                episode_state['accepted_round_id'] = round_id
                episode_state['accepted_test_path'] = executed.candidate_test_path
                write_json(episode_state_path, episode_state)
                write_json(result_path, result_obj.to_dict())
                return result_obj, result_path

            executed.issues.append('history_regression_failed')
            executed.notes.append('candidate kills current variant but loses a historical kill')
            write_json(round_dir / 'round_result.json', executed.to_dict())

        previous_source = candidate_source
        previous_feedback = {
            'last_round': executed.to_dict(),
            'fixed_feedback': _parse_failure_feedback(executed.fixed_compile_gate, executed.fixed_test_gate),
            'injected_feedback': _parse_failure_feedback(executed.injected_compile_gate, executed.injected_test_gate),
        }
        if history_gate:
            previous_feedback['history_regression_gate'] = history_gate
        previous_feedback = _append_recovery_feedback(tester_case=tester_case, feedback=previous_feedback, round_dir=round_dir)
        _update_variant_episode_state(
            episode_state,
            round_id=round_id,
            generation_mode=generation_mode,
            result=executed,
            candidate_source=candidate_source,
            fixed_feedback=previous_feedback['fixed_feedback'],
            injected_feedback=previous_feedback['injected_feedback'],
            history_gate=history_gate,
        )
        write_json(episode_state_path, episode_state)

    result = VariantStrengtheningResult(
        plan_id=tester_case.selected_plan.plan_id,
        status='exhausted_without_kill',
        max_rounds=max_rounds,
        completed_rounds=len(rounds),
        accepted_round_id='',
        accepted_test_path='',
        variant_killed=False,
        effective_kill=False,
        infra_timeout_only=_has_infra_hang_only(baseline_probe=baseline_probe, rounds=rounds),
        accepted_discriminative_status='',
        rounds=rounds,
    )
    result_path = effective_variant_dir / 'variant_result.json'
    episode_state['status'] = 'exhausted_without_kill'
    episode_state['accepted_round_id'] = ''
    episode_state['accepted_test_path'] = ''
    write_json(episode_state_path, episode_state)
    write_json(result_path, result.to_dict())
    return result, result_path


def run_tester_variant(
    tester_case_path: str | Path,
    baseline_result_path: str | Path,
    *,
    output_root: str | Path | None = None,
    max_rounds: int = 5,
    config_path: str | None = None,
    loop_mode: str = 'episode_repair',
    suite_memory: dict[str, Any] | None = None,
) -> tuple[VariantStrengtheningResult, Path]:
    baseline_result = _load_baseline_result(baseline_result_path)
    if str(baseline_result.get('status') or '') != 'accepted':
        raise RuntimeError(f'baseline_not_accepted:{baseline_result_path}')

    baseline_test_path = str(baseline_result.get('accepted_test_path') or '')
    if not baseline_test_path:
        raise RuntimeError('baseline_missing_accepted_test_path')
    return run_tester_variant_seeded(
        tester_case_path,
        seed_test_path=baseline_test_path,
        output_root=output_root,
        max_rounds=max_rounds,
        config_path=config_path,
        loop_mode=loop_mode,
        suite_memory=suite_memory,
    )

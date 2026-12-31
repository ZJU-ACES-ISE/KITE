from __future__ import annotations

import hashlib
import json
import re
import shutil
from pathlib import Path
from typing import Any

from skill_library_v2.common import write_json

from agent.common import load_agent_config
from agent.injector.executor.compile_gate import build_defects4j_command, build_gate_env, resolve_defects4j_root, run_gate
from agent.target_context.types import SharedContextSession
from agent.workspace_copy import copy_workspace_tree

from .baseline_agent import TesterBaselineAgent
from .structured_generation import StructuredGenerationError, write_generation_artifacts
from .case_builder import _load_json, tester_method_dir
from .mutgen_guidance import classify_repair_guideline
from .types import BaselineGenerationResult, BaselineRoundResult, TesterCase, TriggerRecipe


def _no_candidate_feedback(*, tester_case, previous_feedback, response):
    return {'agent_issue': 'no_candidate'}


def _load_tester_case(path: str | Path) -> TesterCase:
    payload = _load_json(path)
    from agent.injector.phase2_types import InjectionPlanCandidate
    from agent.injector.types import ContextItem, TargetHandle
    from .types import LocalPatchSummary

    from agent.target_context.types import SHARED_SESSION_SCHEMA

    session = payload.get('shared_context_session') or {}
    if (session or payload.get('related_tests')) and session.get('schema_version') != SHARED_SESSION_SCHEMA:
        raise ValueError('Incompatible test context. Regenerate the tester case.')
    patch = payload.get('local_patch_summary') or None
    patch_obj = LocalPatchSummary(**patch) if isinstance(patch, dict) else None
    trigger_payload = payload.get('trigger_recipe') or None
    trigger_obj = TriggerRecipe(**trigger_payload) if isinstance(trigger_payload, dict) else None
    return TesterCase(
        schema_version=str(payload.get('schema_version') or ''),
        case_id=str(payload.get('case_id') or ''),
        target_handle=TargetHandle.from_payload(dict(payload.get('target_handle') or {})),
        shared_context_session_path=str(payload.get('shared_context_session_path') or ''),
        shared_context_session=dict(payload.get('shared_context_session') or {}),
        selected_plan_path=str(payload.get('selected_plan_path') or ''),
        selected_plan=InjectionPlanCandidate.from_payload(dict(payload.get('selected_plan') or {})),
        execution_trace_path=str(payload.get('execution_trace_path') or ''),
        execution_trace=dict(payload.get('execution_trace') or {}),
        fixed_workspace_dir=str(payload.get('fixed_workspace_dir') or ''),
        injected_workspace_dir=str(payload.get('injected_workspace_dir') or ''),
        mechanism_summary=str(payload.get('mechanism_summary') or ''),
        target_method_source_no_comments=str(payload.get('target_method_source_no_comments') or ''),
        target_method_summary=str(payload.get('target_method_summary') or ''),
        mutgen_summary_meta=dict(payload.get('mutgen_summary_meta') or {}),
        initial_mutation_feedback=dict(payload.get('initial_mutation_feedback') or {}),
        initial_mutation_result=dict(payload.get('initial_mutation_result') or {}),
        coverage_guidance=dict(payload.get('coverage_guidance') or {}),
        behavior_delta=dict(payload.get('behavior_delta') or {}) or None,
        local_patch_summary=patch_obj,
        trigger_recipe=trigger_obj,
        related_tests=[ContextItem(**item) for item in payload.get('related_tests') or []],
        sibling_methods=[ContextItem(**item) for item in payload.get('sibling_methods') or []],
        cross_class_context=[ContextItem(**item) for item in payload.get('cross_class_context') or []],
        notes=[str(item) for item in payload.get('notes') or []],
    )


def _relative_test_path(tester_case: TesterCase) -> str:
    package_root = tester_case.target_handle.class_name.replace('.', '/').rsplit('/', 1)[0]
    package_path = f"src/test/{package_root}"
    simple_class = tester_case.target_handle.class_name.split('.')[-1]
    return f"{package_path}/BugForge{simple_class}BaselineTest.java"


def _read_failing_tests(cwd: str | Path | None) -> str:
    if not cwd:
        return ''
    path = Path(cwd) / 'failing_tests'
    if not path.exists():
        return ''
    text = path.read_text(encoding='utf-8', errors='replace')
    if len(text) <= 6000:
        return text
    # JUnit assertion details live at the top of Defects4J failing_tests;
    # the tail is often only Ant stack frames and is not actionable feedback.
    return text[:4000] + '\n...<truncated middle>...\n' + text[-2000:]


def _classify_failure_signal(text: str) -> list[str]:
    signals: list[str] = []
    haystack = str(text or '')
    checks = [
        ('AssertionFailedError', 'assertion_failed'),
        ('ComparisonFailure', 'comparison_failed'),
        ('NullPointerException', 'null_pointer_exception'),
        ('ParseException', 'parse_exception'),
        ('UnrecognizedOptionException', 'unrecognized_option_exception'),
        ('MissingOptionException', 'missing_option_exception'),
        ('MissingArgumentException', 'missing_argument_exception'),
    ]
    for needle, label in checks:
        if needle in haystack and label not in signals:
            signals.append(label)
    return signals


def _extract_expected_actual_pairs(text: str) -> list[dict[str, str]]:
    import re

    pairs: list[dict[str, str]] = []
    patterns = [
        r'expected:<(?P<expected>.*?)> but was:<(?P<actual>.*?)>',
        r'expected:\s*<(?P<expected>.*?)>\s*but was:\s*<(?P<actual>.*?)>',
    ]
    for pattern in patterns:
        for match in re.finditer(pattern, str(text or ''), flags=re.DOTALL):
            pair = {
                'expected': match.group('expected')[:500],
                'actual': match.group('actual')[:500],
            }
            if pair not in pairs:
                pairs.append(pair)
            if len(pairs) >= 4:
                return pairs
    return pairs


def _append_unique(items: list[Any], value: Any) -> None:
    if value not in items:
        items.append(value)


def _short_text(text: str, limit: int = 4000) -> str:
    raw = str(text or '')
    if len(raw) <= limit:
        return raw
    head = max(limit // 2, 1)
    tail = max(limit - head, 1)
    return raw[:head] + '\n...<truncated>...\n' + raw[-tail:]


def _extract_forbidden_symbols(text: str) -> list[str]:
    symbols: list[str] = []
    raw = str(text or '')
    patterns = [
        r'symbol:\s+method\s+([A-Za-z_][A-Za-z0-9_$]*\s*\([^)]*\))',
        r'symbol:\s+class\s+([A-Za-z_][A-Za-z0-9_.$<>]*)',
        r'symbol:\s+variable\s+([A-Za-z_][A-Za-z0-9_$]*)',
    ]
    for pattern in patterns:
        for match in re.finditer(pattern, raw):
            symbol = re.sub(r'\s+', '', match.group(1).strip())
            _append_unique(symbols, symbol)
    return symbols[:12]


def _extract_compile_error_summary(text: str) -> list[str]:
    raw_lines = str(text or '').splitlines()
    summary: list[str] = []
    for index, line in enumerate(raw_lines):
        lowered = line.lower()
        if (
            ' error:' in lowered
            or 'cannot find symbol' in lowered
            or 'class, interface, or enum expected' in lowered
            or 'no suitable method' in lowered
        ):
            for offset in range(index, min(index + 4, len(raw_lines))):
                cleaned = raw_lines[offset].strip()
                if cleaned:
                    _append_unique(summary, cleaned[:500])
    return summary[:12]


def _classify_compile_feedback(text: str) -> list[str]:
    raw = str(text or '')
    categories: list[str] = []
    if 'class, interface, or enum expected' in raw:
        categories.append('incomplete_java_test_class')
    if 'cannot find symbol' in raw:
        categories.append('unavailable_symbol')
    if 'no suitable method' in raw:
        categories.append('method_signature_mismatch')
    return categories


def _extract_failing_selectors(text: str) -> list[str]:
    import re

    selectors: list[str] = []
    for match in re.finditer(r'^---\s+([A-Za-z0-9_.$]+::[A-Za-z0-9_$]+)', str(text or ''), flags=re.MULTILINE):
        selector = match.group(1)
        if selector not in selectors:
            selectors.append(selector)
    return selectors


def _extract_failure_summary(text: str) -> list[dict[str, Any]]:
    import re

    summaries: list[dict[str, Any]] = []
    parts = re.split(r'(?m)^---\s+', str(text or ''))
    for part in parts:
        part = part.strip()
        if not part or '::' not in part:
            continue
        lines = part.splitlines()
        selector = lines[0].strip()
        message = ''
        for line in lines[1:]:
            stripped = line.strip()
            if stripped:
                message = stripped[:800]
                break
        summaries.append(
            {
                'selector': selector,
                'message': message,
                'expected_actual_pairs': _extract_expected_actual_pairs(part)[:2],
            }
        )
        if len(summaries) >= 4:
            break
    return summaries


def _parse_failure_feedback(compile_gate: dict[str, Any] | None, test_gate: dict[str, Any] | None) -> dict[str, Any]:
    feedback: dict[str, Any] = {}
    if compile_gate:
        feedback['compile_status'] = compile_gate.get('status')
        feedback['compile_stderr'] = str(compile_gate.get('stderr_excerpt') or '')[-2000:]
        feedback['compile_stdout'] = str(compile_gate.get('stdout_excerpt') or '')[-2000:]
        compile_text = '\n'.join(
            [
                str(compile_gate.get('stderr_excerpt') or ''),
                str(compile_gate.get('stdout_excerpt') or ''),
            ]
        )
        feedback['compile_failure_categories'] = _classify_compile_feedback(compile_text)
        feedback['compile_error_summary'] = _extract_compile_error_summary(compile_text)
        feedback['forbidden_symbols'] = _extract_forbidden_symbols(compile_text)
    if test_gate:
        feedback['test_status'] = test_gate.get('status')
        feedback['test_stderr'] = str(test_gate.get('stderr_excerpt') or '')[-2000:]
        feedback['test_stdout'] = str(test_gate.get('stdout_excerpt') or '')[-2000:]
        failing_text = _read_failing_tests(test_gate.get('cwd'))
        if not failing_text:
            failed_result_texts = [
                str(item.get('failing_tests_text') or '')
                for item in test_gate.get('test_results') or []
                if str(item.get('status') or '') != 'passed' and item.get('failing_tests_text')
            ]
            failing_text = '\n\n'.join(failed_result_texts)
        feedback['failing_tests_text'] = failing_text
        feedback['failing_selectors'] = _extract_failing_selectors(feedback.get('failing_tests_text') or '')
        feedback['failure_signals'] = _classify_failure_signal(feedback.get('failing_tests_text') or '')
        feedback['expected_actual_pairs'] = _extract_expected_actual_pairs(feedback.get('failing_tests_text') or '')
        feedback['fixed_observed_behavior'] = [
            {
                'agent_expected': item.get('expected', ''),
                'fixed_actual': item.get('actual', ''),
                'repair_instruction': 'Use the fixed_actual value or a less brittle invariant in the next repair round.',
            }
            for item in feedback['expected_actual_pairs']
        ]
        feedback['failure_summary'] = _extract_failure_summary(feedback.get('failing_tests_text') or '')
    feedback['mutgen_repair_contract'] = classify_repair_guideline(feedback)
    return feedback


def _write_candidate(workspace_dir: Path, relative_path: str, source: str) -> Path:
    path = workspace_dir / relative_path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(source, encoding='utf-8')
    return path


def _copy_workspace_seed(src_dir: str, dst_dir: Path) -> Path:
    raw_src = str(src_dir or '').strip()
    if not raw_src:
        raise RuntimeError('fixed_workspace_seed_missing')
    src = Path(raw_src)
    if not src.is_dir():
        raise RuntimeError(f'fixed_workspace_seed_not_found:{src}')
    if not (src / '.defects4j.config').exists():
        raise RuntimeError(f'fixed_workspace_seed_not_defects4j_checkout:{src}')
    resolved_src = src.resolve()
    resolved_dst = dst_dir.resolve()
    if resolved_src == resolved_dst or resolved_src in resolved_dst.parents:
        raise RuntimeError(f'refusing_recursive_workspace_copy:{resolved_src}->{resolved_dst}')
    if dst_dir.exists():
        shutil.rmtree(dst_dir)
    copy_workspace_tree(src, dst_dir)
    return dst_dir


def _infer_test_class_name(source: str) -> str:
    package_match = re.search(r'package\s+([A-Za-z0-9_.]+)\s*;', source)
    class_match = re.search(r'class\s+([A-Za-z0-9_]+)', source)
    if not (package_match and class_match):
        return ''
    return f"{package_match.group(1)}.{class_match.group(1)}"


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
    # A candidate is an entire source file. A model-provided method is only
    # a hint; accepting it must validate the other methods shipped with it too.
    class_name = _infer_test_class_name(source) or selector.split('::', 1)[0]
    methods = _infer_test_method_names(source)
    if class_name and methods:
        return [f'{class_name}::{method}' for method in methods]
    # Class execution also discovers inherited tests which source scans miss.
    return [class_name] if class_name else []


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


def _merge_test_gates(test_gates: list[dict[str, Any]], *, selectors: list[str], workspace_dir: Path) -> dict[str, Any]:
    if not test_gates:
        return {}
    normalized_gates = [_normalize_test_gate_status(gate) for gate in test_gates]
    failed = [gate for gate in normalized_gates if str(gate.get('status') or '') != 'passed']
    merged = dict(failed[0] if failed else normalized_gates[-1])
    merged['status'] = 'failed' if failed else 'passed'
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


def _run_baseline_round(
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
    test_gate = None
    selectors = [selector for selector in test_selectors if selector]
    if compile_gate.status == 'passed' and selectors:
        test_gates: list[dict[str, Any]] = []
        for selector in selectors:
            result = run_gate(
                'baseline_test',
                build_defects4j_command('test', '-t', selector, defects4j_root=defects4j_root),
                cwd=workspace_dir,
                env=env,
                timeout_seconds=test_timeout_seconds,
            )
            gate_payload = result.to_dict()
            gate_payload['failing_tests_text'] = _read_failing_tests(workspace_dir)
            test_gates.append(gate_payload)
        test_gate = _merge_test_gates(test_gates, selectors=selectors, workspace_dir=workspace_dir)
    return compile_gate.to_dict(), test_gate if test_gate is not None else {}


def _new_episode_state(tester_case: TesterCase, *, max_rounds: int) -> dict[str, Any]:
    target = tester_case.target_handle
    return {
        'schema_version': 'bugforge.tester.baseline_episode_state.v1',
        'episode_id': 'baseline',
        'max_rounds': int(max_rounds),
        'target': {
            'instance_id': target.instance_id,
            'method_target_id': target.method_target_id,
            'file_path': target.file_path,
            'class_name': target.class_name,
            'method_signature': target.method_signature,
        },
        'generation_policy': {
            'round_01': 'generate_full_test',
            'round_02_plus': 'repair_existing_candidate',
            'accept_condition': [
                'no_compile_error',
                'no_runtime_error',
                'no_assertion_failure_on_fixed',
                'target_exercised',
            ],
        },
        'current_candidate': {},
        'best_candidate': {},
        'round_history': [],
        'cumulative_constraints': [
            'Always output a complete Java test file with package, imports, and class.',
            'In repair rounds, repair the previous candidate instead of generating an unrelated new test.',
            'Do not reintroduce APIs or symbols that failed compilation in prior rounds.',
            'If a fixed-version assertion failed, align the assertion with fixed_actual or use a less brittle invariant.',
        ],
        'forbidden_symbols': [],
        'fixed_observed_behaviors': [],
        'last_gate_feedback': {},
        'initial_mutation_feedback': dict(tester_case.initial_mutation_feedback or {}),
        'initial_mutation_result': dict(tester_case.initial_mutation_result or {}),
    }


def _episode_memory_for_prompt(episode_state: dict[str, Any], *, current_candidate_source: str) -> dict[str, Any]:
    history = list(episode_state.get('round_history') or [])
    current_candidate = dict(episode_state.get('current_candidate') or {})
    latest_history = dict(history[-1]) if history else {}
    dynamic_constraints = list(episode_state.get('cumulative_constraints') or [])[4:]
    return {
        'episode_id': episode_state.get('episode_id', 'baseline'),
        'max_rounds': int(episode_state.get('max_rounds') or 5),
        'candidate_sha256': (
            hashlib.sha256(current_candidate_source.encode('utf-8')).hexdigest()
            if current_candidate_source
            else ''
        ),
        'current_status': {
            'round_id': current_candidate.get('round_id'),
            'compile_status': current_candidate.get('compile_status'),
            'test_status': current_candidate.get('test_status'),
            'target_exercised': current_candidate.get('target_exercised'),
            'has_assertion_failure': current_candidate.get('has_assertion_failure'),
        },
        'latest_delta': {
            'round_id': latest_history.get('round_id'),
            'generation_mode': latest_history.get('generation_mode'),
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


def _round_feedback_summary(feedback: dict[str, Any]) -> dict[str, Any]:
    return {
        'compile_status': feedback.get('compile_status'),
        'test_status': feedback.get('test_status'),
        'compile_failure_categories': feedback.get('compile_failure_categories') or [],
        'compile_error_summary': feedback.get('compile_error_summary') or [],
        'forbidden_symbols': feedback.get('forbidden_symbols') or [],
        'failure_signals': feedback.get('failure_signals') or [],
        'failure_summary': feedback.get('failure_summary') or [],
        'fixed_observed_behavior': feedback.get('fixed_observed_behavior') or [],
        'mutgen_repair_contract': dict(feedback.get('mutgen_repair_contract') or {}),
    }


def _candidate_rank(result: BaselineRoundResult) -> int:
    if result.compile_status == 'passed' and result.test_status == 'passed' and not result.has_assertion_failure:
        return 4
    if result.compile_status == 'passed' and result.target_exercised:
        return 3
    if result.compile_status == 'passed':
        return 2
    if result.candidate_test_path:
        return 1
    return 0


def _candidate_record_rank(record: dict[str, Any]) -> int:
    compile_status = str(record.get('compile_status') or '')
    test_status = str(record.get('test_status') or '')
    has_assertion_failure = bool(record.get('has_assertion_failure'))
    if compile_status == 'passed' and test_status == 'passed' and not has_assertion_failure:
        return 4
    if compile_status == 'passed':
        return 3
    if record.get('candidate_test_path'):
        return 2
    return 1


def _normalize_baseline_candidates(response: Any) -> list[Any]:
    candidates = list(getattr(response, 'candidates', []) or [])
    if not candidates and getattr(response, 'candidate', None) is not None:
        candidates = [response.candidate]
    normalized: list[Any] = []
    seen: set[tuple[str, str, str]] = set()
    for candidate in candidates:
        key = (
            str(getattr(candidate, 'test_file_path', '') or '').strip(),
            str(getattr(candidate, 'test_class_name', '') or '').strip(),
            str(getattr(candidate, 'test_source', '') or '').strip(),
        )
        if not key[2] or key in seen:
            continue
        seen.add(key)
        normalized.append(candidate)
    return normalized


def _repair_targets_from_feedback(feedback: dict[str, Any]) -> list[dict[str, Any]]:
    targets: list[dict[str, Any]] = []
    for index, item in enumerate(list(feedback.get('failure_summary') or []), start=1):
        targets.append(
            {
                'repair_case_id': f'failure_{index:02d}',
                'kind': 'failed_test_case',
                'selector': str(item.get('selector') or ''),
                'message': str(item.get('message') or ''),
                'expected_actual_pairs': list(item.get('expected_actual_pairs') or []),
            }
        )
    for index, item in enumerate(list(feedback.get('compile_error_summary') or []), start=1):
        targets.append(
            {
                'repair_case_id': f'compile_{index:02d}',
                'kind': 'compile_error',
                'selector': '',
                'message': str(item or ''),
                'expected_actual_pairs': [],
            }
        )
    if not targets and (feedback.get('compile_status') or feedback.get('test_status')):
        targets.append(
            {
                'repair_case_id': 'generic_01',
                'kind': 'generic_failure',
                'selector': '',
                'message': 'generic_fixed_gate_failure',
                'expected_actual_pairs': [],
            }
        )
    return targets[:4]


def _restrict_feedback_to_repair_target(feedback: dict[str, Any], target: dict[str, Any]) -> dict[str, Any]:
    scoped = dict(feedback or {})
    kind = str(target.get('kind') or '')
    selector = str(target.get('selector') or '')
    message = str(target.get('message') or '')
    if kind == 'failed_test_case':
        scoped['failure_summary'] = [
            {
                'selector': selector,
                'message': message,
                'expected_actual_pairs': list(target.get('expected_actual_pairs') or []),
            }
        ]
        if selector:
            scoped['failing_selectors'] = [selector]
        if target.get('expected_actual_pairs'):
            scoped['expected_actual_pairs'] = list(target.get('expected_actual_pairs') or [])
    elif kind == 'compile_error':
        scoped['compile_error_summary'] = [message] if message else []
    scoped['repair_case_target'] = dict(target)
    scoped['mutgen_repair_contract'] = classify_repair_guideline(scoped)
    return scoped


def _evaluate_candidate_record(
    *,
    tester_case: TesterCase,
    candidate_id: str,
    candidate_source: str,
    relative_path: str,
    selector_hint: str,
    class_name: str,
    workspace_dir: Path,
    config_path: str | None,
    role: str,
    parent_candidate_id: str = '',
    repair_case_target: dict[str, Any] | None = None,
) -> dict[str, Any]:
    _copy_workspace_seed(tester_case.fixed_workspace_dir, workspace_dir)
    candidate_path = _write_candidate(workspace_dir, relative_path, candidate_source)
    selectors = _selectors_for_source(candidate_source, selector_hint)
    compile_gate, test_gate = _run_baseline_round(
        workspace_dir,
        selectors,
        config_path=config_path,
    )
    feedback = _parse_failure_feedback(compile_gate, test_gate)
    compile_status = str(compile_gate.get('status') or 'not_run')
    test_status = str(test_gate.get('status') or 'not_run') if test_gate else 'not_run'
    failure_text = _read_failing_tests(test_gate.get('cwd')) if test_gate else ''
    has_assertion_failure = 'AssertionFailedError' in failure_text or 'ComparisonFailure' in failure_text
    inferred_class_name = _infer_test_class_name(candidate_source) or class_name
    accepted_fixed_green = bool(selectors) and compile_status == 'passed' and test_status == 'passed' and not has_assertion_failure
    return {
        'candidate_id': candidate_id,
        'role': role,
        'parent_candidate_id': parent_candidate_id,
        'repair_case_target': dict(repair_case_target or {}),
        'candidate_test_path': str(candidate_path),
        'workspace_dir': str(workspace_dir),
        'relative_test_path': relative_path,
        'test_class_name': inferred_class_name,
        'selectors': list(selectors),
        'target_test_selector': str(selectors[0] if selectors else ''),
        'compile_status': compile_status,
        'test_status': test_status,
        'has_assertion_failure': has_assertion_failure,
        'accepted_fixed_green': accepted_fixed_green,
        'candidate_source': candidate_source,
        'feedback': feedback,
    }


def _verify_baseline_target(*, tester_case, record, prompt_mode, config_path):
    return record


def _records_target_exercised(records):
    measured = [record for record in records if 'target_exercised' in record]
    return any(record.get('target_exercised') for record in measured) if measured else bool(records)


def _update_episode_state(
    episode_state: dict[str, Any],
    *,
    round_id: str,
    generation_mode: str,
    result: BaselineRoundResult,
    candidate_source: str,
    feedback: dict[str, Any],
) -> None:
    feedback_summary = _round_feedback_summary(feedback)
    for symbol in feedback_summary.get('forbidden_symbols') or []:
        _append_unique(episode_state['forbidden_symbols'], symbol)
    for observed in feedback_summary.get('fixed_observed_behavior') or []:
        _append_unique(episode_state['fixed_observed_behaviors'], observed)
    if feedback_summary.get('compile_failure_categories'):
        for category in feedback_summary['compile_failure_categories']:
            if category == 'incomplete_java_test_class':
                _append_unique(
                    episode_state['cumulative_constraints'],
                    'Previous candidate was not a complete Java class; keep package/import/class wrapper in all future rounds.',
                )
            if category == 'unavailable_symbol':
                _append_unique(
                    episode_state['cumulative_constraints'],
                    'Previous candidate used unavailable symbols; use only APIs visible in provided context or existing tests.',
                )
    if feedback_summary.get('fixed_observed_behavior'):
        _append_unique(
            episode_state['cumulative_constraints'],
            'A prior fixed-version assertion failed; do not keep the old expected value when fixed_actual is known.',
        )

    episode_state['current_candidate'] = {
        'round_id': round_id,
        'generation_mode': generation_mode,
        'candidate_test_path': result.candidate_test_path,
        'compile_status': result.compile_status,
        'test_status': result.test_status,
        'target_exercised': result.target_exercised,
        'has_assertion_failure': result.has_assertion_failure,
        'source_excerpt': _short_text(candidate_source, 1200),
    }
    current_best = episode_state.get('best_candidate') or {}
    if _candidate_rank(result) >= int(current_best.get('rank') or 0):
        episode_state['best_candidate'] = {
            'rank': _candidate_rank(result),
            'round_id': round_id,
            'candidate_test_path': result.candidate_test_path,
            'compile_status': result.compile_status,
            'test_status': result.test_status,
            'target_exercised': result.target_exercised,
            'has_assertion_failure': result.has_assertion_failure,
            'source_excerpt': _short_text(candidate_source, 1200),
        }
    episode_state['last_gate_feedback'] = feedback_summary
    episode_state['round_history'].append(
        {
            'round_id': round_id,
            'generation_mode': generation_mode,
            'candidate_test_path': result.candidate_test_path,
            'compile_status': result.compile_status,
            'test_status': result.test_status,
            'target_exercised': result.target_exercised,
            'has_assertion_failure': result.has_assertion_failure,
            'feedback_summary': feedback_summary,
        }
    )


def run_tester_baseline(
    tester_case_path: str | Path,
    *,
    output_root: str | Path | None = None,
    max_rounds: int = 5,
    config_path: str | None = None,
    loop_mode: str = 'episode_repair',
    prompt_mode: str = 'default',
    candidate_batch_size: int = 1,
    allow_candidate_repair: bool = True,
    workspace_root: str | Path | None = None,
) -> tuple[BaselineGenerationResult, Path]:
    tester_case = _load_tester_case(tester_case_path)
    target_dir = tester_method_dir(tester_case.target_handle, output_root=output_root)
    baseline_dir = target_dir / 'baseline'
    baseline_dir.mkdir(parents=True, exist_ok=True)
    agent = TesterBaselineAgent(config_path=config_path)
    normalized_loop_mode = str(loop_mode or 'episode_repair').strip().lower()
    if normalized_loop_mode not in {'episode_repair', 'legacy', 'stateless'}:
        raise ValueError(f'unsupported_baseline_loop_mode:{loop_mode}')
    episode_state_path = baseline_dir / 'episode_state.json'
    episode_state = _new_episode_state(tester_case, max_rounds=max_rounds)
    episode_state['loop_mode'] = normalized_loop_mode
    episode_state['allow_candidate_repair'] = bool(allow_candidate_repair)
    write_json(episode_state_path, episode_state)
    candidate_workspace_root = (
        Path(workspace_root) / 'baseline_workspaces'
        if workspace_root
        else baseline_dir / 'workspaces'
    )
    candidate_workspace_root.mkdir(parents=True, exist_ok=True)

    previous_source = ''
    previous_feedback: dict[str, Any] = {}
    rounds: list[BaselineRoundResult] = []
    accepted_round_id = ''
    accepted_test_path = ''
    prompt_mode_normalized = str(prompt_mode or 'default').strip().lower()
    effective_candidate_batch_size = max(int(candidate_batch_size), 1)

    for round_index in range(1, max(int(max_rounds), 1) + 1):
        round_id = f'round_{round_index:02d}'
        round_dir = baseline_dir / round_id
        round_dir.mkdir(parents=True, exist_ok=True)
        use_episode_repair = normalized_loop_mode == 'episode_repair'
        use_legacy = normalized_loop_mode == 'legacy'
        generation_mode = 'generate_full_test'
        if round_index == 1 and tester_case.initial_mutation_feedback:
            generation_mode = 'generate_full_test_from_mutation_feedback'
        elif round_index > 1 and use_episode_repair:
            generation_mode = 'repair_existing_candidate'
        prompt_previous_source = previous_source if (use_episode_repair or use_legacy) else ''
        prompt_previous_feedback = previous_feedback if (use_episode_repair or use_legacy) else {}
        if use_episode_repair:
            episode_memory = _episode_memory_for_prompt(episode_state, current_candidate_source=previous_source)
        elif use_legacy:
            episode_memory = {
                'episode_id': 'baseline',
                'loop_mode': 'legacy',
                'ablation_note': 'Legacy loop: only previous_candidate_source and previous_feedback are visible; cumulative episode memory is hidden.',
            }
        else:
            episode_memory = {
                'episode_id': 'baseline',
                'loop_mode': 'stateless',
                'ablation_note': 'Stateless ablation: previous source, cumulative memory, forbidden symbols, and observed fixed behavior are intentionally hidden.',
            }
        try:
            response, meta = agent.generate(
                tester_case,
                round_index=round_index,
                generation_mode=generation_mode,
                previous_candidate_source=prompt_previous_source,
                previous_feedback=prompt_previous_feedback,
                episode_memory=episode_memory,
                prompt_mode=prompt_mode_normalized,
                candidate_batch_size=effective_candidate_batch_size,
            )
        except Exception as exc:
            metadata = getattr(exc, "agent_meta", None)
            if isinstance(metadata, dict):write_generation_artifacts(round_dir, metadata)
            raise
        write_generation_artifacts(round_dir, meta)

        result = BaselineRoundResult(
            round_id=round_id,
            prompt_payload_path=str(round_dir / 'prompt_payload.json'),
            prompt_mode=prompt_mode_normalized,
            generation_mode=generation_mode,
        )
        if not response.should_accept:
            result.compile_status = 'skipped'
            result.test_status = 'skipped'
            result.issues.append('agent_returned_no_candidate')
            rounds.append(result)
            previous_feedback = _no_candidate_feedback(tester_case=tester_case, previous_feedback=previous_feedback, response=response)
            _update_episode_state(
                episode_state,
                round_id=round_id,
                generation_mode=generation_mode,
                result=result,
                candidate_source='',
                feedback=previous_feedback,
            )
            write_json(episode_state_path, episode_state)
            continue

        drafts = _normalize_baseline_candidates(response)
        result.candidate_pool_size = len(drafts)
        if not drafts:
            result.compile_status = 'skipped'
            result.test_status = 'skipped'
            result.issues.append('agent_returned_no_candidate')
            rounds.append(result)
            previous_feedback = _no_candidate_feedback(tester_case=tester_case, previous_feedback=previous_feedback, response=response)
            _update_episode_state(
                episode_state,
                round_id=round_id,
                generation_mode=generation_mode,
                result=result,
                candidate_source='',
                feedback=previous_feedback,
            )
            write_json(episode_state_path, episode_state)
            continue

        t_pass: list[dict[str, Any]] = []
        f_fail: list[dict[str, Any]] = []
        t_fix: list[dict[str, Any]] = []
        rejected_repairs: list[dict[str, Any]] = []

        for candidate_index, draft in enumerate(drafts, start=1):
            candidate_id = f'candidate_{candidate_index:02d}'
            relative_path = str(draft.test_file_path or '').strip() or _relative_test_path(tester_case)
            selector = str(draft.target_test_selector or '').strip()
            class_name = str(draft.test_class_name or '').strip()
            if not selector and class_name:
                selector = class_name + '::testGeneratedBaseline'
            record = _evaluate_candidate_record(
                tester_case=tester_case,
                candidate_id=candidate_id,
                candidate_source=str(draft.test_source or ''),
                relative_path=relative_path,
                selector_hint=selector,
                class_name=class_name,
                workspace_dir=candidate_workspace_root / round_id / candidate_id,
                config_path=config_path,
                role='generated_candidate',
            )
            record = _verify_baseline_target(tester_case=tester_case, record=record,
                prompt_mode=prompt_mode_normalized, config_path=config_path)
            if record['accepted_fixed_green']:
                t_pass.append(record)
            else:
                f_fail.append(record)

        if allow_candidate_repair:
            for failed in f_fail:
                repair_targets = _repair_targets_from_feedback(dict(failed.get('feedback') or {}))
                failed['repair_targets'] = repair_targets
                for repair_index, repair_target in enumerate(repair_targets, start=1):
                    repair_feedback = _restrict_feedback_to_repair_target(
                        dict(failed.get('feedback') or {}),
                        repair_target,
                    )
                    repair_dir = round_dir / 'repairs' / f"{failed['candidate_id']}__{repair_target['repair_case_id']}"
                    try:
                        repair_response, repair_meta = agent.generate(
                            tester_case,
                            round_index=round_index,
                            generation_mode='repair_existing_candidate',
                            previous_candidate_source=str(failed.get('candidate_source') or ''),
                            previous_feedback=repair_feedback,
                            episode_memory=episode_memory,
                            prompt_mode=prompt_mode_normalized,
                            candidate_batch_size=1,
                        )
                    except Exception as exc:
                        metadata = getattr(exc, "agent_meta", None)
                        if isinstance(metadata, dict):write_generation_artifacts(repair_dir, metadata)
                        raise
                    write_generation_artifacts(repair_dir, repair_meta)
                    repair_drafts = _normalize_baseline_candidates(repair_response)
                    if not repair_response.should_accept or not repair_drafts:
                        rejected_repairs.append(
                            {
                                'candidate_id': f"{failed['candidate_id']}__repair_{repair_index:02d}",
                                'role': 'repaired_candidate',
                                'parent_candidate_id': str(failed.get('candidate_id') or ''),
                                'repair_case_target': dict(repair_target),
                                'candidate_test_path': '',
                                'workspace_dir': '',
                                'relative_test_path': str(failed.get('relative_test_path') or ''),
                                'test_class_name': str(failed.get('test_class_name') or ''),
                                'selectors': [],
                                'target_test_selector': '',
                                'compile_status': 'skipped',
                                'test_status': 'skipped',
                                'has_assertion_failure': False,
                                'accepted_fixed_green': False,
                                'candidate_source': '',
                                'feedback': {'agent_issue': 'no_repair_candidate', 'repair_case_target': dict(repair_target)},
                            }
                        )
                        continue
                    for repair_candidate_index, repair_draft in enumerate(repair_drafts, start=1):
                        repair_candidate_id = f"{failed['candidate_id']}__repair_{repair_index:02d}_{repair_candidate_index:02d}"
                        repair_relative_path = str(repair_draft.test_file_path or '').strip() or str(failed.get('relative_test_path') or '') or _relative_test_path(tester_case)
                        repair_selector = str(repair_draft.target_test_selector or '').strip() or str(failed.get('target_test_selector') or '')
                        repair_class_name = str(repair_draft.test_class_name or '').strip() or str(failed.get('test_class_name') or '')
                        if not repair_selector and repair_class_name:
                            repair_selector = repair_class_name + '::testGeneratedBaseline'
                        repair_record = _evaluate_candidate_record(
                            tester_case=tester_case,
                            candidate_id=repair_candidate_id,
                            candidate_source=str(repair_draft.test_source or ''),
                            relative_path=repair_relative_path,
                            selector_hint=repair_selector,
                            class_name=repair_class_name,
                            workspace_dir=candidate_workspace_root / round_id / repair_candidate_id,
                            config_path=config_path,
                            role='repaired_candidate',
                            parent_candidate_id=str(failed.get('candidate_id') or ''),
                            repair_case_target=repair_target,
                        )
                        repair_record = _verify_baseline_target(tester_case=tester_case, record=repair_record,
                            prompt_mode=prompt_mode_normalized, config_path=config_path)
                        if repair_record['accepted_fixed_green']:
                            t_fix.append(repair_record)
                        else:
                            rejected_repairs.append(repair_record)
        else:
            for failed in f_fail:
                failed['repair_targets'] = []

        t_final = list(t_pass) + list(t_fix)
        t_pass_path = round_dir / 'T_pass.json'
        f_fail_path = round_dir / 'F_fail.json'
        t_fix_path = round_dir / 'T_fix.json'
        t_final_path = round_dir / 'T_final.json'
        result.t_pass_path = str(t_pass_path)
        result.f_fail_path = str(f_fail_path)
        result.t_fix_path = str(t_fix_path)
        result.t_final_path = str(t_final_path)
        result.t_pass_count = len(t_pass)
        result.f_fail_count = len(f_fail)
        result.t_fix_count = len(t_fix)
        result.t_final_count = len(t_final)
        result.candidate_set_summary = {
            'generated_candidates': len(drafts),
            'candidate_repair_enabled': bool(allow_candidate_repair),
            'rejected_repairs': len(rejected_repairs),
        }
        write_json(t_pass_path, {'round_id': round_id, 'items': t_pass})
        write_json(f_fail_path, {'round_id': round_id, 'items': f_fail})
        write_json(t_fix_path, {'round_id': round_id, 'items': t_fix, 'rejected_repairs': rejected_repairs})
        write_json(t_final_path, {'round_id': round_id, 'items': t_final})

        selected = t_final[0] if t_final else None
        result.target_exercised = _records_target_exercised(t_final + f_fail + rejected_repairs)
        rounds.append(result)

        if selected is not None:
            accepted_round_id = round_id
            accepted_test_path = str(selected.get('candidate_test_path') or '')
            result.selected_canonical_candidate_id = str(selected.get('candidate_id') or '')
            result.candidate_test_path = accepted_test_path
            result.workspace_dir = str(selected.get('workspace_dir') or '')
            result.compile_status = str(selected.get('compile_status') or 'not_run')
            result.test_status = str(selected.get('test_status') or 'not_run')
            result.has_assertion_failure = bool(selected.get('has_assertion_failure'))
            previous_feedback = dict(selected.get('feedback') or {})
            previous_source = str(selected.get('candidate_source') or '')
            accepted_selectors = list(selected.get('selectors') or [])
            _update_episode_state(
                episode_state,
                round_id=round_id,
                generation_mode=generation_mode,
                result=result,
                candidate_source=previous_source,
                feedback=previous_feedback,
            )
            episode_state['status'] = 'accepted'
            episode_state['accepted_round_id'] = accepted_round_id
            episode_state['accepted_test_path'] = accepted_test_path
            write_json(episode_state_path, episode_state)
            baseline_result = BaselineGenerationResult(
                status='accepted',
                max_rounds=max_rounds,
                completed_rounds=round_index,
                accepted_round_id=accepted_round_id,
                accepted_test_path=accepted_test_path,
                accepted_workspace_dir=str(selected.get('workspace_dir') or ''),
                accepted_test_selectors=accepted_selectors,
                accepted_test_selector=str(accepted_selectors[0] if accepted_selectors else ''),
                accepted_test_class_name=str(selected.get('test_class_name') or ''),
                compile_passed=True,
                fixed_test_passed=str(selected.get('test_status') or '') == 'passed',
                target_exercised=bool(selected.get('target_exercised', True)),
                rounds=rounds,
            )
            result_path = baseline_dir / 'baseline_result.json'
            write_json(result_path, baseline_result.to_dict())
            return baseline_result, result_path

        fallback_candidates = list(rejected_repairs) + list(f_fail)
        fallback_candidates.sort(key=_candidate_record_rank, reverse=True)
        fallback_record = fallback_candidates[0] if fallback_candidates else None
        if fallback_record is not None:
            result.selected_canonical_candidate_id = str(fallback_record.get('candidate_id') or '')
            result.candidate_test_path = str(fallback_record.get('candidate_test_path') or '')
            result.workspace_dir = str(fallback_record.get('workspace_dir') or '')
            result.compile_status = str(fallback_record.get('compile_status') or 'failed')
            result.test_status = str(fallback_record.get('test_status') or 'not_run')
            result.has_assertion_failure = bool(fallback_record.get('has_assertion_failure'))
            previous_source = str(fallback_record.get('candidate_source') or '')
            previous_feedback = dict(fallback_record.get('feedback') or {})
        else:
            result.compile_status = 'failed'
            result.test_status = 'not_run'
            previous_source = ''
            previous_feedback = {'agent_issue': 'no_candidate_after_filter'}
        _update_episode_state(
            episode_state,
            round_id=round_id,
            generation_mode=generation_mode,
            result=result,
            candidate_source=previous_source,
            feedback=previous_feedback,
        )
        write_json(episode_state_path, episode_state)

    baseline_result = BaselineGenerationResult(
        status='exhausted_without_valid_test',
        max_rounds=max_rounds,
        completed_rounds=len(rounds),
        accepted_round_id='',
        accepted_test_path='',
        accepted_workspace_dir='',
        accepted_test_selectors=[],
        accepted_test_selector='',
        accepted_test_class_name='',
        compile_passed=False,
        fixed_test_passed=False,
        target_exercised=any(item.target_exercised for item in rounds),
        rounds=rounds,
    )
    result_path = baseline_dir / 'baseline_result.json'
    episode_state['status'] = 'exhausted_without_valid_test'
    episode_state['accepted_round_id'] = ''
    episode_state['accepted_test_path'] = ''
    write_json(episode_state_path, episode_state)
    write_json(result_path, baseline_result.to_dict())
    return baseline_result, result_path

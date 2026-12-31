from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
import time
from pathlib import Path
from typing import Any

CODE_ROOT = Path(__file__).resolve().parent.parent
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from agent.common import load_agent_config
from agent.injector import run_injector_phase2, run_injector_phase2_from_target, run_injector_executor
from agent.injector.executor.compile_gate import build_gate_env, run_gate
from agent.target_context import build_shared_context_session, build_target_context_base, materialize_shared_context_session
from agent.target_context.types import SHARED_SESSION_SCHEMA, NavigationMemory, SharedContextSession
from agent.injector.types import ContextItem
from agent.tools.context_tools import expand_same_class, get_related_tests
from agent.tester.suite_runner import run_tester_suite
from agent.tester.chatunitest_context import build_chatunitest_context_session
from support.defects4j_context import (
    build_instance_records,
    build_repo_context_index,
    read_defects4j_fixed_checkout_file,
    load_method_target_units,
    load_normalized_instance_map,
    defects4j_fixed_checkout_dir,
    method_target_units_path,
)
from agent.injector.types import TargetHandle, compact_ws

from support.defects4j_evaluation import (
    _defects4j_command,
    materialize_fixed_and_buggy_workspaces,
    run_fixed_buggy_evaluation,
)
from support.java_build import run_evosuite_baseline, run_evosuite_fixed_buggy_evaluation
from support.ktester_baseline import run_ktester_baseline
from support.target_metrics import collect_target_metrics
from support.run_manifest import (
    load_json,
    make_experiment_id,
    safe_fs_name,
    target_from_phase2,
    write_benchmark_manifest,
    write_environment,
    write_experiment_manifest,
    write_repo_state,
    write_run_config,
)
from support.run_metrics import MetricsRecorder, ensure_dir, init_metrics_files, now_iso, write_json
from support.run_metrics import read_jsonl, summarize_agent_calls
from support.frozen_method_target import callable_identity, resolve_frozen_method
from support.experiment_timeout import checkpoint_final_metrics


TOKEN_PRICE_PER_1K: dict[str, dict[str, float]] = {
    "gpt-5.3-codex": {"prompt": 0.0015, "completion": 0.0060},
    "gpt-4.1-mini": {"prompt": 0.0004, "completion": 0.0016},
}


def _load_target_handle(args: argparse.Namespace) -> dict[str, Any]:
    if args.phase2_result_path:
        return target_from_phase2(args.phase2_result_path)
    if args.reuse_tester_result_path:
        payload = load_json(args.reuse_tester_result_path)
        target = dict(payload.get("target_handle") or {})
        if target:
            return target
    raise RuntimeError("target_handle_missing: provide --phase2-result-path, --reuse-tester-result-path, or full pipeline --method-target-id")


def _normalize_frozen_target_payload(payload: dict[str, Any], *, instance_id: str, method_target_id: str) -> dict[str, Any]:
    merged = dict(payload or {})
    merged["instance_id"] = instance_id
    merged["method_target_id"] = method_target_id
    merged["file_path"] = str(merged.get("file_path") or "").replace("\\", "/").strip()
    merged["class_name"] = str(merged.get("class_name") or "").strip()
    merged["method_signature"] = compact_ws(str(merged.get("method_signature") or ""))
    merged["start_line"] = int(merged.get("start_line") or 0)
    merged["end_line"] = int(merged.get("end_line") or 0)
    merged["method_source"] = str(merged.get("method_source") or "")
    return merged


def _slice_method_source_from_fixed_checkout(
    *,
    record: dict[str, Any],
    frozen_target: dict[str, Any],
    output_root: Path,
) -> str:
    file_path = str(frozen_target.get("file_path") or "")
    start_line = int(frozen_target.get("start_line") or 0)
    end_line = int(frozen_target.get("end_line") or 0)
    if not file_path or start_line <= 0 or end_line < start_line:
        return ""
    try:
        source = read_defects4j_fixed_checkout_file(record, file_path, output_root)
    except Exception:
        return ""
    if not str(source or "").strip():
        return ""
    lines = str(source).splitlines()
    if start_line > len(lines):
        return ""
    end_index = min(end_line, len(lines))
    snippet = "\n".join(lines[start_line - 1:end_index])
    return snippet.strip("\n")


def _normalize_signature_for_match(signature: str) -> str:
    text = compact_ws(str(signature or ""))
    if not text:
        return ""
    text = re.sub(r"@\w+(?:\([^)]*\))?\s*", "", text)
    text = re.sub(r"\s+throws\s+.+$", "", text)
    return compact_ws(text)


def _extract_method_name(signature: str) -> str:
    match = re.search(r"([A-Za-z_][A-Za-z0-9_]*)\s*\(", str(signature or ""))
    return str(match.group(1) if match else "")


def _method_identity_for_match(signature: str) -> tuple[str, str, tuple[str, ...]]:
    return callable_identity(signature)


def _assert_frozen_target_identity(
    target_handle: TargetHandle,
    frozen_target: dict[str, Any],
    *,
    config_path: str | None,
) -> None:
    benchmark_config = dict(load_agent_config(config_path).get("benchmark") or {})
    if not bool(benchmark_config.get("require_frozen_target", False)):
        return
    if not frozen_target:
        raise RuntimeError("frozen_target_required: explicit method identity is missing")
    expected_file = str(frozen_target.get("file_path") or "").replace("\\", "/").strip()
    actual_file = str(target_handle.file_path or "").replace("\\", "/").strip()
    expected_class = str(frozen_target.get("class_name") or "").strip()
    expected_signature = _method_identity_for_match(str(frozen_target.get("method_signature") or ""))
    actual_signature = _method_identity_for_match(str(target_handle.method_signature or ""))
    if (
        not expected_file or not expected_class or not expected_signature
        or actual_file != expected_file
        or str(target_handle.class_name or "").strip() != expected_class
        or actual_signature != expected_signature
    ):
        raise RuntimeError(
            "frozen_target_identity_mismatch:"
            f"{target_handle.instance_id}:{expected_file}:{expected_signature}:"
            f"actual={actual_file}:{actual_signature}"
        )



def _resolve_method_source_from_context_index(
    repo_context_index: dict[str, Any],
    frozen_target: dict[str, Any],
) -> str:
    target_file_path = str(frozen_target.get("file_path") or "")
    target_class_name = str(frozen_target.get("class_name") or "")
    target_signature = compact_ws(str(frozen_target.get("method_signature") or ""))
    target_start = int(frozen_target.get("start_line") or 0)
    target_end = int(frozen_target.get("end_line") or 0)
    best_snippet = ""
    best_score: tuple[int, int, int, int] | None = None
    for unit in list((repo_context_index or {}).get("context_units") or []):
        if str(unit.get("role") or "") != "target_method":
            continue
        if str(unit.get("file_path") or "") != target_file_path:
            continue
        if str(unit.get("class_name") or "") != target_class_name:
            continue
        unit_signature = compact_ws(str(unit.get("method_signature") or unit.get("signature") or ""))
        if unit_signature != target_signature:
            continue
        snippet = str(unit.get("snippet_text") or "")
        if not snippet.strip():
            continue
        unit_start = int(unit.get("start_line") or 0)
        unit_end = int(unit.get("end_line") or 0)
        exact_lines = int(unit_start == target_start and unit_end == target_end)
        overlaps = int(not ((target_end and unit_start > target_end) or (unit_end and target_start > unit_end)))
        span_delta = abs(unit_start - target_start) + abs(unit_end - target_end)
        score = (exact_lines, overlaps, -span_delta, len(snippet))
        if best_score is None or score > best_score:
            best_score = score
            best_snippet = snippet
    return best_snippet


def _select_runtime_primary_target(
    *,
    instance_id: str,
    output_root: Path,
) -> dict[str, Any]:
    payload = load_method_target_units(instance_id, output_root)
    candidates = [
        dict(item)
        for item in (payload.get("target_units") or [])
        if str(item.get("target_role") or "") == "primary"
    ]
    if not candidates:
        raise KeyError(f"no_primary_runtime_target:{instance_id}")
    candidates.sort(
        key=lambda item: (
            0 if str(item.get("source_target_kind") or "") == "resolved_method" else 1,
            int(item.get("start_line") or 0),
            str(item.get("method_signature") or ""),
        )
    )
    return candidates[0]


def _score_runtime_target_match(runtime_target: dict[str, Any], frozen_target: dict[str, Any]) -> tuple[int, int, int, int, int]:
    runtime_file = str(runtime_target.get("file_path") or "").replace("\\", "/").strip()
    runtime_class = str(runtime_target.get("class_name") or "").strip()
    runtime_signature = _normalize_signature_for_match(str(runtime_target.get("method_signature") or ""))
    runtime_start = int(runtime_target.get("start_line") or 0)
    runtime_end = int(runtime_target.get("end_line") or 0)

    frozen_file = str(frozen_target.get("file_path") or "").replace("\\", "/").strip()
    frozen_class = str(frozen_target.get("class_name") or "").strip()
    frozen_signature = _normalize_signature_for_match(str(frozen_target.get("method_signature") or ""))
    frozen_start = int(frozen_target.get("start_line") or 0)
    frozen_end = int(frozen_target.get("end_line") or 0)

    file_match = int(bool(frozen_file) and runtime_file == frozen_file)
    class_match = int(bool(frozen_class) and runtime_class == frozen_class)
    signature_match = int(bool(frozen_signature) and runtime_signature == frozen_signature)
    method_name_match = int(
        bool(_extract_method_name(frozen_signature))
        and _extract_method_name(runtime_signature) == _extract_method_name(frozen_signature)
    )
    overlap_span_match = int(
        frozen_start > 0
        and frozen_end >= frozen_start
        and runtime_start > 0
        and runtime_end >= runtime_start
        and not (runtime_start > frozen_end or frozen_start > runtime_end)
    )
    exact_span_match = int(runtime_start == frozen_start and runtime_end == frozen_end and frozen_start > 0 and frozen_end > 0)
    span_delta = abs(runtime_start - frozen_start) + abs(runtime_end - frozen_end)
    return (file_match, class_match, signature_match, method_name_match, overlap_span_match, exact_span_match, -span_delta)


def _resolve_runtime_target_from_frozen(
    *,
    instance_id: str,
    frozen_target: dict[str, Any],
    output_root: Path,
) -> dict[str, Any]:
    payload = load_method_target_units(instance_id, output_root)
    target_units = [dict(item) for item in (payload.get("target_units") or []) if isinstance(item, dict)]
    # The patch-derived candidate index can omit annotated/generic methods.
    # Verify the requested callable in the real fixed source before using an id.
    record = load_normalized_instance_map()[instance_id]
    file_path = str(frozen_target.get('file_path') or '')
    checkout_file = defects4j_fixed_checkout_dir(output_root, record) / file_path
    source = checkout_file.read_text(encoding='utf-8') if checkout_file.is_file() else read_defects4j_fixed_checkout_file(record, file_path, output_root)
    if not source.strip():
        raise RuntimeError(f'frozen_target_fixed_source_missing:{instance_id}:{file_path}')
    verified = resolve_frozen_method(source, frozen_target)
    identity = callable_identity(verified['method_signature'])
    matching = []
    for unit in target_units:
        if unit.get('file_path') != verified['file_path'] or unit.get('class_name') != verified['class_name']:
            continue
        try:
            unit_identity = callable_identity(str(unit.get('method_signature') or ''))
        except RuntimeError:
            continue
        if unit_identity == identity:
            matching.append(unit)
    if len(matching) > 1:
        matching = [unit for unit in matching
                    if int(unit.get('start_line') or 0) <= verified['end_line']
                    and int(unit.get('end_line') or 0) >= verified['start_line']]
    if len(matching) > 1:
        raise RuntimeError(f'ambiguous_runtime_frozen_target:{instance_id}:{identity}')
    verified['method_target_id'] = (matching[0]['method_target_id'] if matching
                                    else str(frozen_target.get('method_target_id') or ''))
    if not verified['method_target_id']:
        raise RuntimeError(f'frozen_target_id_missing:{instance_id}:{identity}')
    return verified


def _build_target_handle_from_runtime_primary(
    *,
    instance_id: str,
    output_root: Path,
) -> TargetHandle:
    runtime_target = _select_runtime_primary_target(instance_id=instance_id, output_root=output_root)
    return TargetHandle.from_payload(
        {
            "instance_id": instance_id,
            "method_target_id": str(runtime_target.get("method_target_id") or ""),
            "file_path": str(runtime_target.get("file_path") or ""),
            "class_name": str(runtime_target.get("class_name") or ""),
            "method_signature": str(runtime_target.get("method_signature") or ""),
            "method_source": str(runtime_target.get("method_source") or runtime_target.get("snippet_text") or ""),
            "start_line": int(runtime_target.get("start_line") or 0),
            "end_line": int(runtime_target.get("end_line") or 0),
        }
    )


def _register_verified_runtime_target(target: TargetHandle, *, output_root: Path) -> None:
    """Make AST-recovered methods available to context tools by their explicit id."""
    payload = load_method_target_units(target.instance_id, output_root)
    units = list(payload.get('target_units') or [])
    matching = [u for u in units if u.get('method_target_id') == target.method_target_id]
    if len(matching) > 1:
        raise RuntimeError(f'duplicate_verified_runtime_target:{target.method_target_id}')
    if matching:
        old = matching[0]
        if (old.get('file_path') != target.file_path or old.get('class_name') != target.class_name
                or callable_identity(old['method_signature']) != callable_identity(target.method_signature)):
            raise RuntimeError(f'verified_runtime_target_id_collision:{target.method_target_id}')
    else:
        old = {}
    updated = {**old, **target.to_dict(), 'method_name': callable_identity(target.method_signature)[1],
               'file_kind': 'prod_source', 'source_version': 'fixed',
               'source_authority': 'defects4j_fixed_checkout', 'target_role': 'primary',
               'source_target_kind': 'resolved_method', 'fixed_rebind_status': 'ast_verified'}
    payload['target_units'] = [u for u in units if u.get('method_target_id') != target.method_target_id] + [updated]
    write_json(method_target_units_path(output_root, target.instance_id), payload)


def _load_frozen_target_handle_payload(args: argparse.Namespace) -> dict[str, Any]:
    raw = str(getattr(args, 'frozen_target_handle_json', '') or '').strip()
    if not raw:
        return {}
    payload = json.loads(raw)
    return dict(payload or {})


def _resolve_default_method_target_id(
    *,
    args: argparse.Namespace,
    output_root: Path,
) -> str:
    records = build_instance_records(
        output_root=output_root,
        instance_id=args.instance_id,
    )
    if not records:
        raise RuntimeError(f"instance_record_missing:{args.instance_id}")
    repo_context_index = build_repo_context_index(records[0], output_root=output_root)
    frozen_target_payload = _load_frozen_target_handle_payload(args)
    if frozen_target_payload:
        normalized_frozen_target = _normalize_frozen_target_payload(
            frozen_target_payload,
            instance_id=args.instance_id,
            method_target_id="",
        )
        if not str(normalized_frozen_target.get("method_source") or "").strip():
            normalized_frozen_target["method_source"] = _resolve_method_source_from_context_index(
                repo_context_index,
                normalized_frozen_target,
            )
        if not str(normalized_frozen_target.get("method_source") or "").strip():
            normalized_frozen_target["method_source"] = _slice_method_source_from_fixed_checkout(
                record=records[0],
                frozen_target=normalized_frozen_target,
                output_root=output_root,
            )
        resolved_runtime_target = _resolve_runtime_target_from_frozen(
            instance_id=args.instance_id,
            frozen_target=normalized_frozen_target,
            output_root=output_root,
        )
        method_target_id = str(resolved_runtime_target.get("method_target_id") or "").strip()
        if method_target_id:
            return method_target_id
    runtime_target = _select_runtime_primary_target(
        instance_id=args.instance_id,
        output_root=output_root,
    )
    method_target_id = str(runtime_target.get("method_target_id") or "").strip()
    if not method_target_id:
        raise RuntimeError(f"method_target_id_auto_resolution_failed:{args.instance_id}")
    return method_target_id


def _find_fixed_seed_from_phase2(phase2_result_path: str | Path | None) -> str:
    if not phase2_result_path:
        return ""
    phase2_path = Path(phase2_result_path)
    executor_root = phase2_path.parent.parent / "executor"
    for trace_path in sorted(executor_root.glob("*/execution_trace.json")):
        try:
            payload = load_json(trace_path)
        except Exception:
            continue
        base_checkout_dir = str(payload.get("base_checkout_dir") or "")
        if base_checkout_dir and Path(base_checkout_dir).exists():
            return base_checkout_dir
    return ""


def _compile_checkout(
    *,
    checkout_dir: Path,
    defects4j_root: str,
    gate_name: str,
) -> dict[str, Any]:
    env = build_gate_env({})
    env["BUGFORGE_DEFECTS4J_ROOT"] = defects4j_root
    return run_gate(
        gate_name,
        [*_defects4j_command(defects4j_root), "compile"],
        cwd=checkout_dir,
        env=env,
    ).to_dict()


def _selected_plan_paths(phase2_result_path: str | Path) -> list[Path]:
    phase2_root = Path(phase2_result_path).parent
    selected: list[Path] = []
    for path in sorted(phase2_root.glob("skills/*/selected_plan.json")):
        try:
            payload = load_json(path)
        except Exception:
            continue
        if str(payload.get("status") or "") == "passed" and isinstance(payload.get("plan"), dict):
            selected.append(path)
    return selected


def _selected_plan_ids(phase2_result_path: str | Path | None) -> list[str]:
    if not phase2_result_path:
        return []
    try:
        phase2_payload = load_json(phase2_result_path)
    except Exception:
        phase2_payload = {}

    # Prefer the authoritative current-run plan list recorded by phase2_result.
    # The skills/ directory can contain stale selected_plan.json files from older
    # runs when an output root is resumed or reused.
    plan_ids: list[str] = []
    for row in list(phase2_payload.get("per_skill_results") or []):
        plan_id = str((row or {}).get("selected_plan_id") or "")
        if plan_id:
            plan_ids.append(plan_id)
    if plan_ids:
        return plan_ids

    for path in _selected_plan_paths(phase2_result_path):
        try:
            payload = load_json(path)
        except Exception:
            continue
        plan = dict(payload.get("plan") or {})
        plan_id = str(plan.get("plan_id") or payload.get("selected_plan_id") or "")
        if plan_id:
            plan_ids.append(plan_id)
    return plan_ids


def _infer_phase2_result_path_from_tester(
    *,
    tester_payload: dict[str, Any],
    tester_result_path: str | Path,
) -> Path | None:
    direct_candidates = [
        str(tester_payload.get("phase2_result_path") or ""),
        str((tester_payload.get("artifacts") or {}).get("phase2_result_path") or ""),
    ]
    for raw_path in direct_candidates:
        if raw_path and Path(raw_path).exists():
            return Path(raw_path)

    path = Path(tester_result_path)
    parents = list(path.parents)
    candidates: list[Path] = []
    # Native tester path:
    #   <instance>/tester/<method_slug>/single_suite/tester_run_result.json
    if len(parents) >= 4 and parents[0].name == "single_suite" and parents[2].name == "tester":
        candidates.append(parents[3] / "injector" / parents[1].name / "phase2" / "phase2_result.json")
    # M4 copied path:
    #   runs/<method>/<instance_slug>/<method_slug>/tester/tester_run_result.json
    if len(parents) >= 3 and parents[0].name == "tester":
        # The canonical copied artifact layout stores the copied phase2 result
        # directly under the method-root injector directory.
        candidates.append(parents[1] / "injector" / "phase2_result.json")
        # Some older/copied layouts preserve the nested phase2 directory.
        candidates.append(parents[1] / "injector" / "phase2" / "phase2_result.json")
        # Defensive fallback for legacy instance-root injector layout.
        candidates.append(parents[2] / "injector" / parents[1].name / "phase2" / "phase2_result.json")

    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def _build_executor_diagnostics(phase2_result_path: str | Path | None) -> dict[str, Any]:
    selected_plan_ids = _selected_plan_ids(phase2_result_path)
    selected_plan_id_set = set(selected_plan_ids)
    status_by_plan_id: dict[str, str] = {}
    trace_path_by_plan_id: dict[str, str] = {}
    semantic_by_plan_id: dict[str, dict[str, Any]] = {}

    if phase2_result_path:
        phase2_path = Path(phase2_result_path)
        trace_source_phase2_paths: list[Path] = []
        if phase2_path.exists():
            trace_source_phase2_paths.append(phase2_path)
            try:
                phase2_payload = load_json(phase2_path)
            except Exception:
                phase2_payload = {}
            artifacts = dict(phase2_payload.get("artifacts") or {})
            for raw_path in [
                str(artifacts.get("phase2_result") or ""),
                str(artifacts.get("source_phase2_result_path") or ""),
            ]:
                if raw_path:
                    candidate = Path(raw_path)
                    if candidate.exists():
                        trace_source_phase2_paths.append(candidate)

        seen_executor_roots: set[str] = set()
        for trace_source_phase2_path in trace_source_phase2_paths:
            executor_root = trace_source_phase2_path.parent.parent / "executor"
            executor_root_key = str(executor_root.resolve()) if executor_root.exists() else str(executor_root)
            if executor_root_key in seen_executor_roots:
                continue
            seen_executor_roots.add(executor_root_key)
            for trace_path in sorted(executor_root.glob("*/execution_trace.json")):
                try:
                    payload = load_json(trace_path)
                except Exception:
                    continue
                plan_id = str(payload.get("plan_id") or "")
                if not plan_id:
                    continue
                if selected_plan_id_set and plan_id not in selected_plan_id_set:
                    continue
                status_by_plan_id[plan_id] = str(payload.get("final_status") or "")
                trace_path_by_plan_id[plan_id] = str(trace_path)
                semantic_payload = payload.get("semantic_validation")
                if isinstance(semantic_payload, dict) and semantic_payload:
                    semantic_by_plan_id[plan_id] = dict(semantic_payload)

    status_counts: dict[str, int] = {}
    for status in status_by_plan_id.values():
        status_counts[status] = status_counts.get(status, 0) + 1
    accepted_plan_ids = [
        plan_id
        for plan_id in selected_plan_ids
        if status_by_plan_id.get(plan_id) == "accepted_structural"
    ]
    semantic_status_counts: dict[str, int] = {}
    semantic_verdict_counts: dict[str, int] = {}
    semantic_pass_plan_ids: list[str] = []
    semantic_reject_plan_ids: list[str] = []
    for plan_id, validation in semantic_by_plan_id.items():
        status = str(validation.get("status") or "missing")
        verdict = str(validation.get("verdict") or "uncertain")
        semantic_status_counts[status] = semantic_status_counts.get(status, 0) + 1
        if status != "completed":
            continue
        semantic_verdict_counts[verdict] = semantic_verdict_counts.get(verdict, 0) + 1
        if validation.get("semantic_pass") is True or verdict == "pass":
            semantic_pass_plan_ids.append(plan_id)
        elif verdict == "reject":
            semantic_reject_plan_ids.append(plan_id)
    return {
        "selected_plan_count": len(selected_plan_ids),
        "executor_trace_count": len(status_by_plan_id),
        "executor_status_counts": status_counts,
        "semantic_validation_count": len(semantic_by_plan_id),
        "semantic_validation_status_counts": semantic_status_counts,
        "semantic_validation_verdict_counts": semantic_verdict_counts,
        "semantic_validation_pass_count": len(semantic_pass_plan_ids),
        "semantic_validation_reject_count": len(semantic_reject_plan_ids),
        "semantic_validation_pass_plan_ids": semantic_pass_plan_ids,
        "semantic_validation_reject_plan_ids": semantic_reject_plan_ids,
        "executor_accepted_count": len(accepted_plan_ids),
        "executor_rejected_precheck_count": int(status_counts.get("rejected_precheck") or 0),
        "executor_rejected_compile_count": int(status_counts.get("rejected_compile") or 0),
        "executor_rejected_semantic_count": int(status_counts.get("rejected_semantic") or 0),
        "executor_missing_trace_count": max(len(selected_plan_ids) - len(status_by_plan_id), 0),
        "accepted_plan_ids": accepted_plan_ids,
        "executor_trace_paths": [
            trace_path_by_plan_id[plan_id]
            for plan_id in selected_plan_ids
            if plan_id in trace_path_by_plan_id
        ],
    }


def _run_full_target_context(
    *,
    args: argparse.Namespace,
    experiment_root: Path,
    recorder: MetricsRecorder,
) -> tuple[dict[str, Any], Path, Path]:
    if not args.method_target_id:
        raise RuntimeError("method_target_id_required_for_full_pipeline")

    frozen_target_payload = _load_frozen_target_handle_payload(args)
    target_handle_payload: dict[str, Any] = {}
    shared_context_session_path = Path("")
    with recorder.stage("target_context") as stage_state:
        started = time.perf_counter()
        records = build_instance_records(
            output_root=experiment_root,
            instance_id=args.instance_id,
        )
        if not records:
            raise RuntimeError(f"instance_record_missing:{args.instance_id}")
        build_repo_context_index(records[0], output_root=experiment_root)
        _select_runtime_primary_target(
            instance_id=args.instance_id,
            output_root=experiment_root,
        )
        if frozen_target_payload:
            normalized_frozen_target = _normalize_frozen_target_payload(
                frozen_target_payload,
                instance_id=args.instance_id,
                method_target_id=args.method_target_id,
            )
            resolved_runtime_target = _resolve_runtime_target_from_frozen(
                instance_id=args.instance_id,
                frozen_target=normalized_frozen_target,
                output_root=experiment_root,
            )
            target_handle = TargetHandle.from_payload(resolved_runtime_target)
        else:
            target_handle = _build_target_handle_from_runtime_primary(
                instance_id=args.instance_id,
                output_root=experiment_root,
            )
        _assert_frozen_target_identity(
            target_handle, frozen_target_payload, config_path=args.config_path or None,
        )
        if frozen_target_payload:
            _register_verified_runtime_target(target_handle, output_root=experiment_root)
        if str(args.method or "").strip().lower() == "chatunitest_style":
            shared_context_session = build_chatunitest_context_session(
                target_handle,
                output_root=experiment_root,
                same_class_limit=args.same_class_limit,
                cross_class_limit=args.graph_limit,
            )
        elif str(args.retrieval_mode or '').strip().lower() == 'direct_llm_light_context':
            if str(args.method or '').strip().lower() not in {'ours', 'kite'}:
                raise ValueError('direct_llm_light_context_ablation_requires_kite')
            from support.kite_static_context import build_kite_class_local_context_session
            shared_context_session = build_kite_class_local_context_session(
                target_handle=target_handle,
                experiment_root=experiment_root,
                same_class_limit=args.same_class_limit,
                related_test_limit=args.related_test_limit,
                config_path=args.config_path or None,
            )
            shared_context_session.notes = [
                note for note in shared_context_session.notes if note != 'single_round_baseline'
            ] + ['kite_without_agentic_context']
        else:
            target_context_base = build_target_context_base(
                target_handle,
                output_root=experiment_root,
                config_path=args.config_path or None,
            )
            shared_context_session = build_shared_context_session(
                target_context_base,
                output_root=experiment_root,
                same_class_limit=args.same_class_limit,
                related_test_limit=args.related_test_limit,
                graph_limit=args.graph_limit,
                retrieval_mode=args.retrieval_mode,
                max_recall_rounds=args.max_recall_rounds,
                max_tools_per_round=args.max_tools_per_round,
                config_path=args.config_path or None,
                allow_agent_fallback=not args.disallow_agent_fallback,
                materialize_base=True,
            )
        shared_context_session_path = materialize_shared_context_session(
            shared_context_session,
            output_root=experiment_root,
        )
        target_handle_payload = target_handle.to_dict()
        stage_state["status"] = "passed"
        stage_state["extra"] = {
            "mode": "full_pipeline_generated",
            "duration_source": "wall_clock",
            "instance_record_count": len(records),
            "elapsed_seconds": round(time.perf_counter() - started, 4),
            "shared_context_session_path": str(shared_context_session_path),
            "retrieval_mode": shared_context_session.retrieval_mode,
            "agentic_context_disabled": shared_context_session.retrieval_mode == 'direct_llm_light_context',
        }

    if not shared_context_session_path:
        raise RuntimeError("shared_context_session_missing_after_full_pipeline")
    return target_handle_payload, shared_context_session_path, shared_context_session_path.parent


def _build_direct_llm_light_context_session(
    *,
    target_handle: TargetHandle,
    experiment_root: Path,
    same_class_limit: int,
    related_test_limit: int,
    config_path: str | None = None,
) -> SharedContextSession:
    target_context_base = build_target_context_base(
        target_handle,
        output_root=experiment_root,
        config_path=config_path,
        allow_llm_normalization=False,
    )
    items: list[ContextItem] = []

    same_class_payload = expand_same_class(
        target_handle.instance_id,
        target_handle.method_target_id,
        limit=max(int(same_class_limit), 0),
        output_root=experiment_root,
    )
    for unit in same_class_payload.get("sibling_methods") or []:
        if isinstance(unit, dict):
            items.append(ContextItem.from_runtime_unit(unit, source_tool="expand_same_class", retrieval_round=0))

    related_tests_payload = get_related_tests(
        target_handle.instance_id,
        target_handle.method_target_id,
        limit=max(int(related_test_limit), 0),
        output_root=experiment_root,
    )
    for unit in related_tests_payload.get("tests") or []:
        if isinstance(unit, dict):
            items.append(ContextItem.from_runtime_unit(unit, source_tool="get_related_tests", retrieval_round=0))

    retrieval_trace = [
        {
            "tool_name": "expand_same_class",
            "requested_limit": max(int(same_class_limit), 0),
            "selected_units": len(same_class_payload.get("sibling_methods") or []),
            "mode": "direct_llm_light_context",
        },
        {
            "tool_name": "get_related_tests",
            "requested_limit": max(int(related_test_limit), 0),
            "selected_units": len(related_tests_payload.get("tests") or []),
            "mode": "direct_llm_light_context",
        },
    ]
    focused_context_ids = [item.context_id for item in items if str(item.context_id or "").strip()]
    summary = {
        "need_hit_trace": [],
        "necessity_pruning": {
            "required_context_ids": focused_context_ids,
            "supportive_context_ids": [],
            "noise_context_ids": [],
            "focused_context_ids": focused_context_ids,
        },
        "lightweight_context": True,
        "same_class_count": sum(1 for item in items if str(item.role or "") == "sibling_method"),
        "related_test_count": sum(1 for item in items if str(item.role or "") == "relevant_test"),
    }
    navigation_memory = NavigationMemory(
        schema_version="bugforge.target_context.navigation_memory.v1",
        target_handle=target_handle,
        notes=["direct_llm_light_context"],
        summary={"mode": "direct_llm_light_context", "context_item_count": len(items)},
    )
    return SharedContextSession(
        schema_version=SHARED_SESSION_SCHEMA,
        target_handle=target_handle,
        target_context_base=target_context_base,
        context_items=items,
        retrieval_trace=retrieval_trace,
        planner_trace=[],
        navigation_memory=navigation_memory,
        summary=summary,
        retrieval_mode="direct_llm_light_context",
        options={
            "same_class_limit": max(int(same_class_limit), 0),
            "related_test_limit": max(int(related_test_limit), 0),
            "graph_limit": 0,
            "planner_disabled": True,
        },
        notes=["fixed_only_light_context", "single_round_baseline"],
        stop_reason="direct_llm_light_context_built",
    )


def _run_full_direct_llm_baseline(
    *,
    args: argparse.Namespace,
    experiment_root: Path,
    recorder: MetricsRecorder,
    target_context_mode: str = 'direct_llm_fixed_only_light_context',
    phase2_stub_mode: str = 'direct_llm_baseline_only',
) -> tuple[dict[str, Any], Path, Path]:
    if not args.method_target_id:
        raise RuntimeError("method_target_id_required_for_full_pipeline")

    frozen_target_payload = _load_frozen_target_handle_payload(args)
    target_handle_payload: dict[str, Any] = {}
    shared_context_session_path = Path("")
    with recorder.stage("target_context") as stage_state:
        started = time.perf_counter()
        records = build_instance_records(
            output_root=experiment_root,
            instance_id=args.instance_id,
        )
        if not records:
            raise RuntimeError(f"instance_record_missing:{args.instance_id}")
        build_repo_context_index(records[0], output_root=experiment_root)
        if frozen_target_payload:
            normalized_frozen_target = _normalize_frozen_target_payload(
                frozen_target_payload,
                instance_id=args.instance_id,
                method_target_id=args.method_target_id,
            )
            resolved_runtime_target = _resolve_runtime_target_from_frozen(
                instance_id=args.instance_id,
                frozen_target=normalized_frozen_target,
                output_root=experiment_root,
            )
            target_handle = TargetHandle.from_payload(resolved_runtime_target)
        else:
            target_handle = _build_target_handle_from_runtime_primary(
                instance_id=args.instance_id,
                output_root=experiment_root,
            )

        _assert_frozen_target_identity(
            target_handle, frozen_target_payload, config_path=args.config_path or None,
        )
        if frozen_target_payload:
            _register_verified_runtime_target(target_handle, output_root=experiment_root)
        session = _build_direct_llm_light_context_session(
            target_handle=target_handle,
            experiment_root=experiment_root,
            same_class_limit=args.same_class_limit,
            related_test_limit=args.related_test_limit,
            config_path=args.config_path or None,
        )
        shared_context_session_path = materialize_shared_context_session(
            session,
            output_root=experiment_root,
        )
        target_handle_payload = target_handle.to_dict()
        stage_state["status"] = "passed"
        stage_state["extra"] = {
            "mode": str(target_context_mode or "direct_llm_fixed_only_light_context"),
            "duration_source": "wall_clock",
            "instance_record_count": len(records),
            "elapsed_seconds": round(time.perf_counter() - started, 4),
            "shared_context_session_path": str(shared_context_session_path),
            "retrieval_mode": "direct_llm_light_context",
            "graph_limit": 0,
        }

    if not shared_context_session_path:
        raise RuntimeError("shared_context_session_missing_after_direct_llm_pipeline")
    phase2_result_path = _write_baseline_only_phase2_stub(
        experiment_root=experiment_root,
        target_handle=target_handle_payload,
        shared_context_session_path=shared_context_session_path,
        mode=str(phase2_stub_mode or "direct_llm_baseline_only"),
    )
    return target_handle_payload, phase2_result_path, shared_context_session_path.parent


def _write_baseline_only_phase2_stub(
    *,
    experiment_root: Path,
    target_handle: dict[str, Any],
    shared_context_session_path: str | Path,
    mode: str = "chatunitest_style_baseline_only",
) -> Path:
    method_slug = safe_fs_name(str(target_handle.get("method_target_id") or "unknown_target"))
    phase2_dir = experiment_root / "injector" / method_slug / "phase2"
    ensure_dir(phase2_dir)
    payload = {
        "schema_version": "bugforge.injector.phase2.stub.v1",
        "mode": str(mode or "chatunitest_style_baseline_only"),
        "target_handle": dict(target_handle or {}),
        "selected_skills": [],
        "per_skill_results": [],
        "artifacts": {
            "shared_context_session": str(shared_context_session_path),
            "shared_context_session_path": str(shared_context_session_path),
        },
    }
    phase2_result_path = phase2_dir / "phase2_result.json"
    write_json(phase2_result_path, payload)
    return phase2_result_path


def _execute_selected_plans(
    phase2_result_path: str | Path, experiment_root: Path, config_path: str | None,
) -> dict[str, Any]:
    """Execute each plan once and record unavailable reviews separately from rejections."""
    paths = _selected_plan_paths(phase2_result_path)
    statuses = []
    review_failures = []
    for path in paths:
        trace, _ = run_injector_executor(
            selected_plan_path=path, output_root=experiment_root, config_path=config_path,
        )
        statuses.append(trace.final_status)
        validation = trace.semantic_validation or {}
        if validation.get("status") == "llm_failed":
            review_failures.append({
                "plan_id": trace.plan_id,
                "issues": list(validation.get("issues") or []),
                "attempts": list((validation.get("agent_meta") or {}).get("attempts") or []),
            })
    return {
        "selected_plan_count": len(paths),
        "execution_trace_count": len(statuses),
        "executor_final_statuses": statuses,
        "semantic_validation_failures": review_failures,
        "synthetic_plan_mode": "executed_selected_plans" if paths else "no_selected_plans",
    }


def _run_full_context_and_injector(
    *,
    args: argparse.Namespace,
    experiment_root: Path,
    recorder: MetricsRecorder,
) -> tuple[dict[str, Any], Path, Path]:
    target_handle_payload, shared_context_session_path, target_context_root = _run_full_target_context(
        args=args,
        experiment_root=experiment_root,
        recorder=recorder,
    )

    if (str(args.method or '').strip().lower() in {'ours', 'kite'}
            and bool(getattr(args, 'disable_injection_enhancement', False))):
        phase2_result_path = _write_baseline_only_phase2_stub(
            experiment_root=experiment_root,
            target_handle=target_handle_payload,
            shared_context_session_path=shared_context_session_path,
            mode='kite_without_synthetic_bug_guidance',
        )
        recorder.record_stage(
            stage='synthetic_injector', start_time='', end_time='',
            duration_seconds=0.0, status='skipped', error_type='',
            extra={'mode': 'kite_without_synthetic_bug_guidance',
                   'skip_reason': 'explicit_disable_injection_enhancement',
                   'phase2_result_path': str(phase2_result_path)},
        )
        return target_handle_payload, phase2_result_path, target_context_root

    with recorder.stage("synthetic_injector") as stage_state:
        phase2_result, phase2_result_path = run_injector_phase2_from_target(
            target_handle_payload,
            output_root=experiment_root,
            top_n=args.topN_units,
            top_m=args.topM_skills,
            max_plans_per_skill=1,
            same_class_limit=args.same_class_limit,
            related_test_limit=args.related_test_limit,
            graph_limit=args.graph_limit,
            skill_retrieval_mode=args.skill_retrieval_mode,
            **({"structural_exclude_projects": args.structural_exclude_projects}
               if getattr(args, "structural_exclude_projects", None) else {}),
            config_path=args.config_path or None,
            shared_context_session_path=shared_context_session_path,
        )
        plan_generation_failures = _phase2_plan_generation_failures(phase2_result_path)
        if plan_generation_failures:
            raise RuntimeError(
                "phase2_plan_agent_empty_or_invalid_response:"
                + json.dumps(plan_generation_failures, ensure_ascii=False)
            )
        execution = _execute_selected_plans(phase2_result_path, experiment_root, args.config_path or None)
        stage_state["status"] = "passed"
        stage_state["extra"] = {
            "mode": "full_pipeline_generated",
            "phase2_result_path": str(phase2_result_path),
            "selected_skill_count": len(phase2_result.selected_skills),
            **execution,
            "skill_retrieval_mode": str(args.skill_retrieval_mode or "dual"),
        }

    return target_handle_payload, phase2_result_path, target_context_root


def _phase2_plan_generation_failures(phase2_result_path: str | Path) -> list[dict[str, str]]:
    failures: list[dict[str, str]] = []
    skills_root = Path(phase2_result_path).parent / "skills"
    for path in sorted(skills_root.glob("*/plan_candidates.json")):
        payload = load_json(path)
        trace = dict(payload.get("plan_generation_trace") or {})
        if str(trace.get("status") or "") != "plan_generation_failed":
            continue
        failures.append(
            {
                "path": str(path),
                "error_type": str(trace.get("error_type") or ""),
                "error": str(trace.get("error") or ""),
            }
        )
    return failures


def _run_reused_context_and_injector(
    *,
    args: argparse.Namespace,
    experiment_root: Path,
    recorder: MetricsRecorder,
) -> tuple[dict[str, Any], Path, Path]:
    phase1_result_path = Path(str(args.reuse_phase1_result_path or "")).expanduser().resolve()
    shared_context_session_path = Path(
        str(args.reuse_shared_context_session_path or "")
    ).expanduser().resolve()
    if not phase1_result_path.exists():
        raise FileNotFoundError(f"reuse_phase1_result_not_found:{phase1_result_path}")
    if not shared_context_session_path.exists():
        raise FileNotFoundError(
            f"reuse_shared_context_session_not_found:{shared_context_session_path}"
        )

    phase1_payload = load_json(phase1_result_path)
    source_target_handle = dict(phase1_payload.get("target_handle") or {})
    source_instance_id = str(source_target_handle.get("instance_id") or "")
    if source_instance_id and source_instance_id != str(args.instance_id or ""):
        raise RuntimeError(
            "reuse_phase1_instance_mismatch:"
            f"expected={args.instance_id};actual={source_instance_id}"
        )

    recorder.record_stage(
        stage="target_context",
        start_time="",
        end_time="",
        duration_seconds=0.0,
        status="skipped",
        error_type="",
        extra={
            "mode": "reused_from_prior_batch",
            "phase1_result_path": str(phase1_result_path),
            "shared_context_session_path": str(shared_context_session_path),
        },
    )

    with recorder.stage("synthetic_injector") as stage_state:
        phase2_result, phase2_result_path = run_injector_phase2(
            phase1_result_path,
            output_root=experiment_root,
            top_m=args.topM_skills,
            max_plans_per_skill=1,
            same_class_limit=args.same_class_limit,
            related_test_limit=args.related_test_limit,
            graph_limit=args.graph_limit,
            skill_retrieval_mode=args.skill_retrieval_mode,
            **({"structural_exclude_projects": args.structural_exclude_projects}
               if getattr(args, "structural_exclude_projects", None) else {}),
            config_path=args.config_path or None,
            shared_context_session_path=shared_context_session_path,
        )
        plan_generation_failures = _phase2_plan_generation_failures(phase2_result_path)
        if plan_generation_failures:
            raise RuntimeError(
                "phase2_plan_agent_empty_or_invalid_response:"
                + json.dumps(plan_generation_failures, ensure_ascii=False)
            )

        execution = _execute_selected_plans(phase2_result_path, experiment_root, args.config_path or None)
        stage_state["status"] = "passed"
        stage_state["extra"] = {
            "mode": "phase2_recovery_from_reused_context",
            "phase1_result_path": str(phase1_result_path),
            "shared_context_session_path": str(shared_context_session_path),
            "phase2_result_path": str(phase2_result_path),
            "selected_skill_count": len(phase2_result.selected_skills),
            **execution,
            "skill_retrieval_mode": str(args.skill_retrieval_mode or "dual"),
        }

    return phase2_result.target_handle.to_dict(), phase2_result_path, shared_context_session_path.parent


def _remove_path(path: Path) -> None:
    if path.is_symlink() or path.is_file():
        path.unlink()
    elif path.is_dir():
        shutil.rmtree(path)


def _link_or_copy(src: Path, dst: Path) -> dict[str, Any]:
    ensure_dir(dst.parent)
    if dst.exists() or dst.is_symlink():
        _remove_path(dst)
    try:
        os.symlink(src, dst, target_is_directory=src.is_dir())
        return {"status": "linked", "src": str(src), "dst": str(dst)}
    except OSError:
        if src.is_dir():
            shutil.copytree(src, dst)
        else:
            shutil.copy2(src, dst)
        return {"status": "copied", "src": str(src), "dst": str(dst)}


def _phase2_instance_dir(phase2_result_path: str | Path) -> Path:
    phase2_path = Path(phase2_result_path)
    return phase2_path.parent.parent.parent.parent


def _infer_target_context_src(
    *,
    phase2_result_path: str | Path | None,
    target_handle: dict[str, Any],
    fallback_output_root: str | Path | None = None,
) -> Path | None:
    method_slug = safe_fs_name(str(target_handle.get("method_target_id") or ""))
    if phase2_result_path:
        phase2_payload = load_json(phase2_result_path)
        artifacts = dict(phase2_payload.get("artifacts") or {})
        session_path = str(artifacts.get("shared_context_session") or artifacts.get("shared_context_session_path") or "")
        if session_path and Path(session_path).exists():
            return Path(session_path).parent
        candidate = _phase2_instance_dir(phase2_result_path) / "target_context" / method_slug
        if candidate.exists():
            return candidate
    if fallback_output_root:
        instance_slug = safe_fs_name(str(target_handle.get("instance_id") or ""))
        candidate = Path(fallback_output_root) / instance_slug / "target_context" / method_slug
        if candidate.exists():
            return candidate
    return None


def _materialize_m4_artifacts(
    *,
    experiment_root: Path,
    method: str,
    instance_id: str,
    target_handle: dict[str, Any],
    phase2_result_path: str | Path | None,
    tester_result_path: str | Path,
    target_context_src: Path | None = None,
) -> dict[str, Any]:
    instance_slug = safe_fs_name(instance_id)
    method_slug = safe_fs_name(str(target_handle.get("method_target_id") or ""))
    run_dir = experiment_root / "runs" / method / instance_slug / method_slug
    target_context_dir = run_dir / "target_context"
    injector_dir = run_dir / "injector"
    tester_dir = run_dir / "tester"
    for path in [target_context_dir, injector_dir, tester_dir]:
        ensure_dir(path)

    artifacts: dict[str, Any] = {
        "run_dir": str(run_dir),
        "target_context_dir": str(target_context_dir),
        "injector_dir": str(injector_dir),
        "tester_dir": str(tester_dir),
        "links": [],
        "copies": [],
    }

    target_context_src = target_context_src or _infer_target_context_src(
        phase2_result_path=phase2_result_path,
        target_handle=target_handle,
        fallback_output_root=experiment_root,
    )
    if target_context_src and target_context_src.exists():
        artifacts["links"].append(_link_or_copy(target_context_src, target_context_dir / "source"))
        for filename in ["context_base.json", "shared_context_session.json"]:
            src = target_context_src / filename
            if src.exists():
                dst = target_context_dir / filename
                shutil.copy2(src, dst)
                artifacts["copies"].append({"src": str(src), "dst": str(dst)})

    if phase2_result_path:
        injector_src = Path(phase2_result_path).parent.parent
        if injector_src.exists():
            artifacts["links"].append(_link_or_copy(injector_src, injector_dir / "source"))
            shutil.copy2(phase2_result_path, injector_dir / "phase2_result.json")
            artifacts["copies"].append({"src": str(phase2_result_path), "dst": str(injector_dir / "phase2_result.json")})

    tester_result_path = Path(tester_result_path)
    tester_src = tester_result_path.parent
    if tester_src.exists():
        artifacts["links"].append(_link_or_copy(tester_src, tester_dir / "source"))
        shutil.copy2(tester_result_path, tester_dir / "tester_run_result.json")
        artifacts["copies"].append({"src": str(tester_result_path), "dst": str(tester_dir / "tester_run_result.json")})
        tester_payload = load_json(tester_result_path)
        for key, dst_name in [
            ("final_test_suite_path", "final_test_suite.java"),
            ("plan_traces_path", "plan_traces.json"),
        ]:
            src_value = str(tester_payload.get(key) or "")
            if src_value and Path(src_value).exists():
                dst = tester_dir / dst_name
                shutil.copy2(src_value, dst)
                artifacts["copies"].append({"src": src_value, "dst": str(dst)})

    write_json(run_dir / "m4_artifacts.json", artifacts)
    return artifacts


def _usage_dict(raw: dict[str, Any] | None) -> dict[str, int]:
    payload = dict(raw or {})
    return {
        "prompt_tokens": int(payload.get("prompt_tokens") or 0),
        "completion_tokens": int(payload.get("completion_tokens") or 0),
        "total_tokens": int(payload.get("total_tokens") or 0),
        "cached_input_tokens": int(payload.get("cached_input_tokens") or 0),
        "reasoning_tokens": int(payload.get("reasoning_tokens") or 0),
    }


def _estimate_cost_usd(model: str, usage: dict[str, int]) -> float:
    prices = TOKEN_PRICE_PER_1K.get(str(model or "").strip(), {})
    prompt_rate = float(prices.get("prompt") or 0.0)
    completion_rate = float(prices.get("completion") or 0.0)
    prompt_tokens = max(int(usage.get("prompt_tokens") or 0), 0)
    completion_tokens = max(int(usage.get("completion_tokens") or 0), 0)
    return round((prompt_tokens / 1000.0) * prompt_rate + (completion_tokens / 1000.0) * completion_rate, 6)


def _record_agent_call(
    *,
    recorder: MetricsRecorder,
    phase: str,
    agent_name: str,
    model: str,
    round_value: int,
    usage: dict[str, Any] | None,
    success: bool,
    prompt_payload_path: str = "",
    artifact_path: str = "",
    note: str = "",
) -> None:
    if artifact_path:
        for existing in read_jsonl(recorder.paths["agent_calls"]):
            if (str(Path(str(existing.get("artifact_path") or "")).resolve()) == str(Path(artifact_path).resolve())
                    and existing.get("agent_name") == agent_name
                    and existing.get("round") == int(round_value)):
                return
    usage_payload = _usage_dict(dict(usage or {}))
    recorder.record_agent_call(
        {
            "phase": phase,
            "agent_name": agent_name,
            "model": model,
            "round": int(round_value),
            "prompt_tokens": usage_payload["prompt_tokens"],
            "completion_tokens": usage_payload["completion_tokens"],
            "total_tokens": usage_payload["total_tokens"],
            "cached_input_tokens": usage_payload["cached_input_tokens"],
            "reasoning_tokens": usage_payload["reasoning_tokens"],
            "estimated_cost_usd": _estimate_cost_usd(model, usage_payload),
            "latency_seconds": 0,
            "success": bool(success),
            "error_type": "",
            "prompt_payload_path": prompt_payload_path,
            "artifact_path": artifact_path,
            "note": note,
        }
    )


def _record_target_context_agent_calls(
    *,
    recorder: MetricsRecorder,
    shared_context_session_path: str | Path | None,
) -> None:
    if not shared_context_session_path:
        return
    path = Path(shared_context_session_path)
    if not path.exists():
        return
    payload = load_json(path)
    planner_trace = list(payload.get("planner_trace") or [])
    for index, trace in enumerate(planner_trace, start=1):
        decision_meta = dict(trace.get("decision_meta") or {})
        _record_agent_call(
            recorder=recorder,
            phase="target_context",
            agent_name="target_context_planner",
            model=str(decision_meta.get("model") or ((payload.get("options") or {}).get("planner_model") or "")),
            round_value=int(trace.get("round_index") or index),
            usage=dict(decision_meta.get("usage") or {}),
            success=True,
            artifact_path=str(path),
            note=f"planner_round_{int(trace.get('round_index') or index)}",
        )


def _record_phase2_agent_calls(
    *,
    recorder: MetricsRecorder,
    phase2_result_path: str | Path | None,
) -> None:
    if not phase2_result_path:
        return
    skills_root = Path(phase2_result_path).parent / "skills"
    if skills_root.exists():
        for index, plan_candidates_path in enumerate(sorted(skills_root.glob("*/plan_candidates.json")), start=1):
            payload = load_json(plan_candidates_path)
            trace = dict(payload.get("plan_generation_trace") or {})
            meta = dict(trace.get("plan_decision_meta") or {})
            _record_agent_call(
                recorder=recorder,
                phase="synthetic_injection",
                agent_name="phase2_plan_agent",
                model=str(trace.get("model") or ""),
                round_value=index,
                usage=dict(meta.get("usage") or {}),
                success=bool(payload.get("plan_candidates")),
                prompt_payload_path=str(plan_candidates_path),
                artifact_path=str(plan_candidates_path),
                note=f"skill_id={payload.get('skill_id') or ''}",
            )

    phase2_path = Path(phase2_result_path)
    trace_source_phase2_paths: list[Path] = []
    if phase2_path.exists():
        trace_source_phase2_paths.append(phase2_path)
        try:
            phase2_payload = load_json(phase2_path)
        except Exception:
            phase2_payload = {}
        artifacts = dict(phase2_payload.get("artifacts") or {})
        for raw_path in [
            str(artifacts.get("phase2_result") or ""),
            str(artifacts.get("source_phase2_result_path") or ""),
        ]:
            if raw_path:
                candidate = Path(raw_path)
                if candidate.exists():
                    trace_source_phase2_paths.append(candidate)

    seen_executor_roots: set[str] = set()
    for trace_source_phase2_path in trace_source_phase2_paths:
        executor_root = trace_source_phase2_path.parent.parent / "executor"
        executor_root_key = str(executor_root.resolve()) if executor_root.exists() else str(executor_root)
        if executor_root_key in seen_executor_roots:
            continue
        seen_executor_roots.add(executor_root_key)
        if not executor_root.exists():
            continue
        for execution_trace_path in sorted(executor_root.glob("*/execution_trace.json")):
            try:
                trace_payload = load_json(execution_trace_path)
            except Exception:
                continue
            validation = dict(trace_payload.get("semantic_validation") or {})
            if not validation:
                continue
            agent_meta = dict(validation.get("agent_meta") or {})
            _record_agent_call(
                recorder=recorder,
                phase="semantic_injection_validation",
                agent_name="injector_semantic_validator",
                model=str(agent_meta.get("model") or ""),
                round_value=1,
                usage=dict(agent_meta.get("token_usage") or {}),
                success=str(validation.get("status") or "") == "completed",
                prompt_payload_path=str(execution_trace_path.parent / "semantic_validation.json"),
                artifact_path=str(execution_trace_path),
                note=f"plan_id={trace_payload.get('plan_id') or ''};verdict={validation.get('verdict') or ''}",
            )


def _record_tester_agent_calls(
    *,
    recorder: MetricsRecorder,
    tester_result_path: str | Path,
) -> None:
    tester_result_path = Path(tester_result_path)
    if tester_result_path.is_file():
        tester_payload = load_json(tester_result_path)
        if tester_payload.get("source_tester_result_path"):
            tester_result_path = Path(tester_payload["source_tester_result_path"])
    tester_root = tester_result_path.parent
    tester_method_root = tester_root.parent if tester_root.name == "single_suite" else tester_root
    if not tester_method_root.exists():
        return
    agent_meta_paths = sorted(tester_method_root.glob("**/*agent_meta.json"))
    agent_meta_paths = [path for path in agent_meta_paths if "llm_requests" not in path.parts]
    for index, agent_meta_path in enumerate(agent_meta_paths, start=1):
        meta = load_json(agent_meta_path)
        rel = str(agent_meta_path.relative_to(tester_method_root)).replace("\\", "/")
        prompt_payload_path = str(agent_meta_path.with_name(agent_meta_path.name.replace("agent_meta.json", "prompt_payload.json")))
        if any(
            marker in f"/{rel}"
            for marker in ("/target_method_summary/", "/mutgen_summary/")
        ):
            phase = "baseline_test_generation"
            agent_name = "target_method_semantic_summarizer"
        else:
            phase = ("baseline_test_generation" if "/baseline/" in f"/{rel}" else
                     "coverage_guided_generation" if "/coverup/" in f"/{rel}" else
                     "mutation_guided_generation" if "/mutation/" in f"/{rel}" else "variant_strengthening")
            if phase == "baseline_test_generation":
                prompt_payload = load_json(Path(prompt_payload_path)) if Path(prompt_payload_path).exists() else {}
                prompt_mode = str(prompt_payload.get("prompt_mode") or meta.get("prompt_mode") or "")
                agent_name = {
                    "kite_default": "tester_kite_baseline_generator",
                    "chatunitest_iterative": "tester_chatunitest_generator",
                    "direct_llm_one_shot": "tester_direct_llm_generator",
                    "mutgen_paper_strict": "tester_mutgen_baseline_generator",
                    "generic_default": "tester_generic_baseline_generator",
                }.get(prompt_mode, "tester_baseline_agent")
            else:
                agent_name = {"coverage_guided_generation": "coverup_agent",
                    "mutation_guided_generation": "tester_mutation_agent"}.get(phase, "tester_variant_agent")
        round_value = 0
        try:
            round_value = int(str(agent_meta_path.parent.name).split("_")[-1])
        except Exception:
            round_value = 0
        _record_agent_call(
            recorder=recorder,
            phase=phase,
            agent_name=agent_name,
            model=str(meta.get("model") or ""),
            round_value=round_value,
            usage=dict(meta.get("token_usage") or {}),
            success=str(meta.get("status") or "passed") not in {"failed", "retryable_failure"},
            prompt_payload_path=prompt_payload_path if Path(prompt_payload_path).exists() else "",
            artifact_path=str(agent_meta_path),
            note=(
                f"{str(meta.get('generation_mode') or '')};"
                f"consumer_method={str(meta.get('consumer_method') or '')};"
                f"prompt_mode={str(meta.get('prompt_mode') or '')}"
            ),
        )


def _record_ktester_agent_calls(
    *,
    recorder: MetricsRecorder,
    tester_result_path: str | Path,
) -> None:
    tester_payload = load_json(tester_result_path)
    artifacts = dict(tester_payload.get("artifacts") or {})
    usage_path = Path(str(artifacts.get("ktester_usage") or ""))
    if not usage_path.is_file():
        return
    for index, row in enumerate(read_jsonl(usage_path), start=1):
        _record_agent_call(
            recorder=recorder,
            phase="baseline_test_generation",
            agent_name="ktester_llm",
            model=str(row.get("model") or (tester_payload.get("environment") or {}).get("ktester_model") or ""),
            round_value=index,
            usage=dict(row.get("token_usage") or {}),
            success=bool(row.get("success", True)),
            artifact_path=str(usage_path),
            note=f"request_id={str(row.get('request_id') or '')}",
        )


def _record_persisted_generation_calls(*, recorder: MetricsRecorder, experiment_root: Path) -> None:
    """Ingest failed generations even when no tester result was produced."""
    method_roots = {
        experiment_root.joinpath(*path.relative_to(experiment_root).parts[:3])
        for path in experiment_root.glob("*/tester/*/**/*agent_meta.json")
    }
    for method_root in sorted(method_roots):
        _record_tester_agent_calls(recorder=recorder,
            tester_result_path=method_root / "single_suite" / "tester_run_result.json")
    for usage_path in sorted(experiment_root.glob("runs/ktester/*/*/metrics/ktester_usage.jsonl")):
        for index, row in enumerate(read_jsonl(usage_path), start=1):
            _record_agent_call(recorder=recorder, phase="baseline_test_generation",
                agent_name="ktester_llm", model=str(row.get("model") or ""), round_value=index,
                usage=dict(row.get("token_usage") or {}), success=bool(row.get("success", True)),
                artifact_path=str(usage_path), note=f"request_id={str(row.get('request_id') or '')}")


def _record_real_agent_calls(
    *,
    recorder: MetricsRecorder,
    phase2_result_path: str | Path | None,
    tester_result_path: str | Path,
    shared_context_session_path: str | Path | None,
) -> None:
    tester_payload = load_json(tester_result_path)
    reused_seed = bool((tester_payload.get("seed_reuse") or {}).get("enabled"))
    if not reused_seed:
        _record_target_context_agent_calls(
            recorder=recorder,
            shared_context_session_path=shared_context_session_path,
        )
        _record_phase2_agent_calls(
            recorder=recorder,
            phase2_result_path=phase2_result_path,
        )
    _record_tester_agent_calls(
        recorder=recorder,
        tester_result_path=tester_result_path,
    )


def _write_cost_summary(
    *,
    recorder: MetricsRecorder,
) -> Path:
    agent_call_rows = read_jsonl(recorder.paths["agent_calls"])
    stage_rows = read_jsonl(recorder.paths["stage_times"])
    summary = summarize_agent_calls(
        agent_call_rows,
        experiment_id=recorder.experiment_id,
        method=recorder.method,
        project=recorder.project,
        instance_id=recorder.instance_id,
        method_target_id=recorder.method_target_id,
        stage_rows=stage_rows,
    )
    write_json(recorder.paths["cost_summary"], summary)
    return recorder.paths["cost_summary"]


def _empty_stage_usage() -> dict[str, Any]:
    return {
        "call_count": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
        "cached_input_tokens": 0,
        "reasoning_tokens": 0,
        "estimated_cost_usd": 0.0,
    }


def _usage_for_phases(rows: list[dict[str, Any]], phases: set[str]) -> dict[str, Any]:
    usage = _empty_stage_usage()
    for row in rows:
        if str(row.get("phase") or "") not in phases:
            continue
        usage["call_count"] += 1
        for key in ["prompt_tokens", "completion_tokens", "total_tokens", "cached_input_tokens", "reasoning_tokens"]:
            usage[key] += int(row.get(key) or 0)
        usage["estimated_cost_usd"] = round(
            float(usage.get("estimated_cost_usd") or 0.0) + float(row.get("estimated_cost_usd") or 0.0),
            6,
        )
    return usage


def _stage_row_by_name(rows: list[dict[str, Any]], stage: str) -> dict[str, Any]:
    for row in rows:
        if str(row.get("stage") or "") == stage:
            return row
    return {}


def _status_to_success_rate(status: str) -> float | None:
    normalized = str(status or "")
    if normalized == "passed":
        return 1.0
    if normalized == "failed":
        return 0.0
    return None


def _stage_time_from_row(stage_row: dict[str, Any]) -> tuple[float, str, dict[str, Any]]:
    if not stage_row:
        return 0.0, "missing", {}
    return (
        float(stage_row.get("duration_seconds") or 0.0),
        str(stage_row.get("status") or "unknown"),
        {key: value for key, value in stage_row.items() if key not in {"duration_seconds", "status"}},
    )


def _build_stage_breakdown_payload(
    *,
    recorder: MetricsRecorder,
    tester_result_path: str | Path,
) -> dict[str, Any]:
    agent_rows = read_jsonl(recorder.paths["agent_calls"])
    stage_rows = read_jsonl(recorder.paths["stage_times"])
    tester_payload = load_json(tester_result_path)
    tester_timings = dict(tester_payload.get("stage_timings") or {})

    def build_row(
        *,
        stage: str,
        phases: set[str],
        duration_seconds: float,
        status: str,
        source: str,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        usage = _usage_for_phases(agent_rows, phases)
        success_rate = _status_to_success_rate(status)
        return {
            "project": recorder.project,
            "method": recorder.method,
            "instance_id": recorder.instance_id,
            "method_target_id": recorder.method_target_id,
            "stage": stage,
            "total_tokens": int(usage.get("total_tokens") or 0),
            "avg_tokens_per_target": int(usage.get("total_tokens") or 0),
            "prompt_tokens": int(usage.get("prompt_tokens") or 0),
            "completion_tokens": int(usage.get("completion_tokens") or 0),
            "estimated_cost_usd": float(usage.get("estimated_cost_usd") or 0.0),
            "avg_llm_calls_per_target": int(usage.get("call_count") or 0),
            "total_time_seconds": round(float(duration_seconds or 0.0), 4),
            "avg_time_per_target_seconds": round(float(duration_seconds or 0.0), 4),
            "stage_success_rate": success_rate,
            "status": status,
            "source": source,
            "metadata": dict(metadata or {}),
        }

    target_context_time, target_context_status, target_context_meta = _stage_time_from_row(
        _stage_row_by_name(stage_rows, "target_context")
    )
    injector_time, injector_status, injector_meta = _stage_time_from_row(
        _stage_row_by_name(stage_rows, "synthetic_injector")
    )
    baseline_timing = dict(tester_timings.get("baseline_tester_generation") or {})
    mutation_timing = dict(tester_timings.get("mutation_guided_strengthening") or {})
    strengthening_timing = dict(tester_timings.get("tester_strengthening") or {})

    rows = [
        build_row(
            stage="context_recall",
            phases={"target_context"},
            duration_seconds=target_context_time,
            status=target_context_status,
            source="stage_times.target_context",
            metadata=target_context_meta,
        ),
        build_row(
            stage="injector",
            phases={"synthetic_injection", "semantic_injection_validation"},
            duration_seconds=injector_time,
            status=injector_status,
            source="stage_times.synthetic_injector",
            metadata=injector_meta,
        ),
        build_row(
            stage="baseline_tester_generation",
            phases={"baseline_test_generation"},
            duration_seconds=float(baseline_timing.get("duration_seconds") or 0.0),
            status=str(baseline_timing.get("status") or "missing"),
            source="tester_run_result.stage_timings.baseline_tester_generation",
            metadata=baseline_timing,
        ),
        build_row(
            stage="mutation_guided_strengthening",
            phases=set(),
            duration_seconds=float(mutation_timing.get("duration_seconds") or 0.0),
            status=str(mutation_timing.get("status") or "missing"),
            source="tester_run_result.stage_timings.mutation_guided_strengthening",
            metadata=mutation_timing,
        ),
        build_row(
            stage="tester_strengthening",
            phases={"variant_strengthening"},
            duration_seconds=float(strengthening_timing.get("duration_seconds") or 0.0),
            status=str(strengthening_timing.get("status") or "missing"),
            source="tester_run_result.stage_timings.tester_strengthening",
            metadata={
                key: value
                for key, value in strengthening_timing.items()
                if key != "steps"
            },
        ),
    ]
    return {
        "schema_version": "bugforge.experiment_3_1.stage_breakdown.v1",
        "experiment_id": recorder.experiment_id,
        "project": recorder.project,
        "method": recorder.method,
        "instance_id": recorder.instance_id,
        "method_target_id": recorder.method_target_id,
        "generated_at": now_iso(),
        "target_count": 1,
        "rows": rows,
    }


def _write_stage_breakdown(
    *,
    recorder: MetricsRecorder,
    tester_result_path: str | Path,
) -> Path:
    payload = _build_stage_breakdown_payload(
        recorder=recorder,
        tester_result_path=tester_result_path,
    )
    write_json(recorder.paths["stage_breakdown"], payload)
    return recorder.paths["stage_breakdown"]


def _safe_ratio(numerator: int, denominator: int) -> float | None:
    if denominator <= 0:
        return None
    return round(float(numerator) / float(denominator), 4)


def _summarize_history_step(step: dict[str, Any]) -> dict[str, Any]:
    history_required = bool(step.get("history_regression_required"))
    promoted_to_canonical = bool(step.get("promoted_to_canonical"))
    gate_paths = [str(path) for path in (step.get("history_regression_gate_paths") or []) if str(path)]
    gate_artifacts: list[dict[str, Any]] = []
    for raw_path in gate_paths:
        gate_path = Path(raw_path)
        payload: dict[str, Any] = {}
        status = "missing"
        if gate_path.exists():
            try:
                payload = load_json(gate_path)
                status = str(payload.get("status") or "")
            except Exception as exc:  # pragma: no cover - defensive readback
                status = f"read_error:{exc.__class__.__name__}"
        gate_artifacts.append(
            {
                "path": raw_path,
                "status": status,
                "checked_history_count": int(payload.get("checked_history_count") or 0),
                "failed_history_count": int(payload.get("failed_history_count") or 0),
                "failed_history_plan_ids": list(payload.get("failed_history_plan_ids") or []),
            }
        )

    gate_triggered = bool(gate_artifacts)
    gate_passed = gate_triggered and all(str(item.get("status") or "") == "passed" for item in gate_artifacts)

    if not history_required:
        history_status = "not_required"
    elif gate_triggered and gate_passed:
        history_status = "passed"
    elif gate_triggered:
        history_status = "gate_failed_preserved" if not promoted_to_canonical else "gate_failed_promoted"
    else:
        history_status = "not_triggered_preserved" if not promoted_to_canonical else "not_triggered_promoted"

    history_preserved = history_status in {
        "not_required",
        "passed",
        "gate_failed_preserved",
        "not_triggered_preserved",
    }
    return {
        "history_regression_required": history_required,
        "history_regression_gate_triggered": gate_triggered,
        "history_regression_gate_passed": gate_passed,
        "history_regression_status": history_status,
        "history_regression_preserved": history_preserved,
        "history_regression_gate_artifacts": gate_artifacts,
    }


def _build_process_diagnostics_payload(
    *,
    tester_payload: dict[str, Any],
    tester_result_path: str | Path,
    phase2_result_path: str | Path | None = None,
) -> dict[str, Any]:
    tester_result_path = Path(tester_result_path)
    variant_results = list(tester_payload.get("variant_results") or [])
    killed_plan_ids = [str(plan_id) for plan_id in (tester_payload.get("killed_plan_ids") or []) if str(plan_id)]
    surviving_plan_ids = [str(plan_id) for plan_id in (tester_payload.get("surviving_plan_ids") or []) if str(plan_id)]
    outcome_summary = dict(tester_payload.get("variant_outcome_summary") or {})
    phase2_result_path = phase2_result_path or _infer_phase2_result_path_from_tester(
        tester_payload=tester_payload,
        tester_result_path=tester_result_path,
    )
    executor_diag = _build_executor_diagnostics(phase2_result_path)
    accepted_plan_ids = [str(plan_id) for plan_id in (executor_diag.get("accepted_plan_ids") or []) if str(plan_id)]
    accepted_plan_id_set = set(accepted_plan_ids)

    plan_traces_path = Path(str(tester_payload.get("plan_traces_path") or ""))
    raw_steps: list[dict[str, Any]] = []
    if plan_traces_path.exists():
        try:
            raw_steps = list((load_json(plan_traces_path).get("steps") or []))
        except Exception:
            raw_steps = []

    step_diagnostics: list[dict[str, Any]] = []
    for step in raw_steps:
        history_diag = _summarize_history_step(step)
        step_diagnostics.append(
            {
                "order": int(step.get("order") or 0),
                "plan_id": str(step.get("plan_id") or ""),
                "skill_id": str(step.get("skill_id") or ""),
                "skill_name": str(step.get("skill_name") or ""),
                "variant_status": str(step.get("variant_status") or ""),
                "variant_killed": bool(step.get("variant_killed")),
                "effective_kill": bool(step.get("effective_kill")),
                "accepted_discriminative_status": str(step.get("accepted_discriminative_status") or ""),
                "infra_timeout_only": bool(step.get("infra_timeout_only")),
                "promoted_to_canonical": bool(step.get("promoted_to_canonical")),
                **history_diag,
            }
        )

    tester_variant_count = len(variant_results)
    tester_killed_plan_count = sum(1 for row in variant_results if bool(row.get("variant_killed")))
    behavioral_kill_count = int(outcome_summary.get("behavioral_kill_count") or 0)
    timeout_kill_count = int(outcome_summary.get("timeout_kill_count") or 0)
    infra_hang_count = int(outcome_summary.get("infra_hang_count") or 0)
    behavioral_kill_plan_ids = [
        str(plan_id) for plan_id in (outcome_summary.get("behavioral_kill_plan_ids") or []) if str(plan_id)
    ]
    effective_kill_plan_ids_raw = [
        str(plan_id) for plan_id in (outcome_summary.get("effective_kill_plan_ids") or []) if str(plan_id)
    ]
    effective_timeout_kill_plan_ids = [
        str(plan_id) for plan_id in (outcome_summary.get("effective_timeout_kill_plan_ids") or []) if str(plan_id)
    ]
    infra_hang_plan_ids = [
        str(plan_id) for plan_id in (outcome_summary.get("infra_hang_plan_ids") or []) if str(plan_id)
    ]
    effective_killed_plan_ids = [
        plan_id
        for plan_id in killed_plan_ids
        if plan_id in accepted_plan_id_set and plan_id not in set(infra_hang_plan_ids)
    ]
    effective_killed_plan_id_set = set(effective_killed_plan_ids)
    effective_surviving_plan_ids = [plan_id for plan_id in accepted_plan_ids if plan_id not in effective_killed_plan_id_set]
    effective_synthetic_bug_count = int(executor_diag.get("executor_accepted_count") or 0)
    synthetic_killed_count = len(effective_killed_plan_ids)
    synthetic_surviving_count = max(effective_synthetic_bug_count - synthetic_killed_count, 0)
    effective_synthetic_kill_rate = _safe_ratio(synthetic_killed_count, effective_synthetic_bug_count)

    history_required_steps = [row for row in step_diagnostics if bool(row.get("history_regression_required"))]
    history_required_count = len(history_required_steps)
    history_gate_triggered_count = sum(1 for row in history_required_steps if bool(row.get("history_regression_gate_triggered")))
    history_gate_passed_count = sum(1 for row in history_required_steps if bool(row.get("history_regression_gate_passed")))
    history_preserved_count = sum(1 for row in history_required_steps if bool(row.get("history_regression_preserved")))

    return {
        "schema_version": "bugforge.experiment_3_1.process_diagnostics.v1",
        "target_handle": dict(tester_payload.get("target_handle") or {}),
        "tester_result_path": str(tester_result_path),
        "plan_traces_path": str(plan_traces_path) if plan_traces_path.exists() else "",
        "tester_final_status": str(tester_payload.get("final_status") or ""),
        "selected_plan_count": int(executor_diag.get("selected_plan_count") or 0),
        "executor_accepted_count": int(executor_diag.get("executor_accepted_count") or 0),
        "executor_rejected_precheck_count": int(executor_diag.get("executor_rejected_precheck_count") or 0),
        "executor_rejected_compile_count": int(executor_diag.get("executor_rejected_compile_count") or 0),
        "executor_rejected_semantic_count": int(executor_diag.get("executor_rejected_semantic_count") or 0),
        "semantic_validation_count": int(executor_diag.get("semantic_validation_count") or 0),
        "semantic_validation_pass_count": int(executor_diag.get("semantic_validation_pass_count") or 0),
        "semantic_validation_reject_count": int(executor_diag.get("semantic_validation_reject_count") or 0),
        "semantic_validation_status_counts": dict(executor_diag.get("semantic_validation_status_counts") or {}),
        "semantic_validation_verdict_counts": dict(executor_diag.get("semantic_validation_verdict_counts") or {}),
        "semantic_validation_reject_plan_ids": list(executor_diag.get("semantic_validation_reject_plan_ids") or []),
        "effective_synthetic_bug_count": effective_synthetic_bug_count,
        "effective_synthetic_kill_count": synthetic_killed_count,
        "effective_synthetic_surviving_count": synthetic_surviving_count,
        "effective_synthetic_kill_rate": effective_synthetic_kill_rate,
        "effective_behavioral_kill_count": behavioral_kill_count,
        "effective_timeout_kill_count": timeout_kill_count,
        "infra_hang_count": infra_hang_count,
        "synthetic_bug_count": effective_synthetic_bug_count,
        "synthetic_killed_count": synthetic_killed_count,
        "synthetic_surviving_count": synthetic_surviving_count,
        "synthetic_kill_rate": effective_synthetic_kill_rate,
        "behavioral_kill_plan_ids": behavioral_kill_plan_ids,
        "effective_kill_plan_ids_raw": effective_kill_plan_ids_raw,
        "effective_timeout_kill_plan_ids": effective_timeout_kill_plan_ids,
        "infra_hang_plan_ids": infra_hang_plan_ids,
        "tester_variant_count": tester_variant_count,
        "tester_killed_plan_count": tester_killed_plan_count,
        "executor_trace_count": int(executor_diag.get("executor_trace_count") or 0),
        "executor_missing_trace_count": int(executor_diag.get("executor_missing_trace_count") or 0),
        "executor_status_counts": dict(executor_diag.get("executor_status_counts") or {}),
        "effective_killed_plan_ids": effective_killed_plan_ids,
        "effective_surviving_plan_ids": effective_surviving_plan_ids,
        "history_regression_required_count": history_required_count,
        "history_regression_gate_triggered_count": history_gate_triggered_count,
        "history_regression_gate_passed_count": history_gate_passed_count,
        "history_regression_preserved_count": history_preserved_count,
        "history_gate_pass_rate": _safe_ratio(history_preserved_count, history_required_count),
        "history_gate_strict_pass_rate": _safe_ratio(history_gate_passed_count, history_gate_triggered_count),
        "killed_plan_ids": killed_plan_ids,
        "surviving_plan_ids": surviving_plan_ids,
        "step_diagnostics": step_diagnostics,
    }


def _write_process_diagnostics(
    *,
    recorder: MetricsRecorder,
    tester_result_path: str | Path,
    phase2_result_path: str | Path | None = None,
) -> Path:
    tester_payload = load_json(tester_result_path)
    summary = _build_process_diagnostics_payload(
        tester_payload=tester_payload,
        tester_result_path=tester_result_path,
        phase2_result_path=phase2_result_path,
    )
    write_json(recorder.paths["process_diagnostics"], summary)
    return recorder.paths["process_diagnostics"]


def _record_reuse_or_prepare_stages(
    *,
    recorder: MetricsRecorder,
    phase2_result_path: str | Path | None,
    target_context_src: Path | None,
) -> None:
    synthetic_status = "passed" if phase2_result_path and Path(phase2_result_path).exists() else "skipped"
    recorder.record_stage(
        stage="synthetic_injector",
        start_time="",
        end_time="",
        duration_seconds=0.0,
        status=synthetic_status,
        error_type="",
        extra={
            "mode": "reused_phase2_result" if synthetic_status == "passed" else "missing_phase2_result",
            "phase2_result_path": str(phase2_result_path or ""),
        },
    )
    target_context_status = "passed" if target_context_src and target_context_src.exists() else "skipped"
    recorder.record_stage(
        stage="target_context",
        start_time="",
        end_time="",
        duration_seconds=0.0,
        status=target_context_status,
        error_type="",
        extra={
            "mode": "reused_shared_context" if target_context_status == "passed" else "not_materialized_yet",
            "target_context_path": str(target_context_src or ""),
        },
    )


def _apply_mutgen_target_metrics_override(
    *,
    method: str,
    tester_result: dict[str, Any] | None,
    target_metrics_payload: dict[str, Any] | None,
) -> tuple[dict[str, Any], bool]:
    payload = dict(target_metrics_payload or {})
    if str(method or "").strip().lower() != "mutgen_style":
        return payload, False
    tester_payload = dict(tester_result or {})
    stage_timings = dict(tester_payload.get("stage_timings") or {})
    mutation_stage = dict(stage_timings.get("mutation_guided_strengthening") or {})
    if "final_mutation_score" not in mutation_stage:
        return payload, False
    try:
        final_score = float(mutation_stage.get("final_mutation_score"))
    except (TypeError, ValueError):
        return payload, False
    previous = payload.get("target_method_mutation_score_generated")
    try:
        previous_score = float(previous) if previous is not None else None
    except (TypeError, ValueError):
        previous_score = None
    payload["target_method_mutation_score_generated_measured"] = previous
    payload["target_method_mutation_score_generated"] = round(final_score, 4)
    payload["target_method_mutation_score_source"] = "mutation_guided_result.final_mutation_score"
    result_path = str(mutation_stage.get("result_path") or "").strip()
    if result_path:
        payload["mutation_guided_result_path"] = result_path
    if previous_score is None:
        return payload, True
    return payload, abs(previous_score - final_score) > 1e-9


def _compact_target_metrics_summary(payload: dict[str, Any] | None) -> dict[str, Any]:
    data = dict(payload or {})
    summary_keys = [
        "schema_version",
        "generated_at",
        "instance_id",
        "method",
        "method_target_id",
        "status",
        "coverage_status",
        "mutation_status",
        "target_method_executable_line_total",
        "target_method_executable_line_covered",
        "target_method_executable_line_coverage",
        "target_method_branch_site_total",
        "target_method_branch_site_covered",
        "target_method_branch_site_coverage",
        "target_method_mutants_generated",
        "target_method_mutants_covered",
        "target_method_mutants_killed",
        "target_method_mutants_live",
        "target_method_mutation_score",
        "target_method_mutation_score_covered",
        "target_method_mutation_score_generated",
        "measurement_mode",
        "collection_skipped",
        "skip_reason",
        "coverage_available",
        "mutation_score_available",
    ]
    return {key: data.get(key) for key in summary_keys if key in data}


def _merge_json_file(path: str | Path, updates: dict[str, Any]) -> dict[str, Any]:
    payload = load_json(path)
    payload.update(dict(updates or {}))
    write_json(Path(path), payload)
    return payload


def _run_or_reuse_tester(
    args: argparse.Namespace,
    experiment_root: Path,
    *,
    fixed_workspace_dir: str | Path | None = None,
    workspace_root: str | Path | None = None,
) -> tuple[dict[str, Any], Path]:
    if args.reuse_tester_result_path:
        source = Path(args.reuse_tester_result_path)
        payload = load_json(source)
        payload["source_tester_result_path"] = str(source.resolve())
        # Metrics are merged into this file later; keep the source run immutable.
        path = experiment_root / "reuse_inputs" / "tester_run_result.json"
        suite = Path(str(payload.get("final_test_suite_path") or ""))
        if suite.is_file():
            source_path = suite.as_posix()
            marker = "/src/test/"
            relative_suite = (source_path[source_path.index(marker) + 1:]
                              if marker in source_path else "src/test/java/" + suite.name)
            copied_suite = path.parent / "suite" / relative_suite
            ensure_dir(copied_suite.parent)
            shutil.copy2(suite, copied_suite)
            payload["final_test_suite_path"] = str(copied_suite)
        write_json(path, payload)
        return payload, path
    if not args.phase2_result_path:
        raise RuntimeError("phase2_result_path_required_when_not_reusing_tester")
    normalized_method = str(args.method or '').strip().lower()
    variant_max_rounds = args.variant_max_rounds
    baseline_max_rounds = args.baseline_max_rounds
    mutation_max_rounds = args.mutation_max_rounds
    baseline_loop_mode = 'stateless' if bool(args.disable_tester_memory) else args.baseline_loop_mode
    baseline_allow_candidate_repair = True
    baseline_allow_fallback_test = False
    if normalized_method == 'chatunitest_style':
        variant_max_rounds = 0
    elif normalized_method == 'direct_llm':
        variant_max_rounds = 0
        baseline_max_rounds = 1
        baseline_loop_mode = 'stateless'
        baseline_allow_candidate_repair = False
        baseline_allow_fallback_test = False
    elif normalized_method == 'coverup_style':
        variant_max_rounds = 0
    elif normalized_method == 'mutgen_style':
        variant_max_rounds = 0
        if mutation_max_rounds == 3:
            mutation_max_rounds = 4
    if bool(args.disable_injection_enhancement):
        variant_max_rounds = 0
    result, result_path = run_tester_suite(
        phase2_result_path=args.phase2_result_path,
        fixed_workspace_dir=fixed_workspace_dir,
        workspace_root=workspace_root,
        output_root=experiment_root,
        baseline_max_rounds=baseline_max_rounds,
        baseline_loop_mode=baseline_loop_mode,
        variant_max_rounds=variant_max_rounds,
        variant_loop_strategy=args.variant_loop_strategy,
        mutation_max_rounds=mutation_max_rounds,
        mutation_plateau_patience=args.mutation_plateau_patience,
        mutation_topk_live=args.mutation_topk_live,
        mutation_reuse_mode=args.mutation_reuse_mode,
        same_class_limit=args.same_class_limit,
        related_test_limit=args.related_test_limit,
        graph_limit=args.graph_limit,
        retrieval_mode=args.retrieval_mode,
        max_recall_rounds=args.max_recall_rounds,
        max_tools_per_round=args.max_tools_per_round,
        max_plan_bundles=(args.phase2_plan_limit if int(args.phase2_plan_limit or 0) > 0 else None),
        reuse_baseline_case_path=args.reuse_baseline_case_path or None,
        reuse_baseline_result_path=args.reuse_baseline_result_path or None,
        strict_reused_baseline=bool(args.reuse_baseline_case_path or args.reuse_baseline_result_path),
        skip_variant_strengthening=bool(getattr(args, 'skip_variant_strengthening', False)),
        config_path=args.config_path or None,
        allow_agent_fallback=not args.disallow_agent_fallback,
        suite_mode="kite" if normalized_method == "ours" else normalized_method,
        disable_injection_enhancement=bool(args.disable_injection_enhancement),
        disable_tester_memory=bool(args.disable_tester_memory),
        baseline_allow_candidate_repair=baseline_allow_candidate_repair,
        baseline_allow_fallback_test=baseline_allow_fallback_test,
        parameter_exploration=bool(getattr(args, 'kite_parameter_exploration', False)),
        temporary_workspace_mode=bool(args.temporary_workspace_root),
        resume=bool(getattr(args, 'resume_tester_suite', False)),
    )
    return result, result_path


def _resolve_precise_target_handle_for_baseline(
    *,
    args: argparse.Namespace,
    experiment_root: Path,
) -> dict[str, Any]:
    records = build_instance_records(
        output_root=experiment_root,
        instance_id=args.instance_id,
    )
    if not records:
        raise RuntimeError(f"instance_record_missing:{args.instance_id}")
    build_repo_context_index(records[0], output_root=experiment_root)
    frozen = _load_frozen_target_handle_payload(args)
    if not frozen:
        return _build_target_handle_from_runtime_primary(
            instance_id=args.instance_id, output_root=experiment_root,
        ).to_dict()
    target = _normalize_frozen_target_payload(
        frozen, instance_id=args.instance_id, method_target_id=args.method_target_id,
    )
    verified = TargetHandle.from_payload(_resolve_runtime_target_from_frozen(
        instance_id=args.instance_id, frozen_target=target, output_root=experiment_root,
    ))
    _assert_frozen_target_identity(verified, frozen, config_path=args.config_path or None)
    _register_verified_runtime_target(verified, output_root=experiment_root)
    return verified.to_dict()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the KITE pipeline for a frozen target.")
    parser.add_argument("--mode", default="smoke")
    parser.add_argument("--method", default="kite", choices=(
        "kite", "ours", "direct_llm", "chatunitest_style", "coverup_style",
        "mutgen_style", "ktester", "evosuite",
    ))
    parser.add_argument("--project", default="")
    parser.add_argument("--instance-id", default="defects4j:Cli:2")
    parser.add_argument("--method-target-id", default="")
    parser.add_argument("--frozen-target-handle-json", default="")
    parser.add_argument("--phase2-result-path", default="")
    parser.add_argument("--reuse-tester-result-path", default="")
    parser.add_argument("--reuse-phase1-result-path", default="")
    parser.add_argument("--reuse-shared-context-session-path", default="")
    parser.add_argument("--reuse-baseline-case-path", default="")
    parser.add_argument("--reuse-baseline-result-path", default="")
    parser.add_argument(
        "--phase2-plan-limit",
        type=int,
        default=0,
        help="When reusing a ranked phase2 result, consume only its top prefix.",
    )
    parser.add_argument("--output-root", default=str(CODE_ROOT / "output"))
    parser.add_argument("--experiment-id", default="")
    parser.add_argument("--defects4j-root", default=os.environ.get("BUGFORGE_DEFECTS4J_ROOT", "external/defects4j"))
    parser.add_argument("--topN-units", type=int, default=50)
    parser.add_argument("--topM-skills", type=int, default=4)
    parser.add_argument("--skill-retrieval-mode", default="dual", choices=["dual", "semantic_only", "structural_only"])
    parser.add_argument("--baseline-max-rounds", type=int, default=5)
    parser.add_argument("--baseline-loop-mode", default="episode_repair", choices=["episode_repair", "legacy", "stateless"])
    parser.add_argument("--disable-tester-memory", action="store_true")
    parser.add_argument("--variant-max-rounds", type=int, default=5)
    parser.add_argument("--variant-loop-strategy", default="",
                        help="Variant strategy, for example per_plan; empty keeps the existing default.")
    parser.add_argument(
        "--skip-variant-strengthening",
        action="store_true",
        help="Skip tester variant strengthening after baseline generation; intended for matrix exploration seed runs.",
    )
    parser.add_argument("--disable-injection-enhancement", action="store_true")
    parser.add_argument("--mutation-max-rounds", type=int, default=4)
    parser.add_argument("--mutation-plateau-patience", type=int, default=1)
    parser.add_argument("--mutation-topk-live", type=int, default=8)
    parser.add_argument("--mutation-reuse-mode", default="fresh", choices=["fresh", "reuse_mutants"])
    parser.add_argument(
        "--skip-coverage-mutation-metrics",
        action="store_true",
        help="Skip coverage and mutation-score collection while retaining token, RBDR, and GS.",
    )
    parser.add_argument("--same-class-limit", type=int, default=2)
    parser.add_argument("--related-test-limit", type=int, default=4)
    parser.add_argument("--graph-limit", type=int, default=4)
    parser.add_argument("--retrieval-mode", default="agent_iterative")
    parser.add_argument("--max-recall-rounds", type=int, default=3)
    parser.add_argument("--max-tools-per-round", type=int, default=3)
    parser.add_argument("--config-path", default="")
    parser.add_argument("--disallow-agent-fallback", action="store_true")
    parser.add_argument("--fast-workspace-root", "--temporary-workspace-root", dest="temporary_workspace_root",
                        default=os.environ.get("BUGFORGE_FAST_WORKSPACE_ROOT", os.environ.get("BUGFORGE_TEMPORARY_WORKSPACE_ROOT", "")),
                        help="Fast-disk root for temporary build and test workspaces across supported methods.")
    parser.add_argument("--evosuite-search-budget", type=int, default=60)
    parser.add_argument("--evosuite-seed", type=int, default=1)
    parser.add_argument("--evosuite-timeout-seconds", type=int, default=180)
    parser.add_argument("--ktester-root", default=os.environ.get("KTESTER_ROOT", "external/KTester"))
    parser.add_argument("--ktester-python", default=os.environ.get("KTESTER_PYTHON", "python3"))
    parser.add_argument("--ktester-pythonpath", default=os.environ.get("KTESTER_PYTHONPATH", ""))
    parser.add_argument("--ktester-timeout-seconds", type=int, default=1800)
    parser.add_argument("--ktester-repair-rounds", type=int, default=5)
    parser.add_argument("--ktester-temperature", type=float, default=None)
    parser.add_argument("--ktester-max-workers", type=int, default=1)
    parser.add_argument("--ktester-java-home", default=os.environ.get("KTESTER_JAVA_HOME", "/usr/lib/jvm/java-17-openjdk-amd64"))
    parser.add_argument("--ktester-keep-workspace", action="store_true")
    parser.add_argument("--kite-parameter-exploration", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--resume-tester-suite", action="store_true", help=argparse.SUPPRESS)
    return parser


def parse_pipeline_args(argv: list[str] | None = None) -> argparse.Namespace:
    from agent.injector.structural_project_filter import resolve_current_project_options, validate_reuse_options

    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        resolve_current_project_options(args)
        validate_reuse_options(args)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    if args.method not in {"kite", "ours"} and (
        args.phase2_result_path or args.reuse_tester_result_path or args.reuse_phase1_result_path
        or args.reuse_shared_context_session_path or args.reuse_baseline_case_path
        or args.reuse_baseline_result_path or args.resume_tester_suite or args.disable_injection_enhancement
    ):
        parser.error("Baseline comparisons require a fresh target without KITE ablations or reused artifacts")
    if args.resume_tester_suite and not args.kite_parameter_exploration:
        parser.error("tester-suite resume is restricted to KITE parameter exploration")
    if args.resume_tester_suite and not args.experiment_id:
        parser.error("--resume-tester-suite requires a stable --experiment-id")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_pipeline_args(argv)
    normalized_method = args.method
    if args.defects4j_root:
        os.environ["BUGFORGE_DEFECTS4J_ROOT"] = str(Path(args.defects4j_root).expanduser())

    experiment_id = args.experiment_id or make_experiment_id(args.mode)
    experiment_root = Path(args.output_root) / experiment_id
    if args.temporary_workspace_root:
        temporary_root = Path(args.temporary_workspace_root).expanduser().resolve()
        persistent_root = experiment_root.expanduser().resolve()
        if temporary_root == persistent_root or temporary_root in persistent_root.parents or persistent_root in temporary_root.parents:
            raise ValueError("temporary workspace root must not overlap the persistent experiment output")
    ensure_dir(experiment_root)
    if args.temporary_workspace_root:
        runtime_workspace_root = (
            Path(args.temporary_workspace_root).expanduser()
            / safe_fs_name(experiment_id)
        )
    else:
        runtime_workspace_root = experiment_root
    ensure_dir(runtime_workspace_root)
    workspace_config_path = experiment_root / "benchmark" / "workspace_config.json"
    if args.kite_parameter_exploration or args.temporary_workspace_root:
        write_json(
            workspace_config_path,
            {
                "schema_version": "bugforge.experiment_3_1.workspace_config.v1",
                "parameter_exploration": bool(args.kite_parameter_exploration),
                "persistent_experiment_root": str(experiment_root),
                "runtime_workspace_root": str(runtime_workspace_root),
                "temporary_workspace_root": str(args.temporary_workspace_root or ""),
                "fast_workspace_root": str(args.temporary_workspace_root or ""),
                "resume_tester_suite": bool(args.resume_tester_suite),
            },
        )
    metrics_paths = init_metrics_files(experiment_root / "metrics")
    target_manifest_path = experiment_root / "benchmark" / "target_manifest.jsonl"
    evaluation_result: dict[str, Any] | None = None
    result_summary_override: dict[str, Any] | None = None
    status = "failed"
    error = ""
    phase2_result_path: str | Path | None = args.phase2_result_path or None
    shared_context_session_path = ""

    recovery_pipeline_mode = bool(
        args.reuse_phase1_result_path or args.reuse_shared_context_session_path
    )
    full_pipeline_mode = not args.phase2_result_path and not args.reuse_tester_result_path
    if full_pipeline_mode and not args.method_target_id:
        args.method_target_id = _resolve_default_method_target_id(
            args=args,
            output_root=experiment_root,
        )
    target_handle = {} if full_pipeline_mode else _load_target_handle(args)
    method_target_id = str(target_handle.get("method_target_id") or args.method_target_id or "")
    recorder = MetricsRecorder(
        experiment_id=experiment_id,
        metrics_dir=experiment_root / "metrics",
        method=args.method,
        project=args.project,
        instance_id=args.instance_id,
        method_target_id=method_target_id,
    )

    try:
        write_run_config(
            experiment_root=experiment_root,
            experiment_id=experiment_id,
            args=args,
            defects4j_root=args.defects4j_root,
        )
        write_repo_state(experiment_root=experiment_root, repo_root=CODE_ROOT)
        write_environment(experiment_root=experiment_root, defects4j_root=args.defects4j_root)

        target_context_src: Path | None = None
        if full_pipeline_mode:
            if recovery_pipeline_mode:
                if not args.reuse_phase1_result_path or not args.reuse_shared_context_session_path:
                    raise RuntimeError(
                        "phase2_recovery_requires_both_reuse_phase1_result_path_"
                        "and_reuse_shared_context_session_path"
                    )
                target_handle, generated_phase2_result_path, target_context_src = (
                    _run_reused_context_and_injector(
                        args=args,
                        experiment_root=experiment_root,
                        recorder=recorder,
                    )
                )
                phase2_result_path = generated_phase2_result_path
                shared_context_session_path = str(args.reuse_shared_context_session_path)
            elif normalized_method == 'chatunitest_style':
                target_handle, generated_shared_context_session_path, target_context_src = _run_full_target_context(
                    args=args,
                    experiment_root=experiment_root,
                    recorder=recorder,
                )
                phase2_result_path = _write_baseline_only_phase2_stub(
                    experiment_root=experiment_root,
                    target_handle=target_handle,
                    shared_context_session_path=generated_shared_context_session_path,
                )
                recorder.record_stage(
                    stage='synthetic_injector',
                    start_time='',
                    end_time='',
                    duration_seconds=0.0,
                    status='skipped',
                    error_type='',
                    extra={
                        'mode': 'chatunitest_style_no_injector',
                        'phase2_result_path': str(phase2_result_path),
                    },
                )
                shared_context_session_path = str(generated_shared_context_session_path)
            elif normalized_method in {'direct_llm', 'mutgen_style', 'coverup_style'}:
                target_handle, phase2_result_path, target_context_src = _run_full_direct_llm_baseline(
                    args=args, experiment_root=experiment_root, recorder=recorder,
                    target_context_mode=f"{normalized_method}_fixed_only_light_context",
                    phase2_stub_mode=f"{normalized_method}_baseline_only",
                )
                recorder.record_stage(
                    stage="synthetic_injector", start_time="", end_time="", duration_seconds=0.0,
                    status="skipped", error_type="",
                    extra={"mode": f"{normalized_method}_no_injector", "phase2_result_path": str(phase2_result_path)},
                )
            elif normalized_method in {'evosuite', 'ktester'}:
                target_handle = _resolve_precise_target_handle_for_baseline(
                    args=args,
                    experiment_root=experiment_root,
                )
                phase2_result_path = _write_baseline_only_phase2_stub(
                    experiment_root=experiment_root,
                    target_handle=target_handle,
                    shared_context_session_path="",
                    mode=f"{normalized_method}_baseline_only",
                )
                recorder.record_stage(
                    stage='target_context',
                    start_time='',
                    end_time='',
                    duration_seconds=0.0,
                    status='skipped',
                    error_type='',
                    extra={
                        'mode': f'{normalized_method}_no_shared_context',
                    },
                )
                recorder.record_stage(
                    stage='synthetic_injector',
                    start_time='',
                    end_time='',
                    duration_seconds=0.0,
                    status='skipped',
                    error_type='',
                    extra={
                        'mode': f'{normalized_method}_no_injector',
                        'phase2_result_path': str(phase2_result_path),
                    },
                )
            else:
                target_handle, generated_phase2_result_path, target_context_src = _run_full_context_and_injector(
                    args=args,
                    experiment_root=experiment_root,
                    recorder=recorder,
                )
                phase2_result_path = generated_phase2_result_path
            args.phase2_result_path = str(phase2_result_path)
            method_target_id = str(target_handle.get("method_target_id") or method_target_id)
            recorder.method_target_id = method_target_id

        fixed_seed = _find_fixed_seed_from_phase2(phase2_result_path)
        with recorder.stage("benchmark_checkout_compile"):
            fixed_dir, buggy_dir, materialize_events = materialize_fixed_and_buggy_workspaces(
                instance_id=args.instance_id,
                fixed_seed_dir=fixed_seed,
                workspaces_dir=runtime_workspace_root / "benchmark" / "workspaces",
                defects4j_root=args.defects4j_root,
            )
            write_json(experiment_root / "benchmark" / "workspace_materialization.json", materialize_events)
            fixed_compile = _compile_checkout(
                checkout_dir=fixed_dir,
                defects4j_root=args.defects4j_root,
                gate_name="benchmark_fixed_compile",
            )
            buggy_compile = _compile_checkout(
                checkout_dir=buggy_dir,
                defects4j_root=args.defects4j_root,
                gate_name="benchmark_buggy_compile",
            )
            write_json(experiment_root / "benchmark" / "fixed_compile_gate.json", fixed_compile)
            write_json(experiment_root / "benchmark" / "buggy_compile_gate.json", buggy_compile)

        fixed_status = "compile_passed" if fixed_compile.get("status") == "passed" else "compile_failed"
        buggy_status = "compile_passed" if buggy_compile.get("status") == "passed" else "compile_failed"
        excluded = fixed_status != "compile_passed" or buggy_status != "compile_passed"
        exclusion_reason = "" if not excluded else f"fixed={fixed_status};buggy={buggy_status}"
        target_manifest_path, _summary_path = write_benchmark_manifest(
            experiment_root=experiment_root,
            project=args.project,
            instance_id=args.instance_id,
            target_handle=target_handle,
            fixed_checkout_status=fixed_status,
            buggy_checkout_status=buggy_status,
            fixed_checkout_dir=str(fixed_dir),
            buggy_checkout_dir=str(buggy_dir),
            excluded=excluded,
            exclusion_reason=exclusion_reason,
        )
        if excluded:
            recorder.record_failure(
                stage="benchmark_manifest",
                failure_type="benchmark_target_excluded",
                message=exclusion_reason,
                artifact_path=str(target_manifest_path),
            )
            raise RuntimeError(f"no_runnable_target:{exclusion_reason}")

        target_context_src = target_context_src or _infer_target_context_src(
            phase2_result_path=phase2_result_path,
            target_handle=target_handle,
        )
        if not shared_context_session_path and target_context_src is not None:
            session_candidate = target_context_src / "shared_context_session.json"
            if session_candidate.exists():
                shared_context_session_path = str(session_candidate)
        if not full_pipeline_mode:
            _record_reuse_or_prepare_stages(
                recorder=recorder,
                phase2_result_path=phase2_result_path,
                target_context_src=target_context_src,
            )

        with recorder.stage("tester_suite") as stage_state:
            if normalized_method == 'evosuite':
                tester_result, tester_result_path = run_evosuite_baseline(
                    experiment_root=experiment_root,
                    instance_id=args.instance_id,
                    target_handle=target_handle,
                    fixed_workspace_dir=fixed_dir,
                    defects4j_root=args.defects4j_root,
                    search_budget=args.evosuite_search_budget,
                    seed=args.evosuite_seed,
                    timeout_seconds=args.evosuite_timeout_seconds,
                    workspace_root=runtime_workspace_root if args.temporary_workspace_root else None,
                )
            elif normalized_method == 'ktester':
                tester_result, tester_result_path = run_ktester_baseline(
                    experiment_root=experiment_root,
                    instance_id=args.instance_id,
                    method_target_id=method_target_id,
                    target_handle=target_handle,
                    fixed_workspace_dir=fixed_dir,
                    defects4j_root=args.defects4j_root,
                    ktester_root=args.ktester_root,
                    ktester_python=args.ktester_python,
                    ktester_pythonpath=args.ktester_pythonpath,
                    ktester_timeout_seconds=args.ktester_timeout_seconds,
                    ktester_repair_rounds=args.ktester_repair_rounds,
                    ktester_temperature=args.ktester_temperature,
                    ktester_max_workers=args.ktester_max_workers,
                    ktester_java_home=args.ktester_java_home,
                    config_path=args.config_path or None,
                    keep_workspace=args.ktester_keep_workspace,
                    workspace_root=runtime_workspace_root if args.temporary_workspace_root else None,
                )
                _record_ktester_agent_calls(
                    recorder=recorder,
                    tester_result_path=tester_result_path,
                )
            else:
                tester_result, tester_result_path = _run_or_reuse_tester(
                    args,
                    experiment_root,
                    fixed_workspace_dir=fixed_dir,
                    workspace_root=runtime_workspace_root,
                )
            generated_suite_dir_for_stage = str((tester_result.get("artifacts") or {}).get("generated_suite_dir") or "")
            stage_state["status"] = "passed" if tester_result.get("final_test_suite_path") or generated_suite_dir_for_stage else "failed"
            stage_state["extra"] = {
                "tester_result_path": str(tester_result_path),
                "tester_final_status": str(tester_result.get("final_status") or ""),
                "generated_suite_dir": generated_suite_dir_for_stage,
            }
        final_test_suite_path = str(tester_result.get("final_test_suite_path") or "")
        external_suite_methods = {'evosuite', 'ktester'}
        generated_suite_dir = str((tester_result.get("artifacts") or {}).get("generated_suite_dir") or "")
        external_suite_available = normalized_method in external_suite_methods and generated_suite_dir and Path(generated_suite_dir).exists()
        if not external_suite_available and (not final_test_suite_path or not Path(final_test_suite_path).exists()):
            baseline_result = dict(tester_result.get("baseline_result") or {})
            tester_final_status = str(tester_result.get("final_status") or tester_result.get("status") or "")
            baseline_status = str(baseline_result.get("status") or "")
            coverage_generation_failed = (
                normalized_method == "coverup_style"
                and tester_final_status == "coverage_guided_generation_failed"
            )
            external_generation_failed = (
                (normalized_method in external_suite_methods and tester_final_status == "failed")
                or coverage_generation_failed
            )
            if (
                external_generation_failed
                or tester_final_status == "baseline_generation_failed"
                or (
                    tester_final_status == "baseline_fallback_completed"
                    and baseline_status == "exhausted_without_valid_test"
                )
            ):
                target_metrics_payload = {
                    "schema_version": "bugforge.target_metrics.v1",
                    "generated_at": now_iso(),
                    "instance_id": args.instance_id,
                    "method": args.method,
                    "method_target_id": method_target_id,
                    "status": "generation_failed",
                    "generation_failed": True,
                    "failure_class": "test_generation_exhausted_without_valid_test",
                    "tester_result_path": str(tester_result_path),
                }
                target_metrics_path = str(experiment_root / "metrics" / "target_metrics_generation_failed.json")
                write_json(Path(target_metrics_path), target_metrics_payload)
                tester_result = _merge_json_file(
                    tester_result_path,
                    {
                        "target_metrics_path": target_metrics_path,
                        "target_metrics": target_metrics_payload,
                    },
                )
                _materialize_m4_artifacts(
                    experiment_root=experiment_root,
                    method=args.method,
                    instance_id=args.instance_id,
                    target_handle=target_handle,
                    phase2_result_path=phase2_result_path,
                    tester_result_path=tester_result_path,
                )
                if normalized_method != 'evosuite':
                    _record_real_agent_calls(
                        recorder=recorder,
                        phase2_result_path=phase2_result_path,
                        tester_result_path=tester_result_path,
                        shared_context_session_path=shared_context_session_path,
                    )
                _write_process_diagnostics(
                    recorder=recorder,
                    tester_result_path=tester_result_path,
                    phase2_result_path=phase2_result_path,
                )
                _write_stage_breakdown(
                    recorder=recorder,
                    tester_result_path=tester_result_path,
                )
                evaluation_result = {
                    "schema_version": "bugforge.experiment_3_1.evaluation_result.v1",
                    "method": args.method,
                    "project": args.project,
                    "instance_id": args.instance_id,
                    "method_target_id": method_target_id,
                    "final_test_suite_path": "",
                    "relative_test_path": "",
                    "fixed_compile_status": "not_run",
                    "fixed_test_status": "not_run",
                    "buggy_compile_status": "not_run",
                    "buggy_test_status": "not_run",
                    "strict_real_bug_detected": False,
                    "failure_class": "test_generation_failed",
                    "target_metrics_path": target_metrics_path,
                    "target_metrics_summary": _compact_target_metrics_summary(target_metrics_payload),
                    "generation_failed": True,
                    "generated_at": now_iso(),
                }
                recorder.record_evaluation(evaluation_result)
                result_summary_override = {
                    "targets": 1,
                    "evaluated_targets": 0,
                    "generation_failed": 1,
                    "fixed_pass": 0,
                    "buggy_compile_pass": 0,
                    "buggy_fail": 0,
                    "strict_real_bug_detected": 0,
                    "target_branch_coverage": None,
                    "target_mutation_score": None,
                }
                status = "completed"
                raise StopIteration("test_generation_failed")
            raise RuntimeError("final_test_suite_missing")

        _materialize_m4_artifacts(
            experiment_root=experiment_root,
            method=args.method,
            instance_id=args.instance_id,
            target_handle=target_handle,
            phase2_result_path=phase2_result_path,
            tester_result_path=tester_result_path,
        )
        if normalized_method not in {'evosuite', 'ktester'}:
            _record_real_agent_calls(
                recorder=recorder,
                phase2_result_path=phase2_result_path,
                tester_result_path=tester_result_path,
                shared_context_session_path=shared_context_session_path,
            )
        _write_process_diagnostics(
            recorder=recorder,
            tester_result_path=tester_result_path,
            phase2_result_path=phase2_result_path,
        )
        _write_stage_breakdown(
            recorder=recorder,
            tester_result_path=tester_result_path,
        )

        _write_cost_summary(recorder=recorder)
        if normalized_method in {'evosuite', 'ktester'}:
            generated_suite_dir = str((tester_result.get("artifacts") or {}).get("generated_suite_dir") or "")
            if not generated_suite_dir:
                raise RuntimeError(f"{normalized_method}_generated_suite_dir_missing")
            evaluation_result = run_evosuite_fixed_buggy_evaluation(
                experiment_root=experiment_root,
                method=args.method,
                project=args.project,
                instance_id=args.instance_id,
                method_target_id=method_target_id,
                generated_suite_dir=generated_suite_dir,
                fixed_workspace_dir=fixed_dir,
                buggy_workspace_dir=buggy_dir,
                defects4j_root=args.defects4j_root,
                recorder=recorder,
                timeout_seconds=args.ktester_timeout_seconds if normalized_method == 'ktester' else args.evosuite_timeout_seconds,
                target_metrics_path='',
                target_metrics_summary={'status': 'pending'},
            )
        else:
            evaluation_result = run_fixed_buggy_evaluation(
                experiment_root=experiment_root,
                method=args.method,
                project=args.project,
                instance_id=args.instance_id,
                method_target_id=method_target_id,
                final_test_suite_path=final_test_suite_path,
                fixed_seed_dir=fixed_dir,
                defects4j_root=args.defects4j_root,
                recorder=recorder,
                config_path=args.config_path or None,
                target_metrics_path='',
                target_metrics_summary={'status': 'pending'},
                workspace_root=(
                    runtime_workspace_root
                    if args.temporary_workspace_root
                    else None
                ),
            )
        # Preserve API usage and the real-bug decision before slow final metrics.
        _write_cost_summary(recorder=recorder)
        write_json(experiment_root / 'metrics' / 'real_bug_result.json', evaluation_result)
        write_experiment_manifest(
            experiment_root=experiment_root,
            experiment_id=experiment_id,
            status='evaluated_pending_metrics',
            method=args.method,
            project=args.project,
            instance_id=args.instance_id,
            target_manifest_path=target_manifest_path,
            metrics_paths=metrics_paths,
            evaluation_result=evaluation_result,
            error='',
        )
        checkpoint_final_metrics(experiment_root)

        target_metrics_payload: dict[str, Any]
        target_metrics_path: str
        with recorder.stage("target_metrics_collection") as stage_state:
            try:
                if args.skip_coverage_mutation_metrics:
                    target_metrics_payload = {
                        "schema_version": "bugforge.target_metrics.v1",
                        "generated_at": now_iso(),
                        "instance_id": args.instance_id,
                        "method": args.method,
                        "method_target_id": method_target_id,
                        "status": "skipped",
                        "collection_skipped": True,
                        "skip_reason": "token_rbdr_gs_exploration",
                        "coverage_available": False,
                        "mutation_score_available": False,
                    }
                    collected_target_metrics_path = (
                        experiment_root / "metrics" / "target_metrics_skipped.json"
                    )
                elif normalized_method in {'evosuite', 'ktester'}:
                    generated_suite_dir = str((tester_result.get("artifacts") or {}).get("generated_suite_dir") or "")
                    if not generated_suite_dir:
                        raise RuntimeError(f"{normalized_method}_generated_suite_dir_missing_for_target_metrics")
                    target_metrics_payload, collected_target_metrics_path = collect_target_metrics(
                        experiment_root=experiment_root,
                        method=args.method,
                        instance_id=args.instance_id,
                        method_target_id=method_target_id,
                        target_handle=target_handle,
                        fixed_workspace_dir=fixed_dir,
                        defects4j_root=args.defects4j_root,
                        generated_suite_dir=generated_suite_dir,
                        config_path=args.config_path or None,
                        workspace_root=runtime_workspace_root if args.temporary_workspace_root else None,
                        top_k_live=args.mutation_topk_live,
                    )
                else:
                    target_metrics_payload, collected_target_metrics_path = collect_target_metrics(
                        experiment_root=experiment_root,
                        method=args.method,
                        instance_id=args.instance_id,
                        method_target_id=method_target_id,
                        target_handle=target_handle,
                        fixed_workspace_dir=fixed_dir,
                        defects4j_root=args.defects4j_root,
                        final_test_suite_path=final_test_suite_path,
                        config_path=args.config_path or None,
                        workspace_root=runtime_workspace_root if args.temporary_workspace_root else None,
                        top_k_live=args.mutation_topk_live,
                    )
                target_metrics_path = str(collected_target_metrics_path)
                mutgen_override_applied = False
                if not args.skip_coverage_mutation_metrics:
                    target_metrics_payload, mutgen_override_applied = _apply_mutgen_target_metrics_override(
                        method=args.method,
                        tester_result=tester_result,
                        target_metrics_payload=target_metrics_payload,
                    )
                if mutgen_override_applied:
                    write_json(Path(target_metrics_path), target_metrics_payload)
                stage_state["status"] = "skipped" if args.skip_coverage_mutation_metrics else "passed"
                stage_state["extra"] = {
                    "target_metrics_path": target_metrics_path,
                    "coverage_mutation_metrics_skipped": bool(args.skip_coverage_mutation_metrics),
                    "skip_reason": "token_rbdr_gs_exploration" if args.skip_coverage_mutation_metrics else "",
                    "coverage": float(target_metrics_payload.get("target_method_branch_site_coverage") or 0.0),
                    "mutation_score_generated": float(target_metrics_payload.get("target_method_mutation_score_generated") or 0.0),
                    "mutation_score_covered": float(target_metrics_payload.get("target_method_mutation_score_covered") or 0.0),
                    "mutgen_override_applied": bool(mutgen_override_applied),
                }
            except Exception as exc:
                target_metrics_payload = {
                    "schema_version": "bugforge.target_metrics.v1",
                    "generated_at": now_iso(),
                    "instance_id": args.instance_id,
                    "method": args.method,
                    "method_target_id": method_target_id,
                    "status": "failed",
                    "error_type": exc.__class__.__name__,
                    "error_message": str(exc),
                }
                target_metrics_path = str(experiment_root / "metrics" / "target_metrics_failed.json")
                write_json(Path(target_metrics_path), target_metrics_payload)
                stage_state["status"] = "failed"
                stage_state["error_type"] = exc.__class__.__name__
                stage_state["extra"] = {
                    "target_metrics_path": target_metrics_path,
                    "error_message": str(exc),
                }
                recorder.record_failure(
                    stage="target_metrics_collection",
                    failure_type=exc.__class__.__name__,
                    message=str(exc),
                    artifact_path=target_metrics_path,
                )

        tester_result = _merge_json_file(
            tester_result_path,
            {
                "target_metrics_path": target_metrics_path,
                "target_metrics": target_metrics_payload,
            },
        )

        evaluation_result['target_metrics_path'] = target_metrics_path
        evaluation_result['target_metrics_summary'] = _compact_target_metrics_summary(target_metrics_payload)
        evaluation_path = (experiment_root / 'runs' / args.method
                           / safe_fs_name(args.instance_id) / safe_fs_name(method_target_id)
                           / 'evaluation' / 'evaluation_result.json')
        write_json(evaluation_path, evaluation_result)
        write_json(experiment_root / 'metrics' / 'real_bug_result.json', evaluation_result)
        # One target produces one evaluation row; update its metrics in place.
        evaluation_rows = read_jsonl(recorder.paths['evaluation_results'])
        for row in evaluation_rows:
            if row.get('instance_id') == args.instance_id and row.get('method_target_id') == method_target_id:
                row.update(evaluation_result)
        recorder.paths['evaluation_results'].write_text(
            ''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in evaluation_rows),
            encoding='utf-8',
        )
        _write_stage_breakdown(recorder=recorder, tester_result_path=tester_result_path)
        status = "completed"
    except StopIteration as exc:
        if str(exc) != "test_generation_failed":
            error = f"{exc.__class__.__name__}: {exc}"
            recorder.record_failure(
                stage="experiment_3_1",
                failure_type=exc.__class__.__name__,
                message=str(exc),
                artifact_path=str(experiment_root),
            )
            status = "failed"
    except Exception as exc:
        error = f"{exc.__class__.__name__}: {exc}"
        recorder.record_failure(
            stage="experiment_3_1",
            failure_type=exc.__class__.__name__,
            message=str(exc),
            artifact_path=str(experiment_root),
        )
        status = "failed"
    finally:
        _record_target_context_agent_calls(recorder=recorder,
            shared_context_session_path=shared_context_session_path)
        _record_phase2_agent_calls(recorder=recorder, phase2_result_path=phase2_result_path)
        _record_persisted_generation_calls(recorder=recorder, experiment_root=experiment_root)
        _write_cost_summary(recorder=recorder)
        manifest_path = write_experiment_manifest(
            experiment_root=experiment_root,
            experiment_id=experiment_id,
            status=status,
            method=args.method,
            project=args.project,
            instance_id=args.instance_id,
            target_manifest_path=target_manifest_path,
            metrics_paths=metrics_paths,
            evaluation_result=evaluation_result,
            error=error,
            result_summary_override=result_summary_override,
        )
        preserve_workspace = str(args.method or "").strip().lower() == "ktester" and bool(args.ktester_keep_workspace)
        if status == "completed" and args.temporary_workspace_root and not preserve_workspace:
            cleanup_target = (Path(args.temporary_workspace_root).expanduser() / safe_fs_name(experiment_id)).resolve()
            cleanup_parent = Path(args.temporary_workspace_root).expanduser().resolve()
            try:
                cleanup_target.relative_to(cleanup_parent)
                if cleanup_target != cleanup_parent and cleanup_target.is_dir():
                    shutil.rmtree(cleanup_target)
                if workspace_config_path.is_file():
                    workspace_config = load_json(workspace_config_path)
                    workspace_config["cleanup"] = {
                        "status": "removed" if not cleanup_target.exists() else "not_removed",
                        "path": str(cleanup_target),
                    }
                    write_json(workspace_config_path, workspace_config)
            except Exception as exc:
                if workspace_config_path.is_file():
                    workspace_config = load_json(workspace_config_path)
                    workspace_config["cleanup"] = {"status": "failed", "error": f"{exc.__class__.__name__}:{exc}"}
                    write_json(workspace_config_path, workspace_config)

    print(f"experiment_id: {experiment_id}")
    print(f"status: {status}")
    print(f"experiment_root: {experiment_root}")
    print(f"experiment_manifest: {manifest_path}")
    if evaluation_result:
        print(f"strict_real_bug_detected: {evaluation_result.get('strict_real_bug_detected')}")
        print(f"failure_class: {evaluation_result.get('failure_class')}")
    if status != "completed":
        print(f"error: {error}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

from skill_library_v2.ast_bug_units_strict_impl import (
    ensure_defects4j_checkout,
    parse_defects4j_project_handle,
    resolve_defects4j_command,
    resolve_defects4j_project_dir,
)
from support.defects4j_context import load_instance_record, load_trigger_selectors, resolve_framework_project_dir

from agent.workspace_copy import copy_workspace_tree
from agent.injector.target_forest import _clean_target_method_source
from units_library.forest_builder import parse_wrapped_method

from ..compile_aware import compile_aware_issue_dicts
from ..phase2_types import InjectionPlanCandidate, PlanDiff
from ..recall_session import instance_slug, safe_fs_name
from .anchor_resolver import AnchorResolutionError, resolve_anchor
from .compile_gate import build_gate_env, run_gate
from .patch_writer import apply_text_patch, build_unified_diff, span_from_offsets
from .semantic_validator import ENFORCEMENT_MODE, run_semantic_validation
from .trace import build_execution_id, executor_artifact_dir, now_iso, write_execution_artifacts
from .types import ExecutionTrace, GateResult, OperatorPatch, StepExecutionTrace


def _load_plan_from_path(path: str | Path) -> InjectionPlanCandidate:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(payload, dict) and isinstance(payload.get("plan"), dict):
        payload = dict(payload.get("plan") or {})
    return InjectionPlanCandidate.from_payload(dict(payload))


def _workspace_cache_root(output_root: Path) -> Path:
    return output_root / "cache" / "executor_workspaces"


def _base_checkout_dir(output_root: Path, instance_record: dict[str, Any]) -> Path:
    project_id = str(instance_record.get("project_id") or "project")
    bug_id = str(instance_record.get("bug_id") or "bug")
    return output_root / "cache" / "defects4j_checkouts" / f"{project_id}_{bug_id}f"


def _git_snapshot_dir(output_root: Path, instance_record: dict[str, Any]) -> Path:
    project_id = str(instance_record.get("project_id") or "project")
    bug_id = str(instance_record.get("bug_id") or "bug")
    return output_root / "cache" / "git_fixed_snapshots" / f"{project_id}_{bug_id}f"


def _materialize_git_snapshot(
    instance_record: dict[str, Any],
    *,
    output_root: Path,
) -> tuple[Path | None, str | None]:
    checkout_handles = dict(instance_record.get("checkout_handles") or {})
    repo_dir = _resolve_project_repo_dir(instance_record)
    fixed_commit = str(instance_record.get("fixed_commit") or "").strip()
    if not repo_dir.exists() or not fixed_commit:
        return None, "git_snapshot_inputs_missing"

    snapshot_dir = _git_snapshot_dir(output_root, instance_record)
    if snapshot_dir.exists() and any(snapshot_dir.iterdir()):
        return snapshot_dir, None

    snapshot_dir.parent.mkdir(parents=True, exist_ok=True)
    if snapshot_dir.exists():
        shutil.rmtree(snapshot_dir)
    snapshot_dir.mkdir(parents=True, exist_ok=True)
    archive_path = snapshot_dir.parent / f"{snapshot_dir.name}.zip"
    if archive_path.exists():
        archive_path.unlink()

    completed = subprocess.run(
        [
            "git",
            f"--git-dir={repo_dir}",
            "archive",
            "--format=zip",
            f"--output={archive_path}",
            fixed_commit,
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if completed.returncode != 0:
        stderr = completed.stderr.strip() or completed.stdout.strip()
        return None, f"git_archive_failed:{stderr}"
    shutil.unpack_archive(str(archive_path), str(snapshot_dir))
    archive_path.unlink(missing_ok=True)
    return snapshot_dir, None


def _defects4j_root_from_env() -> str:
    return (
        str(os.environ.get("BUGFORGE_DEFECTS4J_ROOT") or "").strip()
        or str(os.environ.get("DEFECTS4J_ROOT") or "").strip()
        or str(os.environ.get("DEFECTS4J_HOME") or "").strip()
    )


def _resolve_framework_project_dir(instance_record: dict[str, Any]) -> Path:
    checkout_handles = dict(instance_record.get("checkout_handles") or {})
    raw_path = str(checkout_handles.get("framework_project_dir") or "").strip()
    if raw_path:
        candidate = Path(raw_path)
        if candidate.exists():
            return candidate.resolve()
    try:
        return resolve_framework_project_dir(instance_record).resolve()
    except Exception:
        stage_config = {"defects4j_root": _defects4j_root_from_env()}
        candidate = resolve_defects4j_project_dir(instance_record, stage_config)
        if candidate is not None and candidate.exists():
            return candidate.resolve()
    project_id = str(instance_record.get("project_id") or "").strip()
    defects4j_root = _defects4j_root_from_env()
    if project_id and defects4j_root:
        env_candidate = Path(defects4j_root).resolve() / "framework" / "projects" / project_id
        if env_candidate.exists():
            return env_candidate.resolve()
    raise FileNotFoundError(f"framework_project_dir_missing_for:{instance_record.get('instance_id')}")


def _resolve_project_repo_dir(instance_record: dict[str, Any]) -> Path:
    checkout_handles = dict(instance_record.get("checkout_handles") or {})
    raw_path = str(checkout_handles.get("project_repo_dir") or "").strip()
    if raw_path:
        candidate = Path(raw_path)
        if candidate.exists():
            return candidate.resolve()

    project_id = str(instance_record.get("project_id") or "").strip()
    defects4j_root = _defects4j_root_from_env()
    if project_id and defects4j_root:
        project_root = Path(defects4j_root).resolve()
        framework_project_dir = project_root / "framework" / "projects" / project_id
        if framework_project_dir.exists():
            try:
                project_handle = parse_defects4j_project_handle(framework_project_dir, project_id)
                if project_handle.repo_dir.exists():
                    return project_handle.repo_dir.resolve()
            except Exception:
                pass
    return Path(raw_path).resolve() if raw_path else Path()


def _prepare_workspace(
    plan: InjectionPlanCandidate,
    *,
    output_root: Path,
    execution_id: str,
) -> tuple[Path | None, Path | None, list[str], list[str], list[str]]:
    errors: list[str] = []
    warnings: list[str] = []
    command: list[str] = []
    instance_record = load_instance_record(plan.target_handle.instance_id, output_root)
    try:
        framework_project_dir = _resolve_framework_project_dir(instance_record)
    except Exception:
        framework_project_dir = Path()
    if not framework_project_dir.exists():
        errors.append(f"framework_project_dir_missing:{framework_project_dir}")
        return None, None, command, warnings, errors

    try:
        command = resolve_defects4j_command(framework_project_dir, {})
    except Exception as exc:  # pragma: no cover - environment-dependent
        errors.append(f"resolve_defects4j_command_failed:{exc}")
        return None, None, command, warnings, errors
    if not command:
        errors.append("defects4j_command_missing")
        return None, None, command, warnings, errors

    project_id = str(instance_record.get("project_id") or "")
    bug_token = str(instance_record.get("bug_id") or "")
    base_checkout_dir = _base_checkout_dir(output_root, instance_record)
    try:
        base_checkout = ensure_defects4j_checkout(
            command=command,
            stage_config={},
            project_id=project_id,
            bug_token=bug_token,
            version_suffix="f",
            checkout_dir=base_checkout_dir,
        )
    except Exception as exc:  # pragma: no cover - environment-dependent
        warnings.append(f"defects4j_checkout_failed:{exc}")
        base_checkout, fallback_error = _materialize_git_snapshot(instance_record, output_root=output_root)
        if base_checkout is None:
            errors.append(f"git_snapshot_fallback_failed:{fallback_error or 'unknown'}")
            return None, None, command, warnings, errors

    workspace_dir = _workspace_cache_root(output_root) / instance_slug(plan.target_handle.instance_id) / safe_fs_name(execution_id)
    if workspace_dir.exists():
        shutil.rmtree(workspace_dir)
    workspace_dir.parent.mkdir(parents=True, exist_ok=True)
    copy_workspace_tree(base_checkout, workspace_dir)
    return Path(base_checkout), workspace_dir, command, warnings, errors


def _load_candidate_from_catalog(path: str | Path, plan_id: str) -> InjectionPlanCandidate:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    plans = payload.get("plan_candidates") or []
    for plan_payload in plans:
        if str(plan_payload.get("plan_id") or "") == str(plan_id or ""):
            return InjectionPlanCandidate.from_payload(dict(plan_payload))
    raise KeyError(f"Unknown plan_id: {plan_id}")


def _load_plan(
    *,
    selected_plan_path: str | Path | None = None,
    plan_candidates_path: str | Path | None = None,
    plan_id: str = "",
) -> InjectionPlanCandidate:
    if selected_plan_path:
        return _load_plan_from_path(selected_plan_path)
    if plan_candidates_path:
        if not str(plan_id or "").strip():
            raise ValueError("plan_id is required when loading from plan_candidates_path.")
        return _load_candidate_from_catalog(plan_candidates_path, plan_id)
    raise ValueError("Provide either selected_plan_path or plan_candidates_path + plan_id.")


def _extract_method_text(file_text: str, start_line: int, end_line: int) -> str:
    lines = file_text.splitlines(keepends=True)
    if start_line <= 0 or end_line < start_line or end_line > len(lines):
        return ""
    return "".join(lines[start_line - 1 : end_line])


def _scan_dynamic_method_end_line(file_text: str, start_line: int) -> int:
    lines = file_text.splitlines(keepends=True)
    if start_line <= 0 or start_line > len(lines):
        raise ValueError(f"invalid_method_start_line:{start_line}:{len(lines)}")

    brace_depth = 0
    started = False
    quote_char = ""
    escaped = False
    in_block_comment = False

    for line_index in range(start_line - 1, len(lines)):
        line = lines[line_index]
        cursor = 0
        while cursor < len(line):
            char = line[cursor]
            nxt = line[cursor + 1] if cursor + 1 < len(line) else ""

            if in_block_comment:
                if char == "*" and nxt == "/":
                    in_block_comment = False
                    cursor += 2
                    continue
                cursor += 1
                continue

            if quote_char:
                if escaped:
                    escaped = False
                elif char == "\\":
                    escaped = True
                elif char == quote_char:
                    quote_char = ""
                cursor += 1
                continue

            if char == "/" and nxt == "*":
                in_block_comment = True
                cursor += 2
                continue
            if char == "/" and nxt == "/":
                break
            if char in {'"', "'"}:
                quote_char = char
                cursor += 1
                continue
            if char == "{":
                brace_depth += 1
                started = True
            elif char == "}":
                if started:
                    brace_depth -= 1
                    if brace_depth == 0:
                        return line_index + 1
            cursor += 1
    raise ValueError(f"dynamic_method_end_not_found_from:{start_line}")


def _current_method_line_range(file_text: str, target) -> tuple[int, int]:
    start_line = int(target.start_line or 0)
    end_line = _scan_dynamic_method_end_line(file_text, start_line)
    return start_line, end_line


def _method_offset_range(file_text: str, start_line: int, end_line: int) -> tuple[int, int]:
    lines = file_text.splitlines(keepends=True)
    if start_line <= 0 or end_line < start_line or end_line > len(lines):
        raise ValueError(f"invalid_method_line_range:{start_line}:{end_line}:{len(lines)}")
    start_offset = sum(len(line) for line in lines[: start_line - 1])
    end_offset = sum(len(line) for line in lines[:end_line])
    return start_offset, end_offset


def _find_all_occurrences(text: str, needle: str) -> list[int]:
    if not needle:
        return []
    offsets: list[int] = []
    cursor = 0
    while True:
        index = text.find(needle, cursor)
        if index < 0:
            break
        offsets.append(index)
        cursor = index + 1
    return offsets


def _reparse_target_method(file_text: str, plan: InjectionPlanCandidate) -> tuple[str | None, dict[str, Any]]:
    target = plan.target_handle
    try:
        current_start_line, current_end_line = _current_method_line_range(file_text, target)
    except Exception as exc:
        return f"target_method_range_failed:{exc}", {
            "method_range_error": str(exc),
            "target_start_line": int(target.start_line or 0),
            "target_end_line": int(target.end_line or 0),
        }
    raw_method_text = _extract_method_text(file_text, current_start_line, current_end_line)
    if not raw_method_text:
        return "target_method_extract_failed", {
            "current_start_line": current_start_line,
            "current_end_line": current_end_line,
        }
    cleaned_method_text = _clean_target_method_source(raw_method_text)
    method_decl, parse_error = parse_wrapped_method(
        cleaned_method_text,
        target.class_name,
        target.method_signature,
    )
    if method_decl is None:
        return f"target_method_reparse_failed:{parse_error or 'unknown'}", {
            "current_start_line": current_start_line,
            "current_end_line": current_end_line,
            "raw_method_text": raw_method_text,
            "cleaned_method_text": cleaned_method_text,
            "parse_error": str(parse_error or ""),
        }
    return None, {
        "current_start_line": current_start_line,
        "current_end_line": current_end_line,
    }


def _build_undo_patch(file_path: str, before_text: str, after_text: str, patch: OperatorPatch) -> OperatorPatch:
    undo_start = patch.span.start_offset
    undo_end = undo_start + len(patch.after_text)
    undo_span = span_from_offsets(file_path, after_text, undo_start, undo_end)
    return OperatorPatch(
        operator=f"undo:{patch.operator}",
        file_path=file_path,
        span=undo_span,
        before_text=patch.after_text,
        after_text=patch.before_text,
        unified_diff=build_unified_diff(file_path, after_text, before_text),
        metadata={"source_operator": patch.operator},
    )


def _rollback_workspace(file_versions: dict[Path, str]) -> None:
    for path, original_text in file_versions.items():
        path.write_text(original_text, encoding="utf-8")


def _operator_label(plan: InjectionPlanCandidate) -> str:
    if plan.diffs:
        return "diff_plan"
    return "none"


def _build_diff_patch(
    current_text: str,
    plan: InjectionPlanCandidate,
    plan_diff: PlanDiff,
    *,
    anchor_offset: int,
    anchor_line: int,
) -> OperatorPatch:
    if not str(plan_diff.before):
        raise ValueError("diff_before_empty")
    current_start_line, current_end_line = _current_method_line_range(current_text, plan.target_handle)
    method_start, method_end = _method_offset_range(
        current_text,
        current_start_line,
        current_end_line,
    )
    method_text = current_text[method_start:method_end]
    local_occurrences = _find_all_occurrences(method_text, str(plan_diff.before))
    if not local_occurrences:
        raise ValueError("diff_before_not_found_in_target_method")

    ranked_occurrences: list[tuple[int, int, int, int]] = []
    for local_offset in local_occurrences:
        absolute_start = method_start + local_offset
        absolute_end = absolute_start + len(plan_diff.before)
        span = span_from_offsets(plan.target_handle.file_path, current_text, absolute_start, absolute_end)
        ranked_occurrences.append(
            (
                abs(int(span.start_line) - int(anchor_line or 0)),
                abs(int(absolute_start) - int(anchor_offset or 0)),
                absolute_start,
                absolute_end,
            )
        )
    ranked_occurrences.sort()
    _, _, chosen_start, chosen_end = ranked_occurrences[0]
    patch_span = span_from_offsets(plan.target_handle.file_path, current_text, chosen_start, chosen_end)
    return OperatorPatch(
        operator="anchored_diff",
        file_path=plan.target_handle.file_path,
        span=patch_span,
        before_text=str(plan_diff.before),
        after_text=str(plan_diff.after),
        unified_diff=build_unified_diff(plan.target_handle.file_path, str(plan_diff.before), str(plan_diff.after)),
        metadata={
            "diff_id": plan_diff.diff_id,
            "anchor_view_id": plan_diff.anchor.view_id,
            "anchor_sig": plan_diff.anchor.anchor_sig,
            "current_method_start_line": current_start_line,
            "current_method_end_line": current_end_line,
        },
    )


def _semantic_validation_enabled() -> bool:
    raw = str(os.environ.get("BUGFORGE_INJECTOR_SEMANTIC_VALIDATION") or "1").strip().lower()
    return raw not in {"0", "false", "off", "no"}


def run_injector_executor(
    *,
    selected_plan_path: str | Path | None = None,
    plan_candidates_path: str | Path | None = None,
    plan_id: str = "",
    output_root: str | Path | None = None,
    run_compile: bool = True,
    run_tests: bool = False,
    config_path: str | None = None,
) -> tuple[ExecutionTrace, Path]:
    resolved_output_root = Path(output_root) if output_root else Path(__file__).resolve().parents[3] / "output"
    plan = _load_plan(
        selected_plan_path=selected_plan_path,
        plan_candidates_path=plan_candidates_path,
        plan_id=plan_id,
    )
    execution_id = build_execution_id(plan)
    artifact_dir = executor_artifact_dir(plan, execution_id, output_root=resolved_output_root)
    base_checkout_dir, workspace_dir, defects4j_command, warnings, setup_errors = _prepare_workspace(
        plan,
        output_root=resolved_output_root,
        execution_id=execution_id,
    )
    trace = ExecutionTrace(
        schema_version="bugforge.injector.executor.trace.v3",
        execution_id=execution_id,
        plan_id=plan.plan_id,
        operator=_operator_label(plan),
        mechanism_family=str(plan.mechanism_intent.family if plan.mechanism_intent else ""),
        mechanism_subtype=str(plan.mechanism_intent.subtype if plan.mechanism_intent else ""),
        target_handle=plan.target_handle,
        workspace_dir=str(workspace_dir or ""),
        base_checkout_dir=str(base_checkout_dir or ""),
        final_status="rejected_precheck" if setup_errors else "initialized",
        warnings=list(warnings),
        errors=list(setup_errors),
        generated_at=now_iso(),
    )

    request_payload = {
        "schema_version": "bugforge.injector.executor.request.v3",
        "execution_id": execution_id,
        "plan_id": plan.plan_id,
        "operator": _operator_label(plan),
        "mechanism_family": trace.mechanism_family,
        "mechanism_subtype": trace.mechanism_subtype,
        "selected_plan_path": str(selected_plan_path or ""),
        "plan_candidates_path": str(plan_candidates_path or ""),
        "run_compile": bool(run_compile),
        "run_tests": bool(run_tests),
        "semantic_validation_enabled": _semantic_validation_enabled(),
        "semantic_validation_policy": ENFORCEMENT_MODE,
        "config_path": str(config_path or ""),
        "generated_at": now_iso(),
    }

    if workspace_dir is None or base_checkout_dir is None:
        trace.artifacts = write_execution_artifacts(
            artifact_dir,
            request_payload=request_payload,
            plan_payload=plan.to_dict(),
            trace=trace,
        )
        return trace, Path(trace.artifacts["execution_trace"])

    if not plan.diffs:
        trace.errors.append("plan_has_no_diffs")
        trace.final_status = "rejected_precheck"
        trace.artifacts = write_execution_artifacts(
            artifact_dir,
            request_payload=request_payload,
            plan_payload=plan.to_dict(),
            trace=trace,
        )
        return trace, Path(trace.artifacts["execution_trace"])

    workspace_file_path = workspace_dir / plan.target_handle.file_path
    if not workspace_file_path.exists():
        trace.errors.append(f"workspace_target_file_missing:{workspace_file_path}")
        trace.final_status = "rejected_precheck"
        trace.artifacts = write_execution_artifacts(
            artifact_dir,
            request_payload=request_payload,
            plan_payload=plan.to_dict(),
            trace=trace,
        )
        return trace, Path(trace.artifacts["execution_trace"])

    file_versions = {workspace_file_path: workspace_file_path.read_text(encoding="utf-8", errors="replace")}
    current_text = file_versions[workspace_file_path]

    for plan_diff in plan.diffs:
        step_trace = StepExecutionTrace(
            step_id=plan_diff.diff_id,
            operator="anchored_diff",
            role="apply_diff",
            status="initialized",
        )
        trace.step_results.append(step_trace)

        try:
            resolved_anchor = resolve_anchor(
                plan,
                current_text,
                anchor_override=plan_diff.anchor,
                plan_id_override=f"{plan.plan_id}:{plan_diff.diff_id}",
            )
        except AnchorResolutionError as exc:
            step_trace.status = "failed_precheck"
            step_trace.errors.append(str(exc))
            trace.errors.append(str(exc))
            trace.final_status = "rejected_precheck"
            _rollback_workspace(file_versions)
            trace.warnings.append("rollback_performed:anchor_resolution_failed")
            break
        step_trace.resolved_anchor = resolved_anchor
        trace.resolved_anchor = resolved_anchor

        anchor_offset = int(
            resolved_anchor.metadata.get("statement_start_offset") or resolved_anchor.statement_span.start_offset
        )
        anchor_line = int(resolved_anchor.metadata.get("absolute_line") or resolved_anchor.statement_span.start_line)
        try:
            patch = _build_diff_patch(
                current_text,
                plan,
                plan_diff,
                anchor_offset=anchor_offset,
                anchor_line=anchor_line,
            )
        except ValueError as exc:
            step_trace.status = "failed_precheck"
            issue = {
                "code": "diff_patch_resolution_failed",
                "severity": "error",
                "message": str(exc),
                "details": {
                    "diff_id": plan_diff.diff_id,
                    "anchor_view_id": plan_diff.anchor.view_id,
                },
            }
            step_trace.precheck_issues = [issue]
            step_trace.errors.append(str(exc))
            trace.precheck_issues.append(issue)
            trace.errors.append(str(exc))
            trace.final_status = "rejected_precheck"
            _rollback_workspace(file_versions)
            trace.warnings.append("rollback_performed:diff_patch_resolution_failed")
            break

        step_trace.patch = patch
        trace.patch = patch

        compile_precheck_issues = compile_aware_issue_dicts(
            before=patch.before_text,
            after=patch.after_text,
            method_source=plan.target_handle.method_source,
            file_text=current_text,
            diff_id=plan_diff.diff_id,
        )
        if compile_precheck_issues:
            step_trace.status = "failed_precheck"
            step_trace.precheck_issues = compile_precheck_issues
            step_trace.errors.extend(issue.get("message", "") for issue in compile_precheck_issues)
            trace.precheck_issues.extend(compile_precheck_issues)
            trace.errors.extend(issue.get("message", "") for issue in compile_precheck_issues)
            trace.final_status = "rejected_precheck"
            _rollback_workspace(file_versions)
            trace.warnings.append("rollback_performed:compile_aware_precheck_failed")
            break

        updated_text = apply_text_patch(current_text, patch.span, patch.after_text)
        reparse_error, reparse_debug = _reparse_target_method(updated_text, plan)
        step_trace.debug["reparse"] = dict(reparse_debug or {})
        if reparse_error:
            step_trace.status = "failed_reparse"
            step_trace.errors.append(reparse_error)
            trace.errors.append(reparse_error)
            trace.final_status = "rejected_precheck"
            _rollback_workspace(file_versions)
            trace.warnings.append("rollback_performed:step_reparse_failed")
            break

        undo_patch = _build_undo_patch(plan.target_handle.file_path, current_text, updated_text, patch)
        step_trace.undo_patch = undo_patch
        workspace_file_path.write_text(updated_text, encoding="utf-8")
        current_text = updated_text
        step_trace.status = "applied"

    if trace.final_status.startswith("rejected"):
        trace.artifacts = write_execution_artifacts(
            artifact_dir,
            request_payload=request_payload,
            plan_payload=plan.to_dict(),
            trace=trace,
        )
        return trace, Path(trace.artifacts["execution_trace"])

    env = build_gate_env({})
    compile_gate: GateResult | None = None
    test_gate: GateResult | None = None
    if run_compile:
        if not (workspace_dir / ".defects4j.config").exists():
            compile_gate = GateResult(
                name="compile",
                status="skipped",
                command=[],
                cwd=str(workspace_dir),
                returncode=None,
                stdout_excerpt="",
                stderr_excerpt="",
                duration_seconds=0.0,
                metadata={"reason": "defects4j_checkout_unavailable"},
            )
        else:
            compile_gate = run_gate(
                "compile",
                [*defects4j_command, "compile"],
                cwd=workspace_dir,
                env=env,
            )
        trace.compile_gate = compile_gate
        if compile_gate.status == "failed":
            trace.final_status = "rejected_compile"
            _rollback_workspace(file_versions)
            trace.warnings.append("rollback_performed:compile_failed")
            trace.artifacts = write_execution_artifacts(
                artifact_dir,
                request_payload=request_payload,
                plan_payload=plan.to_dict(),
                trace=trace,
            )
            return trace, Path(trace.artifacts["execution_trace"])

    if run_tests:
        instance_record = load_instance_record(plan.target_handle.instance_id, resolved_output_root)
        # Optional post-injection diagnostic. Selectors never enter generation context.
        trigger_tests = load_trigger_selectors(
            _resolve_framework_project_dir(instance_record), str(instance_record.get("bug_id") or "")
        )
        first_selector = str((trigger_tests[0] or {}).get("selector") or "") if trigger_tests else ""
        if compile_gate is not None and compile_gate.status == "skipped":
            test_gate = GateResult(
                name="trigger_test",
                status="skipped",
                command=[],
                cwd=str(workspace_dir),
                returncode=None,
                stdout_excerpt="",
                stderr_excerpt="",
                duration_seconds=0.0,
                metadata={"reason": "compile_gate_skipped"},
            )
        elif first_selector:
            test_gate = run_gate(
                "trigger_test",
                [*defects4j_command, "test", "-t", first_selector],
                cwd=workspace_dir,
                env=env,
            )
        else:
            test_gate = GateResult(
                name="trigger_test",
                status="skipped",
                command=[],
                cwd=str(workspace_dir),
                returncode=None,
                stdout_excerpt="",
                stderr_excerpt="",
                duration_seconds=0.0,
                metadata={"reason": "trigger_test_selector_missing"},
            )
        trace.test_gate = test_gate

    if trace.step_results:
        trace.resolved_anchor = trace.step_results[-1].resolved_anchor
        trace.patch = trace.step_results[-1].patch
    if test_gate and test_gate.status == "failed":
        trace.final_status = "accepted_with_signal"
    elif compile_gate and compile_gate.status == "passed":
        trace.final_status = "accepted_structural"
    else:
        trace.final_status = "patched_only"

    if request_payload["semantic_validation_enabled"] and trace.final_status in {"accepted_structural", "accepted_with_signal"}:
        trace.semantic_validation = run_semantic_validation(
            plan,
            trace,
            original_file_text=file_versions[workspace_file_path],
            updated_file_text=current_text,
            config_path=config_path,
        )
        semantic_status = str(trace.semantic_validation.get("status") or "")
        semantic_verdict = str(trace.semantic_validation.get("verdict") or "")
        if semantic_status == "completed" and semantic_verdict == "reject":
            trace.final_status = "rejected_semantic"
            _rollback_workspace(file_versions)
            trace.warnings.append("rollback_performed:semantic_rejection")
        elif semantic_status != "completed" or semantic_verdict != "pass":
            trace.warnings.append(f"semantic_validation_unconfirmed:{semantic_status}:{semantic_verdict}")

    trace.artifacts = write_execution_artifacts(
        artifact_dir,
        request_payload=request_payload,
        plan_payload=plan.to_dict(),
        trace=trace,
    )
    return trace, Path(trace.artifacts["execution_trace"])


def render_executor_summary(trace: ExecutionTrace) -> str:
    lines = [
        f"execution_id: {trace.execution_id}",
        f"plan_id: {trace.plan_id}",
        f"operator: {trace.operator}",
        f"mechanism: {trace.mechanism_family}/{trace.mechanism_subtype}",
        f"final_status: {trace.final_status}",
        f"workspace_dir: {trace.workspace_dir}",
        f"steps: {len(trace.step_results)}",
    ]
    if trace.resolved_anchor is not None:
        lines.append(
            f"anchor: {trace.resolved_anchor.view_id} line={trace.resolved_anchor.metadata.get('absolute_line')} type={trace.resolved_anchor.metadata.get('statement_node_type')}"
        )
    if trace.compile_gate is not None:
        lines.append(f"compile: {trace.compile_gate.status} rc={trace.compile_gate.returncode}")
    if trace.test_gate is not None:
        lines.append(f"test: {trace.test_gate.status} rc={trace.test_gate.returncode}")
    if trace.semantic_validation:
        validation = trace.semantic_validation
        lines.append(f"semantic_validation: {validation['status']} ({validation['verdict']})")
    if trace.precheck_issues:
        lines.append(f"precheck_issues: {len(trace.precheck_issues)}")
    if trace.errors:
        lines.extend(f"error: {item}" for item in trace.errors[:5])
    return "\n".join(lines)

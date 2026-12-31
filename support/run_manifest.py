from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

from .run_metrics import ensure_dir, now_iso, write_json


def safe_fs_name(raw: str) -> str:
    return str(raw or "").replace(":", "_").replace("/", "_").replace("\\", "_")


def load_json(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def run_command(command: list[str], *, cwd: str | Path | None = None) -> dict[str, Any]:
    resolved_command = list(command)
    executable = str(command[0] or "").strip() if command else ""
    if executable and not Path(executable).exists():
        resolved_exec = shutil.which(executable)
        if resolved_exec:
            resolved_command[0] = resolved_exec
    completed = subprocess.run(
        resolved_command,
        cwd=str(cwd) if cwd else None,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    return {
        "command": resolved_command,
        "returncode": int(completed.returncode),
        "stdout": str(completed.stdout or "").strip()[-4000:],
        "stderr": str(completed.stderr or "").strip()[-4000:],
    }


def write_run_config(
    *,
    experiment_root: Path,
    experiment_id: str,
    args: Any,
    defects4j_root: str,
) -> Path:
    payload = {
        "experiment_id": experiment_id,
        "mode": args.mode,
        "methods": [args.method],
        "projects": [args.project],
        "instances": [args.instance_id],
        "source_policy": "fixed_only_generation_buggy_only_evaluation",
        "topN_units": int(args.topN_units),
        "topM_skills": int(args.topM_skills),
        "baseline_max_rounds": int(args.baseline_max_rounds),
        "variant_max_rounds": int(args.variant_max_rounds),
        "skip_coverage_mutation_metrics": bool(getattr(args, "skip_coverage_mutation_metrics", False)),
        "defects4j_root": defects4j_root,
        "phase2_result_path": str(args.phase2_result_path or ""),
        "reuse_tester_result_path": str(args.reuse_tester_result_path or ""),
        "reuse_baseline_case_path": str(getattr(args, "reuse_baseline_case_path", "") or ""),
        "reuse_baseline_result_path": str(getattr(args, "reuse_baseline_result_path", "") or ""),
        "phase2_plan_limit": int(getattr(args, "phase2_plan_limit", 0) or 0),
        "kite_parameter_exploration": bool(getattr(args, "kite_parameter_exploration", False)),
        "temporary_workspace_root": str(getattr(args, "temporary_workspace_root", "") or ""),
        "fast_workspace_root": str(getattr(args, "temporary_workspace_root", "") or ""),
        "created_at": now_iso(),
    }
    if getattr(args, "structural_exclude_projects", None):
        payload["structural_exclude_projects"] = list(args.structural_exclude_projects)
    if getattr(args, "structural_exclude_current_project", False):
        payload["structural_exclude_current_project"] = True
    path = experiment_root / "run_config.json"
    write_json(path, payload)
    return path


def write_repo_state(*, experiment_root: Path, repo_root: Path) -> Path:
    branch = run_command(["git", "branch", "--show-current"], cwd=repo_root)
    commit = run_command(["git", "rev-parse", "HEAD"], cwd=repo_root)
    status = run_command(["git", "status", "--short"], cwd=repo_root)
    diff_stat = run_command(["git", "diff", "--stat"], cwd=repo_root)
    payload = {
        "repo_root": str(repo_root),
        "branch": branch.get("stdout", ""),
        "commit": commit.get("stdout", ""),
        "status_short": status.get("stdout", ""),
        "tracked_diff_stat": diff_stat.get("stdout", ""),
        "commands": {
            "branch": branch,
            "commit": commit,
            "status": status,
            "diff_stat": diff_stat,
        },
        "captured_at": now_iso(),
    }
    path = experiment_root / "repo_state.json"
    write_json(path, payload)
    return path


def _version_command(command: list[str]) -> dict[str, Any]:
    if not shutil.which(command[0]) and not Path(command[0]).exists():
        return {"command": command, "available": False}
    try:
        result = run_command(command)
    except FileNotFoundError as exc:
        return {
            "command": command,
            "available": False,
            "returncode": -1,
            "stdout": "",
            "stderr": str(exc),
        }
    result["available"] = result["returncode"] == 0
    return result


def write_environment(
    *,
    experiment_root: Path,
    defects4j_root: str,
) -> Path:
    defects4j_bin = str(Path(defects4j_root) / "framework" / "bin" / "defects4j")
    payload = {
        "python_version": sys.version,
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "conda_default_env": os.environ.get("CONDA_DEFAULT_ENV", ""),
        "pythonpath": os.environ.get("PYTHONPATH", ""),
        "BUGFORGE_DEFECTS4J_ROOT": os.environ.get("BUGFORGE_DEFECTS4J_ROOT", ""),
        "defects4j_root": defects4j_root,
        "defects4j_bin": defects4j_bin,
        "defects4j_exists": Path(defects4j_bin).exists(),
        "versions": {
            "java": _version_command(["java", "-version"]),
            "perl": _version_command(["perl", "-v"]),
            "mvn": _version_command(["mvn", "-version"]),
            "defects4j": run_command(["perl", defects4j_bin, "info", "-p", "Cli"])
            if Path(defects4j_bin).exists()
            else {"available": False},
        },
        "captured_at": now_iso(),
    }
    path = experiment_root / "environment.json"
    write_json(path, payload)
    return path


def target_from_phase2(phase2_result_path: str | Path) -> dict[str, Any]:
    payload = load_json(phase2_result_path)
    target = dict(payload.get("target_handle") or {})
    if not target:
        raise RuntimeError(f"target_handle_missing:{phase2_result_path}")
    return target


def parse_defects4j_instance(instance_id: str) -> tuple[str, str]:
    parts = str(instance_id or "").split(":")
    if len(parts) >= 3 and parts[0].lower() == "defects4j":
        return parts[1], parts[2]
    raise ValueError(f"unsupported_instance_id:{instance_id}")


def write_benchmark_manifest(
    *,
    experiment_root: Path,
    project: str,
    instance_id: str,
    target_handle: dict[str, Any],
    fixed_checkout_status: str,
    buggy_checkout_status: str,
    fixed_checkout_dir: str,
    buggy_checkout_dir: str,
    excluded: bool = False,
    exclusion_reason: str = "",
) -> tuple[Path, Path]:
    bug_project, bug_id = parse_defects4j_instance(instance_id)
    record = {
        "project": project or bug_project,
        "bug_id": bug_id,
        "instance_id": instance_id,
        "method_target_id": safe_fs_name(str(target_handle.get("method_target_id") or "")),
        "file_path": str(target_handle.get("file_path") or ""),
        "class_name": str(target_handle.get("class_name") or ""),
        "method_signature": str(target_handle.get("method_signature") or ""),
        "target_origin": "method_localized",
        "source_policy": "fixed_only_generation",
        "fixed_checkout_status": fixed_checkout_status,
        "buggy_checkout_status": buggy_checkout_status,
        "fixed_checkout_dir": fixed_checkout_dir,
        "buggy_checkout_dir": buggy_checkout_dir,
        "excluded": bool(excluded),
        "exclusion_reason": exclusion_reason,
    }
    benchmark_dir = experiment_root / "benchmark"
    ensure_dir(benchmark_dir)
    manifest_path = benchmark_dir / "target_manifest.jsonl"
    manifest_path.write_text(json.dumps(record, ensure_ascii=False) + "\n", encoding="utf-8")
    summary = {
        "schema_version": "bugforge.experiment_3_1.benchmark_summary.v1",
        "generated_at": now_iso(),
        "projects": [
            {
                "project": record["project"],
                "raw_instances": 1,
                "raw_target_methods": 1,
                "runnable_fixed_targets": 1 if fixed_checkout_status == "compile_passed" and not excluded else 0,
                "runnable_buggy_targets": 1 if buggy_checkout_status == "compile_passed" and not excluded else 0,
                "excluded_targets": 1 if excluded else 0,
                "main_exclusion_reasons": [exclusion_reason] if exclusion_reason else [],
            }
        ],
        "totals": {
            "raw_instances": 1,
            "raw_target_methods": 1,
            "runnable_fixed_targets": 1 if fixed_checkout_status == "compile_passed" and not excluded else 0,
            "runnable_buggy_targets": 1 if buggy_checkout_status == "compile_passed" and not excluded else 0,
            "excluded_targets": 1 if excluded else 0,
        },
    }
    summary_path = benchmark_dir / "benchmark_summary.json"
    write_json(summary_path, summary)
    return manifest_path, summary_path


def write_experiment_manifest(
    *,
    experiment_root: Path,
    experiment_id: str,
    status: str,
    method: str,
    project: str,
    instance_id: str,
    target_manifest_path: Path,
    metrics_paths: dict[str, Path],
    evaluation_result: dict[str, Any] | None,
    error: str = "",
    result_summary_override: dict[str, Any] | None = None,
) -> Path:
    target_metrics_summary = dict((evaluation_result or {}).get("target_metrics_summary") or {})
    result_summary = {
        "targets": 1,
        "fixed_pass": 0,
        "buggy_compile_pass": 0,
        "buggy_fail": 0,
        "strict_real_bug_detected": 0,
        "generation_failed": 0,
        "evaluated_targets": 0,
        "target_line_coverage": None,
        "target_branch_coverage": None,
        "target_mutation_score": None,
    }
    if evaluation_result:
        if evaluation_result.get("fixed_compile_status") == "passed" and evaluation_result.get("fixed_test_status") == "passed":
            result_summary["fixed_pass"] = 1
        if target_metrics_summary and not bool(target_metrics_summary.get("generation_failed")):
            result_summary["evaluated_targets"] = 1
        if evaluation_result.get("buggy_compile_status") == "passed":
            result_summary["buggy_compile_pass"] = 1
        if evaluation_result.get("buggy_test_status") == "failed":
            result_summary["buggy_fail"] = 1
        if evaluation_result.get("strict_real_bug_detected"):
            result_summary["strict_real_bug_detected"] = 1
        if "target_method_executable_line_coverage" in target_metrics_summary:
            try:
                result_summary["target_line_coverage"] = float(
                    target_metrics_summary.get("target_method_executable_line_coverage")
                )
            except (TypeError, ValueError):
                result_summary["target_line_coverage"] = None
        if "target_method_branch_site_coverage" in target_metrics_summary:
            try:
                result_summary["target_branch_coverage"] = float(
                    target_metrics_summary.get("target_method_branch_site_coverage")
                )
            except (TypeError, ValueError):
                result_summary["target_branch_coverage"] = None
        mutation_score = target_metrics_summary.get("target_method_mutation_score_generated")
        if mutation_score is None:
            mutation_score = target_metrics_summary.get("target_method_mutation_score")
        if mutation_score is None:
            mutation_score = target_metrics_summary.get("target_method_mutation_score_covered")
        if mutation_score is not None:
            try:
                result_summary["target_mutation_score"] = float(mutation_score)
            except (TypeError, ValueError):
                result_summary["target_mutation_score"] = None
    if result_summary_override:
        result_summary.update(dict(result_summary_override))
    payload = {
        "experiment_id": experiment_id,
        "status": status,
        "scope": "M0-M4 smoke",
        "methods": [method],
        "projects": [project],
        "instances": [instance_id],
        "target_manifest_path": str(target_manifest_path),
        "metrics_paths": {key: str(value) for key, value in metrics_paths.items()},
        "evaluation_result": evaluation_result or {},
        "result_summary": result_summary,
        "error": error,
        "generated_at": now_iso(),
    }
    path = experiment_root / "experiment_manifest.json"
    write_json(path, payload)
    return path


def make_experiment_id(mode: str) -> str:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return f"exp_3_1_{mode}_{timestamp}"

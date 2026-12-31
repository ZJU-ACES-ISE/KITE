from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

from agent.common import load_agent_config
from agent.injector.executor.compile_gate import build_defects4j_command, build_gate_env, run_gate
from agent.tester.baseline_runner import _read_failing_tests, _selectors_for_source, _write_candidate
from agent.workspace_copy import copy_workspace_tree

from .run_manifest import parse_defects4j_instance, safe_fs_name
from .run_metrics import MetricsRecorder, ensure_dir, now_iso, write_json


def _defects4j_bin(defects4j_root: str | Path) -> Path:
    return Path(defects4j_root) / "framework" / "bin" / "defects4j"


def _defects4j_command(defects4j_root: str | Path) -> list[str]:
    return build_defects4j_command(defects4j_root=defects4j_root)


def _copytree_clean(src: str | Path, dst: Path) -> Path:
    if dst.exists():
        shutil.rmtree(dst)
    copy_workspace_tree(src, dst)
    return dst


def _checkout_ready(path: Path) -> bool:
    return path.exists() and any(path.iterdir())


def _checkout_defects4j(
    *,
    project: str,
    bug_id: str,
    suffix: str,
    checkout_dir: Path,
    defects4j_root: str | Path,
) -> dict[str, Any]:
    ensure_dir(checkout_dir.parent)
    if _checkout_ready(checkout_dir):
        return {
            "status": "reused",
            "checkout_dir": str(checkout_dir),
            "command": [],
            "returncode": 0,
            "stdout_excerpt": "",
            "stderr_excerpt": "",
        }
    env = build_gate_env({})
    env["BUGFORGE_DEFECTS4J_ROOT"] = str(defects4j_root)
    command = [
        *_defects4j_command(defects4j_root),
        "checkout",
        "-p",
        project,
        "-v",
        f"{bug_id}{suffix}",
        "-w",
        str(checkout_dir),
    ]
    completed = subprocess.run(
        command,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
        env=env,
    )
    return {
        "status": "checked_out" if completed.returncode == 0 else "failed",
        "checkout_dir": str(checkout_dir),
        "command": command,
        "returncode": int(completed.returncode),
        "stdout_excerpt": str(completed.stdout or "")[-4000:],
        "stderr_excerpt": str(completed.stderr or "")[-4000:],
    }


def materialize_fixed_and_buggy_workspaces(
    *,
    instance_id: str,
    fixed_seed_dir: str | Path | None,
    workspaces_dir: Path,
    defects4j_root: str | Path,
) -> tuple[Path, Path, dict[str, Any]]:
    project, bug_id = parse_defects4j_instance(instance_id)
    ensure_dir(workspaces_dir)
    fixed_dir = workspaces_dir / "fixed"
    buggy_dir = workspaces_dir / "buggy"
    events: dict[str, Any] = {}

    if fixed_seed_dir and Path(fixed_seed_dir).exists():
        _copytree_clean(fixed_seed_dir, fixed_dir)
        events["fixed_materialize"] = {
            "status": "copied_from_seed",
            "seed_dir": str(fixed_seed_dir),
            "checkout_dir": str(fixed_dir),
        }
    else:
        events["fixed_materialize"] = _checkout_defects4j(
            project=project,
            bug_id=bug_id,
            suffix="f",
            checkout_dir=fixed_dir,
            defects4j_root=defects4j_root,
        )

    events["buggy_materialize"] = _checkout_defects4j(
        project=project,
        bug_id=bug_id,
        suffix="b",
        checkout_dir=buggy_dir,
        defects4j_root=defects4j_root,
    )
    return fixed_dir, buggy_dir, events


def infer_relative_test_path(final_test_path: str | Path, source: str) -> str:
    text = str(final_test_path).replace("\\", "/")
    marker = "/src/test/"
    idx = text.find(marker)
    if idx >= 0:
        return "src/test/" + text[idx + len(marker) :]
    package = ""
    class_name = ""
    import re

    package_match = re.search(r"package\s+([A-Za-z0-9_.]+)\s*;", source)
    class_match = re.search(r"class\s+([A-Za-z0-9_]+)", source)
    if package_match:
        package = package_match.group(1).replace(".", "/")
    if class_match:
        class_name = class_match.group(1)
    if package and class_name:
        return f"src/test/{package}/{class_name}.java"
    raise ValueError(f"unable_to_infer_test_path:{final_test_path}")


def _merge_test_gates(test_gates: list[dict[str, Any]], *, selectors: list[str], workspace_dir: Path) -> dict[str, Any]:
    if not test_gates:
        return {
            "name": "generated_tests",
            "status": "not_run",
            "selectors": selectors,
            "cwd": str(workspace_dir),
            "test_results": [],
        }
    failing_tests_count_re = re.compile(r'Failing tests:\s*(\d+)')

    def normalize_test_gate_status(gate: dict[str, Any]) -> dict[str, Any]:
        payload = dict(gate or {})
        status = str(payload.get("status") or "")
        if status == "timeout":
            return payload
        text = "\n".join(
            [
                str(payload.get("stdout_excerpt") or ""),
                str(payload.get("test_stdout") or ""),
                str(payload.get("failing_tests_text") or ""),
            ]
        )
        match = failing_tests_count_re.search(text)
        if match and int(match.group(1)) > 0:
            payload["status"] = "failed"
        return payload

    normalized_gates = [normalize_test_gate_status(gate) for gate in test_gates]
    timed_out = [gate for gate in normalized_gates if str(gate.get("status") or "") == "timeout"]
    failed = [
        gate
        for gate in normalized_gates
        if str(gate.get("status") or "") not in {"passed", "timeout"}
    ]
    merged = dict(timed_out[0] if timed_out else (failed[0] if failed else normalized_gates[-1]))
    merged["name"] = "generated_tests"
    if timed_out:
        merged["status"] = "timeout"
    elif failed:
        merged["status"] = "failed"
    else:
        merged["status"] = "passed"
    merged["selectors"] = selectors
    merged["cwd"] = str(workspace_dir)
    merged["test_results"] = [
        {
            "selector": selector,
            "status": gate.get("status"),
            "stdout_excerpt": gate.get("stdout_excerpt"),
            "stderr_excerpt": gate.get("stderr_excerpt"),
            "failing_tests_text": gate.get("failing_tests_text"),
            "duration_seconds": gate.get("duration_seconds"),
        }
        for selector, gate in zip(selectors, normalized_gates)
    ]
    return merged


def _gate_metadata(gate: dict[str, Any] | None) -> dict[str, Any]:
    if not isinstance(gate, dict):
        return {}
    metadata = gate.get("metadata")
    return dict(metadata) if isinstance(metadata, dict) else {}


def _is_infra_timeout_gate(gate: dict[str, Any] | None) -> bool:
    if str((gate or {}).get("status") or "") != "timeout":
        return False
    metadata = _gate_metadata(gate)
    timeout_scope = str(metadata.get("timeout_scope") or "")
    cleanup_ok = bool(metadata.get("timeout_cleanup_ok"))
    kill_strategy = str(metadata.get("timeout_kill_strategy") or "")
    if timeout_scope == "process_group" and cleanup_ok and kill_strategy.startswith("process_group_"):
        return False
    return True


def _run_generated_suite(
    *,
    workspace_dir: Path,
    relative_test_path: str,
    test_source: str,
    defects4j_root: str | Path,
    test_selector: str = "",
    config_path: str | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    _write_candidate(workspace_dir, relative_test_path, test_source)
    env = build_gate_env({})
    env["BUGFORGE_DEFECTS4J_ROOT"] = str(defects4j_root)
    config = load_agent_config(config_path)
    test_timeout_seconds = int(config.get("defects4j_test_timeout_seconds") or 120)
    compile_gate = run_gate(
        "compile",
        [*_defects4j_command(defects4j_root), "compile"],
        cwd=workspace_dir,
        env=env,
    ).to_dict()
    selectors = _selectors_for_source(test_source, test_selector)
    if str(compile_gate.get("status") or "") != "passed":
        return compile_gate, {
            "name": "generated_tests",
            "status": "not_run",
            "selectors": selectors,
            "cwd": str(workspace_dir),
            "test_results": [],
        }
    test_gates: list[dict[str, Any]] = []
    for selector in selectors:
        result = run_gate(
            "generated_test",
            [*_defects4j_command(defects4j_root), "test", "-t", selector],
            cwd=workspace_dir,
            env=env,
            timeout_seconds=test_timeout_seconds,
        ).to_dict()
        result["failing_tests_text"] = _read_failing_tests(workspace_dir)
        test_gates.append(result)
    return compile_gate, _merge_test_gates(test_gates, selectors=selectors, workspace_dir=workspace_dir)


def classify_evaluation(
    *,
    fixed_compile_gate: dict[str, Any],
    fixed_test_gate: dict[str, Any],
    buggy_compile_gate: dict[str, Any],
    buggy_test_gate: dict[str, Any],
) -> tuple[bool, str]:
    fixed_compile_status = str(fixed_compile_gate.get("status") or "not_run")
    fixed_test_status = str(fixed_test_gate.get("status") or "not_run")
    buggy_compile_status = str(buggy_compile_gate.get("status") or "not_run")
    buggy_test_status = str(buggy_test_gate.get("status") or "not_run")
    if fixed_compile_status != "passed":
        return False, "fixed_compile_failed"
    if fixed_test_status == "timeout":
        return False, "fixed_test_infra_hang" if _is_infra_timeout_gate(fixed_test_gate) else "fixed_test_timeout"
    if fixed_test_status != "passed":
        return False, "fixed_test_failed"
    if buggy_compile_status != "passed":
        return False, "buggy_compile_failed"
    if buggy_test_status == "timeout":
        return (
            (False, "buggy_test_infra_hang")
            if _is_infra_timeout_gate(buggy_test_gate)
            else (True, "buggy_test_timeout_kill")
        )
    if buggy_test_status == "failed":
        return True, "buggy_test_failed"
    if buggy_test_status == "passed":
        return False, "pass_pass"
    return False, "infra_error"


def run_fixed_buggy_evaluation(
    *,
    experiment_root: Path,
    method: str,
    project: str,
    instance_id: str,
    method_target_id: str,
    final_test_suite_path: str | Path,
    fixed_seed_dir: str | Path | None,
    defects4j_root: str | Path,
    recorder: MetricsRecorder,
    config_path: str | None = None,
    target_metrics_path: str = "",
    target_metrics_summary: dict[str, Any] | None = None,
    workspace_root: str | Path | None = None,
) -> dict[str, Any]:
    instance_slug = safe_fs_name(instance_id)
    method_slug = safe_fs_name(method_target_id)
    run_dir = experiment_root / "runs" / method / instance_slug / method_slug
    evaluation_dir = run_dir / "evaluation"
    # Keep reports persistent while routing disposable checkouts alongside the
    # tester workspaces. The batch runner removes this per-experiment tree after
    # completion; ordinary experiments retain their existing directory layout.
    workspaces_dir = (
        Path(workspace_root) / "evaluation" / method / instance_slug / method_slug / "workspaces"
        if workspace_root is not None
        else evaluation_dir / "workspaces"
    )
    ensure_dir(evaluation_dir)

    test_source = Path(final_test_suite_path).read_text(encoding="utf-8")
    relative_test_path = infer_relative_test_path(final_test_suite_path, test_source)

    fixed_dir, buggy_dir, materialize_events = materialize_fixed_and_buggy_workspaces(
        instance_id=instance_id,
        fixed_seed_dir=fixed_seed_dir,
        workspaces_dir=workspaces_dir,
        defects4j_root=defects4j_root,
    )
    write_json(evaluation_dir / "workspace_materialization.json", materialize_events)

    fixed_compile_gate: dict[str, Any]
    fixed_test_gate: dict[str, Any]
    with recorder.stage("fixed_eval_gate") as state:
        fixed_compile_gate, fixed_test_gate = _run_generated_suite(
            workspace_dir=fixed_dir,
            relative_test_path=relative_test_path,
            test_source=test_source,
            defects4j_root=defects4j_root,
            config_path=config_path,
        )
        state["status"] = "passed" if fixed_compile_gate.get("status") == "passed" and fixed_test_gate.get("status") == "passed" else "failed"
    fixed_gate_payload = {
        "schema_version": "bugforge.experiment_3_1.eval_gate.v1",
        "side": "fixed",
        "workspace_dir": str(fixed_dir),
        "relative_test_path": relative_test_path,
        "compile_gate": fixed_compile_gate,
        "test_gate": fixed_test_gate,
        "generated_at": now_iso(),
    }
    fixed_gate_path = evaluation_dir / "fixed_eval_gate.json"
    write_json(fixed_gate_path, fixed_gate_payload)

    buggy_compile_gate: dict[str, Any]
    buggy_test_gate: dict[str, Any]
    with recorder.stage("buggy_eval_gate") as state:
        buggy_compile_gate, buggy_test_gate = _run_generated_suite(
            workspace_dir=buggy_dir,
            relative_test_path=relative_test_path,
            test_source=test_source,
            defects4j_root=defects4j_root,
            config_path=config_path,
        )
        state["status"] = "passed" if buggy_compile_gate.get("status") == "passed" else "failed"
    buggy_gate_payload = {
        "schema_version": "bugforge.experiment_3_1.eval_gate.v1",
        "side": "buggy",
        "workspace_dir": str(buggy_dir),
        "relative_test_path": relative_test_path,
        "compile_gate": buggy_compile_gate,
        "test_gate": buggy_test_gate,
        "generated_at": now_iso(),
    }
    buggy_gate_path = evaluation_dir / "buggy_eval_gate.json"
    write_json(buggy_gate_path, buggy_gate_payload)

    fixed_compile_status = str(fixed_compile_gate.get("status") or "not_run")
    fixed_test_status = str(fixed_test_gate.get("status") or "not_run")
    buggy_compile_status = str(buggy_compile_gate.get("status") or "not_run")
    buggy_test_status = str(buggy_test_gate.get("status") or "not_run")
    strict_detected, failure_class = classify_evaluation(
        fixed_compile_gate=fixed_compile_gate,
        fixed_test_gate=fixed_test_gate,
        buggy_compile_gate=buggy_compile_gate,
        buggy_test_gate=buggy_test_gate,
    )
    result = {
        "schema_version": "bugforge.experiment_3_1.evaluation_result.v1",
        "method": method,
        "project": project,
        "instance_id": instance_id,
        "method_target_id": method_target_id,
        "final_test_suite_path": str(final_test_suite_path),
        "relative_test_path": relative_test_path,
        "fixed_compile_status": fixed_compile_status,
        "fixed_test_status": fixed_test_status,
        "buggy_compile_status": buggy_compile_status,
        "buggy_test_status": buggy_test_status,
        "strict_real_bug_detected": strict_detected,
        "failure_class": failure_class,
        "fixed_eval_gate_path": str(fixed_gate_path),
        "buggy_eval_gate_path": str(buggy_gate_path),
        "target_metrics_path": str(target_metrics_path or ""),
        "target_metrics_summary": dict(target_metrics_summary or {}),
        "generated_at": now_iso(),
    }
    result_path = evaluation_dir / "evaluation_result.json"
    write_json(result_path, result)
    recorder.record_evaluation(result)
    if not strict_detected:
        recorder.record_failure(
            stage="fixed_buggy_evaluation",
            failure_type=failure_class,
            message=f"strict_real_bug_detected=false ({failure_class})",
            artifact_path=str(result_path),
        )
    return result

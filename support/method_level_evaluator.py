from __future__ import annotations

import re
import shutil
from pathlib import Path
from typing import Any

from agent.injector.phase2_types import InjectionPlanCandidate
from agent.injector.types import TargetHandle
from agent.injector.executor.compile_gate import run_gate
from agent.tester.baseline_runner import _copy_workspace_seed, _selectors_for_source, _write_candidate
from agent.tester.coverage_runner import (
    _measure_snapshot_in_workspace,
    _parse_coverage_xml,
    _target_lines_and_branches,
)
from agent.tester.mutation_runner import run_mutation_analysis
from agent.tester.types import CoverageSnapshot, TesterCase

from support.java_build import (
    _ant_env,
    _copy_suite_into_checkout,
    _d4j_build_file,
    _d4j_projects_dir,
    _export_property,
    _major_ant_bin,
    _usable_evosuite_runtime_jar,
)
from support.jacoco_method_coverage import (
    run_jacoco_generated_suite_coverage,
    stage_internal_suite_source,
)
from support.run_metrics import ensure_dir, now_iso, write_json


def build_probe_case(target_handle: dict[str, Any]) -> TesterCase:
    target = TargetHandle.from_payload(dict(target_handle or {}))
    empty_plan = InjectionPlanCandidate.from_payload(
        {
            "plan_id": "target_metrics_probe",
            "skill_id": "",
            "target_handle": target.to_dict(),
            "primary_unit_id": "",
            "supporting_unit_ids": [],
            "matched_view_ids": [],
            "mechanism_intent": None,
            "edit_steps": [],
            "diffs": [],
            "behavior_delta": None,
            "confidence": 0.0,
            "compiler_trace": {},
        }
    )
    return TesterCase(
        schema_version="bugforge.tester.case.v1",
        case_id="target_metrics_probe",
        target_handle=target,
        shared_context_session_path="",
        shared_context_session={},
        selected_plan_path="",
        selected_plan=empty_plan,
        execution_trace_path="",
        execution_trace={},
        fixed_workspace_dir="",
        injected_workspace_dir="",
        mechanism_summary="",
        target_method_source_no_comments="",
        target_method_summary="",
        mutgen_summary_meta={},
        initial_mutation_feedback={},
        initial_mutation_result={},
        behavior_delta=None,
        local_patch_summary=None,
        trigger_recipe=None,
        coverage_guidance={},
        related_tests=[],
        sibling_methods=[],
        cross_class_context=[],
        notes=["target_metrics_probe_case"],
    )


def normalize_coverage_snapshot(snapshot: Any) -> dict[str, Any]:
    if snapshot is None:
        return {
            "status": "missing",
            "target_method_executable_line_total": 0,
            "target_method_executable_line_covered": 0,
            "target_method_executable_line_coverage": 0.0,
            "target_method_branch_site_total": 0,
            "target_method_branch_site_covered": 0,
            "target_method_branch_site_coverage": 0.0,
            "raw_snapshot": {},
        }
    executable_total = len(list(snapshot.executable_line_candidates or []))
    executable_covered = len(list(snapshot.covered_lines or []))
    branch_total = len(list(snapshot.branch_sites or []))
    branch_covered = max(branch_total - len(list(snapshot.uncovered_branches or [])), 0)
    return {
        "status": str(snapshot.status or "measured"),
        "target_method_executable_line_total": int(executable_total),
        "target_method_executable_line_covered": int(executable_covered),
        "target_method_executable_line_coverage": round((executable_covered / executable_total), 4) if executable_total > 0 else 0.0,
        "target_method_branch_site_total": int(branch_total),
        "target_method_branch_site_covered": int(branch_covered),
        "target_method_branch_site_coverage": round((branch_covered / branch_total), 4) if branch_total > 0 else 0.0,
        "raw_snapshot": snapshot.to_dict(),
    }


def merge_coverage_snapshots(snapshots: list[CoverageSnapshot]) -> CoverageSnapshot | None:
    if not snapshots:
        return None
    base = snapshots[0]
    covered_lines = sorted({int(line) for snapshot in snapshots for line in list(snapshot.covered_lines or [])})
    branch_sites_by_line: dict[int, dict[str, Any]] = {}
    covered_branch_lines: set[int] = set()
    for snapshot in snapshots:
        for entry in list(snapshot.branch_sites or []):
            line = int(entry.get("line") or 0)
            if line > 0 and line not in branch_sites_by_line:
                branch_sites_by_line[line] = dict(entry)
        uncovered_lines = {
            int(entry.get("line") or 0)
            for entry in list(snapshot.uncovered_branches or [])
            if int(entry.get("line") or 0) > 0
        }
        for entry in list(snapshot.branch_sites or []):
            line = int(entry.get("line") or 0)
            if line > 0 and line not in uncovered_lines:
                covered_branch_lines.add(line)
    branch_sites = [branch_sites_by_line[line] for line in sorted(branch_sites_by_line)]
    uncovered_branches = [
        dict(entry)
        for entry in branch_sites
        if int(entry.get("line") or 0) not in covered_branch_lines
    ]
    return CoverageSnapshot(
        status="measured",
        source=str(base.source or "defects4j_coverage"),
        file_path=str(base.file_path or ""),
        class_name=str(base.class_name or ""),
        method_signature=str(base.method_signature or ""),
        start_line=int(base.start_line or 0),
        end_line=int(base.end_line or 0),
        total_method_lines=int(base.total_method_lines or 0),
        executable_line_candidates=sorted({int(line) for snapshot in snapshots for line in list(snapshot.executable_line_candidates or [])}),
        covered_lines=covered_lines,
        uncovered_lines=[
            int(line)
            for line in list(base.executable_line_candidates or [])
            if int(line) not in set(covered_lines)
        ],
        branch_sites=branch_sites,
        uncovered_branches=uncovered_branches,
        metadata={
            "selector_count": len(snapshots),
            "selector_union": [
                str((snapshot.metadata or {}).get("selector") or "")
                for snapshot in snapshots
            ],
        },
        notes=["Coverage snapshot merged across the full test suite selector set."],
    )


def suite_source_metadata(source_text: str, fallback_class_name: str) -> tuple[str, str, str]:
    normalized = str(source_text or "")
    package_name = ""
    simple_class_name = ""
    for line in normalized.splitlines():
        stripped = line.strip()
        if stripped.startswith("package ") and stripped.endswith(";"):
            package_name = stripped[len("package ") : -1].strip()
            break
    for line in normalized.splitlines():
        stripped = line.strip()
        if " class " in f" {stripped} " or stripped.startswith("class "):
            parts = stripped.replace("{", " {").split()
            if "class" in parts:
                idx = parts.index("class")
                if idx + 1 < len(parts):
                    simple_class_name = parts[idx + 1].strip()
                    break
    if not simple_class_name:
        package_name, _, fallback_simple = str(fallback_class_name or "").rpartition(".")
        simple_class_name = fallback_simple or "BugForgeTargetMetricsProbe"
    fqcn = f"{package_name}.{simple_class_name}" if package_name else simple_class_name
    return package_name, simple_class_name, fqcn


def relative_test_path_from_source(source_text: str, fallback_class_name: str) -> str:
    package_name, simple_class_name, _fqcn = suite_source_metadata(source_text, fallback_class_name)
    package_path = package_name.replace(".", "/") if package_name else ""
    if package_path:
        return f"src/test/java/{package_path}/{simple_class_name}.java"
    return f"src/test/java/{simple_class_name}.java"


def snapshot_from_xml(
    *,
    probe_case: TesterCase,
    xml_path: Path,
    metadata: dict[str, Any],
) -> CoverageSnapshot:
    executable_line_candidates, branch_sites = _target_lines_and_branches(probe_case)
    covered_lines, covered_branches, xml_metadata = _parse_coverage_xml(
        xml_path,
        target_file_path=str(probe_case.target_handle.file_path or ""),
        target_lines=executable_line_candidates,
        branch_sites=branch_sites,
    )
    covered_line_set = set(covered_lines)
    covered_branch_lines = {int(entry.get("line") or 0) for entry in covered_branches}
    raw_lines = str(probe_case.target_handle.method_source or "").splitlines()
    return CoverageSnapshot(
        status="coverage_unresolved" if bool(xml_metadata.get("coverage_unresolved")) else "measured",
        source="generated_suite_coverage",
        file_path=str(probe_case.target_handle.file_path or ""),
        class_name=str(probe_case.target_handle.class_name or ""),
        method_signature=str(probe_case.target_handle.method_signature or ""),
        start_line=max(int(probe_case.target_handle.start_line or 0), 1),
        end_line=max(int(probe_case.target_handle.end_line or 0), max(int(probe_case.target_handle.start_line or 0), 1) + max(len(raw_lines) - 1, 0)),
        total_method_lines=len(raw_lines),
        executable_line_candidates=list(executable_line_candidates),
        covered_lines=sorted(covered_line_set),
        uncovered_lines=[line for line in executable_line_candidates if line not in covered_line_set],
        branch_sites=list(branch_sites),
        uncovered_branches=[
            entry
            for entry in branch_sites
            if int(entry.get("line") or 0) not in covered_branch_lines
        ],
        metadata={**metadata, **xml_metadata},
        notes=["Coverage snapshot measured from generated-suite cobertura report."],
    )


def target_class_instrument_pattern(target_handle: TargetHandle) -> str:
    class_name = str(target_handle.class_name or "").strip()
    if not class_name:
        return ""
    return class_name.replace(".", "/") + "*.class"


def _adapt_evosuite_suite_for_method_metrics(tests_src_dir: str | Path) -> dict[str, Any]:
    tests_root = Path(tests_src_dir)
    changed_files: list[str] = []
    replacements = 0
    if not tests_root.exists():
        return {
            "status": "missing_tests_src_dir",
            "tests_src_dir": str(tests_root),
            "changed_files": changed_files,
            "replacement_count": replacements,
        }
    for java_file in sorted(tests_root.rglob("*.java")):
        try:
            source = java_file.read_text(encoding="utf-8", errors="replace")
        except Exception:
            continue
        updated = source
        for marker in ["separateClassLoader = true", "separateClassLoader=true"]:
            count = updated.count(marker)
            if count:
                updated = updated.replace(marker, marker.replace("true", "false"))
                replacements += count
        if updated != source:
            java_file.write_text(updated, encoding="utf-8")
            changed_files.append(str(java_file))
    return {
        "status": "adapted" if changed_files else "not_needed",
        "tests_src_dir": str(tests_root),
        "changed_files": changed_files,
        "replacement_count": replacements,
        "reason": "disable_evosuite_separate_classloader_for_method_level_metrics",
    }


def _adapt_evosuite_suite_for_major_mutation(tests_src_dir: str | Path) -> dict[str, Any]:
    tests_root = Path(tests_src_dir)
    changed_files: list[str] = []
    replacements = 0
    if not tests_root.exists():
        return {
            "status": "missing_tests_src_dir",
            "tests_src_dir": str(tests_root),
            "changed_files": changed_files,
            "replacement_count": replacements,
            "reason": "plain_junit_for_major_in_vm_runner",
        }
    for java_file in sorted(tests_root.rglob("*_ESTest.java")):
        if java_file.name.endswith("_scaffolding.java"):
            continue
        try:
            source = java_file.read_text(encoding="utf-8", errors="replace")
        except Exception:
            continue
        updated = source
        replacement_pairs = [
            ("import org.evosuite.runtime.EvoRunner;\n", ""),
            ("import org.evosuite.runtime.EvoRunnerParameters;\n", ""),
            ("import org.junit.runner.RunWith;\n", ""),
        ]
        for before, after in replacement_pairs:
            count = updated.count(before)
            if count:
                updated = updated.replace(before, after)
                replacements += count
        runner_pattern = re.compile(r"^@RunWith\(EvoRunner\.class\)\s*@EvoRunnerParameters\(.*?\)\s*\n", re.MULTILINE)
        updated, count = runner_pattern.subn("", updated)
        replacements += count
        extends_pattern = re.compile(r"(public\s+class\s+([A-Za-z0-9_]+)_ESTest)\s+extends\s+\2_ESTest_scaffolding\s*\{")
        updated, count = extends_pattern.subn(r"\1 {", updated)
        replacements += count
        if updated != source:
            java_file.write_text(updated, encoding="utf-8")
            changed_files.append(str(java_file))
    return {
        "status": "adapted" if changed_files else "not_needed",
        "tests_src_dir": str(tests_root),
        "changed_files": changed_files,
        "replacement_count": replacements,
        "reason": "plain_junit_for_major_in_vm_runner",
    }



def _java_test_method_names(source: str) -> list[str]:
    names: list[str] = []
    pattern = re.compile(
        r"@Test(?:\s*\([^)]*\))?(?:\s*@[^\n]+)*\s*"
        r"public\s+void\s+([A-Za-z_$][A-Za-z0-9_$]*)\s*\(",
        re.MULTILINE,
    )
    for match in pattern.finditer(str(source or "")):
        name = str(match.group(1) or "").strip()
        if name and name not in names:
            names.append(name)
    return names


def _external_suite_test_method_index(tests_src_dir: str | Path) -> dict[str, dict[str, Any]]:
    tests_root = Path(tests_src_dir)
    index: dict[str, dict[str, Any]] = {}
    if not tests_root.exists():
        return index
    for java_file in sorted(tests_root.rglob("*.java")):
        if java_file.name.endswith("_scaffolding.java"):
            continue
        try:
            source = java_file.read_text(encoding="utf-8", errors="replace")
        except Exception:
            continue
        rel = java_file.relative_to(tests_root).with_suffix("").as_posix()
        class_name = rel.replace("/", ".")
        methods = _java_test_method_names(source)
        if not methods:
            continue
        index[class_name] = {
            "file": str(java_file),
            "relative_path": java_file.relative_to(tests_root).as_posix(),
            "class_name": class_name,
            "method_names": methods,
            "method_count": len(methods),
        }
    return index


def _parse_failing_external_test_methods(text: str, known_classes: set[str]) -> dict[str, list[str]]:
    failures: dict[str, list[str]] = {}
    normalized = str(text or "")
    patterns = [
        re.compile(r"(?P<class>[A-Za-z_$][A-Za-z0-9_$.]*(?:_ESTest|_Test))\[(?P<method>[A-Za-z_$][A-Za-z0-9_$]*)\]"),
        re.compile(r"(?P<class>[A-Za-z_$][A-Za-z0-9_$.]*(?:_ESTest|_Test))\.(?P<method>test[A-Za-z0-9_$]*)\b"),
    ]
    for pattern in patterns:
        for match in pattern.finditer(normalized):
            class_name = str(match.group("class") or "").strip()
            method_name = str(match.group("method") or "").strip()
            if not class_name or not method_name:
                continue
            candidates = [class_name]
            if "." not in class_name:
                candidates.extend([item for item in known_classes if item.endswith(f".{class_name}") or item == class_name])
            for candidate in candidates:
                if known_classes and candidate not in known_classes:
                    continue
                failures.setdefault(candidate, [])
                if method_name not in failures[candidate]:
                    failures[candidate].append(method_name)
    return failures


def _disable_java_test_methods(java_file: Path, method_names: set[str], reason: str) -> dict[str, Any]:
    try:
        source = java_file.read_text(encoding="utf-8", errors="replace")
    except Exception as exc:
        return {
            "file": str(java_file),
            "disabled_methods": [],
            "status": "read_failed",
            "error": f"{exc.__class__.__name__}: {exc}",
        }
    disabled: list[str] = []
    updated = source
    for method_name in sorted(method_names):
        pattern = re.compile(
            r"(?P<prefix>(?:^[ \t]*@[^\n]+\n)*^[ \t]*@Test(?:\s*\([^)]*\))?\s*\n)"
            r"(?P<decl>[ \t]*public\s+void\s+" + re.escape(method_name) + r"\s*\()",
            re.MULTILINE,
        )

        def repl(match: re.Match[str]) -> str:
            block = match.group(0)
            if "@org.junit.Ignore" in block:
                return block
            disabled.append(method_name)
            return f"{match.group('prefix')}    @org.junit.Ignore(\"{reason}\")\n{match.group('decl')}"

        updated = pattern.sub(repl, updated, count=1)
    if updated != source:
        java_file.write_text(updated, encoding="utf-8")
    return {
        "file": str(java_file),
        "disabled_methods": disabled,
        "status": "updated" if disabled else "not_found",
    }


def _gate_to_payload(gate: Any) -> dict[str, Any]:
    if hasattr(gate, "to_dict"):
        return gate.to_dict()
    return dict(gate or {})


def _filter_unstable_external_tests_for_major(
    *,
    workspace_dir: Path,
    tests_src_dir: str | Path,
    include_pattern: str,
    defects4j_root: str | Path,
    runtime_override_dir: str | Path,
    max_rounds: int = 3,
    timeout_seconds: int = 120,
) -> dict[str, Any]:
    workspace_dir = Path(workspace_dir).expanduser().resolve()
    tests_root = Path(tests_src_dir)
    if not tests_root.is_absolute():
        tests_root = (workspace_dir / tests_root).resolve()
    else:
        tests_root = tests_root.expanduser().resolve()
    selector_hint = str(include_pattern or "*_ESTest.java").strip() or "*_ESTest.java"
    defects4j_root = Path(defects4j_root).expanduser().resolve()
    runtime_override_dir = Path(runtime_override_dir).expanduser().resolve()
    method_index = _external_suite_test_method_index(tests_root)
    total_methods_before = sum(int(item.get("method_count") or 0) for item in method_index.values())
    payload: dict[str, Any] = {
        "schema_version": "bugforge.external_suite.stable_filter.v1",
        "status": "not_run",
        "tests_src_dir": str(tests_root),
        "include_pattern": selector_hint,
        "rounds": [],
        "disabled": [],
        "disabled_count": 0,
        "total_methods_before": total_methods_before,
        "total_methods_after": total_methods_before,
        "reason": "pre_mutation_generated_suite_stability_filter",
    }
    if not tests_root.exists():
        payload["status"] = "missing_tests_src_dir"
        return payload
    if total_methods_before <= 0:
        payload["status"] = "no_test_methods"
        return payload

    env = _ant_env(defects4j_root)
    env["D4J_HOME"] = str(defects4j_root)
    env["TESTGEN_LIB_DIR"] = str(defects4j_root / "framework" / "lib" / "test_generation" / "generation")
    env["TESTGEN_BIN_DIR"] = str(defects4j_root / "framework" / "lib" / "test_generation" / "bin")
    env["PATH"] = str(defects4j_root / "major" / "bin") + ":" + env.get("PATH", "")
    ant = str(_major_ant_bin(defects4j_root))
    build_file = str(_d4j_build_file(defects4j_root))
    projects_dir = str(_d4j_projects_dir(defects4j_root))

    compile_log = workspace_dir / ".bugforge_stable_filter_compile.log"
    compile_cmd = [
        ant,
        "-logfile",
        str(compile_log),
        "-f",
        build_file,
        f"-Dd4j.home={defects4j_root}",
        f"-Dd4j.dir.projects={projects_dir}",
        f"-Dd4j.dir.lib.testgen.rt={runtime_override_dir}",
        f"-Dbasedir={workspace_dir}",
        f"-Dd4j.test.dir={tests_root}",
        "compile.gen.tests",
    ]
    compile_gate = run_gate(
        "stable_filter_compile_generated_tests",
        compile_cmd,
        cwd=workspace_dir,
        env=env,
        timeout_seconds=timeout_seconds,
    )
    payload["compile_gate"] = _gate_to_payload(compile_gate)
    if str(compile_gate.status or "") != "passed":
        payload["status"] = "compile_failed"
        return payload

    known_classes = set(method_index.keys())
    disabled_by_class: dict[str, set[str]] = {}
    for round_index in range(1, max(1, int(max_rounds)) + 1):
        result_file = workspace_dir / f"failing_tests.stable_filter.round_{round_index:02d}.generated"
        if result_file.exists():
            result_file.unlink()
        run_log = workspace_dir / f".bugforge_stable_filter_run_{round_index:02d}.log"
        run_cmd = [
            ant,
            "-logfile",
            str(run_log),
            "-f",
            build_file,
            f"-Dd4j.home={defects4j_root}",
            f"-Dd4j.dir.projects={projects_dir}",
            f"-Dd4j.dir.lib.testgen.rt={runtime_override_dir}",
            f"-Dbasedir={workspace_dir}",
            f"-Dd4j.test.dir={tests_root}",
            f"-Dd4j.test.include={selector_hint}",
            f"-DOUTFILE={result_file}",
            "run.gen.tests",
        ]
        run_gate_result = run_gate(
            "stable_filter_run_generated_tests",
            run_cmd,
            cwd=workspace_dir,
            env=env,
            timeout_seconds=timeout_seconds,
        )
        failing_text = result_file.read_text(encoding="utf-8", errors="replace") if result_file.exists() else ""
        log_text = run_log.read_text(encoding="utf-8", errors="replace")[-20000:] if run_log.exists() else ""
        combined_text = "\n".join([
            failing_text,
            str(run_gate_result.stdout_excerpt or ""),
            str(run_gate_result.stderr_excerpt or ""),
            log_text,
        ])
        failing_methods = _parse_failing_external_test_methods(combined_text, known_classes)
        round_payload = {
            "round": round_index,
            "gate": _gate_to_payload(run_gate_result),
            "failing_tests_path": str(result_file) if result_file.exists() else "",
            "run_log_path": str(run_log) if run_log.exists() else "",
            "parsed_failing_methods": {key: list(value) for key, value in failing_methods.items()},
            "failing_tests_excerpt": failing_text[-8000:],
        }
        payload["rounds"].append(round_payload)
        if str(run_gate_result.status or "") == "passed" and not failing_methods:
            payload["status"] = "passed" if disabled_by_class else "not_needed"
            break
        new_failures: dict[str, set[str]] = {}
        for class_name, methods in failing_methods.items():
            already = disabled_by_class.setdefault(class_name, set())
            for method_name in methods:
                if method_name not in already:
                    new_failures.setdefault(class_name, set()).add(method_name)
        if not new_failures:
            payload["status"] = "failed_unparsed_or_no_new_failures"
            break
        for class_name, method_names in sorted(new_failures.items()):
            class_info = method_index.get(class_name) or {}
            java_file = Path(str(class_info.get("file") or ""))
            update = _disable_java_test_methods(
                java_file,
                method_names,
                "disabled by BugForge stable-test filter before Major mutation",
            )
            update["class_name"] = class_name
            payload["disabled"].append(update)
            for disabled_method in list(update.get("disabled_methods") or []):
                disabled_by_class.setdefault(class_name, set()).add(str(disabled_method))
    else:
        payload["status"] = "max_rounds_reached"

    final_index = _external_suite_test_method_index(tests_root)
    disabled_count = sum(len(values) for values in disabled_by_class.values())
    payload["disabled_count"] = disabled_count
    payload["disabled_by_class"] = {key: sorted(values) for key, values in sorted(disabled_by_class.items())}
    payload["total_methods_after"] = max(total_methods_before - disabled_count, 0)
    payload["method_index_after"] = final_index
    return payload


def measure_internal_suite_coverage(
    *,
    workspace_dir: Path,
    selector_candidates: list[str],
    defects4j_root: str | Path,
    probe_case: TesterCase,
    output_dir: Path,
) -> tuple[CoverageSnapshot | None, dict[str, Any]]:
    executable_line_candidates, branch_sites = _target_lines_and_branches(probe_case)
    snapshots: list[CoverageSnapshot] = []
    run_records: list[dict[str, Any]] = []
    for selector in selector_candidates:
        selector_dir = output_dir / f"selector_{len(run_records) + 1:02d}"
        selector_dir.mkdir(parents=True, exist_ok=True)
        snapshot, metadata = _measure_snapshot_in_workspace(
            tester_case=probe_case,
            workspace_dir=workspace_dir,
            selector=selector,
            target_file_path=str(probe_case.target_handle.file_path or ""),
            executable_line_candidates=executable_line_candidates,
            branch_sites=branch_sites,
            defects4j_root=defects4j_root,
        )
        run_record = {
            "selector": selector,
            "coverage_gate": dict(metadata.get("coverage_gate") or {}),
            "target_file_matched": metadata.get("target_file_matched"),
            "matched_class_filenames": list(metadata.get("matched_class_filenames") or []),
            "coverage_unresolved": metadata.get("coverage_unresolved"),
        }
        if snapshot is not None:
            snapshots.append(snapshot)
            run_record["snapshot_status"] = str(snapshot.status or "")
            run_record["covered_lines"] = list(snapshot.covered_lines or [])
            write_json(selector_dir / "coverage_snapshot.json", snapshot.to_dict())
        else:
            write_json(selector_dir / "coverage_snapshot.json", {"status": "missing", "metadata": metadata})
        run_records.append(run_record)
    return merge_coverage_snapshots(snapshots), {
        "run_records": run_records,
        "measurement_backend": "defects4j_coverage_selector",
    }


def measure_generated_suite_coverage(
    *,
    workspace_dir: Path,
    tests_src_dir: str,
    include_pattern: str,
    defects4j_root: str | Path,
    probe_case: TesterCase,
    output_dir: Path,
    runtime_override_dir: Path | None = None,
) -> tuple[CoverageSnapshot | None, dict[str, Any]]:
    workspace_dir = Path(workspace_dir).expanduser().resolve()
    if runtime_override_dir is not None:
        runtime_override_dir = Path(runtime_override_dir).expanduser()
        if not runtime_override_dir.is_absolute():
            runtime_override_dir = (workspace_dir / runtime_override_dir).resolve()
        else:
            runtime_override_dir = runtime_override_dir.resolve()
    tests_src_path = Path(tests_src_dir)
    if not tests_src_path.is_absolute():
        tests_src_path = (workspace_dir / tests_src_path).resolve()
    else:
        tests_src_path = tests_src_path.expanduser().resolve()
    ant = str(_major_ant_bin(defects4j_root))
    build_file = str(_d4j_build_file(defects4j_root))
    env = _ant_env(defects4j_root)
    env["D4J_HOME"] = str(defects4j_root)
    env["TESTGEN_LIB_DIR"] = str(Path(defects4j_root) / "framework" / "lib" / "test_generation" / "generation")
    env["TESTGEN_BIN_DIR"] = str(Path(defects4j_root) / "framework" / "lib" / "test_generation" / "bin")
    coverage_report_dir = output_dir / "coverage_report"
    coverage_report_dir.mkdir(parents=True, exist_ok=True)
    result_file = workspace_dir / "failing_tests.generated"
    if result_file.exists():
        result_file.unlink()
    base_cmd = [
        ant,
        "-f",
        build_file,
        f"-Dd4j.home={defects4j_root}",
        f"-Dd4j.dir.projects={_d4j_projects_dir(defects4j_root)}",
        f"-Dbasedir={workspace_dir}",
        f"-Dd4j.test.dir={tests_src_path}",
        f"-Dd4j.test.include={include_pattern}",
        f"-Dd4j.dir.coverage.report={coverage_report_dir}",
        f"-DOUTFILE={result_file}",
    ]
    instrument_pattern = target_class_instrument_pattern(probe_case.target_handle)
    if instrument_pattern:
        base_cmd.append(f"-Dd4j.classes.instrument={instrument_pattern}")
    if runtime_override_dir is not None:
        base_cmd.append(f"-Dd4j.dir.lib.testgen.rt={runtime_override_dir}")
    compile_gate = run_gate(
        "target_metrics_compile_gen_tests",
        [*base_cmd, "compile.gen.tests"],
        cwd=workspace_dir,
        env=env,
    ).to_dict()
    if str(compile_gate.get("status") or "") != "passed":
        return None, {"compile_gate": compile_gate}
    coverage_gate = run_gate(
        "target_metrics_generated_suite_coverage",
        [*base_cmd, "coverage.instrument", "run.gen.tests", "coverage.report"],
        cwd=workspace_dir,
        env=env,
        timeout_seconds=180,
    ).to_dict()
    xml_path = coverage_report_dir / "coverage.xml"
    metadata = {
        "compile_gate": compile_gate,
        "coverage_gate": coverage_gate,
        "include_pattern": include_pattern,
        "tests_src_dir": str(tests_src_path),
        "coverage_report_dir": str(coverage_report_dir),
        "instrument_pattern": instrument_pattern,
    }
    if str(coverage_gate.get("status") or "") != "passed" or not xml_path.exists():
        return None, metadata
    return snapshot_from_xml(probe_case=probe_case, xml_path=xml_path, metadata=metadata), metadata


def collect_internal_suite_coverage(
    *,
    fixed_workspace_dir: str | Path,
    defects4j_root: str | Path,
    final_test_suite_path: str | Path,
    target_handle: dict[str, Any],
    output_dir: Path,
    workspace_root: str | Path | None = None,
) -> tuple[dict[str, Any], str, str]:
    workspace_dir = (
        (Path(workspace_root) / "target_metrics" / "coverage_workspace")
        if workspace_root
        else (output_dir / "coverage_workspace")
    ).expanduser().resolve()
    workspace_dir.parent.mkdir(parents=True, exist_ok=True)
    _copy_workspace_seed(str(fixed_workspace_dir), workspace_dir)
    source_text = Path(final_test_suite_path).read_text(encoding="utf-8")
    staged = stage_internal_suite_source(
        workspace_dir=workspace_dir,
        defects4j_root=defects4j_root,
        source_text=source_text,
        fallback_class_name=str(target_handle.get("class_name") or ""),
    )
    runtime_override_dir = workspace_dir / ".bugforge_testgen_runtime"
    ensure_dir(runtime_override_dir)
    shutil.copy2(_usable_evosuite_runtime_jar(defects4j_root), runtime_override_dir / "evosuite-rt.jar")
    coverage_payload, coverage_meta = run_jacoco_generated_suite_coverage(
        workspace_dir=workspace_dir,
        tests_src_dir=str(staged.get("tests_src_dir") or ""),
        include_pattern=str(staged.get("include_pattern") or ""),
        defects4j_root=defects4j_root,
        target_handle=target_handle,
        output_dir=output_dir,
        runtime_override_dir=runtime_override_dir,
    )
    if coverage_payload is None:
        coverage_payload = normalize_coverage_snapshot(None)
    coverage_payload["measurement_mode"] = "internal_suite_jacoco"
    coverage_payload["workspace_dir"] = str(workspace_dir)
    coverage_payload["selector_candidates"] = list(staged.get("selector_candidates") or [])
    coverage_payload["staged_test_path"] = str(staged.get("staged_test_path") or "")
    coverage_payload["testgen_runtime_dir"] = str(runtime_override_dir)
    coverage_payload.update(dict(coverage_meta or {}))
    selector_candidates = list(coverage_payload.get("selector_candidates") or [])
    mutation_selector = (
        (selector_candidates[0] if selector_candidates else "")
        or str(staged.get("fqcn") or "")
        or str(target_handle.get("class_name") or "").strip()
    )
    return coverage_payload, str(workspace_dir), mutation_selector


def collect_external_suite_coverage(
    *,
    fixed_workspace_dir: str | Path,
    generated_suite_dir: str | Path,
    defects4j_root: str | Path,
    target_handle: dict[str, Any],
    output_dir: Path,
    workspace_root: str | Path | None = None,
) -> tuple[dict[str, Any], str, str]:
    workspace_dir = (
        (Path(workspace_root) / "target_metrics" / "coverage_workspace")
        if workspace_root
        else (output_dir / "coverage_workspace")
    ).expanduser().resolve()
    workspace_dir.parent.mkdir(parents=True, exist_ok=True)
    _copy_workspace_seed(str(fixed_workspace_dir), workspace_dir)
    tests_src_dir = _export_property(defects4j_root=defects4j_root, checkout_dir=workspace_dir, prop="dir.src.tests")
    suite_copy = _copy_suite_into_checkout(
        generated_suite_dir=Path(generated_suite_dir),
        checkout_dir=workspace_dir,
        tests_src_dir=tests_src_dir,
    )
    selector_candidates = [
        str(item or "").strip()
        for item in list(suite_copy.get("selector_candidates") or [])
        if str(item or "").strip() and not str(item or "").strip().endswith("_scaffolding")
    ]
    staged_tests_src_dir = str(suite_copy.get("tests_src_dir") or "")
    evosuite_metrics_adapter = _adapt_evosuite_suite_for_method_metrics(staged_tests_src_dir)
    runtime_override_dir = workspace_dir / ".bugforge_evosuite_runtime"
    ensure_dir(runtime_override_dir)
    shutil.copy2(_usable_evosuite_runtime_jar(defects4j_root), runtime_override_dir / "evosuite-rt.jar")
    coverage_payload, coverage_meta = run_jacoco_generated_suite_coverage(
        workspace_dir=workspace_dir,
        tests_src_dir=staged_tests_src_dir,
        include_pattern=str(suite_copy.get("selector_hint") or "*_ESTest.java"),
        defects4j_root=defects4j_root,
        target_handle=target_handle,
        output_dir=output_dir,
        runtime_override_dir=runtime_override_dir,
    )
    if coverage_payload is None:
        coverage_payload = normalize_coverage_snapshot(None)
    coverage_payload["measurement_mode"] = "external_suite_jacoco"
    coverage_payload["workspace_dir"] = str(workspace_dir)
    coverage_payload["selector_candidates"] = selector_candidates
    coverage_payload["suite_copy"] = suite_copy
    coverage_payload["evosuite_metrics_adapter"] = evosuite_metrics_adapter
    coverage_payload["testgen_runtime_dir"] = str(runtime_override_dir)
    coverage_payload.update(dict(coverage_meta or {}))
    evosuite_mutation_adapter = _adapt_evosuite_suite_for_major_mutation(staged_tests_src_dir)
    coverage_payload["evosuite_mutation_adapter"] = evosuite_mutation_adapter
    stable_filter = _filter_unstable_external_tests_for_major(
        workspace_dir=workspace_dir,
        tests_src_dir=staged_tests_src_dir,
        include_pattern=str(suite_copy.get("selector_hint") or "*_ESTest.java"),
        defects4j_root=defects4j_root,
        runtime_override_dir=runtime_override_dir,
    )
    coverage_payload["stable_test_filter"] = stable_filter
    stable_filter_path = output_dir / "stable_test_filter.json"
    write_json(stable_filter_path, stable_filter)
    coverage_payload["stable_test_filter_path"] = str(stable_filter_path)
    # External generator suites, especially EvoSuite, are evaluated as a batch.
    # Passing only test.entry.class without test.entry.method makes the Defects4J
    # Major target treat "${test.entry.method}" as a literal invalid method name.
    mutation_selector = ""
    return coverage_payload, str(workspace_dir), mutation_selector


def split_coverage_payload(payload: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any], str]:
    coverage_status = str(payload.get("status", "") or "")
    line_total = int(payload.get("target_method_executable_line_total") or payload.get("target_method_line_total") or 0)
    line_covered = int(payload.get("target_method_executable_line_covered") or payload.get("target_method_line_covered") or 0)
    line_coverage = float(payload.get("target_method_executable_line_coverage") or payload.get("target_method_line_coverage") or 0.0)
    branch_total = int(payload.get("target_method_branch_site_total") or payload.get("target_method_branch_total") or 0)
    branch_covered = int(payload.get("target_method_branch_site_covered") or payload.get("target_method_branch_covered") or 0)
    branch_coverage = float(payload.get("target_method_branch_site_coverage") or payload.get("target_method_branch_coverage") or 0.0)
    primary = {
        "target_method_executable_line_total": line_total,
        "target_method_executable_line_covered": line_covered,
        "target_method_executable_line_coverage": line_coverage,
        "target_method_branch_site_total": branch_total,
        "target_method_branch_site_covered": branch_covered,
        "target_method_branch_site_coverage": branch_coverage,
    }
    debug = dict(payload or {})
    return primary, debug, coverage_status


def normalize_mutation_result(result: Any) -> tuple[dict[str, Any], dict[str, Any], str]:
    if result is None:
        primary = {
            "target_method_mutants_generated": 0,
            "target_method_mutants_covered": 0,
            "target_method_mutants_killed": 0,
            "target_method_mutants_live": 0,
            "target_method_mutation_score": 0.0,
            "target_method_mutation_score_generated": 0.0,
            "target_method_mutation_score_covered": 0.0,
        }
        debug = {
            "status": "missing",
            "target_method_mutants_generated": 0,
            "target_method_mutants_killed": 0,
            "target_method_mutants_live": 0,
            "target_method_mutants_retained": 0,
            "target_method_mutants_covered": 0,
            "target_method_mutation_score_generated": 0.0,
            "target_method_mutation_score_covered": 0.0,
            "raw_mutation_result": {},
            "scope_diagnostics": {},
        }
        return primary, debug, "missing"
    normalized_status = str(result.status or "passed")
    if normalized_status != "passed" and normalized_status not in {"timeout"} and (
        int(result.mutants_generated or 0) > 0
        or int(result.mutants_covered or 0) > 0
        or str(result.summary_csv_path or "").strip()
        or str(result.kill_csv_path or "").strip()
    ):
        normalized_status = "measured_with_gate_warning"
    scope_diagnostics = dict(getattr(result, "scope_diagnostics", {}) or {})
    matched_in_scope = scope_diagnostics.get("matched_mutants_in_scope")
    scope_target = dict(scope_diagnostics.get("target_scope") or {})
    if scope_target and matched_in_scope is not None and int(matched_in_scope or 0) <= 0:
        normalized_status = "failed"
    primary = {
        "target_method_mutants_generated": int(result.mutants_generated or 0),
        "target_method_mutants_covered": int(result.mutants_covered or 0),
        "target_method_mutants_killed": int(result.mutants_killed or 0),
        "target_method_mutants_live": int(result.mutants_live or 0),
        "target_method_mutation_score": round(float(result.mutation_score_generated or 0.0), 4),
        "target_method_mutation_score_generated": round(float(result.mutation_score_generated or 0.0), 4),
        "target_method_mutation_score_covered": round(float(result.mutation_score_covered or 0.0), 4),
    }
    debug = {
        "status": normalized_status,
        "workspace_dir": str(result.workspace_dir or ""),
        "summary_csv_path": str(result.summary_csv_path or ""),
        "kill_csv_path": str(result.kill_csv_path or ""),
        "mutants_log_path": str(result.mutants_log_path or ""),
        "target_method_mutants_generated": int(result.mutants_generated or 0),
        "target_method_mutants_killed": int(result.mutants_killed or 0),
        "target_method_mutants_live": int(result.mutants_live or 0),
        "target_method_mutants_retained": int(result.mutants_retained or 0),
        "target_method_mutants_covered": int(result.mutants_covered or 0),
        "target_method_mutation_score_generated": round(float(result.mutation_score_generated or 0.0), 4),
        "target_method_mutation_score_covered": round(float(result.mutation_score_covered or 0.0), 4),
        "target_method_mutation_scope_target": dict(scope_diagnostics.get("target_scope") or {}),
        "target_method_mutation_scope_match_mode_breakdown": dict(scope_diagnostics.get("match_mode_breakdown") or {}),
        "target_method_mutation_scope_reject_breakdown": dict(scope_diagnostics.get("reject_breakdown") or {}),
        "target_method_mutation_scope_sample_matched_entries": list(scope_diagnostics.get("sample_matched_entries") or []),
        "target_method_mutation_scope_sample_rejected_entries": list(scope_diagnostics.get("sample_rejected_entries") or []),
        "target_method_mutation_scope_totals": {
            "total_mutants_in_log": int(scope_diagnostics.get("total_mutants_in_log") or 0),
            "matched_mutants_in_scope": int(scope_diagnostics.get("matched_mutants_in_scope") or 0),
        },
        "raw_mutation_result": result.to_dict(),
        "scope_diagnostics": scope_diagnostics,
    }
    if scope_target and matched_in_scope is not None and int(matched_in_scope or 0) <= 0:
        debug["measurement_invalid_reason"] = "no_mutants_in_target_method_scope"
    return primary, debug, normalized_status


def build_method_level_metrics_payloads(
    *,
    instance_id: str,
    method: str,
    method_target_id: str,
    target_handle: dict[str, Any],
    measurement_input: dict[str, Any],
    coverage_payload: dict[str, Any],
    mutation_result: Any,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    coverage_primary, coverage_debug_payload, coverage_status = split_coverage_payload(coverage_payload)
    mutation_primary, mutation_debug_payload, mutation_status = normalize_mutation_result(mutation_result)

    coverage_ok = coverage_status in {"measured", "passed"}
    mutation_ok = mutation_status in {"passed", "measured_with_gate_warning"}
    if coverage_ok and mutation_ok:
        overall_status = "passed"
    elif coverage_ok or mutation_ok:
        overall_status = "partial_failed"
    else:
        overall_status = "failed"

    generated_at = now_iso()
    payload = {
        "schema_version": "bugforge.target_metrics.v2",
        "generated_at": generated_at,
        "instance_id": instance_id,
        "method": method,
        "method_target_id": method_target_id,
        "status": overall_status,
        **coverage_primary,
        **mutation_primary,
    }
    coverage_debug = {
        "schema_version": "bugforge.target_metrics.coverage_debug.v1",
        "generated_at": generated_at,
        "instance_id": instance_id,
        "method": method,
        "method_target_id": method_target_id,
        "status": coverage_status,
        "measurement_input": measurement_input,
        **coverage_debug_payload,
    }
    mutation_debug = {
        "schema_version": "bugforge.target_metrics.mutation_debug.v1",
        "generated_at": generated_at,
        "instance_id": instance_id,
        "method": method,
        "method_target_id": method_target_id,
        "status": mutation_status,
        "measurement_input": measurement_input,
        **mutation_debug_payload,
    }
    target_metrics_debug = {
        "schema_version": "bugforge.target_metrics.debug.v1",
        "generated_at": generated_at,
        "instance_id": instance_id,
        "method": method,
        "method_target_id": method_target_id,
        "status": overall_status,
        "coverage_status": coverage_status,
        "mutation_status": mutation_status,
        "target_handle": dict(target_handle or {}),
        "measurement_input": measurement_input,
        "coverage_summary": coverage_primary,
        "mutation_summary": mutation_primary,
    }
    return payload, coverage_debug, mutation_debug, target_metrics_debug


def collect_method_level_metrics(
    *,
    instance_id: str,
    method: str,
    method_target_id: str,
    target_handle: dict[str, Any],
    fixed_workspace_dir: str | Path,
    defects4j_root: str | Path,
    output_dir: Path,
    final_test_suite_path: str | Path = "",
    generated_suite_dir: str | Path = "",
    config_path: str | None = None,
    top_k_live: int = 8,
    workspace_root: str | Path | None = None,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    final_suite = str(final_test_suite_path or "").strip()
    external_suite_dir = str(generated_suite_dir or "").strip()
    measurement_input = {
        "final_test_suite_path": final_suite,
        "generated_suite_dir": external_suite_dir,
        "fixed_workspace_dir": str(fixed_workspace_dir),
        "temporary_workspace_root": str(workspace_root or ""),
    }
    if final_suite:
        coverage_payload, mutation_workspace_dir, mutation_selector = collect_internal_suite_coverage(
            fixed_workspace_dir=fixed_workspace_dir,
            defects4j_root=defects4j_root,
            final_test_suite_path=final_suite,
            target_handle=target_handle,
            output_dir=output_dir,
            workspace_root=workspace_root,
        )
    elif external_suite_dir:
        coverage_payload, mutation_workspace_dir, mutation_selector = collect_external_suite_coverage(
            fixed_workspace_dir=fixed_workspace_dir,
            generated_suite_dir=external_suite_dir,
            defects4j_root=defects4j_root,
            target_handle=target_handle,
            output_dir=output_dir,
            workspace_root=workspace_root,
        )
    else:
        raise RuntimeError("target_metrics_input_missing: require final_test_suite_path or generated_suite_dir")

    try:
        mutation_result = run_mutation_analysis(
            workspace_dir=mutation_workspace_dir,
            test_selector=mutation_selector,
            selector_candidates=list(coverage_payload.get("selector_candidates") or []),
            config_path=config_path,
            top_k_live=top_k_live,
            target_handle=TargetHandle.from_payload(dict(target_handle or {})),
            generated_test_dir=str(coverage_payload.get("tests_src_dir") or ""),
            generated_test_include=str(coverage_payload.get("include_pattern") or ""),
            testgen_runtime_dir=str(coverage_payload.get("testgen_runtime_dir") or ""),
        )
    except Exception as exc:
        mutation_result = None
        coverage_payload = dict(coverage_payload or {})
        coverage_payload["mutation_collection_error"] = {
            "error_type": exc.__class__.__name__,
            "error_message": str(exc),
            "workspace_dir": str(mutation_workspace_dir),
        }
    return build_method_level_metrics_payloads(
        instance_id=instance_id,
        method=method,
        method_target_id=method_target_id,
        target_handle=target_handle,
        measurement_input=measurement_input,
        coverage_payload=coverage_payload,
        mutation_result=mutation_result,
    )

from __future__ import annotations

import json
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

from skill_library_v2.common import write_json

from agent.injector.executor.compile_gate import (
    build_defects4j_command,
    build_gate_env,
    resolve_defects4j_root,
    run_gate,
)
from .baseline_runner import _copy_workspace_seed, _selectors_for_source, _write_candidate
from .types import CoverageSnapshot, TesterCase


_SKIP_PREFIXES = ("@", "//", "/*", "*")
_BRANCH_TOKENS = (
    "if ",
    "if(",
    "else if",
    "switch ",
    "switch(",
    "case ",
    "catch ",
    "while ",
    "while(",
    "for ",
    "for(",
)


def _is_executable_candidate(line: str) -> bool:
    stripped = str(line or "").strip()
    if not stripped:
        return False
    if stripped in {"{", "}", ";"}:
        return False
    if stripped.startswith(_SKIP_PREFIXES):
        return False
    return True


def _branch_hint_for_line(line: str) -> str:
    stripped = str(line or "").strip()
    lowered = stripped.lower()
    for token in _BRANCH_TOKENS:
        if lowered.startswith(token):
            return token.strip()
    if "?" in stripped and ":" in stripped:
        return "ternary"
    if "&&" in stripped or "||" in stripped:
        return "boolean_guard"
    return ""


def _target_lines_and_branches(tester_case: TesterCase) -> tuple[list[int], list[dict[str, object]]]:
    target = tester_case.target_handle
    source = str(target.method_source or "")
    start_line = max(int(target.start_line or 0), 1)
    raw_lines = source.splitlines()

    executable_line_candidates: list[int] = []
    branch_sites: list[dict[str, object]] = []
    for offset, line in enumerate(raw_lines):
        absolute_line = start_line + offset
        if _is_executable_candidate(line):
            executable_line_candidates.append(absolute_line)
        branch_hint = _branch_hint_for_line(line)
        if branch_hint:
            branch_sites.append(
                {
                    "line": absolute_line,
                    "hint": branch_hint,
                    "text": str(line).strip()[:300],
                }
            )
    return executable_line_candidates, branch_sites


def _relative_test_path_for_snapshot(tester_case: TesterCase) -> str:
    class_name = str(tester_case.target_handle.class_name or "")
    package_name, _, simple_name = class_name.rpartition(".")
    package_path = package_name.replace(".", "/") if package_name else ""
    test_class_name = "BugForge" + (simple_name or "Target") + "CoverUpProbeTest"
    if package_path:
        return "src/test/java/" + package_path + "/" + test_class_name + ".java"
    return "src/test/java/" + test_class_name + ".java"


def _minimal_probe_source(tester_case: TesterCase) -> str:
    class_name = str(tester_case.target_handle.class_name or "")
    package_name, _, simple_name = class_name.rpartition(".")
    test_class_name = "BugForge" + (simple_name or "Target") + "CoverUpProbeTest"
    package_decl = f"package {package_name};\n\n" if package_name else ""
    return (
        package_decl
        + "import org.junit.Test;\n\n"
        + f"public class {test_class_name} {{\n"
        + "    @Test\n"
        + "    public void testCoverUpProbe() throws Exception {\n"
        + "    }\n"
        + "}\n"
    )


def _normalize_file_path(path_text: str) -> str:
    return str(path_text or "").replace("\\", "/").lstrip("./")


def _path_suffixes(path_text: str) -> list[str]:
    normalized = _normalize_file_path(path_text).strip("/")
    if not normalized:
        return []
    parts = [part for part in normalized.split("/") if part]
    suffixes: list[str] = []
    for index in range(len(parts)):
        suffix = "/".join(parts[index:])
        if suffix:
            suffixes.append(suffix)
    return suffixes


def _coverage_filename_matches(target_file_path: str, class_filename: str) -> bool:
    target_normalized = _normalize_file_path(target_file_path).strip("/")
    class_normalized = _normalize_file_path(class_filename).strip("/")
    if not target_normalized or not class_normalized:
        return False
    if target_normalized == class_normalized:
        return True
    target_suffixes = set(_path_suffixes(target_normalized))
    class_suffixes = set(_path_suffixes(class_normalized))
    if class_normalized in target_suffixes or target_normalized in class_suffixes:
        return True
    return bool(target_suffixes & class_suffixes)


def _candidate_xml_paths(workspace_dir: Path) -> list[Path]:
    candidates = [
        workspace_dir / "coverage.xml",
        workspace_dir / "target" / "site" / "cobertura" / "coverage.xml",
        workspace_dir / "build" / "reports" / "cobertura" / "coverage.xml",
    ]
    return [path for path in candidates if path.exists()]


def _relative_test_path_from_selector(workspace_dir: Path, selector: str) -> str:
    class_selector = str(selector or "").split("::", 1)[0].strip()
    if class_selector:
        package_name, _, simple_name = class_selector.rpartition(".")
        package_path = package_name.replace(".", "/") if package_name else ""
        exact_candidates = []
        if package_path:
            exact_candidates.extend(
                [
                    workspace_dir / "src" / "test" / "java" / package_path / f"{simple_name}.java",
                    workspace_dir / "src" / "test" / package_path / f"{simple_name}.java",
                ]
            )
        else:
            exact_candidates.extend(
                [
                    workspace_dir / "src" / "test" / "java" / f"{simple_name}.java",
                    workspace_dir / "src" / "test" / f"{simple_name}.java",
                ]
            )
        for candidate in exact_candidates:
            if candidate.exists():
                return str(candidate.relative_to(workspace_dir)).replace("\\", "/")
        if simple_name:
            for candidate in workspace_dir.rglob(f"{simple_name}.java"):
                normalized = str(candidate).replace("\\", "/")
                if "/src/test/" in normalized:
                    return str(candidate.relative_to(workspace_dir)).replace("\\", "/")
    return ""


def _snapshot_from_jacoco_payload(
    *,
    tester_case: TesterCase,
    payload: dict[str, Any],
    metadata: dict[str, Any],
    executable_line_candidates: list[int],
    branch_sites: list[dict[str, object]],
    source: str,
    notes: list[str] | None = None,
) -> CoverageSnapshot:
    target = tester_case.target_handle
    raw_lines = str(target.method_source or "").splitlines()
    covered_line_set = {
        int(line)
        for line in list(payload.get("covered_line_numbers") or [])
        if int(line) > 0
    }
    covered_branch_lines = {
        int(line)
        for line in list(payload.get("covered_branch_line_numbers") or [])
        if int(line) > 0
    }
    payload_status = str(payload.get("status") or "missing")
    snapshot_status = "measured" if payload_status == "measured" else payload_status
    return CoverageSnapshot(
        status=snapshot_status,
        source=source,
        file_path=str(target.file_path or ""),
        class_name=str(target.class_name or ""),
        method_signature=str(target.method_signature or ""),
        start_line=max(int(target.start_line or 0), 1),
        end_line=max(int(target.end_line or 0), max(int(target.start_line or 0), 1) + max(len(raw_lines) - 1, 0)),
        total_method_lines=len(raw_lines),
        executable_line_candidates=list(executable_line_candidates),
        covered_lines=sorted(line for line in covered_line_set if line in set(executable_line_candidates)),
        uncovered_lines=[line for line in executable_line_candidates if line not in covered_line_set],
        branch_sites=list(branch_sites),
        uncovered_branches=[
            entry
            for entry in branch_sites
            if int(entry.get("line") or 0) not in covered_branch_lines
        ],
        metadata={
            **metadata,
            "jacoco_payload_status": payload_status,
            "line_details": list(payload.get("line_details") or []),
            "matched_method_name": str(payload.get("matched_method_name") or ""),
            "matched_method_desc": str(payload.get("matched_method_desc") or ""),
            "matched_method_signature": str(payload.get("matched_method_signature") or ""),
            "matched_method_first_line": int(payload.get("matched_method_first_line") or 0),
            "matched_method_last_line": int(payload.get("matched_method_last_line") or 0),
            "match_score": int(payload.get("match_score") or 0),
            "class_method_candidates": list(payload.get("class_method_candidates") or []),
        },
        notes=list(notes or []),
    )


def _measure_snapshot_with_jacoco(
    *,
    tester_case: TesterCase,
    workspace_dir: Path,
    relative_test_path: str,
    selector: str,
    executable_line_candidates: list[int],
    branch_sites: list[dict[str, object]],
    defects4j_root: str | Path | None = None,
    output_dir: Path | None = None,
) -> tuple[CoverageSnapshot | None, dict[str, Any]]:
    from support.java_build import _usable_evosuite_runtime_jar
    from support.jacoco_method_coverage import run_jacoco_generated_suite_coverage, stage_internal_suite_source

    workspace_dir = Path(workspace_dir).expanduser().resolve()
    defects4j_root = (
        Path(defects4j_root).expanduser().resolve()
        if defects4j_root
        else resolve_defects4j_root({})
    )
    candidate_test_path = workspace_dir / relative_test_path
    if not candidate_test_path.exists():
        return None, {
            "measurement_backend": "jacoco_method_probe",
            "selector": selector,
            "missing_test_path": str(candidate_test_path),
        }
    source_text = candidate_test_path.read_text(encoding="utf-8")
    staging = stage_internal_suite_source(
        workspace_dir=workspace_dir,
        defects4j_root=defects4j_root,
        source_text=source_text,
        fallback_class_name=str(tester_case.target_handle.class_name or ""),
    )
    measurement_dir = Path(output_dir).expanduser().resolve() if output_dir else (workspace_dir / ".bugforge_coverup_jacoco").resolve()
    measurement_dir.mkdir(parents=True, exist_ok=True)
    runtime_override_dir = (workspace_dir / ".bugforge_coverup_testgen_runtime").resolve()
    runtime_override_dir.mkdir(parents=True, exist_ok=True)
    runtime_override_setup_error = ""
    try:
        shutil.copy2(_usable_evosuite_runtime_jar(defects4j_root), runtime_override_dir / "evosuite-rt.jar")
    except Exception as exc:
        runtime_override_setup_error = f"{exc.__class__.__name__}: {exc}"
    payload, metadata = run_jacoco_generated_suite_coverage(
        workspace_dir=workspace_dir,
        tests_src_dir=str(staging.get("tests_src_dir") or ""),
        include_pattern=str(staging.get("include_pattern") or ""),
        defects4j_root=defects4j_root,
        target_handle=tester_case.target_handle.to_dict(),
        output_dir=measurement_dir,
        runtime_override_dir=runtime_override_dir if not runtime_override_setup_error else None,
    )
    measurement_metadata: dict[str, Any] = {
        "measurement_backend": "jacoco_method_probe",
        "selector": selector,
        "relative_test_path": relative_test_path,
        "staged_test_path": str(staging.get("staged_test_path") or ""),
        "include_pattern": str(staging.get("include_pattern") or ""),
        "runtime_override_dir": str(runtime_override_dir),
        "runtime_override_setup_error": runtime_override_setup_error,
        **dict(metadata or {}),
    }
    if payload is None:
        return None, measurement_metadata
    snapshot = _snapshot_from_jacoco_payload(
        tester_case=tester_case,
        payload=payload,
        metadata=measurement_metadata,
        executable_line_candidates=executable_line_candidates,
        branch_sites=branch_sites,
        source="jacoco_method_probe",
        notes=[
            "Coverage snapshot measured from JaCoCo method-level probe in an existing workspace.",
        ],
    )
    return snapshot, measurement_metadata


def _measure_snapshot_in_workspace(
    *,
    tester_case: TesterCase,
    workspace_dir: Path,
    selector: str,
    target_file_path: str,
    executable_line_candidates: list[int],
    branch_sites: list[dict[str, object]],
    defects4j_root: str | Path | None = None,
) -> tuple[CoverageSnapshot | None, dict[str, Any]]:
    relative_test_path = _relative_test_path_from_selector(Path(workspace_dir), selector)
    if not relative_test_path:
        return None, {
            "measurement_backend": "jacoco_method_probe",
            "selector": selector,
            "target_file_path": target_file_path,
            "missing_test_path_for_selector": True,
        }
    return _measure_snapshot_with_jacoco(
        tester_case=tester_case,
        workspace_dir=workspace_dir,
        relative_test_path=relative_test_path,
        selector=selector,
        executable_line_candidates=executable_line_candidates,
        branch_sites=branch_sites,
        defects4j_root=defects4j_root,
    )


def _parse_coverage_xml(
    xml_path: Path,
    *,
    target_file_path: str,
    target_lines: list[int],
    branch_sites: list[dict[str, object]],
) -> tuple[list[int], list[dict[str, Any]], dict[str, Any]]:
    target_file_normalized = _normalize_file_path(target_file_path)
    tree = ET.parse(xml_path)
    root = tree.getroot()
    line_nodes: list[ET.Element] = []
    matched_class_filenames: list[str] = []

    for class_elem in root.findall(".//class"):
        class_filename = _normalize_file_path(class_elem.attrib.get("filename", ""))
        if class_filename and _coverage_filename_matches(target_file_normalized, class_filename):
            matched_class_filenames.append(class_filename)
            line_nodes.extend(class_elem.findall("./lines/line"))

    target_line_set = set(int(value) for value in target_lines)
    branch_hint_by_line = {
        int(entry.get("line") or 0): str(entry.get("hint") or "")
        for entry in branch_sites
    }

    covered_lines: list[int] = []
    covered_branches: list[dict[str, Any]] = []
    xml_line_count = 0
    for line_elem in line_nodes:
        try:
            line_no = int(line_elem.attrib.get("number", "0") or 0)
        except Exception:
            continue
        if line_no not in target_line_set:
            continue
        xml_line_count += 1
        hits = int(float(line_elem.attrib.get("hits", "0") or 0))
        if hits > 0 and line_no not in covered_lines:
            covered_lines.append(line_no)
        if str(line_elem.attrib.get("branch", "false")).lower() == "true":
            condition_coverage = str(line_elem.attrib.get("condition-coverage", "") or "")
            branch_covered = False
            branch_total = 0
            if "%" in condition_coverage and "(" in condition_coverage and "/" in condition_coverage:
                try:
                    inside = condition_coverage.split("(", 1)[1].split(")", 1)[0]
                    covered_raw, total_raw = inside.split("/", 1)
                    branch_covered = int(covered_raw) > 0
                    branch_total = int(total_raw)
                except Exception:
                    branch_covered = hits > 0
            else:
                branch_covered = hits > 0
            if branch_covered:
                covered_branches.append(
                    {
                        "line": line_no,
                        "hint": branch_hint_by_line.get(line_no, ""),
                        "condition_coverage": condition_coverage,
                        "branch_total": branch_total,
                    }
                )

    metadata = {
        "xml_path": str(xml_path),
        "matched_target_file": target_file_normalized,
        "matched_class_filenames": matched_class_filenames,
        "target_file_matched": bool(line_nodes),
        "coverage_unresolved": not bool(line_nodes),
        "xml_line_count_in_target": xml_line_count,
    }
    return sorted(set(covered_lines)), covered_branches, metadata


def _write_static_seed_snapshot(
    tester_case: TesterCase,
    *,
    output_dir: str | Path,
    notes: list[str] | None = None,
    metadata: dict[str, Any] | None = None,
) -> tuple[CoverageSnapshot, Path]:
    target = tester_case.target_handle
    raw_lines = str(target.method_source or "").splitlines()
    executable_line_candidates, branch_sites = _target_lines_and_branches(tester_case)
    snapshot = CoverageSnapshot(
        status="seeded",
        source="static_target_seed",
        file_path=str(target.file_path or ""),
        class_name=str(target.class_name or ""),
        method_signature=str(target.method_signature or ""),
        start_line=max(int(target.start_line or 0), 1),
        end_line=max(int(target.end_line or 0), max(int(target.start_line or 0), 1) + max(len(raw_lines) - 1, 0)),
        total_method_lines=len(raw_lines),
        executable_line_candidates=executable_line_candidates,
        covered_lines=[],
        uncovered_lines=list(executable_line_candidates),
        branch_sites=branch_sites,
        uncovered_branches=list(branch_sites),
        metadata=dict(metadata or {}),
        notes=list(notes or []),
    )
    output_path = Path(output_dir) / "initial_coverage.json"
    write_json(output_path, snapshot.to_dict())
    return snapshot, output_path


def build_initial_coverage_snapshot(
    tester_case: TesterCase,
    *,
    output_dir: str | Path,
    workspace_dir: str | Path | None = None,
    config_path: str | None = None,
) -> tuple[CoverageSnapshot, Path]:
    output_path_root = Path(output_dir).expanduser().resolve()
    output_path_root.mkdir(parents=True, exist_ok=True)

    executable_line_candidates, branch_sites = _target_lines_and_branches(tester_case)

    if not tester_case.fixed_workspace_dir:
        return _write_static_seed_snapshot(
            tester_case,
            output_dir=output_path_root,
            notes=[
                "dynamic_coverage_unavailable:no_fixed_workspace_dir",
                "Fell back to static target-method coverage seed.",
            ],
            metadata={"fallback_reason": "no_fixed_workspace_dir"},
        )

    probe_dir = (
        Path(workspace_dir).expanduser().resolve()
        if workspace_dir else (output_path_root / "probe_workspace").resolve()
    )
    try:
        _copy_workspace_seed(tester_case.fixed_workspace_dir, probe_dir)
    except Exception as exc:
        return _write_static_seed_snapshot(
            tester_case,
            output_dir=output_path_root,
            notes=[
                f"dynamic_coverage_workspace_copy_failed:{exc.__class__.__name__}",
                "Fell back to static target-method coverage seed.",
            ],
            metadata={"fallback_reason": f"workspace_copy_failed:{exc.__class__.__name__}"},
        )

    test_source = _minimal_probe_source(tester_case)
    relative_test_path = _relative_test_path_for_snapshot(tester_case)
    _write_candidate(probe_dir, relative_test_path, test_source)
    selectors = _selectors_for_source(test_source, "")
    selector = str(selectors[0] if selectors else "").strip()

    snapshot, metadata = _measure_snapshot_with_jacoco(
        tester_case=tester_case,
        workspace_dir=probe_dir,
        relative_test_path=relative_test_path,
        selector=selector,
        executable_line_candidates=executable_line_candidates,
        branch_sites=branch_sites,
        output_dir=output_path_root / "probe_jacoco",
    )
    if snapshot is None:
        return _write_static_seed_snapshot(
            tester_case,
            output_dir=output_path_root,
            notes=[
                "dynamic_coverage_jacoco_failed",
                "Fell back to static target-method coverage seed.",
            ],
            metadata={
                "fallback_reason": "jacoco_measurement_failed",
                **dict(metadata or {}),
            },
        )

    snapshot.metadata = {
        **dict(snapshot.metadata or {}),
        "selector": selector,
    }
    snapshot.notes = list(snapshot.notes or []) + [
        "The probe test file is intentionally minimal and mainly used to ensure the generated class is compiled and selected.",
    ]
    output_path = output_path_root / "initial_coverage.json"
    write_json(output_path, snapshot.to_dict())
    return snapshot, output_path


def measure_candidate_coverage_snapshot(
    tester_case: TesterCase,
    *,
    workspace_dir: str | Path,
    selector: str,
    output_dir: str | Path,
    defects4j_root: str | Path | None = None,
) -> tuple[CoverageSnapshot | None, Path, dict[str, Any]]:
    output_path_root = Path(output_dir).expanduser().resolve()
    output_path_root.mkdir(parents=True, exist_ok=True)
    executable_line_candidates, branch_sites = _target_lines_and_branches(tester_case)
    snapshot, metadata = _measure_snapshot_in_workspace(
        tester_case=tester_case,
        workspace_dir=Path(workspace_dir).expanduser().resolve(),
        selector=str(selector or "").strip(),
        target_file_path=str(tester_case.target_handle.file_path or ""),
        executable_line_candidates=executable_line_candidates,
        branch_sites=branch_sites,
        defects4j_root=defects4j_root,
    )
    snapshot_path = output_path_root / "coverage_snapshot.json"
    if snapshot is None:
        write_json(snapshot_path, {"status": "missing", "metadata": metadata})
        return None, snapshot_path, metadata
    write_json(snapshot_path, snapshot.to_dict())
    return snapshot, snapshot_path, metadata

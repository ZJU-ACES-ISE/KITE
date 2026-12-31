from __future__ import annotations
import os

import copy
import csv
import json
import re
import shutil
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any
from uuid import uuid4

from agent.common import load_agent_config
from agent.injector.executor.compile_gate import build_gate_env, run_gate
from agent.injector.executor.types import GateResult
from agent.injector.types import TargetHandle
from support.method_level_mutation_scope import build_target_scope, classify_mutant_scope

from .types import MutationAnalysisResult, MutationLiveMutantSummary, MutationMutantEntrySummary


_MUTANT_LOG_RE = re.compile(r'^(?P<line>\d+):(?P<operator>[A-Z0-9_]+):(?P<raw>.*)$')
_MUTANT_DETAIL_RE = re.compile(
    r'^(?P<mutated_statement>.*?):(?P<owner>[A-Za-z0-9_.$]+@[A-Za-z0-9_$<>]+\(.*?\)):(?P<source_line>\d+):(?P<offset>\d+):(?P<detail>.*)$'
)
_KILLING_STATUSES = ("FAIL", "EXC", "TIME")
_MUTATION_DEFINITION_ARTIFACTS = ('.classes_mutated', 'mutants.log')
_MUTATION_SCRATCH_ARTIFACTS = ('.classes.tmp',)
_MUTATION_RUN_ARTIFACTS = ('kill.csv', 'summary.csv', 'testMap.csv', 'covMap.csv', 'preprocessing.ser')


def _normalize_mutation_reuse_mode(mode: str | None) -> str:
    normalized = str(mode or 'fresh').strip().lower()
    if normalized not in {'fresh', 'reuse_mutants'}:
        return 'fresh'
    return normalized


def _remove_mutation_artifacts(workspace: Path, artifact_names: tuple[str, ...]) -> None:
    for artifact_name in artifact_names:
        artifact_path = workspace / artifact_name
        if artifact_path.is_dir():
            shutil.rmtree(artifact_path, ignore_errors=True)
        elif artifact_path.exists():
            artifact_path.unlink()


def _has_reusable_mutant_artifacts(workspace: Path) -> bool:
    return (workspace / 'mutants.log').exists() and (workspace / '.classes_mutated').exists()


def _major_ant_bin(defects4j_root: str | Path) -> Path:
    return Path(defects4j_root) / "major" / "bin" / "ant"


def _d4j_build_file(defects4j_root: str | Path) -> Path:
    return Path(defects4j_root) / "framework" / "projects" / "defects4j.build.xml"


def _d4j_projects_dir(defects4j_root: str | Path) -> Path:
    return Path(defects4j_root) / "framework" / "projects"


def _resolve_target_scope_binary_aliases(
    *,
    workspace: Path,
    target_scope: dict[str, Any] | None,
    target_handle: TargetHandle | None,
    defects4j_root: Path,
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """Resolve source-level targets to JVM binary names when needed.

    Major's mutation log records nested classes with a dollar separator.
    The context index may instead name only the innermost class. Use the
    verified source compilation unit for MML generation and the resolved JVM
    owner for exact method matching after mutation generation.
    """
    if not target_scope or target_handle is None:
        return target_scope, {"status": "not_applicable"}
    class_name = str(target_scope.get("class_name") or "").strip()
    if not class_name:
        return target_scope, {"status": "missing_source_class"}
    try:
        # Delayed import avoids the existing java_build -> mutation_runner
        # import cycle during module initialization.
        from support.java_build import (
            _clean_classpath,
            _export_property,
            _resolve_evosuite_target_symbols,
        )

        raw_classpath = _export_property(
            defects4j_root=defects4j_root,
            checkout_dir=workspace,
            prop="cp.compile",
        )
        compile_classpath = _clean_classpath(raw_classpath) or str(raw_classpath or "")
        resolution = _resolve_evosuite_target_symbols(
            checkout_dir=workspace,
            compile_classpath=compile_classpath,
            target_handle=target_handle.to_dict(),
        )
    except Exception as exc:
        return target_scope, {
            "status": "resolution_failed",
            "error_type": exc.__class__.__name__,
            "error": str(exc),
        }

    resolved = str(resolution.get("resolved_class_name") or "").strip()
    selected = dict(resolution.get("selected_match") or {})
    if not selected or not resolved or resolved == class_name:
        return target_scope, {
            "status": "resolved_without_alias",
            "resolved_class_name": resolved or class_name,
            "selected_match": selected,
            "inspected_classes": list(resolution.get("inspected_classes") or []),
        }

    updated_scope = dict(target_scope)
    aliases = [
        str(item or "").strip()
        for item in list(updated_scope.get("class_name_aliases") or [])
        if str(item or "").strip()
    ]
    if resolved not in aliases:
        aliases.append(resolved)
    updated_scope["class_name_aliases"] = aliases
    updated_scope["resolved_binary_class_name"] = resolved
    # MML scopes a source compilation unit. A synthetic package + inner-class
    # name instruments nothing even though the mutate command exits normally.
    updated_scope["generation_class_name"] = str(
        resolution.get("top_level_binary_name") or resolved.split("$", 1)[0]
    )
    return updated_scope, {
        "status": "resolved_binary_alias",
        "source_class_name": class_name,
        "resolved_class_name": resolved,
        "selected_match": selected,
        "inspected_classes": list(resolution.get("inspected_classes") or []),
    }


def _prepare_mutation_generation_scope(
    workspace: Path,
    target_scope: dict[str, Any] | None,
    defects4j_root: Path,
    *,
    env: dict[str, str],
    timeout_seconds: int,
) -> tuple[dict[str, str], dict[str, Any]]:
    """Limit Major's compile-time mutation generation to the target class.

    Major instruments sources while javac compiles the whole project. Filtering
    mutants.log afterward cannot prevent unrelated large initializers from
    exceeding javac's method-size limit, so target-class MML must be active
    before the mutate target runs.
    """
    if not target_scope:
        return dict(env), {"generation_scope": "all_classes"}

    class_name = str(
        target_scope.get("generation_class_name") or target_scope.get("class_name") or ""
    ).strip()
    if not class_name:
        raise ValueError("mutation_generation_target_class_missing")

    config_path = workspace / ".defects4j.config"
    if not config_path.is_file():
        raise ValueError(f"mutation_generation_d4j_config_missing:{config_path}")
    config: dict[str, str] = {}
    for raw in config_path.read_text(encoding="utf-8", errors="replace").splitlines():
        key, sep, value = raw.partition("=")
        if sep:
            config[key.strip()] = value.strip()
    project = config.get("pid", "")
    version = config.get("vid", "")
    bug_match = re.match(r"^(\d+)", version)
    if not project or bug_match is None:
        raise ValueError(f"mutation_generation_d4j_config_invalid:{config_path}")

    scope_root = workspace / ".bugforge_mutation_scope"
    scope_root.mkdir(parents=True, exist_ok=True)
    classes_file = scope_root / "target_classes.txt"
    classes_file.write_text(f"{class_name}\n", encoding="utf-8")
    create_mml_cmd = [
        "perl",
        str(defects4j_root / "framework" / "util" / "create_mml.pl"),
        "-p", project,
        "-b", bug_match.group(1),
        "-c", str(classes_file),
        "-o", str(scope_root),
    ]
    create_mml_gate = run_gate(
        "mutation_generation_scope",
        create_mml_cmd,
        cwd=workspace,
        env=env,
        timeout_seconds=timeout_seconds,
    )
    mml_bin = scope_root / f"{bug_match.group(1)}.mml.bin"
    if str(create_mml_gate.status or "") != "passed" or not mml_bin.is_file():
        raise ValueError(
            "mutation_generation_scope_failed:"
            f"status={create_mml_gate.status}:returncode={create_mml_gate.returncode}:"
            f"mml_exists={mml_bin.is_file()}:"
            f"{str(create_mml_gate.stderr_excerpt or create_mml_gate.stdout_excerpt or '')[-1000:]}"
        )

    scoped_env = dict(env)
    scoped_env["MML"] = f"mml:{mml_bin}"
    return scoped_env, {
        "generation_scope": "target_class",
        "target_class": class_name,
        "source_target_class": str(target_scope.get("class_name") or ""),
        "resolved_binary_class_name": str(target_scope.get("resolved_binary_class_name") or ""),
        "classes_file": str(classes_file),
        "mml_source": str(scope_root / f"{bug_match.group(1)}.mml"),
        "mml_binary": str(mml_bin),
        "mml_create_command": create_mml_cmd,
        "mml_create_status": str(create_mml_gate.status or ""),
    }


def _safe_float(value: str | int | float | None) -> float:
    try:
        return float(value or 0.0)
    except Exception:
        return 0.0


def _safe_int(value: str | int | float | None) -> int:
    try:
        return int(float(value or 0))
    except Exception:
        return 0


def _resolve_major_exported_path(
    gate: GateResult,
    artifact_name: str,
    default_path: Path,
    *,
    log_paths: list[Path] | None = None,
) -> Path:
    if default_path.exists():
        return default_path
    stdout = str(getattr(gate, "stdout_excerpt", "") or "")
    stderr = str(getattr(gate, "stderr_excerpt", "") or "")
    parts = [stdout, stderr]
    for log_path in log_paths or []:
        if log_path.exists():
            parts.append(log_path.read_text(encoding='utf-8', errors='replace')[-20000:])
    text = "\n".join(parts)
    search_roots = [default_path.parent]
    gate_cwd = str(getattr(gate, "cwd", "") or "").strip()
    if gate_cwd:
        search_roots.append(Path(gate_cwd))
    patterns = [
        rf"Export .* to (?P<path>/[^\s]+/{re.escape(artifact_name)})",
        rf"Export .* to (?P<path>/[^\s]+{re.escape(artifact_name)})",
        rf"Export .* to (?P<path>{re.escape(artifact_name)})",
    ]
    for pattern in patterns:
        matches = list(re.finditer(pattern, text))
        if not matches:
            continue
        raw_path = str(matches[-1].group("path") or "").strip()
        candidate = Path(raw_path)
        candidate_paths = [candidate] if candidate.is_absolute() else [root / candidate for root in search_roots]
        for candidate_path in candidate_paths:
            if candidate_path.exists():
                return candidate_path
    return default_path


def _read_summary(summary_csv: Path) -> dict[str, Any]:
    if not summary_csv.exists():
        return {}
    rows = list(csv.reader(summary_csv.read_text(encoding='utf-8', errors='replace').splitlines()))
    if len(rows) < 2:
        return {}
    values = rows[1]
    if len(values) < 7:
        return {}
    return {
        'mutants_generated': _safe_int(values[0]),
        'mutants_retained': _safe_int(values[1]),
        'mutants_covered': _safe_int(values[2]),
        'mutants_killed': _safe_int(values[3]),
        'mutants_live': _safe_int(values[4]),
        'runtime_preproc_seconds': _safe_float(values[5]),
        'runtime_analysis_seconds': _safe_float(values[6]),
    }


def _read_kill_csv(kill_csv: Path) -> dict[str, str]:
    if not kill_csv.exists():
        return {}
    result: dict[str, str] = {}
    for raw in kill_csv.read_text(encoding='utf-8', errors='replace').splitlines():
        parts = [item.strip() for item in raw.split(',')]
        if len(parts) < 2:
            continue
        mut_id = parts[0]
        status = parts[1]
        if mut_id.isdigit():
            result[mut_id] = status
    return result


def _normalized_status(value: str | None) -> str:
    return str(value or "").strip().upper()


def _aggregate_kill_maps(kill_maps: list[dict[str, str]]) -> dict[str, str]:
    aggregated: dict[str, str] = {}
    mutant_ids: set[str] = set()
    for kill_map in kill_maps:
        mutant_ids.update(kill_map.keys())
    def _mutant_sort_key(item: str) -> tuple[int, int | str]:
        text = str(item or "")
        if text.isdigit():
            return (0, int(text))
        return (1, text)

    for mutant_id in sorted(mutant_ids, key=_mutant_sort_key):
        statuses = {_normalized_status(kill_map.get(mutant_id)) for kill_map in kill_maps if mutant_id in kill_map}
        effective = "UNCOV"
        for candidate in _KILLING_STATUSES:
            if candidate in statuses:
                effective = candidate
                break
        else:
            if "LIVE" in statuses:
                effective = "LIVE"
            elif "UNCOV" in statuses:
                effective = "UNCOV"
            elif statuses:
                effective = sorted(statuses)[0]
        aggregated[mutant_id] = effective
    return aggregated


def _counts_from_kill_map(kill_map: dict[str, str]) -> dict[str, int]:
    counts = {'UNCOV': 0, 'FAIL': 0, 'EXC': 0, 'TIME': 0, 'LIVE': 0}
    for status in kill_map.values():
        normalized = _normalized_status(status)
        if normalized in counts:
            counts[normalized] += 1
    return counts


def _entry_priority(status: str) -> int:
    normalized = _normalized_status(status)
    if normalized == 'UNCOV':
        return 0
    if normalized == 'LIVE':
        return 1
    if normalized == 'FAIL':
        return 2
    if normalized == 'EXC':
        return 3
    if normalized == 'TIME':
        return 4
    return 9



def _parse_mutant_entry(mut_id: str, raw: str, status: str) -> MutationMutantEntrySummary:
    line_no = 0
    operator = ''
    source_excerpt = raw[:300]
    match = _MUTANT_LOG_RE.match(raw)
    if match:
        operator = str(match.group('operator') or '')
        source_excerpt = str(match.group('raw') or '')[:300]
        detail_match = _MUTANT_DETAIL_RE.match(str(match.group('raw') or ''))
        if detail_match:
            line_no = _safe_int(detail_match.group('source_line'))
    return MutationMutantEntrySummary(
        mut_id=str(mut_id or ''),
        status=str(status or ''),
        line=line_no,
        operator=operator,
        source_excerpt=source_excerpt,
        raw_log=raw[:500],
    )



def _mutant_log_fingerprint(path: Path) -> tuple[int, ...] | None:
    try:
        stat = path.stat()
    except FileNotFoundError:
        return None
    return (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)


@dataclass(frozen=True)
class _MutantLogIndex:
    fingerprint: tuple[int, ...] | None
    target_scope: dict[str, Any] | None
    sample_budget: int
    mutant_ids: tuple[str, ...]
    entries: tuple[tuple[MutationMutantEntrySummary, str], ...]
    match_modes: dict[str, int]
    rejects: dict[str, int]
    rejected_samples: tuple[dict[str, Any], ...]
    invalid_entry: str | None = None


def _index_mutant_log(
    mutants_log: Path, target_scope: dict[str, Any] | None, top_k: int,
    cached: _MutantLogIndex | None = None,
) -> _MutantLogIndex:
    fingerprint = _mutant_log_fingerprint(mutants_log)
    budget = max(int(top_k), 0)
    if (cached is not None and cached.fingerprint == fingerprint
            and cached.target_scope == target_scope and cached.sample_budget >= budget):
        return cached
    mutant_ids: list[str] = []
    entries: list[tuple[MutationMutantEntrySummary, str]] = []
    match_modes: dict[str, int] = {}
    rejects: dict[str, int] = {}
    rejected_samples: list[dict[str, Any]] = []
    invalid_entry = None
    if fingerprint is not None:
        with mutants_log.open(encoding='utf-8', errors='replace') as source:
            for index, line in enumerate(source, start=1):
                raw = line.rstrip('\r\n')
                match = _MUTANT_LOG_RE.match(raw)
                mut_id = match.group('line') if match else str(index)
                if match is None and invalid_entry is None:
                    invalid_entry = raw[:120]
                mutant_ids.append(mut_id)
                scope_eval = classify_mutant_scope(raw, target_scope)
                if not scope_eval.get('matched'):
                    reason = str(scope_eval.get('reject_reason') or 'unmatched')
                    rejects[reason] = rejects.get(reason, 0) + 1
                    if len(rejected_samples) < budget:
                        rejected_samples.append({
                            'mut_id': mut_id, 'reject_reason': reason,
                            'meta': dict(scope_eval.get('meta') or {}), 'raw_log': raw[:500],
                        })
                    continue
                mode = str(scope_eval.get('match_mode') or 'matched')
                match_modes[mode] = match_modes.get(mode, 0) + 1
                entries.append((_parse_mutant_entry(mut_id, raw, ''), mode))
    return _MutantLogIndex(
        fingerprint=fingerprint, target_scope=copy.deepcopy(target_scope), sample_budget=budget,
        mutant_ids=tuple(mutant_ids), entries=tuple(entries), match_modes=match_modes,
        rejects=rejects, rejected_samples=tuple(rejected_samples), invalid_entry=invalid_entry,
    )


def _read_live_mutants(
    mutants_log: Path,
    kill_map: dict[str, str],
    *,
    top_k: int = 8,
    target_scope: dict[str, Any] | None = None,
    log_index: _MutantLogIndex | None = None,
) -> tuple[list[MutationLiveMutantSummary], list[MutationMutantEntrySummary], dict[str, int], dict[str, Any]]:
    if not mutants_log.exists():
        empty_counts = {'UNCOV': 0, 'FAIL': 0, 'EXC': 0, 'TIME': 0, 'LIVE': 0}
        return [], [], empty_counts, {
            'total_mutants_in_log': 0,
            'matched_mutants_in_scope': 0,
            'target_scope': dict(target_scope or {}),
            'match_mode_breakdown': {},
            'reject_breakdown': {},
            'sample_matched_entries': [],
            'sample_rejected_entries': [],
        }
    log_index = _index_mutant_log(mutants_log, target_scope, top_k, log_index)
    summaries: list[MutationLiveMutantSummary] = []
    all_entries: list[MutationMutantEntrySummary] = []
    counts = {'UNCOV': 0, 'FAIL': 0, 'EXC': 0, 'TIME': 0, 'LIVE': 0}
    sample_matched_entries: list[dict[str, Any]] = []
    for template, match_mode in log_index.entries:
        mut_id = template.mut_id
        status = str(kill_map.get(mut_id) or '').strip().upper()
        if status in counts:
            counts[status] += 1
        entry = replace(template, status=status)
        all_entries.append(entry)
        if len(sample_matched_entries) < max(int(top_k), 0):
            sample_matched_entries.append(
                {
                    'mut_id': entry.mut_id,
                    'status': entry.status,
                    'line': entry.line,
                    'operator': entry.operator,
                    'match_mode': match_mode,
                    'raw_log': entry.raw_log,
                }
            )
        if status != 'LIVE' or len(summaries) >= max(int(top_k), 0):
            continue
        summaries.append(
            MutationLiveMutantSummary(
                mut_id=entry.mut_id,
                status=entry.status,
                line=entry.line,
                operator=entry.operator,
                source_excerpt=entry.source_excerpt,
                raw_log=entry.raw_log,
            )
        )
    sampled_entries = sorted(
        all_entries,
        key=lambda item: (_entry_priority(item.status), int(item.mut_id) if str(item.mut_id).isdigit() else 10**9),
    )[: max(int(top_k), 0)]
    return summaries, sampled_entries, counts, {
        'total_mutants_in_log': len(log_index.mutant_ids),
        'matched_mutants_in_scope': len(all_entries),
        'target_scope': dict(target_scope or {}),
        'match_mode_breakdown': dict(log_index.match_modes),
        'reject_breakdown': dict(log_index.rejects),
        'status_counts': dict(counts),
        'sample_matched_entries': sample_matched_entries,
        'sample_rejected_entries': copy.deepcopy(list(log_index.rejected_samples[:max(int(top_k), 0)])),
    }

def _find_test_source(workspace: Path, class_name: str, generated_test_dir: str = '') -> Path | None:
    relative_source = Path(*class_name.split('.')).with_suffix('.java')
    roots = [Path(generated_test_dir)] if generated_test_dir else []
    roots.append(workspace)
    for root in roots:
        if not root.is_dir():
            continue
        for source in sorted(root.rglob(relative_source.name), key=lambda p: (len(p.parts), str(p))):
            if source.parts[-len(relative_source.parts):] == relative_source.parts:
                return source
    return None


def _is_parameterized_test_class(workspace: Path, class_name: str, generated_test_dir: str = '') -> bool:
    source = _find_test_source(workspace, class_name, generated_test_dir)
    if source is None:
        return False
    text = source.read_text(encoding='utf-8', errors='replace')
    return bool(re.search(r'@RunWith\s*\(\s*(?:[A-Za-z_$][\w$]*\.)*Parameterized\.class\s*\)', text))


def _selector_options(workspace: Path, selector: str, generated_test_dir: str = '') -> dict[str, str]:
    if not selector:
        return {}
    if '::' in selector:
        class_name, method_name = selector.split('::', 1)
        if not re.fullmatch(r'[A-Za-z_$][\w$]*(?:\.[A-Za-z_$][\w$]*)*', class_name):
            raise ValueError(f'invalid_mutation_test_class:{class_name}')
        if not re.fullmatch(r'[A-Za-z_$][\w$]*(?:,[A-Za-z_$][\w$]*)*', method_name):
            raise ValueError(f'invalid_mutation_test_methods:{method_name}')
        return {'test.entry.class': class_name, 'test.entry.method': method_name}

    # The local Major Ant task requires methods whenever test.entry.class is
    # supplied. Run class-only requests through its source fileset instead.
    relative_source = Path(*selector.split('.')).with_suffix('.java')
    source = _find_test_source(workspace, selector, generated_test_dir)
    if source is not None:
        source_root = source
        for _ in relative_source.parts:
            source_root = source_root.parent
        return {'d4j.test.dir': str(source_root), 'd4j.test.include': relative_source.as_posix()}
    raise ValueError(f'mutation_test_class_source_missing:{selector}')



def _validate_runtime_jars(runtime_dir: Path) -> None:
    for jar in sorted(runtime_dir.glob("*-rt.jar")):
        if not zipfile.is_zipfile(jar):
            raise ValueError(f"mutation_runtime_jar_invalid:{jar}")


def _prepare_measurement_build(
    workspace: Path,
    measurement_root: Path,
    build_file: str,
    target_scope: dict[str, Any] | None,
    *,
    log_index: _MutantLogIndex | None = None,
) -> tuple[str, dict[str, Any]]:
    """Use Major's own execution filter and Ant's test-scoped exit trap.

    Import the shared build file, overriding only mutation.test in this run's
    private wrapper. Neither repository tests nor shared Defects4J XML change.
    """
    source = Path(build_file)
    project = ET.Element("project", {"name": "BugForgeMutation", "basedir": str(workspace)})
    ET.SubElement(project, "import", {"file": str(source.resolve())})
    original = ET.parse(source).getroot().find("target[@name='mutation.test']")
    if original is None:
        raise ValueError(f"mutation_test_target_missing:{source}")
    target = copy.deepcopy(original)
    junit = target.find("junit")
    if junit is None:
        raise ValueError(f"mutation_junit_task_missing:{source}")
    permissions = ET.SubElement(junit, "permissions")
    ET.SubElement(permissions, "grant", {"class": "java.security.AllPermission"})
    ET.SubElement(permissions, "revoke", {"class": "java.lang.RuntimePermission", "name": "exitVM"})
    diagnostics: dict[str, Any] = {"system_exit_policy": "ant_test_scoped_exit_trap"}
    if target_scope:
        mutants = workspace / "mutants.log"
        if not mutants.is_file():
            raise ValueError(f"mutation_log_missing:{mutants}")
        log_index = _index_mutant_log(mutants, target_scope, 0, log_index)
        if log_index.invalid_entry is not None:
            raise ValueError(f"mutation_log_invalid_entry:{log_index.invalid_entry}")
        matched = [entry.mut_id for entry, _ in log_index.entries]
        matched_ids = set(matched)
        outside = [mut_id for mut_id in log_index.mutant_ids if mut_id not in matched_ids]
        includes = measurement_root / "included_mutants.txt"
        includes.write_text("".join(f"{mutant_id}\n" for mutant_id in matched), encoding="utf-8")
        junit.set("includeMutantsFile", str(includes.resolve()))
        # Major treats an empty include list as 'all'. Explicitly exclude every
        # definition in that case so a zero-mutant target never runs unscoped.
        if not matched:
            excludes = measurement_root / "excluded_mutants.txt"
            excludes.write_text("".join(f"{mutant_id}\n" for mutant_id in outside), encoding="utf-8")
            junit.set("excludeMutantsFile", str(excludes.resolve()))
        diagnostics.update({
            "execution_scope": "target_method",
            "included_mutant_ids": matched,
            "included_mutants_file": str(includes),
            "excluded_out_of_scope_count": len(outside),
        })
    else:
        diagnostics["execution_scope"] = "all_mutants"
    project.append(target)
    wrapper = measurement_root / "mutation.build.xml"
    ET.ElementTree(project).write(wrapper, encoding="utf-8", xml_declaration=True)
    diagnostics["build_file"] = str(wrapper)
    (measurement_root / "execution_policy.json").write_text(
        json.dumps(diagnostics, indent=2) + "\n", encoding="utf-8"
    )
    return str(wrapper), diagnostics


def run_mutation_analysis(
    *,
    workspace_dir: str | Path,
    test_selector: str = '',
    selector_candidates: list[str] | None = None,
    config_path: str | None = None,
    top_k_live: int = 8,
    target_handle: TargetHandle | None = None,
    target_class_name: str = "",
    target_method_signature: str = "",
    target_start_line: int = 0,
    target_end_line: int = 0,
    generated_test_dir: str = "",
    generated_test_include: str = "",
    testgen_runtime_dir: str = "",
    mutation_reuse_mode: str = 'fresh',
) -> MutationAnalysisResult:
    workspace = Path(workspace_dir)
    normalized_reuse_mode = _normalize_mutation_reuse_mode(mutation_reuse_mode)
    env = build_gate_env({})
    config = load_agent_config(config_path)
    mutation_timeout_seconds = int(config.get('defects4j_mutation_timeout_seconds') or 1200)
    target_scope = build_target_scope(
        target_handle=target_handle,
        target_class_name=target_class_name,
        target_method_signature=target_method_signature,
        target_start_line=target_start_line,
        target_end_line=target_end_line,
    )
    candidates: list[str] = []
    for raw in [test_selector, *(selector_candidates or [])]:
        value = str(raw or '').strip()
        if value and value not in candidates:
            candidates.append(value)
    use_generated_suite_batch = bool(str(generated_test_dir or '').strip() and str(generated_test_include or '').strip())
    if use_generated_suite_batch and not str(test_selector or '').strip():
        candidates = ['']
    if not candidates:
        return MutationAnalysisResult(status='failed', workspace_dir=str(workspace), notes=['mutation_selector_missing'])

    parameterized_selector_notes: list[str] = []
    normalized_candidates: list[str] = []
    for value in candidates:
        if '::' in value:
            class_name, _method_name = value.split('::', 1)
            if _is_parameterized_test_class(workspace, class_name, generated_test_dir):
                parameterized_selector_notes.append(f'parameterized_test_class_expanded:{value}')
                value = class_name
        if value not in normalized_candidates:
            normalized_candidates.append(value)
    candidates = normalized_candidates

    # Explicit methods already cover the selected class. Do not execute an
    # invalid/redundant class request and then hide it behind method successes.
    explicit_classes = {value.split('::', 1)[0] for value in candidates if '::' in value}
    selection_notes = list(parameterized_selector_notes)
    selection_notes.extend(
        f'class_selector_covered_by_explicit_methods:{value}'
        for value in candidates if value in explicit_classes
    )
    candidates = [value for value in candidates if value not in explicit_classes]
    try:
        selector_options = {value: _selector_options(workspace, value, generated_test_dir) for value in candidates}
    except ValueError as exc:
        return MutationAnalysisResult(status='failed', workspace_dir=str(workspace), notes=[str(exc)])

    measurement_root = workspace / '.bugforge_mutation_measurements' / uuid4().hex[:12]
    measurement_root.mkdir(parents=True, exist_ok=False)
    measurements: list[dict[str, Any]] = []
    execution_policy: dict[str, Any] = {}
    generation_policy: dict[str, Any] = {}

    def finish(result: MutationAnalysisResult) -> MutationAnalysisResult:
        result.scope_diagnostics = dict(result.scope_diagnostics or {})
        result.scope_diagnostics['target_scope_symbol_resolution'] = dict(target_scope_resolution)
        result.scope_diagnostics['selector_measurements'] = list(measurements)
        result.scope_diagnostics['execution_policy'] = dict(execution_policy)
        result.scope_diagnostics['generation_policy'] = dict(generation_policy)
        result.scope_diagnostics['measurement_manifest_path'] = str(measurement_root / 'measurements.json')
        result.notes.extend(selection_notes)
        (measurement_root / 'measurements.json').write_text(
            json.dumps({'status': result.status, 'selectors': measurements}, indent=2) + '\n', encoding='utf-8'
        )
        return result

    last_result: MutationAnalysisResult | None = None
    passed_results: list[MutationAnalysisResult] = []
    passed_kill_maps: list[dict[str, str]] = []
    primary_class_selector = next((candidate for candidate in candidates if "::" not in candidate), "")
    aggregate_mutants_log_path = ""
    defects4j_root = Path(os.environ.get("BUGFORGE_DEFECTS4J_ROOT", "external/defects4j"))
    target_scope, target_scope_resolution = _resolve_target_scope_binary_aliases(
        workspace=workspace,
        target_scope=target_scope,
        target_handle=target_handle,
        defects4j_root=defects4j_root,
    )
    major_bin_dir = defects4j_root / 'major' / 'bin'
    env['PATH'] = f"{major_bin_dir}:{env.get('PATH', '')}"
    major_ant = str(_major_ant_bin(defects4j_root))
    build_file = str(_d4j_build_file(defects4j_root))
    projects_dir = str(_d4j_projects_dir(defects4j_root))
    copied_external_mutation_log = workspace / '.bugforge_external_mutation.log'
    if copied_external_mutation_log.exists():
        copied_external_mutation_log.unlink()

    mutate_notes: list[str] = [f'mutation_reuse_mode:{normalized_reuse_mode}']
    try:
        runtime_dir = Path(testgen_runtime_dir) if testgen_runtime_dir else defects4j_root / "framework/lib/test_generation/runtime"
        _validate_runtime_jars(runtime_dir)
    except ValueError as exc:
        return finish(MutationAnalysisResult(status="failed", workspace_dir=str(workspace), notes=[str(exc)]))
    should_run_mutate = True
    if normalized_reuse_mode == 'fresh':
        _remove_mutation_artifacts(workspace, _MUTATION_DEFINITION_ARTIFACTS + _MUTATION_SCRATCH_ARTIFACTS + _MUTATION_RUN_ARTIFACTS)
    else:
        _remove_mutation_artifacts(workspace, _MUTATION_SCRATCH_ARTIFACTS + _MUTATION_RUN_ARTIFACTS)
        if _has_reusable_mutant_artifacts(workspace):
            should_run_mutate = False
            mutate_notes.append('mutate_stage_skipped_reuse_mutants')
        else:
            _remove_mutation_artifacts(workspace, _MUTATION_DEFINITION_ARTIFACTS)
            mutate_notes.append('reuse_artifacts_missing_fallback_mutate')

    mutate_cmd = [
        major_ant,
        '-logfile',
        str(workspace / '.bugforge_method_mutate.log'),
        '-f',
        build_file,
        f'-Dd4j.home={defects4j_root}',
        f'-Dd4j.dir.projects={projects_dir}',
        f'-Dbasedir={workspace}',
        'mutate',
    ]
    mutation_env = env
    if should_run_mutate:
        try:
            mutation_env, generation_policy = _prepare_mutation_generation_scope(
                workspace,
                target_scope,
                defects4j_root,
                env=env,
                timeout_seconds=mutation_timeout_seconds,
            )
            mutate_notes.append(f"mutation_generation_scope:{generation_policy.get('generation_scope')}")
        except (ValueError, OSError) as exc:
            return finish(MutationAnalysisResult(
                status="failed",
                workspace_dir=str(workspace),
                command=mutate_cmd,
                notes=[f"mutation_generation_scope_failed:{exc}", *mutate_notes],
            ))
        mutate_gate = run_gate(
            'mutation_mutate',
            mutate_cmd,
            cwd=workspace,
            env=mutation_env,
            timeout_seconds=mutation_timeout_seconds,
        )
    else:
        generation_policy = {
            "generation_scope": "reused_mutants",
            "reason": "reusable_mutant_artifacts_present",
        }
        mutate_gate = GateResult(
            name='mutation_mutate',
            status='passed',
            command=mutate_cmd,
            cwd=str(workspace),
            returncode=0,
            metadata={
                'skipped': True,
                'reason': 'reuse_mutants',
                'mutation_reuse_mode': normalized_reuse_mode,
            },
        )
    mutate_notes.append(f"mutate_stage_status:{str(mutate_gate.status or '')}")
    if str(mutate_gate.status or '') != 'passed':
        return finish(MutationAnalysisResult(
            status=str(mutate_gate.status or 'failed'), workspace_dir=str(workspace),
            command=mutate_cmd, notes=['mutant_generation_failed', *mutate_notes],
        ))
    if use_generated_suite_batch:
        compile_cmd = [
            major_ant,
            '-logfile',
            str(workspace / '.bugforge_method_compile_generated_tests.log'),
            '-f',
            build_file,
            f'-Dd4j.home={defects4j_root}',
            f'-Dd4j.dir.projects={projects_dir}',
            f'-Dbasedir={workspace}',
            f'-Dd4j.test.dir={generated_test_dir}',
        ]
        if str(testgen_runtime_dir or '').strip():
            compile_cmd.append(f'-Dd4j.dir.lib.testgen.rt={testgen_runtime_dir}')
        compile_cmd.append('compile.gen.tests')
        compile_gate = run_gate(
            'mutation_compile_generated_tests',
            compile_cmd,
            cwd=workspace,
            env=env,
            timeout_seconds=mutation_timeout_seconds,
        )
        mutate_notes.append(f"compile_generated_tests_status:{str(compile_gate.status or '')}")
        if str(compile_gate.status or '') != 'passed':
            return finish(MutationAnalysisResult(
                status=str(compile_gate.status or 'failed'),
                workspace_dir=str(workspace),
                command=compile_cmd,
                notes=[
                    'compile_generated_tests_failed_before_mutation',
                    f'compile_generated_tests_log:{workspace / ".bugforge_method_compile_generated_tests.log"}',
                    *mutate_notes,
                ],
            ))

    try:
        log_index = _index_mutant_log(workspace / 'mutants.log', target_scope, top_k_live)
        measurement_build_file, execution_policy = _prepare_measurement_build(
            workspace, measurement_root, build_file, target_scope, log_index=log_index
        )
    except (ValueError, OSError, ET.ParseError) as exc:
        return finish(MutationAnalysisResult(
            status="failed", workspace_dir=str(workspace),
            notes=[f"mutation_execution_policy_failed:{exc}", *mutate_notes],
        ))

    archived_definitions: dict[tuple[str, tuple[int, ...] | None], Path] = {}
    archived_indexes: dict[str, _MutantLogIndex] = {}
    for index, selector in enumerate(candidates, start=1):
        _remove_mutation_artifacts(workspace, _MUTATION_RUN_ARTIFACTS)
        mutation_log = workspace / f'.bugforge_method_mutation_{index:02d}.log'
        if mutation_log.exists():
            mutation_log.unlink()
        cmd = [
            major_ant,
            '-logfile',
            str(mutation_log),
            '-f',
            measurement_build_file,
            f'-Dd4j.home={defects4j_root}',
            f'-Dd4j.dir.projects={projects_dir}',
            f'-Dbasedir={workspace}',
            f'-Dmajor.kill.log={workspace / "kill.csv"}',
            '-DmutantsLogFile=mutants.log',
        ]
        properties: dict[str, str] = {}
        if str(generated_test_dir or '').strip() and str(generated_test_include or '').strip():
            properties['d4j.test.dir'] = generated_test_dir
            properties['d4j.test.include'] = generated_test_include
        if str(testgen_runtime_dir or '').strip():
            cmd.append(f'-Dd4j.dir.lib.testgen.rt={testgen_runtime_dir}')
        properties.update(selector_options[selector])
        cmd.extend(f'-D{key}={value}' for key, value in properties.items())
        cmd.append('mutation.test')
        gate = run_gate(
            'mutation',
            cmd,
            cwd=workspace,
            env=env,
            timeout_seconds=mutation_timeout_seconds,
        )
        if str(mutate_gate.status or '') != 'passed' and str(gate.status or '') == 'passed':
            gate = mutate_gate
        summary_csv = _resolve_major_exported_path(gate, 'summary.csv', workspace / 'summary.csv', log_paths=[mutation_log])
        kill_csv = _resolve_major_exported_path(gate, 'kill.csv', workspace / 'kill.csv', log_paths=[mutation_log])
        mutants_log = _resolve_major_exported_path(gate, 'mutants.log', workspace / 'mutants.log', log_paths=[mutation_log])
        summary = _read_summary(summary_csv)
        kill_map = _read_kill_csv(kill_csv)
        log_index = _index_mutant_log(mutants_log, target_scope, top_k_live, log_index)
        live_mutants, mutant_entries, status_counts, scope_counts = _read_live_mutants(
            mutants_log,
            kill_map,
            top_k=top_k_live,
            target_scope=target_scope,
            log_index=log_index,
        )
        if target_scope:
            generated = int(scope_counts.get('matched_mutants_in_scope') or 0)
            covered = int(status_counts.get('FAIL') or 0) + int(status_counts.get('EXC') or 0) + int(status_counts.get('TIME') or 0) + int(status_counts.get('LIVE') or 0)
            killed = int(status_counts.get('FAIL') or 0) + int(status_counts.get('EXC') or 0) + int(status_counts.get('TIME') or 0)
            retained = generated
        else:
            generated = int(summary.get('mutants_generated') or 0)
            covered = int(summary.get('mutants_covered') or 0)
            killed = int(summary.get('mutants_killed') or 0)
            retained = int(summary.get('mutants_retained') or 0)
        score_covered = round((killed / covered), 4) if covered > 0 else 0.0
        score_generated = round((killed / generated), 4) if generated > 0 else 0.0
        gate_status = str(gate.status or 'failed')
        has_measurement_artifacts = bool(
            summary and kill_csv.exists() and mutants_log.exists()
            and (kill_map or int(summary.get('mutants_generated', -1)) == 0
                 or (target_scope and generated == 0 and int(summary.get('mutants_retained', -1)) == 0))
        )
        if gate_status == 'passed':
            status = (
                'passed'
                if has_measurement_artifacts and (not target_scope or generated > 0)
                else 'failed'
            )
        else:
            status = gate_status
        notes: list[str] = []
        if gate_status == 'passed' and not has_measurement_artifacts:
            notes.append('mutation_gate_passed_but_no_measurement_artifacts')
        if not summary:
            notes.append('summary_csv_missing_or_unparseable')
        if mutation_log.exists():
            notes.append(f'mutation_log:{mutation_log}')
        notes.extend(mutate_notes)
        if target_scope:
            notes.append(
                "target_method_scope_applied:"
                f"{target_scope.get('class_name') or ''}@{target_scope.get('method_name') or ''}"
                f":matched={int(scope_counts.get('matched_mutants_in_scope') or 0)}/{int(scope_counts.get('total_mutants_in_log') or 0)}"
            )
            notes.append('scoped_counts_from_mutants_log')
            if generated <= 0:
                notes.append('no_mutants_in_target_method_scope')
                notes.append('mutation_target_scope_unmatched_measurement_invalid')
        if index > 1:
            notes.append(f'selector_aggregation_member:{selector}')
        archive = measurement_root / f'selector_{index:02d}'
        archive.mkdir()
        archived_paths: dict[str, str] = {}
        for label, artifact in [('summary_csv', summary_csv), ('kill_csv', kill_csv),
                                ('mutants_log', mutants_log), ('mutation_log', mutation_log)]:
            if artifact.is_file():
                if label == 'mutants_log':
                    key = (str(artifact.resolve()), _mutant_log_fingerprint(artifact))
                    destination = archived_definitions.get(key)
                    if destination is None:
                        filename = 'mutants.log' if not archived_definitions else f'mutants_{index:02d}.log'
                        destination = measurement_root / filename
                        shutil.copy2(artifact, destination)
                        archived_definitions[key] = destination
                        if _mutant_log_fingerprint(artifact) == log_index.fingerprint:
                            archived_indexes[str(destination)] = replace(
                                log_index, fingerprint=_mutant_log_fingerprint(destination)
                            )
                else:
                    destination = archive / artifact.name
                    shutil.copy2(artifact, destination)
                archived_paths[label] = str(destination)
        measurements.append({
            'selector': selector, 'status': status, 'gate_status': gate_status,
            'returncode': gate.returncode, 'command': cmd, 'artifact_paths': archived_paths,
            'generated': generated, 'covered': covered, 'killed': killed,
            'live': int(status_counts.get('LIVE') or 0),
        })
        result = MutationAnalysisResult(
            status=status,
            workspace_dir=str(workspace),
            summary_csv_path=str(summary_csv) if summary_csv.exists() else '',
            kill_csv_path=str(kill_csv) if kill_csv.exists() else '',
            mutants_log_path=str(mutants_log) if mutants_log.exists() else '',
            mutants_generated=generated,
            mutants_retained=retained,
            mutants_covered=covered,
            mutants_killed=killed,
            mutants_live=int(status_counts.get('LIVE') or 0),
            mutation_score_covered=score_covered,
            mutation_score_generated=score_generated,
            runtime_preproc_seconds=float(summary.get('runtime_preproc_seconds') or 0.0),
            runtime_analysis_seconds=float(summary.get('runtime_analysis_seconds') or 0.0),
            total_runtime_seconds=round(float(summary.get('runtime_preproc_seconds') or 0.0) + float(summary.get('runtime_analysis_seconds') or 0.0), 4),
            live_mutants=live_mutants,
            mutant_entries=mutant_entries,
            uncov_mutant_count=int(status_counts.get('UNCOV') or 0),
            fail_mutant_count=int(status_counts.get('FAIL') or 0),
            exc_mutant_count=int(status_counts.get('EXC') or 0),
            time_mutant_count=int(status_counts.get('TIME') or 0),
            target_test_selector=selector,
            command=cmd,
            notes=notes,
            scope_diagnostics=dict(scope_counts or {}),
        )
        last_result = result
        if result.status != 'passed':
            result.notes.append('mutation_selector_failed:no_partial_success_aggregation')
            return finish(result)
        if result.status == 'passed' and summary:
            passed_results.append(result)
            passed_kill_maps.append(kill_map)
            if not aggregate_mutants_log_path and 'mutants_log' in archived_paths:
                aggregate_mutants_log_path = archived_paths['mutants_log']

    if last_result is not None and str(last_result.status or '') == 'timeout':
        return finish(last_result)

    if passed_results:
        if len(passed_results) == 1:
            return finish(passed_results[0])
        aggregated_kill_map = _aggregate_kill_maps(passed_kill_maps)
        aggregate_kill_path = measurement_root / 'aggregated_kill_map.json'
        aggregate_kill_path.write_text(json.dumps(aggregated_kill_map, indent=2) + '\n', encoding='utf-8')
        aggregate_counts = _counts_from_kill_map(aggregated_kill_map)
        mutants_log_ref = Path(aggregate_mutants_log_path) if aggregate_mutants_log_path else workspace / 'mutants.log'
        live_mutants, mutant_entries, aggregate_status_counts, scope_counts = _read_live_mutants(
            mutants_log_ref,
            aggregated_kill_map,
            top_k=top_k_live,
            target_scope=target_scope,
            log_index=archived_indexes.get(str(mutants_log_ref)),
        )
        if target_scope:
            generated = int(scope_counts.get('matched_mutants_in_scope') or 0)
            retained = generated
            killed = int(aggregate_status_counts.get('FAIL') or 0) + int(aggregate_status_counts.get('EXC') or 0) + int(aggregate_status_counts.get('TIME') or 0)
            live = int(aggregate_status_counts.get('LIVE') or 0)
            covered = killed + live
        else:
            generated = max(int(item.mutants_generated or 0) for item in passed_results)
            retained = max(int(item.mutants_retained or 0) for item in passed_results)
            killed = int(aggregate_counts.get('FAIL') or 0) + int(aggregate_counts.get('EXC') or 0) + int(aggregate_counts.get('TIME') or 0)
            live = int(aggregate_counts.get('LIVE') or 0)
            covered = killed + live
        score_covered = round((killed / covered), 4) if covered > 0 else 0.0
        score_generated = round((killed / generated), 4) if generated > 0 else 0.0
        selector_label = primary_class_selector or str(passed_results[0].target_test_selector or '')
        notes: list[str] = [f'aggregated_across_selectors:{len(passed_results)}', *mutate_notes]
        for item in passed_results:
            notes.extend(list(item.notes or []))
        if target_scope:
            notes.append(
                'target_method_scope_applied:'
                f"{target_scope.get('class_name') or ''}@{target_scope.get('method_name') or ''}"
                f":matched={int(scope_counts.get('matched_mutants_in_scope') or 0)}/{int(scope_counts.get('total_mutants_in_log') or 0)}"
            )
            notes.append('scoped_counts_from_mutants_log')
        notes.extend(
            [f'aggregated_selector:{item.target_test_selector}' for item in passed_results[:20] if str(item.target_test_selector or '').strip()]
        )
        aggregated = MutationAnalysisResult(
            status='passed',
            workspace_dir=str(workspace),
            summary_csv_path='',
            kill_csv_path='',
            mutants_log_path=str(mutants_log_ref) if mutants_log_ref.exists() else '',
            mutants_generated=generated,
            mutants_retained=retained,
            mutants_covered=covered,
            mutants_killed=killed,
            mutants_live=live,
            mutation_score_covered=score_covered,
            mutation_score_generated=score_generated,
            runtime_preproc_seconds=round(sum(float(item.runtime_preproc_seconds or 0.0) for item in passed_results), 4),
            runtime_analysis_seconds=round(sum(float(item.runtime_analysis_seconds or 0.0) for item in passed_results), 4),
            total_runtime_seconds=round(sum(float(item.total_runtime_seconds or 0.0) for item in passed_results), 4),
            live_mutants=live_mutants,
            mutant_entries=mutant_entries,
            uncov_mutant_count=int((aggregate_status_counts if target_scope else aggregate_counts).get('UNCOV') or 0),
            fail_mutant_count=int((aggregate_status_counts if target_scope else aggregate_counts).get('FAIL') or 0),
            exc_mutant_count=int((aggregate_status_counts if target_scope else aggregate_counts).get('EXC') or 0),
            time_mutant_count=int((aggregate_status_counts if target_scope else aggregate_counts).get('TIME') or 0),
            target_test_selector=selector_label,
            command=list(passed_results[0].command or []),
            notes=notes,
            scope_diagnostics=dict(scope_counts or {}),
        )
        aggregated.scope_diagnostics['aggregate_kill_map_path'] = str(aggregate_kill_path)
        return finish(aggregated)
    if last_result is None:
        return finish(MutationAnalysisResult(status='failed', workspace_dir=str(workspace), notes=['mutation_selector_missing', *mutate_notes]))
    return finish(last_result)

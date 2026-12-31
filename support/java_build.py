from __future__ import annotations

import re
import shutil
import shlex
import subprocess
import time
from pathlib import Path
from typing import Any

from agent.injector.executor.compile_gate import build_gate_env
from agent.injector.types import compact_ws
from agent.workspace_copy import copy_workspace_tree
from agent.tester.mutation_runner import _read_kill_csv, _read_live_mutants, _read_summary

from support.method_level_mutation_scope import _signature_parts, _without_annotations, build_target_scope
from support.run_manifest import parse_defects4j_instance, safe_fs_name
from support.run_metrics import ensure_dir, now_iso, write_json


def _defects4j_bin(defects4j_root: str | Path) -> Path:
    return Path(defects4j_root) / "framework" / "bin" / "defects4j"


def _major_ant_bin(defects4j_root: str | Path) -> Path:
    return Path(defects4j_root) / "major" / "bin" / "ant"


def _d4j_build_file(defects4j_root: str | Path) -> Path:
    return Path(defects4j_root) / "framework" / "projects" / "defects4j.build.xml"


def _d4j_projects_dir(defects4j_root: str | Path) -> Path:
    return Path(defects4j_root) / "framework" / "projects"


def _evosuite_jar(defects4j_root: str | Path) -> Path:
    return Path(defects4j_root) / "framework" / "lib" / "test_generation" / "generation" / "evosuite-current.jar"


def _evosuite_runtime_jar(defects4j_root: str | Path) -> Path:
    return Path(defects4j_root) / "framework" / "lib" / "test_generation" / "runtime" / "evosuite-rt.jar"


def _usable_evosuite_runtime_jar(defects4j_root: str | Path) -> Path:
    candidates = [
        _evosuite_runtime_jar(defects4j_root),
        Path(defects4j_root) / "framework" / "lib" / "test_generation" / "generation" / "evosuite-current.jar",
    ]
    for path in candidates:
        try:
            completed = _run(["jar", "tf", str(path)], cwd=Path(defects4j_root))
        except Exception:
            continue
        if completed.returncode == 0:
            return path
    return candidates[-1]


def _run(
    command: list[str],
    *,
    cwd: Path,
    env: dict[str, str] | None = None,
    timeout_seconds: int | float | None = None,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        command,
        cwd=str(cwd),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
        timeout=float(timeout_seconds) if timeout_seconds not in {None, 0} else None,
    )




def _evosuite_real_test_count(java_file: str | Path) -> int:
    try:
        text = Path(java_file).read_text(encoding="utf-8", errors="replace")
    except Exception:
        return 0
    count = len(re.findall(r"@Test\b", text))
    if "notGeneratedAnyTest" in text or "EvoSuite did not generate any tests" in text:
        count = max(0, count - 1)
    return count


def _filter_real_evosuite_tests(files: list[str]) -> list[str]:
    return [str(path) for path in files if _evosuite_real_test_count(path) > 0]

def ensure_evosuite_ready(defects4j_root: str | Path) -> dict[str, Any]:
    root = Path(defects4j_root)
    jar = _evosuite_jar(root)
    runtime_jar = _usable_evosuite_runtime_jar(root)
    ant = _major_ant_bin(root)
    build_file = _d4j_build_file(root)
    missing = [str(path) for path in [jar, runtime_jar, ant, build_file] if not path.exists()]
    return {
        "status": "ready" if not missing else "missing_assets",
        "defects4j_root": str(root),
        "evosuite_jar": str(jar),
        "evosuite_runtime_jar": str(runtime_jar),
        "major_ant": str(ant),
        "build_file": str(build_file),
        "missing": missing,
    }


def _export_property(*, defects4j_root: str | Path, checkout_dir: Path, prop: str) -> str:
    checkout_dir = Path(checkout_dir).expanduser().resolve()
    defects4j_root = Path(defects4j_root).expanduser().resolve()
    env = build_gate_env({})
    env["BUGFORGE_DEFECTS4J_ROOT"] = str(defects4j_root)
    completed = _run(
        ["/usr/bin/perl", str(_defects4j_bin(defects4j_root)), "export", "-p", prop, "-w", str(checkout_dir)],
        cwd=checkout_dir,
        env=env,
    )
    output = str(completed.stdout or "")
    if completed.returncode != 0:
        raise RuntimeError(f"evosuite_export_failed:{prop}:{completed.stderr or completed.stdout}")
    lines = [line.strip() for line in output.splitlines() if line.strip()]
    if not lines:
        raise RuntimeError(f"evosuite_export_empty:{prop}")
    return lines[-1]


def _clean_classpath(raw_classpath: str) -> str:
    entries: list[str] = []
    seen: set[str] = set()
    for raw_entry in str(raw_classpath or "").split(":"):
        entry = raw_entry.strip()
        if not entry or entry in seen:
            continue
        if not Path(entry).exists():
            continue
        seen.add(entry)
        entries.append(entry)
    return ":".join(entries)


def _classpath_entries(raw_classpath: str) -> list[Path]:
    entries: list[Path] = []
    seen: set[str] = set()
    for raw_entry in str(raw_classpath or "").split(":"):
        entry = raw_entry.strip()
        if not entry or entry in seen:
            continue
        seen.add(entry)
        path = Path(entry)
        if not path.exists():
            continue
        entries.append(path)
    return entries


def _top_level_binary_name(target_handle: dict[str, Any]) -> str:
    file_path = str(target_handle.get("file_path") or target_handle.get("source_file") or "").replace("\\", "/").strip()
    class_name = str(target_handle.get("class_name") or "").strip()
    top_level_simple = Path(file_path).stem.strip() if file_path else ""
    parts = Path(file_path).parts if file_path else ()
    markers = [
        ("src", "main", "java"),
        ("src", "test", "java"),
        ("src", "java"),
    ]
    rel_parts: tuple[str, ...] = ()
    for marker in markers:
        for index in range(0, max(len(parts) - len(marker) + 1, 0)):
            if tuple(parts[index : index + len(marker)]) == marker:
                rel_parts = tuple(parts[index + len(marker) :])
                break
        if rel_parts:
            break
    if rel_parts:
        rel_path = Path(*rel_parts)
        if rel_path.suffix == ".java":
            return ".".join(rel_path.with_suffix("").parts)
    if top_level_simple and class_name:
        package = ".".join(class_name.split(".")[:-1]).strip()
        return f"{package}.{top_level_simple}" if package else top_level_simple
    return class_name


def _compiled_binary_candidates(compile_classpath: str, top_level_binary_name: str) -> list[str]:
    if not top_level_binary_name:
        return []
    package_parts = top_level_binary_name.split(".")
    relative_parent = Path(*package_parts[:-1]) if len(package_parts) > 1 else Path()
    top_simple = package_parts[-1]
    candidates: list[str] = []
    seen: set[str] = set()
    for entry in _classpath_entries(compile_classpath):
        if not entry.is_dir():
            continue
        search_dir = entry / relative_parent if relative_parent.parts else entry
        if not search_dir.exists():
            continue
        patterns = [f"{top_simple}.class", f"{top_simple}$*.class"]
        for pattern in patterns:
            for class_file in sorted(search_dir.glob(pattern)):
                relative_class = class_file.relative_to(entry).with_suffix("")
                binary_name = ".".join(relative_class.parts)
                if binary_name in seen:
                    continue
                seen.add(binary_name)
                candidates.append(binary_name)
    return candidates


def _parse_descriptor_parameter_count(descriptor: str) -> int:
    text = str(descriptor or "")
    if "(" not in text or ")" not in text:
        return 0
    params = text.split("(", 1)[1].split(")", 1)[0]
    count = 0
    index = 0
    while index < len(params):
        while index < len(params) and params[index] == "[":
            index += 1
        if index >= len(params):
            break
        token = params[index]
        if token == "L":
            end = params.find(";", index)
            if end == -1:
                break
            count += 1
            index = end + 1
            continue
        count += 1
        index += 1
    return count


def _parse_javap_methods(stdout_text: str, *, binary_class_name: str = "") -> list[dict[str, Any]]:
    methods: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None
    in_line_numbers = False
    for raw_line in str(stdout_text or "").splitlines():
        stripped = raw_line.strip()
        if not stripped:
            in_line_numbers = False
            continue
        if stripped == "LineNumberTable:":
            in_line_numbers = bool(current)
            continue
        if in_line_numbers and current is not None:
            match = re.match(r"line\s+(\d+):", stripped)
            if match:
                current.setdefault("line_numbers", []).append(int(match.group(1)))
                continue
            in_line_numbers = False
        if stripped.startswith("descriptor:"):
            if current is not None:
                current["descriptor"] = stripped.split(":", 1)[1].strip()
            continue
        if stripped.endswith(";") and "(" in stripped and not stripped.startswith("Compiled from"):
            if current is not None:
                methods.append(current)
            header = stripped[:-1]
            before_paren = header.split("(", 1)[0].strip()
            name = before_paren.split()[-1] if before_paren else ""
            if binary_class_name and name == binary_class_name:
                name = "<init>"
            current = {
                "name": name,
                "header": stripped,
                "descriptor": "",
                "line_numbers": [],
            }
            continue
    if current is not None:
        methods.append(current)
    return methods


def _method_signature_param_count(signature: str) -> int:
    _name, raw_params = _signature_parts(signature)
    return len(_split_top_level_csv(raw_params)) if raw_params.strip() else 0


def _inspect_compiled_class(
    *,
    checkout_dir: Path,
    compile_classpath: str,
    binary_class_name: str,
) -> dict[str, Any]:
    completed = _run(
        ["javap", "-classpath", compile_classpath, "-p", "-s", "-l", binary_class_name],
        cwd=checkout_dir,
    )
    return {
        "binary_class_name": binary_class_name,
        "returncode": int(completed.returncode),
        "stdout": str(completed.stdout or ""),
        "stderr": str(completed.stderr or ""),
        "methods": _parse_javap_methods(str(completed.stdout or ""), binary_class_name=binary_class_name) if completed.returncode == 0 else [],
    }


def _resolve_evosuite_target_symbols(
    *,
    checkout_dir: Path,
    compile_classpath: str,
    target_handle: dict[str, Any],
) -> dict[str, Any]:
    fallback_class_name = str(target_handle.get("class_name") or "").strip()
    fallback_descriptor = _build_target_method_descriptor(target_handle)
    method_name = fallback_descriptor.split("(", 1)[0]
    signature_param_count = _method_signature_param_count(str(target_handle.get("method_signature") or ""))
    target_start_line = int(target_handle.get("start_line") or 0)
    target_end_line = int(target_handle.get("end_line") or 0)
    top_level_binary_name = _top_level_binary_name(target_handle)
    inspected_classes: list[dict[str, Any]] = []
    best_match: dict[str, Any] | None = None
    best_score = -1
    for binary_class_name in _compiled_binary_candidates(compile_classpath, top_level_binary_name):
        inspected = _inspect_compiled_class(
            checkout_dir=checkout_dir,
            compile_classpath=compile_classpath,
            binary_class_name=binary_class_name,
        )
        inspected_classes.append(
            {
                "binary_class_name": inspected.get("binary_class_name"),
                "returncode": inspected.get("returncode"),
                "stderr_excerpt": str(inspected.get("stderr") or "")[-1000:],
            }
        )
        if int(inspected.get("returncode") or 0) != 0:
            continue
        for method in list(inspected.get("methods") or []):
            if str(method.get("name") or "") != method_name:
                continue
            score = 10
            line_numbers = [int(value) for value in list(method.get("line_numbers") or []) if int(value) > 0]
            if line_numbers and target_start_line and target_end_line and any(
                target_start_line <= line <= target_end_line for line in line_numbers
            ):
                score += 100
            elif line_numbers and target_start_line:
                distance = min(abs(line - target_start_line) for line in line_numbers)
                score += max(0, 30 - min(distance, 30))
            if _parse_descriptor_parameter_count(str(method.get("descriptor") or "")) == signature_param_count:
                score += 20
            if "$" in binary_class_name:
                score += 5
            if score > best_score:
                best_score = score
                best_match = {
                    "class_name": binary_class_name,
                    "method_descriptor": str(method.get("descriptor") or ""),
                    "method_header": str(method.get("header") or ""),
                    "line_numbers": line_numbers,
                    "score": score,
                }
    return {
        "resolved_class_name": str((best_match or {}).get("class_name") or fallback_class_name),
        "resolved_method_descriptor": str((best_match or {}).get("method_descriptor") or fallback_descriptor),
        "top_level_binary_name": top_level_binary_name,
        "inspected_classes": inspected_classes,
        "selected_match": best_match or {},
    }


def _extract_method_name(signature: str) -> str:
    return _signature_parts(signature)[0]


def _strip_leading_annotations(text: str) -> str:
    # Shared scanner accepts tokenized "@ Override", qualified annotations,
    # nested arguments and quoted parentheses. It always advances or raises.
    return _without_annotations(str(text or "")).strip()


def _to_jvm_type(type_name: str) -> str:
    value = compact_ws(type_name)
    if not value:
        return "Ljava/lang/Object;"
    array_dims = 0
    while value.endswith("[]"):
        array_dims += 1
        value = value[:-2].strip()
    primitive_map = {
        "byte": "B",
        "char": "C",
        "double": "D",
        "float": "F",
        "int": "I",
        "long": "J",
        "short": "S",
        "boolean": "Z",
        "void": "V",
    }
    base = primitive_map.get(value)
    if base is None:
        normalized = value.replace(".", "/")
        base = f"L{normalized};"
    return ("[" * array_dims) + base


def _split_top_level_csv(text: str) -> list[str]:
    items: list[str] = []
    current: list[str] = []
    depth_angle = 0
    depth_paren = 0
    depth_bracket = 0
    for ch in str(text or ""):
        if ch == "<":
            depth_angle += 1
        elif ch == ">":
            depth_angle = max(depth_angle - 1, 0)
        elif ch == "(":
            depth_paren += 1
        elif ch == ")":
            depth_paren = max(depth_paren - 1, 0)
        elif ch == "[":
            depth_bracket += 1
        elif ch == "]":
            depth_bracket = max(depth_bracket - 1, 0)
        if ch == "," and depth_angle == 0 and depth_paren == 0 and depth_bracket == 0:
            token = "".join(current).strip()
            if token:
                items.append(token)
            current = []
            continue
        current.append(ch)
    token = "".join(current).strip()
    if token:
        items.append(token)
    return items


def _erase_generics(text: str) -> str:
    current: list[str] = []
    depth = 0
    for ch in str(text or ""):
        if ch == "<":
            depth += 1
            continue
        if ch == ">":
            depth = max(depth - 1, 0)
            continue
        if depth == 0:
            current.append(ch)
    return "".join(current)


def _normalize_param_type_token(param: str) -> str:
    value = _strip_leading_annotations(param)
    value = re.sub(r"\bfinal\b\s*", "", value)
    value = _erase_generics(value)
    value = value.replace("...", "[]")
    value = re.sub(r"\[\s*\]", "[]", value)
    value = re.sub(r"\s+\[", "[", value)
    value = compact_ws(value)
    if not value:
        return ""
    variable = re.fullmatch(r"(.+?)\s+[A-Za-z_$][\w$]*((?:\[\])*)", value)
    if variable:
        value = variable.group(1).strip() + variable.group(2)
    return value


def _infer_qualified_type(type_name: str, class_name: str) -> str:
    value = re.sub(r"\s*\[\s*\]", "[]", compact_ws(type_name))
    if not value:
        return value
    if value.endswith("[]"):
        return _infer_qualified_type(value[:-2], class_name) + "[]"
    if value in {"byte", "char", "double", "float", "int", "long", "short", "boolean", "void"}:
        return value
    if "." in value:
        return value
    common_java_lang = {
        "String",
        "Object",
        "Class",
        "Boolean",
        "Byte",
        "Character",
        "Double",
        "Float",
        "Integer",
        "Long",
        "Short",
        "Void",
        "Exception",
        "RuntimeException",
        "IllegalArgumentException",
        "IllegalStateException",
        "Comparable",
        "Iterable",
        "Enum",
        "Throwable",
        "StringBuilder",
        "StringBuffer",
    }
    if value in common_java_lang:
        return f"java.lang.{value}"
    package = ".".join(str(class_name or "").split(".")[:-1]).strip()
    return f"{package}.{value}" if package else value


def _infer_return_type_from_signature(signature: str, method_name: str, class_name: str) -> str:
    if not method_name or method_name == "<init>":
        return "void"
    declaration = _strip_leading_annotations(signature).split("(", 1)[0].strip()
    prefix = declaration[:-len(method_name)].strip() if declaration.endswith(method_name) else declaration
    prefix = _erase_generics(prefix)
    prefix = re.sub(r"\s*\[\s*\]", "[]", compact_ws(prefix))
    if not prefix:
        return "void"
    tokens = prefix.split()
    filtered = [
        token
        for token in tokens
        if token
        not in {
            "public",
            "protected",
            "private",
            "static",
            "final",
            "abstract",
            "synchronized",
            "native",
            "strictfp",
            "default",
            "transient",
        }
    ]
    if not filtered:
        return "void"
    return _infer_qualified_type(filtered[-1], class_name)


def _build_target_method_descriptor(target_handle: dict[str, Any]) -> str:
    signature = compact_ws(str(target_handle.get("method_signature") or ""))
    class_name = str(target_handle.get("class_name") or "").strip()
    source_name, raw_params = _signature_parts(signature)
    if not signature or not source_name:
        return ""
    scope = build_target_scope(target_class_name=class_name, target_method_signature=signature) or {}
    method_name = str(scope.get("method_name") or source_name)
    raw_params = raw_params.strip()
    param_tokens = _split_top_level_csv(raw_params) if raw_params else []
    jvm_params: list[str] = []
    for token in param_tokens:
        normalized = _normalize_param_type_token(token)
        if not normalized:
            continue
        qualified = _infer_qualified_type(normalized, class_name)
        jvm_params.append(_to_jvm_type(qualified))
    return_type = _infer_return_type_from_signature(signature, method_name, class_name)
    return f"{method_name}({''.join(jvm_params)}){_to_jvm_type(return_type)}"


def _target_scope_payload(target_handle: dict[str, Any]) -> dict[str, Any]:
    return {
        "class_name": str(target_handle.get("class_name") or "").strip(),
        "method_signature": compact_ws(str(target_handle.get("method_signature") or "")),
        "start_line": int(target_handle.get("start_line") or 0),
        "end_line": int(target_handle.get("end_line") or 0),
    }


def _run_target_scoped_mutation(
    *,
    workspace_dir: Path,
    generated_suite_dir: Path,
    defects4j_root: str | Path,
    target_handle: dict[str, Any],
    timeout_seconds: int,
) -> dict[str, Any]:
    scope = _target_scope_payload(target_handle)
    payload: dict[str, Any] = {
        "status": "not_run",
        "target_scope": scope,
    }
    project, bug_id = parse_defects4j_instance(str(target_handle.get("instance_id") or ""))
    build_file = str(_d4j_build_file(defects4j_root))
    major_ant = str(_major_ant_bin(defects4j_root))
    runtime_override_dir = workspace_dir / ".bugforge_evosuite_mutation_runtime"
    ensure_dir(runtime_override_dir)
    shutil.copy2(_usable_evosuite_runtime_jar(defects4j_root), runtime_override_dir / "evosuite-rt.jar")

    env = _ant_env(defects4j_root)
    env["D4J_HOME"] = str(defects4j_root)
    env["TESTGEN_LIB_DIR"] = str(Path(defects4j_root) / "framework" / "lib" / "test_generation" / "generation")
    env["TESTGEN_BIN_DIR"] = str(Path(defects4j_root) / "framework" / "lib" / "test_generation" / "bin")
    env["PATH"] = str(Path(defects4j_root) / "major" / "bin") + ":" + env.get("PATH", "")

    classes_file = workspace_dir / ".bugforge_target_mutate_classes.txt"
    classes_file.write_text(f"{scope['class_name']}\n", encoding="utf-8")
    mml_dir = workspace_dir / ".bugforge_mml"
    ensure_dir(mml_dir)
    create_mml_cmd = [
        "/usr/bin/perl",
        str(Path(defects4j_root) / "framework" / "util" / "create_mml.pl"),
        "-p",
        project,
        "-b",
        str(int(bug_id)),
        "-c",
        str(classes_file),
        "-o",
        str(mml_dir),
    ]
    create_mml = _run(create_mml_cmd, cwd=workspace_dir, env=env, timeout_seconds=timeout_seconds)
    mml_bin = mml_dir / f"{int(bug_id)}.mml.bin"
    payload["create_mml"] = {
        "command": create_mml_cmd,
        "returncode": int(create_mml.returncode),
        "stdout_excerpt": str(create_mml.stdout or "")[-4000:],
        "stderr_excerpt": str(create_mml.stderr or "")[-4000:],
        "mml_bin": str(mml_bin),
    }
    if create_mml.returncode != 0 or not mml_bin.exists():
        payload["status"] = "create_mml_failed"
        return payload

    mutate_env = dict(env)
    mutate_env["MML"] = f"mml:{mml_bin}"
    mutate_cmd = [
        major_ant,
        "-f",
        build_file,
        f"-Dd4j.home={defects4j_root}",
        f"-Dd4j.dir.projects={_d4j_projects_dir(defects4j_root)}",
        f"-Dbasedir={workspace_dir}",
        "mutate",
    ]
    mutate = _run(mutate_cmd, cwd=workspace_dir, env=mutate_env, timeout_seconds=timeout_seconds)
    payload["mutate_gate"] = {
        "command": mutate_cmd,
        "returncode": int(mutate.returncode),
        "stdout_excerpt": str(mutate.stdout or "")[-4000:],
        "stderr_excerpt": str(mutate.stderr or "")[-4000:],
    }
    if mutate.returncode != 0:
        payload["status"] = "mutate_failed"
        return payload

    compile_cmd = [
        major_ant,
        "-f",
        build_file,
        f"-Dd4j.home={defects4j_root}",
        f"-Dd4j.dir.projects={_d4j_projects_dir(defects4j_root)}",
        f"-Dd4j.dir.lib.testgen.rt={runtime_override_dir}",
        f"-Dbasedir={workspace_dir}",
        f"-Dd4j.test.dir={generated_suite_dir}",
        "compile.gen.tests",
    ]
    compile_ext = _run(compile_cmd, cwd=workspace_dir, env=env, timeout_seconds=timeout_seconds)
    payload["compile_gate"] = {
        "command": compile_cmd,
        "returncode": int(compile_ext.returncode),
        "stdout_excerpt": str(compile_ext.stdout or "")[-4000:],
        "stderr_excerpt": str(compile_ext.stderr or "")[-4000:],
    }
    if compile_ext.returncode != 0:
        payload["status"] = "compile_generated_suite_failed"
        return payload

    mutation_log = workspace_dir / ".bugforge_external_mutation.log"
    summary_csv = workspace_dir / "summary.csv"
    kill_csv = workspace_dir / "kill.csv"
    test_map_csv = workspace_dir / "testMap.csv"
    for artifact in [summary_csv, kill_csv, test_map_csv, mutation_log]:
        if artifact.exists():
            artifact.unlink()
    mutation_cmd = [
        major_ant,
        "-logfile",
        str(mutation_log),
        "-f",
        build_file,
        f"-Dd4j.home={defects4j_root}",
        f"-Dd4j.dir.projects={_d4j_projects_dir(defects4j_root)}",
        f"-Dd4j.dir.lib.testgen.rt={runtime_override_dir}",
        f"-Dbasedir={workspace_dir}",
        f"-Dd4j.test.dir={generated_suite_dir}",
        "-Dd4j.test.include=**/*_ESTest.java",
        f"-Dmajor.kill.log={kill_csv}",
        "mutation.test",
    ]
    try:
        mutation_run = _run(mutation_cmd, cwd=workspace_dir, env=mutate_env, timeout_seconds=timeout_seconds)
        mutation_timed_out = False
    except subprocess.TimeoutExpired as exc:
        mutation_run = subprocess.CompletedProcess(
            mutation_cmd,
            returncode=124,
            stdout=exc.stdout or "",
            stderr=exc.stderr or "",
        )
        mutation_timed_out = True
    payload["mutation_gate"] = {
        "command": mutation_cmd,
        "returncode": None if mutation_timed_out else int(mutation_run.returncode),
        "stdout_excerpt": str(mutation_run.stdout or "")[-4000:],
        "stderr_excerpt": str(mutation_run.stderr or "")[-4000:],
        "log_excerpt": mutation_log.read_text(encoding="utf-8", errors="replace")[-8000:] if mutation_log.exists() else "",
        "timed_out": mutation_timed_out,
        "timeout_seconds": timeout_seconds,
    }

    summary = _read_summary(summary_csv)
    kill_map = _read_kill_csv(kill_csv)
    mutants_log = workspace_dir / "mutants.log"
    live_mutants, mutant_entries, status_counts, scope_counts = _read_live_mutants(
        mutants_log,
        kill_map,
        top_k=8,
        target_scope={
            "class_name": scope["class_name"],
            "method_signature": scope["method_signature"],
            "method_name": _extract_method_name(scope["method_signature"]),
            "param_types": [],
            "start_line": scope["start_line"],
            "end_line": scope["end_line"],
        },
    )
    generated = int(scope_counts.get("matched_mutants_in_scope") or 0)
    covered = int(status_counts.get("FAIL") or 0) + int(status_counts.get("EXC") or 0) + int(status_counts.get("TIME") or 0) + int(status_counts.get("LIVE") or 0)
    killed = int(status_counts.get("FAIL") or 0) + int(status_counts.get("EXC") or 0) + int(status_counts.get("TIME") or 0)
    live = int(status_counts.get("LIVE") or 0)
    mutation_payload = {
        "status": (
            "degraded_timeout"
            if mutation_timed_out
            else ("passed" if mutation_run.returncode == 0 and (summary or kill_csv.exists()) else "failed")
        ),
        "workspace_dir": str(workspace_dir),
        "summary_csv_path": str(summary_csv) if summary_csv.exists() else "",
        "kill_csv_path": str(kill_csv) if kill_csv.exists() else "",
        "mutants_log_path": str(mutants_log) if mutants_log.exists() else "",
        "mutants_generated": generated,
        "mutants_retained": generated,
        "mutants_covered": covered,
        "mutants_killed": killed,
        "mutants_live": live,
        "mutation_score_covered": round((killed / covered), 4) if covered > 0 else 0.0,
        "mutation_score_generated": round((killed / generated), 4) if generated > 0 else 0.0,
        "runtime_preproc_seconds": float(summary.get("runtime_preproc_seconds") or 0.0),
        "runtime_analysis_seconds": float(summary.get("runtime_analysis_seconds") or 0.0),
        "total_runtime_seconds": round(float(summary.get("runtime_preproc_seconds") or 0.0) + float(summary.get("runtime_analysis_seconds") or 0.0), 4),
        "live_mutants": [item.to_dict() for item in live_mutants],
        "mutant_entries": [item.to_dict() for item in mutant_entries],
        "uncov_mutant_count": int(status_counts.get("UNCOV") or 0),
        "fail_mutant_count": int(status_counts.get("FAIL") or 0),
        "exc_mutant_count": int(status_counts.get("EXC") or 0),
        "time_mutant_count": int(status_counts.get("TIME") or 0),
        "target_test_selector": "**/*_ESTest.java",
        "command": mutation_cmd,
        "notes": [
            f"target_method_scope_applied:{scope['class_name']}@{_extract_method_name(scope['method_signature'])}:matched={generated}/{int(scope_counts.get('total_mutants_in_log') or 0)}",
            "scoped_counts_from_mutants_log",
            "generation_side_mutation_timeout_degraded" if mutation_timed_out else "",
        ],
    }
    mutation_payload["notes"] = [note for note in mutation_payload["notes"] if note]
    payload["status"] = mutation_payload["status"]
    payload["mutation"] = mutation_payload
    return payload


def _parse_evosuite_stdout_metrics(stdout_text: str) -> dict[str, Any]:
    text = str(stdout_text or "")
    metrics: dict[str, Any] = {}
    patterns: list[tuple[str, str, type]] = [
        ("class_branch_coverage_percent", r"Coverage of criterion BRANCH:\s*(\d+)%", int),
        ("class_branch_total_goals", r"Total number of goals:\s*(\d+)", int),
        ("class_branch_covered_goals", r"Number of covered goals:\s*(\d+)", int),
        ("generated_test_count", r"Generated\s+(\d+)\s+tests with total length", int),
        ("generated_test_total_length", r"Generated\s+\d+\s+tests with total length\s+(\d+)", int),
        ("class_mutation_score_percent", r"Resulting test suite's mutation score:\s*(\d+)%", int),
        ("dyna_goals_total", r"Total number of test goals for DYNAMOSA:\s*(\d+)", int),
        ("search_generations", r"Search finished after .* and (\d+) generations", int),
    ]
    for key, pattern, cast in patterns:
        match = re.search(pattern, text)
        if match:
            metrics[key] = cast(match.group(1))
    return metrics


def _java_package_path(source: str) -> Path:
    match = re.search(r"(?m)^\s*package\s+([A-Za-z_$][A-Za-z0-9_$]*(?:\.[A-Za-z_$][A-Za-z0-9_$]*)*)\s*;", str(source or ""))
    if not match:
        return Path()
    return Path(*str(match.group(1)).split("."))


def _package_aware_suite_relative_path(src: Path, generated_suite_dir: Path) -> Path:
    rel = src.relative_to(generated_suite_dir)
    try:
        source = src.read_text(encoding="utf-8", errors="replace")
    except Exception:
        return rel
    package_path = _java_package_path(source)
    if not package_path.parts:
        return rel
    rel_parts = tuple(rel.parts)
    package_parts = tuple(package_path.parts)
    if rel_parts[: len(package_parts)] == package_parts:
        return rel
    return package_path / rel.name


def _copy_suite_into_checkout(*, generated_suite_dir: Path, checkout_dir: Path, tests_src_dir: str) -> dict[str, Any]:
    generated_suite_dir = Path(generated_suite_dir).expanduser().resolve()
    checkout_dir = Path(checkout_dir).expanduser().resolve()
    raw_tests_src_dir = Path(str(tests_src_dir or "").replace("\\", "/"))
    if raw_tests_src_dir.is_absolute():
        try:
            relative_tests_root = raw_tests_src_dir.relative_to(checkout_dir)
        except ValueError:
            relative_tests_root = Path(raw_tests_src_dir.name)
    else:
        relative_tests_root = raw_tests_src_dir
    tests_root = checkout_dir / ".bugforge_generated_tests" / relative_tests_root
    if tests_root.exists():
        shutil.rmtree(tests_root)
    ensure_dir(tests_root)
    copied: list[dict[str, str]] = []
    selector_candidates: list[str] = []
    selector_suffix_counts: dict[str, int] = {}
    for src in sorted(generated_suite_dir.rglob("*.java")):
        rel = _package_aware_suite_relative_path(src, generated_suite_dir)
        dst = tests_root / rel
        ensure_dir(dst.parent)
        shutil.copy2(src, dst)
        copied.append({
            "src": str(src),
            "dst": str(dst),
            "source_relative_path": src.relative_to(generated_suite_dir).as_posix(),
            "relative_path": rel.as_posix(),
        })
        selector = rel.as_posix().removesuffix(".java").replace("/", ".")
        if selector and selector not in selector_candidates:
            selector_candidates.append(selector)
        suffix = "_ESTest.java" if src.name.endswith("_ESTest.java") else ("_Test.java" if src.name.endswith("_Test.java") else ".java")
        selector_suffix_counts[suffix] = selector_suffix_counts.get(suffix, 0) + 1
    if selector_suffix_counts.get("_ESTest.java", 0):
        selector_hint = "*_ESTest.java"
    elif selector_suffix_counts.get("_Test.java", 0):
        selector_hint = "*_Test.java"
    else:
        selector_hint = "*.java"
    return {
        "tests_src_dir": str(tests_root),
        "original_tests_src_dir": str(checkout_dir / raw_tests_src_dir) if not raw_tests_src_dir.is_absolute() else str(raw_tests_src_dir),
        "isolated_tests_src_dir": str(tests_root),
        "isolated": True,
        "copied_files": copied,
        "selector_hint": selector_hint,
        "selector_suffix_counts": selector_suffix_counts,
        "selector_candidates": selector_candidates,
    }


def _ant_env(defects4j_root: str | Path) -> dict[str, str]:
    env = build_gate_env({})
    env["BASE_DIR"] = str(defects4j_root)
    env["PROJECTS_DIR"] = str(_d4j_projects_dir(defects4j_root))
    env["MAJOR_ROOT"] = str(Path(defects4j_root) / "major")
    env["D4J_BUILD_FILE"] = str(_d4j_build_file(defects4j_root))
    env["BUGFORGE_DEFECTS4J_ROOT"] = str(defects4j_root)
    return env


def compile_and_run_external_suite(
    *,
    defects4j_root: str | Path,
    checkout_dir: Path,
    generated_suite_dir: Path,
    timeout_seconds: int = 120,
) -> dict[str, Any]:
    defects4j_root = Path(defects4j_root).expanduser().resolve()
    checkout_dir = Path(checkout_dir).expanduser().resolve()
    generated_suite_dir = Path(generated_suite_dir).expanduser().resolve()
    tests_src_dir = _export_property(defects4j_root=defects4j_root, checkout_dir=checkout_dir, prop="dir.src.tests")
    suite_copy = _copy_suite_into_checkout(
        generated_suite_dir=generated_suite_dir,
        checkout_dir=checkout_dir,
        tests_src_dir=tests_src_dir,
    )
    selector_hint = str(suite_copy.get("selector_hint") or "*_ESTest.java")
    staged_tests_src_dir = str(suite_copy.get("tests_src_dir") or "")
    ant = str(_major_ant_bin(defects4j_root))
    build_file = str(_d4j_build_file(defects4j_root))
    env = _ant_env(defects4j_root)
    env["D4J_HOME"] = str(defects4j_root)
    env["TESTGEN_LIB_DIR"] = str(Path(defects4j_root) / "framework" / "lib" / "test_generation" / "generation")
    env["TESTGEN_BIN_DIR"] = str(Path(defects4j_root) / "framework" / "lib" / "test_generation" / "bin")
    runtime_override_dir = checkout_dir / ".bugforge_evosuite_runtime"
    ensure_dir(runtime_override_dir)
    runtime_jar = _usable_evosuite_runtime_jar(defects4j_root)
    shutil.copy2(runtime_jar, runtime_override_dir / "evosuite-rt.jar")

    compile_cmd = [
        ant,
        "-f",
        build_file,
        f"-Dd4j.home={defects4j_root}",
        f"-Dd4j.dir.projects={_d4j_projects_dir(defects4j_root)}",
        f"-Dd4j.dir.lib.testgen.rt={runtime_override_dir}",
        f"-Dbasedir={checkout_dir}",
        f"-Dd4j.test.dir={staged_tests_src_dir}",
        "compile.gen.tests",
    ]
    compile_started = time.perf_counter()
    compile_completed = _run(compile_cmd, cwd=checkout_dir, env=env, timeout_seconds=timeout_seconds)
    compile_result = {
        "name": "compile_ext_tests",
        "status": "passed" if compile_completed.returncode == 0 else "failed",
        "command": compile_cmd,
        "cwd": str(checkout_dir),
        "returncode": int(compile_completed.returncode),
        "stdout_excerpt": str(compile_completed.stdout or "")[-4000:],
        "stderr_excerpt": str(compile_completed.stderr or "")[-4000:],
        "duration_seconds": round(time.perf_counter() - compile_started, 4),
        "metadata": {
            "tests_src_dir": staged_tests_src_dir,
            "selector_hint": selector_hint,
        },
    }
    if compile_result["status"] != "passed":
        return {
            "suite_copy": suite_copy,
            "compile_gate": compile_result,
            "test_gate": {
                "name": "run_ext_tests",
                "status": "not_run",
                "command": [],
                "cwd": str(checkout_dir),
                "returncode": 0,
                "stdout_excerpt": "",
                "stderr_excerpt": "",
                "duration_seconds": 0.0,
                "metadata": {"selector_hint": selector_hint},
            },
        }

    result_file = checkout_dir / "failing_tests.generated"
    if result_file.exists():
        result_file.unlink()
    run_cmd = [
        ant,
        "-f",
        build_file,
        f"-Dd4j.home={defects4j_root}",
        f"-Dd4j.dir.projects={_d4j_projects_dir(defects4j_root)}",
        f"-Dd4j.dir.lib.testgen.rt={runtime_override_dir}",
        f"-Dbasedir={checkout_dir}",
        f"-Dd4j.test.dir={staged_tests_src_dir}",
        f"-Dd4j.test.include={selector_hint}",
        f"-DOUTFILE={result_file}",
        "run.gen.tests",
    ]
    test_started = time.perf_counter()
    try:
        run_completed = _run(run_cmd, cwd=checkout_dir, env=env, timeout_seconds=timeout_seconds)
        timed_out = False
    except subprocess.TimeoutExpired as exc:
        run_completed = subprocess.CompletedProcess(run_cmd, returncode=124, stdout=exc.stdout or "", stderr=exc.stderr or "")
        timed_out = True

    failing_text = result_file.read_text(encoding="utf-8", errors="replace") if result_file.exists() else ""
    failing_count = 0
    for line in failing_text.splitlines():
        line = line.strip()
        if not line or line.startswith("---"):
            continue
        failing_count += 1
    test_status = "timeout" if timed_out else ("failed" if failing_count > 0 else ("passed" if run_completed.returncode == 0 else "failed"))
    test_result = {
        "name": "run_ext_tests",
        "status": test_status,
        "command": run_cmd,
        "cwd": str(checkout_dir),
        "returncode": None if timed_out else int(run_completed.returncode),
        "stdout_excerpt": str(run_completed.stdout or "")[-4000:],
        "stderr_excerpt": str(run_completed.stderr or "")[-4000:],
        "duration_seconds": round(time.perf_counter() - test_started, 4),
        "failing_tests_text": failing_text[-8000:],
        "metadata": {
            "selector_hint": selector_hint,
            "failing_tests_count": failing_count,
            "timeout_seconds": timeout_seconds,
            "timed_out": timed_out,
            "timeout_scope": "process_group" if timed_out else "external_suite_ant",
            "timeout_cleanup_ok": True,
            "timeout_kill_strategy": "process_group_sigkill" if timed_out else "",
        },
    }
    return {
        "suite_copy": suite_copy,
        "compile_gate": compile_result,
        "test_gate": test_result,
    }


def run_evosuite_baseline(
    *,
    experiment_root: Path,
    instance_id: str,
    target_handle: dict[str, Any],
    fixed_workspace_dir: str | Path,
    defects4j_root: str | Path,
    search_budget: int = 60,
    seed: int = 1,
    timeout_seconds: int = 180,
    workspace_root: str | Path | None = None,
) -> tuple[dict[str, Any], Path]:
    ready = ensure_evosuite_ready(defects4j_root)
    if ready.get("status") != "ready":
        raise RuntimeError(f"evosuite_not_ready:{ready.get('missing')}")

    project, bug_id = parse_defects4j_instance(instance_id)
    method_slug = safe_fs_name(str(target_handle.get("method_target_id") or "unknown_target"))
    suite_dir = experiment_root / safe_fs_name(instance_id) / "tester" / method_slug / "evosuite"
    gen_dir = suite_dir / "generated_suite"
    ensure_dir(gen_dir)

    fixed_workspace = Path(fixed_workspace_dir)
    if workspace_root:
        fixed_workspace = Path(workspace_root).expanduser().resolve() / "evosuite" / "project_workspace"
        fixed_workspace.parent.mkdir(parents=True, exist_ok=True)
        copy_workspace_tree(Path(fixed_workspace_dir), fixed_workspace)
    class_name = str(target_handle.get("class_name") or "").strip()
    if not class_name:
        raise RuntimeError("evosuite_target_class_missing")

    compile_cp_raw = _export_property(defects4j_root=defects4j_root, checkout_dir=fixed_workspace, prop="cp.compile")
    compile_cp = _clean_classpath(compile_cp_raw)
    if not compile_cp:
        raise RuntimeError("evosuite_compile_classpath_empty")
    symbol_resolution = _resolve_evosuite_target_symbols(
        checkout_dir=fixed_workspace,
        compile_classpath=compile_cp,
        target_handle=target_handle,
    )
    resolved_class_name = str(symbol_resolution.get("resolved_class_name") or class_name)
    target_method_descriptor = str(symbol_resolution.get("resolved_method_descriptor") or _build_target_method_descriptor(target_handle))

    config_default = Path(defects4j_root) / "framework" / "lib" / "test_generation" / "bin" / "evosuite.config.default"
    extra_args: list[str] = []
    if config_default.exists():
        for line in config_default.read_text(encoding="utf-8", errors="replace").splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            extra_args.extend(shlex.split(stripped))

    cmd = [
        "java",
        "-cp",
        str(_evosuite_jar(defects4j_root)),
        "org.evosuite.EvoSuite",
        "-class",
        resolved_class_name,
        "-projectCP",
        compile_cp,
        "-seed",
        str(int(seed)),
        f"-Dsearch_budget={int(search_budget)}",
        f"-Dassertion_timeout={int(search_budget)}",
        f"-Dtest_dir={gen_dir}",
        # EvoSuite 1.1.0 treats descriptor-only -Dtarget_method values as an
        # empty goal filter. Generate at class granularity, then evaluate only
        # the target method with the unified method-level metrics collector.
        *extra_args,
    ]
    env = build_gate_env({})
    env["BUGFORGE_DEFECTS4J_ROOT"] = str(defects4j_root)
    started = time.perf_counter()
    completed = _run(cmd, cwd=fixed_workspace, env=env, timeout_seconds=timeout_seconds)
    generation_duration = round(time.perf_counter() - started, 4)

    generated_files = [str(path) for path in sorted(gen_dir.rglob("*.java"))]
    estest_files = [path for path in generated_files if path.endswith("_ESTest.java")]
    real_estest_files = _filter_real_evosuite_tests(estest_files)
    real_test_count = sum(_evosuite_real_test_count(path) for path in real_estest_files)
    status = "generated" if real_estest_files else ("tool_failed" if completed.returncode != 0 else "generated_no_tests")
    stdout_excerpt = str(completed.stdout or "")[-12000:]
    stderr_excerpt = str(completed.stderr or "")[-12000:]
    parsed_metrics = _parse_evosuite_stdout_metrics(str(completed.stdout or ""))
    target_scoped_mutation: dict[str, Any] = {
        "status": "skipped_unified_evaluation_only",
        "target_scope": _target_scope_payload(target_handle),
        "reason": "EvoSuite baseline only generates tests; coverage and mutation metrics are collected by target_metrics_collection.",
    }
    mutation_analysis_duration = 0.0
    total_duration = round(generation_duration + mutation_analysis_duration, 4)
    mutation_payload = dict(target_scoped_mutation.get("mutation") or {})

    result = {
        "schema_version": "bugforge.evosuite.generation_result.v1",
        "project": project,
        "bug_id": bug_id,
        "instance_id": instance_id,
        "target_handle": dict(target_handle or {}),
        "target_class": resolved_class_name,
        "original_target_class": class_name,
        "target_method_descriptor": target_method_descriptor,
        "target_method_focus_applied": False,
        "target_method_focus_policy": "class_level_generation_method_level_evaluation",
        "target_symbol_resolution": symbol_resolution,
        "command": cmd,
        "returncode": int(completed.returncode),
        "stdout_excerpt": stdout_excerpt,
        "stderr_excerpt": stderr_excerpt,
        "duration_seconds": total_duration,
        "generation_duration_seconds": generation_duration,
        "target_scope_analysis_duration_seconds": mutation_analysis_duration,
        "search_budget": int(search_budget),
        "seed": int(seed),
        "generated_suite_dir": str(gen_dir),
        "generated_files": generated_files,
        "generated_estest_files": estest_files,
        "real_generated_estest_files": real_estest_files,
        "real_generated_test_count": real_test_count,
        "evosuite_reported_metrics": parsed_metrics,
        "target_method_branch_goal_count": int(parsed_metrics.get("class_branch_total_goals") or 0),
        "target_method_branch_covered_goals": int(parsed_metrics.get("class_branch_covered_goals") or 0),
        "target_method_branch_coverage": round(float(parsed_metrics.get("class_branch_coverage_percent") or 0) / 100.0, 4),
        "target_method_mutation_analysis": target_scoped_mutation,
        "target_method_mutants_generated": int(mutation_payload.get("mutants_generated") or 0),
        "target_method_mutants_covered": int(mutation_payload.get("mutants_covered") or 0),
        "target_method_mutants_killed": int(mutation_payload.get("mutants_killed") or 0),
        "target_method_mutants_live": int(mutation_payload.get("mutants_live") or 0),
        "target_method_mutation_score_covered": float(mutation_payload.get("mutation_score_covered") or 0.0),
        "target_method_mutation_score_generated": float(mutation_payload.get("mutation_score_generated") or 0.0),
        "status": status,
        "generated_at": now_iso(),
    }
    result_path = suite_dir / "evosuite_generation_result.json"
    write_json(result_path, result)
    if status == "tool_failed":
        raise RuntimeError(f"EvoSuite exited with {completed.returncode}. See {result_path}")

    final_suite_path = real_estest_files[0] if real_estest_files else ""
    tester_result = {
        "schema_version": "bugforge.tester.single_suite_run.v1",
        "status": "baseline_only_completed" if final_suite_path else "failed",
        "final_status": "baseline_only_completed" if final_suite_path else "failed",
        "target_handle": dict(target_handle or {}),
        "final_test_suite_path": final_suite_path,
        "plan_traces_path": "",
        "variant_results": [],
        "variant_outcome_summary": {},
        "artifacts": {
            "evosuite_generation_result_path": str(result_path),
            "generated_suite_dir": str(gen_dir) if final_suite_path else "",
        },
        "stage_timings": {
            "baseline_tester_generation": {
                "status": "passed" if final_suite_path else "failed",
                "duration_seconds": total_duration,
                "mode": "evosuite_generation",
            },
            "tester_strengthening": {
                "status": "skipped",
                "duration_seconds": 0.0,
                "mode": "not_applicable",
            },
            "mutation_guided_strengthening": {
                "status": "skipped",
                "duration_seconds": 0.0,
                "mode": "not_applicable",
            },
        },
        "generated_at": now_iso(),
    }
    tester_result_path = suite_dir / "tester_run_result.json"
    write_json(tester_result_path, tester_result)
    return tester_result, tester_result_path


def run_evosuite_fixed_buggy_evaluation(
    *,
    experiment_root: Path,
    method: str,
    project: str,
    instance_id: str,
    method_target_id: str,
    generated_suite_dir: str | Path,
    fixed_workspace_dir: str | Path,
    buggy_workspace_dir: str | Path,
    defects4j_root: str | Path,
    recorder: Any,
    timeout_seconds: int = 120,
    target_metrics_path: str = "",
    target_metrics_summary: dict[str, Any] | None = None,
) -> dict[str, Any]:
    from support.defects4j_evaluation import classify_evaluation

    instance_slug = safe_fs_name(instance_id)
    method_slug = safe_fs_name(method_target_id)
    run_dir = experiment_root / "runs" / method / instance_slug / method_slug
    evaluation_dir = run_dir / "evaluation"
    ensure_dir(evaluation_dir)

    generated_suite_path = Path(generated_suite_dir)
    fixed_workspace = Path(fixed_workspace_dir)
    buggy_workspace = Path(buggy_workspace_dir)

    with recorder.stage("fixed_eval_gate") as state:
        fixed_eval = compile_and_run_external_suite(
            defects4j_root=defects4j_root,
            checkout_dir=fixed_workspace,
            generated_suite_dir=generated_suite_path,
            timeout_seconds=timeout_seconds,
        )
        fixed_compile_gate = dict(fixed_eval.get("compile_gate") or {})
        fixed_test_gate = dict(fixed_eval.get("test_gate") or {})
        state["status"] = "passed" if fixed_compile_gate.get("status") == "passed" and fixed_test_gate.get("status") == "passed" else "failed"
    fixed_gate_payload = {
        "schema_version": "bugforge.experiment_3_1.eval_gate.external_suite.v1",
        "side": "fixed",
        "workspace_dir": str(fixed_workspace),
        "generated_suite_dir": str(generated_suite_path),
        "suite_copy": fixed_eval.get("suite_copy") or {},
        "compile_gate": fixed_compile_gate,
        "test_gate": fixed_test_gate,
        "generated_at": now_iso(),
    }
    fixed_gate_path = evaluation_dir / "fixed_eval_gate.json"
    write_json(fixed_gate_path, fixed_gate_payload)

    with recorder.stage("buggy_eval_gate") as state:
        buggy_eval = compile_and_run_external_suite(
            defects4j_root=defects4j_root,
            checkout_dir=buggy_workspace,
            generated_suite_dir=generated_suite_path,
            timeout_seconds=timeout_seconds,
        )
        buggy_compile_gate = dict(buggy_eval.get("compile_gate") or {})
        buggy_test_gate = dict(buggy_eval.get("test_gate") or {})
        state["status"] = "passed" if buggy_compile_gate.get("status") == "passed" else "failed"
    buggy_gate_payload = {
        "schema_version": "bugforge.experiment_3_1.eval_gate.external_suite.v1",
        "side": "buggy",
        "workspace_dir": str(buggy_workspace),
        "generated_suite_dir": str(generated_suite_path),
        "suite_copy": buggy_eval.get("suite_copy") or {},
        "compile_gate": buggy_compile_gate,
        "test_gate": buggy_test_gate,
        "generated_at": now_iso(),
    }
    buggy_gate_path = evaluation_dir / "buggy_eval_gate.json"
    write_json(buggy_gate_path, buggy_gate_payload)

    strict_detected, failure_class = classify_evaluation(
        fixed_compile_gate=fixed_compile_gate,
        fixed_test_gate=fixed_test_gate,
        buggy_compile_gate=buggy_compile_gate,
        buggy_test_gate=buggy_test_gate,
    )
    result = {
        "schema_version": "bugforge.experiment_3_1.evaluation_result.external_suite.v1",
        "method": method,
        "project": project,
        "instance_id": instance_id,
        "method_target_id": method_target_id,
        "generated_suite_dir": str(generated_suite_path),
        "fixed_compile_status": str(fixed_compile_gate.get("status") or "not_run"),
        "fixed_test_status": str(fixed_test_gate.get("status") or "not_run"),
        "buggy_compile_status": str(buggy_compile_gate.get("status") or "not_run"),
        "buggy_test_status": str(buggy_test_gate.get("status") or "not_run"),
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

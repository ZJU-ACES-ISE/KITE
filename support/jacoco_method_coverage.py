from __future__ import annotations
import os

import errno
import hashlib
import json
import tempfile
from pathlib import Path
from typing import Any

from agent.injector.executor.compile_gate import build_gate_env, run_gate
from agent.tester.baseline_runner import _selectors_for_source

from support.java_build import (
    _ant_env,
    _d4j_build_file,
    _d4j_projects_dir,
    _export_property,
    _major_ant_bin,
)
from support.run_metrics import ensure_dir, write_json
from support.method_level_mutation_scope import _signature_parts, build_target_scope


CODE_ROOT = Path(__file__).resolve().parent.parent


def _suite_source_metadata(source_text: str, fallback_class_name: str) -> tuple[str, str, str]:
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


def _extract_method_name(signature: str) -> str:
    return _signature_parts(signature)[0]


def _target_probe_spec(target_handle: dict[str, Any]) -> dict[str, Any]:
    signature = str(target_handle.get("method_signature") or "")
    scope = build_target_scope(
        target_class_name=str(target_handle.get("class_name") or ""),
        target_method_signature=signature,
        target_start_line=int(target_handle.get("start_line") or 0),
        target_end_line=int(target_handle.get("end_line") or 0),
    ) or {}
    name = str(scope.get("method_name") or "")
    return {"method_name": name, "param_types": list(scope.get("param_types") or []),
            "params_known": bool(scope.get("parameter_types_known"))}


def _resolve_tests_root(defects4j_root: str | Path, workspace_dir: Path) -> Path:
    workspace_dir = Path(workspace_dir).expanduser().resolve()
    defects4j_root = Path(defects4j_root).expanduser().resolve()
    tests_root = str(_export_property(defects4j_root=defects4j_root, checkout_dir=workspace_dir, prop="dir.src.tests") or "").strip()
    if not tests_root:
        raise RuntimeError("dir_src_tests_export_missing")
    tests_root_path = Path(tests_root)
    if tests_root_path.is_absolute():
        return tests_root_path
    return workspace_dir / ".bugforge_target_metrics_tests" / tests_root_path


def stage_internal_suite_source(
    *,
    workspace_dir: Path,
    defects4j_root: str | Path,
    source_text: str,
    fallback_class_name: str,
) -> dict[str, Any]:
    workspace_dir = Path(workspace_dir).expanduser().resolve()
    defects4j_root = Path(defects4j_root).expanduser().resolve()
    tests_root = _resolve_tests_root(defects4j_root, workspace_dir)
    package_name, simple_class_name, fqcn = _suite_source_metadata(source_text, fallback_class_name)
    package_path = package_name.replace(".", "/") if package_name else ""
    relative_under_tests = f"{package_path}/{simple_class_name}.java" if package_path else f"{simple_class_name}.java"
    staged_path = tests_root / relative_under_tests
    staged_path.parent.mkdir(parents=True, exist_ok=True)
    staged_path.write_text(source_text, encoding="utf-8")
    selector_candidates = [str(item).strip() for item in _selectors_for_source(source_text, "") if str(item).strip()]
    return {
        "tests_src_dir": str(tests_root),
        "include_pattern": f"**/{simple_class_name}.java",
        "selector_candidates": selector_candidates,
        "fqcn": fqcn,
        "staged_test_path": str(staged_path),
        "staged_test_relative_under_tests": relative_under_tests,
    }


def _find_jar(path_glob: str) -> str:
    matches = sorted(CODE_ROOT.parent.glob(path_glob))
    if not matches:
        raise RuntimeError(f"jar_not_found:{path_glob}")
    return str(matches[-1])


def _jacoco_paths() -> dict[str, str]:
    m2 = Path(os.environ.get("M2_REPO", str(Path.home() / ".m2/repository")))
    def pick(pattern: str) -> str:
        matches = sorted(m2.glob(pattern))
        if not matches:
            raise RuntimeError(f"dependency_not_found:{pattern}")
        return str(matches[-1])
    return {
        "agent": pick("org/jacoco/org.jacoco.agent/*/org.jacoco.agent-*-runtime.jar"),
        "core": pick("org/jacoco/org.jacoco.core/*/org.jacoco.core-*.jar"),
        "asm": pick("org/ow2/asm/asm/*/asm-*.jar"),
        "asm_commons": pick("org/ow2/asm/asm-commons/*/asm-commons-*.jar"),
        "asm_tree": pick("org/ow2/asm/asm-tree/*/asm-tree-*.jar"),
    }


def _ensure_probe_compiled() -> tuple[Path, str]:
    helper_source = CODE_ROOT / "support" / "java" / "MethodCoverageProbe.java"
    if not helper_source.exists():
        raise RuntimeError(f"jacoco_probe_source_missing:{helper_source}")
    jars = _jacoco_paths()
    compile_cp = ":".join([jars["core"], jars["asm"], jars["asm_commons"], jars["asm_tree"]])
    # Published directories are immutable: javac must never truncate a class
    # while another job's JVM is loading it.
    cache_key = hashlib.sha256(helper_source.read_bytes())
    cache_key.update(b"release=11")
    for jar in (jars["core"], jars["asm"], jars["asm_commons"], jars["asm_tree"]):
        jar_path = Path(jar)
        cache_key.update(str(jar_path.resolve()).encode("utf-8"))
        cache_key.update(str((jar_path.stat().st_size, jar_path.stat().st_mtime_ns)).encode("ascii"))
    cache_root = CODE_ROOT / "output" / "cache" / "jacoco_method_probe"
    ensure_dir(cache_root)
    class_dir = cache_root / cache_key.hexdigest()[:24]
    class_file = class_dir / "MethodCoverageProbe.class"
    if not class_file.exists():
        with tempfile.TemporaryDirectory(prefix=".compile-", dir=cache_root) as temporary_dir:
            build_dir = Path(temporary_dir) / "classes"
            ensure_dir(build_dir)
            gate = run_gate(
                "compile_jacoco_method_probe",
                ["/usr/bin/javac", "--release", "11", "-cp", compile_cp,
                 "-d", str(build_dir), str(helper_source)],
                cwd=CODE_ROOT,
                env=build_gate_env({}),
                timeout_seconds=120,
            ).to_dict()
            if str(gate.get("status") or "") != "passed":
                raise RuntimeError(f"jacoco_probe_compile_failed:{gate}")
            if not (build_dir / "MethodCoverageProbe.class").is_file():
                raise RuntimeError("jacoco_probe_compile_missing_class")
            try:
                build_dir.rename(class_dir)
            except OSError as exc:
                # A competing compiler may have published the complete build.
                if exc.errno not in (errno.EEXIST, errno.ENOTEMPTY) or not class_file.is_file():
                    raise
    runtime_cp = ":".join([str(class_dir), jars["core"], jars["asm"], jars["asm_commons"], jars["asm_tree"]])
    return class_dir, runtime_cp


def run_jacoco_generated_suite_coverage(
    *,
    workspace_dir: Path,
    tests_src_dir: str,
    include_pattern: str,
    defects4j_root: str | Path,
    target_handle: dict[str, Any],
    output_dir: Path,
    runtime_override_dir: Path | None = None,
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    workspace_dir = Path(workspace_dir).expanduser().resolve()
    defects4j_root = Path(defects4j_root).expanduser().resolve()
    output_dir = Path(output_dir).expanduser().resolve()
    if runtime_override_dir is not None:
        runtime_override_dir = Path(runtime_override_dir).expanduser()
        if not runtime_override_dir.is_absolute():
            runtime_override_dir = (workspace_dir / runtime_override_dir).resolve()
        else:
            runtime_override_dir = runtime_override_dir.resolve()
    tests_src_path = Path(tests_src_dir).expanduser()
    if not tests_src_path.is_absolute():
        tests_src_path = (workspace_dir / tests_src_path).resolve()
    tests_src_path = tests_src_path.resolve()
    ant = str(_major_ant_bin(defects4j_root))
    build_file = str(_d4j_build_file(defects4j_root))
    env = _ant_env(defects4j_root)
    env["D4J_HOME"] = str(defects4j_root)
    env["TESTGEN_LIB_DIR"] = str(Path(defects4j_root) / "framework" / "lib" / "test_generation" / "generation")
    env["TESTGEN_BIN_DIR"] = str(Path(defects4j_root) / "framework" / "lib" / "test_generation" / "bin")
    result_file = workspace_dir / "failing_tests.generated"
    jacoco_exec = output_dir / "jacoco.exec"
    helper_output = output_dir / "jacoco_method_coverage.json"
    ensure_dir(output_dir)
    if result_file.exists():
        result_file.unlink()
    if jacoco_exec.exists():
        jacoco_exec.unlink()
    if helper_output.exists():
        helper_output.unlink()

    base_cmd = [
        ant,
        "-f",
        build_file,
        f"-Dd4j.home={defects4j_root}",
        f"-Dd4j.dir.projects={_d4j_projects_dir(defects4j_root)}",
        f"-Dbasedir={workspace_dir}",
        f"-Dd4j.test.dir={tests_src_path}",
        f"-Dd4j.test.include={include_pattern}",
        f"-DOUTFILE={result_file}",
    ]
    if runtime_override_dir is not None:
        base_cmd.append(f"-Dd4j.dir.lib.testgen.rt={runtime_override_dir}")

    compile_gate = run_gate(
        "target_metrics_compile_gen_tests",
        [*base_cmd, "compile.gen.tests"],
        cwd=workspace_dir,
        env=env,
    ).to_dict()
    metadata: dict[str, Any] = {
        "compile_gate": compile_gate,
        "tests_src_dir": str(tests_src_path),
        "include_pattern": include_pattern,
        "runtime_override_dir": str(runtime_override_dir) if runtime_override_dir else "",
    }
    if str(compile_gate.get("status") or "") != "passed":
        return None, metadata

    jars = _jacoco_paths()
    # Do not pass a JaCoCo includes filter here. EvoSuite executes the SUT
    # through its own instrumenting class loader; package/class filters can
    # prevent those dynamically loaded classes from being recorded at all.
    # The final metric is still restricted to the target method by
    # MethodCoverageProbe, so collection is broader but reporting is not.
    java_tool_options = str(env.get("JAVA_TOOL_OPTIONS") or "").strip()
    jacoco_opt = f"-javaagent:{jars['agent']}=destfile={jacoco_exec},append=true,dumponexit=true"
    env_with_agent = dict(env)
    env_with_agent["JAVA_TOOL_OPTIONS"] = (java_tool_options + " " + jacoco_opt).strip()
    metadata["jacoco_collection_filter"] = "none"
    metadata["jacoco_collection_filter_reason"] = "evosuite_classloader_requires_unfiltered_agent_collection"

    test_gate = run_gate(
        "target_metrics_run_gen_tests_jacoco",
        [*base_cmd, "run.gen.tests"],
        cwd=workspace_dir,
        env=env_with_agent,
        timeout_seconds=180,
    ).to_dict()
    metadata["test_gate"] = test_gate
    metadata["jacoco_exec_path"] = str(jacoco_exec)
    if str(test_gate.get("status") or "") != "passed" or not jacoco_exec.exists():
        return None, metadata

    classes_dir = str(_export_property(defects4j_root=defects4j_root, checkout_dir=workspace_dir, prop="dir.bin.classes") or "").strip()
    if not classes_dir:
        raise RuntimeError("dir_bin_classes_export_missing")
    classes_dir_path = Path(classes_dir)
    if not classes_dir_path.is_absolute():
        classes_dir_path = workspace_dir / classes_dir_path
    metadata["classes_dir"] = str(classes_dir_path)

    _class_dir, runtime_cp = _ensure_probe_compiled()
    probe_spec = _target_probe_spec(target_handle)
    helper_gate = run_gate(
        "jacoco_method_probe",
        [
            "/usr/bin/java",
            "-cp",
            runtime_cp,
            "MethodCoverageProbe",
            "--exec-file",
            str(jacoco_exec),
            "--class-dir",
            str(classes_dir_path),
            "--target-class",
            str(target_handle.get("class_name") or ""),
            "--target-method",
            probe_spec["method_name"],
            "--target-source-file",
            str(target_handle.get("file_path") or ""),
            "--target-method-params",
            ",".join(probe_spec["param_types"]),
            "--target-params-known",
            str(probe_spec["params_known"]).lower(),
            "--target-start-line",
            str(int(target_handle.get("start_line") or 0)),
            "--target-end-line",
            str(int(target_handle.get("end_line") or 0)),
            "--output",
            str(helper_output),
        ],
        cwd=workspace_dir,
        env=build_gate_env({}),
        timeout_seconds=120,
    ).to_dict()
    metadata["helper_gate"] = helper_gate
    metadata["helper_output"] = str(helper_output)
    if str(helper_gate.get("status") or "") != "passed" or not helper_output.exists():
        return None, metadata

    payload = json.loads(helper_output.read_text(encoding="utf-8"))
    payload["measurement_backend"] = "jacoco_method_probe"
    payload["jacoco_exec_path"] = str(jacoco_exec)
    payload["classes_dir"] = str(classes_dir_path)
    write_json(output_dir / "jacoco_measurement_meta.json", metadata)
    return payload, metadata

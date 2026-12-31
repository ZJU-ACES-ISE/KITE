from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from skill_library_v2.java_ast_primary import (
    _java_ast_environment,
    _resolve_java_ast_executable,
    resolve_executable,
)


RESOLVER_ROOT = Path(__file__).resolve().parent / "java" / "chatunitest_context_resolver"
RESOLVER_JAR = RESOLVER_ROOT / "target" / "chatunitest-context-resolver.jar"
BUILD_MARKER = RESOLVER_ROOT / "target" / ".built_successfully"


def ensure_chatunitest_context_resolver() -> Path:
    source_paths = [
        path for path in RESOLVER_ROOT.rglob("*")
        if path.is_file() and path.suffix in {".java", ".xml"}
    ]
    latest_source_mtime = max((path.stat().st_mtime for path in source_paths), default=0.0)
    if (
        RESOLVER_JAR.exists()
        and BUILD_MARKER.exists()
        and RESOLVER_JAR.stat().st_mtime >= latest_source_mtime
        and BUILD_MARKER.stat().st_mtime >= latest_source_mtime
    ):
        return RESOLVER_JAR

    java_env = _java_ast_environment()
    maven = shutil.which("mvn")
    if not maven:
        try:
            maven = resolve_executable("mvn", "MAVEN_HOME", "bin/mvn")
        except RuntimeError as exc:
            raise RuntimeError("Unable to resolve Maven executable for ChatUniTest symbol resolver.") from exc
    completed = subprocess.run(
        [maven, "-q", "-DskipTests", "package"],
        cwd=str(RESOLVER_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=java_env,
        check=False,
    )
    if completed.returncode != 0 or not RESOLVER_JAR.exists():
        detail = completed.stderr.strip() or completed.stdout.strip()
        raise RuntimeError(f"Failed to build ChatUniTest symbol resolver.\n{detail}")
    BUILD_MARKER.parent.mkdir(parents=True, exist_ok=True)
    BUILD_MARKER.write_text("ok\n", encoding="utf-8")
    return RESOLVER_JAR


def run_chatunitest_dependency_resolution(
    source_path: str | Path,
    *,
    target_class_name: str,
    target_method_name: str,
    target_start_line: int,
    classpath_entries: list[str | Path] | None = None,
    source_roots: list[str | Path] | None = None,
) -> dict[str, Any]:
    jar_path = ensure_chatunitest_context_resolver()
    java_env = _java_ast_environment()
    java_executable = _resolve_java_ast_executable("java", java_env)
    request = {
        "sourcePath": str(Path(source_path).resolve()),
        "targetClassName": str(target_class_name or ""),
        "targetMethodName": str(target_method_name or ""),
        "targetStartLine": max(int(target_start_line or 0), 0),
        "classpathEntries": [str(Path(item).resolve()) for item in classpath_entries or []],
        "sourceRoots": [str(Path(item).resolve()) for item in source_roots or []],
    }
    with tempfile.TemporaryDirectory(prefix="bugforge_chatunitest_symbol_") as temp_dir:
        request_path = Path(temp_dir) / "request.json"
        request_path.write_text(json.dumps(request, ensure_ascii=False), encoding="utf-8")
        completed = subprocess.run(
            [java_executable, "-jar", str(jar_path), str(request_path)],
            cwd=str(RESOLVER_ROOT),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=java_env,
            check=False,
        )
    if completed.returncode != 0:
        detail = completed.stderr.strip() or completed.stdout.strip()
        raise RuntimeError(f"ChatUniTest dependency resolution failed.\n{detail}")
    try:
        result = json.loads(completed.stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError("ChatUniTest dependency resolver returned invalid JSON.") from exc
    if not isinstance(result, dict) or str(result.get("status") or "") != "resolved":
        raise RuntimeError(f"ChatUniTest dependency resolver returned invalid result: {result!r}")
    return result


def defects4j_chatunitest_build_paths(record: dict[str, Any], output_root: str | Path) -> dict[str, Any]:
    # This adapter is only used by the ChatUniTest prompt path.
    from support.defects4j_context import (
        make_stage_config,
        materialize_defects4j_fixed_checkout,
        parse_bug_id,
        resolve_defects4j_command,
        resolve_framework_project_dir,
    )

    root = Path(output_root).resolve()
    project = str(record.get("project_id") or "project")
    bug_id = str(record.get("dataset_bug_id") or record.get("bug_id") or parse_bug_id(record) or "bug")
    checkout_record = dict(record)
    checkout_record["dataset_bug_id"] = bug_id
    checkout = materialize_defects4j_fixed_checkout(checkout_record, root)
    if checkout is None:
        raise RuntimeError(f"chatunitest_fixed_checkout_unavailable:{project}:{bug_id}")
    checkout = Path(checkout).resolve()

    metadata_path = root / "_cache" / "chatunitest_build_metadata" / f"{project}_{bug_id}.json"
    if metadata_path.is_file():
        try:
            cached = json.loads(metadata_path.read_text(encoding="utf-8"))
            if Path(str(cached.get("checkout_dir") or "")).resolve() == checkout:
                roots = [Path(item) for item in cached.get("source_roots") or []]
                cp_entries = [Path(item) for item in cached.get("classpath_entries") or []]
                if roots and all(path.is_dir() for path in roots) and all(path.exists() for path in cp_entries):
                    return cached
        except Exception:
            pass

    stage_config = make_stage_config()
    framework_project_dir = resolve_framework_project_dir(record)
    command = resolve_defects4j_command(framework_project_dir, stage_config)
    if not command:
        raise RuntimeError("chatunitest_defects4j_command_unavailable")

    env = os.environ.copy()
    defects4j_root = str(stage_config.get("defects4j_root") or "").strip()
    if defects4j_root:
        env["BUGFORGE_DEFECTS4J_ROOT"] = defects4j_root

    def export_property(name: str) -> str:
        completed = subprocess.run(
            [*command, "export", "-p", name, "-w", str(checkout)],
            cwd=str(checkout),
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        if completed.returncode != 0:
            detail = completed.stderr.strip() or completed.stdout.strip()
            raise RuntimeError(f"chatunitest_defects4j_export_failed:{name}:{detail[:500]}")
        return next((line.strip() for line in reversed(completed.stdout.splitlines()) if line.strip()), "")

    raw_classpath = export_property("cp.compile")
    raw_source_roots = export_property("dir.src.classes")
    source_roots = []
    for item in raw_source_roots.split(os.pathsep):
        token = item.strip()
        if not token:
            continue
        path = Path(token)
        if not path.is_absolute():
            path = checkout / path
        if path.is_dir():
            source_roots.append(str(path.resolve()))
    classpath_entries = []
    for item in raw_classpath.split(os.pathsep):
        token = item.strip()
        if not token:
            continue
        path = Path(token)
        if not path.is_absolute():
            path = checkout / path
        if path.exists():
            classpath_entries.append(str(path.resolve()))
    if not source_roots:
        raise RuntimeError(f"chatunitest_source_roots_empty:{project}:{bug_id}:{raw_source_roots}")

    metadata = {
        "status": "ready",
        "checkout_dir": str(checkout),
        "source_roots": list(dict.fromkeys(source_roots)),
        "classpath_entries": list(dict.fromkeys(classpath_entries)),
        "raw_cp_compile": raw_classpath,
        "raw_dir_src_classes": raw_source_roots,
    }
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return metadata

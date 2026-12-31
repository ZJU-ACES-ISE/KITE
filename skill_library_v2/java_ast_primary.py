from __future__ import annotations

import json
import os
import shutil
import subprocess
from hashlib import sha1
from pathlib import Path
from typing import Any

if __package__:
    from .common import CODE_ROOT, ensure_dir, write_json
else:
    from common import CODE_ROOT, ensure_dir, write_json


JAVA_AST_ROOT = Path(__file__).resolve().parent / "java_ast_primary"
JAVA_AST_TARGET = JAVA_AST_ROOT / "target"
JAVA_AST_JAR = JAVA_AST_TARGET / "java-ast-primary-1.0-SNAPSHOT.jar"
JAVA_AST_BUILD_MARKER = JAVA_AST_TARGET / ".built_successfully"
JAVA_AST_CACHE = CODE_ROOT / "offline_data" / "skill_library_v2" / "cache" / "java_ast_primary"


def _java_ast_environment() -> dict[str, str]:
    env = os.environ.copy()
    java_home = str(env.get("BUGFORGE_JAVA_AST_JAVA_HOME") or "").strip()
    if java_home:
        java_home_path = Path(java_home).expanduser()
        if not java_home_path.is_dir():
            raise RuntimeError(f"BUGFORGE_JAVA_AST_JAVA_HOME_not_found:{java_home_path}")
        env["JAVA_HOME"] = str(java_home_path)
        java_bin = java_home_path / "bin"
        env["PATH"] = str(java_bin) + os.pathsep + str(env.get("PATH") or "")
    return env


def _resolve_java_ast_executable(base_name: str, env: dict[str, str]) -> str:
    java_home = str(env.get("BUGFORGE_JAVA_AST_JAVA_HOME") or "").strip()
    if java_home:
        executable_name = base_name
        if os.name == "nt" and executable_name == "java":
            executable_name = "java.exe"
        candidate = Path(java_home).expanduser() / "bin" / executable_name
        if candidate.is_file():
            return str(candidate)
    return resolve_executable(base_name, "JAVA_HOME", f"bin/{base_name}")


def _prefer_windows(*names: str) -> tuple[str, ...]:
    if os.name == "nt":
        return tuple(names)
    return tuple(reversed(names))


def _candidate_suffixes(home_suffix: str | None) -> list[str]:
    if not home_suffix:
        return []
    suffix = home_suffix.replace("\\", "/").strip("/")
    if not suffix:
        return []
    if suffix.endswith(".cmd"):
        alt = suffix[: -len(".cmd")]
        return unique_suffixes([suffix, alt] if alt else [suffix])
    if suffix.endswith(".exe"):
        alt = suffix[: -len(".exe")]
        return unique_suffixes([suffix, alt] if alt else [suffix])
    return [suffix]


def unique_suffixes(items: list[str]) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for item in items:
        normalized = item.replace("\\", "/").strip("/")
        if not normalized or normalized in seen:
            continue
        seen.add(normalized)
        ordered.append(normalized)
    return ordered


def resolve_executable(base_name: str, env_home: str | None = None, home_suffix: str | None = None) -> str:
    candidate = shutil.which(base_name)
    if candidate:
        return candidate
    if base_name.endswith(".cmd") or base_name.endswith(".exe"):
        alternate = base_name.rsplit(".", 1)[0]
        candidate = shutil.which(alternate)
        if candidate:
            return candidate
    if env_home and home_suffix:
        home = os.getenv(env_home)
        if home:
            home_path = Path(home)
            for suffix in _candidate_suffixes(home_suffix):
                executable = home_path / suffix
                if executable.exists():
                    return str(executable)
    raise RuntimeError(f"Unable to resolve executable: {base_name}")


def java_ast_build_is_fresh() -> bool:
    if not JAVA_AST_JAR.exists() or not JAVA_AST_BUILD_MARKER.exists():
        return False
    latest_source_mtime = max(
        (
            path.stat().st_mtime
            for path in JAVA_AST_ROOT.rglob("*")
            if path.is_file() and path.name.endswith((".java", ".xml"))
        ),
        default=0.0,
    )
    jar_mtime = JAVA_AST_JAR.stat().st_mtime
    marker_mtime = JAVA_AST_BUILD_MARKER.stat().st_mtime
    return jar_mtime >= latest_source_mtime and marker_mtime >= latest_source_mtime


def ensure_java_ast_tool() -> Path:
    if java_ast_build_is_fresh():
        return JAVA_AST_JAR

    java_env = _java_ast_environment()
    ensure_dir(JAVA_AST_CACHE)
    maven_executable = None
    for name in _prefer_windows("mvn.cmd", "mvn"):
        try:
            maven_executable = resolve_executable(name, "MAVEN_HOME", f"bin/{name}")
            break
        except RuntimeError:
            continue
    if not maven_executable:
        raise RuntimeError("Unable to resolve Maven executable: mvn")
    completed = subprocess.run(
        [maven_executable, "-q", "-DskipTests", "package"],
        cwd=str(JAVA_AST_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=java_env,
        check=False,
    )
    if completed.returncode != 0 or not JAVA_AST_JAR.exists():
        stderr = completed.stderr.strip() or completed.stdout.strip()
        raise RuntimeError(f"Failed to build java_ast_primary helper.\n{stderr}")
    JAVA_AST_BUILD_MARKER.write_text("ok\n", encoding="utf-8")
    return JAVA_AST_JAR


def run_java_ast_request(payload: dict[str, Any]) -> dict[str, Any]:
    java_env = _java_ast_environment()
    jar_path = ensure_java_ast_tool()
    ensure_dir(JAVA_AST_CACHE)
    cache_key = sha1(json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()[:16]
    request_dir = JAVA_AST_CACHE / cache_key
    ensure_dir(request_dir)
    request_path = request_dir / "request.json"
    write_json(request_path, payload)
    java_executable = None
    for name in _prefer_windows("java.exe", "java"):
        try:
            java_executable = _resolve_java_ast_executable(name, java_env)
            break
        except RuntimeError:
            continue
    if not java_executable:
        raise RuntimeError("Unable to resolve Java executable: java")
    completed = subprocess.run(
        [java_executable, "-jar", str(jar_path), str(request_path)],
        cwd=str(JAVA_AST_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=java_env,
        check=False,
    )
    if completed.returncode != 0:
        stderr = completed.stderr.strip() or completed.stdout.strip()
        raise RuntimeError(f"Primary AST tool failed.\n{stderr}")
    return json.loads(completed.stdout)


def run_primary_ast_extraction(
    before_source_path: Path,
    after_source_path: Path,
    blocks: list[dict[str, Any]],
) -> dict[str, Any]:
    return run_java_ast_request(
        {
            "beforeSourcePath": str(before_source_path),
            "afterSourcePath": str(after_source_path),
            "blocks": blocks,
            "includeSourceIndex": False,
        }
    )


def run_source_index(
    before_source_path: Path,
    after_source_path: Path,
    *,
    include_enum_constant_methods: bool = False,
) -> dict[str, Any]:
    payload = {
        "beforeSourcePath": str(before_source_path),
        "afterSourcePath": str(after_source_path),
        "blocks": [],
        "includeSourceIndex": True,
    }
    if include_enum_constant_methods:
        payload["includeEnumConstantMethods"] = True
    return run_java_ast_request(payload)

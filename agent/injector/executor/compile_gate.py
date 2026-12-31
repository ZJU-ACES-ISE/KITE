from __future__ import annotations

import os
import signal
import shutil
import subprocess
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

from .types import GateResult


def resolve_defects4j_root(stage_config: dict[str, Any] | None = None) -> Path:
    config = dict(stage_config or {})
    candidates = [
        str(config.get("defects4j_root") or "").strip(),
        str(os.environ.get("BUGFORGE_DEFECTS4J_ROOT") or "").strip(),
        str(os.environ.get("DEFECTS4J_ROOT") or "").strip(),
        str(os.environ.get("DEFECTS4J_HOME") or "").strip(),
        "external/defects4j",
    ]
    for raw in candidates:
        if raw:
            candidate = Path(raw).expanduser().resolve()
            if (candidate / "framework" / "bin" / "defects4j").exists():
                return candidate
    fallback_candidates = [
        Path(__file__).resolve().parents[3] / "offline_data" / "dataset" / "defects4j",
    ]
    for candidate in fallback_candidates:
        resolved = candidate.resolve()
        if (resolved / "framework" / "bin" / "defects4j").exists():
            return resolved
    return fallback_candidates[0].resolve()


def build_defects4j_command(
    *args: str,
    defects4j_root: str | Path | None = None,
    stage_config: dict[str, Any] | None = None,
) -> list[str]:
    root = Path(defects4j_root).expanduser().resolve() if defects4j_root else resolve_defects4j_root(stage_config)
    defects4j_bin = root / "framework" / "bin" / "defects4j"
    perl_bin = Path("/usr/bin/perl")
    perl = str(perl_bin) if perl_bin.exists() else "perl"
    return [perl, str(defects4j_bin), *[str(item) for item in args]]


def resolve_defects4j_unix_tool_paths(stage_config: dict[str, Any] | None = None) -> list[Path]:
    configured = str((stage_config or {}).get("defects4j_unix_tools_path") or "").strip()
    candidates: list[Path] = []
    if configured:
        for raw_item in configured.split(os.pathsep):
            item = raw_item.strip()
            if item:
                candidates.append(Path(item).expanduser())

    for env_key in ("BUGFORGE_DEFECTS4J_UNIX_TOOLS", "BUGFORGE_UNIX_TOOLS"):
        env_value = str(os.environ.get(env_key) or "").strip()
        if not env_value:
            continue
        for raw_item in env_value.split(os.pathsep):
            item = raw_item.strip()
            if item:
                candidates.append(Path(item).expanduser())

    candidates.extend(
        [
            Path(r"D:\Git\usr\bin"),
            Path(r"D:\Git\mingw64\bin"),
            Path(r"C:\Program Files\Git\usr\bin"),
            Path(r"C:\Program Files\Git\mingw64\bin"),
            Path(r"C:\Windows\System32"),
        ]
    )
    seen: set[str] = set()
    resolved: list[Path] = []
    for candidate in candidates:
        normalized = str(candidate).lower()
        if normalized in seen or not candidate.exists():
            continue
        seen.add(normalized)
        resolved.append(candidate)
    return resolved


def resolve_defects4j_java_home(stage_config: dict[str, Any] | None = None) -> Path | None:
    config = dict(stage_config or {})
    candidates: list[Path] = []
    configured = str(config.get("defects4j_java_home") or "").strip()
    if configured:
        candidates.append(Path(configured).expanduser())

    for env_key in ("BUGFORGE_DEFECTS4J_JAVA_HOME", "BUGFORGE_JAVA11_HOME", "JAVA11_HOME", "JAVA_HOME"):
        env_value = str(os.environ.get(env_key) or "").strip()
        if env_value:
            candidates.append(Path(env_value).expanduser())

    base_dirs = [
        Path(r"C:\Program Files\Eclipse Adoptium"),
        Path(r"C:\Program Files\AdoptOpenJDK"),
        Path(r"C:\Program Files\Microsoft"),
        Path(r"C:\Program Files\Java"),
        Path("/usr/lib/jvm"),
    ]
    for base_dir in base_dirs:
        if not base_dir.exists():
            continue
        for pattern in ("jdk-11*", "jdk-11.*", "temurin-11*", "jdk-11", "java-11*", "openjdk-11*"):
            candidates.extend(sorted(base_dir.glob(pattern), reverse=True))

    java_from_path = shutil.which("java")
    if java_from_path:
        java_path = Path(java_from_path).resolve()
        if java_path.parent.name.lower() == "bin":
            candidates.insert(0, java_path.parent.parent)

    seen: set[str] = set()
    for candidate in candidates:
        candidate = candidate.resolve() if candidate.exists() else candidate
        normalized = str(candidate).lower()
        if normalized in seen:
            continue
        seen.add(normalized)
        java_bin = candidate / "bin" / ("java.exe" if os.name == "nt" else "java")
        javac_bin = candidate / "bin" / ("javac.exe" if os.name == "nt" else "javac")
        if java_bin.exists() and javac_bin.exists():
            return candidate
    return None


def build_gate_env(stage_config: dict[str, Any] | None = None) -> dict[str, str]:
    env = os.environ.copy()
    resolved_java_home = resolve_defects4j_java_home(stage_config or {})
    if resolved_java_home is not None:
        env["JAVA_HOME"] = str(resolved_java_home)
        java_bin = str(Path(resolved_java_home) / "bin")
        env["PATH"] = java_bin + os.pathsep + env.get("PATH", "")
    unix_tool_dirs = resolve_defects4j_unix_tool_paths(stage_config or {})
    if unix_tool_dirs:
        unix_tool_path = os.pathsep.join(str(path) for path in unix_tool_dirs)
        env["PATH"] = unix_tool_path + os.pathsep + env.get("PATH", "")
    env["BUGFORGE_DEFECTS4J_FIXED_ONLY"] = "1"
    return env


def _file_uri_to_windows_path(uri: str) -> Path | None:
    text = str(uri or "").strip()
    if not text.lower().startswith("file://"):
        return None
    parsed = urlparse(text)
    if parsed.scheme.lower() != "file":
        return None
    candidate = unquote(parsed.path or "")
    if parsed.netloc and not candidate.startswith("/"):
        candidate = f"/{candidate}"
    if os.name == "nt" and candidate.startswith("/") and len(candidate) >= 3 and candidate[2] == ":":
        candidate = candidate[1:]
    if not candidate:
        return None
    return Path(candidate)


def _prewarm_ant_file_dependencies(workspace_dir: Path) -> dict[str, Any]:
    build_file = workspace_dir / "build.xml"
    prep_result: dict[str, Any] = {
        "status": "skipped",
        "build_file": str(build_file),
        "copied": [],
        "missing_sources": [],
        "parse_error": "",
    }
    if os.name != "nt":
        return prep_result
    if not build_file.exists():
        prep_result["status"] = "no_build_file"
        return prep_result
    try:
        tree = ET.parse(build_file)
    except Exception as exc:
        prep_result["status"] = "parse_failed"
        prep_result["parse_error"] = f"{exc.__class__.__name__}: {exc}"
        return prep_result

    copied: list[dict[str, str]] = []
    missing_sources: list[dict[str, str]] = []
    root = tree.getroot()
    for elem in root.iter():
        if not str(elem.tag).endswith("get"):
            continue
        src_raw = str(elem.attrib.get("src") or "").strip()
        dest_raw = str(elem.attrib.get("dest") or "").strip()
        if not src_raw or not dest_raw or not src_raw.lower().startswith("file://"):
            continue
        source_path = _file_uri_to_windows_path(src_raw)
        if source_path is None:
            continue
        dest_path = Path(dest_raw)
        if not dest_path.is_absolute():
            dest_path = (workspace_dir / dest_path).resolve()
        if source_path.exists():
            dest_path.parent.mkdir(parents=True, exist_ok=True)
            if not dest_path.exists() or dest_path.stat().st_size == 0:
                shutil.copy2(source_path, dest_path)
                copied.append({"src": str(source_path), "dest": str(dest_path)})
        else:
            missing_sources.append({"src": str(source_path), "dest": str(dest_path)})

    prep_result["status"] = "prepared"
    prep_result["copied"] = copied
    prep_result["missing_sources"] = missing_sources
    return prep_result


def run_gate(
    name: str,
    command: list[str],
    *,
    cwd: str | Path,
    env: dict[str, str] | None = None,
    timeout_seconds: int | float | None = None,
) -> GateResult:
    started = time.perf_counter()
    metadata: dict[str, Any] = {}
    if os.name == "nt":
        try:
            metadata["workspace_prep"] = _prewarm_ant_file_dependencies(Path(cwd))
        except Exception as exc:
            metadata["workspace_prep"] = {
                "status": "error",
                "error": f"{exc.__class__.__name__}: {exc}",
            }
    popen_kwargs: dict[str, Any] = {
        "cwd": str(cwd),
        "env": env,
        "stdout": subprocess.PIPE,
        "stderr": subprocess.PIPE,
        "text": True,
        "encoding": "utf-8",
        "errors": "replace",
    }
    if os.name == "nt":
        popen_kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
    else:
        popen_kwargs["start_new_session"] = True

    process = subprocess.Popen(command, **popen_kwargs)
    try:
        stdout_text, stderr_text = process.communicate(
            timeout=float(timeout_seconds) if timeout_seconds not in {None, 0} else None
        )
        returncode = int(process.returncode or 0)
        status = "passed" if returncode == 0 else "failed"
    except subprocess.TimeoutExpired:
        stdout_text = ""
        stderr_text = ""
        cleanup_ok = False
        kill_strategy = "process_group_unknown"
        try:
            stdout_text, stderr_text = process.communicate(timeout=1.0)
        except Exception:
            pass
        try:
            if os.name == "nt":
                subprocess.run(
                    ["taskkill", "/PID", str(process.pid), "/T", "/F"],
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    check=False,
                )
                kill_strategy = "process_group_taskkill"
                cleanup_ok = True
            else:
                os.killpg(process.pid, signal.SIGKILL)
                kill_strategy = "process_group_killpg"
                cleanup_ok = True
        except Exception:
            try:
                process.kill()
                kill_strategy = "process_kill_fallback"
                cleanup_ok = True
            except Exception:
                cleanup_ok = False
        try:
            extra_stdout, extra_stderr = process.communicate(timeout=2.0)
            stdout_text = (stdout_text or "") + (extra_stdout or "")
            stderr_text = (stderr_text or "") + (extra_stderr or "")
        except Exception:
            pass
        returncode = int(process.returncode) if process.returncode is not None else -9
        status = "timeout"
        metadata = {
            **metadata,
            "timeout_seconds": float(timeout_seconds or 0.0),
            "timeout_scope": "process_group",
            "timeout_cleanup_ok": cleanup_ok,
            "timeout_kill_strategy": kill_strategy,
        }
    duration_seconds = round(time.perf_counter() - started, 4)
    stdout_text = str(stdout_text or "")
    stderr_text = str(stderr_text or "")
    return GateResult(
        name=name,
        status=status,
        command=list(command),
        cwd=str(cwd),
        returncode=returncode,
        stdout_excerpt=stdout_text[-4000:],
        stderr_excerpt=stderr_text[-4000:],
        duration_seconds=duration_seconds,
        metadata=metadata,
    )

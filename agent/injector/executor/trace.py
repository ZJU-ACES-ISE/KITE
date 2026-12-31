from __future__ import annotations

import hashlib
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from skill_library_v2.common import write_json

from ..phase2_types import InjectionPlanCandidate
from ..recall_session import injector_method_dir, safe_fs_name
from .types import ExecutionTrace


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def build_execution_id(plan: InjectionPlanCandidate) -> str:
    digest = hashlib.sha1(f"{plan.plan_id}|{now_iso()}".encode("utf-8")).hexdigest()[:12]
    return f"exec:{digest}"


def executor_artifact_dir(
    plan: InjectionPlanCandidate,
    execution_id: str,
    *,
    output_root: str | Path | None = None,
) -> Path:
    path = injector_method_dir(plan.target_handle, output_root=output_root) / "executor" / safe_fs_name(execution_id)
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_execution_artifacts(
    artifact_dir: Path,
    *,
    request_payload: dict[str, Any],
    plan_payload: dict[str, Any],
    trace: ExecutionTrace,
) -> dict[str, str]:
    request_path = artifact_dir / "request.json"
    plan_path = artifact_dir / "plan.json"
    trace_path = artifact_dir / "execution_trace.json"
    semantic_validation_path = artifact_dir / "semantic_validation.json"
    artifacts = {
        "artifact_dir": str(artifact_dir),
        "request": str(request_path),
        "plan": str(plan_path),
        "execution_trace": str(trace_path),
    }
    if trace.semantic_validation:
        artifacts["semantic_validation"] = str(semantic_validation_path)
    trace.artifacts = dict(artifacts)
    write_json(request_path, request_payload)
    write_json(plan_path, plan_payload)
    if trace.semantic_validation:
        write_json(semantic_validation_path, trace.semantic_validation)
    write_json(trace_path, trace.to_dict())
    return artifacts

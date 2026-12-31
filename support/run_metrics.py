from __future__ import annotations

import json
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def write_json(path: Path, payload: Any) -> None:
    ensure_dir(path.parent)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def append_jsonl(path: Path, payload: dict[str, Any]) -> None:
    ensure_dir(path.parent)
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False))
        handle.write("\n")


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    candidate = Path(path)
    if not candidate.exists():
        return result
    with candidate.open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue
            payload = json.loads(line)
            if isinstance(payload, dict):
                result.append(payload)
    return result


def init_metrics_files(metrics_dir: Path) -> dict[str, Path]:
    ensure_dir(metrics_dir)
    paths = {
        "agent_calls": metrics_dir / "agent_calls.jsonl",
        "stage_times": metrics_dir / "stage_times.jsonl",
        "evaluation_results": metrics_dir / "evaluation_results.jsonl",
        "failure_events": metrics_dir / "failure_events.jsonl",
        "cost_summary": metrics_dir / "cost_summary.json",
        "process_diagnostics": metrics_dir / "process_diagnostics.json",
        "stage_breakdown": metrics_dir / "stage_breakdown.json",
    }
    for key, path in paths.items():
        if key in {"cost_summary", "process_diagnostics", "stage_breakdown"}:
            continue
        if not path.exists():
            path.write_text("", encoding="utf-8")
    return paths


def _empty_usage_bucket() -> dict[str, Any]:
    return {
        "call_count": 0,
        "success_count": 0,
        "failure_count": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
        "cached_input_tokens": 0,
        "reasoning_tokens": 0,
        "estimated_cost_usd": 0.0,
    }


def _empty_stage_bucket() -> dict[str, Any]:
    return {
        "call_count": 0,
        "passed_count": 0,
        "failed_count": 0,
        "skipped_count": 0,
        "duration_seconds": 0.0,
    }


def _accumulate_usage(bucket: dict[str, Any], row: dict[str, Any]) -> None:
    bucket["call_count"] += 1
    if bool(row.get("success")):
        bucket["success_count"] += 1
    else:
        bucket["failure_count"] += 1
    for key in ["prompt_tokens", "completion_tokens", "total_tokens", "cached_input_tokens", "reasoning_tokens"]:
        bucket[key] += int(row.get(key) or 0)
    bucket["estimated_cost_usd"] = round(
        float(bucket.get("estimated_cost_usd") or 0.0) + float(row.get("estimated_cost_usd") or 0.0),
        6,
    )


def _accumulate_stage(bucket: dict[str, Any], row: dict[str, Any]) -> None:
    bucket["call_count"] += 1
    status = str(row.get("status") or "")
    if status == "passed":
        bucket["passed_count"] += 1
    elif status == "failed":
        bucket["failed_count"] += 1
    elif status == "skipped":
        bucket["skipped_count"] += 1
    bucket["duration_seconds"] = round(
        float(bucket.get("duration_seconds") or 0.0) + float(row.get("duration_seconds") or 0.0),
        4,
    )


def summarize_agent_calls(
    rows: list[dict[str, Any]],
    *,
    experiment_id: str,
    method: str,
    project: str,
    instance_id: str,
    method_target_id: str,
    stage_rows: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    totals = _empty_usage_bucket()
    by_phase: dict[str, dict[str, Any]] = {}
    by_agent_name: dict[str, dict[str, Any]] = {}
    by_model: dict[str, dict[str, Any]] = {}
    stage_totals = _empty_stage_bucket()
    by_stage: dict[str, dict[str, Any]] = {}

    for row in rows:
        _accumulate_usage(totals, row)
        phase = str(row.get("phase") or "unknown")
        agent_name = str(row.get("agent_name") or "unknown")
        model = str(row.get("model") or "unknown")
        by_phase.setdefault(phase, _empty_usage_bucket())
        by_agent_name.setdefault(agent_name, _empty_usage_bucket())
        by_model.setdefault(model, _empty_usage_bucket())
        _accumulate_usage(by_phase[phase], row)
        _accumulate_usage(by_agent_name[agent_name], row)
        _accumulate_usage(by_model[model], row)

    for stage_row in stage_rows or []:
        stage_name = str(stage_row.get("stage") or "unknown")
        by_stage.setdefault(stage_name, _empty_stage_bucket())
        _accumulate_stage(stage_totals, stage_row)
        _accumulate_stage(by_stage[stage_name], stage_row)

    return {
        "schema_version": "bugforge.experiment_3_1.cost_summary.v1",
        "experiment_id": experiment_id,
        "method": method,
        "project": project,
        "instance_id": instance_id,
        "method_target_id": method_target_id,
        "generated_at": now_iso(),
        "totals": totals,
        "overall_elapsed_seconds": round(float(stage_totals.get("duration_seconds") or 0.0), 4),
        # Backward-compatible top-level aliases for existing readers.
        "agent_call_count": int(totals.get("call_count") or 0),
        "total_tokens": int(totals.get("total_tokens") or 0),
        "prompt_tokens": int(totals.get("prompt_tokens") or 0),
        "completion_tokens": int(totals.get("completion_tokens") or 0),
        "estimated_cost_usd": float(totals.get("estimated_cost_usd") or 0.0),
        "total_time_seconds": round(float(stage_totals.get("duration_seconds") or 0.0), 4),
        "stage_totals": stage_totals,
        "by_phase_tokens": [
            {"phase": key, **value}
            for key, value in sorted(by_phase.items(), key=lambda item: item[0])
        ],
        "by_stage_times": [
            {"stage": key, **value}
            for key, value in sorted(by_stage.items(), key=lambda item: item[0])
        ],
        "by_agent_name": [
            {"agent_name": key, **value}
            for key, value in sorted(by_agent_name.items(), key=lambda item: item[0])
        ],
        "by_model": [
            {"model": key, **value}
            for key, value in sorted(by_model.items(), key=lambda item: item[0])
        ],
    }


class MetricsRecorder:
    def __init__(
        self,
        *,
        experiment_id: str,
        metrics_dir: str | Path,
        method: str,
        project: str,
        instance_id: str,
        method_target_id: str,
    ) -> None:
        self.experiment_id = experiment_id
        self.metrics_dir = Path(metrics_dir)
        self.method = method
        self.project = project
        self.instance_id = instance_id
        self.method_target_id = method_target_id
        self.paths = init_metrics_files(self.metrics_dir)

    def base_record(self) -> dict[str, Any]:
        return {
            "experiment_id": self.experiment_id,
            "method": self.method,
            "project": self.project,
            "instance_id": self.instance_id,
            "method_target_id": self.method_target_id,
        }

    def record_stage(
        self,
        *,
        stage: str,
        start_time: str,
        end_time: str,
        duration_seconds: float,
        status: str,
        error_type: str = "",
        extra: dict[str, Any] | None = None,
    ) -> None:
        payload = {
            **self.base_record(),
            "stage": stage,
            "start_time": start_time,
            "end_time": end_time,
            "duration_seconds": round(float(duration_seconds), 4),
            "status": status,
            "error_type": error_type,
        }
        if extra:
            payload.update(extra)
        append_jsonl(self.paths["stage_times"], payload)

    @contextmanager
    def stage(self, stage: str) -> Iterator[dict[str, Any]]:
        started_iso = now_iso()
        started = time.perf_counter()
        status = "passed"
        error_type = ""
        state: dict[str, Any] = {"extra": {}}
        try:
            yield state
        except Exception as exc:
            status = "failed"
            error_type = exc.__class__.__name__
            raise
        finally:
            ended_iso = now_iso()
            self.record_stage(
                stage=stage,
                start_time=started_iso,
                end_time=ended_iso,
                duration_seconds=time.perf_counter() - started,
                status=str(state.get("status") or status),
                error_type=str(state.get("error_type") or error_type),
                extra=dict(state.get("extra") or {}),
            )

    def record_evaluation(self, payload: dict[str, Any]) -> None:
        append_jsonl(self.paths["evaluation_results"], {**self.base_record(), **payload})

    def record_failure(
        self,
        *,
        stage: str,
        failure_type: str,
        message: str,
        artifact_path: str = "",
        extra: dict[str, Any] | None = None,
    ) -> None:
        payload = {
            **self.base_record(),
            "stage": stage,
            "failure_type": failure_type,
            "message": message,
            "artifact_path": artifact_path,
        }
        if extra:
            payload.update(extra)
        append_jsonl(self.paths["failure_events"], payload)

    def record_agent_call(self, payload: dict[str, Any]) -> None:
        append_jsonl(self.paths["agent_calls"], {**self.base_record(), **payload})

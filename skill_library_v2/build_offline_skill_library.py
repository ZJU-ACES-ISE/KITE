from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from typing import Callable

from common import ProgressBar, add_token_usage, empty_token_usage, load_config, now_iso, rel_to_code, write_json


@dataclass(frozen=True)
class StageDefinition:
    key: str
    label: str
    runner: Callable[[argparse.Namespace], dict[str, Any]]


def run_bug_instances(args: argparse.Namespace) -> dict[str, Any]:
    from build_bug_instances import build_bug_instances

    return build_bug_instances(config_path=args.config_path)


def run_ast_bug_units(args: argparse.Namespace) -> dict[str, Any]:
    from build_ast_bug_units import build_ast_bug_units

    return build_ast_bug_units(
        config_path=args.config_path,
        limit=args.limit,
        instance_id=args.instance_id,
    )


def run_enriched_units(args: argparse.Namespace) -> dict[str, Any]:
    from build_enriched_units import build_enriched_units

    return build_enriched_units(
        config_path=args.config_path,
        limit=args.limit,
        instance_id=args.instance_id,
        unit_id=args.unit_id,
    )


def run_summary_units(args: argparse.Namespace) -> dict[str, Any]:
    from build_summary_units import build_summary_units

    return build_summary_units(
        config_path=args.config_path,
        limit=args.limit,
        instance_id=args.instance_id,
        unit_id=args.unit_id,
    )


def run_evidence_groups(args: argparse.Namespace) -> dict[str, Any]:
    from build_evidence_groups import build_evidence_groups

    return build_evidence_groups(
        config_path=args.config_path,
        limit=args.limit,
        instance_id=args.instance_id,
        unit_id=args.unit_id,
    )


def run_skill_library(args: argparse.Namespace) -> dict[str, Any]:
    from build_skill_library import build_skill_library

    return build_skill_library(
        config_path=args.config_path,
        limit=args.limit,
        instance_id=args.instance_id,
        unit_id=args.unit_id,
        group_id=args.group_id,
    )


STAGES: list[StageDefinition] = [
    StageDefinition("bug_instances", "6.1 bug_instances", run_bug_instances),
    StageDefinition("ast_bug_units", "6.2 AST-based minimal bug units", run_ast_bug_units),
    StageDefinition("enriched_units", "6.3 enriched units", run_enriched_units),
    StageDefinition("summary_units", "6.4 summary units", run_summary_units),
    StageDefinition("evidence_groups", "6.5 evidence groups", run_evidence_groups),
    StageDefinition("skill_library", "6.6 evidence-group skill library", run_skill_library),
]


STAGE_ALIAS_MAP = {
    "1": "bug_instances",
    "6.1": "bug_instances",
    "bug_instances": "bug_instances",
    "2": "ast_bug_units",
    "6.2": "ast_bug_units",
    "ast_bug_units": "ast_bug_units",
    "units": "ast_bug_units",
    "3": "enriched_units",
    "6.3": "enriched_units",
    "enriched_units": "enriched_units",
    "4": "summary_units",
    "6.4": "summary_units",
    "summary_units": "summary_units",
    "summary": "summary_units",
    "5": "evidence_groups",
    "6.5": "evidence_groups",
    "evidence_groups": "evidence_groups",
    "groups": "evidence_groups",
    "6": "skill_library",
    "6.6": "skill_library",
    "skill_library": "skill_library",
    "skills": "skill_library",
}


def canonical_stage_name(raw_value: str | None) -> str | None:
    if raw_value is None:
        return None
    value = raw_value.strip().lower()
    if not value:
        return None
    if value not in STAGE_ALIAS_MAP:
        valid = ", ".join(stage.key for stage in STAGES)
        raise ValueError(f"Unknown stage '{raw_value}'. Valid canonical stages: {valid}")
    return STAGE_ALIAS_MAP[value]


def select_stages(args: argparse.Namespace) -> list[StageDefinition]:
    if args.only_stage:
        target = canonical_stage_name(args.only_stage)
        return [stage for stage in STAGES if stage.key == target]

    from_stage = canonical_stage_name(args.from_stage) or STAGES[0].key
    to_stage = canonical_stage_name(args.to_stage) or STAGES[-1].key

    stage_keys = [stage.key for stage in STAGES]
    from_index = stage_keys.index(from_stage)
    to_index = stage_keys.index(to_stage)
    if from_index > to_index:
        raise ValueError(f"from-stage '{from_stage}' cannot be after to-stage '{to_stage}'.")
    return STAGES[from_index : to_index + 1]


def compact_selection(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "limit": args.limit,
        "instance_id": args.instance_id,
        "unit_id": args.unit_id,
        "group_id": args.group_id,
        "from_stage": args.from_stage,
        "to_stage": args.to_stage,
        "only_stage": args.only_stage,
    }


def manifest_path(config_path: str | None) -> Path:
    config = load_config(config_path)
    return config["_output_paths"]["skill_library_pipeline_manifest"]


def file_fingerprint(path: Path) -> dict[str, Any]:
    stat = path.stat()
    return {
        "path": str(path),
        "size_bytes": int(stat.st_size),
        "mtime_ns": int(getattr(stat, "st_mtime_ns", int(stat.st_mtime * 1_000_000_000))),
    }


def manual_group_review_gate_state(config_path: str | None) -> dict[str, Any]:
    config = load_config(config_path)
    paths = config["_output_paths"]
    groups_path = paths["evidence_groups"]
    results_path = paths["manual_group_review_results"]
    complete_path = paths["manual_group_review_complete"]

    state = {
        "ready": False,
        "reason": "",
        "groups_path": groups_path,
        "results_path": results_path,
        "complete_path": complete_path,
        "expected_group_fingerprint": file_fingerprint(groups_path) if groups_path.exists() else None,
        "completion_payload": None,
    }

    if not groups_path.exists():
        state["reason"] = "evidence_groups_missing"
        return state
    if not results_path.exists():
        state["reason"] = "manual_group_review_results_missing"
        return state
    if not complete_path.exists():
        state["reason"] = "manual_group_review_complete_missing"
        return state

    try:
        payload = json.loads(complete_path.read_text(encoding="utf-8"))
    except Exception as exc:
        state["reason"] = f"manual_group_review_complete_invalid_json: {exc}"
        return state

    state["completion_payload"] = payload
    expected = state["expected_group_fingerprint"] or {}
    actual = payload.get("group_file_fingerprint") or {}
    if not isinstance(actual, dict):
        state["reason"] = "manual_group_review_complete_missing_fingerprint"
        return state

    group_fingerprint_mismatch = (
        str(actual.get("path") or "") != str(groups_path)
        or int(actual.get("size_bytes") or -1) != int(expected.get("size_bytes") or -2)
        or int(actual.get("mtime_ns") or -1) != int(expected.get("mtime_ns") or -2)
    )
    if group_fingerprint_mismatch:
        state["reason"] = "manual_group_review_complete_stale_for_current_evidence_groups"
        return state

    expected_results = file_fingerprint(results_path)
    actual_results = payload.get("results_file_fingerprint") or {}
    results_fingerprint_mismatch = (
        not isinstance(actual_results, dict)
        or str(actual_results.get("path") or "") != str(results_path)
        or int(actual_results.get("size_bytes") or -1) != int(expected_results.get("size_bytes") or -2)
        or int(actual_results.get("mtime_ns") or -1) != int(expected_results.get("mtime_ns") or -2)
    )
    if results_fingerprint_mismatch:
        state["reason"] = "manual_group_review_complete_stale_for_current_results"
        return state

    if int(payload.get("group_count") or 0) <= 0:
        state["reason"] = "manual_group_review_complete_missing_group_count"
        return state
    if int(payload.get("reviewed_group_count") or 0) != int(payload.get("group_count") or 0):
        state["reason"] = "manual_group_review_complete_incomplete_coverage"
        return state

    state["ready"] = True
    state["reason"] = "ready"
    return state


def print_manual_group_review_pause_message(args: argparse.Namespace, gate_state: dict[str, Any]) -> None:
    groups_path = gate_state["groups_path"]
    summary_units_path = load_config(args.config_path)["_output_paths"]["summary_units"]
    results_path = gate_state["results_path"]
    complete_path = gate_state["complete_path"]
    config_arg = f' --config-path "{args.config_path}"' if args.config_path else ""
    print("\nmanual group review is required before stage 6.6 skill_library can run.")
    print(f"reason: {gate_state.get('reason')}")
    print(f"evidence_groups: {rel_to_code(groups_path)}")
    print(f"manual_review_results: {rel_to_code(results_path)}")
    print(f"manual_review_complete: {rel_to_code(complete_path)}")
    print("\nnext steps:")
    print(
        "1. review evidence groups interactively:\n"
        "   python skill_library_v2\\review\\review_groups.py"
        f' --groups-path "{groups_path}"'
        f' --summary-units-path "{summary_units_path}"'
        f' --output-path "{results_path}"'
        f' --complete-path "{complete_path}"'
    )
    print(
        "2. after all groups have final decisions, mark review complete:\n"
        "   python skill_library_v2\\review\\review_groups.py"
        f' --groups-path "{groups_path}"'
        f' --output-path "{results_path}"'
        f' --complete-path "{complete_path}"'
        " --mark-complete"
    )
    print(
        "3. rerun the pipeline from skill_library:\n"
        f'   python skill_library_v2\\build_offline_skill_library.py --from-stage skill_library{config_arg}'
    )


def build_pipeline_manifest(
    *,
    config_path: str | None,
    selected_stages: list[StageDefinition],
    stage_runs: list[dict[str, Any]],
    status: str,
    selection: dict[str, Any],
    started_at: str,
    total_elapsed_seconds: float,
) -> dict[str, Any]:
    by_stage_elapsed_seconds = {
        str(stage_run.get("stage_key") or ""): float(stage_run.get("elapsed_seconds") or 0.0)
        for stage_run in stage_runs
        if stage_run.get("stage_key")
    }
    by_stage_agent_usage: dict[str, dict[str, int]] = {}
    total_agent_usage = empty_token_usage()
    for stage_run in stage_runs:
        stage_key = str(stage_run.get("stage_key") or "")
        if not stage_key:
            continue
        stage_total_usage = ((stage_run.get("agent_usage") or {}).get("total")) or empty_token_usage()
        by_stage_agent_usage[stage_key] = stage_total_usage
        total_agent_usage = add_token_usage(total_agent_usage, stage_total_usage)
    return {
        "generated_at": now_iso(),
        "stage": "offline_skill_library_pipeline",
        "status": status,
        "config_path": rel_to_code(Path(config_path)) if config_path else None,
        "started_at": started_at,
        "timing": {
            "elapsed_seconds": round(float(total_elapsed_seconds or 0.0), 3),
            "by_stage_elapsed_seconds": by_stage_elapsed_seconds,
        },
        "agent_usage": {
            "by_stage": by_stage_agent_usage,
            "total": total_agent_usage,
        },
        "selection": selection,
        "selected_stage_keys": [stage.key for stage in selected_stages],
        "stage_runs": stage_runs,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run the offline skill library build pipeline from section 6 as one entrypoint."
    )
    parser.add_argument("--config-path", dest="config_path", default=None)
    parser.add_argument("--limit", dest="limit", type=int, default=None)
    parser.add_argument("--instance-id", dest="instance_id", default=None)
    parser.add_argument("--unit-id", dest="unit_id", default=None)
    parser.add_argument("--group-id", dest="group_id", default=None)
    parser.add_argument("--from-stage", dest="from_stage", default=None)
    parser.add_argument("--to-stage", dest="to_stage", default=None)
    parser.add_argument("--only-stage", dest="only_stage", default=None)
    args = parser.parse_args()

    selected_stages = select_stages(args)
    selection = compact_selection(args)
    started_at = now_iso()
    pipeline_started = time.perf_counter()
    stage_runs: list[dict[str, Any]] = []
    pipeline_manifest_path = manifest_path(args.config_path)
    pipeline_progress = ProgressBar("offline skill library pipeline", len(selected_stages))

    try:
        for stage_index, stage in enumerate(selected_stages, start=1):
            if stage.key == "skill_library":
                gate_state = manual_group_review_gate_state(args.config_path)
                if not gate_state["ready"]:
                    stage_runs.append(
                        {
                            "stage_key": "manual_group_review_gate",
                            "stage_label": "manual group review gate",
                            "status": "blocked",
                            "elapsed_seconds": 0.0,
                            "reason": gate_state.get("reason"),
                            "outputs": {
                                "evidence_groups": rel_to_code(gate_state["groups_path"]),
                                "manual_group_review_results": rel_to_code(gate_state["results_path"]),
                                "manual_group_review_complete": rel_to_code(gate_state["complete_path"]),
                            },
                        }
                    )
                    pipeline_progress.close(detail="paused for manual group review")
                    pipeline_manifest = build_pipeline_manifest(
                        config_path=args.config_path,
                        selected_stages=selected_stages,
                        stage_runs=stage_runs,
                        status="paused_for_manual_group_review",
                        selection=selection,
                        started_at=started_at,
                        total_elapsed_seconds=round(time.perf_counter() - pipeline_started, 3),
                    )
                    write_json(pipeline_manifest_path, pipeline_manifest)
                    print_manual_group_review_pause_message(args, gate_state)
                    print(f"pipeline_manifest={rel_to_code(pipeline_manifest_path)}")
                    return 0
            print(f"\n[{stage_index}/{len(selected_stages)}] {stage.label}")
            started = time.perf_counter()
            try:
                manifest = stage.runner(args)
            except Exception as exc:
                elapsed = round(time.perf_counter() - started, 3)
                stage_runs.append(
                    {
                        "stage_key": stage.key,
                        "stage_label": stage.label,
                        "status": "failed",
                        "elapsed_seconds": elapsed,
                        "error": str(exc),
                    }
                )
                pipeline_progress.update(current=len(stage_runs), detail=f"failed at {stage.key}")
                pipeline_manifest = build_pipeline_manifest(
                    config_path=args.config_path,
                    selected_stages=selected_stages,
                    stage_runs=stage_runs,
                    status="failed",
                    selection=selection,
                    started_at=started_at,
                    total_elapsed_seconds=round(time.perf_counter() - pipeline_started, 3),
                )
                write_json(pipeline_manifest_path, pipeline_manifest)
                raise

            elapsed = round(time.perf_counter() - started, 3)
            stage_runs.append(
                {
                    "stage_key": stage.key,
                    "stage_label": stage.label,
                    "status": "completed",
                    "elapsed_seconds": float((manifest.get("timing") or {}).get("elapsed_seconds") or elapsed),
                    "manifest_stage": manifest.get("stage"),
                    "timing": manifest.get("timing") or {"elapsed_seconds": elapsed},
                    "agent_usage": manifest.get("agent_usage") or {"total": empty_token_usage()},
                    "counts": manifest.get("counts") or {},
                    "outputs": manifest.get("outputs") or {},
                }
            )
            pipeline_progress.update(current=len(stage_runs), detail=f"completed {stage.key}")
            print(f"[completed] {stage.label} ({elapsed:.3f}s)")
            if stage.key == "evidence_groups":
                from build_evidence_groups import emit_clustering_quality_summary

                emit_clustering_quality_summary(manifest)

        pipeline_progress.close(detail="completed")
        pipeline_manifest = build_pipeline_manifest(
            config_path=args.config_path,
            selected_stages=selected_stages,
            stage_runs=stage_runs,
            status="completed",
            selection=selection,
            started_at=started_at,
            total_elapsed_seconds=round(time.perf_counter() - pipeline_started, 3),
        )
        write_json(pipeline_manifest_path, pipeline_manifest)
        print(f"pipeline_manifest={rel_to_code(pipeline_manifest_path)}")
        return 0
    except Exception as exc:
        pipeline_progress.close(detail=f"failed: {exc}")
        raise


if __name__ == "__main__":
    raise SystemExit(main())

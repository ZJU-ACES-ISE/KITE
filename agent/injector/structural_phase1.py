from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from skill_library_v2.common import write_json
from agent.target_context import build_target_context_base, normalize_target_handle

from .recall_session import injector_method_dir
from .structural_types import StructuralPhase1Result
from .target_forest import TargetForestConfig
from .types import TargetHandle
from .unit_recall import recall_top_units
from .unit_recall_store import UnitRecallStore


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _normalize_target_handle(
    target_handle: TargetHandle | dict[str, Any],
    *,
    output_root: str | Path | None = None,
) -> TargetHandle:
    return normalize_target_handle(target_handle, output_root=output_root)


def structural_phase1_dir(
    target_handle: TargetHandle,
    *,
    output_root: str | Path | None = None,
) -> Path:
    path = injector_method_dir(target_handle, output_root=output_root) / "phase1"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _artifact_paths(target_handle: TargetHandle, *, output_root: str | Path | None = None) -> dict[str, Path]:
    artifact_root = structural_phase1_dir(target_handle, output_root=output_root)
    return {
        "artifact_root": artifact_root,
        "request": artifact_root / "request.json",
        "target_handle": artifact_root / "target_handle.json",
        "target_semantic_profile": artifact_root / "target_semantic_profile.json",
        "target_forests": artifact_root / "target_forests.json",
        "coarse_recall_trace": artifact_root / "coarse_recall_trace.json",
        "top_units_raw": artifact_root / "top_units_raw.json",
        "top_units_diversified": artifact_root / "top_units_diversified.json",
        "phase1_result": artifact_root / "phase1_result.json",
    }


def run_injector_phase1(
    target_handle: TargetHandle | dict[str, Any],
    *,
    output_root: str | Path | None = None,
    target_forest_config: TargetForestConfig | dict[str, Any] | None = None,
    structure_index_path: str | Path | None = None,
    units_forest_path: str | Path | None = None,
    candidate_limit_per_view: int = 400,
    top_n: int = 50,
    structural_exclude_projects: list[str] | tuple[str, ...] | None = None,
    config_path: str | Path | None = None,
) -> tuple[StructuralPhase1Result, Path]:
    started = time.perf_counter()
    resolved_target = _normalize_target_handle(target_handle, output_root=output_root)
    resolved_config = (
        target_forest_config
        if isinstance(target_forest_config, TargetForestConfig)
        else TargetForestConfig.from_payload(target_forest_config)
    )
    artifacts = _artifact_paths(resolved_target, output_root=output_root)
    filter_options: dict[str, Any] = {}
    if structural_exclude_projects:
        from .structural_project_filter import normalize_excluded_projects
        structural_exclude_projects = normalize_excluded_projects(structural_exclude_projects)
        filter_options["structural_exclude_projects"] = list(structural_exclude_projects)

    write_json(
        artifacts["request"],
        {
            "schema_version": "bugforge.injector.phase1_structural_request.v1",
            "phase": "phase1_structural_unit_recall",
            "target_handle": resolved_target.to_dict(),
            "options": {
                **filter_options,
                "candidate_limit_per_view": max(int(candidate_limit_per_view), 0),
                "top_n": max(int(top_n), 0),
                "semantic_profile_mode": "draft_then_llm_normalize",
                "target_forest_config": {
                    "max_statement_views": resolved_config.max_statement_views,
                    "max_expression_views": resolved_config.max_expression_views,
                    "max_total_views": resolved_config.max_total_views,
                    "max_guard_body_views": resolved_config.max_guard_body_views,
                    "include_method_decl_view": resolved_config.include_method_decl_view,
                    "statement_rule_weights": dict(resolved_config.statement_rule_weights),
                    "expression_rule_weights": dict(resolved_config.expression_rule_weights),
                },
            },
            "generated_at": _now_iso(),
        },
    )
    write_json(artifacts["target_handle"], resolved_target.to_dict())

    target_context_base = build_target_context_base(
        resolved_target,
        output_root=output_root,
        target_forest_config=resolved_config,
        config_path=str(config_path) if config_path else None,
    )
    target_forests = list(target_context_base.target_forests)
    target_semantic_profile = target_context_base.target_semantic_profile
    store = UnitRecallStore(
        structure_index_path=structure_index_path,
        units_forest_path=units_forest_path,
        structural_exclude_projects=structural_exclude_projects,
    )
    top_units_raw, top_units_diversified, recall_trace = recall_top_units(
        resolved_target,
        target_forests,
        store=store,
        target_semantic_profile=target_semantic_profile,
        candidate_limit_per_view=candidate_limit_per_view,
        top_n=top_n,
        config_path=str(config_path) if config_path else None,
    )
    if structural_exclude_projects:
        # Size the semantic pool from the requested budget, without a same-project prepass.
        semantic_candidate_limit = max(int(top_n), 0)
        filter_options["semantic_candidate_limit"] = semantic_candidate_limit
        filter_options["structural_project_filter"] = {
            **store.structural_project_filter,
            "recall_mode": "filtered_before_candidate_limits",
            "selected_structural_unit_count": len(top_units_raw),
            "semantic_candidate_limit": semantic_candidate_limit,
        }

    write_json(
        artifacts["target_semantic_profile"],
        {
            "schema_version": "bugforge.injector.target_semantic_profile.v1",
            "target_handle": resolved_target.to_dict(),
            "target_semantic_profile": target_semantic_profile.to_dict(),
            "generated_at": _now_iso(),
        },
    )
    write_json(
        artifacts["target_forests"],
        {
            "schema_version": "bugforge.injector.target_forests.v1",
            "target_handle": resolved_target.to_dict(),
            "views": [item.to_dict() for item in target_forests],
            "generated_at": _now_iso(),
        },
    )
    write_json(
        artifacts["coarse_recall_trace"],
        {
            "schema_version": "bugforge.injector.unit_recall_trace.v1",
            "target_handle": resolved_target.to_dict(),
            "trace": recall_trace,
            "generated_at": _now_iso(),
        },
    )
    write_json(
        artifacts["top_units_raw"],
        {
            "schema_version": "bugforge.injector.top_units_raw.v1",
            "target_handle": resolved_target.to_dict(),
            "hits": [item.to_dict() for item in top_units_raw],
            "generated_at": _now_iso(),
        },
    )
    write_json(
        artifacts["top_units_diversified"],
        {
            "schema_version": "bugforge.injector.top_units_diversified.v1",
            "target_handle": resolved_target.to_dict(),
            "hits": [item.to_dict() for item in top_units_diversified],
            "generated_at": _now_iso(),
        },
    )

    result = StructuralPhase1Result(
        schema_version="bugforge.injector.phase1_structural_result.v2",
        phase="phase1_structural_unit_recall",
        target_handle=resolved_target,
        target_semantic_profile=target_semantic_profile,
        target_forests=target_forests,
        top_units_raw=top_units_raw,
        top_units_diversified=top_units_diversified,
        options={
            **filter_options,
            "candidate_limit_per_view": max(int(candidate_limit_per_view), 0),
            "top_n": max(int(top_n), 0),
            "duration_seconds": round(time.perf_counter() - started, 4),
            "target_semantic_profile_status": target_semantic_profile.normalization_status,
            "target_forest_config": {
                "max_statement_views": resolved_config.max_statement_views,
                "max_expression_views": resolved_config.max_expression_views,
                "max_total_views": resolved_config.max_total_views,
                "max_guard_body_views": resolved_config.max_guard_body_views,
                "include_method_decl_view": resolved_config.include_method_decl_view,
                "statement_rule_weights": dict(resolved_config.statement_rule_weights),
                "expression_rule_weights": dict(resolved_config.expression_rule_weights),
            },
        },
        artifacts={key: str(path) for key, path in artifacts.items()},
        generated_at=_now_iso(),
    )
    write_json(artifacts["phase1_result"], result.to_dict())
    return result, artifacts["phase1_result"]


def render_phase1_summary(result: StructuralPhase1Result) -> str:
    lines = [
        f"instance_id: {result.target_handle.instance_id}",
        f"method_target_id: {result.target_handle.method_target_id}",
        f"phase: {result.phase}",
        f"target_semantic_profile: {result.target_semantic_profile.normalization_status or 'unknown'}",
        f"target_forests: {len(result.target_forests)}",
        f"top_units_raw: {len(result.top_units_raw)}",
        f"top_units_diversified: {len(result.top_units_diversified)}",
    ]
    for hit in result.top_units_diversified[:5]:
        lines.append(
            f"- {hit.unit_id} score={hit.score:.4f} diversified={hit.diversified_score:.4f} skill={hit.skill_id}"
        )
    return "\n".join(lines)

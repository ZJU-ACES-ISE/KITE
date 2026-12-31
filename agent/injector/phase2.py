from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from skill_library_v2.common import write_json
from agent.target_context import (
    build_shared_context_session,
    build_target_context_base,
    load_existing_shared_context_session,
    load_shared_context_session,
    materialize_shared_context_session,
)

from .phase2_types import Phase2Result, Phase2SkillResult, PlanValidationIssue, PlanValidationResult
from .phase2_plan_agent import build_agent_plan_candidates
from .plan_validator import validate_plan_candidate
from .recall_session import injector_method_dir, safe_fs_name
from .skill_context_hydrator import hydrate_skill_context
from .skill_router import SkillCardStore, UnitEvidenceStore, normalize_skill_retrieval_mode, route_units_to_skills
from .structural_phase1 import run_injector_phase1
from .structural_types import StructuralPhase1Result
from .target_forest import TargetForestConfig
from .types import TargetHandle


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _load_phase1_result(
    phase1_result_or_path: StructuralPhase1Result | dict[str, Any] | str | Path,
) -> tuple[StructuralPhase1Result, str]:
    if isinstance(phase1_result_or_path, StructuralPhase1Result):
        return phase1_result_or_path, str(phase1_result_or_path.artifacts.get("phase1_result") or "")
    if isinstance(phase1_result_or_path, (str, Path)):
        path = Path(phase1_result_or_path)
        payload = json.loads(path.read_text(encoding="utf-8"))
        return StructuralPhase1Result.from_payload(dict(payload)), str(path.resolve())
    payload = dict(phase1_result_or_path)
    result = StructuralPhase1Result.from_payload(payload)
    return result, str(result.artifacts.get("phase1_result") or "")


def phase2_dir(
    target_handle: TargetHandle,
    *,
    output_root: str | Path | None = None,
) -> Path:
    path = injector_method_dir(target_handle, output_root=output_root) / "phase2"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _artifact_paths(
    target_handle: TargetHandle,
    *,
    output_root: str | Path | None = None,
) -> dict[str, Path]:
    root = phase2_dir(target_handle, output_root=output_root)
    skills_root = root / "skills"
    skills_root.mkdir(parents=True, exist_ok=True)
    return {
        "artifact_root": root,
        "request": root / "request.json",
        "unit_skill_routing": root / "unit_skill_routing.json",
        "orphan_units": root / "orphan_units.json",
        "selected_skills": root / "selected_skills.json",
        "phase2_result": root / "phase2_result.json",
        "skills_root": skills_root,
    }


def _skill_dir(root: Path, rank: int, skill_id: str) -> Path:
    path = root / f"{rank:02d}__{safe_fs_name(skill_id)}"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _select_plan_id(skill_result: Phase2SkillResult) -> str:
    for plan, validation in zip(skill_result.plan_candidates, skill_result.validation_results):
        if validation.status == "passed":
            return plan.plan_id
    return ""


def _selected_plan_payload(skill_result: Phase2SkillResult) -> dict[str, Any]:
    selected_plan_id = skill_result.selected_plan_id
    if not selected_plan_id:
        return {
            "selected_plan_id": "",
            "status": "no_valid_plan",
        }
    for plan, validation in zip(skill_result.plan_candidates, skill_result.validation_results):
        if plan.plan_id != selected_plan_id:
            continue
        return {
            "selected_plan_id": selected_plan_id,
            "status": validation.status,
            "plan": plan.to_dict(),
            "validation": validation.to_dict(),
        }
    return {
        "selected_plan_id": selected_plan_id,
        "status": "dangling_selection",
    }


def run_injector_phase2(
    phase1_result_or_path: StructuralPhase1Result | dict[str, Any] | str | Path,
    *,
    output_root: str | Path | None = None,
    top_m: int = 4,
    max_plans_per_skill: int = 1,
    same_class_limit: int = 2,
    related_test_limit: int = 2,
    graph_limit: int = 4,
    graph_relation_types: list[str] | None = None,
    unit_structure_index_path: str | Path | None = None,
    ast_bug_units_path: str | Path | None = None,
    enriched_units_path: str | Path | None = None,
    skill_registry_path: str | Path | None = None,
    online_index_path: str | Path | None = None,
    skill_retrieval_mode: str = "dual",
    structural_exclude_projects: list[str] | tuple[str, ...] | None = None,
    config_path: str | None = None,
    shared_context_session_path: str | Path | None = None,
) -> tuple[Phase2Result, Path]:
    phase1_result, phase1_result_path = _load_phase1_result(phase1_result_or_path)
    artifacts = _artifact_paths(phase1_result.target_handle, output_root=output_root)
    legacy_top_m = max(int(top_m), 0)
    normalized_skill_retrieval_mode = normalize_skill_retrieval_mode(skill_retrieval_mode)
    skill_selection_policy = (
        "pooled_top_m_skills_after_structural_and_semantic_dual_recall"
        if normalized_skill_retrieval_mode == "dual"
        else f"top_m_skills_after_{normalized_skill_retrieval_mode}_recall"
    )

    request_payload = {
        "schema_version": "bugforge.injector.phase2_request.v6",
        "phase": "phase2_agent_planning",
        "target_handle": phase1_result.target_handle.to_dict(),
        "phase1_result_path": phase1_result_path,
        "options": {
            "skill_selection_policy": skill_selection_policy,
            "skill_retrieval_mode": normalized_skill_retrieval_mode,
            "top_m": legacy_top_m,
            "max_plans_per_skill": max(int(max_plans_per_skill), 1),
            "same_class_limit": max(int(same_class_limit), 0),
            "related_test_limit": max(int(related_test_limit), 0),
            "graph_limit": max(int(graph_limit), 0),
            "graph_relation_types": list(graph_relation_types or []),
        },
        "generated_at": _now_iso(),
    }
    if structural_exclude_projects:
        from .structural_project_filter import normalize_excluded_projects
        structural_exclude_projects = normalize_excluded_projects(structural_exclude_projects)
        request_payload["options"]["structural_exclude_projects"] = list(structural_exclude_projects)
    write_json(artifacts["request"], request_payload)

    unit_store = UnitEvidenceStore(
        structure_index_path=unit_structure_index_path,
        ast_bug_units_path=ast_bug_units_path,
        enriched_units_path=enriched_units_path,
    )
    skill_store = SkillCardStore(
        skill_registry_path=skill_registry_path,
        online_index_path=online_index_path,
    )
    aggregates, orphan_units, routing_trace = route_units_to_skills(
        phase1_result,
        unit_store=unit_store,
        skill_store=skill_store,
        retrieval_mode=normalized_skill_retrieval_mode,
        config_path=config_path,
        **({"structural_exclude_projects": structural_exclude_projects}
           if structural_exclude_projects else {}),
    )
    if structural_exclude_projects:
        artifacts["structural_project_filter"] = artifacts["artifact_root"] / "structural_project_filter.json"
        filter_trace = dict(routing_trace["structural_project_filter"])
        filter_trace.update({
            "target_handle": phase1_result.target_handle.to_dict(),
            "top_k": legacy_top_m,
            "selected_skill_ids": [item.skill_id for item in aggregates[:legacy_top_m]],
            "top_k_filled": len(aggregates) >= legacy_top_m,
            "shortfall_reason": "eligible_recall_pool_exhausted" if len(aggregates) < legacy_top_m else "",
            "generated_at": _now_iso(),
        })
        write_json(artifacts["structural_project_filter"], filter_trace)
    selected_skills = list(aggregates[:legacy_top_m]) if legacy_top_m > 0 else []
    if shared_context_session_path:
        resolved_shared_context_session_path = Path(shared_context_session_path).expanduser().resolve()
        if not resolved_shared_context_session_path.exists():
            raise FileNotFoundError(
                f"shared_context_session_not_found:{resolved_shared_context_session_path}"
            )
        shared_context_session = load_shared_context_session(resolved_shared_context_session_path)
        shared_context_session_path = resolved_shared_context_session_path
    else:
        shared_context_session, shared_context_session_path = load_existing_shared_context_session(
            phase1_result.target_handle,
            output_root=output_root,
        )
    if shared_context_session is None:
        shared_context_session = build_shared_context_session(
            build_target_context_base(
                phase1_result.target_handle,
                output_root=output_root,
                config_path=config_path,
            ),
            output_root=output_root,
            same_class_limit=same_class_limit,
            related_test_limit=related_test_limit,
            graph_limit=graph_limit,
            graph_relation_types=graph_relation_types,
        )
        shared_context_session_path = materialize_shared_context_session(
            shared_context_session,
            output_root=output_root,
        )
    artifacts["shared_context_session"] = shared_context_session_path

    write_json(
        artifacts["unit_skill_routing"],
        {
            "schema_version": "bugforge.injector.phase2_unit_skill_routing.v1",
            "target_handle": phase1_result.target_handle.to_dict(),
            "routing_trace": routing_trace,
            "aggregated_skills": [item.to_dict() for item in aggregates],
            "generated_at": _now_iso(),
        },
    )
    write_json(
        artifacts["orphan_units"],
        {
            "schema_version": "bugforge.injector.phase2_orphan_units.v1",
            "target_handle": phase1_result.target_handle.to_dict(),
            "orphan_units": [item.to_dict() for item in orphan_units],
            "generated_at": _now_iso(),
        },
    )
    write_json(
        artifacts["selected_skills"],
        {
            "schema_version": "bugforge.injector.phase2_selected_skills.v1",
            "target_handle": phase1_result.target_handle.to_dict(),
            "selection_policy": request_payload["options"]["skill_selection_policy"],
            "skill_retrieval_mode": normalized_skill_retrieval_mode,
            "aggregated_skill_count": len(aggregates),
            "selected_skills": [item.to_dict() for item in selected_skills],
            "generated_at": _now_iso(),
        },
    )

    per_skill_results: list[Phase2SkillResult] = []
    for rank, aggregate in enumerate(selected_skills, start=1):
        context_snapshot = hydrate_skill_context(
            phase1_result.target_handle,
            aggregate,
            output_root=output_root,
            same_class_limit=same_class_limit,
            related_test_limit=related_test_limit,
            graph_limit=graph_limit,
            graph_relation_types=graph_relation_types,
            shared_context_session=shared_context_session,
            config_path=config_path,
        )
        try:
            plan_candidates, plan_generation_trace = build_agent_plan_candidates(
                phase1_result,
                aggregate,
                context_snapshot,
                max_plans_per_skill=max_plans_per_skill,
                config_path=config_path,
            )
            validation_results = [
                validate_plan_candidate(phase1_result, candidate)
                for candidate in plan_candidates
            ]
        except Exception as exc:
            plan_candidates = []
            plan_generation_trace = {
                "status": "plan_generation_failed",
                "error_type": type(exc).__name__,
                "error": str(exc),
                "skill_id": aggregate.skill_id,
            }
            validation_results = [
                PlanValidationResult(
                    plan_id="",
                    status="plan_generation_failed",
                    issues=[
                        PlanValidationIssue(
                            code="plan_generation_failed",
                            severity="error",
                            message=str(exc),
                            details={
                                "error_type": type(exc).__name__,
                                "skill_id": aggregate.skill_id,
                            },
                        )
                    ],
                    checks={},
                )
            ]
        skill_result = Phase2SkillResult(
            aggregate=aggregate,
            context_snapshot=context_snapshot,
            plan_candidates=plan_candidates,
            validation_results=validation_results,
            selected_plan_id="",
        )
        skill_result.selected_plan_id = _select_plan_id(skill_result)
        per_skill_results.append(skill_result)

        skill_dir = _skill_dir(artifacts["skills_root"], rank, aggregate.skill_id)
        write_json(
            skill_dir / "context_snapshot.json",
            {
                "schema_version": "bugforge.injector.phase2_context_snapshot.v1",
                "context_snapshot": context_snapshot.to_dict(),
                "generated_at": _now_iso(),
            },
        )
        write_json(
            skill_dir / "plan_candidates.json",
            {
                "schema_version": "bugforge.injector.phase2_plan_candidates.v1",
                "skill_id": aggregate.skill_id,
                "plan_candidates": [item.to_dict() for item in plan_candidates],
                "plan_generation_trace": dict(plan_generation_trace or {}),
                "generated_at": _now_iso(),
            },
        )
        write_json(
            skill_dir / "validation_trace.json",
            {
                "schema_version": "bugforge.injector.phase2_validation_trace.v1",
                "skill_id": aggregate.skill_id,
                "validation_results": [item.to_dict() for item in validation_results],
                "generated_at": _now_iso(),
            },
        )
        write_json(
            skill_dir / "selected_plan.json",
            {
                "schema_version": "bugforge.injector.phase2_selected_plan.v3",
                "phase": "phase2_agent_planning",
                "skill_id": aggregate.skill_id,
                **_selected_plan_payload(skill_result),
                "generated_at": _now_iso(),
            },
        )

    result = Phase2Result(
        schema_version="bugforge.injector.phase2_result.v6",
        phase="phase2_agent_planning",
        target_handle=phase1_result.target_handle,
        phase1_result_path=phase1_result_path,
        orphan_units=orphan_units,
        selected_skills=selected_skills,
        per_skill_results=per_skill_results,
        artifacts={key: str(value) for key, value in artifacts.items()},
        generated_at=_now_iso(),
    )
    write_json(artifacts["phase2_result"], result.to_dict())
    return result, artifacts["phase2_result"]


def run_injector_phase2_from_target(
    target_handle: TargetHandle | dict[str, Any],
    *,
    output_root: str | Path | None = None,
    target_forest_config: TargetForestConfig | dict[str, Any] | None = None,
    structure_index_path: str | Path | None = None,
    units_forest_path: str | Path | None = None,
    candidate_limit_per_view: int = 400,
    top_n: int = 50,
    top_m: int = 4,
    max_plans_per_skill: int = 1,
    same_class_limit: int = 2,
    related_test_limit: int = 2,
    graph_limit: int = 4,
    graph_relation_types: list[str] | None = None,
    unit_structure_index_path: str | Path | None = None,
    ast_bug_units_path: str | Path | None = None,
    enriched_units_path: str | Path | None = None,
    skill_registry_path: str | Path | None = None,
    online_index_path: str | Path | None = None,
    skill_retrieval_mode: str = "dual",
    structural_exclude_projects: list[str] | tuple[str, ...] | None = None,
    config_path: str | None = None,
    shared_context_session_path: str | Path | None = None,
) -> tuple[Phase2Result, Path]:
    phase1_result, phase1_result_path = run_injector_phase1(
        target_handle,
        output_root=output_root,
        target_forest_config=target_forest_config,
        structure_index_path=structure_index_path,
        units_forest_path=units_forest_path,
        candidate_limit_per_view=candidate_limit_per_view,
        top_n=top_n,
        config_path=config_path,
        **({"structural_exclude_projects": structural_exclude_projects}
           if structural_exclude_projects else {}),
    )
    return run_injector_phase2(
        phase1_result_path,
        output_root=output_root,
        top_m=top_m,
        max_plans_per_skill=max_plans_per_skill,
        same_class_limit=same_class_limit,
        related_test_limit=related_test_limit,
        graph_limit=graph_limit,
        graph_relation_types=graph_relation_types,
        unit_structure_index_path=unit_structure_index_path,
        ast_bug_units_path=ast_bug_units_path,
        enriched_units_path=enriched_units_path,
        skill_registry_path=skill_registry_path,
        online_index_path=online_index_path,
        skill_retrieval_mode=skill_retrieval_mode,
        **({"structural_exclude_projects": structural_exclude_projects}
           if structural_exclude_projects else {}),
        config_path=config_path,
        shared_context_session_path=shared_context_session_path,
    )


def render_phase2_summary(result: Phase2Result) -> str:
    lines = [
        f"instance_id: {result.target_handle.instance_id}",
        f"method_target_id: {result.target_handle.method_target_id}",
        f"phase: {result.phase}",
        f"selected_skills: {len(result.selected_skills)}",
        f"orphan_units: {len(result.orphan_units)}",
    ]
    for skill_result in result.per_skill_results[:5]:
        selected_plan = skill_result.selected_plan_id or "none"
        pool_sources = ",".join(
            str(item)
            for item in (skill_result.aggregate.aggregation_breakdown or {}).get("pool_sources") or []
        ) or "none"
        lines.append(
            f"- {skill_result.aggregate.skill_id} score={skill_result.aggregate.aggregated_score:.4f} "
            f"sources={pool_sources} plans={len(skill_result.plan_candidates)} selected_plan={selected_plan}"
        )
    return "\n".join(lines)

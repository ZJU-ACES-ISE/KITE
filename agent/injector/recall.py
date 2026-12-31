from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from agent.tools.context_tools import expand_same_class, expand_text_context, get_related_tests, retrieve_context
from agent.tools.graph_tools import walk_method_graph

from .hypothesis import build_hypotheses
from .recall_agent import plan_recall_decision
from .recall_session import (
    accumulated_context_summary,
    build_target_handle,
    grouped_context_snapshot,
    initialize_recall_session,
    merge_context_units,
    recall_artifact_dir,
    text_context_seed_ids,
)
from .skill_store import SkillStore
from .types import CandidateSkill, Phase1Result, RecallSessionState, TargetHandle


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _normalize_target_handle(
    target_handle: TargetHandle | dict[str, Any],
    *,
    output_root: str | Path | None = None,
) -> TargetHandle:
    if isinstance(target_handle, TargetHandle):
        if target_handle.method_source:
            return target_handle
        return build_target_handle(
            target_handle.instance_id,
            target_handle.method_target_id,
            output_root=output_root,
        )
    payload = dict(target_handle)
    if not str(payload.get("method_source") or "").strip():
        return build_target_handle(
            str(payload.get("instance_id") or ""),
            str(payload.get("method_target_id") or ""),
            output_root=output_root,
        )
    return TargetHandle.from_payload(payload)


def _execute_tool_request(
    request: dict[str, Any],
    session: RecallSessionState,
    *,
    output_root: str | Path | None = None,
    prefer_ast: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    tool_name = str(request.get("tool_name") or "")
    kwargs = dict(request.get("kwargs") or {})
    kwargs["output_root"] = output_root

    if tool_name == "retrieve_context":
        package, output_path = retrieve_context(
            kwargs.pop("instance_id"),
            purpose=kwargs.pop("purpose", "injection_planning"),
            method_target_id=kwargs.pop("method_target_id", None),
            essential_query=kwargs.pop("essential_query", ""),
            extra_requirements=kwargs.pop("extra_requirements", None),
            constraints=kwargs.pop("constraints", None),
            budget=kwargs.pop("budget", None),
            output_root=kwargs.pop("output_root", None),
            prefer_ast=prefer_ast,
        )
        return [dict(unit) for unit in package.get("context_units") or []], {
            "tool_name": tool_name,
            "retrieval_output_path": str(output_path),
            "selected_units": len(package.get("context_units") or []),
            "stats": dict(package.get("stats") or {}),
        }

    if tool_name == "expand_same_class":
        payload = expand_same_class(
            kwargs.pop("instance_id"),
            kwargs.pop("method_target_id"),
            limit=kwargs.pop("limit", 8),
            output_root=kwargs.pop("output_root", None),
        )
        units = [dict(unit) for unit in payload.get("sibling_methods") or []]
        return units, {
            "tool_name": tool_name,
            "selected_units": len(units),
        }

    if tool_name == "get_related_tests":
        payload = get_related_tests(
            kwargs.pop("instance_id"),
            kwargs.pop("method_target_id"),
            limit=kwargs.pop("limit", 8),
            output_root=kwargs.pop("output_root", None),
        )
        units = [dict(unit) for unit in payload.get("tests") or []]
        return units, {
            "tool_name": tool_name,
            "selected_units": len(units),
        }

    if tool_name == "walk_method_graph":
        payload = walk_method_graph(
            kwargs.pop("instance_id"),
            method_target_id=kwargs.pop("method_target_id"),
            relation_types=kwargs.pop("relation_types", None),
            max_hops=kwargs.pop("max_hops", 1),
            limit=kwargs.pop("limit", 20),
            output_root=kwargs.pop("output_root", None),
        )
        units = [dict(unit) for unit in payload.get("context_units") or []]
        return units, {
            "tool_name": tool_name,
            "selected_units": len(units),
            "visited_symbol_nodes": len(payload.get("visited_symbol_nodes") or []),
            "visited_text_nodes": len(payload.get("visited_text_nodes") or []),
            "relations": len(payload.get("relations") or []),
        }

    if tool_name == "expand_text_context":
        seeds = text_context_seed_ids(session)
        if not seeds:
            return [], {
                "tool_name": tool_name,
                "selected_units": 0,
                "skipped": True,
                "reason": "no_text_seed_available",
            }
        seed = seeds[0]
        payload_kwargs = {
            "instance_id": kwargs.pop("instance_id"),
            "hops": kwargs.pop("hops", 1),
            "output_root": kwargs.pop("output_root", None),
        }
        if str(seed).startswith("ctx:"):
            payload_kwargs["context_id"] = seed
        else:
            payload_kwargs["text_node_id"] = seed
        payload = expand_text_context(**payload_kwargs)
        units = [dict(unit) for unit in payload.get("context_units") or []]
        return units, {
            "tool_name": tool_name,
            "selected_units": len(units),
            "seed": seed,
        }

    raise KeyError(f"Unsupported retrieval tool: {tool_name}")


def _dedupe_candidate_skills(candidates: list[CandidateSkill]) -> list[CandidateSkill]:
    best: dict[str, CandidateSkill] = {}
    for candidate in candidates:
        current = best.get(candidate.skill_id)
        if current is None or float(candidate.score) > float(current.score):
            best[candidate.skill_id] = candidate
    result = list(best.values())
    result.sort(
        key=lambda item: (
            -float(item.score),
            -int(item.group_size or 0),
            item.skill_id,
        )
    )
    return result


def _artifact_paths(target_handle: TargetHandle, *, output_root: str | Path | None = None) -> dict[str, Path]:
    artifact_root = recall_artifact_dir(target_handle, output_root=output_root)
    return {
        "artifact_root": artifact_root,
        "request": artifact_root / "request.json",
        "method_target": artifact_root / "method_target.json",
        "session_state": artifact_root / "session_state.json",
        "recall_trace": artifact_root / "recall_trace.json",
        "accumulated_context": artifact_root / "accumulated_context.json",
        "hypotheses": artifact_root / "hypotheses.json",
        "candidate_skills": artifact_root / "candidate_skills.json",
        "phase1_result": artifact_root / "phase1_result.json",
    }


def run_injector_phase1(
    target_handle: TargetHandle | dict[str, Any],
    *,
    output_root: str | Path | None = None,
    prefer_ast: bool = False,
    max_recall_rounds: int = 3,
    skill_top_k: int = 5,
    online_index_path: str | Path | None = None,
    skill_registry_path: str | Path | None = None,
) -> tuple[Phase1Result, Path]:
    resolved_target_handle = _normalize_target_handle(target_handle, output_root=output_root)
    session = initialize_recall_session(
        resolved_target_handle,
        max_recall_rounds=max_recall_rounds,
        output_root=output_root,
    )
    artifacts = _artifact_paths(resolved_target_handle, output_root=output_root)

    _write_json(
        artifacts["request"],
        {
            "schema_version": "bugforge.injector.phase1_request.v1",
            "phase": "phase1_iterative_recall",
            "target_handle": resolved_target_handle.to_dict(),
            "options": {
                "prefer_ast": bool(prefer_ast),
                "max_recall_rounds": max(int(max_recall_rounds), 0),
                "skill_top_k": max(int(skill_top_k), 0),
            },
            "generated_at": _now_iso(),
        },
    )
    _write_json(artifacts["method_target"], resolved_target_handle.to_dict())

    while True:
        decision = plan_recall_decision(session)
        round_trace: dict[str, Any] = {
            "round_index": decision.round_index,
            "decision": decision.to_dict(),
            "tool_results": [],
        }
        if not decision.needs_more_context:
            session.stop_reason = decision.stop_reason or "agent_ready"
            session.recall_rounds.append(round_trace)
            break

        round_added = 0
        round_added_context_ids: list[str] = []
        for tool_request in decision.tool_requests:
            units, tool_meta = _execute_tool_request(
                tool_request,
                session,
                output_root=output_root,
                prefer_ast=prefer_ast,
            )
            added = merge_context_units(
                session,
                units,
                source_tool=str(tool_meta.get("tool_name") or ""),
                retrieval_round=decision.round_index,
            )
            round_added += len(added)
            round_added_context_ids.extend(
                [
                    item.context_id or item.symbol_id
                    for item in added
                    if item.context_id or item.symbol_id
                ]
            )
            tool_meta["new_units"] = len(added)
            tool_meta["new_context_ids"] = round_added_context_ids[-len(added) :] if added else []
            round_trace["tool_results"].append(tool_meta)

        session.last_round_new_units = round_added
        if round_added <= 0:
            session.stagnation_rounds += 1
        else:
            session.stagnation_rounds = 0
        round_trace["round_added_units"] = round_added
        round_trace["round_added_context_ids"] = round_added_context_ids
        round_trace["accumulated_context_summary"] = accumulated_context_summary(session)
        session.recall_rounds.append(round_trace)

        if decision.round_index >= session.max_recall_rounds:
            session.stop_reason = "max_recall_rounds_reached"
            break
        if session.stagnation_rounds > 0:
            session.stop_reason = "stagnated"
            break

    if not session.stop_reason:
        session.stop_reason = "agent_ready"

    hypotheses = build_hypotheses(
        resolved_target_handle,
        session.accumulated_context,
        max_hypotheses=4,
    )
    skill_store = SkillStore(
        online_index_path=online_index_path,
        skill_registry_path=skill_registry_path,
    )
    candidate_skills: list[CandidateSkill] = []
    per_hypothesis_candidates: dict[str, list[dict[str, Any]]] = {}
    for hypothesis in hypotheses:
        recalled = skill_store.coarse_recall(hypothesis, top_k=skill_top_k)
        per_hypothesis_candidates[hypothesis.hypothesis_id] = [item.to_dict() for item in recalled]
        candidate_skills.extend(recalled)
    candidate_skills = _dedupe_candidate_skills(candidate_skills)

    _write_json(artifacts["session_state"], session.to_dict())
    _write_json(artifacts["recall_trace"], session.recall_rounds)
    _write_json(
        artifacts["accumulated_context"],
        {
            "schema_version": "bugforge.injector.accumulated_context.v1",
            "target_handle": resolved_target_handle.to_dict(),
            "grouped_by_file": grouped_context_snapshot(session),
            "summary": accumulated_context_summary(session),
            "generated_at": _now_iso(),
        },
    )
    _write_json(
        artifacts["hypotheses"],
        {
            "schema_version": "bugforge.injector.hypotheses.v1",
            "target_handle": resolved_target_handle.to_dict(),
            "stop_reason": session.stop_reason,
            "hypotheses": [item.to_dict() for item in hypotheses],
            "generated_at": _now_iso(),
        },
    )
    _write_json(
        artifacts["candidate_skills"],
        {
            "schema_version": "bugforge.injector.candidate_skills.v1",
            "target_handle": resolved_target_handle.to_dict(),
            "per_hypothesis": per_hypothesis_candidates,
            "union_top_candidates": [item.to_dict() for item in candidate_skills],
            "generated_at": _now_iso(),
        },
    )

    result = Phase1Result(
        schema_version="bugforge.injector.phase1_result.v1",
        phase="phase1_iterative_recall",
        target_handle=resolved_target_handle,
        session_state=session,
        hypotheses=hypotheses,
        candidate_skills=candidate_skills,
        artifacts={key: str(path) for key, path in artifacts.items()},
        stop_reason=session.stop_reason,
        generated_at=_now_iso(),
    )
    _write_json(artifacts["phase1_result"], result.to_dict())
    return result, artifacts["phase1_result"]


def render_phase1_summary(result: Phase1Result) -> str:
    session = result.session_state
    counts = session.context_counts()
    lines = [
        f"instance_id: {result.target_handle.instance_id}",
        f"method_target_id: {result.target_handle.method_target_id}",
        f"stop_reason: {result.stop_reason}",
        f"recall_rounds: {len(session.recall_rounds)}",
        f"accumulated_context: {counts.get('total', 0)}",
        f"hypotheses: {len(result.hypotheses)}",
        f"candidate_skills: {len(result.candidate_skills)}",
    ]
    for candidate in result.candidate_skills[:5]:
        lines.append(
            f"- {candidate.skill_id} score={candidate.score:.4f} {candidate.skill_name}"
        )
    return "\n".join(lines)

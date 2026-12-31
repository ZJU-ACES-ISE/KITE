"""Structural retrieval for a single Java callable, without an LLM."""

from datetime import datetime, timezone
from pathlib import Path

from javalang.parser import JavaSyntaxError
from javalang.tokenizer import LexerError

from support.frozen_method_target import java_callables
from .injector.skill_router import route_units_to_skills
from .injector.structural_types import StructuralPhase1Result, TargetSemanticProfile
from .injector.target_forest import enumerate_target_forests
from .injector.types import TargetHandle
from .injector.unit_recall import recall_top_units
from .injector.unit_recall_store import UnitRecallStore


def preview(source: Path, method: str, line: int | None = None) -> dict:
    try:
        parsed = java_callables(source.read_text(encoding="utf-8"), source.as_posix())
    except (JavaSyntaxError, LexerError) as exc:
        raise ValueError(f"Cannot parse {source} with javalang") from exc
    matches = [entry for entry in parsed if entry["callable_identity"][1] == method
               and (line is None or entry["start_line"] == line)]
    if not matches:
        raise ValueError(f"No matching method {method} in {source}")
    if len(matches) > 1:
        lines = ", ".join(str(entry["start_line"]) for entry in matches)
        raise ValueError(f"Multiple matches for {method}. Specify --line from {lines}")
    entry = matches[0]
    target = TargetHandle.from_payload({
        **entry, "instance_id": f"local:{source.name}",
        "method_target_id": f"{method}@{entry['start_line']}",
    })
    views = enumerate_target_forests(target)
    profile = TargetSemanticProfile.from_payload({})
    raw, diverse, _ = recall_top_units(
        target, views, store=UnitRecallStore(), target_semantic_profile=profile, top_n=50,
    )
    phase = StructuralPhase1Result(
        schema_version="1", phase="structural_preview", target_handle=target,
        target_semantic_profile=profile, target_forests=views, top_units_raw=raw,
        top_units_diversified=diverse, options={}, artifacts={},
        generated_at=datetime.now(timezone.utc).isoformat(),
    )
    ranked, _, _ = route_units_to_skills(phase, retrieval_mode="structural_only")
    return {
        "mode": "structural_only",
        "method": target.method_signature,
        "retrieved_units": len(raw),
        "mechanisms": [
            {"id": item.skill_id, "name": item.skill_name, "evidence": item.primary_unit_id}
            for item in ranked[:4]
        ],
    }

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from units_library.forest_types import AnchorRecord, ForestRecord

from .types import TargetHandle, json_ready


@dataclass(slots=True)
class TargetSemanticProfile:
    applicability_summary: str
    bug_mechanism_summary: str
    injection_intent_summary: str
    draft_applicability_summary: str = ""
    draft_bug_mechanism_summary: str = ""
    draft_injection_intent_summary: str = ""
    normalization_status: str = ""
    normalization_meta: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_payload(cls, payload: dict[str, Any]) -> "TargetSemanticProfile":
        return cls(
            applicability_summary=str(payload.get("applicability_summary") or ""),
            bug_mechanism_summary=str(payload.get("bug_mechanism_summary") or ""),
            injection_intent_summary=str(payload.get("injection_intent_summary") or ""),
            draft_applicability_summary=str(payload.get("draft_applicability_summary") or ""),
            draft_bug_mechanism_summary=str(payload.get("draft_bug_mechanism_summary") or ""),
            draft_injection_intent_summary=str(payload.get("draft_injection_intent_summary") or ""),
            normalization_status=str(payload.get("normalization_status") or ""),
            normalization_meta=dict(payload.get("normalization_meta") or {}),
        )

    def to_dict(self) -> dict[str, Any]:
        return json_ready(self)


@dataclass(slots=True)
class TargetForestView:
    view_id: str
    view_kind: str
    salience_score: float
    trigger_reasons: list[str]
    forest: ForestRecord
    source_summary: str = ""
    build_meta: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_payload(cls, payload: dict[str, Any]) -> "TargetForestView":
        forest_payload = dict(payload.get("forest") or {})
        anchors = tuple(
            AnchorRecord(
                anchor_kind=str(item.get("anchor_kind") or ""),
                anchor_sig=str(item.get("anchor_sig") or ""),
            )
            for item in forest_payload.get("anchors") or []
            if isinstance(item, dict)
        )
        forest = ForestRecord(
            forest_id=str(forest_payload.get("forest_id") or ""),
            root_label=str(forest_payload.get("root_label") or ""),
            anchors=anchors,
            relation_sigs=tuple(str(item) for item in forest_payload.get("relation_sigs") or []),
            bucket_key=str(forest_payload.get("bucket_key") or ""),
            forest_sig=str(forest_payload.get("forest_sig") or ""),
        )
        return cls(
            view_id=str(payload.get("view_id") or ""),
            view_kind=str(payload.get("view_kind") or ""),
            salience_score=float(payload.get("salience_score") or 0.0),
            trigger_reasons=[str(item) for item in payload.get("trigger_reasons") or []],
            forest=forest,
            source_summary=str(payload.get("source_summary") or ""),
            build_meta=dict(payload.get("build_meta") or {}),
        )

    def to_dict(self) -> dict[str, Any]:
        return json_ready(self)


@dataclass(slots=True)
class UnitRecallHit:
    unit_id: str
    skill_id: str
    score: float
    diversified_score: float
    score_breakdown: dict[str, Any]
    matched_view_id: str
    matched_view_kind: str
    unit_forest_sig: str
    target_forest_sig: str
    strategy: str
    quality_tier: str
    hit_count: int = 1
    matched_view_ids: list[str] = field(default_factory=list)

    @classmethod
    def from_payload(cls, payload: dict[str, Any]) -> "UnitRecallHit":
        return cls(
            unit_id=str(payload.get("unit_id") or ""),
            skill_id=str(payload.get("skill_id") or ""),
            score=float(payload.get("score") or 0.0),
            diversified_score=float(payload.get("diversified_score") or payload.get("score") or 0.0),
            score_breakdown=dict(payload.get("score_breakdown") or {}),
            matched_view_id=str(payload.get("matched_view_id") or ""),
            matched_view_kind=str(payload.get("matched_view_kind") or ""),
            unit_forest_sig=str(payload.get("unit_forest_sig") or ""),
            target_forest_sig=str(payload.get("target_forest_sig") or ""),
            strategy=str(payload.get("strategy") or ""),
            quality_tier=str(payload.get("quality_tier") or ""),
            hit_count=int(payload.get("hit_count") or 1),
            matched_view_ids=[str(item) for item in payload.get("matched_view_ids") or []],
        )

    def to_dict(self) -> dict[str, Any]:
        return json_ready(self)


@dataclass(slots=True)
class StructuralPhase1Result:
    schema_version: str
    phase: str
    target_handle: TargetHandle
    target_semantic_profile: TargetSemanticProfile
    target_forests: list[TargetForestView]
    top_units_raw: list[UnitRecallHit]
    top_units_diversified: list[UnitRecallHit]
    options: dict[str, Any]
    artifacts: dict[str, str]
    generated_at: str

    @classmethod
    def from_payload(cls, payload: dict[str, Any]) -> "StructuralPhase1Result":
        return cls(
            schema_version=str(payload.get("schema_version") or ""),
            phase=str(payload.get("phase") or ""),
            target_handle=TargetHandle.from_payload(dict(payload.get("target_handle") or {})),
            target_semantic_profile=TargetSemanticProfile.from_payload(
                dict(payload.get("target_semantic_profile") or {})
            ),
            target_forests=[
                TargetForestView.from_payload(item)
                for item in payload.get("target_forests") or []
                if isinstance(item, dict)
            ],
            top_units_raw=[
                UnitRecallHit.from_payload(item)
                for item in payload.get("top_units_raw") or []
                if isinstance(item, dict)
            ],
            top_units_diversified=[
                UnitRecallHit.from_payload(item)
                for item in payload.get("top_units_diversified") or []
                if isinstance(item, dict)
            ],
            options=dict(payload.get("options") or {}),
            artifacts={
                str(key): str(value)
                for key, value in dict(payload.get("artifacts") or {}).items()
            },
            generated_at=str(payload.get("generated_at") or ""),
        )

    def to_dict(self) -> dict[str, Any]:
        return json_ready(self)

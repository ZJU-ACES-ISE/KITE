from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .types import ContextItem, TargetHandle, json_ready


@dataclass(slots=True)
class ViewFeatureVector:
    view_id: str
    view_kind: str
    forest_sig: str
    bucket_key: str
    anchor_pairs: list[str] = field(default_factory=list)
    relation_sigs: list[str] = field(default_factory=list)
    trigger_reasons: list[str] = field(default_factory=list)
    source_summary: str = ""
    statement_line: int = 0
    statement_ordinal: int = 0
    build_meta: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_payload(cls, payload: dict[str, Any]) -> "ViewFeatureVector":
        return cls(
            view_id=str(payload.get("view_id") or ""),
            view_kind=str(payload.get("view_kind") or ""),
            forest_sig=str(payload.get("forest_sig") or ""),
            bucket_key=str(payload.get("bucket_key") or ""),
            anchor_pairs=[str(item) for item in payload.get("anchor_pairs") or []],
            relation_sigs=[str(item) for item in payload.get("relation_sigs") or []],
            trigger_reasons=[str(item) for item in payload.get("trigger_reasons") or []],
            source_summary=str(payload.get("source_summary") or ""),
            statement_line=int(payload.get("statement_line") or 0),
            statement_ordinal=int(payload.get("statement_ordinal") or 0),
            build_meta=dict(payload.get("build_meta") or {}),
        )

    def to_dict(self) -> dict[str, Any]:
        return json_ready(self)


@dataclass(slots=True)
class UnitEvidenceBinding:
    unit_id: str
    skill_id: str
    score: float
    diversified_score: float
    hit_count: int
    matched_view_ids: list[str] = field(default_factory=list)
    matched_view_kind: str = ""
    unit_forest_sig: str = ""
    target_forest_sig: str = ""
    strategy: str = ""
    quality_tier: str = ""
    score_breakdown: dict[str, Any] = field(default_factory=dict)
    unit_metadata: dict[str, Any] = field(default_factory=dict)
    view_feature_vectors: list[ViewFeatureVector] = field(default_factory=list)

    @classmethod
    def from_payload(cls, payload: dict[str, Any]) -> "UnitEvidenceBinding":
        return cls(
            unit_id=str(payload.get("unit_id") or ""),
            skill_id=str(payload.get("skill_id") or ""),
            score=float(payload.get("score") or 0.0),
            diversified_score=float(payload.get("diversified_score") or 0.0),
            hit_count=int(payload.get("hit_count") or 0),
            matched_view_ids=[str(item) for item in payload.get("matched_view_ids") or []],
            matched_view_kind=str(payload.get("matched_view_kind") or ""),
            unit_forest_sig=str(payload.get("unit_forest_sig") or ""),
            target_forest_sig=str(payload.get("target_forest_sig") or ""),
            strategy=str(payload.get("strategy") or ""),
            quality_tier=str(payload.get("quality_tier") or ""),
            score_breakdown=dict(payload.get("score_breakdown") or {}),
            unit_metadata=dict(payload.get("unit_metadata") or {}),
            view_feature_vectors=[
                ViewFeatureVector.from_payload(item)
                for item in payload.get("view_feature_vectors") or []
                if isinstance(item, dict)
            ],
        )

    def to_dict(self) -> dict[str, Any]:
        return json_ready(self)


@dataclass(slots=True)
class OrphanUnitRecord:
    unit_id: str
    reason: str
    binding: UnitEvidenceBinding

    def to_dict(self) -> dict[str, Any]:
        return json_ready(self)


@dataclass(slots=True)
class SkillCardSnapshot:
    skill_id: str
    skill_name: str
    status: str
    source_group_id: str
    group_size: int
    group_cohesion_score: float
    focus_keywords: list[str] = field(default_factory=list)
    applicability_summary: str = ""
    bug_mechanism_summary: str = ""
    injection_intent_summary: str = ""
    expected_failure_signal: str = ""
    retrieval_text: str = ""
    unsafe_contexts: list[str] = field(default_factory=list)
    representative_unit_ids: list[str] = field(default_factory=list)
    evidence_unit_ids: list[str] = field(default_factory=list)
    path: str = ""

    @classmethod
    def from_payload(cls, payload: dict[str, Any]) -> "SkillCardSnapshot":
        return cls(
            skill_id=str(payload.get("skill_id") or ""),
            skill_name=str(payload.get("skill_name") or ""),
            status=str(payload.get("status") or ""),
            source_group_id=str(payload.get("source_group_id") or ""),
            group_size=int(payload.get("group_size") or 0),
            group_cohesion_score=float(payload.get("group_cohesion_score") or 0.0),
            focus_keywords=[str(item) for item in payload.get("focus_keywords") or []],
            applicability_summary=str(payload.get("applicability_summary") or ""),
            bug_mechanism_summary=str(payload.get("bug_mechanism_summary") or ""),
            injection_intent_summary=str(payload.get("injection_intent_summary") or ""),
            expected_failure_signal=str(payload.get("expected_failure_signal") or ""),
            retrieval_text=str(payload.get("retrieval_text") or ""),
            unsafe_contexts=[str(item) for item in payload.get("unsafe_contexts") or []],
            representative_unit_ids=[str(item) for item in payload.get("representative_unit_ids") or []],
            evidence_unit_ids=[str(item) for item in payload.get("evidence_unit_ids") or []],
            path=str(payload.get("path") or ""),
        )

    def to_dict(self) -> dict[str, Any]:
        return json_ready(self)


@dataclass(slots=True)
class SkillCandidateAggregate:
    skill_id: str
    skill_name: str
    aggregated_score: float
    aggregation_breakdown: dict[str, Any]
    primary_unit_id: str
    supporting_unit_ids: list[str] = field(default_factory=list)
    matched_view_ids: list[str] = field(default_factory=list)
    distinct_target_regions: list[int] = field(default_factory=list)
    evidence_count: int = 0
    selection_reason: str = ""
    skill_card: SkillCardSnapshot | None = None
    unit_bindings: list[UnitEvidenceBinding] = field(default_factory=list)

    @classmethod
    def from_payload(cls, payload: dict[str, Any]) -> "SkillCandidateAggregate":
        skill_card_payload = payload.get("skill_card")
        return cls(
            skill_id=str(payload.get("skill_id") or ""),
            skill_name=str(payload.get("skill_name") or ""),
            aggregated_score=float(payload.get("aggregated_score") or 0.0),
            aggregation_breakdown=dict(payload.get("aggregation_breakdown") or {}),
            primary_unit_id=str(payload.get("primary_unit_id") or ""),
            supporting_unit_ids=[str(item) for item in payload.get("supporting_unit_ids") or []],
            matched_view_ids=[str(item) for item in payload.get("matched_view_ids") or []],
            distinct_target_regions=[int(item) for item in payload.get("distinct_target_regions") or []],
            evidence_count=int(payload.get("evidence_count") or 0),
            selection_reason=str(payload.get("selection_reason") or ""),
            skill_card=SkillCardSnapshot.from_payload(dict(skill_card_payload))
            if isinstance(skill_card_payload, dict)
            else None,
            unit_bindings=[
                UnitEvidenceBinding.from_payload(item)
                for item in payload.get("unit_bindings") or []
                if isinstance(item, dict)
            ],
        )

    def to_dict(self) -> dict[str, Any]:
        return json_ready(self)


@dataclass(slots=True)
class SkillContextSnapshot:
    skill_id: str
    target_handle: TargetHandle
    primary_unit_id: str
    context_items: list[ContextItem] = field(default_factory=list)
    retrieval_trace: list[dict[str, Any]] = field(default_factory=list)
    summary: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_payload(cls, payload: dict[str, Any]) -> "SkillContextSnapshot":
        return cls(
            skill_id=str(payload.get("skill_id") or ""),
            target_handle=TargetHandle.from_payload(dict(payload.get("target_handle") or {})),
            primary_unit_id=str(payload.get("primary_unit_id") or ""),
            context_items=[
                ContextItem.from_runtime_unit(
                    dict(item),
                    source_tool=str(item.get("source_tool") or ""),
                    retrieval_round=int(item.get("retrieval_round") or 0),
                )
                for item in payload.get("context_items") or []
                if isinstance(item, dict)
            ],
            retrieval_trace=[dict(item) for item in payload.get("retrieval_trace") or [] if isinstance(item, dict)],
            summary=dict(payload.get("summary") or {}),
        )

    def to_dict(self) -> dict[str, Any]:
        return json_ready(self)


@dataclass(slots=True)
class PlanAnchor:
    view_id: str
    view_kind: str
    anchor_sig: str
    target_forest_sig: str
    statement_line: int = 0
    statement_ordinal: int = 0
    search_policy: str = ""
    uniqueness_status: str = ""

    @classmethod
    def from_payload(cls, payload: dict[str, Any]) -> "PlanAnchor":
        return cls(
            view_id=str(payload.get("view_id") or ""),
            view_kind=str(payload.get("view_kind") or ""),
            anchor_sig=str(payload.get("anchor_sig") or ""),
            target_forest_sig=str(payload.get("target_forest_sig") or ""),
            statement_line=int(payload.get("statement_line") or 0),
            statement_ordinal=int(payload.get("statement_ordinal") or 0),
            search_policy=str(payload.get("search_policy") or ""),
            uniqueness_status=str(payload.get("uniqueness_status") or ""),
        )

    def to_dict(self) -> dict[str, Any]:
        return json_ready(self)


@dataclass(slots=True)
class MechanismIntent:
    family: str
    subtype: str
    summary: str
    expected_behavior_shift: str
    rationale: str = ""
    evidence_unit_ids: list[str] = field(default_factory=list)
    constraints: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_payload(cls, payload: dict[str, Any]) -> "MechanismIntent":
        return cls(
            family=str(payload.get("family") or ""),
            subtype=str(payload.get("subtype") or ""),
            summary=str(payload.get("summary") or ""),
            expected_behavior_shift=str(payload.get("expected_behavior_shift") or ""),
            rationale=str(payload.get("rationale") or ""),
            evidence_unit_ids=[str(item) for item in payload.get("evidence_unit_ids") or []],
            constraints=dict(payload.get("constraints") or {}),
        )

    def to_dict(self) -> dict[str, Any]:
        return json_ready(self)


@dataclass(slots=True)
class EditStep:
    # Legacy execution contract kept only for backward-compatible payload parsing.
    step_id: str
    operator: str
    role: str
    anchor: PlanAnchor
    parameters: dict[str, Any] = field(default_factory=dict)
    preconditions: list[str] = field(default_factory=list)
    validation_checks: list[str] = field(default_factory=list)
    depends_on: list[str] = field(default_factory=list)

    @classmethod
    def from_payload(cls, payload: dict[str, Any]) -> "EditStep":
        return cls(
            step_id=str(payload.get("step_id") or ""),
            operator=str(payload.get("operator") or ""),
            role=str(payload.get("role") or ""),
            anchor=PlanAnchor.from_payload(dict(payload.get("anchor") or {})),
            parameters=dict(payload.get("parameters") or {}),
            preconditions=[str(item) for item in payload.get("preconditions") or []],
            validation_checks=[str(item) for item in payload.get("validation_checks") or []],
            depends_on=[str(item) for item in payload.get("depends_on") or []],
        )

    def to_dict(self) -> dict[str, Any]:
        return json_ready(self)


@dataclass(slots=True)
class PlanDiff:
    diff_id: str
    anchor: PlanAnchor
    before: str
    after: str

    @classmethod
    def from_payload(cls, payload: dict[str, Any]) -> "PlanDiff":
        return cls(
            diff_id=str(payload.get("diff_id") or ""),
            anchor=PlanAnchor.from_payload(dict(payload.get("anchor") or {})),
            before=str(payload.get("before") or ""),
            after=str(payload.get("after") or ""),
        )

    def to_dict(self) -> dict[str, Any]:
        return json_ready(self)


@dataclass(slots=True)
class BehaviorProbe:
    kind: str
    selector: str = ""
    observation: str = ""

    @classmethod
    def from_payload(cls, payload: dict[str, Any]) -> "BehaviorProbe":
        return cls(
            kind=str(payload.get("kind") or ""),
            selector=str(payload.get("selector") or ""),
            observation=str(payload.get("observation") or ""),
        )

    def to_dict(self) -> dict[str, Any]:
        return json_ready(self)


@dataclass(slots=True)
class BehaviorDelta:
    probe: BehaviorProbe
    before_value: str
    after_value: str

    @classmethod
    def from_payload(cls, payload: dict[str, Any]) -> "BehaviorDelta":
        return cls(
            probe=BehaviorProbe.from_payload(dict(payload.get("probe") or {})),
            before_value=str(payload.get("before_value") or ""),
            after_value=str(payload.get("after_value") or ""),
        )

    def to_dict(self) -> dict[str, Any]:
        return json_ready(self)


def _legacy_mechanism_from_payload(payload: dict[str, Any]) -> MechanismIntent | None:
    edit_intent_payload = payload.get("edit_intent")
    if not isinstance(edit_intent_payload, dict):
        return None
    family = str(edit_intent_payload.get("family") or "")
    operator = str(edit_intent_payload.get("operator") or "")
    expected_behavior_shift = str(edit_intent_payload.get("expected_behavior_shift") or "")
    rationale = str(edit_intent_payload.get("rationale") or "")
    return MechanismIntent(
        family=family or "legacy_single_step",
        subtype=operator or "legacy_operator",
        summary=f"Legacy single-step operator plan using {operator or 'unknown_operator'}.",
        expected_behavior_shift=expected_behavior_shift,
        rationale=rationale,
        evidence_unit_ids=[str(payload.get("primary_unit_id") or "")] if str(payload.get("primary_unit_id") or "") else [],
        constraints={"legacy_payload": True},
    )


def _legacy_steps_from_payload(payload: dict[str, Any]) -> list[EditStep]:
    edit_steps_payload = payload.get("edit_steps")
    if isinstance(edit_steps_payload, list):
        return [
            EditStep.from_payload(dict(item))
            for item in edit_steps_payload
            if isinstance(item, dict)
        ]

    anchor_payload = payload.get("anchor")
    edit_spec_payload = payload.get("edit_spec")
    edit_intent_payload = payload.get("edit_intent")
    if not isinstance(anchor_payload, dict):
        return []
    anchor = PlanAnchor.from_payload(dict(anchor_payload))
    operator = ""
    if isinstance(edit_spec_payload, dict):
        operator = str(edit_spec_payload.get("operation") or "")
    if not operator and isinstance(edit_intent_payload, dict):
        operator = str(edit_intent_payload.get("operator") or "")
    return [
        EditStep(
            step_id="step:001",
            operator=operator,
            role=str((edit_intent_payload or {}).get("family") or "legacy_primary"),
            anchor=anchor,
            parameters=dict((edit_spec_payload or {}).get("parameters") or {}),
            preconditions=[str(item) for item in payload.get("preconditions") or []],
            validation_checks=[str(item) for item in payload.get("validation_checks") or []],
            depends_on=[],
        )
    ]


def _legacy_diffs_from_payload(payload: dict[str, Any]) -> list[PlanDiff]:
    diffs_payload = payload.get("diffs")
    if isinstance(diffs_payload, list):
        return [
            PlanDiff.from_payload(dict(item))
            for item in diffs_payload
            if isinstance(item, dict)
        ]

    diffs: list[PlanDiff] = []
    for step in _legacy_steps_from_payload(payload):
        before_text = str((step.parameters or {}).get("target_argument_text") or "")
        after_text = str((step.parameters or {}).get("replacement_text") or "")
        if not before_text and not after_text:
            continue
        diffs.append(
            PlanDiff(
                diff_id=step.step_id or "diff:legacy",
                anchor=step.anchor,
                before=before_text,
                after=after_text,
            )
        )
    return diffs


def _legacy_behavior_delta_from_payload(payload: dict[str, Any]) -> BehaviorDelta | None:
    behavior_payload = payload.get("behavior_delta")
    if isinstance(behavior_payload, dict):
        return BehaviorDelta.from_payload(dict(behavior_payload))

    mechanism_payload = payload.get("mechanism_intent")
    if isinstance(mechanism_payload, dict):
        expected_shift = str(mechanism_payload.get("expected_behavior_shift") or "")
        if expected_shift:
            return BehaviorDelta(
                probe=BehaviorProbe(kind="legacy_inferred"),
                before_value="",
                after_value=expected_shift,
            )

    legacy_edit_intent = payload.get("edit_intent")
    if isinstance(legacy_edit_intent, dict):
        expected_shift = str(legacy_edit_intent.get("expected_behavior_shift") or "")
        if expected_shift:
            return BehaviorDelta(
                probe=BehaviorProbe(kind="legacy_inferred"),
                before_value="",
                after_value=expected_shift,
            )
    return None


@dataclass(slots=True)
class InjectionPlanCandidate:
    plan_id: str
    skill_id: str
    target_handle: TargetHandle
    primary_unit_id: str
    supporting_unit_ids: list[str] = field(default_factory=list)
    matched_view_ids: list[str] = field(default_factory=list)
    mechanism_intent: MechanismIntent | None = None
    diffs: list[PlanDiff] = field(default_factory=list)
    behavior_delta: BehaviorDelta | None = None
    confidence: float = 0.0
    compiler_trace: dict[str, Any] = field(default_factory=dict)

    @property
    def primary_anchor(self) -> PlanAnchor | None:
        return self.diffs[0].anchor if self.diffs else None

    @property
    def anchor_view_ids(self) -> list[str]:
        result: list[str] = []
        seen: set[str] = set()
        for diff in self.diffs:
            view_id = str(diff.anchor.view_id or "")
            if not view_id or view_id in seen:
                continue
            seen.add(view_id)
            result.append(view_id)
        return result

    @classmethod
    def from_payload(cls, payload: dict[str, Any]) -> "InjectionPlanCandidate":
        mechanism_payload = payload.get("mechanism_intent")
        mechanism_intent = (
            MechanismIntent.from_payload(dict(mechanism_payload))
            if isinstance(mechanism_payload, dict)
            else _legacy_mechanism_from_payload(payload)
        )
        return cls(
            plan_id=str(payload.get("plan_id") or ""),
            skill_id=str(payload.get("skill_id") or ""),
            target_handle=TargetHandle.from_payload(dict(payload.get("target_handle") or {})),
            primary_unit_id=str(payload.get("primary_unit_id") or ""),
            supporting_unit_ids=[str(item) for item in payload.get("supporting_unit_ids") or []],
            matched_view_ids=[str(item) for item in payload.get("matched_view_ids") or []],
            mechanism_intent=mechanism_intent,
            diffs=_legacy_diffs_from_payload(payload),
            behavior_delta=_legacy_behavior_delta_from_payload(payload),
            confidence=float(payload.get("confidence") or 0.0),
            compiler_trace=dict(payload.get("compiler_trace") or {}),
        )

    def to_dict(self) -> dict[str, Any]:
        return json_ready(self)


@dataclass(slots=True)
class PlanValidationIssue:
    code: str
    severity: str
    message: str
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return json_ready(self)


@dataclass(slots=True)
class PlanValidationResult:
    plan_id: str
    status: str
    issues: list[PlanValidationIssue] = field(default_factory=list)
    checks: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return json_ready(self)


@dataclass(slots=True)
class Phase2SkillResult:
    aggregate: SkillCandidateAggregate
    context_snapshot: SkillContextSnapshot
    plan_candidates: list[InjectionPlanCandidate] = field(default_factory=list)
    validation_results: list[PlanValidationResult] = field(default_factory=list)
    selected_plan_id: str = ""

    def to_dict(self) -> dict[str, Any]:
        return json_ready(self)


@dataclass(slots=True)
class Phase2Result:
    schema_version: str
    phase: str
    target_handle: TargetHandle
    phase1_result_path: str
    orphan_units: list[OrphanUnitRecord] = field(default_factory=list)
    selected_skills: list[SkillCandidateAggregate] = field(default_factory=list)
    per_skill_results: list[Phase2SkillResult] = field(default_factory=list)
    artifacts: dict[str, str] = field(default_factory=dict)
    generated_at: str = ""

    def to_dict(self) -> dict[str, Any]:
        return json_ready(self)

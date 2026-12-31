from __future__ import annotations

from dataclasses import asdict, dataclass, field, is_dataclass
from typing import Any


def compact_ws(text: str | None) -> str:
    return " ".join(str(text or "").split()).strip()


def unique_list(values: list[str] | None) -> list[str]:
    result: list[str] = []
    seen: set[str] = set()
    for value in values or []:
        token = compact_ws(value)
        if not token:
            continue
        if token in seen:
            continue
        seen.add(token)
        result.append(token)
    return result


def json_ready(value: Any) -> Any:
    if is_dataclass(value):
        return {key: json_ready(item) for key, item in asdict(value).items()}
    if isinstance(value, dict):
        return {key: json_ready(item) for key, item in value.items()}
    if isinstance(value, list):
        return [json_ready(item) for item in value]
    return value


@dataclass(slots=True)
class TargetHandle:
    instance_id: str
    method_target_id: str
    file_path: str
    class_name: str
    method_signature: str
    method_source: str
    start_line: int
    end_line: int

    @classmethod
    def from_payload(cls, payload: dict[str, Any]) -> "TargetHandle":
        return cls(
            instance_id=str(payload.get("instance_id") or "").strip(),
            method_target_id=str(payload.get("method_target_id") or "").strip(),
            file_path=str(payload.get("file_path") or "").replace("\\", "/").strip(),
            class_name=str(payload.get("class_name") or "").strip(),
            method_signature=compact_ws(str(payload.get("method_signature") or "")),
            method_source=str(payload.get("method_source") or ""),
            start_line=int(payload.get("start_line") or 0),
            end_line=int(payload.get("end_line") or 0),
        )

    def to_dict(self) -> dict[str, Any]:
        return json_ready(self)


@dataclass(slots=True)
class ContextItem:
    context_id: str
    role: str
    file_path: str
    class_name: str
    method_signature: str
    start_line: int
    end_line: int
    snippet_text: str
    symbol_id: str = ""
    file_kind: str = ""
    source: str = ""
    source_tool: str = ""
    retrieval_round: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.role == "trigger_test":
            raise ValueError("Legacy trigger-test context is not supported. Rebuild the context.")

    @classmethod
    def from_runtime_unit(
        cls,
        unit: dict[str, Any],
        *,
        source_tool: str,
        retrieval_round: int,
    ) -> "ContextItem":
        metadata = {
            key: value
            for key, value in unit.items()
            if key
            not in {
                "context_id",
                "role",
                "file_path",
                "class_name",
                "method_signature",
                "start_line",
                "end_line",
                "snippet_text",
                "symbol_id",
                "file_kind",
                "source",
            }
        }
        return cls(
            context_id=str(unit.get("context_id") or "").strip(),
            role=str(unit.get("role") or "").strip(),
            file_path=str(unit.get("file_path") or "").replace("\\", "/").strip(),
            class_name=str(unit.get("class_name") or "").strip(),
            method_signature=compact_ws(str(unit.get("method_signature") or "")),
            start_line=int(unit.get("start_line") or 0),
            end_line=int(unit.get("end_line") or 0),
            snippet_text=str(unit.get("snippet_text") or ""),
            symbol_id=str(unit.get("symbol_id") or "").strip(),
            file_kind=str(unit.get("file_kind") or "").strip(),
            source=str(unit.get("source") or "").strip(),
            source_tool=source_tool,
            retrieval_round=max(int(retrieval_round), 0),
            metadata=metadata,
        )

    def identity(self) -> tuple[Any, ...]:
        if self.context_id:
            return ("context_id", self.context_id)
        return (
            self.role,
            self.file_path,
            self.class_name,
            self.method_signature,
            self.start_line,
            self.end_line,
            compact_ws(self.snippet_text),
        )

    def short_label(self) -> str:
        if self.method_signature:
            return self.method_signature
        if self.class_name:
            return self.class_name
        return self.file_path or self.context_id or self.role

    def to_dict(self) -> dict[str, Any]:
        return json_ready(self)


@dataclass(slots=True)
class RecallDecision:
    round_index: int
    needs_more_context: bool
    ready_for_hypothesis: bool
    reasoning: str
    requested_context_types: list[str] = field(default_factory=list)
    tool_requests: list[dict[str, Any]] = field(default_factory=list)
    coverage: dict[str, Any] = field(default_factory=dict)
    stop_reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return json_ready(self)


@dataclass(slots=True)
class Hypothesis:
    hypothesis_id: str
    summary: str
    bug_mechanism_summary: str
    injection_intent_summary: str
    rationale: str
    confidence: float
    family_tags: list[str] = field(default_factory=list)
    supporting_context_ids: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return json_ready(self)


@dataclass(slots=True)
class CandidateSkill:
    skill_id: str
    skill_name: str
    score: float
    score_breakdown: dict[str, Any]
    hypothesis_id: str
    status: str = ""
    source_group_id: str = ""
    group_size: int = 0
    focus_keywords: list[str] = field(default_factory=list)
    applicability_summary: str = ""
    bug_mechanism_summary: str = ""
    injection_intent_summary: str = ""
    expected_failure_signal: str = ""
    path: str = ""

    def to_dict(self) -> dict[str, Any]:
        return json_ready(self)


@dataclass(slots=True)
class RecallSessionState:
    schema_version: str
    phase: str
    target_handle: TargetHandle
    available_context_counts: dict[str, int]
    accumulated_context: list[ContextItem] = field(default_factory=list)
    recall_rounds: list[dict[str, Any]] = field(default_factory=list)
    max_recall_rounds: int = 3
    stagnation_rounds: int = 0
    last_round_new_units: int = 0
    stop_reason: str = ""
    notes: list[str] = field(default_factory=list)

    def context_counts(self) -> dict[str, int]:
        counts = {
            "same_class": 0,
            "relevant_test": 0,
            "readme_text": 0,
        }
        for item in self.accumulated_context:
            role = item.role
            if role == "sibling_method":
                counts["same_class"] += 1
            elif role == "relevant_test":
                counts["relevant_test"] += 1
            elif role == "readme_text":
                counts["readme_text"] += 1
        counts["related_tests"] = counts["relevant_test"]
        counts["total"] = len(self.accumulated_context)
        return counts

    def to_dict(self) -> dict[str, Any]:
        return json_ready(self)


@dataclass(slots=True)
class Phase1Result:
    schema_version: str
    phase: str
    target_handle: TargetHandle
    session_state: RecallSessionState
    hypotheses: list[Hypothesis]
    candidate_skills: list[CandidateSkill]
    artifacts: dict[str, str]
    stop_reason: str
    generated_at: str

    def to_dict(self) -> dict[str, Any]:
        return json_ready(self)

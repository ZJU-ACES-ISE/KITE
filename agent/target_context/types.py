from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from agent.injector.structural_types import TargetForestView, TargetSemanticProfile
from agent.injector.types import ContextItem, TargetHandle, json_ready


@dataclass(slots=True)
class NavigationHandle:
    handle_id: str
    handle_type: str
    label: str
    status: str = "frontier"
    priority: float = 0.0
    discovered_round: int = 0
    discovered_from: list[str] = field(default_factory=list)
    supporting_context_ids: list[str] = field(default_factory=list)
    last_round_touched: int = 0
    why_it_matters: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return json_ready(self)


@dataclass(slots=True)
class NavigationQuestion:
    question_id: str
    question: str
    question_type: str
    status: str = "open"
    supporting_handle_ids: list[str] = field(default_factory=list)
    supporting_context_ids: list[str] = field(default_factory=list)
    contradicting_context_ids: list[str] = field(default_factory=list)
    resolution_note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return json_ready(self)


@dataclass(slots=True)
class NavigationHypothesis:
    hypothesis_id: str
    statement: str
    status: str = "open"
    confidence: float = 0.0
    evidence_for: list[str] = field(default_factory=list)
    evidence_against: list[str] = field(default_factory=list)
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return json_ready(self)


@dataclass(slots=True)
class NavigationToolHistoryEntry:
    entry_id: str
    round_index: int
    tool_name: str
    request_fingerprint: str
    subgoal: str = ""
    outcome: str = ""
    new_units: int = 0
    new_roles: list[str] = field(default_factory=list)
    new_context_ids: list[str] = field(default_factory=list)
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return json_ready(self)


@dataclass(slots=True)
class NavigationMemory:
    schema_version: str
    target_handle: TargetHandle
    frontier_handles: list[NavigationHandle] = field(default_factory=list)
    open_questions: list[NavigationQuestion] = field(default_factory=list)
    hypothesis_board: list[NavigationHypothesis] = field(default_factory=list)
    tool_history: list[NavigationToolHistoryEntry] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    summary: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return json_ready(self)


@dataclass(slots=True)
class TargetContextBase:
    schema_version: str
    target_handle: TargetHandle
    target_forests: list[TargetForestView] = field(default_factory=list)
    target_semantic_profile: TargetSemanticProfile | None = None
    summary: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return json_ready(self)


SHARED_SESSION_SCHEMA = "bugforge.target_context.shared_session.v5"


@dataclass(slots=True)
class SharedContextSession:
    schema_version: str
    target_handle: TargetHandle
    target_context_base: TargetContextBase
    context_items: list[ContextItem] = field(default_factory=list)
    retrieval_trace: list[dict[str, Any]] = field(default_factory=list)
    planner_trace: list[dict[str, Any]] = field(default_factory=list)
    navigation_memory: NavigationMemory | None = None
    summary: dict[str, Any] = field(default_factory=dict)
    retrieval_mode: str = ""
    options: dict[str, Any] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    stop_reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return json_ready(self)

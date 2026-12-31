from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ..types import TargetHandle, json_ready


@dataclass(slots=True)
class SourceSpan:
    file_path: str
    start_line: int
    start_column: int
    end_line: int
    end_column: int
    start_offset: int
    end_offset: int

    def to_dict(self) -> dict[str, Any]:
        return json_ready(self)


@dataclass(slots=True)
class ResolvedAnchor:
    plan_id: str
    file_path: str
    view_id: str
    view_kind: str
    anchor_sig: str
    statement_ordinal: int
    node_type: str
    statement_span: SourceSpan
    statement_text: str
    condition_span: SourceSpan | None = None
    condition_text: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return json_ready(self)


@dataclass(slots=True)
class OperatorPatch:
    operator: str
    file_path: str
    span: SourceSpan
    before_text: str
    after_text: str
    unified_diff: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return json_ready(self)


@dataclass(slots=True)
class GateResult:
    name: str
    status: str
    command: list[str] = field(default_factory=list)
    cwd: str = ""
    returncode: int | None = None
    stdout_excerpt: str = ""
    stderr_excerpt: str = ""
    duration_seconds: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return json_ready(self)


@dataclass(slots=True)
class StepExecutionTrace:
    step_id: str
    operator: str
    role: str
    status: str
    resolved_anchor: ResolvedAnchor | None = None
    precheck_issues: list[dict[str, Any]] = field(default_factory=list)
    patch: OperatorPatch | None = None
    undo_patch: OperatorPatch | None = None
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    debug: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return json_ready(self)


@dataclass(slots=True)
class ExecutionTrace:
    schema_version: str
    execution_id: str
    plan_id: str
    operator: str
    mechanism_family: str
    mechanism_subtype: str
    target_handle: TargetHandle
    workspace_dir: str
    base_checkout_dir: str
    final_status: str
    resolved_anchor: ResolvedAnchor | None = None
    precheck_issues: list[dict[str, Any]] = field(default_factory=list)
    patch: OperatorPatch | None = None
    step_results: list[StepExecutionTrace] = field(default_factory=list)
    compile_gate: GateResult | None = None
    test_gate: GateResult | None = None
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    semantic_validation: dict[str, Any] = field(default_factory=dict)
    artifacts: dict[str, str] = field(default_factory=dict)
    generated_at: str = ""

    def to_dict(self) -> dict[str, Any]:
        return json_ready(self)

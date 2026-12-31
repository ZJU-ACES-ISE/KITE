from __future__ import annotations

from typing import Any

from ..patch_writer import build_unified_diff, span_from_offsets
from ..types import OperatorPatch, ResolvedAnchor
from .base import BaseOperator, build_issue, require_condition_anchor, split_top_level_boolean_parts


class DropBooleanConjunctOperator(BaseOperator):
    operator_name = "drop_boolean_conjunct"

    def validate(
        self,
        *,
        resolved_anchor: ResolvedAnchor,
        plan,
        step,
        file_text: str = "",
        scope_snapshot: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        issues = require_condition_anchor(resolved_anchor, operator_name=self.operator_name)
        if issues:
            return issues
        parts = split_top_level_boolean_parts(resolved_anchor.condition_text, "&&")
        if len(parts) < 2:
            issues.append(
                build_issue(
                    "top_level_conjunct_missing",
                    "error",
                    "Resolved condition does not expose at least two top-level conjuncts.",
                    statement_node_type=str(resolved_anchor.metadata.get("statement_node_type") or ""),
                    condition_text=resolved_anchor.condition_text,
                    part_count=len(parts),
                )
            )
        return issues

    def apply(self, *, file_text: str, resolved_anchor: ResolvedAnchor, plan, step) -> OperatorPatch:
        if resolved_anchor.condition_span is None:
            raise ValueError("condition_span_missing")
        condition_text = resolved_anchor.condition_text
        parts = split_top_level_boolean_parts(condition_text, "&&")
        if len(parts) < 2:
            raise ValueError("condition_missing_top_level_conjuncts")

        selection_policy = str((step.parameters or {}).get("selection_policy") or "tail_guard_preferred")
        drop_index = len(parts) - 1 if selection_policy == "tail_guard_preferred" else 0
        remaining = [text.strip() for index, (_start, _end, text) in enumerate(parts) if index != drop_index]
        replacement = " && ".join(item for item in remaining if item)
        updated_text = file_text[: resolved_anchor.condition_span.start_offset] + replacement + file_text[resolved_anchor.condition_span.end_offset :]
        patch_span = span_from_offsets(
            resolved_anchor.file_path,
            file_text,
            resolved_anchor.condition_span.start_offset,
            resolved_anchor.condition_span.end_offset,
        )
        return OperatorPatch(
            operator=self.operator_name,
            file_path=resolved_anchor.file_path,
            span=patch_span,
            before_text=condition_text,
            after_text=replacement,
            unified_diff=build_unified_diff(resolved_anchor.file_path, file_text, updated_text),
            metadata={
                "selection_policy": selection_policy,
                "dropped_conjunct_index": drop_index,
                "top_level_conjunct_count": len(parts),
            },
        )

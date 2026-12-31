from __future__ import annotations

from typing import Any

from ..patch_writer import build_unified_diff, span_from_offsets
from ..types import OperatorPatch, ResolvedAnchor
from .base import BaseOperator, build_issue, require_condition_anchor, toggled_negation_text


class InvertLocalPredicateOperator(BaseOperator):
    operator_name = "invert_local_predicate"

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
        condition_text = str(resolved_anchor.condition_text or "").strip()
        if not condition_text:
            issues.append(
                build_issue(
                    "predicate_text_empty",
                    "error",
                    "Resolved predicate text is empty.",
                    anchor_sig=resolved_anchor.anchor_sig,
                )
            )
        return issues

    def apply(self, *, file_text: str, resolved_anchor: ResolvedAnchor, plan, step) -> OperatorPatch:
        if resolved_anchor.condition_span is None:
            raise ValueError("condition_span_missing")
        before_text = resolved_anchor.condition_text
        after_text = toggled_negation_text(before_text)
        updated_text = (
            file_text[: resolved_anchor.condition_span.start_offset]
            + after_text
            + file_text[resolved_anchor.condition_span.end_offset :]
        )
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
            before_text=before_text,
            after_text=after_text,
            unified_diff=build_unified_diff(resolved_anchor.file_path, file_text, updated_text),
            metadata={
                "selection_policy": str((step.parameters or {}).get("selection_policy") or "anchor_predicate"),
                "statement_node_type": str(resolved_anchor.metadata.get("statement_node_type") or ""),
            },
        )

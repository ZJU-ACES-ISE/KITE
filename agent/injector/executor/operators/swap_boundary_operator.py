from __future__ import annotations

from typing import Any

from ..patch_writer import build_unified_diff, span_from_offsets
from ..types import OperatorPatch, ResolvedAnchor
from .base import (
    BOUNDARY_OPERATOR_SWAP,
    BaseOperator,
    boundary_operator_hint_from_anchor_sig,
    build_issue,
    find_boundary_operator_occurrences,
    require_condition_anchor,
)


def _select_boundary_occurrence(
    resolved_anchor: ResolvedAnchor,
    *,
    selection_policy: str,
) -> tuple[int, dict[str, Any]]:
    condition_text = resolved_anchor.condition_text
    occurrences = find_boundary_operator_occurrences(condition_text)
    if not occurrences:
        raise ValueError("boundary_operator_missing")

    hinted_operator = boundary_operator_hint_from_anchor_sig(resolved_anchor.anchor_sig)
    if hinted_operator:
        for index, occurrence in enumerate(occurrences):
            if str(occurrence["operator"]) == hinted_operator:
                return index, occurrence

    if selection_policy == "nearest_boundary_comparison":
        return 0, occurrences[0]
    return 0, occurrences[0]


class SwapBoundaryOperator(BaseOperator):
    operator_name = "swap_boundary_operator"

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
        occurrences = find_boundary_operator_occurrences(resolved_anchor.condition_text)
        if not occurrences:
            issues.append(
                build_issue(
                    "boundary_operator_missing",
                    "error",
                    "Resolved condition does not expose a swappable boundary comparison.",
                    condition_text=resolved_anchor.condition_text,
                    anchor_sig=resolved_anchor.anchor_sig,
                )
            )
            return issues
        for occurrence in occurrences:
            if str(occurrence["operator"]) in BOUNDARY_OPERATOR_SWAP:
                return issues
        issues.append(
            build_issue(
                "boundary_operator_unsupported",
                "error",
                "Resolved boundary comparison operator is not supported by swap_boundary_operator.",
                found_operators=[str(item["operator"]) for item in occurrences],
                anchor_sig=resolved_anchor.anchor_sig,
            )
        )
        return issues

    def apply(self, *, file_text: str, resolved_anchor: ResolvedAnchor, plan, step) -> OperatorPatch:
        if resolved_anchor.condition_span is None:
            raise ValueError("condition_span_missing")
        selection_policy = str((step.parameters or {}).get("selection_policy") or "nearest_boundary_comparison")
        occurrence_index, occurrence = _select_boundary_occurrence(
            resolved_anchor,
            selection_policy=selection_policy,
        )
        operator_text = str(occurrence["operator"])
        replacement_operator = BOUNDARY_OPERATOR_SWAP.get(operator_text)
        if not replacement_operator:
            raise ValueError(f"unsupported_boundary_operator:{operator_text}")

        relative_start = int(occurrence["start"])
        relative_end = int(occurrence["end"])
        patch_start = resolved_anchor.condition_span.start_offset + relative_start
        patch_end = resolved_anchor.condition_span.start_offset + relative_end
        updated_text = (
            file_text[:patch_start]
            + replacement_operator
            + file_text[patch_end:]
        )
        patch_span = span_from_offsets(
            resolved_anchor.file_path,
            file_text,
            patch_start,
            patch_end,
        )
        return OperatorPatch(
            operator=self.operator_name,
            file_path=resolved_anchor.file_path,
            span=patch_span,
            before_text=operator_text,
            after_text=replacement_operator,
            unified_diff=build_unified_diff(resolved_anchor.file_path, file_text, updated_text),
            metadata={
                "selection_policy": selection_policy,
                "occurrence_index": occurrence_index,
                "anchor_sig_hint": boundary_operator_hint_from_anchor_sig(resolved_anchor.anchor_sig),
                "condition_text": resolved_anchor.condition_text,
            },
        )

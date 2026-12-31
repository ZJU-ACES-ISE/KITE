from __future__ import annotations

import re
from typing import Any

from ..patch_writer import build_unified_diff, line_col_to_offset, span_from_offsets
from ..types import OperatorPatch, ResolvedAnchor
from .base import BaseOperator, build_issue


def _scan_matching_paren(text: str, open_index: int) -> int:
    depth = 0
    quote_char = ""
    escaped = False
    for index in range(open_index, len(text)):
        char = text[index]
        if quote_char:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == quote_char:
                quote_char = ""
            continue
        if char in {'"', "'"}:
            quote_char = char
            continue
        if char == "(":
            depth += 1
            continue
        if char == ")":
            depth -= 1
            if depth == 0:
                return index
    return -1


def _split_top_level_arguments(text: str) -> list[tuple[int, int, str]]:
    parts: list[tuple[int, int, str]] = []
    depth_round = 0
    depth_square = 0
    depth_curly = 0
    quote_char = ""
    escaped = False
    start = 0
    index = 0
    while index < len(text):
        char = text[index]
        if quote_char:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == quote_char:
                quote_char = ""
            index += 1
            continue
        if char in {'"', "'"}:
            quote_char = char
            index += 1
            continue
        if char == "(":
            depth_round += 1
        elif char == ")":
            depth_round = max(depth_round - 1, 0)
        elif char == "[":
            depth_square += 1
        elif char == "]":
            depth_square = max(depth_square - 1, 0)
        elif char == "{":
            depth_curly += 1
        elif char == "}":
            depth_curly = max(depth_curly - 1, 0)
        elif char == "," and depth_round == 0 and depth_square == 0 and depth_curly == 0:
            parts.append((start, index, text[start:index]))
            start = index + 1
        index += 1
    parts.append((start, len(text), text[start:]))
    return parts


def _trim_bounds(text: str, start: int, end: int) -> tuple[int, int]:
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return start, end


def _method_search_range(file_text: str, plan) -> tuple[int, int]:
    target = plan.target_handle
    method_start = line_col_to_offset(file_text, int(target.start_line or 0), 1)
    lines = file_text.splitlines(keepends=True)
    end_line = int(target.end_line or 0)
    if end_line <= 0:
        return method_start, len(file_text)
    if end_line >= len(lines):
        return method_start, len(file_text)
    return method_start, line_col_to_offset(file_text, end_line + 1, 1)


def _locate_target_argument(
    file_text: str,
    resolved_anchor: ResolvedAnchor,
    plan,
    step,
) -> tuple[int, int, int, int, str]:
    parameters = dict(step.parameters or {})
    call_name = str(parameters.get("call_name") or "").strip()
    if not call_name:
        raise ValueError("call_name_missing")
    argument_index = int(parameters.get("argument_index") or 0)
    if argument_index < 0:
        raise ValueError("argument_index_missing")

    statement_start_offset = int(resolved_anchor.metadata.get("statement_start_offset", -1) or -1)
    if statement_start_offset < 0:
        raise ValueError("statement_start_offset_missing")
    method_start, method_end = _method_search_range(file_text, plan)
    target_argument_text = str(parameters.get("target_argument_text") or "").strip()
    call_pattern = re.compile(rf"\b{re.escape(call_name)}\s*\(")
    search_ranges = [(statement_start_offset, method_end)]
    if statement_start_offset != method_start:
        search_ranges.append((method_start, method_end))
    for search_start, search_end in search_ranges:
        for match in call_pattern.finditer(file_text, search_start, search_end):
            open_index = file_text.find("(", match.start(), search_end)
            if open_index < 0:
                continue
            close_index = _scan_matching_paren(file_text, open_index)
            if close_index < 0 or close_index > search_end:
                continue
            call_arguments_text = file_text[open_index + 1 : close_index]
            argument_parts = _split_top_level_arguments(call_arguments_text)
            if argument_index >= len(argument_parts):
                continue
            relative_start, relative_end, raw_argument_text = argument_parts[argument_index]
            trimmed_start, trimmed_end = _trim_bounds(call_arguments_text, relative_start, relative_end)
            if trimmed_end < trimmed_start:
                continue
            candidate_text = call_arguments_text[trimmed_start:trimmed_end].strip()
            if target_argument_text and candidate_text != target_argument_text:
                continue
            absolute_start = open_index + 1 + trimmed_start
            absolute_end = open_index + 1 + trimmed_end
            return absolute_start, absolute_end, open_index, close_index, raw_argument_text
    raise ValueError(f"target_call_argument_not_found:{call_name}:{argument_index}")


class ReplaceCallArgumentOperator(BaseOperator):
    operator_name = "replace_call_argument"

    def validate(
        self,
        *,
        resolved_anchor: ResolvedAnchor,
        plan,
        step,
        file_text: str = "",
        scope_snapshot: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        issues: list[dict[str, Any]] = []
        parameters = dict(step.parameters or {})
        raw_argument_index = parameters.get("argument_index")
        try:
            argument_index = int(raw_argument_index)
        except (TypeError, ValueError):
            argument_index = -1
        if resolved_anchor.view_kind not in {"expression_centered", "statement_centered"}:
            issues.append(
                build_issue(
                    "call_anchor_not_method_invocation",
                    "error",
                    "replace_call_argument requires an expression_centered or statement_centered anchor.",
                    view_kind=resolved_anchor.view_kind,
                    node_type=resolved_anchor.node_type,
                )
            )
        else:
            try:
                _locate_target_argument(file_text, resolved_anchor, plan, step)
            except Exception as exc:
                issues.append(
                    build_issue(
                        "target_call_argument_not_resolved",
                        "error",
                        "replace_call_argument could not resolve the target call argument inside the anchored statement.",
                        error=str(exc),
                        view_kind=resolved_anchor.view_kind,
                        node_type=resolved_anchor.node_type,
                        call_name=str(parameters.get("call_name") or ""),
                        argument_index=argument_index,
                    )
                )
        if argument_index < 0:
            issues.append(
                build_issue(
                    "argument_index_missing",
                    "error",
                    "replace_call_argument requires a non-negative argument_index.",
                    step_id=step.step_id,
                )
            )
        if not str(parameters.get("replacement_text") or "").strip():
            issues.append(
                build_issue(
                    "replacement_text_missing",
                    "error",
                    "replace_call_argument requires replacement_text.",
                    step_id=step.step_id,
                )
            )
        if not str(parameters.get("target_symbol_name") or "").strip():
            issues.append(
                build_issue(
                    "target_symbol_missing",
                    "error",
                    "replace_call_argument requires target_symbol_name.",
                    step_id=step.step_id,
                )
            )
        visible_scope = dict((scope_snapshot or {}).get("visible_scope") or {})
        symbol_lookup = dict(visible_scope.get("symbol_lookup") or {})
        replacement_symbol_name = str(parameters.get("replacement_symbol_name") or "").strip()
        if replacement_symbol_name and replacement_symbol_name not in symbol_lookup:
            issues.append(
                build_issue(
                    "replacement_symbol_not_visible",
                    "error",
                    "replace_call_argument selected a replacement symbol that is not visible at the anchored call site.",
                    replacement_symbol_name=replacement_symbol_name,
                    visible_identifiers=list(visible_scope.get("visible_identifiers") or []),
                )
            )
        return issues

    def apply(self, *, file_text: str, resolved_anchor: ResolvedAnchor, plan, step) -> OperatorPatch:
        argument_index = int((step.parameters or {}).get("argument_index") or 0)
        absolute_start, absolute_end, _open_index, _close_index, argument_text = _locate_target_argument(
            file_text,
            resolved_anchor,
            plan,
            step,
        )
        replacement_text = str((step.parameters or {}).get("replacement_text") or "").strip()
        before_text = file_text[absolute_start:absolute_end]
        updated_text = file_text[:absolute_start] + replacement_text + file_text[absolute_end:]
        patch_span = span_from_offsets(
            resolved_anchor.file_path,
            file_text,
            absolute_start,
            absolute_end,
        )
        return OperatorPatch(
            operator=self.operator_name,
            file_path=resolved_anchor.file_path,
            span=patch_span,
            before_text=before_text,
            after_text=replacement_text,
            unified_diff=build_unified_diff(resolved_anchor.file_path, file_text, updated_text),
            metadata={
                "call_name": str((step.parameters or {}).get("call_name") or ""),
                "argument_index": argument_index,
                "target_symbol_name": str((step.parameters or {}).get("target_symbol_name") or ""),
                "replacement_symbol_name": str((step.parameters or {}).get("replacement_symbol_name") or ""),
                "selection_policy": str((step.parameters or {}).get("selection_policy") or ""),
                "original_argument_text": argument_text,
            },
        )

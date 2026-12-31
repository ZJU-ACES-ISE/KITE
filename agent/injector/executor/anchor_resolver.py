from __future__ import annotations

import re
from typing import Any

from javalang import tree as jt

from agent.injector.target_forest import _clean_target_method_source
from units_library.forest_builder import build_anchor_sig, collect_statement_contexts, iter_nodes, parse_wrapped_method

from ..phase2_types import InjectionPlanCandidate, PlanAnchor
from .patch_writer import line_col_to_offset, span_from_offsets
from .types import ResolvedAnchor, SourceSpan


class AnchorResolutionError(RuntimeError):
    pass


def _normalize_newlines(text: str) -> str:
    return str(text or "").replace("\r\n", "\n").replace("\r", "\n")


def _extract_file_lines(file_text: str) -> list[str]:
    return file_text.splitlines(keepends=True)


def _extract_method_text(file_text: str, start_line: int, end_line: int) -> str:
    lines = _extract_file_lines(file_text)
    if start_line <= 0 or end_line < start_line or end_line > len(lines):
        raise AnchorResolutionError(f"invalid_method_line_range:{start_line}:{end_line}:{len(lines)}")
    return "".join(lines[start_line - 1 : end_line])


def _line_text(file_text: str, line_number: int) -> str:
    lines = file_text.splitlines()
    if line_number <= 0 or line_number > len(lines):
        return ""
    return str(lines[line_number - 1])


def _skip_inline_whitespace(text: str, cursor: int) -> int:
    while cursor < len(text) and text[cursor].isspace():
        cursor += 1
    return cursor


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


def _split_top_level_segments(text: str, delimiter: str) -> list[tuple[int, int, str]]:
    parts: list[tuple[int, int, str]] = []
    depth_round = 0
    depth_square = 0
    depth_curly = 0
    quote_char = ""
    escaped = False
    delimiter_length = len(delimiter)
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
        elif (
            depth_round == 0
            and depth_square == 0
            and depth_curly == 0
            and text[index : index + delimiter_length] == delimiter
        ):
            parts.append((start, index, text[start:index]))
            start = index + delimiter_length
            index = start
            continue
        index += 1
    parts.append((start, len(text), text[start:]))
    return parts


def _trim_segment_bounds(text: str, start: int, end: int) -> tuple[int, int]:
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return start, end


def _cleaned_method_line_offset(raw_method_text: str, cleaned_method_text: str) -> int:
    raw_norm = _normalize_newlines(raw_method_text)
    cleaned_norm = _normalize_newlines(cleaned_method_text).strip()
    if not cleaned_norm:
        raise AnchorResolutionError("cleaned_method_source_empty")
    index = raw_norm.find(cleaned_norm)
    if index >= 0:
        return raw_norm[:index].count("\n")
    first_line = next((line for line in cleaned_norm.split("\n") if line.strip()), "")
    if not first_line:
        raise AnchorResolutionError("cleaned_method_first_line_missing")
    raw_lines = raw_norm.split("\n")
    for line_index, raw_line in enumerate(raw_lines):
        if raw_line.strip() == first_line.strip():
            return line_index
    raise AnchorResolutionError("cleaned_method_not_found_in_raw_method")


def _sorted_statement_candidates(method_decl: Any, anchor_sig: str) -> list[Any]:
    contexts = collect_statement_contexts(method_decl)
    candidates = [
        context.statement
        for context in contexts.values()
        if build_anchor_sig(context.statement) == anchor_sig
    ]
    candidates.sort(
        key=lambda statement: (
            int(getattr(getattr(statement, "position", None), "line", 0) or 0),
            int(getattr(getattr(statement, "position", None), "column", 0) or 0),
            type(statement).__name__,
        )
    )
    return candidates


def _sorted_expression_candidates(method_decl: Any, anchor_sig: str) -> list[tuple[Any, Any]]:
    contexts = collect_statement_contexts(method_decl)
    candidates: list[tuple[Any, Any, int, int, int, int]] = []
    for context in contexts.values():
        for traversal_index, node in enumerate(iter_nodes(context.statement)):
            if build_anchor_sig(node) != anchor_sig:
                continue
            node_position = getattr(node, "position", None)
            statement_position = getattr(context.statement, "position", None)
            candidate_line = int(getattr(node_position, "line", 0) or getattr(statement_position, "line", 0) or 0)
            candidate_column = int(
                getattr(node_position, "column", 0) or getattr(statement_position, "column", 0) or 0
            )
            has_direct_position = 0 if node_position is not None else 1
            candidates.append(
                (
                    node,
                    context.statement,
                    candidate_line,
                    candidate_column,
                    has_direct_position,
                    traversal_index,
                )
            )
    candidates.sort(
        key=lambda item: (
            item[2] if item[2] > 0 else 10**9,
            item[3] if item[3] > 0 else 10**9,
            item[4],
            item[5],
            type(item[0]).__name__,
        )
    )
    return [(item[0], item[1]) for item in candidates]


def _select_ordinal_index(candidate_count: int, statement_ordinal: int) -> int:
    if candidate_count <= 0:
        raise AnchorResolutionError("anchor_candidate_missing")
    if statement_ordinal > 0:
        index = statement_ordinal - 1
        if index >= candidate_count:
            raise AnchorResolutionError(f"anchor_ordinal_out_of_range:{statement_ordinal}>{candidate_count}")
        return index
    if candidate_count == 1:
        return 0
    raise AnchorResolutionError(f"anchor_ambiguous_without_ordinal:{candidate_count}")


def _resolve_parenthesized_segment(
    file_text: str,
    statement_start_offset: int,
    file_path: str,
    *,
    keyword: str,
) -> tuple[SourceSpan | None, str]:
    text = file_text
    cursor = _skip_inline_whitespace(text, statement_start_offset)
    if text[cursor : cursor + len(keyword)] != keyword:
        return None, ""
    cursor += len(keyword)
    cursor = _skip_inline_whitespace(text, cursor)
    if cursor >= len(text) or text[cursor] != "(":
        return None, ""
    open_index = cursor
    close_index = _scan_matching_paren(text, open_index)
    if close_index < 0:
        return None, ""
    content_start = open_index + 1
    content_end = close_index
    return (
        span_from_offsets(file_path, text, content_start, content_end),
        text[content_start:content_end],
    )


def _resolve_if_condition_span(file_text: str, statement_start_offset: int, file_path: str) -> tuple[SourceSpan | None, str]:
    return _resolve_parenthesized_segment(file_text, statement_start_offset, file_path, keyword="if")


def _resolve_while_condition_span(file_text: str, statement_start_offset: int, file_path: str) -> tuple[SourceSpan | None, str]:
    return _resolve_parenthesized_segment(file_text, statement_start_offset, file_path, keyword="while")


def _resolve_for_condition_span(file_text: str, statement_start_offset: int, file_path: str) -> tuple[SourceSpan | None, str]:
    parenthesized_span, parenthesized_text = _resolve_parenthesized_segment(
        file_text,
        statement_start_offset,
        file_path,
        keyword="for",
    )
    if parenthesized_span is None:
        return None, ""
    segments = _split_top_level_segments(parenthesized_text, ";")
    if len(segments) < 2:
        return None, ""
    segment_start, segment_end, _segment_text = segments[1]
    segment_start, segment_end = _trim_segment_bounds(parenthesized_text, segment_start, segment_end)
    if segment_end < segment_start:
        return None, ""
    absolute_start = parenthesized_span.start_offset + segment_start
    absolute_end = parenthesized_span.start_offset + segment_end
    return (
        span_from_offsets(file_path, file_text, absolute_start, absolute_end),
        parenthesized_text[segment_start:segment_end],
    )


def _resolve_condition_span_for_statement(
    file_text: str,
    statement_start_offset: int,
    file_path: str,
    *,
    statement_node_type: str,
) -> tuple[SourceSpan | None, str]:
    if statement_node_type == "IfStatement":
        return _resolve_if_condition_span(file_text, statement_start_offset, file_path)
    if statement_node_type == "WhileStatement":
        return _resolve_while_condition_span(file_text, statement_start_offset, file_path)
    if statement_node_type == "ForStatement":
        return _resolve_for_condition_span(file_text, statement_start_offset, file_path)
    return None, ""


def _resolve_control_header_position(
    file_text: str,
    *,
    keyword: str,
    absolute_line: int,
    fallback_column: int,
    method_start_line: int,
) -> tuple[int, int]:
    pattern = re.compile(rf"\b{re.escape(keyword)}\s*\(")
    for candidate_line in range(absolute_line, method_start_line - 1, -1):
        raw_line = _line_text(file_text, candidate_line)
        if not raw_line.strip():
            continue
        match = pattern.search(raw_line)
        if match:
            return candidate_line, match.start() + 1
        if raw_line.strip() == "{":
            continue
        break
    return absolute_line, fallback_column


def resolve_anchor(
    plan: InjectionPlanCandidate,
    file_text: str,
    *,
    anchor_override: PlanAnchor | None = None,
    plan_id_override: str = "",
) -> ResolvedAnchor:
    anchor = anchor_override or plan.primary_anchor
    if anchor is None:
        raise AnchorResolutionError("plan_anchor_missing")
    target = plan.target_handle
    raw_method_text = _extract_method_text(file_text, target.start_line, target.end_line)
    cleaned_method_text = _clean_target_method_source(target.method_source or raw_method_text)
    method_decl, parse_error = parse_wrapped_method(
        cleaned_method_text,
        target.class_name,
        target.method_signature,
    )
    if method_decl is None:
        raise AnchorResolutionError(f"target_method_parse_failed:{parse_error or 'unknown'}")
    cleaned_offset_lines = _cleaned_method_line_offset(raw_method_text, cleaned_method_text)

    node: Any
    owning_statement: Any
    if anchor.view_kind == "statement_centered":
        statement_candidates = _sorted_statement_candidates(method_decl, anchor.anchor_sig)
        statement_index = _select_ordinal_index(len(statement_candidates), int(anchor.statement_ordinal or 0))
        node = statement_candidates[statement_index]
        owning_statement = node
    elif anchor.view_kind == "expression_centered":
        expression_candidates = _sorted_expression_candidates(method_decl, anchor.anchor_sig)
        expression_index = _select_ordinal_index(len(expression_candidates), int(anchor.statement_ordinal or 0))
        node, owning_statement = expression_candidates[expression_index]
    elif anchor.view_kind == "method_decl":
        node = method_decl
        owning_statement = method_decl
    else:
        raise AnchorResolutionError(f"unsupported_anchor_view_kind:{anchor.view_kind}")

    node_position = getattr(node, "position", None)
    if node_position is None:
        node_position = getattr(owning_statement, "position", None)
    if node_position is None:
        raise AnchorResolutionError(f"anchor_position_missing:{anchor.view_id}")

    cleaned_line = int(getattr(node_position, "line", 0) or 0)
    cleaned_column = int(getattr(node_position, "column", 0) or 0)
    # parse_wrapped_method adds a synthetic carrier class line above the method.
    # javalang positions are therefore 1-based within the wrapped source, not the
    # original raw method text. Subtract that wrapper-line bias before rebinding
    # the AST position back into the checkout file.
    raw_method_line = cleaned_offset_lines + max(cleaned_line - 1, 1)
    absolute_line = target.start_line + raw_method_line - 1
    absolute_column = cleaned_column
    statement_node_type = type(owning_statement).__name__
    if isinstance(owning_statement, (jt.IfStatement, jt.WhileStatement, jt.ForStatement)):
        keyword = {
            "IfStatement": "if",
            "WhileStatement": "while",
            "ForStatement": "for",
        }.get(statement_node_type, "")
        absolute_line, absolute_column = _resolve_control_header_position(
            file_text,
            keyword=keyword,
            absolute_line=absolute_line,
            fallback_column=cleaned_column,
            method_start_line=target.start_line,
        )
    absolute_offset = line_col_to_offset(file_text, absolute_line, absolute_column)
    statement_line_text = _line_text(file_text, absolute_line)
    statement_span = span_from_offsets(file_path=target.file_path, text=file_text, start_offset=absolute_offset, end_offset=absolute_offset)
    condition_span = None
    condition_text = ""
    condition_span, condition_text = _resolve_condition_span_for_statement(
        file_text,
        absolute_offset,
        target.file_path,
        statement_node_type=statement_node_type,
    )

    return ResolvedAnchor(
        plan_id=str(plan_id_override or plan.plan_id),
        file_path=target.file_path,
        view_id=anchor.view_id,
        view_kind=anchor.view_kind,
        anchor_sig=anchor.anchor_sig,
        statement_ordinal=int(anchor.statement_ordinal or 0),
        node_type=type(node).__name__,
        statement_span=statement_span,
        statement_text=str(statement_line_text),
        condition_span=condition_span,
        condition_text=condition_text,
        metadata={
            "statement_node_type": statement_node_type,
            "cleaned_method_line": cleaned_line,
            "cleaned_method_column": cleaned_column,
            "raw_method_line": raw_method_line,
            "absolute_line": absolute_line,
            "absolute_column": absolute_column,
            "method_clean_prefix_lines": cleaned_offset_lines,
            "method_signature": target.method_signature,
            "statement_start_offset": absolute_offset,
            "condition_owner_type": statement_node_type if condition_span is not None else "",
            "anchor_has_direct_position": bool(getattr(node, "position", None) is not None),
        },
    )

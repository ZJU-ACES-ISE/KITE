from __future__ import annotations

import difflib

from .types import SourceSpan


def compute_line_start_offsets(text: str) -> list[int]:
    offsets = [0]
    for index, char in enumerate(text):
        if char == "\n":
            offsets.append(index + 1)
    return offsets


def line_col_to_offset(text: str, line: int, column: int) -> int:
    if line <= 0 or column <= 0:
        raise ValueError(f"invalid_line_column:{line}:{column}")
    offsets = compute_line_start_offsets(text)
    if line > len(offsets):
        raise ValueError(f"line_out_of_range:{line}>{len(offsets)}")
    return offsets[line - 1] + column - 1


def offset_to_line_col(text: str, offset: int) -> tuple[int, int]:
    if offset < 0 or offset > len(text):
        raise ValueError(f"offset_out_of_range:{offset}")
    offsets = compute_line_start_offsets(text)
    line = 1
    for index, start in enumerate(offsets, start=1):
        if start > offset:
            break
        line = index
    line_start = offsets[line - 1]
    return line, offset - line_start + 1


def span_from_offsets(file_path: str, text: str, start_offset: int, end_offset: int) -> SourceSpan:
    start_line, start_column = offset_to_line_col(text, start_offset)
    end_line, end_column = offset_to_line_col(text, end_offset)
    return SourceSpan(
        file_path=file_path,
        start_line=start_line,
        start_column=start_column,
        end_line=end_line,
        end_column=end_column,
        start_offset=start_offset,
        end_offset=end_offset,
    )


def apply_text_patch(text: str, span: SourceSpan, replacement: str) -> str:
    return text[: span.start_offset] + replacement + text[span.end_offset :]


def build_unified_diff(file_path: str, before_text: str, after_text: str) -> str:
    return "".join(
        difflib.unified_diff(
            before_text.splitlines(keepends=True),
            after_text.splitlines(keepends=True),
            fromfile=file_path,
            tofile=file_path,
        )
    )

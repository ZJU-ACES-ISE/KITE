from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from ...phase2_types import EditStep, InjectionPlanCandidate
from ..types import OperatorPatch, ResolvedAnchor

CONDITION_STATEMENT_TYPES = {
    "IfStatement": "if",
    "WhileStatement": "while",
    "ForStatement": "for",
    "DoStatement": "do",
}

BOUNDARY_OPERATOR_SWAP = {
    "<": "<=",
    "<=": "<",
    ">": ">=",
    ">=": ">",
}


def build_issue(code: str, severity: str, message: str, **details: Any) -> dict[str, Any]:
    return {
        "code": str(code or ""),
        "severity": str(severity or ""),
        "message": str(message or ""),
        "details": dict(details),
    }


def statement_supports_condition(resolved_anchor: ResolvedAnchor) -> bool:
    statement_node_type = str(resolved_anchor.metadata.get("statement_node_type") or "")
    return statement_node_type in CONDITION_STATEMENT_TYPES


def require_condition_anchor(
    resolved_anchor: ResolvedAnchor,
    *,
    operator_name: str,
) -> list[dict[str, Any]]:
    issues: list[dict[str, Any]] = []
    statement_node_type = str(resolved_anchor.metadata.get("statement_node_type") or "")
    if statement_node_type not in CONDITION_STATEMENT_TYPES:
        issues.append(
            build_issue(
                "anchor_not_condition_statement",
                "error",
                f"{operator_name} requires a control statement anchor with a resolvable condition.",
                statement_node_type=statement_node_type,
                anchor_sig=resolved_anchor.anchor_sig,
            )
        )
    if resolved_anchor.condition_span is None or not str(resolved_anchor.condition_text or "").strip():
        issues.append(
            build_issue(
                "condition_span_missing",
                "error",
                f"{operator_name} requires a non-empty condition span.",
                statement_node_type=statement_node_type,
                anchor_sig=resolved_anchor.anchor_sig,
            )
        )
    return issues


def _scan_top_level_delimiter_ranges(text: str, delimiter: str) -> list[tuple[int, int, str]]:
    if not delimiter:
        return [(0, len(text), text)]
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


def split_top_level_boolean_parts(condition_text: str, operator_token: str = "&&") -> list[tuple[int, int, str]]:
    return _scan_top_level_delimiter_ranges(str(condition_text or ""), operator_token)


def find_boundary_operator_occurrences(text: str) -> list[dict[str, Any]]:
    occurrences: list[dict[str, Any]] = []
    depth_round = 0
    depth_square = 0
    depth_curly = 0
    quote_char = ""
    escaped = False
    index = 0
    while index < len(text):
        char = text[index]
        next_char = text[index + 1] if index + 1 < len(text) else ""
        prev_char = text[index - 1] if index > 0 else ""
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
            index += 1
            continue
        if char == ")":
            depth_round = max(depth_round - 1, 0)
            index += 1
            continue
        if char == "[":
            depth_square += 1
            index += 1
            continue
        if char == "]":
            depth_square = max(depth_square - 1, 0)
            index += 1
            continue
        if char == "{":
            depth_curly += 1
            index += 1
            continue
        if char == "}":
            depth_curly = max(depth_curly - 1, 0)
            index += 1
            continue
        if depth_round == 0 and depth_square == 0 and depth_curly == 0 and char in "<>":
            if char == "<" and prev_char == "<":
                index += 1
                continue
            if char == ">" and prev_char == ">":
                index += 1
                continue
            if next_char == char:
                index += 2
                continue
            if next_char == "=":
                operator = f"{char}="
                end = index + 2
            else:
                operator = char
                end = index + 1
            occurrences.append(
                {
                    "operator": operator,
                    "start": index,
                    "end": end,
                }
            )
            index = end
            continue
        index += 1
    return occurrences


def boundary_operator_hint_from_anchor_sig(anchor_sig: str) -> str:
    text = str(anchor_sig or "")
    if "BIN_LE" in text:
        return "<="
    if "BIN_LT" in text:
        return "<"
    if "BIN_GE" in text:
        return ">="
    if "BIN_GT" in text:
        return ">"
    return ""


def toggled_negation_text(expression_text: str) -> str:
    raw_text = str(expression_text or "")
    stripped = raw_text.strip()
    if not stripped:
        return stripped
    if stripped.startswith("!"):
        return stripped[1:].strip()
    return f"!({stripped})"


class BaseOperator(ABC):
    operator_name = ""

    def validate(
        self,
        *,
        resolved_anchor: ResolvedAnchor,
        plan: InjectionPlanCandidate,
        step: EditStep,
        file_text: str = "",
        scope_snapshot: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        return []

    @abstractmethod
    def apply(
        self,
        *,
        file_text: str,
        resolved_anchor: ResolvedAnchor,
        plan: InjectionPlanCandidate,
        step: EditStep,
    ) -> OperatorPatch:
        raise NotImplementedError

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import Any, Iterable

import javalang
import javalang.parse
import javalang.tokenizer
from javalang import tree as jt

try:
    from .forest_types import AnchorRecord, ForestRecord, UnitForestRecord
except ImportError:  # pragma: no cover - script mode fallback
    from forest_types import AnchorRecord, ForestRecord, UnitForestRecord


MAX_SIG_DEPTH = 3
IDENTIFIER_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
INTEGER_RE = re.compile(r"^[+-]?[0-9]+$")
FLOAT_RE = re.compile(r"^[+-]?(?:[0-9]+\.[0-9]*|\.[0-9]+)$")
STRING_RE = re.compile(r'^"(?:\\.|[^"\\])*"$')
CHAR_RE = re.compile(r"^'(?:\\.|[^'\\])'$")
COMMENT_BLOCK_RE = re.compile(r"/\*.*?\*/", re.DOTALL)
COMMENT_LINE_RE = re.compile(r"//.*?$", re.MULTILINE)
INLINE_DOC_TAG_RE = re.compile(r"\{@[^}]+\}")
LINE_NUMBER_PREFIX_RE = re.compile(r"^\s*\d+:\s?")
BRACE_ONLY_RE = re.compile(r"^\s*[{}]\s*$")
NEXT_METHOD_DECL_RE = re.compile(
    r"^\s*(?:public|protected|private|static|final|abstract|synchronized|native|strictfp|default)\b.*\)\s*\{?\s*$"
)
CODE_START_AFTER_COMMENT_RE = re.compile(
    r"""
    (?:
        \b(?:if|for|while|switch|catch|synchronized)\s*\(
        |\b(?:return|throw|assert|break|continue|else)\b
        |\b(?:public|protected|private|static|final|abstract|native|strictfp|default)\b
        |@\w+
        |\bnew\s+[A-Za-z_][A-Za-z0-9_$.<>]*\s*\(
        |[A-Za-z_][A-Za-z0-9_$.<>]*\s*(?:\(|=|\+\+|--|\+=|-=|\*=|/=)
    )
    """,
    re.VERBOSE,
)

ASSIGNMENT_LABELS = {
    "=": "Assign_EQ",
    "+=": "Assign_PLUS",
    "-=": "Assign_MINUS",
    "*=": "Assign_MUL",
    "/=": "Assign_DIV",
}

BINARY_LABELS = {
    "==": "BIN_EQ",
    "!=": "BIN_NE",
    "<": "BIN_LT",
    "<=": "BIN_LE",
    ">": "BIN_GT",
    ">=": "BIN_GE",
    "&&": "BIN_AND",
    "||": "BIN_OR",
    "+": "BIN_PLUS",
    "-": "BIN_MINUS",
    "*": "BIN_MUL",
    "/": "BIN_DIV",
    "%": "BIN_MOD",
    "instanceof": "InstanceOf",
}

UNARY_LABELS = {
    "!": "UNARY_NOT",
    "-": "UNARY_NEG",
    "+": "UNARY_POS",
    "++": "PRE_INC",
    "--": "PRE_DEC",
}

EXPRESSION_CENTER_TYPES = (
    jt.Assignment,
    jt.MethodInvocation,
    jt.SuperMethodInvocation,
    jt.BinaryOperation,
    jt.TernaryExpression,
    jt.ClassCreator,
    jt.Cast,
)

CONTROL_HEADER_TYPES = (
    jt.IfStatement,
    jt.WhileStatement,
    jt.DoStatement,
    jt.ForStatement,
    jt.SwitchStatement,
    jt.CatchClause,
)

DUMMY_ROOT_LABEL = "DUMMY_ROOT"
JAVA_PARSE_EXCEPTIONS = (
    javalang.parser.JavaSyntaxError,
    javalang.tokenizer.LexerError,
    IndexError,
    TypeError,
    AttributeError,
)

CONTROL_AST_TYPE_HINTS = {
    "IfStmt",
    "WhileStmt",
    "DoStmt",
    "ForStmt",
    "SwitchStmt",
    "CatchClause",
}

LOW_INFORMATION_LEGACY_SIGS = {
    "ID",
    "TYPE",
    "THIS",
    "SUPER",
    "NULL",
    "BOOL",
    "NUM",
    "STR",
    "CHAR",
    "EMPTY",
    "ExprStmt(OtherExpr)",
    "ReturnStmt(ID)",
    "ReturnStmt(NULL)",
    "ReturnStmt(BOOL)",
    "VarDecl(TYPE,STR)",
}


@dataclass(frozen=True)
class PendingAnchor:
    anchor_kind: str
    node: Any


@dataclass(frozen=True)
class SnippetCandidate:
    snippet_source: str
    snippet_text: str
    ast_type_hint: str | None


@dataclass(frozen=True)
class StatementContext:
    statement: Any
    block_id: int
    block_statements: tuple[Any, ...]
    index: int
    parent_control: Any | None


def compact_ws(text: str | None) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def strip_java_comments_for_parse(text: str | None) -> str:
    if not text:
        return ""
    without_block = COMMENT_BLOCK_RE.sub(" ", text)
    without_block = INLINE_DOC_TAG_RE.sub(" ", without_block)
    recovered_lines: list[str] = []
    for raw_line in without_block.splitlines():
        line = raw_line
        while "//" in line:
            prefix, suffix = line.split("//", 1)
            match = CODE_START_AFTER_COMMENT_RE.search(suffix)
            if match is None:
                line = prefix
                break
            line = f"{prefix} {suffix[match.start():]}"
        recovered_lines.append(line)
    recovered_text = "\n".join(recovered_lines)
    return COMMENT_LINE_RE.sub(" ", recovered_text)


def strip_window_line_numbers(text: str | None) -> str:
    if not text:
        return ""
    return "\n".join(LINE_NUMBER_PREFIX_RE.sub("", line) for line in text.splitlines())


def clean_context_window_for_parse(text: str | None) -> str:
    if not text:
        return ""
    stripped_window = strip_window_line_numbers(text)
    collected_lines: list[str] = []
    saw_code = False
    for raw_line in stripped_window.splitlines():
        line = raw_line.rstrip()
        stripped_line = line.strip()
        if not saw_code and (not stripped_line or BRACE_ONLY_RE.match(stripped_line)):
            continue
        if saw_code and (stripped_line.startswith("/**") or NEXT_METHOD_DECL_RE.match(line)):
            break
        collected_lines.append(line)
        if stripped_line and not BRACE_ONLY_RE.match(stripped_line):
            saw_code = True
    collected_lines = [line for line in collected_lines if not BRACE_ONLY_RE.match(line.strip())]
    while collected_lines and not collected_lines[-1].strip():
        collected_lines.pop()
    cleaned = strip_java_comments_for_parse("\n".join(collected_lines)).strip()
    return cleaned


def append_snippet_candidate(
    target: list[SnippetCandidate],
    seen: set[tuple[str, str]],
    snippet_source: str,
    snippet_text: str | None,
    ast_type_hint: str | None,
) -> None:
    text = snippet_text or ""
    normalized = compact_ws(text)
    if not normalized:
        return
    key = (snippet_source, normalized)
    if key in seen:
        return
    seen.add(key)
    target.append(SnippetCandidate(snippet_source=snippet_source, snippet_text=text, ast_type_hint=ast_type_hint))


def line_value(payload: dict[str, Any] | None, *keys: str) -> int | None:
    data = payload or {}
    for key in keys:
        value = data.get(key)
        if value is None or value == "":
            continue
        try:
            return int(value)
        except (TypeError, ValueError):
            continue
    return None


def normalize_line_span(start_line: int | None, end_line: int | None) -> tuple[int | None, int | None]:
    if start_line is None and end_line is None:
        return None, None
    start_value = int(start_line if start_line is not None else end_line or 0)
    end_value = int(end_line if end_line is not None else start_line or start_value)
    if end_value < start_value:
        start_value, end_value = end_value, start_value
    return start_value, end_value


def slice_text_lines(text: str | None, start_line: int | None, end_line: int | None) -> str:
    if not text:
        return ""
    start_line, end_line = normalize_line_span(start_line, end_line)
    if start_line is None or end_line is None:
        return ""
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    if start_line <= 0 or end_line <= 0 or start_line > len(lines):
        return ""
    end_line = min(end_line, len(lines))
    return "\n".join(lines[start_line - 1 : end_line]).strip("\n")


def method_local_after_line_slice(unit: dict[str, Any]) -> str:
    focus_method_after = str(unit.get("focus_method_after") or "")
    if not compact_ws(focus_method_after):
        return ""
    method_start, method_end = normalize_line_span(
        line_value(unit, "focus_method_after_start_line"),
        line_value(unit, "focus_method_after_end_line"),
    )
    if method_start is None or method_end is None:
        return ""
    after_range = ((unit.get("node_location") or {}).get("after") or {})
    node_start, node_end = normalize_line_span(
        line_value(after_range, "start_line", "startLine"),
        line_value(after_range, "end_line", "endLine"),
    )
    if node_start is None or node_end is None:
        return ""
    if node_start < method_start or node_end > method_end:
        return ""
    return slice_text_lines(
        focus_method_after,
        node_start - method_start + 1,
        node_end - method_start + 1,
    )


def iter_unit_snippet_candidates(unit: dict[str, Any]) -> tuple[SnippetCandidate, ...]:
    candidates: list[SnippetCandidate] = []
    seen: set[tuple[str, str]] = set()
    ast_type = unit.get("ast_node_type_after")
    fixed_node_code = unit.get("fixed_node_code")
    raw_after = ((unit.get("representation") or {}).get("raw") or {}).get("after")
    focus_method_after = unit.get("focus_method_after")
    method_local_after = method_local_after_line_slice(unit)
    deletion_like = compact_ws(str(fixed_node_code or "")) == "" or compact_ws(ast_type) == "Empty"

    if deletion_like:
        append_snippet_candidate(candidates, seen, "focus_method_after_gap", focus_method_after, "MethodDeclaration")
    append_snippet_candidate(candidates, seen, "focus_method_after_line_slice", method_local_after, ast_type)
    append_snippet_candidate(candidates, seen, "fixed_node_code", fixed_node_code, ast_type)
    append_snippet_candidate(candidates, seen, "representation.raw.after", raw_after, ast_type)
    if not deletion_like and compact_ws(ast_type) in {"MethodDeclaration", "ConstructorDeclaration"}:
        append_snippet_candidate(candidates, seen, "focus_method_after", focus_method_after, ast_type)

    return tuple(candidates)


def iter_unit_locator_candidates(unit: dict[str, Any]) -> tuple[SnippetCandidate, ...]:
    candidates: list[SnippetCandidate] = []
    seen: set[tuple[str, str]] = set()
    ast_type = unit.get("ast_node_type_after")
    fixed_node_code = unit.get("fixed_node_code")
    raw_after = ((unit.get("representation") or {}).get("raw") or {}).get("after")
    focus_method_after = unit.get("focus_method_after")
    method_local_after = method_local_after_line_slice(unit)

    append_snippet_candidate(candidates, seen, "focus_method_after_line_slice", method_local_after, ast_type)
    append_snippet_candidate(candidates, seen, "fixed_node_code", fixed_node_code, ast_type)
    append_snippet_candidate(candidates, seen, "representation.raw.after", raw_after, ast_type)
    if compact_ws(ast_type) in {"MethodDeclaration", "ConstructorDeclaration"}:
        append_snippet_candidate(candidates, seen, "focus_method_after", focus_method_after, ast_type)
    return tuple(candidates)


def short_hash(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:16]


def safe_identifier(text: str | None, default: str) -> str:
    candidate = compact_ws(text) or default
    candidate = re.sub(r"[^A-Za-z0-9_]", "_", candidate)
    if not candidate:
        return default
    if not candidate[0].isalpha() and candidate[0] != "_":
        candidate = f"_{candidate}"
    return candidate


def signature_name(signature: str | None) -> str:
    compacted = compact_ws(signature)
    if "(" not in compacted:
        return compacted
    return compacted.split("(", 1)[0]


def split_signature_params(text: str) -> tuple[str, ...]:
    params: list[str] = []
    current: list[str] = []
    angle_depth = 0
    for ch in text:
        if ch == "<":
            angle_depth += 1
        elif ch == ">" and angle_depth > 0:
            angle_depth -= 1
        elif ch == "," and angle_depth == 0:
            params.append("".join(current).strip())
            current = []
            continue
        current.append(ch)
    tail = "".join(current).strip()
    if tail:
        params.append(tail)
    return tuple(item for item in params if item)


def normalize_type_name(text: str | None) -> str:
    compacted = compact_ws(text)
    if not compacted:
        return ""
    compacted = compacted.replace("...", "[]")
    compacted = re.sub(r"<.*>", "", compacted)
    compacted = compacted.replace("? extends ", "").replace("? super ", "").replace("?", "")
    compacted = compacted.replace(" ", "")
    array_suffix = 0
    while compacted.endswith("[]"):
        compacted = compacted[:-2]
        array_suffix += 1
    simple = compacted.split(".")[-1]
    return simple + ("[]" * array_suffix)


def reference_type_name(type_node: Any) -> str:
    if type_node is None:
        return ""
    name = str(getattr(type_node, "name", "") or "")
    sub_type = getattr(type_node, "sub_type", None)
    if sub_type is not None:
        child = reference_type_name(sub_type)
        if child:
            name = f"{name}.{child}" if name else child
    return name


def parameter_type_name(parameter: Any) -> str:
    type_node = getattr(parameter, "type", None)
    if type_node is None:
        return ""
    if isinstance(type_node, jt.BasicType):
        base = str(getattr(type_node, "name", "") or "")
    elif isinstance(type_node, jt.ReferenceType):
        base = reference_type_name(type_node)
    else:
        base = str(getattr(type_node, "name", "") or type_node)
    dimensions = len(list(getattr(type_node, "dimensions", []) or []))
    if getattr(parameter, "varargs", False):
        dimensions += 1
    return normalize_type_name(base + ("[]" * dimensions))


def parsed_method_signature(method_decl: Any) -> tuple[str, tuple[str, ...]]:
    name = str(getattr(method_decl, "name", "") or "")
    parameters = tuple(parameter_type_name(item) for item in list(getattr(method_decl, "parameters", []) or []))
    return name, parameters


def expected_method_signature(signature: str | None) -> tuple[str, tuple[str, ...]]:
    compacted = compact_ws(signature)
    if not compacted:
        return "", ()
    if "(" not in compacted or ")" not in compacted:
        return compacted, ()
    name, remainder = compacted.split("(", 1)
    params_text = remainder.rsplit(")", 1)[0].strip()
    if not params_text:
        return name.strip(), ()
    params = tuple(normalize_type_name(item) for item in split_signature_params(params_text))
    return name.strip(), params


def method_signature_matches(method_decl: Any, expected_signature: str | None) -> bool:
    expected_name, expected_params = expected_method_signature(expected_signature)
    if not expected_name:
        return True
    parsed_name, parsed_params = parsed_method_signature(method_decl)
    if parsed_name != expected_name:
        return False
    if not expected_params:
        return True
    return parsed_params == expected_params


def indent_block(text: str, prefix: str = "    ") -> str:
    return "\n".join(f"{prefix}{line}" if line else prefix for line in text.splitlines())


def wrap_method_source(method_source: str, class_name: str | None, method_signature: str | None) -> str:
    chosen_class_name = safe_identifier(class_name or signature_name(method_signature), "BugforgeMethodCarrier")
    return f"public class {chosen_class_name} {{\n{indent_block(method_source.strip())}\n}}\n"


def wrap_snippet_in_method_body(snippet: str, class_name: str | None, method_signature: str | None) -> str:
    chosen_class_name = safe_identifier(class_name or signature_name(method_signature), "BugforgeSnippetCarrier")
    return (
        f"public class {chosen_class_name} {{\n"
        f"    void __bugforge_snippet__() {{\n"
        f"{indent_block(snippet.strip(), '        ')}\n"
        f"    }}\n"
        f"}}\n"
    )


def parse_wrapped_method(method_source: str, class_name: str | None, method_signature: str | None) -> tuple[Any | None, str | None]:
    wrapped = wrap_method_source(method_source, class_name, method_signature)
    try:
        compilation_unit = javalang.parse.parse(wrapped)
    except JAVA_PARSE_EXCEPTIONS as exc:
        return None, str(exc)
    if not compilation_unit.types:
        return None, "no_type_found"
    type_decl = compilation_unit.types[0]
    methods = list(getattr(type_decl, "methods", []) or [])
    constructors = list(getattr(type_decl, "constructors", []) or [])
    expected_name, expected_params = expected_method_signature(method_signature)
    if expected_name and expected_name != "<class_scope>":
        candidates = methods + constructors
        exact_matches = [candidate for candidate in candidates if method_signature_matches(candidate, method_signature)]
        if len(exact_matches) == 1:
            return exact_matches[0], None
        if len(exact_matches) > 1:
            return exact_matches[0], None
        if expected_params:
            arity_matches = [
                candidate
                for candidate in candidates
                if str(getattr(candidate, "name", "") or "") == expected_name
                and len(list(getattr(candidate, "parameters", []) or [])) == len(expected_params)
            ]
            if len(arity_matches) == 1:
                return arity_matches[0], None
    if methods:
        return methods[0], None
    if constructors:
        return constructors[0], None
    return None, "no_method_or_constructor_found"


def parse_wrapped_snippet_as_body(snippet: str, class_name: str | None, method_signature: str | None) -> tuple[Any | None, str | None]:
    wrapped = wrap_snippet_in_method_body(snippet, class_name, method_signature)
    try:
        compilation_unit = javalang.parse.parse(wrapped)
    except JAVA_PARSE_EXCEPTIONS as exc:
        return None, str(exc)
    if not compilation_unit.types:
        return None, "no_type_found"
    type_decl = compilation_unit.types[0]
    methods = list(getattr(type_decl, "methods", []) or [])
    if not methods:
        return None, "synthetic_method_missing"
    return methods[0], None


def parse_expression_snippet(snippet: str) -> tuple[Any | None, str | None]:
    try:
        expression = javalang.parse.parse_expression(snippet.strip())
    except JAVA_PARSE_EXCEPTIONS as exc:
        return None, str(exc)
    return expression, None


def parsed_method_has_body(method_decl: Any | None) -> bool:
    if method_decl is None:
        return False
    return bool(list(getattr(method_decl, "body", []) or []))


def parse_fixed_snippet(
    snippet: str,
    class_name: str | None,
    method_signature: str | None,
    ast_node_type_after: str | None,
) -> tuple[str, Any | None, str | None]:
    ast_type = compact_ws(ast_node_type_after)
    candidates = [snippet.strip()]
    stripped = strip_java_comments_for_parse(snippet).strip()
    if stripped and stripped not in candidates:
        candidates.append(stripped)

    last_error = "snippet_parse_failed"
    for compacted in candidates:
        if not compacted:
            continue
        if ast_type in {"MethodDeclaration", "ConstructorDeclaration"}:
            method_decl, parse_error = parse_wrapped_method(compacted, class_name, method_signature)
            if method_decl is not None and (
                parsed_method_has_body(method_decl)
                or compacted == stripped
                or ("//" not in compacted and "/*" not in compacted)
            ):
                return "method_decl", method_decl, None
            last_error = parse_error or last_error

        method_body_decl, parse_error = parse_wrapped_snippet_as_body(compacted, class_name, method_signature)
        if method_body_decl is not None and (
            parsed_method_has_body(method_body_decl)
            or compacted == stripped
            or ("//" not in compacted and "/*" not in compacted)
        ):
            return "method_body", method_body_decl, None
        last_error = parse_error or last_error

        if not compacted.endswith((";", "}")):
            method_body_decl, parse_error = parse_wrapped_snippet_as_body(compacted + ";", class_name, method_signature)
            if method_body_decl is not None and (
                parsed_method_has_body(method_body_decl)
                or compacted == stripped
                or ("//" not in compacted and "/*" not in compacted)
            ):
                return "method_body", method_body_decl, None
            last_error = parse_error or last_error

        expression, expression_error = parse_expression_snippet(compacted)
        if expression is not None:
            return "expression", expression, None
        last_error = expression_error or last_error
    return "unparsed", None, last_error


def iter_child_nodes(value: Any) -> Iterable[Any]:
    if value is None:
        return []
    if isinstance(value, javalang.ast.Node):
        return [value]
    if isinstance(value, (list, tuple)):
        return [item for item in value if isinstance(item, javalang.ast.Node)]
    return []


def iter_nodes(node: Any) -> Iterable[Any]:
    if not isinstance(node, javalang.ast.Node):
        return []
    for child in node.children:
        for child_node in iter_child_nodes(child):
            yield child_node
            yield from iter_nodes(child_node)


def is_statement_node(node: Any) -> bool:
    statement_types = (
        jt.StatementExpression,
        jt.ReturnStatement,
        jt.ThrowStatement,
        jt.LocalVariableDeclaration,
        jt.FieldDeclaration,
        jt.AssertStatement,
        jt.BreakStatement,
        jt.ContinueStatement,
        jt.IfStatement,
        jt.WhileStatement,
        jt.DoStatement,
        jt.ForStatement,
        jt.SwitchStatement,
        jt.TryStatement,
        jt.SynchronizedStatement,
    )
    return isinstance(node, statement_types)


def normalize_literal(value: str | None) -> str:
    text = compact_ws(value)
    if text == "null":
        return "NULL"
    if text in {"true", "false"}:
        return "BOOL"
    if FLOAT_RE.match(text):
        return "NUM"
    if INTEGER_RE.match(text):
        return "NUM"
    if STRING_RE.match(text):
        return "STR"
    if CHAR_RE.match(text):
        return "CHAR"
    return "STR" if text else "EMPTY"


def normalize_scalar_child(value: str) -> str:
    if value in {"ID", "TYPE", "THIS", "SUPER", "NULL", "BOOL", "NUM", "STR", "CHAR", "EMPTY"}:
        return value
    compacted = compact_ws(value)
    if not compacted:
        return "EMPTY"
    if compacted == "this":
        return "THIS"
    if compacted == "super":
        return "SUPER"
    if compacted == "null":
        return "NULL"
    if compacted in {"true", "false"}:
        return "BOOL"
    if FLOAT_RE.match(compacted) or INTEGER_RE.match(compacted):
        return "NUM"
    if STRING_RE.match(compacted):
        return "STR"
    if CHAR_RE.match(compacted):
        return "CHAR"
    if IDENTIFIER_RE.match(compacted):
        return "TYPE" if compacted[:1].isupper() else "ID"
    return "ID"


def label_for_node(node: Any) -> str:
    if node is None:
        return "EMPTY"
    if isinstance(node, jt.StatementExpression):
        return "ExprStmt"
    if isinstance(node, jt.ReturnStatement):
        return "ReturnStmt"
    if isinstance(node, jt.ThrowStatement):
        return "ThrowStmt"
    if isinstance(node, jt.LocalVariableDeclaration):
        return "VarDecl"
    if isinstance(node, jt.FieldDeclaration):
        return "VarDecl"
    if isinstance(node, jt.AssertStatement):
        return "AssertStmt"
    if isinstance(node, jt.BreakStatement):
        return "BreakStmt"
    if isinstance(node, jt.ContinueStatement):
        return "ContinueStmt"
    if isinstance(node, jt.IfStatement):
        return "IfStmt"
    if isinstance(node, jt.WhileStatement):
        return "WhileStmt"
    if isinstance(node, jt.DoStatement):
        return "DoStmt"
    if isinstance(node, jt.ForStatement):
        return "ForStmt"
    if isinstance(node, jt.SwitchStatement):
        return "SwitchStmt"
    if isinstance(node, jt.CatchClause):
        return "CatchClause"
    if isinstance(node, jt.TryStatement):
        return "TryStmt"
    if isinstance(node, jt.SynchronizedStatement):
        return "SynchronizedStmt"
    if isinstance(node, (jt.MethodInvocation, jt.SuperMethodInvocation)):
        arity = len(list(getattr(node, "arguments", []) or []))
        return f"Call$arity={arity}"
    if isinstance(node, jt.ClassCreator):
        arity = len(list(getattr(node, "arguments", []) or []))
        return f"New$arity={arity}"
    if isinstance(node, jt.MemberReference):
        return "FieldAccess" if compact_ws(getattr(node, "qualifier", "")) else "ID"
    if isinstance(node, jt.SuperMemberReference):
        return "SUPER"
    if isinstance(node, jt.This):
        return "THIS"
    if isinstance(node, jt.Assignment):
        return ASSIGNMENT_LABELS.get(getattr(node, "type", None), "Assign_EQ")
    if isinstance(node, jt.BinaryOperation):
        return BINARY_LABELS.get(getattr(node, "operator", None), "OtherExpr")
    if isinstance(node, jt.Cast):
        return "Cast"
    if isinstance(node, jt.TernaryExpression):
        return "Ternary"
    if isinstance(node, jt.Literal):
        return normalize_literal(getattr(node, "value", None))
    if isinstance(node, jt.ClassReference):
        return "TYPE"
    if isinstance(node, jt.ReferenceType):
        return "TYPE"
    if isinstance(node, jt.BasicType):
        return "TYPE"
    if isinstance(node, jt.ArrayCreator):
        return "New$arity=0"
    if isinstance(node, javalang.ast.Node):
        return "OtherStmt" if is_statement_node(node) else "OtherExpr"
    if isinstance(node, str) and IDENTIFIER_RE.match(node):
        return "ID"
    return "EMPTY"


def first_variable_initializer(node: jt.LocalVariableDeclaration) -> Any | None:
    declarators = list(getattr(node, "declarators", []) or [])
    if not declarators:
        return None
    return getattr(declarators[0], "initializer", None)


def first_field_initializer(node: jt.FieldDeclaration) -> Any | None:
    declarators = list(getattr(node, "declarators", []) or [])
    if not declarators:
        return None
    return getattr(declarators[0], "initializer", None)


def build_children(node: Any) -> tuple[Any, ...]:
    if node is None:
        return ()
    if isinstance(node, jt.StatementExpression):
        return (getattr(node, "expression", None),)
    if isinstance(node, jt.ReturnStatement):
        return (getattr(node, "expression", None),)
    if isinstance(node, jt.ThrowStatement):
        return (getattr(node, "expression", None),)
    if isinstance(node, jt.LocalVariableDeclaration):
        return ("TYPE", first_variable_initializer(node))
    if isinstance(node, jt.FieldDeclaration):
        return ("TYPE", first_field_initializer(node))
    if isinstance(node, jt.AssertStatement):
        return (getattr(node, "condition", None),)
    if isinstance(node, jt.IfStatement):
        return (getattr(node, "condition", None),)
    if isinstance(node, jt.WhileStatement):
        return (getattr(node, "condition", None),)
    if isinstance(node, jt.DoStatement):
        return (getattr(node, "condition", None),)
    if isinstance(node, jt.ForStatement):
        control = getattr(node, "control", None)
        if isinstance(control, jt.ForControl):
            return (
                getattr(control, "init", None),
                getattr(control, "condition", None),
                getattr(control, "update", None),
            )
        if isinstance(control, jt.EnhancedForControl):
            return ("TYPE", getattr(control, "iterable", None))
        return ("EMPTY", "EMPTY", "EMPTY")
    if isinstance(node, jt.SwitchStatement):
        return (getattr(node, "expression", None),)
    if isinstance(node, jt.CatchClause):
        parameter = getattr(node, "parameter", None)
        if parameter is None:
            return ("EMPTY",)
        return ("TYPE",)
    if isinstance(node, jt.SynchronizedStatement):
        return (getattr(node, "lock", None),)
    if isinstance(node, (jt.MethodInvocation, jt.SuperMethodInvocation)):
        qualifier = getattr(node, "qualifier", None)
        arguments = tuple(getattr(node, "arguments", []) or [])
        if not qualifier and not arguments:
            return ("EMPTY",)
        children: list[Any] = []
        if qualifier:
            children.append(qualifier)
        elif not arguments:
            children.append("EMPTY")
        children.extend(arguments)
        return tuple(children)
    if isinstance(node, jt.ClassCreator):
        arguments = tuple(getattr(node, "arguments", []) or [])
        return arguments or ("EMPTY",)
    if isinstance(node, jt.MemberReference):
        qualifier = compact_ws(getattr(node, "qualifier", None))
        if qualifier:
            return ("ID",)
        return ()
    if isinstance(node, jt.Assignment):
        return (getattr(node, "expressionl", None), getattr(node, "value", None))
    if isinstance(node, jt.BinaryOperation):
        return (getattr(node, "operandl", None), getattr(node, "operandr", None))
    if isinstance(node, jt.Cast):
        return ("TYPE", getattr(node, "expression", None))
    if isinstance(node, jt.TernaryExpression):
        return (
            getattr(node, "condition", None),
            getattr(node, "if_true", None),
            getattr(node, "if_false", None),
        )
    return ()


def build_anchor_sig(node: Any, depth: int = MAX_SIG_DEPTH) -> str:
    if node is None:
        return "EMPTY"
    if isinstance(node, str):
        return normalize_scalar_child(node)
    label = label_for_node(node)
    if depth <= 0:
        return label
    children = build_children(node)
    if not children:
        return label
    rendered_children = ",".join(build_anchor_sig(child, depth - 1) for child in children)
    return f"{label}({rendered_children})"


def depth_of_node(node: Any, depth: int = MAX_SIG_DEPTH) -> int:
    if node is None or isinstance(node, str):
        return 1
    if depth <= 0:
        return 1
    children = build_children(node)
    if not children:
        return 1
    return 1 + max(depth_of_node(child, depth - 1) for child in children)


def depth_bin(max_depth: int) -> str:
    if max_depth <= 2:
        return "1"
    if max_depth == 3:
        return "2"
    return "3"


def extract_relation_type(relation_sig: str) -> str:
    if ":" not in relation_sig:
        return "none"
    return relation_sig.split(":", 1)[1]


def canonicalize_forest(
    anchors: tuple[PendingAnchor, ...],
    relations: tuple[tuple[int, int, str], ...],
) -> tuple[tuple[AnchorRecord, ...], tuple[str, ...], str, str]:
    rendered_anchors = [
        (
            index,
            anchor.anchor_kind,
            build_anchor_sig(anchor.node),
            label_for_node(anchor.node),
            depth_of_node(anchor.node),
        )
        for index, anchor in enumerate(anchors)
    ]
    rendered_anchors.sort(key=lambda item: (item[1], item[3], item[2]))
    remap = {old_index: new_index for new_index, (old_index, *_rest) in enumerate(rendered_anchors)}

    anchor_records = tuple(
        AnchorRecord(anchor_kind=anchor_kind, anchor_sig=anchor_sig)
        for _, anchor_kind, anchor_sig, _root_label, _depth in rendered_anchors
    )
    root_labels = [root_label for _, _kind, _sig, root_label, _depth in rendered_anchors]
    anchor_kinds = [anchor_kind for _, anchor_kind, _sig, _root_label, _depth in rendered_anchors]
    max_anchor_depth = max(depth for _, _kind, _sig, _root_label, depth in rendered_anchors)

    relation_sigs: list[str] = []
    for left, right, relation_type in relations:
        new_left = remap[left]
        new_right = remap[right]
        if new_left == new_right:
            continue
        if new_left > new_right:
            new_left, new_right = new_right, new_left
        relation_sigs.append(f"{new_left}-{new_right}:{relation_type}")
    relation_sigs = sorted(set(relation_sigs))

    relation_types = sorted({extract_relation_type(item) for item in relation_sigs}) or ["none"]
    bucket_key = (
        f"root={DUMMY_ROOT_LABEL}|a{len(anchor_records)}|d{depth_bin(max_anchor_depth)}|"
        f"k={','.join(sorted(anchor_kinds))}|r={','.join(sorted(root_labels))}|rel={','.join(relation_types)}"
    )
    canonical_anchor_block = "||".join(f"{item.anchor_kind}::{item.anchor_sig}" for item in anchor_records)
    canonical = f"ROOT={DUMMY_ROOT_LABEL}|A={canonical_anchor_block}|R={'||'.join(relation_sigs)}"
    return anchor_records, tuple(relation_sigs), bucket_key, short_hash(canonical)


def block_statement_list(block: Any) -> list[Any]:
    if block is None:
        return []
    if isinstance(block, list):
        return [item for item in block if item is not None]
    if isinstance(block, jt.BlockStatement):
        return list(getattr(block, "statements", []) or [])
    return [block]


def collect_statement_blocks(method_decl: Any) -> list[list[Any]]:
    blocks: list[list[Any]] = []

    def walk_statements(statements: list[Any]) -> None:
        if not statements:
            return
        blocks.append([item for item in statements if item is not None])
        for statement in statements:
            if isinstance(statement, jt.IfStatement):
                walk_statements(block_statement_list(getattr(statement, "then_statement", None)))
                walk_statements(block_statement_list(getattr(statement, "else_statement", None)))
            elif isinstance(statement, (jt.WhileStatement, jt.DoStatement, jt.ForStatement)):
                walk_statements(block_statement_list(getattr(statement, "body", None)))
            elif isinstance(statement, jt.TryStatement):
                walk_statements(block_statement_list(getattr(statement, "block", None)))
                for catch_clause in list(getattr(statement, "catches", []) or []):
                    walk_statements(block_statement_list(getattr(catch_clause, "block", None)))
                walk_statements(block_statement_list(getattr(statement, "finally_block", None)))
            elif isinstance(statement, jt.SwitchStatement):
                for case in list(getattr(statement, "cases", []) or []):
                    walk_statements(block_statement_list(getattr(case, "statements", None)))
            elif isinstance(statement, jt.SynchronizedStatement):
                walk_statements(block_statement_list(getattr(statement, "block", None)))

    walk_statements(list(getattr(method_decl, "body", []) or []))
    return blocks


def first_body_statement(node: Any) -> Any | None:
    if isinstance(node, jt.IfStatement):
        statements = block_statement_list(getattr(node, "then_statement", None))
        return statements[0] if statements else None
    if isinstance(node, (jt.WhileStatement, jt.DoStatement, jt.ForStatement)):
        statements = block_statement_list(getattr(node, "body", None))
        return statements[0] if statements else None
    if isinstance(node, jt.SwitchStatement):
        for case in list(getattr(node, "cases", []) or []):
            statements = block_statement_list(getattr(case, "statements", None))
            if statements:
                return statements[0]
        return None
    if isinstance(node, jt.CatchClause):
        statements = block_statement_list(getattr(node, "block", None))
        return statements[0] if statements else None
    return None


def is_control_header_node(node: Any) -> bool:
    return isinstance(node, CONTROL_HEADER_TYPES)


def build_single_pending_forest(method_decl: Any) -> tuple[tuple[PendingAnchor, ...], tuple[tuple[int, int, str], ...]]:
    anchors: list[PendingAnchor] = []
    relations: list[tuple[int, int, str]] = []
    top_level_anchor_indices: list[int] = []
    seen_anchor_keys: dict[tuple[str, str], int] = {}

    def register_anchor(anchor_kind: str, node: Any) -> int:
        anchor_sig = build_anchor_sig(node)
        key = (anchor_kind, anchor_sig)
        if key in seen_anchor_keys:
            return seen_anchor_keys[key]
        index = len(anchors)
        anchors.append(PendingAnchor(anchor_kind=anchor_kind, node=node))
        seen_anchor_keys[key] = index
        return index

    top_level_statements = [stmt for stmt in list(getattr(method_decl, "body", []) or []) if stmt is not None]
    for statement in top_level_statements:
        if not is_statement_node(statement):
            continue
        if is_control_header_node(statement):
            anchor_index = register_anchor("control_header", statement)
            body_statement = first_body_statement(statement)
            if body_statement is not None:
                body_index = register_anchor("statement_center", body_statement)
                relations.append((anchor_index, body_index, "guard_to_body"))
        else:
            anchor_index = register_anchor("statement_center", statement)
        top_level_anchor_indices.append(anchor_index)

    for left, right in zip(top_level_anchor_indices, top_level_anchor_indices[1:]):
        if left == right:
            continue
        relations.append((left, right, "adjacent_stmt"))
        relations.append((left, right, "same_block"))

    return tuple(anchors), tuple(relations)


def build_expression_forest(expression: Any) -> tuple[tuple[PendingAnchor, ...], tuple[tuple[int, int, str], ...]]:
    return (PendingAnchor("expression_center", expression),), ()


def is_expression_center_node(node: Any) -> bool:
    return isinstance(node, EXPRESSION_CENTER_TYPES)


def collect_statement_contexts(method_decl: Any) -> dict[int, StatementContext]:
    contexts: dict[int, StatementContext] = {}
    next_block_id = 0

    def walk(statements: list[Any], parent_control: Any | None = None) -> None:
        nonlocal next_block_id
        block = tuple(item for item in statements if item is not None)
        if not block:
            return
        block_id = next_block_id
        next_block_id += 1
        for index, statement in enumerate(block):
            if not is_statement_node(statement):
                continue
            contexts[id(statement)] = StatementContext(
                statement=statement,
                block_id=block_id,
                block_statements=block,
                index=index,
                parent_control=parent_control,
            )
            if isinstance(statement, jt.IfStatement):
                walk(block_statement_list(getattr(statement, "then_statement", None)), statement)
                walk(block_statement_list(getattr(statement, "else_statement", None)), statement)
            elif isinstance(statement, (jt.WhileStatement, jt.DoStatement, jt.ForStatement)):
                walk(block_statement_list(getattr(statement, "body", None)), statement)
            elif isinstance(statement, jt.TryStatement):
                walk(block_statement_list(getattr(statement, "block", None)), statement)
                for catch_clause in list(getattr(statement, "catches", []) or []):
                    walk(block_statement_list(getattr(catch_clause, "block", None)), catch_clause)
                walk(block_statement_list(getattr(statement, "finally_block", None)), statement)
            elif isinstance(statement, jt.SwitchStatement):
                for case in list(getattr(statement, "cases", []) or []):
                    walk(block_statement_list(getattr(case, "statements", None)), statement)
            elif isinstance(statement, jt.SynchronizedStatement):
                walk(block_statement_list(getattr(statement, "block", None)), statement)

    walk(list(getattr(method_decl, "body", []) or []))
    return contexts


def extract_statement_nodes(method_decl: Any) -> tuple[Any, ...]:
    return tuple(
        statement
        for statement in list(getattr(method_decl, "body", []) or [])
        if statement is not None and is_statement_node(statement)
    )


def statement_label_sequence(statements: Iterable[Any]) -> tuple[str, ...]:
    return tuple(label_for_node(statement) for statement in statements if statement is not None and is_statement_node(statement))


def find_matching_statement_sequence(method_decl: Any, snippet_method_decl: Any) -> tuple[Any, ...]:
    snippet_statements = extract_statement_nodes(snippet_method_decl)
    if not snippet_statements:
        return ()
    target_sigs = [build_anchor_sig(statement) for statement in snippet_statements]
    for block in collect_statement_blocks(method_decl):
        candidate_block = [statement for statement in block if statement is not None and is_statement_node(statement)]
        if len(candidate_block) < len(target_sigs):
            continue
        block_sigs = [build_anchor_sig(statement) for statement in candidate_block]
        window = len(target_sigs)
        for start_index in range(0, len(block_sigs) - window + 1):
            if block_sigs[start_index : start_index + window] == target_sigs:
                return tuple(candidate_block[start_index : start_index + window])
    return ()


def find_matching_statement_sequence_by_label(method_decl: Any, snippet_method_decl: Any) -> tuple[Any, ...]:
    snippet_statements = extract_statement_nodes(snippet_method_decl)
    if not snippet_statements:
        return ()
    target_labels = statement_label_sequence(snippet_statements)
    if not target_labels:
        return ()
    hits: list[tuple[Any, ...]] = []
    for block in collect_statement_blocks(method_decl):
        candidate_block = [statement for statement in block if statement is not None and is_statement_node(statement)]
        if len(candidate_block) < len(target_labels):
            continue
        block_labels = statement_label_sequence(candidate_block)
        window = len(target_labels)
        for start_index in range(0, len(block_labels) - window + 1):
            if block_labels[start_index : start_index + window] == target_labels:
                hits.append(tuple(candidate_block[start_index : start_index + window]))
    unique_hits: list[tuple[Any, ...]] = []
    seen: set[tuple[int, ...]] = set()
    for hit in hits:
        key = tuple(id(item) for item in hit)
        if key in seen:
            continue
        seen.add(key)
        unique_hits.append(hit)
    if len(unique_hits) == 1:
        return unique_hits[0]
    return ()


def find_matching_expression_context(
    method_decl: Any,
    target_expression: Any,
    statement_contexts: dict[int, StatementContext],
) -> tuple[Any, StatementContext] | None:
    target_sig = build_anchor_sig(target_expression)
    for context in statement_contexts.values():
        for node in iter_nodes(context.statement):
            if is_expression_center_node(node) and build_anchor_sig(node) == target_sig:
                return node, context
    return None


def register_pending_anchor(
    anchors: list[PendingAnchor],
    seen_anchor_keys: dict[tuple[str, str], int],
    anchor_kind: str,
    node: Any,
) -> int:
    anchor_sig = build_anchor_sig(node)
    key = (anchor_kind, anchor_sig)
    if key in seen_anchor_keys:
        return seen_anchor_keys[key]
    index = len(anchors)
    anchors.append(PendingAnchor(anchor_kind=anchor_kind, node=node))
    seen_anchor_keys[key] = index
    return index


def build_statement_local_forest(
    statement_contexts: dict[int, StatementContext],
    target_statements: tuple[Any, ...],
) -> tuple[tuple[PendingAnchor, ...], tuple[tuple[int, int, str], ...]]:
    contexts = [statement_contexts.get(id(statement)) for statement in target_statements]
    contexts = [context for context in contexts if context is not None]
    if not contexts:
        return (), ()
    if len({context.block_id for context in contexts}) != 1:
        return (), ()

    anchors: list[PendingAnchor] = []
    relations: list[tuple[int, int, str]] = []
    seen_anchor_keys: dict[tuple[str, str], int] = {}

    def add_statement_anchor(statement: Any) -> int:
        if is_control_header_node(statement):
            anchor_index = register_pending_anchor(anchors, seen_anchor_keys, "control_header", statement)
            body_statement = first_body_statement(statement)
            if body_statement is not None:
                body_index = register_pending_anchor(anchors, seen_anchor_keys, "statement_center", body_statement)
                relations.append((anchor_index, body_index, "guard_to_body"))
            return anchor_index
        return register_pending_anchor(anchors, seen_anchor_keys, "statement_center", statement)

    first_context = contexts[0]
    last_context = contexts[-1]
    ordered_statements: list[Any] = []
    if first_context.index > 0:
        ordered_statements.append(first_context.block_statements[first_context.index - 1])
    ordered_statements.extend(target_statements)
    if last_context.index + 1 < len(last_context.block_statements):
        ordered_statements.append(last_context.block_statements[last_context.index + 1])

    ordered_main_indices = [add_statement_anchor(statement) for statement in ordered_statements]
    for left_index, right_index in zip(ordered_main_indices, ordered_main_indices[1:]):
        if left_index == right_index:
            continue
        relations.append((left_index, right_index, "adjacent_stmt"))
        relations.append((left_index, right_index, "same_block"))

    parent_control = first_context.parent_control
    if parent_control is not None:
        parent_index = add_statement_anchor(parent_control)
        target_index = add_statement_anchor(target_statements[0])
        if parent_index != target_index:
            relations.append((parent_index, target_index, "guard_to_body"))

    return tuple(anchors), tuple(relations)


def build_expression_local_forest(
    statement_context: StatementContext,
    expression_node: Any,
) -> tuple[tuple[PendingAnchor, ...], tuple[tuple[int, int, str], ...]]:
    anchors: list[PendingAnchor] = []
    relations: list[tuple[int, int, str]] = []
    seen_anchor_keys: dict[tuple[str, str], int] = {}

    def add_statement_anchor(statement: Any) -> int:
        if is_control_header_node(statement):
            anchor_index = register_pending_anchor(anchors, seen_anchor_keys, "control_header", statement)
            body_statement = first_body_statement(statement)
            if body_statement is not None:
                body_index = register_pending_anchor(anchors, seen_anchor_keys, "statement_center", body_statement)
                relations.append((anchor_index, body_index, "guard_to_body"))
            return anchor_index
        return register_pending_anchor(anchors, seen_anchor_keys, "statement_center", statement)

    expression_index = register_pending_anchor(anchors, seen_anchor_keys, "expression_center", expression_node)
    statement_index = add_statement_anchor(statement_context.statement)
    relation_type = "condition_of" if is_control_header_node(statement_context.statement) else "expr_in_stmt"
    if expression_index != statement_index:
        relations.append((statement_index, expression_index, relation_type))

    ordered_statements: list[Any] = []
    if statement_context.index > 0:
        ordered_statements.append(statement_context.block_statements[statement_context.index - 1])
    ordered_statements.append(statement_context.statement)
    if statement_context.index + 1 < len(statement_context.block_statements):
        ordered_statements.append(statement_context.block_statements[statement_context.index + 1])

    ordered_main_indices = [add_statement_anchor(statement) for statement in ordered_statements]
    for left_index, right_index in zip(ordered_main_indices, ordered_main_indices[1:]):
        if left_index == right_index:
            continue
        relations.append((left_index, right_index, "adjacent_stmt"))
        relations.append((left_index, right_index, "same_block"))

    if statement_context.parent_control is not None and not is_control_header_node(statement_context.statement):
        parent_index = add_statement_anchor(statement_context.parent_control)
        if parent_index != statement_index:
            relations.append((parent_index, statement_index, "guard_to_body"))

    return tuple(anchors), tuple(relations)


def make_unit_forest_record(
    unit_id: str,
    skill_id: str,
    pending_anchors: tuple[PendingAnchor, ...],
    pending_relations: tuple[tuple[int, int, str], ...],
    *,
    build_meta: dict[str, Any] | None = None,
) -> UnitForestRecord | None:
    if not pending_anchors:
        return None
    anchor_records, relation_sigs, bucket_key, forest_sig = canonicalize_forest(
        pending_anchors,
        pending_relations,
    )
    forest_record = ForestRecord(
        forest_id=f"{unit_id}::forest::0",
        root_label=DUMMY_ROOT_LABEL,
        anchors=anchor_records,
        relation_sigs=relation_sigs,
        bucket_key=bucket_key,
        forest_sig=forest_sig,
    )
    return UnitForestRecord(
        unit_id=str(unit_id),
        skill_id=skill_id,
        forest=forest_record,
        build_meta=build_meta,
    )


def should_allow_legacy_fallback(method_backed_reason: str | None) -> bool:
    if not method_backed_reason:
        return False
    if method_backed_reason == "missing_focus_method_after":
        return True
    if method_backed_reason.startswith("method_parse_failed:"):
        return True
    if method_backed_reason == "method_decl_no_candidate_forests":
        return True
    if method_backed_reason == "method_locator_not_found":
        return True
    return False


def legacy_quality_issue(
    record: UnitForestRecord,
    unit: dict[str, Any],
    parse_mode: str,
) -> str | None:
    anchors = tuple(record.forest.anchors)
    relations = tuple(record.forest.relation_sigs)
    anchor_sigs = [item.anchor_sig for item in anchors]
    anchor_kinds = [item.anchor_kind for item in anchors]
    ast_type = compact_ws(unit.get("ast_node_type_after"))

    if len(anchors) == 1 and not relations:
        anchor_sig = anchor_sigs[0]
        if parse_mode == "expression" and anchor_sig in LOW_INFORMATION_LEGACY_SIGS:
            return f"low_information_expression:{anchor_sig}"
        if anchor_sig in LOW_INFORMATION_LEGACY_SIGS:
            return f"low_information_single_anchor:{anchor_sig}"

    if ast_type in CONTROL_AST_TYPE_HINTS and "control_header" not in anchor_kinds:
        return f"ast_type_mismatch_missing_control_header:{ast_type}"
    if ast_type == "ThrowStmt" and not any(sig.startswith("ThrowStmt") for sig in anchor_sigs):
        return "ast_type_mismatch_missing_throw"
    if ast_type == "ReturnStmt" and not any(sig.startswith("ReturnStmt") for sig in anchor_sigs):
        return "ast_type_mismatch_missing_return"
    return None


def classify_degraded_kind(method_backed_reason: str | None, legacy_reason: str | None) -> str:
    if method_backed_reason == "missing_focus_method_after":
        return "missing_method_carrier"
    if method_backed_reason == "method_parse_failed:focus_method_signature_mismatch":
        return "method_carrier_signature_mismatch"
    if method_backed_reason and method_backed_reason.startswith("method_parse_failed:"):
        return "method_carrier_parse_failed"
    if method_backed_reason == "method_locator_not_found":
        return "method_locator_unresolved"
    if method_backed_reason == "method_decl_no_candidate_forests":
        return "method_decl_no_candidate_forests"
    if legacy_reason and legacy_reason.startswith("quality_rejected:"):
        return "legacy_quality_rejected"
    if legacy_reason and legacy_reason.startswith("parse_failed:"):
        return "legacy_parse_failed"
    if legacy_reason == "missing_fixed_code_snippet":
        return "missing_fixed_snippet"
    return "unresolved"


def build_degraded_unit_record(
    unit: dict[str, Any],
    skill_id: str,
    *,
    method_backed_reason: str | None,
    legacy_allowed: bool,
    legacy_reason: str | None,
) -> dict[str, Any]:
    raw_after = ((unit.get("representation") or {}).get("raw") or {}).get("after")
    degraded_reason = method_backed_reason or legacy_reason or "unknown"
    if legacy_reason and legacy_reason != degraded_reason:
        degraded_reason = f"{degraded_reason};legacy={legacy_reason}"
    return {
        "unit_id": str(unit.get("unit_id") or ""),
        "skill_id": str(skill_id),
        "build_status": "degraded",
        "degraded_kind": classify_degraded_kind(method_backed_reason, legacy_reason),
        "degraded_reason": degraded_reason,
        "file_path": unit.get("file_path"),
        "focus_class_name": unit.get("focus_class_name"),
        "focus_method_signature": unit.get("focus_method_signature"),
        "build_meta": {
            "primary_strategy": "method_backed_local_forest",
            "primary_reason": method_backed_reason,
            "legacy_allowed": legacy_allowed,
            "legacy_reason": legacy_reason,
            "has_focus_method_after": bool(compact_ws(unit.get("focus_method_after"))),
            "has_fixed_node_code": bool(compact_ws(unit.get("fixed_node_code"))),
            "has_representation_raw_after": bool(compact_ws(raw_after)),
            "ast_node_type_after": unit.get("ast_node_type_after"),
        },
    }


def build_method_backed_unit_forest_record(unit: dict[str, Any], skill_id: str) -> tuple[UnitForestRecord | None, str | None]:
    ast_type = compact_ws(unit.get("ast_node_type_after"))
    method_source = unit.get("focus_method_after")
    if not compact_ws(method_source):
        return None, "missing_focus_method_after"

    method_decl, method_parse_error = parse_wrapped_method(
        str(method_source),
        unit.get("focus_class_name"),
        unit.get("focus_method_signature"),
    )
    if method_decl is None:
        return None, f"method_parse_failed:{method_parse_error or 'focus_method_after_parse_failed'}"
    if not method_signature_matches(method_decl, unit.get("focus_method_signature")):
        return None, "method_parse_failed:focus_method_signature_mismatch"

    if ast_type in {"MethodDeclaration", "ConstructorDeclaration"}:
        pending_anchors, pending_relations = build_single_pending_forest(method_decl)
        record = make_unit_forest_record(
            str(unit["unit_id"]),
            skill_id,
            pending_anchors,
            pending_relations,
            build_meta={
                "strategy": "method_backed_local_forest",
                "method_parse_source": "focus_method_after",
                "locator_source": "focus_method_after",
                "locator_parse_mode": "method_decl",
                "local_forest_kind": "method_decl",
            },
        )
        if record is not None:
            return record, None
        return None, "method_decl_no_candidate_forests"

    statement_contexts = collect_statement_contexts(method_decl)
    for candidate in iter_unit_locator_candidates(unit):
        parse_mode, parsed_root, parse_error = parse_fixed_snippet(
            str(candidate.snippet_text),
            unit.get("focus_class_name"),
            unit.get("focus_method_signature"),
            candidate.ast_type_hint,
        )
        if parsed_root is None:
            continue

        if parse_mode == "expression":
            matched = find_matching_expression_context(method_decl, parsed_root, statement_contexts)
            if matched is None:
                continue
            expression_node, statement_context = matched
            pending_anchors, pending_relations = build_expression_local_forest(statement_context, expression_node)
            record = make_unit_forest_record(
                str(unit["unit_id"]),
                skill_id,
                pending_anchors,
                pending_relations,
                build_meta={
                    "strategy": "method_backed_local_forest",
                    "method_parse_source": "focus_method_after",
                    "locator_source": candidate.snippet_source,
                    "locator_parse_mode": parse_mode,
                    "local_forest_kind": "expression_centered",
                },
            )
            if record is not None:
                return record, None
            continue

        matched_statements = find_matching_statement_sequence(method_decl, parsed_root)
        match_mode = "exact_stmt_sig"
        if not matched_statements:
            matched_statements = find_matching_statement_sequence_by_label(method_decl, parsed_root)
            if matched_statements:
                match_mode = "unique_stmt_label_sequence"
        if not matched_statements:
            continue
        pending_anchors, pending_relations = build_statement_local_forest(statement_contexts, matched_statements)
        record = make_unit_forest_record(
            str(unit["unit_id"]),
            skill_id,
            pending_anchors,
            pending_relations,
            build_meta={
                "strategy": "method_backed_local_forest",
                "method_parse_source": "focus_method_after",
                "locator_source": candidate.snippet_source,
                "locator_parse_mode": parse_mode,
                "local_forest_kind": "statement_centered",
                "matched_statement_count": len(matched_statements),
                "locator_match_mode": match_mode,
            },
        )
        if record is not None:
            return record, None

    return None, "method_locator_not_found"


def build_legacy_unit_forest_record(unit: dict[str, Any], skill_id: str) -> tuple[UnitForestRecord | None, str | None]:
    snippet_candidates = iter_unit_snippet_candidates(unit)
    if not snippet_candidates:
        return None, "missing_fixed_code_snippet"

    last_parse_error: str | None = None
    last_quality_issue: str | None = None
    saw_parsed_candidate = False
    for candidate in snippet_candidates:
        parse_mode, parsed_root, parse_error = parse_fixed_snippet(
            str(candidate.snippet_text),
            unit.get("focus_class_name"),
            unit.get("focus_method_signature"),
            candidate.ast_type_hint,
        )
        if parsed_root is None:
            last_parse_error = parse_error or last_parse_error
            continue
        saw_parsed_candidate = True

        if parse_mode == "expression":
            pending_anchors, pending_relations = build_expression_forest(parsed_root)
        else:
            pending_anchors, pending_relations = build_single_pending_forest(parsed_root)
        if not pending_anchors:
            continue

        record = make_unit_forest_record(
            str(unit["unit_id"]),
            skill_id,
            pending_anchors,
            pending_relations,
            build_meta={
                "strategy": "legacy_snippet_forest",
                "snippet_source": candidate.snippet_source,
                "locator_parse_mode": parse_mode,
            },
        )
        if record is None:
            continue
        quality_issue = legacy_quality_issue(record, unit, parse_mode)
        if quality_issue is not None:
            last_quality_issue = f"{candidate.snippet_source}:{quality_issue}"
            continue
        return record, None

    if last_quality_issue is not None:
        return None, f"quality_rejected:{last_quality_issue}"
    if saw_parsed_candidate:
        return None, "no_candidate_forests"
    return None, f"parse_failed:{last_parse_error or 'snippet_parse_failed'}"


def build_unit_forest_outcome(
    unit: dict[str, Any],
    skill_id: str,
) -> tuple[UnitForestRecord | None, dict[str, Any] | None, str | None]:
    method_backed_record, method_backed_reason = build_method_backed_unit_forest_record(unit, skill_id)
    if method_backed_record is not None:
        return method_backed_record, None, None

    legacy_reason: str | None = None
    legacy_allowed = should_allow_legacy_fallback(method_backed_reason)
    if legacy_allowed:
        legacy_record, legacy_reason = build_legacy_unit_forest_record(unit, skill_id)
        if legacy_record is not None:
            return legacy_record, None, None

    degraded_record = build_degraded_unit_record(
        unit,
        skill_id,
        method_backed_reason=method_backed_reason,
        legacy_allowed=legacy_allowed,
        legacy_reason=legacy_reason,
    )
    return None, degraded_record, None


def build_unit_forest_record(unit: dict[str, Any], skill_id: str) -> tuple[UnitForestRecord | None, str | None]:
    record, degraded_record, skip_reason = build_unit_forest_outcome(unit, skill_id)
    if record is not None:
        return record, None
    if degraded_record is not None:
        return None, str(degraded_record.get("degraded_reason") or "degraded")
    return None, skip_reason

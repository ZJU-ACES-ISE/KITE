from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any


JAVA_KEYWORDS = {
    "abstract", "assert", "boolean", "break", "byte", "case", "catch", "char", "class",
    "const", "continue", "default", "do", "double", "else", "enum", "extends", "final",
    "finally", "float", "for", "goto", "if", "implements", "import", "instanceof", "int",
    "interface", "long", "native", "new", "package", "private", "protected", "public",
    "return", "short", "static", "strictfp", "super", "switch", "synchronized", "this",
    "throw", "throws", "transient", "try", "void", "volatile", "while", "true", "false", "null",
}

JAVA_LANG_TYPES = {
    "String", "Object", "Class", "Integer", "Long", "Short", "Double", "Float", "Boolean",
    "Byte", "Character", "Math", "System", "Exception", "RuntimeException", "Throwable",
    "StringBuilder", "StringBuffer", "Iterable", "Enum", "Override", "Deprecated", "SuppressWarnings",
}

COMMON_COLLECTION_TYPES = {
    "List", "ArrayList", "Map", "HashMap", "Set", "HashSet", "Collection", "Collections",
    "Iterator", "Iterable", "LinkedList", "Queue", "Deque", "Optional",
}

TYPE_TOKEN_RE = re.compile(r"\b([A-Z][A-Za-z0-9_]*)\b(?:\s*<[^;(){}]*>)?")
NEW_EXPR_RE = re.compile(r"\bnew\s+([A-Z][A-Za-z0-9_]*)\s*\(([^()]*)\)")
CAST_RE = re.compile(r"\(\s*([A-Z][A-Za-z0-9_]*)\s*(?:<[^()]*>)?\s*\)")
DECL_RE = re.compile(r"\b([A-Z][A-Za-z0-9_]*)\s*(?:<[^;(){}]*>)?\s+[a-zA-Z_][A-Za-z0-9_]*\b")
IMPORT_RE = re.compile(r"^\s*import\s+(?:static\s+)?([A-Za-z0-9_.*]+)\s*;", re.MULTILINE)
PACKAGE_RE = re.compile(r"^\s*package\s+([A-Za-z0-9_.]+)\s*;", re.MULTILINE)
CLASS_DECL_RE = re.compile(r"\b(?:class|interface|enum)\s+([A-Z][A-Za-z0-9_]*)\b")
METHOD_DECL_RE = re.compile(
    r"\b(?:public|protected|private|static|final|synchronized|native|abstract|strictfp|\s)+"
    r"(?:<[^>]+>\s*)?([A-Z][A-Za-z0-9_]*|void|int|long|short|double|float|boolean|char|byte)"
    r"(?:\s*<[^>]+>)?(?:\s*\[\s*\])*\s+([a-zA-Z_][A-Za-z0-9_]*)\s*\(",
)


@dataclass(slots=True)
class CompileAwareIssue:
    code: str
    severity: str
    message: str
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "severity": self.severity,
            "message": self.message,
            "details": dict(self.details),
        }


def _strip_comments_and_strings(source: str) -> str:
    text = str(source or "")
    text = re.sub(r"//.*", "", text)
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.DOTALL)
    text = re.sub(r'"(?:\\.|[^"\\])*"', '""', text)
    text = re.sub(r"'(?:\\.|[^'\\])*'", "''", text)
    return text


def _simple_imported_types(file_text: str) -> set[str]:
    imported: set[str] = set()
    for match in IMPORT_RE.finditer(str(file_text or "")):
        path = match.group(1)
        if path.endswith(".*"):
            continue
        imported.add(path.rsplit(".", 1)[-1])
    return imported


def _package_name(file_text: str) -> str:
    match = PACKAGE_RE.search(str(file_text or ""))
    return match.group(1) if match else ""


def _known_types(method_source: str, file_text: str | None = None) -> set[str]:
    file_text = str(file_text or "")
    combined = f"{file_text}\n{method_source or ''}"
    clean = _strip_comments_and_strings(combined)
    types = set(JAVA_LANG_TYPES)
    types.update(_simple_imported_types(file_text))
    types.update(CLASS_DECL_RE.findall(clean))
    for match in METHOD_DECL_RE.finditer(clean):
        ret = match.group(1)
        if ret and ret not in {"void", "int", "long", "short", "double", "float", "boolean", "char", "byte"}:
            types.add(ret)
    for token in TYPE_TOKEN_RE.findall(clean):
        if token not in JAVA_KEYWORDS:
            types.add(token)
    return types


def _type_tokens(text: str) -> set[str]:
    clean = _strip_comments_and_strings(text)
    tokens = set(TYPE_TOKEN_RE.findall(clean))
    return {token for token in tokens if token not in JAVA_KEYWORDS and token not in JAVA_LANG_TYPES}


def _introduced_type_tokens(before: str, after: str) -> set[str]:
    return _type_tokens(after) - _type_tokens(before)


def _contains_import_statement(text: str) -> bool:
    return bool(re.search(r"^\s*import\s+", str(text or ""), flags=re.MULTILINE))


def _split_args(args: str) -> list[str]:
    text = str(args or "").strip()
    if not text:
        return []
    result: list[str] = []
    depth_angle = depth_paren = depth_bracket = depth_brace = 0
    quote = ""
    escape = False
    current: list[str] = []
    for ch in text:
        if quote:
            current.append(ch)
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == quote:
                quote = ""
            continue
        if ch in {'"', "'"}:
            quote = ch
            current.append(ch)
            continue
        if ch == "<":
            depth_angle += 1
        elif ch == ">" and depth_angle:
            depth_angle -= 1
        elif ch == "(":
            depth_paren += 1
        elif ch == ")" and depth_paren:
            depth_paren -= 1
        elif ch == "[":
            depth_bracket += 1
        elif ch == "]" and depth_bracket:
            depth_bracket -= 1
        elif ch == "{":
            depth_brace += 1
        elif ch == "}" and depth_brace:
            depth_brace -= 1
        if ch == "," and not any([depth_angle, depth_paren, depth_bracket, depth_brace]):
            result.append("".join(current).strip())
            current = []
            continue
        current.append(ch)
    tail = "".join(current).strip()
    if tail:
        result.append(tail)
    return result


def _constructor_arities(text: str) -> dict[str, set[int]]:
    clean = _strip_comments_and_strings(text)
    result: dict[str, set[int]] = {}
    for match in NEW_EXPR_RE.finditer(clean):
        class_name = match.group(1)
        arity = len(_split_args(match.group(2)))
        result.setdefault(class_name, set()).add(arity)
    return result


def compile_aware_plan_issues(
    *,
    before: str,
    after: str,
    method_source: str,
    file_text: str | None = None,
    diff_id: str = "",
) -> list[CompileAwareIssue]:
    issues: list[CompileAwareIssue] = []
    before = str(before or "")
    after = str(after or "")
    method_source = str(method_source or "")
    file_text = str(file_text or "")

    if _contains_import_statement(after) and not _contains_import_statement(before):
        issues.append(
            CompileAwareIssue(
                code="compile_aware_import_edit_forbidden",
                severity="error",
                message="Plan introduces an import statement, but injector edits must stay inside the target method.",
                details={"diff_id": diff_id},
            )
        )

    known_types = _known_types(method_source, file_text)
    imported_types = _simple_imported_types(file_text)
    introduced_types = _introduced_type_tokens(before, after)
    unknown_types = sorted(
        token
        for token in introduced_types
        if token not in known_types and token not in imported_types and token not in JAVA_LANG_TYPES
    )
    for token in unknown_types:
        issues.append(
            CompileAwareIssue(
                code="compile_aware_unknown_type",
                severity="error",
                message="Plan introduces a type name that is not visible in the target file or method.",
                details={"diff_id": diff_id, "type_name": token},
            )
        )

    # Conservative guard for common collection helper types. If the type was not already present
    # in the method/file/imports, introducing it inside a method usually requires a new import.
    for token in sorted(introduced_types & COMMON_COLLECTION_TYPES):
        if token not in _type_tokens(method_source) and token not in imported_types:
            issues.append(
                CompileAwareIssue(
                    code="compile_aware_new_import_dependent_type",
                    severity="error",
                    message="Plan introduces a common library type that is not already visible without adding an import.",
                    details={"diff_id": diff_id, "type_name": token},
                )
            )

    before_arities = _constructor_arities(before)
    method_arities = _constructor_arities(method_source)
    after_arities = _constructor_arities(after)
    for class_name, arities in sorted(after_arities.items()):
        known_arities = set(before_arities.get(class_name) or method_arities.get(class_name) or set())
        if not known_arities:
            continue
        for arity in sorted(arities):
            if arity not in known_arities:
                issues.append(
                    CompileAwareIssue(
                        code="compile_aware_constructor_arity_mismatch",
                        severity="error",
                        message="Plan changes a constructor call to an arity not observed in the fixed target method.",
                        details={
                            "diff_id": diff_id,
                            "class_name": class_name,
                            "after_arity": arity,
                            "observed_arities": sorted(known_arities),
                        },
                    )
                )

    return issues


def compile_aware_issue_dicts(**kwargs: Any) -> list[dict[str, Any]]:
    return [issue.to_dict() for issue in compile_aware_plan_issues(**kwargs)]

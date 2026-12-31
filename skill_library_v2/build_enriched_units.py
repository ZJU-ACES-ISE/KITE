from __future__ import annotations

import argparse
import difflib
import re
import time
from collections import Counter, defaultdict
from hashlib import sha1
from pathlib import Path
from typing import Any, Iterable

from common import (
    empty_token_usage,
    ensure_commit_available,
    ensure_dir,
    ensure_repo_cache,
    load_config,
    now_iso,
    ProgressBar,
    read_git_file,
    read_jsonl,
    rel_to_code,
    unique_list,
    write_json,
    write_jsonl,
)
from java_ast_primary import run_source_index
from schemas import make_enriched_review_event, make_enriched_unit


IDENTIFIER_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*$")
STRING_LITERAL_RE = re.compile(r'"(?:\\.|[^"\\])*"')
CHAR_LITERAL_RE = re.compile(r"'(?:\\.|[^'\\])*'")
INT_LITERAL_RE = re.compile(r"^[0-9]+$")
FLOAT_LITERAL_RE = re.compile(r"^[0-9]+\.[0-9]+$")
COMMENT_BLOCK_RE = re.compile(r"/\*.*?\*/", re.DOTALL)
COMMENT_LINE_RE = re.compile(r"//.*?$", re.MULTILINE)
INLINE_COMMENT_CODE_ANCHOR_RE = re.compile(
    r"\bif\s*\(|"
    r"\breturn\b|"
    r"\bthrow\b|"
    r"\b(?:boolean|byte|short|int|long|float|double|char|String|Object|Type|Method)\b|"
    r"\b[A-Za-z_][A-Za-z0-9_<>\[\]\.?]*\s+[A-Za-z_][A-Za-z0-9_]*\s*=|"
    r"\b[A-Za-z_][A-Za-z0-9_]*\s*="
)
TOKEN_RE = re.compile(
    r'"(?:\\.|[^"\\])*"|'
    r"'(?:\\.|[^'\\])*'|"
    r"\b\d+\.\d+\b|"
    r"\b\d+\b|"
    r"==|!=|<=|>=|&&|\|\||->|::|"
    r"[A-Za-z_][A-Za-z0-9_]*|"
    r"[{}()\[\].,;:+\-*/%<>!=?]"
)
BOUNDARY_LITERAL_TOKENS = {"null", "true", "false", "0", "1", "-1", '""'}
JAVA_KEYWORDS = {
    "abstract",
    "assert",
    "boolean",
    "break",
    "byte",
    "case",
    "catch",
    "char",
    "class",
    "const",
    "continue",
    "default",
    "do",
    "double",
    "else",
    "enum",
    "extends",
    "false",
    "final",
    "finally",
    "float",
    "for",
    "goto",
    "if",
    "implements",
    "import",
    "instanceof",
    "int",
    "interface",
    "long",
    "native",
    "new",
    "null",
    "package",
    "private",
    "protected",
    "public",
    "return",
    "short",
    "static",
    "strictfp",
    "super",
    "switch",
    "synchronized",
    "this",
    "throw",
    "throws",
    "transient",
    "true",
    "try",
    "void",
    "volatile",
    "while",
}
PRESERVED_API_LEAF_NAMES = {
    "equals",
    "isEmpty",
    "size",
    "contains",
    "get",
    "set",
    "add",
    "remove",
    "toLowerCase",
    "toUpperCase",
    "startsWith",
    "endsWith",
    "length",
}


def compact_ws(text: str | None) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def line_anchor(unit: dict[str, Any]) -> int:
    after = (unit.get("node_location") or {}).get("after") or {}
    before = (unit.get("node_location") or {}).get("before") or {}
    return int(after.get("start_line") or before.get("start_line") or 0)


def unit_span(unit: dict[str, Any]) -> int:
    before_range = (unit.get("node_location") or {}).get("before") or {}
    after_range = (unit.get("node_location") or {}).get("after") or {}
    spans: list[int] = []
    for line_range in (before_range, after_range):
        start_line = line_range.get("start_line")
        end_line = line_range.get("end_line")
        if start_line is None and end_line is None:
            continue
        start_value = int(start_line or end_line or 0)
        end_value = int(end_line or start_line or start_value)
        spans.append(max(end_value - start_value, 0))
    return min(spans) if spans else 0


def top_level_split(text: str, delimiter: str = ",") -> list[str]:
    parts: list[str] = []
    current: list[str] = []
    depth = 0
    for char in text:
        if char == "<":
            depth += 1
        elif char == ">":
            depth = max(depth - 1, 0)
        elif char == delimiter and depth == 0:
            parts.append("".join(current))
            current = []
            continue
        current.append(char)
    parts.append("".join(current))
    return parts


def normalize_parameter_signature(params_text: str) -> str:
    compact_params = compact_ws(params_text)
    if not compact_params:
        return ""
    normalized: list[str] = []
    for raw_param in top_level_split(compact_params):
        parameter = compact_ws(raw_param)
        if not parameter:
            continue
        parameter = re.sub(r"@\w+(?:\([^)]*\))?\s*", "", parameter)
        tokens = parameter.split()
        if len(tokens) >= 2:
            normalized.append(" ".join(tokens[:-1]))
        else:
            normalized.append(tokens[0])
    return ", ".join(normalized)


def canonical_method_signature(signature: str | None) -> str:
    compacted = compact_ws(signature)
    if not compacted or "(" not in compacted or not compacted.endswith(")"):
        return compacted
    name, remainder = compacted.split("(", 1)
    params = remainder[:-1]
    normalized = normalize_parameter_signature(params)
    return f"{compact_ws(name)}({normalized})"


def signature_name(signature: str | None) -> str:
    compacted = compact_ws(signature)
    if "(" not in compacted:
        return compacted
    return compacted.split("(", 1)[0]


def signature_arity(signature: str | None) -> int:
    compacted = compact_ws(signature)
    if not compacted or "(" not in compacted or not compacted.endswith(")"):
        return 0
    params = compacted.split("(", 1)[1][:-1].strip()
    if not params:
        return 0
    return len([part for part in top_level_split(params) if compact_ws(part)])


def strip_java_comments(text: str) -> str:
    if not text:
        return ""
    repaired_lines: list[str] = []
    for raw_line in text.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        line = raw_line
        while "//" in line:
            prefix, suffix = line.split("//", 1)
            anchor = INLINE_COMMENT_CODE_ANCHOR_RE.search(suffix)
            if anchor:
                line = f"{prefix} {suffix[anchor.start():]}".rstrip()
                continue
            line = prefix.rstrip()
            break
        repaired_lines.append(line)
    without_block = COMMENT_BLOCK_RE.sub(" ", "\n".join(repaired_lines))
    return COMMENT_LINE_RE.sub(" ", without_block)


def tokenize_javaish(text: str) -> list[str]:
    if not text:
        return []
    return TOKEN_RE.findall(text)


def render_tokens(tokens: Iterable[str]) -> str:
    text = " ".join(token for token in tokens if token)
    text = re.sub(r"\s+([,.;)\]}])", r"\1", text)
    text = re.sub(r"([({\[])\s+", r"\1", text)
    text = re.sub(r"\s*([.])\s*", r"\1", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def token_delta(before_tokens: list[str], after_tokens: list[str]) -> int:
    matcher = difflib.SequenceMatcher(a=before_tokens, b=after_tokens, autojunk=False)
    changed = 0
    for tag, start_a, end_a, start_b, end_b in matcher.get_opcodes():
        if tag == "equal":
            continue
        changed += max(end_a - start_a, end_b - start_b)
    return changed


def extract_unit_paths(unit: dict[str, Any]) -> tuple[str, str]:
    hunk_ref = unit.get("hunk_ref") or {}
    if isinstance(hunk_ref.get("merged_from"), list) and hunk_ref["merged_from"]:
        first = hunk_ref["merged_from"][0] or {}
        return str(first.get("source_path") or ""), str(first.get("target_path") or "")
    return str(hunk_ref.get("source_path") or ""), str(hunk_ref.get("target_path") or "")


def source_slice(source_text: str, start_line: int | None, end_line: int | None) -> str:
    if not source_text or start_line is None and end_line is None:
        return ""
    lines = source_text.splitlines()
    start = max(int(start_line or end_line or 1), 1)
    end = min(int(end_line or start_line or start), len(lines))
    if start > end or not lines:
        return ""
    return "\n".join(lines[start - 1 : end]).strip()


def source_window(source_text: str, start_line: int | None, end_line: int | None, window: int) -> str:
    if not source_text or start_line is None and end_line is None:
        return ""
    lines = source_text.splitlines()
    start = max((start_line or end_line or 1) - window, 1)
    end = min((end_line or start_line or len(lines)) + window, len(lines))
    selected: list[str] = []
    for index in range(start, end + 1):
        selected.append(f"{index}: {lines[index - 1]}")
    return "\n".join(selected).strip()


def leaf_api_name(api_name: str) -> str:
    compacted = compact_ws(api_name)
    if not compacted:
        return ""
    return compacted.split(".")[-1]


def build_source_index_response(before_source: str, after_source: str, cache_dir: Path) -> dict[str, Any]:
    ensure_dir(cache_dir)
    cache_key = sha1(f"{before_source}\n<<BUGFORGE_SPLIT>>\n{after_source}".encode("utf-8")).hexdigest()[:16]
    source_dir = cache_dir / cache_key
    ensure_dir(source_dir)
    before_path = source_dir / "before.java"
    after_path = source_dir / "after.java"
    before_path.write_text(before_source, encoding="utf-8")
    after_path.write_text(after_source, encoding="utf-8")
    return run_source_index(before_path, after_path)


def load_bug_instance_map(config: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {
        str(item.get("instance_id") or ""): item
        for item in read_jsonl(config["_output_paths"]["bug_instances"])
        if str(item.get("instance_id") or "")
    }


def select_input_units(
    config: dict[str, Any],
    limit: int | None,
    instance_id: str | None,
    unit_id: str | None,
) -> tuple[list[dict[str, Any]], list[str]]:
    paths = config["_output_paths"]
    bug_instances = read_jsonl(paths["bug_instances"])
    if instance_id:
        bug_instances = [item for item in bug_instances if item.get("instance_id") == instance_id]
    if limit is not None:
        bug_instances = bug_instances[:limit]
    selected_instance_ids = [str(item.get("instance_id") or "") for item in bug_instances if str(item.get("instance_id") or "")]
    selected_instance_id_set = set(selected_instance_ids)
    units = [
        item
        for item in read_jsonl(paths["ast_bug_units"])
        if str(item.get("source_instance_id") or "") in selected_instance_id_set
    ]
    if unit_id:
        units = [item for item in units if item.get("unit_id") == unit_id]
    units.sort(key=lambda item: (str(item.get("source_instance_id") or ""), str(item.get("file_path") or ""), line_anchor(item), str(item.get("unit_id") or "")))
    return units, selected_instance_ids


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


def range_contains(
    outer_start: int | None,
    outer_end: int | None,
    inner_start: int | None,
    inner_end: int | None,
) -> bool:
    outer_start, outer_end = normalize_line_span(outer_start, outer_end)
    inner_start, inner_end = normalize_line_span(inner_start, inner_end)
    if outer_start is None or outer_end is None or inner_start is None or inner_end is None:
        return False
    return outer_start <= inner_start and inner_end <= outer_end


def range_overlaps(
    first_start: int | None,
    first_end: int | None,
    second_start: int | None,
    second_end: int | None,
) -> bool:
    first_start, first_end = normalize_line_span(first_start, first_end)
    second_start, second_end = normalize_line_span(second_start, second_end)
    if first_start is None or first_end is None or second_start is None or second_end is None:
        return False
    return not (first_end < second_start or second_end < first_start)


def range_span(start_line: int | None, end_line: int | None) -> int:
    start_line, end_line = normalize_line_span(start_line, end_line)
    if start_line is None or end_line is None:
        return 10**9
    return max(end_line - start_line, 0)


def range_distance(
    outer_start: int | None,
    outer_end: int | None,
    target_start: int | None,
    target_end: int | None,
) -> int:
    outer_start, outer_end = normalize_line_span(outer_start, outer_end)
    target_start, target_end = normalize_line_span(target_start, target_end)
    if outer_start is None or outer_end is None or target_start is None or target_end is None:
        return 10**9
    if range_overlaps(outer_start, outer_end, target_start, target_end):
        return 0
    if target_end < outer_start:
        return outer_start - target_end
    return target_start - outer_end


def unit_side_range(unit: dict[str, Any], side: str) -> tuple[int | None, int | None]:
    line_range = ((unit.get("node_location") or {}).get(side) or {})
    return normalize_line_span(
        line_value(line_range, "start_line", "startLine"),
        line_value(line_range, "end_line", "endLine"),
    )


def pick_matching_class(index_payload: dict[str, Any] | None, focus_class_name: str | None, target_range: tuple[int | None, int | None] | None = None) -> tuple[dict[str, Any] | None, str]:
    classes = list((index_payload or {}).get("classes") or [])
    if not classes:
        return None, "missing_class"
    target_start, target_end = target_range or (None, None)

    def class_sort_key(class_info: dict[str, Any]) -> tuple[int, int, int, str]:
        class_start, class_end = normalize_line_span(
            line_value(class_info, "startLine", "start_line"),
            line_value(class_info, "endLine", "end_line"),
        )
        exact_name_rank = 0 if focus_class_name and class_info.get("className") == focus_class_name else 1
        return (
            exact_name_rank,
            range_span(class_start, class_end),
            class_start if class_start is not None else 10**9,
            str(class_info.get("className") or ""),
        )

    if target_start is not None or target_end is not None:
        containing = [
            class_info
            for class_info in classes
            if range_contains(
                line_value(class_info, "startLine", "start_line"),
                line_value(class_info, "endLine", "end_line"),
                target_start,
                target_end,
            )
        ]
        if containing:
            return sorted(containing, key=class_sort_key)[0], "line_contains"
        overlapping = [
            class_info
            for class_info in classes
            if range_overlaps(
                line_value(class_info, "startLine", "start_line"),
                line_value(class_info, "endLine", "end_line"),
                target_start,
                target_end,
            )
        ]
        if overlapping:
            return sorted(overlapping, key=class_sort_key)[0], "line_overlap"
    if focus_class_name:
        for class_info in classes:
            if class_info.get("className") == focus_class_name:
                return class_info, "name_exact"
    return classes[0], "fallback_first_class"


def pick_matching_method(
    class_info: dict[str, Any] | None,
    focus_method_signature: str | None,
    target_range: tuple[int | None, int | None] | None = None,
) -> tuple[dict[str, Any] | None, str]:
    methods = list((class_info or {}).get("methods") or [])
    if not methods:
        return None, "missing_method"
    expected_canonical = canonical_method_signature(focus_method_signature)
    expected_name = signature_name(focus_method_signature)
    expected_arity = signature_arity(focus_method_signature)
    target_start, target_end = target_range or (None, None)

    def method_sort_key(method: dict[str, Any]) -> tuple[int, int, int, int, int, str]:
        method_start, method_end = normalize_line_span(
            line_value(method, "startLine", "start_line"),
            line_value(method, "endLine", "end_line"),
        )
        method_signature = canonical_method_signature(method.get("signature"))
        exact_sig_rank = 0 if expected_canonical and method_signature == expected_canonical else 1
        exact_name_rank = 0 if expected_name and method.get("name") == expected_name else 1
        arity_rank = 0 if expected_name and expected_arity == signature_arity(method.get("signature")) else 1
        return (
            exact_sig_rank,
            exact_name_rank,
            arity_rank,
            range_span(method_start, method_end),
            method_start if method_start is not None else 10**9,
            str(method.get("signature") or ""),
        )

    if target_start is not None or target_end is not None:
        containing = [
            method
            for method in methods
            if range_contains(
                line_value(method, "startLine", "start_line"),
                line_value(method, "endLine", "end_line"),
                target_start,
                target_end,
            )
        ]
        if containing:
            return sorted(containing, key=method_sort_key)[0], "line_contains"
        overlapping = [
            method
            for method in methods
            if range_overlaps(
                line_value(method, "startLine", "start_line"),
                line_value(method, "endLine", "end_line"),
                target_start,
                target_end,
            )
        ]
        if overlapping:
            return sorted(overlapping, key=method_sort_key)[0], "line_overlap"
        near_named = []
        if expected_name:
            near_named = [method for method in methods if method.get("name") == expected_name]
        if near_named:
            return sorted(
                near_named,
                key=lambda method: (
                    range_distance(
                        line_value(method, "startLine", "start_line"),
                        line_value(method, "endLine", "end_line"),
                        target_start,
                        target_end,
                    ),
                    *method_sort_key(method),
                ),
            )[0], "line_nearest_name"

    if expected_canonical:
        for method in methods:
            if canonical_method_signature(method.get("signature")) == expected_canonical:
                return method, "signature_exact"
    if expected_name:
        same_name = [method for method in methods if method.get("name") == expected_name]
        if len(same_name) == 1:
            return same_name[0], "name_exact"
        same_arity = [method for method in same_name if signature_arity(method.get("signature")) == expected_arity]
        if same_arity:
            return same_arity[0], "name_arity"
    return None, "missing_method_match"


def method_name_to_entries(class_info: dict[str, Any] | None) -> dict[str, list[dict[str, Any]]]:
    methods_by_name: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for method in (class_info or {}).get("methods") or []:
        methods_by_name[str(method.get("name") or "")].append(method)
    return methods_by_name


def safe_set(values: Iterable[str | None]) -> set[str]:
    return {compact_ws(value) for value in values if compact_ws(value)}


def normalize_literal(token: str) -> str:
    if token in {"null", "true", "false"}:
        return token
    if token in {"0", "1"}:
        return token
    if token == '""':
        return token
    if token == "-" or token == "+":  # handled by token stream
        return token
    if FLOAT_LITERAL_RE.match(token):
        return "FLOAT_LIT"
    if INT_LITERAL_RE.match(token):
        return "INT_LIT"
    if STRING_LITERAL_RE.match(token):
        return "STR_LIT"
    if CHAR_LITERAL_RE.match(token):
        return "CHAR_LIT"
    return token


def normalize_representation(text: str, role_context: dict[str, set[str]]) -> str:
    cleaned = compact_ws(strip_java_comments(text))
    if not cleaned:
        return ""
    raw_tokens = tokenize_javaish(cleaned)
    role_maps: dict[str, dict[str, str]] = {
        "TYPE": {},
        "FIELD": {},
        "PARAM": {},
        "LOCAL": {},
        "METHOD": {},
        "CONST": {},
    }
    role_counts = {key: 0 for key in role_maps}

    def map_role(role: str, name: str) -> str:
        mapping = role_maps[role]
        if name not in mapping:
            mapping[name] = f"{role}_{role_counts[role]}"
            role_counts[role] += 1
        return mapping[name]

    normalized_tokens: list[str] = []
    for index, token in enumerate(raw_tokens):
        previous = raw_tokens[index - 1] if index > 0 else ""
        next_token = raw_tokens[index + 1] if index + 1 < len(raw_tokens) else ""
        if token in JAVA_KEYWORDS:
            normalized_tokens.append(token)
            continue
        if token == "-" and next_token == "1":
            normalized_tokens.append(token)
            continue
        literal = normalize_literal(token)
        if literal != token or token in BOUNDARY_LITERAL_TOKENS:
            normalized_tokens.append(literal)
            continue
        if not IDENTIFIER_RE.match(token):
            normalized_tokens.append(token)
            continue
        if next_token == "(":
            if token in PRESERVED_API_LEAF_NAMES:
                normalized_tokens.append(token)
            else:
                normalized_tokens.append(map_role("METHOD", token))
            continue
        if token in role_context["const_names"] or token.isupper():
            normalized_tokens.append(map_role("CONST", token))
            continue
        if token in role_context["field_names"] and previous == ".":
            normalized_tokens.append(map_role("FIELD", token))
            continue
        if token in role_context["param_names"]:
            normalized_tokens.append(map_role("PARAM", token))
            continue
        if token in role_context["field_names"]:
            normalized_tokens.append(map_role("FIELD", token))
            continue
        if token in role_context["local_names"]:
            normalized_tokens.append(map_role("LOCAL", token))
            continue
        if token in role_context["type_names"] or token[:1].isupper():
            normalized_tokens.append(map_role("TYPE", token))
            continue
        if previous == "." and next_token != "(":
            normalized_tokens.append(map_role("LOCAL", token))
            continue
        normalized_tokens.append(map_role("LOCAL", token))
    return render_tokens(normalized_tokens)


def build_role_context(unit: dict[str, Any], class_infos: list[dict[str, Any]], method_infos: list[dict[str, Any]]) -> dict[str, set[str]]:
    class_names = safe_set(info.get("className") for info in class_infos)
    type_names = set(class_names)
    field_names: set[str] = set()
    const_names: set[str] = set()
    method_names: set[str] = set()
    param_names: set[str] = set()
    local_names: set[str] = set()

    for class_info in class_infos:
        for field in class_info.get("fields") or []:
            name = compact_ws(field.get("name"))
            if not name:
                continue
            field_names.add(name)
            type_name = compact_ws(field.get("type"))
            if type_name:
                type_names.add(type_name.split(".")[-1])
            if field.get("isConstant"):
                const_names.add(name)
        for method in class_info.get("methods") or []:
            name = compact_ws(method.get("name"))
            if name:
                method_names.add(name)
            return_type = compact_ws(method.get("returnType"))
            if return_type and return_type != "constructor":
                type_names.add(return_type.split(".")[-1])

    for method_info in method_infos:
        param_names.update(safe_set(method_info.get("parameterNames") or []))
        local_names.update(safe_set(method_info.get("localVariableNames") or []))
        method_names.update(safe_set(method_info.get("directMethodCalls") or []))

    method_names.update(leaf_api_name(api_name) for api_name in unit.get("changed_api_calls") or [])
    type_names.update(token for token in unit.get("changed_symbols") or [] if compact_ws(token)[:1].isupper())
    return {
        "type_names": type_names,
        "field_names": field_names,
        "const_names": const_names,
        "method_names": method_names,
        "param_names": param_names,
        "local_names": local_names,
    }


def classify_method_role(method_info: dict[str, Any] | None, unit: dict[str, Any]) -> str:
    if not method_info:
        return "other"
    if method_info.get("returnType") == "constructor":
        return "constructor"
    method_name = str(method_info.get("name") or "")
    lowered = method_name.lower()
    return_type = compact_ws(method_info.get("returnType"))
    if lowered.startswith("set"):
        return "set"
    if lowered.startswith("get"):
        return "get"
    if lowered.startswith(("is", "has", "can", "should")) or return_type in {"boolean", "Boolean"}:
        return "predicate"
    if lowered.startswith(("find", "load", "fetch", "query")):
        return "query"
    if lowered.startswith(("notify", "on", "handle")):
        return "callback"
    if lowered.startswith(("format", "normalize", "sanitize")):
        return "normalizer"
    if unit.get("parent_control_context") == "class_scope":
        return "utility"
    return "other"


def classify_class_role(class_info: dict[str, Any] | None) -> str:
    if not class_info:
        return "plain_class"
    class_name = str(class_info.get("className") or "")
    lowered = class_name.lower()
    implemented = " ".join(class_info.get("implementedInterfaces") or []).lower()
    if "repository" in lowered or "dao" in lowered or "repository" in implemented:
        return "repository_like"
    if "service" in lowered:
        return "service_like"
    if "provider" in lowered:
        return "utility_like"
    if "listener" in lowered:
        return "listener_like"
    if "handler" in lowered or "interceptor" in lowered:
        return "handler_like"
    if lowered.endswith(("util", "utils", "helper")):
        return "utility_like"
    if class_info.get("fields"):
        return "entity_like"
    return "plain_class"


def classify_primary_change_kind(unit: dict[str, Any], normalized_before: str, normalized_after: str) -> str:
    change_kind = str(unit.get("change_kind") or "")
    change_subkind = str(unit.get("change_subkind") or "")
    combined = f"{normalized_before} {normalized_after} {change_subkind}".lower()
    if "if (" in normalized_after and "if (" not in normalized_before:
        return "guard_insert"
    if "if (" in normalized_after and "if (" in normalized_before:
        return "guard_refactor"
    if "guard" in change_subkind or "null_check" in change_subkind:
        return "guard_refactor" if "refactor" in change_subkind or "clause_refactor" in change_subkind else "guard_insert"
    if change_kind == "insert_required_api_call":
        return "api_call_insert"
    if change_kind == "replace_method_argument":
        return "argument_rewrite"
    if change_kind in {"change_return_expression", "insert_early_return"} or "return_inserted" in change_subkind:
        return "return_rewrite"
    if change_kind == "change_supporting_definition":
        return "definition_change"
    if "comparison" in change_kind or "predicate" in change_kind:
        return "predicate_change"
    if "=" in combined:
        return "assignment_rewrite"
    return "other"


def classify_predicate_kind(texts: Iterable[str]) -> str:
    combined = " ".join(compact_ws(text) for text in texts if compact_ws(text))
    lowered = combined.lower()
    if not lowered:
        return "none"
    if "null" in lowered:
        return "null_check"
    if "instanceof" in lowered:
        return "type_check"
    if any(token in lowered for token in ["isempty", "empty"]):
        return "emptiness_check"
    if any(token in lowered for token in ["<", ">", "<=", ">=", "length", "size"]) and re.search(r"\b-?[\d]+\b", lowered):
        return "boundary_check"
    if any(token in lowered for token in ["equals", "==", "!="]):
        return "equality_check"
    if any(token in lowered for token in ["&&", "||"]):
        return "compound_predicate"
    if "if" in lowered:
        return "boolean_guard"
    return "none"


def classify_operation_role(unit: dict[str, Any], normalized_before: str, normalized_after: str) -> str:
    primary = str(unit.get("primary_change_kind") or "")
    combined = f"{normalized_before} {normalized_after}"
    if primary.startswith("guard_") or "if (" in combined:
        return "guard"
    if "return" in combined:
        return "return"
    if "throw" in combined:
        return "throw"
    if "tolowercase" in combined.lower() or "touppercase" in combined.lower():
        return "normalization"
    if any(leaf_api_name(api_name).lower().startswith(("find", "load", "fetch", "query")) for api_name in unit.get("changed_api_calls") or []):
        return "lookup"
    if str(unit.get("change_kind") or "") == "change_supporting_definition":
        return "definition_change"
    if "=" in combined:
        return "assignment"
    if unit.get("changed_api_calls"):
        return "api_call"
    return "other"


def classify_semantic_role(unit: dict[str, Any], predicate_kind: str, operation_role: str) -> str:
    combined = f"{unit.get('change_subkind')} {' '.join(unit.get('changed_api_calls') or [])}".lower()
    if operation_role == "assignment" and predicate_kind != "none":
        return "guarded_assignment"
    if operation_role == "normalization" or any(token in combined for token in ["tolowercase", "touppercase", "normalize"]):
        return "normalization"
    if predicate_kind != "none" and operation_role == "guard":
        return "predicate_refine"
    if operation_role == "lookup":
        return "api_lookup"
    if any(token in combined for token in ["fail_fast", "return null", "throw"]) or operation_role in {"return", "throw"}:
        return "fail_fast"
    if str(unit.get("change_kind") or "") == "change_supporting_definition":
        return "definition_adjustment"
    if operation_role == "return":
        return "return_path_change"
    if any(token in combined for token in ["copy", "phase", "status"]):
        return "state_sync"
    return "other"


def classify_compile_risk(unit: dict[str, Any], method_before: dict[str, Any] | None, method_after: dict[str, Any] | None) -> str:
    if str(unit.get("change_kind") or "") == "change_supporting_definition":
        return "high"
    if unit.get("parent_control_context") == "class_scope":
        return "high"
    combined = " ".join(
        compact_ws(text)
        for text in [unit.get("buggy_node_code"), unit.get("fixed_node_code")]
        if compact_ws(text)
    ).lower()
    if "instanceof" in combined or "(" in combined and ")" in combined and "type" in combined:
        return "high"
    if unit_span(unit) >= 20:
        return "medium"
    if any(token in combined for token in ["return", "if (", "="]):
        return "low"
    if method_before or method_after:
        return "medium"
    return "high"


def classify_injectability(unit: dict[str, Any], compile_risk_hint: str, is_pattern_lossy: bool) -> str:
    if is_pattern_lossy and compile_risk_hint == "high":
        return "do_not_inject"
    if compile_risk_hint == "high":
        return "low"
    if is_pattern_lossy:
        return "low"
    if unit.get("unit_kind") == "compound" and unit_span(unit) >= 12:
        return "medium"
    return "high"


def important_api_tokens(unit: dict[str, Any]) -> set[str]:
    return {
        leaf_api_name(api_name)
        for api_name in unit.get("changed_api_calls") or []
        if leaf_api_name(api_name) in PRESERVED_API_LEAF_NAMES
    }


def boundary_literals_in_text(text: str) -> set[str]:
    literals: set[str] = set()
    if "null" in text:
        literals.add("null")
    if re.search(r"\btrue\b", text):
        literals.add("true")
    if re.search(r"\bfalse\b", text):
        literals.add("false")
    if re.search(r'""', text):
        literals.add('""')
    if re.search(r"\b0\b", text):
        literals.add("0")
    if re.search(r"\b1\b", text):
        literals.add("1")
    if re.search(r"\b-1\b", text):
        literals.add("-1")
    return literals


def append_review(
    review_events: list[dict[str, Any]],
    unit: dict[str, Any],
    reason: str,
    message: str,
    metadata: dict[str, Any] | None = None,
) -> None:
    review_events.append(
        make_enriched_review_event(
            {
                "unit_id": unit.get("unit_id"),
                "instance_id": unit.get("source_instance_id"),
                "dataset": unit.get("dataset"),
                "project_id": unit.get("project_id"),
                "file_path": unit.get("file_path"),
                "reason": reason,
                "message": message,
                "metadata": metadata or {},
            }
        )
    )


def choose_context_entries(
    names: list[str],
    entry_lookup: dict[str, list[dict[str, Any]]],
    source_text: str,
    max_items: int,
    ambiguity_flags: list[str],
) -> tuple[list[str], list[dict[str, Any]]]:
    snippets: list[str] = []
    refs: list[dict[str, Any]] = []
    seen_snippets: set[str] = set()
    consumed = 0
    for name in names:
        if consumed >= max_items:
            break
        entries = list(entry_lookup.get(name) or [])
        if not entries:
            continue
        if len(entries) > 1:
            ambiguity_flags.append(name)
        for entry in entries:
            snippet = source_slice(source_text, entry.get("startLine"), entry.get("endLine")) or compact_ws(entry.get("declaration"))
            if not snippet or snippet in seen_snippets:
                continue
            seen_snippets.add(snippet)
            snippets.append(snippet)
            refs.append(
                {
                    "side": "merged_context",
                    "ref_type": entry.get("ref_type"),
                    "class_name": entry.get("class_name"),
                    "method_signature": entry.get("signature"),
                    "field_name": entry.get("name"),
                    "start_line": entry.get("startLine"),
                    "end_line": entry.get("endLine"),
                }
            )
            consumed += 1
            if consumed >= max_items:
                break
    return snippets, refs


def build_context_indexes(class_info: dict[str, Any] | None) -> tuple[dict[str, list[dict[str, Any]]], dict[str, list[dict[str, Any]]]]:
    field_lookup: dict[str, list[dict[str, Any]]] = defaultdict(list)
    method_lookup: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for field in (class_info or {}).get("fields") or []:
        entry = dict(field)
        entry["ref_type"] = "field" if not field.get("isConstant") else "constant"
        entry["class_name"] = class_info.get("className") if class_info else None
        field_lookup[str(field.get("name") or "")].append(entry)
    for method in (class_info or {}).get("methods") or []:
        entry = dict(method)
        entry["ref_type"] = "method"
        entry["class_name"] = class_info.get("className") if class_info else None
        method_lookup[str(method.get("name") or "")].append(entry)
    return field_lookup, method_lookup


def infer_field_names(unit: dict[str, Any], focus_methods: list[dict[str, Any]], field_lookup: dict[str, list[dict[str, Any]]]) -> list[str]:
    identifiers = safe_set(unit.get("changed_symbols") or [])
    identifiers.update(token for token in tokenize_javaish(strip_java_comments(f"{unit.get('buggy_node_code') or ''} {unit.get('fixed_node_code') or ''}")) if IDENTIFIER_RE.match(token or ""))
    for method in focus_methods:
        identifiers.update(safe_set(method.get("directFieldRefs") or []))
    ordered: list[str] = []
    for name in field_lookup:
        if name in identifiers and name not in ordered:
            ordered.append(name)
    return ordered


def infer_constant_names(unit: dict[str, Any], focus_methods: list[dict[str, Any]], field_lookup: dict[str, list[dict[str, Any]]]) -> list[str]:
    identifiers = safe_set(unit.get("changed_symbols") or [])
    identifiers.update(token for token in tokenize_javaish(strip_java_comments(f"{unit.get('buggy_node_code') or ''} {unit.get('fixed_node_code') or ''}")) if IDENTIFIER_RE.match(token or ""))
    for method in focus_methods:
        identifiers.update(safe_set(method.get("directConstantRefs") or []))
    ordered: list[str] = []
    for name, entries in field_lookup.items():
        if name not in identifiers:
            continue
        if any(entry.get("ref_type") == "constant" for entry in entries):
            ordered.append(name)
    return ordered


def infer_helper_names(
    unit: dict[str, Any],
    focus_methods: list[dict[str, Any]],
    method_lookup: dict[str, list[dict[str, Any]]],
    focus_method_signature: str | None,
) -> list[str]:
    names = safe_set(unit.get("changed_symbols") or [])
    names.update(leaf_api_name(api_name) for api_name in unit.get("changed_api_calls") or [])
    names.update(token for token in tokenize_javaish(strip_java_comments(f"{unit.get('buggy_node_code') or ''} {unit.get('fixed_node_code') or ''}")) if IDENTIFIER_RE.match(token or ""))
    for method in focus_methods:
        names.update(safe_set(method.get("directMethodCalls") or []))
    focus_name = signature_name(focus_method_signature)
    ordered: list[str] = []
    for method_name in method_lookup:
        if method_name == focus_name:
            continue
        if method_name in names and method_name not in ordered:
            ordered.append(method_name)
    return ordered


def build_lossy_assessment(
    unit: dict[str, Any],
    normalized_before: str,
    normalized_after: str,
    config: dict[str, Any],
) -> tuple[list[str], float]:
    raw_before = compact_ws(strip_java_comments(unit.get("buggy_node_code") or ""))
    raw_after = compact_ws(strip_java_comments(unit.get("fixed_node_code") or ""))
    raw_before_tokens = tokenize_javaish(raw_before)
    raw_after_tokens = tokenize_javaish(raw_after)
    normalized_before_tokens = tokenize_javaish(normalized_before)
    normalized_after_tokens = tokenize_javaish(normalized_after)
    raw_delta = token_delta(raw_before_tokens, raw_after_tokens)
    normalized_delta = token_delta(normalized_before_tokens, normalized_after_tokens)
    score = round(normalized_delta / max(raw_delta, 1), 4)
    reasons: list[str] = []

    if raw_delta > 0 and normalized_delta == 0:
        reasons.append("normalized_diff_erased")
    threshold = float(config["enriched_unit_stage"]["lossy_delta_threshold"])
    if raw_delta > 0 and score < threshold:
        reasons.append("normalized_delta_below_threshold")
    important_apis = important_api_tokens(unit)
    normalized_joined = f"{normalized_before} {normalized_after}"
    for api_token in sorted(important_apis):
        if api_token and api_token not in normalized_joined:
            reasons.append(f"important_api_lost:{api_token}")
    raw_literals = boundary_literals_in_text(f"{raw_before} {raw_after}")
    normalized_literals = boundary_literals_in_text(normalized_joined)
    for literal in sorted(raw_literals - normalized_literals):
        reasons.append(f"boundary_literal_lost:{literal}")
    if unit.get("unit_kind") == "compound" and unit_span(unit) >= int(config["enriched_unit_stage"]["large_compound_line_threshold"]) and normalized_delta <= 4:
        reasons.append("large_compound_template_collapse")
    return unique_list(reasons), score


def enrich_unit(
    unit: dict[str, Any],
    config: dict[str, Any],
    before_source: str,
    after_source: str,
    before_index: dict[str, Any] | None,
    after_index: dict[str, Any] | None,
    review_events: list[dict[str, Any]],
) -> dict[str, Any]:
    stage_config = config["enriched_unit_stage"]
    quality_flags: list[str] = []
    context_refs: list[dict[str, Any]] = []

    before_target_range = unit_side_range(unit, "before")
    after_target_range = unit_side_range(unit, "after")
    before_class, before_class_match = pick_matching_class(before_index, unit.get("focus_class_name"), before_target_range)
    after_class, after_class_match = pick_matching_class(after_index, unit.get("focus_class_name"), after_target_range)
    before_method, before_method_match = pick_matching_method(before_class, unit.get("focus_method_signature"), before_target_range)
    after_method, after_method_match = pick_matching_method(after_class, unit.get("focus_method_signature"), after_target_range)

    focus_method_before = source_slice(
        before_source,
        (before_method or {}).get("startLine"),
        (before_method or {}).get("endLine"),
    )
    focus_method_after = source_slice(
        after_source,
        (after_method or {}).get("startLine"),
        (after_method or {}).get("endLine"),
    )
    if not focus_method_before and str(unit.get("ast_node_type_before") or "") in {"MethodDeclaration", "ConstructorDeclaration"}:
        focus_method_before = compact_ws(unit.get("buggy_node_code"))
    if not focus_method_after and str(unit.get("ast_node_type_after") or "") in {"MethodDeclaration", "ConstructorDeclaration"}:
        focus_method_after = compact_ws(unit.get("fixed_node_code"))

    if not focus_method_before:
        quality_flags.append("focus_method_before_missing")
        append_review(review_events, unit, "focus_method_before_missing", "Unable to recover before-side focus method.")
    if not focus_method_after:
        quality_flags.append("focus_method_after_missing")
        append_review(review_events, unit, "focus_method_after_missing", "Unable to recover after-side focus method.")

    expected_signature = canonical_method_signature(unit.get("focus_method_signature"))
    before_selected_signature = canonical_method_signature((before_method or {}).get("signature"))
    after_selected_signature = canonical_method_signature((after_method or {}).get("signature"))
    if expected_signature and before_selected_signature and before_selected_signature != expected_signature:
        quality_flags.append("focus_method_before_signature_diverged")
        append_review(
            review_events,
            unit,
            "focus_method_before_signature_diverged",
            f"Selected before-side method `{(before_method or {}).get('signature')}` via `{before_method_match}` instead of expected `{unit.get('focus_method_signature')}`.",
        )
    if expected_signature and after_selected_signature and after_selected_signature != expected_signature:
        quality_flags.append("focus_method_after_signature_diverged")
        append_review(
            review_events,
            unit,
            "focus_method_after_signature_diverged",
            f"Selected after-side method `{(after_method or {}).get('signature')}` via `{after_method_match}` instead of expected `{unit.get('focus_method_signature')}`.",
        )

    before_location = (unit.get("node_location") or {}).get("before") or {}
    after_location = (unit.get("node_location") or {}).get("after") or {}
    local_before_window = source_window(
        before_source,
        before_location.get("start_line"),
        before_location.get("end_line"),
        int(stage_config["local_context_window_lines"]),
    )
    local_after_window = source_window(
        after_source,
        after_location.get("start_line"),
        after_location.get("end_line"),
        int(stage_config["local_context_window_lines"]),
    )
    if not local_before_window:
        quality_flags.append("local_before_window_missing")
    if not local_after_window:
        quality_flags.append("local_after_window_missing")

    merged_class = after_class or before_class
    merged_source = after_source or before_source
    field_lookup, method_lookup = build_context_indexes(merged_class)
    focus_methods = [item for item in [before_method, after_method] if item]
    field_names = infer_field_names(unit, focus_methods, field_lookup)
    constant_names = infer_constant_names(unit, focus_methods, field_lookup)
    helper_names = infer_helper_names(unit, focus_methods, method_lookup, unit.get("focus_method_signature"))
    helper_ambiguities: list[str] = []

    referenced_field_declarations, field_refs = choose_context_entries(
        field_names,
        field_lookup,
        merged_source,
        int(stage_config["max_referenced_fields"]),
        [],
    )
    related_constants, constant_refs = choose_context_entries(
        constant_names,
        field_lookup,
        merged_source,
        int(stage_config["max_related_constants"]),
        [],
    )
    referenced_helper_methods, helper_refs = choose_context_entries(
        helper_names,
        method_lookup,
        merged_source,
        int(stage_config["max_referenced_helpers"]),
        helper_ambiguities,
    )
    if helper_ambiguities:
        quality_flags.append("helper_overload_ambiguous")
        append_review(
            review_events,
            unit,
            "helper_overload_ambiguous",
            "Multiple helper overloads matched the same helper name.",
            {"helper_names": unique_list(helper_ambiguities)},
        )

    context_refs.extend(field_refs)
    context_refs.extend(constant_refs)
    context_refs.extend(helper_refs)
    if before_method:
        context_refs.append(
            {
                "side": "before",
                "ref_type": "focus_method",
                "class_name": before_class.get("className") if before_class else unit.get("focus_class_name"),
                "method_signature": before_method.get("signature"),
                "field_name": None,
                "start_line": before_method.get("startLine"),
                "end_line": before_method.get("endLine"),
            }
        )
    if after_method:
        context_refs.append(
            {
                "side": "after",
                "ref_type": "focus_method",
                "class_name": after_class.get("className") if after_class else unit.get("focus_class_name"),
                "method_signature": after_method.get("signature"),
                "field_name": None,
                "start_line": after_method.get("startLine"),
                "end_line": after_method.get("endLine"),
            }
        )

    raw_before = compact_ws(unit.get("buggy_node_code"))
    raw_after = compact_ws(unit.get("fixed_node_code"))

    if not merged_class:
        quality_flags.append("class_context_missing")
        append_review(review_events, unit, "class_context_missing", "Unable to recover class-level context for this unit.")

    focus_method_missing_both = not focus_method_before and not focus_method_after
    if focus_method_missing_both:
        quality_flags.append("focus_method_both_missing")

    enrichment_status = "filtered" if focus_method_missing_both else "ok"

    return make_enriched_unit(
        {
            "unit_id": unit["unit_id"],
            "source_instance_id": unit.get("source_instance_id"),
            "dataset": unit.get("dataset"),
            "project_id": unit.get("project_id"),
            "file_path": unit.get("file_path"),
            "focus_class_name": unit.get("focus_class_name"),
            "focus_method_signature": unit.get("focus_method_signature"),
            "unit_kind": unit.get("unit_kind"),
            "component_atomic_unit_ids": unit.get("component_atomic_unit_ids") or [],
            "merge_strategy": unit.get("merge_strategy"),
            "merge_confidence": unit.get("merge_confidence"),
            "merge_reason": unit.get("merge_reason"),
            "merge_review_required": unit.get("merge_review_required", False),
            "enrichment_status": enrichment_status,
            "focus_method_before": focus_method_before,
            "focus_method_after": focus_method_after,
            "focus_method_before_start_line": (before_method or {}).get("startLine"),
            "focus_method_before_end_line": (before_method or {}).get("endLine"),
            "focus_method_after_start_line": (after_method or {}).get("startLine"),
            "focus_method_after_end_line": (after_method or {}).get("endLine"),
            "local_before_window": local_before_window,
            "local_after_window": local_after_window,
            "referenced_field_declarations": referenced_field_declarations,
            "referenced_helper_methods": referenced_helper_methods,
            "related_constants": related_constants,
            "representation": {
                "raw": {"before": raw_before, "after": raw_after},
            },
            "representation_quality_flags": quality_flags,
        }
    )


def build_enriched_units(config_path: str | None = None, limit: int | None = None, instance_id: str | None = None, unit_id: str | None = None) -> dict[str, Any]:
    started = time.perf_counter()
    config = load_config(config_path)
    paths = config["_output_paths"]
    units, selected_instance_ids = select_input_units(config, limit, instance_id, unit_id)
    bug_instance_map = load_bug_instance_map(config)

    grouped_units: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for unit in units:
        grouped_units[(str(unit.get("source_instance_id") or ""), str(unit.get("file_path") or ""))].append(unit)

    enriched_units: list[dict[str, Any]] = []
    review_events: list[dict[str, Any]] = []
    java_cache_dir = config["_output_root"] / "cache" / "java_sources"
    ensure_dir(java_cache_dir)
    progress = ProgressBar("6.3 enriched units", len(grouped_units))

    for index, ((source_instance_id, _file_path), group) in enumerate(grouped_units.items(), start=1):
        instance = bug_instance_map.get(source_instance_id)
        before_source = ""
        after_source = ""
        before_index = None
        after_index = None
        if instance:
            source_path, target_path = extract_unit_paths(group[0])
            try:
                repo_dir = ensure_repo_cache(str(instance.get("source_repo_url") or ""), config["_repo_cache_root"])
                ensure_commit_available(repo_dir, str(instance["buggy_commit"]))
                ensure_commit_available(repo_dir, str(instance["fixed_commit"]))
                before_source = read_git_file(repo_dir, str(instance["buggy_commit"]), source_path or target_path)
                after_source = read_git_file(repo_dir, str(instance["fixed_commit"]), target_path or source_path)
            except Exception as exc:
                for unit in group:
                    append_review(review_events, unit, "source_recovery_failed", str(exc))
        else:
            for unit in group:
                append_review(review_events, unit, "missing_bug_instance", "Unable to locate bug_instance metadata for unit.")

        if before_source or after_source:
            try:
                index_response = build_source_index_response(before_source, after_source, java_cache_dir)
                before_index = index_response.get("beforeIndex") or {}
                after_index = index_response.get("afterIndex") or {}
                for error in index_response.get("errors") or []:
                    for unit in group:
                        append_review(review_events, unit, "source_index_warning", str(error))
            except Exception as exc:
                for unit in group:
                    append_review(review_events, unit, "source_index_failed", str(exc))

        for unit in group:
            enriched_units.append(enrich_unit(unit, config, before_source, after_source, before_index, after_index, review_events))
        progress.update(current=index, detail=f"enriched={len(enriched_units)} review={len(review_events)}")

    progress.close(detail=f"done enriched={len(enriched_units)}")

    enriched_units.sort(key=lambda item: (str(item.get("source_instance_id") or ""), str(item.get("file_path") or ""), line_anchor(item), str(item.get("unit_id") or "")))
    review_events.sort(key=lambda item: (str(item.get("reason") or ""), str(item.get("instance_id") or ""), str(item.get("unit_id") or "")))

    write_jsonl(paths["enriched_units"], enriched_units)
    write_jsonl(paths["enriched_review"], review_events)

    manifest = {
        "generated_at": now_iso(),
        "stage": "6.3_enriched_units",
        "timing": {
            "elapsed_seconds": round(time.perf_counter() - started, 3),
        },
        "agent_usage": {
            "total": empty_token_usage(),
        },
        "config_path": rel_to_code(config["_config_path"]),
        "input_ast_bug_units": rel_to_code(paths["ast_bug_units"]),
        "input_bug_instances": rel_to_code(paths["bug_instances"]),
        "repo_cache_root": rel_to_code(config["_repo_cache_root"]),
        "run_scope": {"instance_id": instance_id, "unit_id": unit_id, "limit": limit},
        "outputs": {
            "enriched_units": rel_to_code(paths["enriched_units"]),
            "enriched_review": rel_to_code(paths["enriched_review"]),
        },
        "counts": {
            "selected_instance_count": len(selected_instance_ids),
            "input_unit_count": len(units),
            "enriched_unit_count": len(enriched_units),
            "review_event_count": len(review_events),
            "ok_count": sum(1 for item in enriched_units if item.get("enrichment_status") == "ok"),
            "filtered_count": sum(1 for item in enriched_units if item.get("enrichment_status") == "filtered"),
            "partial_count": sum(1 for item in enriched_units if item.get("enrichment_status") == "partial"),
            "missing_focus_method_before_count": sum(1 for item in review_events if item.get("reason") == "focus_method_before_missing"),
            "missing_focus_method_after_count": sum(1 for item in review_events if item.get("reason") == "focus_method_after_missing"),
            "class_context_partial_count": sum(1 for item in review_events if item.get("reason") == "class_context_missing"),
            "helper_overload_ambiguous_count": sum(1 for item in review_events if item.get("reason") == "helper_overload_ambiguous"),
            "large_compound_count": sum(1 for item in enriched_units if unit_span(item) >= int(config["enriched_unit_stage"]["large_compound_line_threshold"])),
        },
        "review_reason_counts": dict(sorted(Counter(str(item.get("reason") or "") for item in review_events).items())),
    }
    write_json(paths["enriched_manifest"], manifest)
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description="Build section 6.3 enriched units from 6.2 ast_bug_units.")
    parser.add_argument("--config", dest="config_path", default=None)
    parser.add_argument("--limit", dest="limit", type=int, default=None)
    parser.add_argument("--instance-id", dest="instance_id", default=None)
    parser.add_argument("--unit-id", dest="unit_id", default=None)
    args = parser.parse_args()
    manifest = build_enriched_units(args.config_path, args.limit, args.instance_id, args.unit_id)
    print(f"selected_instance_count={manifest['counts']['selected_instance_count']}")
    print(f"input_unit_count={manifest['counts']['input_unit_count']}")
    print(f"enriched_unit_count={manifest['counts']['enriched_unit_count']}")
    print(f"review_event_count={manifest['counts']['review_event_count']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

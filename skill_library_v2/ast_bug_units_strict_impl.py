from __future__ import annotations

import argparse
import difflib
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from common import (
    ProgressBar,
    add_token_usage,
    append_jsonl,
    ensure_commit_available,
    ensure_repo_cache,
    ensure_dir,
    empty_token_usage,
    load_config,
    now_iso,
    read_git_file,
    read_jsonl,
    read_jsonl_if_exists,
    rel_to_code,
    resolve_path,
    stable_id,
    write_json,
    write_jsonl,
)
from instance_partition_agent import partition_instance_atomic_units
from java_ast_primary import run_primary_ast_extraction
from schemas import make_ast_bug_unit, make_ast_partition_candidate, make_ast_review_event
from unidiff import PatchSet


COMMENT_ONLY_RE = re.compile(r"^\s*(//|/\*|\*|\*/|@param|@return|@throws)")
API_CALL_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_\.]*)\s*\(")
IDENTIFIER_RE = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]*\b")
ASSIGNMENT_RE = re.compile(r"([A-Za-z_][A-Za-z0-9_\.]*)\s*=\s*(.+?);", re.DOTALL)
METHOD_CALL_RE = re.compile(r"([A-Za-z_][A-Za-z0-9_\.]*)\s*\((.*)\)", re.DOTALL)
RETURN_RE = re.compile(r"\breturn\b\s*(.*?);", re.DOTALL)
THROW_RE = re.compile(r"\bthrow\b\s+(.+?);", re.DOTALL)
IF_CONDITION_RE = re.compile(r"\bif\s*\((.+)\)", re.DOTALL)
LITERAL_RE = re.compile(r"\".*?\"|'.*?'|\b\d+\b|\btrue\b|\bfalse\b|\bnull\b")
HUNK_HEADER_RE = re.compile(r"^@@\s*-(\d+)(?:,(\d+))?\s+\+(\d+)(?:,(\d+))?\s*@@(.*)$")
METHOD_DECLARATION_RE = re.compile(
    r"^(?:(?:public|protected|private|static|final|synchronized|abstract|native|default|strictfp)\s+)*"
    r"(?:<[^>]+>\s+)?"
    r"[\w<>\[\], ?]+\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(([^)]*)\)\s*\{?",
    re.DOTALL,
)
FIELD_DECLARATION_RE = re.compile(
    r"^(?:(?:public|protected|private|static|final|transient|volatile)\s+)+[\w<>\[\], ?]+\s+[A-Za-z_][A-Za-z0-9_]*\s*(?:=.*)?;?$",
    re.DOTALL,
)

SUPPORT_DEFINITION_NODE_TYPES = {
    "MethodDeclaration",
    "ConstructorDeclaration",
    "FieldDeclaration",
}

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


@dataclass
class ChangeBlock:
    file_path: str
    source_path: str
    target_path: str
    hunk_index: int
    hunk_header: str
    block_index: int
    before_start: int | None
    before_end: int | None
    after_start: int | None
    after_end: int | None
    before_line_numbers: list[int]
    after_line_numbers: list[int]
    before_lines: list[str]
    after_lines: list[str]


@dataclass
class SourceRecoveryHandle:
    mode: str
    repo_dir: Path | None = None
    buggy_root: Path | None = None
    fixed_root: Path | None = None
    defects4j_svn_command: list[str] | None = None
    defects4j_svn_url: str | None = None


@dataclass
class Defects4jProjectHandle:
    vcs: str
    repo_name: str
    repo_dir: Path
    repo_suffix: str = ""
    svn_url: str | None = None


def normalize_patch_path(path_value: str | None) -> str:
    if not path_value:
        return ""
    normalized = path_value.strip()
    if normalized.startswith("a/") or normalized.startswith("b/"):
        normalized = normalized[2:]
    return normalized.replace("\\", "/")


def is_java_prod_file(path_value: str) -> bool:
    normalized = path_value.replace("\\", "/")
    return normalized.endswith(".java") and "/src/test/" not in normalized and not normalized.startswith("src/test/")


def parse_patch_blocks(diff_text: str) -> list[ChangeBlock]:
    blocks: list[ChangeBlock] = []
    patch = PatchSet(diff_text)
    for file_patch in patch:
        source_path = normalize_patch_path(file_patch.source_file)
        target_path = normalize_patch_path(file_patch.target_file)
        file_path = target_path or source_path
        if not file_path or not is_java_prod_file(file_path):
            continue
        for hunk_index, hunk in enumerate(file_patch, start=1):
            current_before_line_numbers: list[int] = []
            current_after_line_numbers: list[int] = []
            current_before: list[str] = []
            current_after: list[str] = []
            before_start = before_end = None
            after_start = after_end = None
            block_index = 0
            hunk_header = str(getattr(hunk, "section_header", "") or "")
            for line in hunk:
                if line.is_context:
                    if current_before or current_after:
                        block_index += 1
                        blocks.append(
                            ChangeBlock(
                                file_path=file_path,
                                source_path=source_path or file_path,
                                target_path=target_path or file_path,
                                hunk_index=hunk_index,
                                hunk_header=hunk_header,
                                block_index=block_index,
                                before_start=before_start,
                                before_end=before_end,
                                after_start=after_start,
                                after_end=after_end,
                                before_line_numbers=current_before_line_numbers[:],
                                after_line_numbers=current_after_line_numbers[:],
                                before_lines=current_before[:],
                                after_lines=current_after[:],
                            )
                        )
                        current_before_line_numbers = []
                        current_after_line_numbers = []
                        current_before = []
                        current_after = []
                        before_start = before_end = None
                        after_start = after_end = None
                    continue
                if line.is_removed:
                    if before_start is None:
                        before_start = line.source_line_no
                    before_end = line.source_line_no
                    if line.source_line_no is not None:
                        current_before_line_numbers.append(int(line.source_line_no))
                    current_before.append(line.value.rstrip("\n"))
                elif line.is_added:
                    if after_start is None:
                        after_start = line.target_line_no
                    after_end = line.target_line_no
                    if line.target_line_no is not None:
                        current_after_line_numbers.append(int(line.target_line_no))
                    current_after.append(line.value.rstrip("\n"))
            if current_before or current_after:
                block_index += 1
                blocks.append(
                    ChangeBlock(
                        file_path=file_path,
                        source_path=source_path or file_path,
                        target_path=target_path or file_path,
                        hunk_index=hunk_index,
                        hunk_header=hunk_header,
                        block_index=block_index,
                        before_start=before_start,
                        before_end=before_end,
                        after_start=after_start,
                        after_end=after_end,
                        before_line_numbers=current_before_line_numbers[:],
                        after_line_numbers=current_after_line_numbers[:],
                        before_lines=current_before[:],
                        after_lines=current_after[:],
                    )
                )
    return blocks


def flush_lenient_change_block(
    blocks: list[ChangeBlock],
    *,
    file_path: str,
    source_path: str,
    target_path: str,
    hunk_index: int,
    hunk_header: str,
    block_index: int,
    before_start: int | None,
    before_end: int | None,
    after_start: int | None,
    after_end: int | None,
    before_line_numbers: list[int],
    after_line_numbers: list[int],
    before_lines: list[str],
    after_lines: list[str],
) -> None:
    if not before_lines and not after_lines:
        return
    blocks.append(
        ChangeBlock(
            file_path=file_path,
            source_path=source_path or file_path,
            target_path=target_path or file_path,
            hunk_index=hunk_index,
            hunk_header=hunk_header,
            block_index=block_index,
            before_start=before_start,
            before_end=before_end,
            after_start=after_start,
            after_end=after_end,
            before_line_numbers=before_line_numbers[:],
            after_line_numbers=after_line_numbers[:],
            before_lines=before_lines[:],
            after_lines=after_lines[:],
        )
    )


def parse_patch_blocks_lenient_single_file(diff_text: str) -> list[ChangeBlock]:
    blocks: list[ChangeBlock] = []
    raw_lines = diff_text.splitlines()
    current_source_path = ""
    current_target_path = ""
    current_file_path = ""
    discovered_files: set[str] = set()

    hunk_index = 0
    hunk_header = ""
    before_cursor = 0
    after_cursor = 0
    block_index = 0
    before_start = before_end = None
    after_start = after_end = None
    before_line_numbers: list[int] = []
    after_line_numbers: list[int] = []
    before_lines: list[str] = []
    after_lines: list[str] = []
    in_hunk = False
    current_file_enabled = False

    def flush_current() -> None:
        nonlocal before_start, before_end, after_start, after_end
        nonlocal before_line_numbers, after_line_numbers, before_lines, after_lines, block_index
        if not current_file_enabled:
            before_start = before_end = None
            after_start = after_end = None
            before_line_numbers = []
            after_line_numbers = []
            before_lines = []
            after_lines = []
            return
        block_index += 1
        flush_lenient_change_block(
            blocks,
            file_path=current_file_path,
            source_path=current_source_path,
            target_path=current_target_path,
            hunk_index=hunk_index,
            hunk_header=hunk_header,
            block_index=block_index,
            before_start=before_start,
            before_end=before_end,
            after_start=after_start,
            after_end=after_end,
            before_line_numbers=before_line_numbers,
            after_line_numbers=after_line_numbers,
            before_lines=before_lines,
            after_lines=after_lines,
        )
        before_start = before_end = None
        after_start = after_end = None
        before_line_numbers = []
        after_line_numbers = []
        before_lines = []
        after_lines = []

    for raw_line in raw_lines:
        line = raw_line.rstrip("\n")
        if line.startswith("diff --git "):
            if in_hunk:
                flush_current()
                in_hunk = False
            parts = line.split()
            if len(parts) >= 4:
                current_source_path = normalize_patch_path(parts[2])
                current_target_path = normalize_patch_path(parts[3])
                current_file_path = current_target_path or current_source_path
                if current_file_path:
                    discovered_files.add(current_file_path)
            continue
        if line.startswith("--- "):
            candidate = normalize_patch_path(line[4:].strip())
            current_source_path = candidate or current_source_path
            current_file_path = current_target_path or current_source_path or current_file_path
            continue
        if line.startswith("+++ "):
            candidate = normalize_patch_path(line[4:].strip())
            current_target_path = candidate or current_target_path
            current_file_path = current_target_path or current_source_path or current_file_path
            if current_file_path:
                discovered_files.add(current_file_path)
            continue

        hunk_match = HUNK_HEADER_RE.match(line)
        if hunk_match:
            if in_hunk:
                flush_current()
            hunk_index += 1
            hunk_header = compact_ws(hunk_match.group(5) or "")
            before_cursor = int(hunk_match.group(1))
            after_cursor = int(hunk_match.group(3))
            block_index = 0
            before_start = before_end = None
            after_start = after_end = None
            before_line_numbers = []
            after_line_numbers = []
            before_lines = []
            after_lines = []
            current_file_path = current_target_path or current_source_path or current_file_path
            current_file_enabled = bool(current_file_path) and is_java_prod_file(current_file_path)
            in_hunk = True
            continue

        if not in_hunk:
            continue
        if line.startswith("\\ No newline at end of file"):
            continue

        prefix = line[:1]
        content = line[1:] if prefix in {" ", "+", "-"} else line
        if prefix not in {" ", "+", "-"}:
            prefix = " "

        if prefix == " ":
            flush_current()
            before_cursor += 1
            after_cursor += 1
            continue

        if not current_file_enabled:
            if prefix == "-":
                before_cursor += 1
            elif prefix == "+":
                after_cursor += 1
            continue

        if prefix == "-":
            if before_start is None:
                before_start = before_cursor
            before_end = before_cursor
            before_line_numbers.append(before_cursor)
            before_lines.append(content)
            before_cursor += 1
            continue

        if prefix == "+":
            if after_start is None:
                after_start = after_cursor
            after_end = after_cursor
            after_line_numbers.append(after_cursor)
            after_lines.append(content)
            after_cursor += 1

    if in_hunk:
        flush_current()

    java_files = {path for path in discovered_files if is_java_prod_file(path)}
    if len(java_files) > 1:
        raise ValueError("lenient patch repair only supports single-file Java diffs")
    return blocks


def parse_patch_blocks_with_repair(diff_text: str) -> tuple[list[ChangeBlock], str | None]:
    try:
        return parse_patch_blocks(diff_text), None
    except Exception as original_exc:
        repaired_blocks = parse_patch_blocks_lenient_single_file(diff_text)
        if repaired_blocks:
            return repaired_blocks, str(original_exc)
        raise


def is_comment_only_block(before_lines: list[str], after_lines: list[str]) -> bool:
    effective = [line for line in before_lines + after_lines if line.strip()]
    return bool(effective) and all(COMMENT_ONLY_RE.match(line) for line in effective)


def strip_comment_lines(lines: list[str]) -> list[str]:
    return [line for line in lines if line.strip() and not COMMENT_ONLY_RE.match(line)]


def is_formatting_only_change(before_lines: list[str], after_lines: list[str]) -> bool:
    before_text = re.sub(r"\s+", "", "".join(before_lines))
    after_text = re.sub(r"\s+", "", "".join(after_lines))
    return bool(before_text or after_text) and before_text == after_text


def semantic_line_token(text: str) -> str | None:
    stripped = text.strip()
    if not stripped or COMMENT_ONLY_RE.match(stripped):
        return None
    return re.sub(r"\s+", "", stripped)


def semantic_anchor_lines(block: ChangeBlock) -> tuple[list[int], list[int]]:
    before_entries = [
        (index, semantic_line_token(line))
        for index, line in enumerate(block.before_lines)
    ]
    after_entries = [
        (index, semantic_line_token(line))
        for index, line in enumerate(block.after_lines)
    ]
    before_semantic = [(index, token) for index, token in before_entries if token]
    after_semantic = [(index, token) for index, token in after_entries if token]
    if not before_semantic and not after_semantic:
        return [], []

    matcher = difflib.SequenceMatcher(
        a=[token for _, token in before_semantic],
        b=[token for _, token in after_semantic],
        autojunk=False,
    )
    matched_before_indexes: set[int] = set()
    matched_after_indexes: set[int] = set()
    for match in matcher.get_matching_blocks():
        for offset in range(match.size):
            matched_before_indexes.add(before_semantic[match.a + offset][0])
            matched_after_indexes.add(after_semantic[match.b + offset][0])

    before_anchor_lines = [
        int(block.before_line_numbers[index])
        for index, _ in before_semantic
        if index not in matched_before_indexes and index < len(block.before_line_numbers)
    ]
    after_anchor_lines = [
        int(block.after_line_numbers[index])
        for index, _ in after_semantic
        if index not in matched_after_indexes and index < len(block.after_line_numbers)
    ]
    return before_anchor_lines, after_anchor_lines


def compact_ws(text: str | None) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def infer_ast_node_type_from_text(text: str) -> str:
    compacted = compact_ws(text)
    if not compacted:
        return "Empty"
    if METHOD_DECLARATION_RE.match(compacted):
        return "MethodDeclaration"
    if FIELD_DECLARATION_RE.match(compacted):
        return "FieldDeclaration"
    if compacted.startswith("if ") or compacted.startswith("if("):
        return "IfStmt"
    if compacted.startswith("return"):
        return "ReturnStmt"
    if compacted.startswith("throw"):
        return "ThrowStmt"
    if "=" in compacted and "==" not in compacted:
        return "AssignExpr"
    if METHOD_CALL_RE.search(compacted):
        return "MethodCallExpr"
    return "Statement"


def normalize_parameter_signature(params_text: str) -> str:
    compact_params = compact_ws(params_text)
    if not compact_params:
        return ""
    normalized: list[str] = []
    for raw_param in compact_params.split(","):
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


def extract_declared_method_signature(text: str | None) -> str | None:
    compacted = compact_ws(text)
    if not compacted:
        return None
    match = METHOD_DECLARATION_RE.match(compacted)
    if not match:
        return None
    method_name = match.group(1)
    parameter_signature = normalize_parameter_signature(match.group(2))
    return f"{method_name}({parameter_signature})"


def is_support_definition_node_type(node_type: str | None) -> bool:
    return str(node_type or "") in SUPPORT_DEFINITION_NODE_TYPES


def infer_supporting_definition_kind(
    before_text: str,
    after_text: str,
    before_node_type: str | None,
    after_node_type: str | None,
) -> tuple[str, str] | None:
    node_type = str(after_node_type or before_node_type or "")
    if not is_support_definition_node_type(node_type):
        return None
    before_compact = compact_ws(before_text)
    after_compact = compact_ws(after_text)
    if node_type == "MethodDeclaration":
        if not before_compact and after_compact:
            return "change_supporting_definition", "helper_method_added"
        if before_compact and not after_compact:
            return "change_supporting_definition", "helper_method_removed"
        return "change_supporting_definition", "helper_method_changed"
    if node_type == "ConstructorDeclaration":
        if not before_compact and after_compact:
            return "change_supporting_definition", "constructor_added"
        if before_compact and not after_compact:
            return "change_supporting_definition", "constructor_removed"
        return "change_supporting_definition", "constructor_changed"
    if node_type == "FieldDeclaration":
        if not before_compact and after_compact:
            return "change_supporting_definition", "field_added"
        if before_compact and not after_compact:
            return "change_supporting_definition", "field_removed"
        return "change_supporting_definition", "field_changed"
    return None


def extract_identifiers(text: str) -> set[str]:
    tokens = set()
    for token in IDENTIFIER_RE.findall(text or ""):
        if token in JAVA_KEYWORDS:
            continue
        tokens.add(token)
    return tokens


def extract_api_calls(text: str) -> list[str]:
    result: list[str] = []
    for token in API_CALL_RE.findall(text or ""):
        leaf = token.split(".")[-1]
        if leaf in JAVA_KEYWORDS:
            continue
        if token not in result:
            result.append(token)
    return result


def changed_symbols(before_text: str, after_text: str) -> list[str]:
    before_tokens = extract_identifiers(before_text)
    after_tokens = extract_identifiers(after_text)
    return sorted((before_tokens ^ after_tokens) or (before_tokens | after_tokens))[:24]


def normalize_condition(text: str) -> str:
    match = IF_CONDITION_RE.search(text)
    return compact_ws(match.group(1) if match else "")


def extract_operators(text: str) -> list[str]:
    operators = []
    for operator in ("==", "!=", ">=", "<=", ">", "<"):
        if operator in text:
            operators.append(operator)
    return operators


def extract_literals(text: str) -> list[str]:
    return sorted(set(LITERAL_RE.findall(text or "")))


def normalize_call_signature(text: str) -> tuple[str, str] | None:
    match = METHOD_CALL_RE.search(compact_ws(text))
    if not match:
        return None
    return match.group(1), compact_ws(match.group(2))


def infer_change_kind(
    before_text: str,
    after_text: str,
    before_node_type: str | None = None,
    after_node_type: str | None = None,
) -> tuple[str, str]:
    support_kind = infer_supporting_definition_kind(before_text, after_text, before_node_type, after_node_type)
    if support_kind:
        return support_kind
    before_compact = compact_ws(before_text)
    after_compact = compact_ws(after_text)
    before_call = normalize_call_signature(before_compact)
    after_call = normalize_call_signature(after_compact)
    before_return = RETURN_RE.search(before_compact)
    after_return = RETURN_RE.search(after_compact)
    before_throw = THROW_RE.search(before_compact)
    after_throw = THROW_RE.search(after_compact)
    before_condition = normalize_condition(before_compact)
    after_condition = normalize_condition(after_compact)

    if not before_compact and after_compact:
        if after_condition:
            if "return" in after_compact:
                return "insert_guard", "guard_with_return"
            if "throw" in after_compact:
                return "insert_guard", "guard_with_throw"
            return "insert_guard", "guard_only"
        if after_return:
            return "insert_early_return", "return_inserted"
        if after_throw:
            return "change_exception_path", "throw_inserted"
        if after_call:
            return "insert_required_api_call", after_call[0]
    if before_compact and not after_compact:
        if before_condition:
            return "remove_guard", "guard_removed"
        if before_call:
            return "remove_required_api_call", before_call[0]
    if before_condition and after_condition and before_condition != after_condition:
        if extract_operators(before_condition) != extract_operators(after_condition):
            return "change_comparison_operator", "operator_adjusted"
        if extract_literals(before_condition) != extract_literals(after_condition):
            return "change_comparison_literal", "literal_adjusted"
    if before_call and after_call and before_call[0] == after_call[0] and before_call[1] != after_call[1]:
        return "replace_method_argument", before_call[0]
    before_assignment = ASSIGNMENT_RE.search(before_compact)
    after_assignment = ASSIGNMENT_RE.search(after_compact)
    if before_assignment and after_assignment and before_assignment.group(1) == after_assignment.group(1):
        if compact_ws(before_assignment.group(2)) != compact_ws(after_assignment.group(2)):
            return "change_assignment_value", before_assignment.group(1)
    if before_return and after_return and compact_ws(before_return.group(1)) != compact_ws(after_return.group(1)):
        return "change_return_expression", "return_expression_adjusted"
    if (before_throw or after_throw) and before_compact != after_compact:
        return "change_exception_path", "throw_expression_adjusted"
    if before_call != after_call:
        if after_call:
            return "insert_required_api_call", after_call[0]
        if before_call:
            return "remove_required_api_call", before_call[0]
    return "change_logic", "line_level_semantic_change"


def min_or_none(values: list[int | None]) -> int | None:
    filtered = [value for value in values if value is not None]
    return min(filtered) if filtered else None


def max_or_none(values: list[int | None]) -> int | None:
    filtered = [value for value in values if value is not None]
    return max(filtered) if filtered else None


def write_temp_source(cache_dir: Path, prefix: str, source_text: str) -> Path:
    ensure_dir(cache_dir)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", suffix=".java", delete=False, dir=str(cache_dir)) as handle:
        handle.write(source_text)
        return Path(handle.name)


def block_request_payload(block: ChangeBlock) -> dict[str, Any]:
    return {
        "blockId": f"h{block.hunk_index}b{block.block_index}",
        "beforeStart": block.before_start,
        "beforeEnd": block.before_end,
        "afterStart": block.after_start,
        "afterEnd": block.after_end,
    }


NODE_TYPE_PRIORITY = {
    "MethodDeclaration": 120,
    "ConstructorDeclaration": 118,
    "FieldDeclaration": 116,
    "ReturnStmt": 100,
    "ThrowStmt": 95,
    "AssignExpr": 90,
    "VariableDeclarationExpr": 88,
    "MethodCallExpr": 86,
    "ExpressionStmt": 84,
    "IfStmt": 80,
    "Statement": 70,
}


def node_signature(node: dict[str, Any]) -> tuple[Any, ...]:
    return (
        str(node.get("nodeType") or ""),
        int(node.get("startLine") or 0),
        int(node.get("endLine") or 0),
        compact_ws(node.get("code")),
    )


def node_span(node: dict[str, Any]) -> int:
    start_line = int(node.get("startLine") or 0)
    end_line = int(node.get("endLine") or start_line or 0)
    return max(end_line - start_line, 0)


def node_priority(node: dict[str, Any]) -> int:
    raw_priority = node.get("priority")
    if isinstance(raw_priority, int):
        return raw_priority
    return NODE_TYPE_PRIORITY.get(str(node.get("nodeType") or ""), 0)


def node_covers_line(node: dict[str, Any], line_number: int) -> bool:
    start_line = int(node.get("startLine") or 0)
    end_line = int(node.get("endLine") or start_line or 0)
    return start_line <= line_number <= end_line


def dedupe_primary_nodes(nodes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[tuple[Any, ...]] = set()
    unique_nodes: list[dict[str, Any]] = []
    for node in sorted(
        nodes,
        key=lambda item: (
            node_span(item),
            -node_priority(item),
            int(item.get("startLine") or 0),
                len(compact_ws(item.get("code"))),
        ),
    ):
        signature = node_signature(node)
        if signature in seen:
            continue
        seen.add(signature)
        unique_nodes.append(node)
    return unique_nodes


def select_primary_nodes(nodes: list[dict[str, Any]], anchor_lines: list[int]) -> list[dict[str, Any]]:
    normalized_nodes = dedupe_primary_nodes(list(nodes or []))
    if not normalized_nodes:
        return []
    if not anchor_lines:
        return []

    selected_signatures: set[tuple[Any, ...]] = set()
    selected_nodes: list[dict[str, Any]] = []
    for anchor_line in sorted({int(line) for line in anchor_lines if line is not None}):
        candidates = [node for node in normalized_nodes if node_covers_line(node, anchor_line)]
        if not candidates:
            continue
        chosen = min(
            candidates,
            key=lambda item: (
                node_span(item),
                -node_priority(item),
                abs(int(item.get("startLine") or anchor_line) - anchor_line),
                len(compact_ws(item.get("code"))),
            ),
        )
        signature = node_signature(chosen)
        if signature in selected_signatures:
            continue
        selected_signatures.add(signature)
        selected_nodes.append(chosen)
    if selected_nodes:
        return sorted(
            selected_nodes,
            key=lambda item: (
                int(item.get("startLine") or 0),
                node_span(item),
                -node_priority(item),
            ),
        )
    return []


def select_support_nodes(nodes: list[dict[str, Any]], anchor_lines: list[int]) -> list[dict[str, Any]]:
    normalized_nodes = dedupe_primary_nodes(list(nodes or []))
    if not normalized_nodes:
        return []
    if not anchor_lines:
        return normalized_nodes
    selected: list[dict[str, Any]] = []
    seen: set[tuple[Any, ...]] = set()
    for node in normalized_nodes:
        if any(node_covers_line(node, line) for line in anchor_lines):
            signature = node_signature(node)
            if signature not in seen:
                seen.add(signature)
                selected.append(node)
    return selected or normalized_nodes


def node_anchor_from_payload(node: dict[str, Any] | None) -> int:
    return int((node or {}).get("startLine") or 0)


def pair_sort_key(pair: dict[str, Any]) -> tuple[int, int]:
    before_node = pair.get("before") or {}
    after_node = pair.get("after") or {}
    first_anchor = min(
        int(before_node.get("startLine") or after_node.get("startLine") or 0),
        int(after_node.get("startLine") or before_node.get("startLine") or 0),
    )
    end_anchor = max(
        int(before_node.get("endLine") or before_node.get("startLine") or 0),
        int(after_node.get("endLine") or after_node.get("startLine") or 0),
    )
    return first_anchor, end_anchor


def code_similarity(first_text: str, second_text: str) -> int:
    first = compact_ws(first_text)
    second = compact_ws(second_text)
    if not first and not second:
        return 100
    if not first or not second:
        return 0
    return int(difflib.SequenceMatcher(a=first, b=second, autojunk=False).ratio() * 100)


def support_node_identity(node: dict[str, Any]) -> tuple[str, str]:
    node_type = str(node.get("nodeType") or "")
    focus_method_signature = str(node.get("focusMethodSignature") or "")
    if node_type in {"MethodDeclaration", "ConstructorDeclaration"} and focus_method_signature not in {"", "<class_scope>", "<unknown_method>"}:
        return node_type, focus_method_signature
    return node_type, compact_ws(node.get("code"))[:160]


def match_score(first_node: dict[str, Any], second_node: dict[str, Any], support_mode: bool) -> int:
    first_type = str(first_node.get("nodeType") or "")
    second_type = str(second_node.get("nodeType") or "")
    score = 0
    if first_type == second_type:
        score += 40
    if support_mode and support_node_identity(first_node) == support_node_identity(second_node):
        score += 60
    if not support_mode and str(first_node.get("parentControlContext") or "") == str(second_node.get("parentControlContext") or ""):
        score += 12
    if str(first_node.get("focusMethodSignature") or "") == str(second_node.get("focusMethodSignature") or ""):
        score += 10
    shared_api_calls = set(extract_api_calls(first_node.get("code"))) & set(extract_api_calls(second_node.get("code")))
    if shared_api_calls:
        score += min(len(shared_api_calls) * 8, 16)
    score += code_similarity(first_node.get("code"), second_node.get("code"))
    score -= min(abs(node_anchor_from_payload(first_node) - node_anchor_from_payload(second_node)), 24)
    return score


def greedy_pair_nodes(
    before_nodes: list[dict[str, Any]],
    after_nodes: list[dict[str, Any]],
    *,
    support_mode: bool,
    min_score: int,
) -> tuple[list[dict[str, Any]], bool]:
    if not before_nodes and not after_nodes:
        return [], False
    ordered_before = sorted(before_nodes, key=lambda item: (node_anchor_from_payload(item), node_span(item), -node_priority(item)))
    ordered_after = sorted(after_nodes, key=lambda item: (node_anchor_from_payload(item), node_span(item), -node_priority(item)))
    used_after: set[int] = set()
    matched_pairs: list[dict[str, Any]] = []
    matched_any = False
    for before_node in ordered_before:
        best_index = None
        best_score = -10_000
        for after_index, after_node in enumerate(ordered_after):
            if after_index in used_after:
                continue
            score = match_score(before_node, after_node, support_mode)
            if score > best_score:
                best_score = score
                best_index = after_index
        if best_index is not None and best_score >= min_score:
            used_after.add(best_index)
            matched_pairs.append({"before": before_node, "after": ordered_after[best_index]})
            matched_any = True
        else:
            matched_pairs.append({"before": before_node, "after": None})
    for after_index, after_node in enumerate(ordered_after):
        if after_index in used_after:
            continue
        matched_pairs.append({"before": None, "after": after_node})
    return sorted(matched_pairs, key=pair_sort_key), matched_any


def node_within(container_node: dict[str, Any], inner_node: dict[str, Any]) -> bool:
    container_start = int(container_node.get("startLine") or 0)
    container_end = int(container_node.get("endLine") or container_start or 0)
    inner_start = int(inner_node.get("startLine") or 0)
    inner_end = int(inner_node.get("endLine") or inner_start or 0)
    return container_start <= inner_start and inner_end <= container_end


def suppress_regular_nodes_for_support_pairs(
    regular_before_nodes: list[dict[str, Any]],
    regular_after_nodes: list[dict[str, Any]],
    support_pairs: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    suppressed_before: set[tuple[Any, ...]] = set()
    suppressed_after: set[tuple[Any, ...]] = set()
    for pair in support_pairs:
        for side, regular_nodes, suppressed in (
            ("before", regular_before_nodes, suppressed_before),
            ("after", regular_after_nodes, suppressed_after),
        ):
            support_node = pair.get(side)
            if not support_node:
                continue
            support_focus_method = str(support_node.get("focusMethodSignature") or "")
            support_node_type = str(support_node.get("nodeType") or "")
            for regular_node in regular_nodes:
                regular_focus_method = str(regular_node.get("focusMethodSignature") or "")
                same_scope = (
                    support_node_type == "FieldDeclaration"
                    or (
                        support_focus_method not in {"", "<class_scope>", "<unknown_method>"}
                        and regular_focus_method == support_focus_method
                    )
                )
                if same_scope and node_within(support_node, regular_node):
                    suppressed.add(node_signature(regular_node))
    return (
        [node for node in regular_before_nodes if node_signature(node) not in suppressed_before],
        [node for node in regular_after_nodes if node_signature(node) not in suppressed_after],
    )


def block_covers_support_definition(block: ChangeBlock, support_node: dict[str, Any], side: str) -> bool:
    if side == "before":
        block_start = block.before_start
        block_end = block.before_end
    else:
        block_start = block.after_start
        block_end = block.after_end
    node_start = int(support_node.get("startLine") or 0)
    node_end = int(support_node.get("endLine") or node_start or 0)
    if block_start is None or block_end is None:
        return False
    return abs(int(block_start) - node_start) <= 1 and abs(int(block_end) - node_end) <= 1


def keep_support_pair(
    block: ChangeBlock,
    support_pair: dict[str, Any],
    regular_before_nodes: list[dict[str, Any]],
    regular_after_nodes: list[dict[str, Any]],
) -> bool:
    before_support = support_pair.get("before")
    after_support = support_pair.get("after")
    node_type = str((after_support or before_support or {}).get("nodeType") or "")
    if node_type not in {"MethodDeclaration", "ConstructorDeclaration"}:
        return True
    if before_support is None and after_support is not None:
        return block_covers_support_definition(block, after_support, "after")
    if after_support is None and before_support is not None:
        return block_covers_support_definition(block, before_support, "before")
    if before_support is None or after_support is None:
        return True

    focus_method_signature = str((after_support or before_support or {}).get("focusMethodSignature") or "")
    has_internal_before = any(
        str(node.get("focusMethodSignature") or "") == focus_method_signature and node_within(before_support, node)
        for node in regular_before_nodes
    )
    has_internal_after = any(
        str(node.get("focusMethodSignature") or "") == focus_method_signature and node_within(after_support, node)
        for node in regular_after_nodes
    )
    return not (has_internal_before and has_internal_after)


def pair_primary_nodes(block: ChangeBlock, block_result: dict[str, Any]) -> tuple[list[dict[str, Any]], str | None]:
    before_anchor_lines, after_anchor_lines = semantic_anchor_lines(block)
    raw_before_nodes = list(block_result.get("beforeNodes") or [])
    raw_after_nodes = list(block_result.get("afterNodes") or [])
    raw_before_support_nodes = list(block_result.get("beforeSupportNodes") or [])
    raw_after_support_nodes = list(block_result.get("afterSupportNodes") or [])

    before_nodes = select_primary_nodes(raw_before_nodes, before_anchor_lines)
    after_nodes = select_primary_nodes(raw_after_nodes, after_anchor_lines)
    before_support_nodes = select_support_nodes(raw_before_support_nodes, before_anchor_lines)
    after_support_nodes = select_support_nodes(raw_after_support_nodes, after_anchor_lines)

    if before_anchor_lines and not before_nodes:
        before_nodes = dedupe_primary_nodes(raw_before_nodes)[:1]
    if after_anchor_lines and not after_nodes:
        after_nodes = dedupe_primary_nodes(raw_after_nodes)[:1]

    support_pairs, _ = greedy_pair_nodes(
        before_support_nodes,
        after_support_nodes,
        support_mode=True,
        min_score=72,
    )
    support_pairs = [
        pair for pair in support_pairs
        if keep_support_pair(block, pair, before_nodes, after_nodes)
    ]
    before_nodes, after_nodes = suppress_regular_nodes_for_support_pairs(before_nodes, after_nodes, support_pairs)
    regular_pairs, matched_any = greedy_pair_nodes(
        before_nodes,
        after_nodes,
        support_mode=False,
        min_score=52,
    )

    if not support_pairs and not regular_pairs:
        return [], "no_primary_nodes"
    if before_nodes and after_nodes and len(before_nodes) > 1 and len(after_nodes) > 1 and not matched_any and not support_pairs:
        return [], "primary_node_pairing_ambiguous"

    pairs = support_pairs + regular_pairs
    unique_pairs: list[dict[str, Any]] = []
    seen_pair_signatures: set[tuple[Any, ...]] = set()
    for pair in sorted(pairs, key=pair_sort_key):
        signature = (
            node_signature(pair.get("before") or {}),
            node_signature(pair.get("after") or {}),
        )
        if signature in seen_pair_signatures:
            continue
        seen_pair_signatures.add(signature)
        unique_pairs.append(pair)
    return unique_pairs, None


def to_line_range(start_line: int | None, end_line: int | None) -> dict[str, int | None]:
    return {"start_line": start_line, "end_line": end_line}


def class_name_from_path(file_path: str) -> str:
    normalized = file_path.replace("\\", "/")
    leaf = normalized.rsplit("/", 1)[-1]
    return leaf[:-5] if leaf.endswith(".java") else leaf


def block_context_hint(block_result: dict[str, Any]) -> dict[str, Any]:
    for key in ("afterNodes", "beforeNodes", "afterSupportNodes", "beforeSupportNodes"):
        for node in block_result.get(key) or []:
            focus_method_signature = node.get("focusMethodSignature")
            focus_class_name = node.get("focusClassName")
            parent_control_context = node.get("parentControlContext")
            if focus_method_signature or focus_class_name or parent_control_context:
                return {
                    "focusMethodSignature": focus_method_signature,
                    "focusClassName": focus_class_name,
                    "parentControlContext": parent_control_context,
                }
    return {}


def method_hint_from_hunk(block: ChangeBlock) -> str:
    header = compact_ws(block.hunk_header)
    return header if header else "<unknown_method>"


def is_header_only_code(text: str | None) -> bool:
    meaningful_lines: list[str] = []
    for raw_line in (text or "").splitlines():
        line = compact_ws(raw_line)
        if not line:
            continue
        if COMMENT_ONLY_RE.match(line):
            continue
        meaningful_lines.append(line)
    return bool(meaningful_lines) and all(
        line.startswith("import ") or line.startswith("package ")
        for line in meaningful_lines
    )


def has_usable_focus_method_signature(unit: dict[str, Any]) -> bool:
    signature = compact_ws(unit.get("focus_method_signature"))
    node_type = str(unit.get("ast_node_type_after") or unit.get("ast_node_type_before") or "")
    if signature in {"", "<unknown_method>"}:
        return False
    if signature.startswith("package ") or signature.startswith("import "):
        return False
    if "(" in signature and ")" in signature:
        return True
    if signature == "<class_scope>" and node_type in SUPPORT_DEFINITION_NODE_TYPES:
        return True
    return False


def classify_low_quality_atomic_unit(unit: dict[str, Any]) -> tuple[str | None, str | None]:
    code_text = "\n".join(
        part
        for part in (
            str(unit.get("buggy_node_code") or ""),
            str(unit.get("fixed_node_code") or ""),
        )
        if compact_ws(part)
    )
    if is_header_only_code(code_text):
        return (
            "header_only_atomic_unit_filtered",
            f"Filtered atomic unit {unit.get('unit_id')} because it only changes package/import header lines.",
        )
    if not has_usable_focus_method_signature(unit):
        return (
            "invalid_focus_signature_atomic_unit_filtered",
            f"Filtered atomic unit {unit.get('unit_id')} because its focus_method_signature is not usable for downstream grouping.",
        )
    return None, None


def build_unit_from_pair(
    instance: dict[str, Any],
    block: ChangeBlock,
    before_node: dict[str, Any] | None,
    after_node: dict[str, Any] | None,
    extraction_mode: str,
    source_recovery_mode: str,
    allow_patch_text_fallback: bool = False,
    merge_fields: dict[str, Any] | None = None,
) -> dict[str, Any]:
    before_node_type = (before_node or {}).get("nodeType") or infer_ast_node_type_from_text((before_node or {}).get("code"))
    after_node_type = (after_node or {}).get("nodeType") or infer_ast_node_type_from_text((after_node or {}).get("code"))
    buggy_node_code = (
        compact_ws(before_node.get("code"))
        if before_node
        else ("\n".join(block.before_lines).strip() if allow_patch_text_fallback else "")
    )
    fixed_node_code = (
        compact_ws(after_node.get("code"))
        if after_node
        else ("\n".join(block.after_lines).strip() if allow_patch_text_fallback else "")
    )
    change_kind, change_subkind = infer_change_kind(
        buggy_node_code,
        fixed_node_code,
        before_node_type,
        after_node_type,
    )
    declared_method_signature = extract_declared_method_signature(fixed_node_code) or extract_declared_method_signature(buggy_node_code)
    focus_method_signature = (
        (after_node or {}).get("focusMethodSignature")
        or (before_node or {}).get("focusMethodSignature")
        or declared_method_signature
        or method_hint_from_hunk(block)
    )
    focus_class_name = (
        (after_node or {}).get("focusClassName")
        or (before_node or {}).get("focusClassName")
        or class_name_from_path(block.file_path)
    )
    parent_control_context = (
        (after_node or {}).get("parentControlContext")
        or (before_node or {}).get("parentControlContext")
        or "method_body"
    )
    if is_support_definition_node_type(after_node_type or before_node_type):
        parent_control_context = "class_scope"
    before_start_line = (before_node or {}).get("startLine") if before_node else block.before_start
    before_end_line = (before_node or {}).get("endLine") if before_node else block.before_end
    after_start_line = (after_node or {}).get("startLine") if after_node else block.after_start
    after_end_line = (after_node or {}).get("endLine") if after_node else block.after_end
    unit_id = stable_id(
        "ast_atomic_unit" if not merge_fields else "ast_compound_unit",
        instance.get("instance_id"),
        block.file_path,
        block.hunk_index,
        block.block_index,
        (before_node or {}).get("nodeType") or infer_ast_node_type_from_text(buggy_node_code),
        (after_node or {}).get("nodeType") or infer_ast_node_type_from_text(fixed_node_code),
        before_start_line,
        before_end_line,
        after_start_line,
        after_end_line,
        buggy_node_code,
        fixed_node_code,
        extraction_mode,
        merge_fields.get("merge_strategy") if merge_fields else None,
    )
    payload = {
        "unit_id": unit_id,
        "unit_kind": merge_fields.get("unit_kind", "atomic") if merge_fields else "atomic",
        "source_instance_id": instance.get("instance_id"),
        "dataset": instance.get("dataset"),
        "project_id": instance.get("project_id"),
        "file_path": block.file_path,
        "focus_method_signature": focus_method_signature,
        "focus_class_name": focus_class_name,
        "change_kind": merge_fields.get("change_kind", change_kind) if merge_fields else change_kind,
        "change_subkind": merge_fields.get("change_subkind", change_subkind) if merge_fields else change_subkind,
        "buggy_node_code": buggy_node_code,
        "fixed_node_code": fixed_node_code,
        "ast_node_type_before": before_node_type or infer_ast_node_type_from_text(buggy_node_code),
        "ast_node_type_after": after_node_type or infer_ast_node_type_from_text(fixed_node_code),
        "node_location": {
            "before": to_line_range(before_start_line, before_end_line),
            "after": to_line_range(after_start_line, after_end_line),
        },
        "parent_control_context": parent_control_context,
        "changed_symbols": changed_symbols(buggy_node_code, fixed_node_code),
        "changed_api_calls": sorted(set(extract_api_calls(buggy_node_code) + extract_api_calls(fixed_node_code))),
        "extraction_mode": extraction_mode,
        "source_recovery_mode": source_recovery_mode,
        "hunk_ref": {
            "hunk_index": block.hunk_index,
            "block_index": block.block_index,
            "hunk_header": block.hunk_header,
            "source_path": block.source_path,
            "target_path": block.target_path,
        },
        "component_atomic_unit_ids": [],
        "merge_strategy": None,
        "merge_confidence": None,
        "merge_reason": None,
        "merge_review_required": False,
    }
    if merge_fields:
        payload.update(merge_fields)
    return make_ast_bug_unit(payload)


def normalize_local_source_path(path_value: str | None) -> str:
    if not path_value:
        return ""
    return path_value.replace("\\", "/").lstrip("/")


def read_local_source_file(root_dir: Path, file_path: str) -> str:
    normalized = normalize_local_source_path(file_path)
    if not normalized:
        raise RuntimeError("File path is empty after normalization.")
    candidate = (root_dir / Path(normalized)).resolve()
    root_resolved = root_dir.resolve()
    try:
        candidate.relative_to(root_resolved)
    except ValueError as exc:
        raise RuntimeError(f"Resolved path escapes recovery root: {normalized}") from exc
    if not candidate.exists():
        raise RuntimeError(f"File not found in local recovery root: {normalized}")
    return candidate.read_text(encoding="utf-8", errors="replace")


def resolve_defects4j_framework_dir(project_dir: Path) -> Path:
    for candidate in [project_dir, *project_dir.parents]:
        if (candidate / "core" / "Project").exists() and (candidate / "projects").exists():
            return candidate
    raise RuntimeError(f"Unable to resolve defects4j framework root from: {project_dir}")


def resolve_defects4j_svn_command(stage_config: dict[str, Any]) -> list[str]:
    configured = str(stage_config.get("defects4j_svn_path") or "").strip()
    candidates: list[Path] = []
    if configured:
        candidates.append(resolve_path(configured))

    for env_key in ("BUGFORGE_DEFECTS4J_SVN", "BUGFORGE_SVN", "SVN", "SVN_HOME"):
        env_value = str(os.environ.get(env_key) or "").strip()
        if not env_value:
            continue
        env_path = resolve_path(env_value)
        if env_path.is_dir():
            candidates.append(env_path / "svn.exe")
        else:
            candidates.append(env_path)

    candidates.extend(
        [
            Path(r"C:\Program Files\SlikSvn\bin\svn.exe"),
            Path(r"C:\Progra~1\SlikSvn\bin\svn.exe"),
            Path(r"C:\Program Files\TortoiseSVN\bin\svn.exe"),
            Path(r"C:\Program Files\Git\usr\bin\svn.exe"),
        ]
    )
    svn_executable = first_existing_path(candidates)
    if svn_executable is not None:
        return [str(svn_executable)]

    discovered = shutil.which("svn")
    if discovered:
        return [discovered]
    return []


def parse_defects4j_project_handle(project_dir: Path, project_id: str) -> Defects4jProjectHandle:
    framework_dir = resolve_defects4j_framework_dir(project_dir)
    module_path = framework_dir / "core" / "Project" / f"{project_id}.pm"
    if not module_path.exists():
        raise RuntimeError(f"Missing defects4j project module: {module_path}")
    module_text = module_path.read_text(encoding="utf-8", errors="replace")

    if "use Vcs::Svn;" in module_text:
        vcs = "svn"
    elif "use Vcs::Git;" in module_text:
        vcs = "git"
    else:
        raise RuntimeError(f"Unable to infer vcs type from defects4j project module: {module_path}")

    name_match = re.search(r'my \$name\s*=\s*"([^"]+)";', module_text)
    if not name_match:
        raise RuntimeError(f"Unable to parse repo name from defects4j project module: {module_path}")
    repo_name = name_match.group(1).strip()

    suffix_match = re.search(r'"\$REPO_DIR/\$name([^"]*)"', module_text)
    repo_suffix = (suffix_match.group(1) if suffix_match else "").strip()
    project_repos_root = framework_dir.parent / "project_repos"

    if vcs == "git":
        suffix = repo_suffix or ".git"
        repo_dir = (project_repos_root / f"{repo_name}{suffix}").resolve()
        if not repo_dir.exists():
            fallback_repo_dir = (project_repos_root / repo_name).resolve()
            if fallback_repo_dir.exists():
                repo_dir = fallback_repo_dir
        if not repo_dir.exists():
            raise RuntimeError(f"Missing defects4j git mirror for {project_id}: {repo_dir}")
        return Defects4jProjectHandle(vcs=vcs, repo_name=repo_name, repo_dir=repo_dir, repo_suffix=suffix)

    repo_dir = (project_repos_root / repo_name).resolve()
    if not repo_dir.exists():
        raise RuntimeError(f"Missing defects4j svn repository for {project_id}: {repo_dir}")
    svn_suffix = repo_suffix or "/trunk"
    svn_url = repo_dir.as_uri().rstrip("/") + svn_suffix
    return Defects4jProjectHandle(
        vcs=vcs,
        repo_name=repo_name,
        repo_dir=repo_dir,
        repo_suffix=svn_suffix,
        svn_url=svn_url,
    )


def read_defects4j_svn_file(command: list[str], svn_url: str, revision: str, file_path: str) -> str:
    normalized = normalize_local_source_path(file_path)
    if not normalized:
        raise RuntimeError("SVN source path is empty after normalization.")
    target_url = svn_url.rstrip("/") + "/" + normalized
    completed = subprocess.run(
        [*command, "cat", "-r", str(revision), target_url],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if completed.returncode != 0:
        stderr = completed.stderr.strip() or completed.stdout.strip()
        raise RuntimeError(f"Unable to read {normalized} at SVN revision {revision}: {stderr}")
    return completed.stdout


def defects4j_bug_token(instance: dict[str, Any]) -> str:
    raw_bug_id = str(instance.get("dataset_bug_id") or "").strip()
    if not raw_bug_id:
        raise RuntimeError("defects4j dataset_bug_id is missing.")
    match = re.search(r"\d+", raw_bug_id)
    if not match:
        raise RuntimeError(f"Unable to parse defects4j bug id from: {raw_bug_id}")
    return match.group(0)


def iter_defects4j_root_candidates(stage_config: dict[str, Any]) -> list[Path]:
    candidates: list[Path] = []
    seen: set[str] = set()
    raw_values = [
        stage_config.get("defects4j_root"),
        os.environ.get("BUGFORGE_DEFECTS4J_ROOT"),
        os.environ.get("DEFECTS4J_ROOT"),
        os.environ.get("DEFECTS4J_HOME"),
        "external/defects4j",
    ]
    for raw_value in raw_values:
        text = str(raw_value or "").strip()
        if not text:
            continue
        resolved = resolve_path(text)
        key = str(resolved).lower() if os.name == "nt" else str(resolved)
        if key in seen:
            continue
        seen.add(key)
        candidates.append(resolved)
    return candidates

def first_existing_path(candidates: list[Path]) -> Path | None:
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def _candidate_binary_paths(root: Path, base_name: str) -> list[Path]:
    names = [f"{base_name}.exe", base_name] if os.name == "nt" else [base_name, f"{base_name}.exe"]
    candidates: list[Path] = []
    for name in names:
        candidates.append(root / name)
        candidates.append(root / "bin" / name)
    return candidates


def _directory_has_java_home_layout(root: Path) -> bool:
    return any(path.exists() for path in _candidate_binary_paths(root, "java"))


def resolve_defects4j_perl_path(stage_config: dict[str, Any]) -> Path | None:
    configured = str(stage_config.get("defects4j_perl_path") or "").strip()
    candidates: list[Path] = []
    if configured:
        candidates.append(resolve_path(configured))

    for env_key in ("BUGFORGE_DEFECTS4J_PERL", "BUGFORGE_PERL", "PERL", "PERL_HOME"):
        env_value = str(os.environ.get(env_key) or "").strip()
        if not env_value:
            continue
        env_path = resolve_path(env_value)
        if env_path.is_dir():
            candidates.extend(_candidate_binary_paths(env_path, "perl"))
        else:
            candidates.append(env_path)

    candidates.extend(
        [
            Path(r"C:\Strawberry\perl\bin\perl.exe"),
            Path(r"C:\Perl64\bin\perl.exe"),
            Path(r"C:\Perl\bin\perl.exe"),
            Path(r"D:\Git\usr\bin\perl.exe"),
            Path(r"C:\Program Files\Git\usr\bin\perl.exe"),
            Path("/usr/bin/perl"),
            Path("/usr/local/bin/perl"),
        ]
    )
    perl_from_path = shutil.which("perl")
    if perl_from_path:
        candidates.insert(0, Path(perl_from_path))
    return first_existing_path(candidates)


def resolve_defects4j_unix_tool_paths(stage_config: dict[str, Any] | None = None) -> list[Path]:
    configured = str((stage_config or {}).get("defects4j_unix_tools_path") or "").strip()
    candidates: list[Path] = []
    if configured:
        for raw_item in configured.split(os.pathsep):
            item = raw_item.strip()
            if item:
                candidates.append(resolve_path(item))

    for env_key in ("BUGFORGE_DEFECTS4J_UNIX_TOOLS", "BUGFORGE_UNIX_TOOLS"):
        env_value = str(os.environ.get(env_key) or "").strip()
        if not env_value:
            continue
        for raw_item in env_value.split(os.pathsep):
            item = raw_item.strip()
            if item:
                candidates.append(resolve_path(item))

    candidates.extend(
        [
            Path(r"D:\Git\usr\bin"),
            Path(r"D:\Git\mingw64\bin"),
            Path(r"C:\Program Files\Git\usr\bin"),
            Path(r"C:\Program Files\Git\mingw64\bin"),
            Path(r"C:\Windows\System32"),
        ]
    )
    seen: set[str] = set()
    resolved: list[Path] = []
    for candidate in candidates:
        normalized = str(candidate).lower()
        if normalized in seen or not candidate.exists():
            continue
        seen.add(normalized)
        resolved.append(candidate)
    return resolved


def resolve_defects4j_java_home(stage_config: dict[str, Any]) -> Path | None:
    configured = str(stage_config.get("defects4j_java_home") or "").strip()
    candidates: list[Path] = []
    if configured:
        candidates.append(resolve_path(configured))

    for env_key in ("BUGFORGE_DEFECTS4J_JAVA_HOME", "BUGFORGE_JAVA11_HOME", "JAVA11_HOME", "JAVA_HOME"):
        env_value = str(os.environ.get(env_key) or "").strip()
        if env_value:
            candidates.append(resolve_path(env_value))

    base_dirs = [
        Path(r"C:\Program Files\Eclipse Adoptium"),
        Path(r"C:\Program Files\AdoptOpenJDK"),
        Path(r"C:\Program Files\Microsoft"),
        Path(r"C:\Program Files\Java"),
        Path("/usr/lib/jvm"),
    ]
    for base_dir in base_dirs:
        if not base_dir.exists():
            continue
        for pattern in ("jdk-11*", "jdk-11.*", "temurin-11*", "jdk-11", "java-11*", "openjdk-11*"):
            candidates.extend(sorted(base_dir.glob(pattern), reverse=True))

    for candidate in candidates:
        if candidate.exists() and _directory_has_java_home_layout(candidate):
            return candidate
    java_from_path = shutil.which("java")
    if java_from_path:
        java_path = Path(java_from_path).resolve()
        if java_path.parent.name == "bin" and java_path.parent.parent.exists():
            return java_path.parent.parent
    return None


def resolve_defects4j_project_dir(instance: dict[str, Any], stage_config: dict[str, Any]) -> Path | None:
    local_dataset_path = str(instance.get("local_dataset_path") or "").strip()
    if not local_dataset_path:
        return None

    normalized = local_dataset_path.replace("\\", "/").lstrip("/")
    relative_candidates = [Path(normalized)]
    for prefix in (
        "offline_data/dataset/defects4j/",
        "offline_data/datasets/defects4j/",
        "datasets/defects4j/",
        "dataset/defects4j/",
        "defects4j/",
    ):
        if normalized.startswith(prefix):
            relative_candidates.append(Path(normalized[len(prefix) :]))

    roots = [Path.cwd(), *iter_defects4j_root_candidates(stage_config)]
    seen: set[str] = set()
    for root in roots:
        for relative in relative_candidates:
            candidate = (root / relative).resolve()
            key = str(candidate).lower() if os.name == "nt" else str(candidate)
            if key in seen:
                continue
            seen.add(key)
            if candidate.exists():
                return candidate
    return None


def resolve_defects4j_command(project_dir: Path, stage_config: dict[str, Any]) -> list[str]:
    perl_executable = resolve_defects4j_perl_path(stage_config)
    if perl_executable is None:
        raise RuntimeError(
            "Unable to locate a Perl runtime for defects4j. Configure ast_unit_stage.defects4j_perl_path or install Perl."
        )

    configured = str(stage_config.get("defects4j_command") or "").strip()
    if configured:
        configured_path = resolve_path(configured)
        if configured_path.exists():
            return [str(perl_executable), str(configured_path)] if configured_path.suffix.lower() in {"", ".pl"} else [str(configured_path)]
        return [configured]

    search_dirs = [project_dir, *project_dir.parents]
    for directory in search_dirs:
        framework_bin = directory / "bin" / "defects4j"
        if framework_bin.exists():
            return [str(perl_executable), str(framework_bin)]

    defects4j_executable = shutil.which("defects4j")
    if defects4j_executable:
        return [defects4j_executable]
    return []


def defects4j_checkout_cache_root(config: dict[str, Any], stage_config: dict[str, Any]) -> Path:
    configured = str(stage_config.get("defects4j_checkout_cache_root") or "").strip()
    if configured:
        return resolve_path(configured)
    return config["_output_root"] / "cache" / "defects4j_checkouts"


def defects4j_checkout_ready(checkout_dir: Path) -> bool:
    return checkout_dir.exists() and any(checkout_dir.iterdir())


def ensure_defects4j_checkout(
    *,
    command: list[str],
    stage_config: dict[str, Any],
    project_id: str,
    bug_token: str,
    version_suffix: str,
    checkout_dir: Path,
) -> Path:
    if defects4j_checkout_ready(checkout_dir):
        return checkout_dir

    if not checkout_dir.exists():
        ensure_dir(checkout_dir.parent)
        work_dir = checkout_dir
    else:
        work_dir = Path(tempfile.mkdtemp(prefix=f"d4j_{project_id}_{bug_token}{version_suffix}_", dir=str(checkout_dir.parent)))

    env = os.environ.copy()
    java_home = resolve_defects4j_java_home(stage_config)
    if java_home is not None:
        env["JAVA_HOME"] = str(java_home)
        java_bin = str(java_home / "bin")
        env["PATH"] = java_bin + os.pathsep + env.get("PATH", "")
    unix_tool_dirs = resolve_defects4j_unix_tool_paths(stage_config)
    if unix_tool_dirs:
        unix_tool_path = os.pathsep.join(str(path) for path in unix_tool_dirs)
        env["PATH"] = unix_tool_path + os.pathsep + env.get("PATH", "")
    env["BUGFORGE_DEFECTS4J_FIXED_ONLY"] = "1"

    completed = subprocess.run(
        [*command, "checkout", "-p", project_id, "-v", f"{bug_token}{version_suffix}", "-w", str(work_dir)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
        env=env,
    )
    if completed.returncode != 0:
        stderr = completed.stderr.strip() or completed.stdout.strip()
        raise RuntimeError(
            f"defects4j checkout failed for {project_id}-{bug_token}{version_suffix}: {stderr}"
        )
    if not defects4j_checkout_ready(work_dir):
        raise RuntimeError(f"defects4j checkout produced an empty workspace: {work_dir}")
    return work_dir


def build_source_recovery_handle(
    instance: dict[str, Any],
    config: dict[str, Any],
    stage_config: dict[str, Any],
) -> SourceRecoveryHandle:
    dataset = str(instance.get("dataset") or "").strip()
    if dataset == "defects4j":
        project_dir = resolve_defects4j_project_dir(instance, stage_config)
        if project_dir is None:
            local_dataset_path = str(instance.get("local_dataset_path") or "").strip()
            raise RuntimeError(
                "Unable to resolve defects4j local_dataset_path to a local project directory: "
                f"{local_dataset_path or '<empty>'}"
            )
        project_id = str(instance.get("project_id") or "").strip()
        if not project_id:
            raise RuntimeError("defects4j project_id is missing.")
        project_handle = parse_defects4j_project_handle(project_dir, project_id)
        if project_handle.vcs == "git":
            return SourceRecoveryHandle(mode="git", repo_dir=project_handle.repo_dir)
        if project_handle.vcs == "svn":
            svn_command = resolve_defects4j_svn_command(stage_config)
            if not svn_command:
                raise RuntimeError(
                    "Unable to locate an svn runtime for defects4j source recovery. "
                    "Configure ast_unit_stage.defects4j_svn_path or install an svn client."
                )
            if not project_handle.svn_url:
                raise RuntimeError(f"Missing svn URL for defects4j project {project_id}.")
            return SourceRecoveryHandle(
                mode="defects4j_svn",
                defects4j_svn_command=svn_command,
                defects4j_svn_url=project_handle.svn_url,
            )
        raise RuntimeError(f"Unsupported defects4j vcs type for {project_id}: {project_handle.vcs}")

    repo_url = str(instance.get("source_repo_url") or "").strip()
    if not repo_url:
        raise RuntimeError("source_repo_url is required for 6.2 source recovery.")
    repo_dir = ensure_repo_cache(repo_url, config["_repo_cache_root"])
    return SourceRecoveryHandle(mode="git", repo_dir=repo_dir)


def recover_file_versions(
    recovery_handle: SourceRecoveryHandle,
    instance: dict[str, Any],
    source_path: str,
    target_path: str,
) -> tuple[str, str]:
    if recovery_handle.mode == "git":
        if recovery_handle.repo_dir is None:
            raise RuntimeError("Git source recovery handle is missing repo_dir.")
        ensure_commit_available(recovery_handle.repo_dir, str(instance["buggy_commit"]))
        ensure_commit_available(recovery_handle.repo_dir, str(instance["fixed_commit"]))
        buggy_source = read_git_file(recovery_handle.repo_dir, str(instance["buggy_commit"]), source_path or target_path)
        fixed_source = read_git_file(recovery_handle.repo_dir, str(instance["fixed_commit"]), target_path or source_path)
        return buggy_source, fixed_source

    if recovery_handle.mode == "defects4j_checkout":
        if recovery_handle.buggy_root is None or recovery_handle.fixed_root is None:
            raise RuntimeError("defects4j source recovery handle is missing checkout roots.")
        buggy_source = read_local_source_file(recovery_handle.buggy_root, source_path or target_path)
        fixed_source = read_local_source_file(recovery_handle.fixed_root, target_path or source_path)
        return buggy_source, fixed_source

    if recovery_handle.mode == "defects4j_svn":
        if not recovery_handle.defects4j_svn_command or not recovery_handle.defects4j_svn_url:
            raise RuntimeError("defects4j svn source recovery handle is incomplete.")
        buggy_source = read_defects4j_svn_file(
            recovery_handle.defects4j_svn_command,
            recovery_handle.defects4j_svn_url,
            str(instance["buggy_commit"]),
            source_path or target_path,
        )
        fixed_source = read_defects4j_svn_file(
            recovery_handle.defects4j_svn_command,
            recovery_handle.defects4j_svn_url,
            str(instance["fixed_commit"]),
            target_path or source_path,
        )
        return buggy_source, fixed_source

    raise RuntimeError(f"Unsupported source recovery mode: {recovery_handle.mode}")


def source_recovery_mode_label(recovery_handle: SourceRecoveryHandle) -> str:
    if recovery_handle.mode == "defects4j_svn":
        return "defects4j_svn_file"
    if recovery_handle.mode == "defects4j_checkout":
        return "defects4j_checkout"
    return "git_commit_file"


def extract_context(source_text: str, start_line: int | None, end_line: int | None, window: int) -> str:
    if start_line is None and end_line is None:
        return ""
    lines = source_text.splitlines()
    start = max((start_line or end_line or 1) - window, 1)
    end = min((end_line or start_line or len(lines)) + window, len(lines))
    selected = []
    for index in range(start, end + 1):
        selected.append(f"{index}: {lines[index - 1]}")
    return "\n".join(selected)


def line_anchor(unit: dict[str, Any]) -> int:
    after = (unit.get("node_location") or {}).get("after") or {}
    before = (unit.get("node_location") or {}).get("before") or {}
    return int(after.get("start_line") or before.get("start_line") or 0)


def line_gap(first_unit: dict[str, Any], second_unit: dict[str, Any]) -> int:
    first_after = (first_unit.get("node_location") or {}).get("after") or {}
    second_after = (second_unit.get("node_location") or {}).get("after") or {}
    first_before = (first_unit.get("node_location") or {}).get("before") or {}
    second_before = (second_unit.get("node_location") or {}).get("before") or {}
    first_end = first_after.get("end_line") or first_before.get("end_line") or 0
    second_start = second_after.get("start_line") or second_before.get("start_line") or first_end
    return max(int(second_start) - int(first_end), 0)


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


def unit_fingerprint(unit: dict[str, Any]) -> tuple[Any, ...]:
    before_range = (unit.get("node_location") or {}).get("before") or {}
    after_range = (unit.get("node_location") or {}).get("after") or {}
    return (
        str(unit.get("source_instance_id") or ""),
        str(unit.get("file_path") or ""),
        str(unit.get("focus_method_signature") or ""),
        str(unit.get("change_kind") or ""),
        str(unit.get("change_subkind") or ""),
        str(unit.get("ast_node_type_before") or ""),
        str(unit.get("ast_node_type_after") or ""),
        int(before_range.get("start_line") or 0),
        int(before_range.get("end_line") or 0),
        int(after_range.get("start_line") or 0),
        int(after_range.get("end_line") or 0),
        compact_ws(unit.get("buggy_node_code")),
        compact_ws(unit.get("fixed_node_code")),
    )


def unit_preference_key(unit: dict[str, Any]) -> tuple[int, int, int, int]:
    return (
        1 if unit.get("extraction_mode") == "ast_primary" else 0,
        1 if str(unit.get("focus_method_signature") or "") not in {"", "<unknown_method>"} else 0,
        -unit_span(unit),
        -len(compact_ws(unit.get("buggy_node_code")) + compact_ws(unit.get("fixed_node_code"))),
    )


def filter_low_quality_atomic_units(
    atomic_units: list[dict[str, Any]],
    source_bundle_map: dict[str, dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]], list[dict[str, Any]]]:
    filtered_units: list[dict[str, Any]] = []
    filtered_source_bundle_map: dict[str, dict[str, Any]] = {}
    review_events: list[dict[str, Any]] = []
    for unit in atomic_units:
        reason, message = classify_low_quality_atomic_unit(unit)
        unit_id = str(unit.get("unit_id") or "")
        if reason:
            review_events.append(
                make_ast_review_event(
                    {
                        "instance_id": unit.get("source_instance_id"),
                        "dataset": unit.get("dataset"),
                        "project_id": unit.get("project_id"),
                        "file_path": unit.get("file_path"),
                        "reason": reason,
                        "message": message,
                        "metadata": {
                            "unit_id": unit_id,
                            "focus_method_signature": unit.get("focus_method_signature"),
                            "extraction_mode": unit.get("extraction_mode"),
                            "change_kind": unit.get("change_kind"),
                            "change_subkind": unit.get("change_subkind"),
                        },
                    }
                )
            )
            continue
        filtered_units.append(unit)
        if unit_id and unit_id in source_bundle_map:
            filtered_source_bundle_map[unit_id] = source_bundle_map[unit_id]
    return filtered_units, filtered_source_bundle_map, review_events


def dedupe_atomic_units(
    atomic_units: list[dict[str, Any]],
    source_bundle_map: dict[str, dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]], list[dict[str, Any]]]:
    grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for unit in atomic_units:
        grouped[unit_fingerprint(unit)].append(unit)

    deduped_units: list[dict[str, Any]] = []
    deduped_source_bundle_map: dict[str, dict[str, Any]] = {}
    review_events: list[dict[str, Any]] = []
    for duplicate_group in grouped.values():
        keeper = max(duplicate_group, key=unit_preference_key)
        deduped_units.append(keeper)
        deduped_source_bundle_map[keeper["unit_id"]] = next(
            (source_bundle_map.get(unit["unit_id"], {}) for unit in duplicate_group if source_bundle_map.get(unit["unit_id"])),
            source_bundle_map.get(keeper["unit_id"], {}),
        )
        for duplicate in duplicate_group:
            if duplicate["unit_id"] == keeper["unit_id"]:
                continue
            review_events.append(
                make_ast_review_event(
                    {
                        "instance_id": keeper.get("source_instance_id"),
                        "dataset": keeper.get("dataset"),
                        "project_id": keeper.get("project_id"),
                        "file_path": keeper.get("file_path"),
                        "reason": "primary_atomic_unit_deduped",
                        "message": f"Deduped duplicate atomic unit {duplicate['unit_id']} into {keeper['unit_id']}.",
                        "metadata": {
                            "kept_unit_id": keeper["unit_id"],
                            "deduped_unit_id": duplicate["unit_id"],
                        },
                    }
                )
            )
    return deduped_units, deduped_source_bundle_map, review_events


def enforce_atomic_unit_cap(
    atomic_units: list[dict[str, Any]],
    source_bundle_map: dict[str, dict[str, Any]],
    max_atomic_units_per_file: int,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]], list[dict[str, Any]]]:
    if max_atomic_units_per_file <= 0:
        return atomic_units, source_bundle_map, []

    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for unit in atomic_units:
        grouped[(str(unit.get("source_instance_id") or ""), str(unit.get("file_path") or ""))].append(unit)

    review_events: list[dict[str, Any]] = []
    for units in grouped.values():
        ordered_units = sorted(
            units,
            key=lambda item: (line_anchor(item), unit_span(item), str(item.get("unit_id") or "")),
        )
        if len(ordered_units) > max_atomic_units_per_file:
            sample = ordered_units[0]
            review_events.append(
                make_ast_review_event(
                    {
                        "instance_id": sample.get("source_instance_id"),
                        "dataset": sample.get("dataset"),
                        "project_id": sample.get("project_id"),
                        "file_path": sample.get("file_path"),
                        "reason": "max_atomic_units_per_file_exceeded",
                        "message": (
                            f"Atomic unit count for file {sample.get('file_path')} "
                            f"reached {len(ordered_units)}, exceeding configured cap {max_atomic_units_per_file}."
                        ),
                        "metadata": {
                            "max_atomic_units_per_file": max_atomic_units_per_file,
                            "observed_unit_ids": [unit["unit_id"] for unit in ordered_units],
                        },
                    }
                )
            )
    return atomic_units, source_bundle_map, review_events


def enforce_final_unit_cap(
    final_units: list[dict[str, Any]],
    max_final_units_per_instance: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if max_final_units_per_instance <= 0:
        return final_units, []

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for unit in final_units:
        grouped[str(unit.get("source_instance_id") or "")].append(unit)

    review_events: list[dict[str, Any]] = []
    for units in grouped.values():
        ordered_units = sorted(
            units,
            key=lambda item: (
                str(item.get("file_path") or ""),
                line_anchor(item),
                str(item.get("unit_kind") or ""),
                str(item.get("unit_id") or ""),
            ),
        )
        if len(ordered_units) > max_final_units_per_instance:
            sample = ordered_units[0]
            review_events.append(
                make_ast_review_event(
                    {
                        "instance_id": sample.get("source_instance_id"),
                        "dataset": sample.get("dataset"),
                        "project_id": sample.get("project_id"),
                        "reason": "max_final_units_per_instance_exceeded",
                        "message": (
                            f"Final unit count for instance {sample.get('source_instance_id')} "
                            f"reached {len(ordered_units)}, exceeding configured cap {max_final_units_per_instance}."
                        ),
                        "metadata": {
                            "max_final_units_per_instance": max_final_units_per_instance,
                            "observed_unit_ids": [unit["unit_id"] for unit in ordered_units],
                        },
                    }
                )
            )
    return final_units, review_events


def build_compound_unit(
    component_units: list[dict[str, Any]],
    reason: str,
    merge_strategy: str,
    confidence: str,
    review_required: bool,
    merge_reason: str | None = None,
) -> dict[str, Any]:
    ordered_units = sorted(
        component_units,
        key=lambda item: (
            str(item.get("file_path") or ""),
            line_anchor(item),
            str(item.get("unit_id") or ""),
        ),
    )
    first_unit = ordered_units[0]
    last_unit = ordered_units[-1]
    block = ChangeBlock(
        file_path=first_unit["file_path"],
        source_path=str(((first_unit.get("hunk_ref") or {}).get("source_path")) or ""),
        target_path=str(((first_unit.get("hunk_ref") or {}).get("target_path")) or ""),
        hunk_index=int(((first_unit.get("hunk_ref") or {}).get("hunk_index")) or 0),
        hunk_header=str(((first_unit.get("hunk_ref") or {}).get("hunk_header")) or ""),
        block_index=int(((first_unit.get("hunk_ref") or {}).get("block_index")) or 0),
        before_start=min_or_none(
            [((unit.get("node_location") or {}).get("before") or {}).get("start_line") for unit in ordered_units]
        ),
        before_end=max_or_none(
            [((unit.get("node_location") or {}).get("before") or {}).get("end_line") for unit in ordered_units]
        ),
        after_start=min_or_none(
            [((unit.get("node_location") or {}).get("after") or {}).get("start_line") for unit in ordered_units]
        ),
        after_end=max_or_none(
            [((unit.get("node_location") or {}).get("after") or {}).get("end_line") for unit in ordered_units]
        ),
        before_lines=[],
        after_lines=[],
        before_line_numbers=[],
        after_line_numbers=[],
    )
    before_node = {
        "nodeType": first_unit.get("ast_node_type_before"),
        "startLine": block.before_start,
        "endLine": block.before_end,
        "code": "\n".join(part for part in [unit.get("buggy_node_code", "") for unit in ordered_units] if part),
        "focusMethodSignature": first_unit.get("focus_method_signature"),
        "focusClassName": first_unit.get("focus_class_name"),
        "parentControlContext": first_unit.get("parent_control_context"),
    }
    after_node = {
        "nodeType": last_unit.get("ast_node_type_after"),
        "startLine": block.after_start,
        "endLine": block.after_end,
        "code": "\n".join(part for part in [unit.get("fixed_node_code", "") for unit in ordered_units] if part),
        "focusMethodSignature": first_unit.get("focus_method_signature"),
        "focusClassName": first_unit.get("focus_class_name"),
        "parentControlContext": first_unit.get("parent_control_context"),
    }
    compound = build_unit_from_pair(
        {
            "instance_id": first_unit.get("source_instance_id"),
            "dataset": first_unit.get("dataset"),
            "project_id": first_unit.get("project_id"),
        },
        block,
        before_node,
        after_node,
        first_unit.get("extraction_mode") or "ast_primary",
        first_unit.get("source_recovery_mode") or "git_commit_file",
        False,
        {
            "unit_kind": "compound",
            "change_kind": "compound_change",
            "change_subkind": reason,
            "component_atomic_unit_ids": [unit["unit_id"] for unit in ordered_units],
            "merge_strategy": merge_strategy,
            "merge_confidence": confidence,
            "merge_reason": merge_reason or reason,
            "merge_review_required": review_required,
            "hunk_ref": {
                "merged_from": [unit.get("hunk_ref") for unit in ordered_units],
            },
        },
    )
    return compound


def line_range_contains(
    outer_start: int | None,
    outer_end: int | None,
    inner_start: int | None,
    inner_end: int | None,
) -> bool:
    if outer_start is None and outer_end is None:
        return False
    if inner_start is None and inner_end is None:
        return False
    outer_start_value = int(outer_start or outer_end or 0)
    outer_end_value = int(outer_end or outer_start or outer_start_value)
    inner_start_value = int(inner_start or inner_end or 0)
    inner_end_value = int(inner_end or inner_start or inner_start_value)
    return outer_start_value <= inner_start_value and outer_end_value >= inner_end_value


def unit_code_for_side(unit: dict[str, Any], side: str) -> str:
    if side == "after":
        return compact_ws(unit.get("fixed_node_code"))
    return compact_ws(unit.get("buggy_node_code"))


def unit_contains_unit(outer_unit: dict[str, Any], inner_unit: dict[str, Any]) -> bool:
    if outer_unit.get("unit_id") == inner_unit.get("unit_id"):
        return False
    if outer_unit.get("source_instance_id") != inner_unit.get("source_instance_id"):
        return False
    if outer_unit.get("file_path") != inner_unit.get("file_path"):
        return False
    if outer_unit.get("focus_method_signature") != inner_unit.get("focus_method_signature"):
        return False

    for side in ("after", "before"):
        outer_range = ((outer_unit.get("node_location") or {}).get(side) or {})
        inner_range = ((inner_unit.get("node_location") or {}).get(side) or {})
        if not line_range_contains(
            outer_range.get("start_line"),
            outer_range.get("end_line"),
            inner_range.get("start_line"),
            inner_range.get("end_line"),
        ):
            continue
        outer_code = unit_code_for_side(outer_unit, side)
        inner_code = unit_code_for_side(inner_unit, side)
        if not outer_code or not inner_code or outer_code == inner_code:
            continue
        if inner_code in outer_code:
            return True
    return False


def nested_collapse_preference_key(unit: dict[str, Any]) -> tuple[int, int, int, int]:
    node_type = str(unit.get("ast_node_type_after") or unit.get("ast_node_type_before") or "")
    control_node_bonus = 1 if node_type in {"IfStmt", "ConditionalExpr", "TryStmt", "SwitchStmt", "ForStmt", "WhileStmt", "DoStmt", "CatchClause"} else 0
    code_size = len(compact_ws(unit.get("buggy_node_code")) + compact_ws(unit.get("fixed_node_code")))
    return (
        control_node_bonus,
        unit_span(unit),
        code_size,
        1 if unit.get("extraction_mode") == "ast_primary" else 0,
    )


def collapse_nested_atomic_units(
    atomic_units: list[dict[str, Any]],
    source_bundle_map: dict[str, dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]], list[dict[str, Any]]]:
    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for unit in atomic_units:
        grouped[
            (
                str(unit.get("source_instance_id") or ""),
                str(unit.get("file_path") or ""),
                str(unit.get("focus_method_signature") or ""),
            )
        ].append(unit)

    kept_units: list[dict[str, Any]] = []
    kept_source_bundle_map: dict[str, dict[str, Any]] = {}
    review_events: list[dict[str, Any]] = []

    for units in grouped.values():
        ordered_units = sorted(
            units,
            key=lambda item: (
                line_anchor(item),
                -unit_span(item),
                str(item.get("unit_id") or ""),
            ),
        )
        dropped_ids: set[str] = set()
        for index, first_unit in enumerate(ordered_units):
            first_id = str(first_unit.get("unit_id") or "")
            if first_id in dropped_ids:
                continue
            for second_unit in ordered_units[index + 1 :]:
                second_id = str(second_unit.get("unit_id") or "")
                if second_id in dropped_ids:
                    continue
                first_contains_second = unit_contains_unit(first_unit, second_unit)
                second_contains_first = unit_contains_unit(second_unit, first_unit)
                if not first_contains_second and not second_contains_first:
                    continue
                keeper = max([first_unit, second_unit], key=nested_collapse_preference_key)
                removed = second_unit if keeper["unit_id"] == first_unit["unit_id"] else first_unit
                removed_id = str(removed.get("unit_id") or "")
                if removed_id in dropped_ids:
                    continue
                dropped_ids.add(removed_id)
                review_events.append(
                    make_ast_review_event(
                        {
                            "instance_id": keeper.get("source_instance_id"),
                            "dataset": keeper.get("dataset"),
                            "project_id": keeper.get("project_id"),
                            "file_path": keeper.get("file_path"),
                            "reason": "nested_atomic_unit_collapsed",
                            "message": f"Collapsed nested atomic unit {removed_id} into {keeper['unit_id']}.",
                            "metadata": {
                                "kept_unit_id": keeper["unit_id"],
                                "collapsed_unit_id": removed_id,
                            },
                        }
                    )
                )
        for unit in ordered_units:
            unit_id = str(unit.get("unit_id") or "")
            if unit_id in dropped_ids:
                continue
            kept_units.append(unit)
            if unit_id and unit_id in source_bundle_map:
                kept_source_bundle_map[unit_id] = source_bundle_map[unit_id]
    return kept_units, kept_source_bundle_map, review_events


def summarize_bucket_confidence(groups: list[dict[str, Any]]) -> str | None:
    confidence_rank = {"low": 0, "medium": 1, "high": 2}
    confidences = [
        str(group.get("confidence") or "medium")
        for group in groups
        if str(group.get("group_kind") or "") == "compound"
    ]
    if not confidences:
        return "high"
    return min(confidences, key=lambda item: confidence_rank.get(item, 1))


def validate_partition_groups(
    component_units: list[dict[str, Any]],
    response_payload: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[str]]:
    units_by_id = {str(unit.get("unit_id") or ""): unit for unit in component_units}
    expected_unit_ids = set(units_by_id)
    groups = list(response_payload.get("groups") or [])
    errors: list[str] = []
    normalized_groups: list[dict[str, Any]] = []
    seen_unit_ids: set[str] = set()

    if not groups:
        errors.append("agent returned no partition groups")
        return normalized_groups, errors

    for index, group in enumerate(groups):
        raw_unit_ids = [str(item) for item in (group.get("atomic_unit_ids") or []) if str(item)]
        unknown_unit_ids = [unit_id for unit_id in raw_unit_ids if unit_id not in expected_unit_ids]
        if unknown_unit_ids:
            errors.append(f"group[{index}] references unknown unit ids: {unknown_unit_ids}")
            continue
        deduped_unit_ids: list[str] = []
        local_seen: set[str] = set()
        for unit_id in raw_unit_ids:
            if unit_id in local_seen:
                errors.append(f"group[{index}] repeats unit id {unit_id}")
                continue
            local_seen.add(unit_id)
            deduped_unit_ids.append(unit_id)
        if not deduped_unit_ids:
            errors.append(f"group[{index}] is empty after validation")
            continue
        if any(unit_id in seen_unit_ids for unit_id in deduped_unit_ids):
            errors.append(f"group[{index}] reuses an already assigned unit id")
            continue

        group_kind = str(group.get("group_kind") or "")
        if group_kind == "atomic" and len(deduped_unit_ids) != 1:
            errors.append(f"group[{index}] marked atomic but has {len(deduped_unit_ids)} units")
            continue
        if group_kind == "compound" and len(deduped_unit_ids) <= 1:
            errors.append(f"group[{index}] marked compound but has {len(deduped_unit_ids)} units")
            continue
        if group_kind not in {"atomic", "compound"}:
            errors.append(f"group[{index}] has invalid group_kind={group_kind}")
            continue

        seen_unit_ids.update(deduped_unit_ids)
        normalized_groups.append(
            {
                "atomic_unit_ids": deduped_unit_ids,
                "group_kind": group_kind,
                "reason": str(group.get("reason") or "agent_partitioned"),
                "confidence": str(group.get("confidence") or "medium"),
                "recommended_change_kind": group.get("recommended_change_kind"),
                "recommended_change_subkind": group.get("recommended_change_subkind"),
            }
        )

    missing_unit_ids = sorted(expected_unit_ids - seen_unit_ids)
    if missing_unit_ids:
        errors.append(f"agent omitted unit ids: {missing_unit_ids}")
    return normalized_groups, errors


def materialize_partition_groups(
    component_units: list[dict[str, Any]],
    groups: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    units_by_id = {str(unit.get("unit_id") or ""): unit for unit in component_units}
    final_units: list[dict[str, Any]] = []
    for group in groups:
        grouped_units = [units_by_id[unit_id] for unit_id in group["atomic_unit_ids"]]
        if len(grouped_units) == 1:
            final_units.append(grouped_units[0])
            continue
        confidence = str(group.get("confidence") or "medium")
        change_subkind = str(group.get("recommended_change_subkind") or "agent_partitioned_compound")
        merge_reason = str(group.get("reason") or change_subkind)
        final_units.append(
            build_compound_unit(
                grouped_units,
                change_subkind,
                "agent_partitioned",
                confidence,
                confidence == "low",
                merge_reason,
            )
        )
    return final_units


def clip_chars(text: str | None, max_chars: int) -> str:
    value = str(text or "")
    if max_chars <= 0:
        return ""
    if len(value) <= max_chars:
        return value
    keep = max((max_chars - 7) // 2, 16)
    return value[:keep] + "\n...\n" + value[-keep:]


def payload_char_count(payload: dict[str, Any]) -> int:
    return len(json.dumps(payload, ensure_ascii=False))


def shrink_char_levels(max_chars: int) -> list[int]:
    current = max(0, int(max_chars))
    levels: list[int] = []
    while current > 0:
        if current not in levels:
            levels.append(current)
        next_value = int(current * 0.5)
        if next_value >= current:
            next_value = current - 1
        current = next_value
    if 0 not in levels:
        levels.append(0)
    return levels


def build_instance_partition_payload(
    component_units: list[dict[str, Any]],
    source_bundle_map: dict[str, dict[str, Any]],
    context_window_lines: int,
    context_char_limit: int,
    focus_method_signature_char_limit: int,
) -> dict[str, Any]:
    ordered_units = sorted(
        component_units,
        key=lambda item: (
            str(item.get("file_path") or ""),
            str(item.get("focus_method_signature") or ""),
            line_anchor(item),
            str(item.get("unit_id") or ""),
        ),
    )
    payload_units: list[dict[str, Any]] = []
    for unit in ordered_units:
        unit_id = str(unit.get("unit_id") or "")
        source_bundle = source_bundle_map.get(unit_id) or {}
        before_range = (unit.get("node_location") or {}).get("before") or {}
        after_range = (unit.get("node_location") or {}).get("after") or {}
        payload_units.append(
            {
                "unit_id": unit_id,
                "focus_method_signature": clip_chars(
                    unit.get("focus_method_signature"),
                    focus_method_signature_char_limit,
                ),
                "buggy_node_code": unit.get("buggy_node_code"),
                "fixed_node_code": unit.get("fixed_node_code"),
                "local_before_window": clip_chars(
                    extract_context(
                        str(source_bundle.get("before_source") or ""),
                        before_range.get("start_line"),
                        before_range.get("end_line"),
                        context_window_lines,
                    ),
                    context_char_limit,
                ),
                "local_after_window": clip_chars(
                    extract_context(
                        str(source_bundle.get("after_source") or ""),
                        after_range.get("start_line"),
                        after_range.get("end_line"),
                        context_window_lines,
                    ),
                    context_char_limit,
                ),
                "line_anchor": line_anchor(unit),
            }
        )
    return {
        "partition_scope": "single_bug_instance",
        "candidate_atomic_units": payload_units,
        "partition_question": (
            f"Partition these {len(payload_units)} atomic bug units from one bug instance into "
            "standalone atomic groups or compound groups."
        ),
    }


def build_fitted_instance_partition_payload(
    component_units: list[dict[str, Any]],
    source_bundle_map: dict[str, dict[str, Any]],
    stage_config: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    context_window_lines = int(stage_config.get("context_window_lines", 4))
    max_context_chars = int(stage_config.get("partition_max_context_chars") or 1200)
    max_payload_chars = int(stage_config.get("partition_max_payload_chars") or 220000)
    max_signature_chars = int(stage_config.get("partition_max_focus_method_signature_chars") or 320)
    attempts: list[dict[str, Any]] = []
    last_payload: dict[str, Any] | None = None
    for context_char_limit in shrink_char_levels(max_context_chars):
        payload = build_instance_partition_payload(
            component_units,
            source_bundle_map,
            context_window_lines,
            context_char_limit,
            max_signature_chars,
        )
        char_count = payload_char_count(payload)
        attempts.append(
            {
                "context_char_limit": context_char_limit,
                "payload_chars": char_count,
            }
        )
        last_payload = payload
        if char_count <= max_payload_chars:
            return payload, {
                "fit": True,
                "payload_chars": char_count,
                "max_payload_chars": max_payload_chars,
                "context_char_limit": context_char_limit,
                "attempts": attempts,
            }
    return last_payload or {}, {
        "fit": False,
        "payload_chars": payload_char_count(last_payload or {}),
        "max_payload_chars": max_payload_chars,
        "context_char_limit": 0,
        "attempts": attempts,
    }


def build_instance_partition_candidate_context(component_units: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "partition_scope": "bug_instance",
        "file_paths": sorted({str(unit.get("file_path") or "") for unit in component_units if unit.get("file_path")}),
        "focus_method_signatures": sorted(
            {
                str(unit.get("focus_method_signature") or "")
                for unit in component_units
                if str(unit.get("focus_method_signature") or "")
            }
        ),
        "line_anchors": [line_anchor(unit) for unit in component_units],
        "unit_count": len(component_units),
    }


def is_agent_input_too_large_exception(error: Exception) -> bool:
    return "AGENT_INPUT_TOO_LARGE:" in str(error or "")


def apply_instance_partition(
    component_units: list[dict[str, Any]],
    source_bundle_map: dict[str, dict[str, Any]],
    config: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    if not component_units:
        return [], [], [], {
            "by_mode": {"instance_partition_mode": empty_token_usage()},
            "total": empty_token_usage(),
            "call_counts": {"instance_partition_mode": 0, "total": 0},
        }

    ordered_units = sorted(
        component_units,
        key=lambda item: (
            str(item.get("file_path") or ""),
            str(item.get("focus_method_signature") or ""),
            line_anchor(item),
            str(item.get("unit_id") or ""),
        ),
    )
    first_unit = ordered_units[0]
    candidate_id = stable_id(
        "ast_instance_partition",
        first_unit.get("source_instance_id"),
        *(str(unit.get("unit_id") or "") for unit in ordered_units),
    )
    component_unit_ids = [str(unit.get("unit_id") or "") for unit in ordered_units]
    candidate_context = build_instance_partition_candidate_context(ordered_units)
    review_events: list[dict[str, Any]] = []
    final_units: list[dict[str, Any]] = []
    candidate_records: list[dict[str, Any]] = []
    agent_usage = {
        "by_mode": {"instance_partition_mode": empty_token_usage()},
        "total": empty_token_usage(),
        "call_counts": {"instance_partition_mode": 0, "total": 0},
    }
    stage_config = config["ast_unit_stage"]
    agent_model = load_agent_model(config["_agent_config_path"])

    def return_input_too_large_skip(error_message: str, metadata: dict[str, Any] | None = None) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
        review_events.append(
            make_ast_review_event(
                {
                    "instance_id": first_unit.get("source_instance_id"),
                    "dataset": first_unit.get("dataset"),
                    "project_id": first_unit.get("project_id"),
                    "file_path": first_unit.get("file_path"),
                    "reason": "instance_partition_input_too_large",
                    "message": error_message,
                    "metadata": {
                        "candidate_id": candidate_id,
                        "component_unit_count": len(ordered_units),
                        **(metadata or {}),
                    },
                }
            )
        )
        candidate_records.append(
            make_ast_partition_candidate(
                {
                    "candidate_id": candidate_id,
                    "source_instance_id": first_unit.get("source_instance_id"),
                    "dataset": first_unit.get("dataset"),
                    "project_id": first_unit.get("project_id"),
                    "file_path": first_unit.get("file_path"),
                    "file_paths": candidate_context["file_paths"],
                    "focus_method_signature": first_unit.get("focus_method_signature"),
                    "focus_method_signatures": candidate_context["focus_method_signatures"],
                    "partition_scope": "bug_instance",
                    "candidate_atomic_unit_ids": component_unit_ids,
                    "candidate_atomic_units": ordered_units,
                    "candidate_context": candidate_context,
                    "review_status": "input_too_large_skipped",
                    "review_decision": "skip_instance",
                    "review_confidence": "high",
                    "review_decision_reason": error_message,
                    "merge_strategy": None,
                    "merge_review_required": False,
                    "agent_provider": None,
                    "agent_model": agent_model,
                    "agent_usage": empty_token_usage(),
                    "agent_request": {},
                    "agent_response": {},
                }
            )
        )
        return [], candidate_records, review_events, agent_usage

    if len(ordered_units) == 1:
        final_units.extend(ordered_units)
        candidate_records.append(
            make_ast_partition_candidate(
                {
                    "candidate_id": candidate_id,
                    "source_instance_id": first_unit.get("source_instance_id"),
                    "dataset": first_unit.get("dataset"),
                    "project_id": first_unit.get("project_id"),
                    "file_path": first_unit.get("file_path"),
                    "file_paths": candidate_context["file_paths"],
                    "focus_method_signature": first_unit.get("focus_method_signature"),
                    "focus_method_signatures": candidate_context["focus_method_signatures"],
                    "partition_scope": "bug_instance",
                    "candidate_atomic_unit_ids": component_unit_ids,
                    "candidate_atomic_units": ordered_units,
                    "candidate_context": candidate_context,
                    "review_status": "singleton_passthrough",
                    "review_decision": "atomic",
                    "review_confidence": "high",
                    "review_decision_reason": "Bug instance contains only one qualified atomic unit.",
                    "merge_strategy": None,
                    "merge_review_required": False,
                    "agent_provider": None,
                    "agent_model": agent_model,
                    "agent_usage": empty_token_usage(),
                    "agent_request": {},
                    "agent_response": {},
                }
            )
        )
        return final_units, candidate_records, review_events, agent_usage

    payload, payload_fit_meta = build_fitted_instance_partition_payload(ordered_units, source_bundle_map, stage_config)
    if not payload_fit_meta.get("fit"):
        return return_input_too_large_skip(
            "Skipped instance partition agent because the request still exceeded the configured payload budget after context truncation; dropped this instance.",
            {"payload_fit": payload_fit_meta},
        )
    provider_meta: dict[str, Any] = {}
    partition_usage = empty_token_usage()
    try:
        decision, request_payload, response_payload, provider_meta = partition_instance_atomic_units(
            payload,
            str(config["_agent_config_path"]),
        )
        partition_usage = provider_meta.get("usage") or empty_token_usage()
        agent_usage["by_mode"]["instance_partition_mode"] = add_token_usage(
            agent_usage["by_mode"]["instance_partition_mode"],
            partition_usage,
        )
        agent_usage["total"] = add_token_usage(agent_usage["total"], partition_usage)
        agent_usage["call_counts"]["instance_partition_mode"] += 1
        agent_usage["call_counts"]["total"] += 1
    except Exception as exc:
        if is_agent_input_too_large_exception(exc):
            return return_input_too_large_skip(
                "Skipped instance partition agent because the request exceeded the model input limit after context truncation; dropped this instance.",
                {
                    "error": str(exc),
                    "payload_fit": payload_fit_meta,
                },
            )
        raise RuntimeError(
            f"Pattern Distillation Agent instance partition failed for {candidate_id}: {exc}"
        ) from exc

    normalized_groups, validation_errors = validate_partition_groups(ordered_units, response_payload)
    review_status = "reviewed"
    review_decision = "all_singletons"
    review_decision_reason = str(response_payload.get("overall_reason") or "")
    merge_strategy = None
    merge_review_required = False

    if validation_errors:
        normalized_groups = [
            {
                "atomic_unit_ids": [unit_id],
                "group_kind": "atomic",
                "reason": "validation_fallback_singleton",
                "confidence": "high",
            }
            for unit_id in component_unit_ids
        ]
        review_status = "validation_fallback"
        review_decision = "fallback_singletons"
        review_decision_reason = "; ".join(validation_errors)
        review_events.append(
            make_ast_review_event(
                {
                    "instance_id": first_unit.get("source_instance_id"),
                    "dataset": first_unit.get("dataset"),
                    "project_id": first_unit.get("project_id"),
                    "reason": "instance_partition_invalid_response",
                    "message": f"Instance partition {candidate_id} fell back to singleton units after validation failure.",
                    "metadata": {
                        "candidate_id": candidate_id,
                        "validation_errors": validation_errors,
                    },
                }
            )
        )
    elif any(len(group["atomic_unit_ids"]) > 1 for group in normalized_groups):
        review_decision = "partition_applied"
        merge_strategy = "agent_partitioned"
        merge_review_required = any(str(group.get("confidence") or "") == "low" for group in normalized_groups)

    final_units.extend(materialize_partition_groups(ordered_units, normalized_groups))
    candidate_records.append(
        make_ast_partition_candidate(
            {
                "candidate_id": candidate_id,
                "source_instance_id": first_unit.get("source_instance_id"),
                "dataset": first_unit.get("dataset"),
                "project_id": first_unit.get("project_id"),
                "file_path": first_unit.get("file_path"),
                "file_paths": candidate_context["file_paths"],
                "focus_method_signature": first_unit.get("focus_method_signature"),
                "focus_method_signatures": candidate_context["focus_method_signatures"],
                "partition_scope": "bug_instance",
                "candidate_atomic_unit_ids": component_unit_ids,
                "candidate_atomic_units": ordered_units,
                "candidate_context": candidate_context,
                "review_status": review_status,
                "review_decision": review_decision,
                "review_confidence": summarize_bucket_confidence(normalized_groups),
                "review_decision_reason": review_decision_reason,
                "merge_strategy": merge_strategy,
                "merge_review_required": merge_review_required,
                "agent_provider": provider_meta.get("provider"),
                "agent_model": agent_model,
                "agent_usage": partition_usage,
                "agent_request": request_payload if provider_meta.get("record_full_io", True) else {},
                "agent_response": response_payload if provider_meta.get("record_full_io", True) else {},
            }
        )
    )
    return final_units, candidate_records, review_events, agent_usage


def finalize_instance_atomic_units(
    atomic_units: list[dict[str, Any]],
    source_bundle_map: dict[str, dict[str, Any]],
    config: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    review_events: list[dict[str, Any]] = []
    filtered_units, filtered_source_bundle_map, low_quality_reviews = filter_low_quality_atomic_units(
        atomic_units,
        source_bundle_map,
    )
    review_events.extend(low_quality_reviews)
    deduped_units, deduped_source_bundle_map, dedupe_reviews = dedupe_atomic_units(
        filtered_units,
        filtered_source_bundle_map,
    )
    review_events.extend(dedupe_reviews)
    collapsed_units, collapsed_source_bundle_map, nested_collapse_reviews = collapse_nested_atomic_units(
        deduped_units,
        deduped_source_bundle_map,
    )
    review_events.extend(nested_collapse_reviews)
    capped_units, capped_source_bundle_map, atomic_cap_reviews = enforce_atomic_unit_cap(
        collapsed_units,
        collapsed_source_bundle_map,
        int(config["ast_unit_stage"]["max_atomic_units_per_file"]),
    )
    review_events.extend(atomic_cap_reviews)
    final_units, candidate_records, partition_reviews, agent_usage = apply_instance_partition(
        capped_units,
        capped_source_bundle_map,
        config,
    )
    final_units, final_cap_reviews = enforce_final_unit_cap(
        final_units,
        int(config["ast_unit_stage"]["max_final_units_per_instance"]),
    )
    review_events.extend(partition_reviews)
    review_events.extend(final_cap_reviews)
    return capped_units, final_units, candidate_records, review_events, agent_usage


def process_file_primary(
    instance: dict[str, Any],
    file_path: str,
    file_blocks: list[ChangeBlock],
    buggy_source: str,
    fixed_source: str,
    cache_dir: Path,
    source_recovery_mode: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    review_events: list[dict[str, Any]] = []
    primary_units: list[dict[str, Any]] = []
    source_bundle = {
        "before_source": buggy_source,
        "after_source": fixed_source,
    }

    before_file = write_temp_source(cache_dir, "before", buggy_source)
    after_file = write_temp_source(cache_dir, "after", fixed_source)
    try:
        response = run_primary_ast_extraction(before_file, after_file, [block_request_payload(block) for block in file_blocks])
    finally:
        before_file.unlink(missing_ok=True)
        after_file.unlink(missing_ok=True)

    if response.get("errors"):
        for error in response["errors"]:
            review_events.append(
                make_ast_review_event(
                    {
                        "instance_id": instance.get("instance_id"),
                        "dataset": instance.get("dataset"),
                        "project_id": instance.get("project_id"),
                        "file_path": file_path,
                        "reason": "primary_ast_parse_failed",
                        "message": str(error),
                    }
                )
            )
        return primary_units, review_events, [{"block": block, "reason": "primary_ast_parse_failed", "source_bundle": source_bundle} for block in file_blocks]

    block_results = {result.get("blockId"): result for result in response.get("blockResults") or []}
    fallback_blocks: list[dict[str, Any]] = []
    for block in file_blocks:
        result = block_results.get(f"h{block.hunk_index}b{block.block_index}") or {}
        pairs, error_reason = pair_primary_nodes(block, result)
        if error_reason:
            if error_reason == "primary_node_pairing_ambiguous":
                review_events.append(
                    make_ast_review_event(
                        {
                            "instance_id": instance.get("instance_id"),
                            "dataset": instance.get("dataset"),
                            "project_id": instance.get("project_id"),
                            "file_path": file_path,
                            "reason": "primary_node_pairing_ambiguous",
                            "message": f"Primary node pairing is ambiguous for h{block.hunk_index}b{block.block_index}.",
                        }
                    )
                )
            fallback_blocks.append(
                {
                    "block": block,
                    "reason": error_reason,
                    "source_bundle": source_bundle,
                    "context_hint": block_context_hint(result),
                }
            )
            continue
        for pair in pairs:
            unit = build_unit_from_pair(
                instance,
                block,
                pair.get("before"),
                pair.get("after"),
                "ast_primary",
                source_recovery_mode,
                False,
            )
            primary_units.append(unit)
    return primary_units, review_events, fallback_blocks


def process_block_fallback(
    instance: dict[str, Any],
    block: ChangeBlock,
    source_recovery_mode: str,
    context_hint: dict[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    review_events: list[dict[str, Any]] = []
    if is_comment_only_block(block.before_lines, block.after_lines):
        review_events.append(
            make_ast_review_event(
                {
                    "instance_id": instance.get("instance_id"),
                    "dataset": instance.get("dataset"),
                    "project_id": instance.get("project_id"),
                    "file_path": block.file_path,
                    "reason": "comment_only_block",
                    "message": f"Skipped comment-only block h{block.hunk_index}b{block.block_index}.",
                }
            )
        )
        return [], review_events

    cleaned_before = strip_comment_lines(block.before_lines)
    cleaned_after = strip_comment_lines(block.after_lines)
    if not cleaned_before and not cleaned_after:
        return [], review_events
    if is_formatting_only_change(cleaned_before, cleaned_after):
        review_events.append(
            make_ast_review_event(
                {
                    "instance_id": instance.get("instance_id"),
                    "dataset": instance.get("dataset"),
                    "project_id": instance.get("project_id"),
                    "file_path": block.file_path,
                    "reason": "formatting_only_block",
                    "message": f"Skipped formatting-only block h{block.hunk_index}b{block.block_index}.",
                }
            )
        )
        return [], review_events

    normalized_block = ChangeBlock(
        file_path=block.file_path,
        source_path=block.source_path,
        target_path=block.target_path,
        hunk_index=block.hunk_index,
        hunk_header=block.hunk_header,
        block_index=block.block_index,
        before_start=block.before_start,
        before_end=block.before_end,
        after_start=block.after_start,
        after_end=block.after_end,
        before_line_numbers=block.before_line_numbers,
        after_line_numbers=block.after_line_numbers,
        before_lines=cleaned_before,
        after_lines=cleaned_after,
    )
    context_hint = context_hint or {}
    before_node = None
    after_node = None
    if cleaned_before:
        before_node = {
            "code": "\n".join(cleaned_before).strip(),
            "startLine": block.before_start,
            "endLine": block.before_end,
            "focusMethodSignature": context_hint.get("focusMethodSignature"),
            "focusClassName": context_hint.get("focusClassName"),
            "parentControlContext": context_hint.get("parentControlContext"),
        }
    if cleaned_after:
        after_node = {
            "code": "\n".join(cleaned_after).strip(),
            "startLine": block.after_start,
            "endLine": block.after_end,
            "focusMethodSignature": context_hint.get("focusMethodSignature"),
            "focusClassName": context_hint.get("focusClassName"),
            "parentControlContext": context_hint.get("parentControlContext"),
        }
    unit = build_unit_from_pair(
        instance,
        normalized_block,
        before_node,
        after_node,
        "ast_fallback_patch_assisted",
        source_recovery_mode,
        False,
    )
    return [unit], review_events


def process_bug_instance(instance: dict[str, Any], config: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    stage_config = config["ast_unit_stage"]
    review_events: list[dict[str, Any]] = []
    atomic_units: list[dict[str, Any]] = []
    source_bundles: list[dict[str, Any]] = []

    diff_text = str(instance.get("prod_patch_text") or "")
    if not diff_text.strip():
        review_events.append(
            make_ast_review_event(
                {
                    "instance_id": instance.get("instance_id"),
                    "dataset": instance.get("dataset"),
                    "project_id": instance.get("project_id"),
                    "reason": "missing_prod_patch_text",
                    "message": "prod_patch_text is empty at 6.2.",
                }
            )
        )
        return atomic_units, [], review_events

    try:
        change_blocks, repair_reason = parse_patch_blocks_with_repair(diff_text)
    except Exception as exc:
        review_events.append(
            make_ast_review_event(
                {
                    "instance_id": instance.get("instance_id"),
                    "dataset": instance.get("dataset"),
                    "project_id": instance.get("project_id"),
                    "reason": "patch_parse_failed",
                    "message": str(exc),
                }
            )
        )
        return atomic_units, [], review_events
    if repair_reason:
        review_events.append(
            make_ast_review_event(
                {
                    "instance_id": instance.get("instance_id"),
                    "dataset": instance.get("dataset"),
                    "project_id": instance.get("project_id"),
                    "file_path": change_blocks[0].file_path if change_blocks else None,
                    "reason": "patch_parse_repaired",
                    "message": f"prod_patch_text required lenient single-file repair: {repair_reason}",
                }
            )
        )

    if not change_blocks:
        review_events.append(
            make_ast_review_event(
                {
                    "instance_id": instance.get("instance_id"),
                    "dataset": instance.get("dataset"),
                    "project_id": instance.get("project_id"),
                    "reason": "no_parseable_java_change_blocks",
                    "message": "No Java production change block could be recovered from prod_patch_text.",
                }
            )
        )
        return atomic_units, [], review_events

    semantic_blocks: list[ChangeBlock] = []
    for block in change_blocks:
        if bool(stage_config.get("skip_comment_only_blocks", True)) and is_comment_only_block(block.before_lines, block.after_lines):
            review_events.append(
                make_ast_review_event(
                    {
                        "instance_id": instance.get("instance_id"),
                        "dataset": instance.get("dataset"),
                        "project_id": instance.get("project_id"),
                        "file_path": block.file_path,
                        "reason": "comment_only_block",
                        "message": f"Skipped comment-only block h{block.hunk_index}b{block.block_index}.",
                    }
                )
            )
            continue

        cleaned_before = strip_comment_lines(block.before_lines)
        cleaned_after = strip_comment_lines(block.after_lines)
        if not cleaned_before and not cleaned_after:
            review_events.append(
                make_ast_review_event(
                    {
                        "instance_id": instance.get("instance_id"),
                        "dataset": instance.get("dataset"),
                        "project_id": instance.get("project_id"),
                        "file_path": block.file_path,
                        "reason": "comment_only_block",
                        "message": f"Skipped comment-only block h{block.hunk_index}b{block.block_index}.",
                    }
                )
            )
            continue
        if is_formatting_only_change(cleaned_before, cleaned_after):
            review_events.append(
                make_ast_review_event(
                    {
                        "instance_id": instance.get("instance_id"),
                        "dataset": instance.get("dataset"),
                        "project_id": instance.get("project_id"),
                        "file_path": block.file_path,
                        "reason": "formatting_only_block",
                        "message": f"Skipped formatting-only block h{block.hunk_index}b{block.block_index}.",
                    }
                )
            )
            continue
        semantic_blocks.append(block)

    if not semantic_blocks:
        return atomic_units, [], review_events

    if not bool(stage_config.get("source_fetch_enabled", True)):
        review_events.append(
            make_ast_review_event(
                {
                    "instance_id": instance.get("instance_id"),
                    "dataset": instance.get("dataset"),
                    "project_id": instance.get("project_id"),
                    "reason": "source_fetch_disabled",
                    "message": "source_fetch_enabled is false, so 6.2 cannot recover source files.",
                }
            )
        )
        return atomic_units, [], review_events

    dataset = str(instance.get("dataset") or "").strip()
    repo_url = str(instance.get("source_repo_url") or "")
    if dataset != "defects4j" and not repo_url:
        review_events.append(
            make_ast_review_event(
                {
                    "instance_id": instance.get("instance_id"),
                    "dataset": dataset,
                    "project_id": instance.get("project_id"),
                    "reason": "missing_source_repo_url",
                    "message": "source_repo_url is required for 6.2 source recovery.",
                }
            )
        )
        return atomic_units, [], review_events

    blocks_by_file: dict[str, list[ChangeBlock]] = defaultdict(list)
    for block in semantic_blocks:
        blocks_by_file[block.file_path].append(block)

    try:
        recovery_handle = build_source_recovery_handle(instance, config, stage_config)
    except Exception as exc:
        review_events.append(
            make_ast_review_event(
                {
                    "instance_id": instance.get("instance_id"),
                    "dataset": dataset,
                    "project_id": instance.get("project_id"),
                    "reason": "defects4j_source_recovery_failed" if dataset == "defects4j" else "source_recovery_failed",
                    "message": str(exc),
                }
            )
        )
        if bool(stage_config.get("fallback_patch_mode_enabled", True)):
            for file_blocks in blocks_by_file.values():
                for block in file_blocks:
                    fallback_units, fallback_reviews = process_block_fallback(instance, block, "patch_only_unrecovered")
                    atomic_units.extend(fallback_units)
                    review_events.extend(fallback_reviews)
                    for unit in fallback_units:
                        source_bundles.append(
                            {
                                "unit_id": unit["unit_id"],
                                "before_source": "",
                                "after_source": "",
                            }
                        )
        return atomic_units, source_bundles, review_events

    source_recovery_mode = source_recovery_mode_label(recovery_handle)
    java_cache_dir = config["_output_root"] / "cache" / "java_sources"

    for file_path, file_blocks in blocks_by_file.items():
        file_blocks.sort(key=lambda item: (item.hunk_index, item.block_index))
        try:
            buggy_source, fixed_source = recover_file_versions(
                recovery_handle,
                instance,
                file_blocks[0].source_path,
                file_blocks[0].target_path,
            )
        except Exception as exc:
            review_events.append(
                make_ast_review_event(
                    {
                        "instance_id": instance.get("instance_id"),
                        "dataset": instance.get("dataset"),
                        "project_id": instance.get("project_id"),
                        "file_path": file_path,
                        "reason": "source_recovery_failed",
                        "message": str(exc),
                    }
                )
            )
            if bool(stage_config.get("fallback_patch_mode_enabled", True)):
                for block in file_blocks:
                    fallback_units, fallback_reviews = process_block_fallback(instance, block, "patch_only_unrecovered")
                    atomic_units.extend(fallback_units)
                    review_events.extend(fallback_reviews)
                    if fallback_units:
                        source_bundles.append(
                            {
                                "unit_id": fallback_units[0]["unit_id"],
                                "before_source": "",
                                "after_source": "",
                            }
                        )
            continue

        primary_units: list[dict[str, Any]] = []
        fallback_block_specs: list[dict[str, Any]] = []
        primary_reviews: list[dict[str, Any]] = []
        if bool(stage_config.get("primary_ast_enabled", True)):
            try:
                primary_units, primary_reviews, fallback_block_specs = process_file_primary(
                    instance,
                    file_path,
                    file_blocks,
                    buggy_source,
                    fixed_source,
                    java_cache_dir,
                    source_recovery_mode,
                )
            except Exception as exc:
                primary_reviews.append(
                    make_ast_review_event(
                        {
                            "instance_id": instance.get("instance_id"),
                            "dataset": instance.get("dataset"),
                            "project_id": instance.get("project_id"),
                            "file_path": file_path,
                            "reason": "primary_ast_diff_failed",
                            "message": str(exc),
                        }
                    )
                )
                fallback_block_specs = [{"block": block, "reason": "primary_ast_diff_failed"} for block in file_blocks]
        else:
            fallback_block_specs = [{"block": block, "reason": "primary_ast_disabled"} for block in file_blocks]
        review_events.extend(primary_reviews)
        atomic_units.extend(primary_units)
        for unit in primary_units:
            source_bundles.append({"unit_id": unit["unit_id"], "before_source": buggy_source, "after_source": fixed_source})

        if bool(stage_config.get("fallback_patch_mode_enabled", True)):
            for spec in fallback_block_specs:
                block = spec["block"]
                review_events.append(
                    make_ast_review_event(
                        {
                            "instance_id": instance.get("instance_id"),
                            "dataset": instance.get("dataset"),
                            "project_id": instance.get("project_id"),
                            "file_path": file_path,
                            "reason": "fallback_patch_mode_used",
                            "message": f"Fallback mode used for h{block.hunk_index}b{block.block_index}: {spec['reason']}",
                        }
                    )
                )
                fallback_units, fallback_reviews = process_block_fallback(
                    instance,
                    block,
                    source_recovery_mode,
                    spec.get("context_hint"),
                )
                atomic_units.extend(fallback_units)
                review_events.extend(fallback_reviews)
                for unit in fallback_units:
                    source_bundles.append({"unit_id": unit["unit_id"], "before_source": buggy_source, "after_source": fixed_source})

    return atomic_units, source_bundles, review_events


def load_agent_model(agent_config_path: Path) -> str | None:
    try:
        data = json.loads(Path(agent_config_path).read_text(encoding="utf-8"))
        return (((data or {}).get("openai") or {}).get("model"))
    except Exception:
        return None


def build_ast_bug_units(config_path: str | None = None, limit: int | None = None, instance_id: str | None = None) -> dict[str, Any]:
    started = time.perf_counter()
    config = load_config(config_path)
    paths = config["_output_paths"]
    checkpoint_every = max(1, int(config.get("agent_output_checkpoint_every") or 100))
    resume_enabled = bool(config.get("skip_existing_agent_outputs", True))
    bug_instances = read_jsonl(paths["bug_instances"])
    if instance_id:
        bug_instances = [item for item in bug_instances if item.get("instance_id") == instance_id]
    if limit is not None:
        bug_instances = bug_instances[:limit]

    all_atomic_units: list[dict[str, Any]] = read_jsonl_if_exists(paths["ast_atomic_units"]) if resume_enabled else []
    all_final_units: list[dict[str, Any]] = read_jsonl_if_exists(paths["ast_bug_units"]) if resume_enabled else []
    all_review_events: list[dict[str, Any]] = read_jsonl_if_exists(paths["ast_review"]) if resume_enabled else []
    all_candidate_records: list[dict[str, Any]] = read_jsonl_if_exists(paths["ast_partition_candidates"]) if resume_enabled else []
    new_atomic_units: list[dict[str, Any]] = []
    new_final_units: list[dict[str, Any]] = []
    new_review_events: list[dict[str, Any]] = []
    new_candidate_records: list[dict[str, Any]] = []
    agent_usage = {
        "by_mode": {"instance_partition_mode": empty_token_usage()},
        "total": empty_token_usage(),
        "call_counts": {"instance_partition_mode": 0, "total": 0},
    }
    processed_instance_ids: set[str] = set()
    for item in all_candidate_records:
        instance_key = str(item.get("source_instance_id") or "")
        if instance_key:
            processed_instance_ids.add(instance_key)
    for item in all_review_events:
        instance_key = str(item.get("instance_id") or "")
        if instance_key:
            processed_instance_ids.add(instance_key)
    checkpoint_flush_count = 0
    resume_skipped_instance_count = 0
    newly_processed_instance_count = 0

    def flush_checkpoint() -> None:
        nonlocal checkpoint_flush_count
        if not (new_atomic_units or new_final_units or new_review_events or new_candidate_records):
            return
        append_jsonl(paths["ast_atomic_units"], new_atomic_units)
        append_jsonl(paths["ast_bug_units"], new_final_units)
        append_jsonl(paths["ast_review"], new_review_events)
        append_jsonl(paths["ast_partition_candidates"], new_candidate_records)
        new_atomic_units.clear()
        new_final_units.clear()
        new_review_events.clear()
        new_candidate_records.clear()
        checkpoint_flush_count += 1

    instance_progress = ProgressBar("6.2 instance extraction", len(bug_instances))

    for instance_index, instance in enumerate(bug_instances, start=1):
        instance_key = str(instance.get("instance_id") or "")
        if resume_enabled and instance_key and instance_key in processed_instance_ids:
            resume_skipped_instance_count += 1
            instance_progress.update(
                current=instance_index,
                detail=(
                    f"atomic_units={len(all_atomic_units)} "
                    f"final_units={len(all_final_units)} "
                    f"review={len(all_review_events)} "
                    f"resumed={resume_skipped_instance_count}"
                ),
            )
            continue
        raw_atomic_units, source_bundles, review_events = process_bug_instance(instance, config)
        source_bundle_map = {bundle["unit_id"]: bundle for bundle in source_bundles if bundle.get("unit_id")}
        atomic_units, final_units, candidate_records, finalize_reviews, instance_agent_usage = finalize_instance_atomic_units(
            raw_atomic_units,
            source_bundle_map,
            config,
        )
        all_atomic_units.extend(atomic_units)
        all_final_units.extend(final_units)
        all_candidate_records.extend(candidate_records)
        all_review_events.extend(review_events)
        all_review_events.extend(finalize_reviews)
        new_atomic_units.extend(atomic_units)
        new_final_units.extend(final_units)
        new_candidate_records.extend(candidate_records)
        new_review_events.extend(review_events)
        new_review_events.extend(finalize_reviews)
        agent_usage["by_mode"]["instance_partition_mode"] = add_token_usage(
            agent_usage["by_mode"]["instance_partition_mode"],
            (instance_agent_usage.get("by_mode") or {}).get("instance_partition_mode"),
        )
        agent_usage["total"] = add_token_usage(agent_usage["total"], instance_agent_usage.get("total"))
        agent_usage["call_counts"]["instance_partition_mode"] += int(
            ((instance_agent_usage.get("call_counts") or {}).get("instance_partition_mode")) or 0
        )
        agent_usage["call_counts"]["total"] += int(
            ((instance_agent_usage.get("call_counts") or {}).get("total")) or 0
        )
        if instance_key:
            processed_instance_ids.add(instance_key)
        newly_processed_instance_count += 1
        if newly_processed_instance_count % checkpoint_every == 0:
            flush_checkpoint()
        instance_progress.update(
            current=instance_index,
            detail=(
                f"atomic_units={len(all_atomic_units)} "
                f"final_units={len(all_final_units)} "
                f"review={len(all_review_events)} "
                f"resumed={resume_skipped_instance_count}"
            ),
        )
    flush_checkpoint()
    instance_progress.close(detail=f"done atomic_units={len(all_atomic_units)}")

    all_atomic_units.sort(key=lambda item: (item["source_instance_id"], item["file_path"], line_anchor(item)))
    all_final_units.sort(key=lambda item: (item["source_instance_id"], item["file_path"], line_anchor(item), item["unit_kind"]))
    all_review_events.sort(key=lambda item: (str(item.get("reason")), str(item.get("instance_id")), str(item.get("file_path"))))
    all_candidate_records.sort(key=lambda item: (str(item.get("source_instance_id")), str(item.get("file_path")), str(item.get("candidate_id"))))

    write_jsonl(paths["ast_atomic_units"], all_atomic_units)
    write_jsonl(paths["ast_bug_units"], all_final_units)
    write_jsonl(paths["ast_review"], all_review_events)
    write_jsonl(paths["ast_partition_candidates"], all_candidate_records)

    manifest = {
        "generated_at": now_iso(),
        "stage": "6.2_ast_bug_units",
        "timing": {
            "elapsed_seconds": round(time.perf_counter() - started, 3),
        },
        "config_path": rel_to_code(config["_config_path"]),
        "agent_config_path": rel_to_code(config["_agent_config_path"]),
        "agent_usage": agent_usage,
        "input_bug_instances": rel_to_code(paths["bug_instances"]),
        "repo_cache_root": rel_to_code(config["_repo_cache_root"]),
        "run_scope": {
            "instance_id": instance_id,
            "limit": limit,
        },
        "outputs": {
            "ast_atomic_units": rel_to_code(paths["ast_atomic_units"]),
            "ast_bug_units": rel_to_code(paths["ast_bug_units"]),
            "ast_review": rel_to_code(paths["ast_review"]),
            "ast_partition_candidates": rel_to_code(paths["ast_partition_candidates"]),
        },
        "counts": {
            "input_bug_instances": len(bug_instances),
            "newly_processed_instance_count": newly_processed_instance_count,
            "resume_skipped_instance_count": resume_skipped_instance_count,
            "checkpoint_flush_count": checkpoint_flush_count,
            "atomic_unit_count": len(all_atomic_units),
            "final_unit_count": len(all_final_units),
            "review_event_count": len(all_review_events),
            "partition_instance_count": len(all_candidate_records),
            "primary_ast_unit_count": sum(1 for unit in all_atomic_units if unit.get("extraction_mode") == "ast_primary"),
            "fallback_unit_count": sum(1 for unit in all_atomic_units if unit.get("extraction_mode") == "ast_fallback_patch_assisted"),
            "singleton_instance_passthrough_count": sum(1 for item in all_candidate_records if item.get("review_status") == "singleton_passthrough"),
            "reviewed_partition_instance_count": sum(1 for item in all_candidate_records if item.get("review_status") == "reviewed"),
            "validation_fallback_instance_count": sum(1 for item in all_candidate_records if item.get("review_status") == "validation_fallback"),
            "partition_applied_instance_count": sum(1 for item in all_candidate_records if item.get("review_decision") == "partition_applied"),
            "all_singletons_instance_count": sum(1 for item in all_candidate_records if item.get("review_decision") == "all_singletons"),
            "input_too_large_skipped_instance_count": sum(1 for item in all_candidate_records if item.get("review_decision") == "skip_instance"),
            "agent_partitioned_compound_count": sum(1 for item in all_final_units if item.get("merge_strategy") == "agent_partitioned"),
            "skipped_comment_block_count": sum(1 for item in all_review_events if item.get("reason") == "comment_only_block"),
            "skipped_formatting_block_count": sum(1 for item in all_review_events if item.get("reason") == "formatting_only_block"),
            "header_only_atomic_unit_filtered_count": sum(1 for item in all_review_events if item.get("reason") == "header_only_atomic_unit_filtered"),
            "invalid_focus_signature_atomic_unit_filtered_count": sum(1 for item in all_review_events if item.get("reason") == "invalid_focus_signature_atomic_unit_filtered"),
            "deduped_atomic_unit_count": sum(1 for item in all_review_events if item.get("reason") == "primary_atomic_unit_deduped"),
            "nested_atomic_unit_collapsed_count": sum(1 for item in all_review_events if item.get("reason") == "nested_atomic_unit_collapsed"),
            "instance_partition_invalid_response_count": sum(1 for item in all_review_events if item.get("reason") == "instance_partition_invalid_response"),
            "ambiguous_primary_pairing_count": sum(1 for item in all_review_events if item.get("reason") == "primary_node_pairing_ambiguous"),
            "atomic_cap_exceeded_count": sum(1 for item in all_review_events if item.get("reason") == "max_atomic_units_per_file_exceeded"),
            "final_cap_exceeded_count": sum(1 for item in all_review_events if item.get("reason") == "max_final_units_per_instance_exceeded"),
            "instance_partition_input_too_large_count": sum(1 for item in all_review_events if item.get("reason") == "instance_partition_input_too_large"),
        },
        "unit_kind_counts": dict(sorted(Counter(str(item.get("unit_kind")) for item in all_final_units).items())),
        "change_kind_counts": dict(sorted(Counter(str(item.get("change_kind")) for item in all_final_units).items())),
        "review_reason_counts": dict(sorted(Counter(str(item.get("reason")) for item in all_review_events).items())),
        "candidate_status_counts": dict(sorted(Counter(str(item.get("review_status")) for item in all_candidate_records).items())),
    }
    write_json(paths["ast_manifest"], manifest)
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description="Build strict section 6.2 AST-based minimal bug units from bug_instances.")
    parser.add_argument("--config", dest="config_path", default=None)
    parser.add_argument("--limit", dest="limit", type=int, default=None)
    parser.add_argument("--instance-id", dest="instance_id", default=None)
    args = parser.parse_args()
    manifest = build_ast_bug_units(args.config_path, args.limit, args.instance_id)
    print(f"input_bug_instances={manifest['counts']['input_bug_instances']}")
    print(f"atomic_unit_count={manifest['counts']['atomic_unit_count']}")
    print(f"final_unit_count={manifest['counts']['final_unit_count']}")
    print(f"review_event_count={manifest['counts']['review_event_count']}")
    print(f"partition_instance_count={manifest['counts']['partition_instance_count']}")
    return 0

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from unidiff import PatchSet


CODE_ROOT = Path(__file__).resolve().parent.parent
SUPPORT_ROOT = Path(__file__).resolve().parent
OFFLINE_DATA = CODE_ROOT / "offline_data"
DEFAULT_OUTPUT_ROOT = CODE_ROOT / "output"
DEFAULT_NORMALIZED_PATH = Path(os.environ.get(
    "KITE_DEFECTS4J_RECORDS", CODE_ROOT / "benchmarks" / "defects4j_records.jsonl"
)).expanduser()
SKILL_LIBRARY_V2_ROOT = CODE_ROOT / "skill_library_v2"
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))
if str(SKILL_LIBRARY_V2_ROOT) not in sys.path:
    sys.path.insert(0, str(SKILL_LIBRARY_V2_ROOT))

from common import ensure_dir, git_run, now_iso, read_git_file, read_jsonl, stable_id, unique_list, write_json, write_jsonl
from schemas import normalize_bug_instance_record
from ast_bug_units_strict_impl import (
    build_source_recovery_handle,
    ensure_defects4j_checkout,
    normalize_local_source_path,
    parse_patch_blocks_with_repair,
    read_defects4j_svn_file,
    read_local_source_file,
    recover_file_versions,
    resolve_defects4j_command,
    resolve_defects4j_project_dir,
)
from java_ast_primary import run_source_index


CONTROL_KEYWORDS = {
    "if",
    "for",
    "while",
    "switch",
    "catch",
    "return",
    "throw",
    "new",
    "assert",
    "case",
    "do",
    "else",
    "super",
    "this",
    "try",
    "synchronized",
}
METHOD_MODIFIERS = {
    "public",
    "protected",
    "private",
    "static",
    "final",
    "synchronized",
    "abstract",
    "native",
    "default",
    "strictfp",
}
CLASS_DECL_RE = re.compile(
    r"^\s*(?:(?:public|protected|private|static|abstract|final|strictfp)\s+)*(class|interface|enum)\s+([A-Za-z_][A-Za-z0-9_]*)\b"
)
IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
METHOD_CALL_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(")
RECEIVER_METHOD_CALL_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\.\s*([A-Za-z_][A-Za-z0-9_]*)\s*\(")
LOCAL_VAR_RE = re.compile(
    r"(?:final\s+)?(?:[A-Za-z_][A-Za-z0-9_<>\[\],.?]+\s+)+([A-Za-z_][A-Za-z0-9_]*)\s*(?:=|;)"
)
CONSTANT_RE = re.compile(r"\b[A-Z][A-Z0-9_]{2,}\b")
FIELD_DECL_RE = re.compile(
    r"^(?:(?:public|protected|private|static|final|transient|volatile)\s+)+[\w<>\[\], ?.]+\s+([A-Za-z_][A-Za-z0-9_]*)\s*(?:=.*)?;$"
)
IMPORT_DECL_RE = re.compile(r"^\s*import\s+([A-Za-z0-9_.*]+)\s*;\s*$")
FIELD_TYPE_DECL_RE = re.compile(
    r"^\s*(?:(?:public|protected|private|static|final|transient|volatile)\s+)+([A-Za-z_][A-Za-z0-9_<>,.? \[\]]*)\s+([A-Za-z_][A-Za-z0-9_]*)\s*(?:=|;)"
)
FIELD_DECL_NAMES_RE = re.compile(
    r"^\s*(?:(?:public|protected|private|static|final|transient|volatile)\s+)+[A-Za-z_][A-Za-z0-9_<>,.? \[\]]*\s+(.+?);?\s*$"
)
README_CANDIDATES = [
    "README.md",
    "README.txt",
    "README",
    "readme.md",
    "docs/README.md",
]
JAVA_HOME_CANDIDATES = [
    Path(r"C:\Program Files\Java"),
    Path(r"C:\Program Files\Eclipse Adoptium"),
    Path(r"C:\Program Files\AdoptOpenJDK"),
]
JAVA_SIMPLE_TYPE_NAMES = {
    "String",
    "Object",
    "Class",
    "Integer",
    "Long",
    "Boolean",
    "Double",
    "Float",
    "Short",
    "Byte",
    "Character",
    "List",
    "ArrayList",
    "LinkedList",
    "Set",
    "HashSet",
    "Map",
    "HashMap",
    "Iterator",
    "Collection",
    "Collections",
}


@dataclass
class ClassSpan:
    class_name: str
    start_line: int
    end_line: int


@dataclass
class MethodSpan:
    class_name: str
    method_name: str
    method_signature: str
    return_type: str
    start_line: int
    end_line: int
    body_text: str
    parameter_names: list[str]
    local_variable_names: list[str]
    direct_method_calls: list[str]
    direct_constant_refs: list[str]
    direct_field_refs: list[str]
    is_test_method: bool


TEST_CONTEXT_POLICY = "fixed_source_without_trigger_files.v1"
RUNTIME_ALLOWED_CONTEXT_ROLES = {
    "target_method",
    "target_class_scope",
    "sibling_method",
    "cross_class_method",
    "relevant_test",
    "readme_text",
}
RUNTIME_ALLOWED_TEXT_ROLES = {
    "readme_text",
}
RUNTIME_ALLOWED_RELATION_TYPES = {
    "CALLS",
    "DECLARES",
    "CONTAINS",
    "HAS_TEXT",
    "NEXT_CHUNK",
    "SAME_CLASS",
    "SAME_FILE",
    "TESTS",
    "TESTED_BY",
    "USES_TYPE",
}
RUNTIME_ALLOWED_FILE_KINDS = {
    "prod_source",
    "test_source",
    "doc",
}
RUNTIME_METHOD_SYMBOL_KINDS = {
    "method",
}


def compact_ws(text: str | None) -> str:
    if not text:
        return ""
    return re.sub(r"\s+", " ", text).strip()


def normalize_patch_path(path_value: str | None) -> str:
    if not path_value:
        return ""
    normalized = path_value.strip()
    if normalized.startswith("a/") or normalized.startswith("b/"):
        normalized = normalized[2:]
    return normalized.replace("\\", "/")


def load_json_if_exists(path: Path) -> Any:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def context_paths(output_root: Path) -> dict[str, Path]:
    base = output_root.resolve()
    return {
        "root": base,
        "manifest_dir": base / "_manifests",
        "instance_manifest": base / "_manifests" / "instance_records.jsonl",
        "cache_dir": base / "_cache",
    }


def instance_id_slug(instance_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", instance_id).strip("_")


def instance_dir(output_root: Path, instance_id: str) -> Path:
    return context_paths(output_root)["root"] / instance_id_slug(instance_id)


def runtime_dir(output_root: Path, instance_id: str) -> Path:
    return instance_dir(output_root, instance_id) / "runtime"


def context_storage_dir(output_root: Path, instance_id: str) -> Path:
    return instance_dir(output_root, instance_id) / "context_storage"


def runtime_context_storage_dir(output_root: Path, instance_id: str) -> Path:
    return runtime_dir(output_root, instance_id) / "context_storage"


def instance_record_path(output_root: Path, instance_id: str) -> Path:
    return instance_dir(output_root, instance_id) / "instance_record.json"


def runtime_instance_path(output_root: Path, instance_id: str) -> Path:
    return runtime_dir(output_root, instance_id) / "runtime_instance.json"


def method_target_units_path(output_root: Path, instance_id: str) -> Path:
    return runtime_dir(output_root, instance_id) / "method_target_units.json"


def class_method_info_path(output_root: Path, instance_id: str) -> Path:
    return instance_dir(output_root, instance_id) / "class_method_info.json"


def runtime_class_method_info_path(output_root: Path, instance_id: str) -> Path:
    return runtime_dir(output_root, instance_id) / "class_method_info.json"


def repo_context_index_path(output_root: Path, instance_id: str) -> Path:
    return context_storage_dir(output_root, instance_id) / "repo_context_index.json"


def runtime_repo_context_index_path(output_root: Path, instance_id: str) -> Path:
    return runtime_context_storage_dir(output_root, instance_id) / "repo_context_index.json"


def context_units_path(output_root: Path, instance_id: str) -> Path:
    return context_storage_dir(output_root, instance_id) / "context_units.json"


def runtime_context_units_path(output_root: Path, instance_id: str) -> Path:
    return runtime_context_storage_dir(output_root, instance_id) / "context_units.json"


def working_memory_path(output_root: Path, instance_id: str) -> Path:
    return context_storage_dir(output_root, instance_id) / "working_memory.json"


def runtime_working_memory_path(output_root: Path, instance_id: str) -> Path:
    return runtime_context_storage_dir(output_root, instance_id) / "working_memory.json"


def retrieval_output_path(output_root: Path, instance_id: str, purpose: str) -> Path:
    safe_purpose = re.sub(r"[^A-Za-z0-9_.-]+", "_", compact_ws(purpose) or "retrieval")
    stamp = now_iso().replace(":", "-")
    return context_storage_dir(output_root, instance_id) / "retrievals" / f"{safe_purpose}__{stamp}.json"


def runtime_retrieval_output_path(output_root: Path, instance_id: str, purpose: str) -> Path:
    safe_purpose = re.sub(r"[^A-Za-z0-9_.-]+", "_", compact_ws(purpose) or "retrieval")
    stamp = now_iso().replace(":", "-")
    return runtime_context_storage_dir(output_root, instance_id) / "retrievals" / f"{safe_purpose}__{stamp}.json"


def default_normalized_paths(extra_paths: list[str] | None = None) -> list[Path]:
    paths = [DEFAULT_NORMALIZED_PATH]
    for extra in extra_paths or []:
        candidate = Path(extra)
        if not candidate.is_absolute():
            candidate = (CODE_ROOT / candidate).resolve()
        if candidate.exists():
            paths.append(candidate)
    unique_paths: list[Path] = []
    seen: set[str] = set()
    for path in paths:
        key = str(path.resolve()).lower()
        if key in seen or not path.exists():
            continue
        seen.add(key)
        unique_paths.append(path)
    return unique_paths


def load_normalized_instance_map(extra_paths: list[str] | None = None) -> dict[str, dict[str, Any]]:
    records_by_id: dict[str, dict[str, Any]] = {}
    for path in default_normalized_paths(extra_paths):
        for raw_record in read_jsonl(path):
            if str(raw_record.get("dataset") or "") != "defects4j":
                continue
            record = normalize_bug_instance_record(raw_record)
            instance_id = str(record.get("instance_id") or "").strip()
            if not instance_id or instance_id in records_by_id:
                continue
            record["_normalized_source_path"] = str(path.resolve())
            records_by_id[instance_id] = record
    return records_by_id


def select_instances(
    instance_map: dict[str, dict[str, Any]],
    *,
    instance_id: str | None = None,
    project_id: str | None = None,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    selected = list(instance_map.values())
    if instance_id:
        selected = [record for record in selected if record.get("instance_id") == instance_id]
    if project_id:
        selected = [record for record in selected if record.get("project_id") == project_id]
    selected.sort(key=lambda item: str(item.get("instance_id") or ""))
    if limit is not None:
        selected = selected[: max(int(limit), 0)]
    return selected


def parse_bug_id(record: dict[str, Any]) -> str:
    raw_value = str(record.get("dataset_bug_id") or "").strip()
    match = re.search(r"\d+", raw_value)
    return match.group(0) if match else raw_value


def _framework_project_dir_candidates(raw_path: str, project_id: str, env_defects4j_root: str) -> list[Path]:
    candidates: list[Path] = []

    def _push(path_like: Path | None) -> None:
        if path_like is None:
            return
        try:
            candidate = path_like.resolve()
        except Exception:
            candidate = path_like
        if candidate not in candidates:
            candidates.append(candidate)

    raw = str(raw_path or "").strip().replace("\\", "/")
    if raw:
        _push(Path(raw))
        _push(CODE_ROOT / raw)
        if "/framework/projects/" in raw:
            suffix = raw.split("/framework/projects/", 1)[1].strip("/")
            if env_defects4j_root:
                _push(Path(env_defects4j_root) / "framework" / "projects" / suffix)
            _push(Path(os.environ.get("BUGFORGE_DEFECTS4J_ROOT", "external/defects4j")) / 'framework' / 'projects' / suffix)
        if raw.startswith("datasets/defects4j/"):
            suffix = raw[len("datasets/defects4j/"):].strip("/")
            if env_defects4j_root:
                _push(Path(env_defects4j_root) / suffix)
            _push(Path(os.environ.get("BUGFORGE_DEFECTS4J_ROOT", "external/defects4j")) / suffix)
    if project_id:
        if env_defects4j_root:
            _push(Path(env_defects4j_root) / "framework" / "projects" / project_id)
        _push(Path(os.environ.get("BUGFORGE_DEFECTS4J_ROOT", "external/defects4j")) / 'framework' / 'projects' / project_id)
    _push(OFFLINE_DATA / "dataset" / "defects4j" / "framework" / "projects" / project_id)
    return candidates


def resolve_framework_project_dir(record: dict[str, Any]) -> Path:
    raw_path = str(record.get("local_dataset_path") or "").strip()
    project_id = str(record.get("project_id") or "").strip()
    env_defects4j_root = (
        str(os.environ.get("BUGFORGE_DEFECTS4J_ROOT") or "").strip()
        or str(os.environ.get("DEFECTS4J_ROOT") or "").strip()
        or str(os.environ.get("DEFECTS4J_HOME") or "").strip()
    )
    for candidate in _framework_project_dir_candidates(raw_path, project_id, env_defects4j_root):
        if candidate.exists():
            return candidate.resolve()
    if raw_path:
        stage_config = {"defects4j_root": env_defects4j_root}
        resolved = resolve_defects4j_project_dir(record, stage_config)
        if resolved is not None and resolved.exists():
            return resolved.resolve()
    raise FileNotFoundError(f"Unable to resolve framework project dir for {record.get('instance_id')}")

def load_active_bug_row(project_dir: Path, bug_id: str) -> dict[str, str]:
    csv_path = project_dir / "active-bugs.csv"
    if not csv_path.exists():
        return {}
    with csv_path.open("r", encoding="utf-8", errors="replace", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            if str(row.get("bug.id") or "").strip() == str(bug_id):
                return {key: str(value or "").strip() for key, value in row.items()}
    return {}


def load_dir_layout(project_dir: Path) -> dict[str, dict[str, str]]:
    layout_path = project_dir / "dir-layout.csv"
    mapping: dict[str, dict[str, str]] = {}
    if not layout_path.exists():
        return mapping
    for raw_line in layout_path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = [part.strip() for part in line.split(",")]
        if len(parts) < 3:
            continue
        mapping[parts[0]] = {"src_root": parts[1].replace("\\", "/"), "test_root": parts[2].replace("\\", "/")}
    return mapping


def layout_for_commit(project_dir: Path, commit: str) -> dict[str, str]:
    layout = load_dir_layout(project_dir)
    return layout.get(commit) or {"src_root": "src/main/java", "test_root": "src/test/java"}


def class_name_to_java_path(class_name: str, root_dir: str) -> str:
    normalized_root = normalize_local_source_path(root_dir)
    if not class_name:
        return ""
    path = class_name.replace(".", "/") + ".java"
    if normalized_root:
        return f"{normalized_root}/{path}"
    return path


def simple_java_type_name(type_name: str) -> str:
    token = compact_ws(type_name)
    if not token:
        return ""
    token = re.sub(r"<.*?>", "", token)
    token = token.replace("[]", "").replace("...", "")
    if "." in token:
        token = token.rsplit(".", 1)[-1]
    return token.strip()


def source_import_map(source_text: str) -> dict[str, str]:
    result: dict[str, str] = {}
    for raw_line in source_text.splitlines():
        match = IMPORT_DECL_RE.match(raw_line)
        if not match:
            continue
        fqcn = match.group(1).strip()
        if fqcn.endswith(".*"):
            continue
        result[fqcn.rsplit(".", 1)[-1]] = fqcn
    return result


def split_parameter_blob(param_blob: str) -> list[str]:
    result: list[str] = []
    current: list[str] = []
    depth = 0
    for ch in str(param_blob or ""):
        if ch == "<":
            depth += 1
        elif ch == ">" and depth > 0:
            depth -= 1
        elif ch == "," and depth == 0:
            token = "".join(current).strip()
            if token:
                result.append(token)
            current = []
            continue
        current.append(ch)
    token = "".join(current).strip()
    if token:
        result.append(token)
    return result


def parameter_type_map_from_signature(method_signature: str) -> dict[str, str]:
    left = str(method_signature or "").find("(")
    right = str(method_signature or "").rfind(")")
    if left < 0 or right <= left:
        return {}
    result: dict[str, str] = {}
    for raw_param in split_parameter_blob(str(method_signature or "")[left + 1 : right]):
        token = re.sub(r"@\w+(?:\([^)]*\))?\s*", "", raw_param).strip()
        token = re.sub(r"\bfinal\b\s*", "", token).strip()
        parts = token.split()
        if len(parts) < 2:
            continue
        result[parts[-1].strip()] = " ".join(parts[:-1]).strip()
    return result


def field_type_map_from_source(source_text: str) -> dict[str, str]:
    result: dict[str, str] = {}
    for raw_line in str(source_text or "").splitlines():
        if "(" in raw_line or ")" in raw_line:
            continue
        match = FIELD_TYPE_DECL_RE.match(raw_line)
        if not match:
            continue
        type_name = compact_ws(match.group(1))
        field_name = compact_ws(match.group(2))
        if type_name and field_name:
            result[field_name] = type_name
    return result


def strip_inline_java_comment(line: str) -> str:
    text = str(line or "")
    if "//" in text:
        text = text.split("//", 1)[0]
    return text.strip()


def extract_field_names_from_declaration_line(line: str) -> list[str]:
    text = strip_inline_java_comment(line)
    if not text:
        return []
    first_paren = min([idx for idx in [text.find("("), text.find(")")] if idx >= 0] or [-1])
    assign_pos = text.find("=")
    semicolon_pos = text.find(";")
    declaration_end = assign_pos if assign_pos >= 0 else semicolon_pos
    if first_paren >= 0 and (declaration_end < 0 or first_paren < declaration_end):
        return []
    first_match = FIELD_TYPE_DECL_RE.match(text)
    if not first_match:
        return []
    names: list[str] = [compact_ws(first_match.group(2))]
    declaration_tail = text[first_match.end(2) :]
    if "," in declaration_tail:
        for raw_decl in split_parameter_blob(declaration_tail):
            if raw_decl.lstrip().startswith(","):
                raw_decl = raw_decl.lstrip()[1:]
            left = raw_decl.split("=", 1)[0].strip().strip(",;")
            left = left.replace("[]", " ").replace("...", " ")
            tokens = IDENT_RE.findall(left)
            if tokens:
                names.append(tokens[-1])
    return unique_list([name for name in names if name and name not in METHOD_MODIFIERS and name not in CONTROL_KEYWORDS])


def extract_patch_field_names(block: Any) -> list[str]:
    names: list[str] = []
    for raw_line in list(getattr(block, "before_lines", []) or []) + list(getattr(block, "after_lines", []) or []):
        for field_name in extract_field_names_from_declaration_line(str(raw_line)):
            if field_name not in names:
                names.append(field_name)
    return names


def extract_patch_field_names_for_class(
    blocks: list[Any],
    *,
    file_path: str,
    class_info: dict[str, Any],
) -> list[str]:
    start_line = int(class_info.get("startLine") or 0)
    end_line = int(class_info.get("endLine") or start_line)
    names: list[str] = []
    for block in blocks:
        if str(getattr(block, "file_path", "") or "") != file_path:
            continue
        anchor_lines = [
            int(line)
            for line in list(getattr(block, "after_line_numbers", []) or []) + list(getattr(block, "before_line_numbers", []) or [])
            if line is not None
        ]
        if anchor_lines and start_line and end_line and not any(start_line <= line <= end_line for line in anchor_lines):
            continue
        for field_name in extract_patch_field_names(block):
            if field_name not in names:
                names.append(field_name)
    return names


def patch_line_hit_score(source_text: str, changed_lines: list[str]) -> int:
    normalized_source = "\n".join(compact_ws(line) for line in str(source_text or "").splitlines())
    score = 0
    for raw_line in changed_lines:
        token = compact_ws(raw_line)
        if not token or token in {"{", "}"}:
            continue
        if token in normalized_source:
            score += 1
    return score


def orient_recovered_sources_by_patch(source_a: str, source_b: str, blocks: list[Any]) -> tuple[str, str, str]:
    before_lines: list[str] = []
    after_lines: list[str] = []
    for block in blocks:
        before_lines.extend(str(line) for line in getattr(block, "before_lines", []) or [])
        after_lines.extend(str(line) for line in getattr(block, "after_lines", []) or [])
    a_before = patch_line_hit_score(source_a, before_lines)
    a_after = patch_line_hit_score(source_a, after_lines)
    b_before = patch_line_hit_score(source_b, before_lines)
    b_after = patch_line_hit_score(source_b, after_lines)
    as_recovered_score = a_before + b_after
    swapped_score = b_before + a_after
    if swapped_score > as_recovered_score:
        return source_b, source_a, "swapped_to_patch_before_after"
    return source_a, source_b, "as_recovered"


def strip_java_comments(source_text: str) -> str:
    text = re.sub(r"/\*.*?\*/", " ", str(source_text or ""), flags=re.DOTALL)
    text = re.sub(r"//.*", " ", text)
    return text


def strip_java_comments_preserve_lines(source_text: str) -> str:
    text = str(source_text or "")
    if not text:
        return ""

    result: list[str] = []
    index = 0
    in_line_comment = False
    in_block_comment = False
    in_string = False
    in_char = False
    escaped = False

    while index < len(text):
        char = text[index]
        nxt = text[index + 1] if index + 1 < len(text) else ""

        if in_line_comment:
            if char == "\n":
                in_line_comment = False
                result.append(char)
            index += 1
            continue

        if in_block_comment:
            if char == "\n":
                result.append(char)
            elif char == "*" and nxt == "/":
                in_block_comment = False
                index += 2
                continue
            index += 1
            continue

        if in_string:
            result.append(char)
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            index += 1
            continue

        if in_char:
            result.append(char)
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == "'":
                in_char = False
            index += 1
            continue

        if char == "/" and nxt == "/":
            in_line_comment = True
            index += 2
            continue

        if char == "/" and nxt == "*":
            in_block_comment = True
            index += 2
            continue

        if char == '"':
            in_string = True
            result.append(char)
            index += 1
            continue

        if char == "'":
            in_char = True
            result.append(char)
            index += 1
            continue

        result.append(char)
        index += 1

    return "".join(result)


def java_identifier_references(source_text: str, identifier: str) -> bool:
    token = compact_ws(identifier)
    if not token:
        return False
    code_text = strip_java_comments(source_text)
    return bool(re.search(rf"(?<![A-Za-z0-9_]){re.escape(token)}(?![A-Za-z0-9_])", code_text))


def receiver_method_calls_from_text(source_text: str) -> dict[str, list[str]]:
    grouped: dict[str, list[str]] = {}
    for receiver_name, method_name in RECEIVER_METHOD_CALL_RE.findall(str(source_text or "")):
        calls = grouped.setdefault(receiver_name, [])
        if method_name not in calls:
            calls.append(method_name)
    return grouped


def resolve_java_type_fqcn(type_name: str, import_map: dict[str, str], package_name: str) -> str:
    token = compact_ws(type_name)
    if not token:
        return ""
    token = re.sub(r"<.*?>", "", token)
    token = token.replace("[]", "").replace("...", "")
    simple_name = simple_java_type_name(token)
    if not simple_name or simple_name in JAVA_SIMPLE_TYPE_NAMES:
        return ""
    if "." in token:
        return token
    if simple_name in import_map:
        return import_map[simple_name]
    if package_name:
        return f"{package_name}.{simple_name}"
    return simple_name


def load_text_if_exists(path: Path) -> str:
    if not path.exists():
        return ""
    return path.read_text(encoding="utf-8", errors="replace")


def extract_java_package(source_text: str) -> str:
    for raw_line in source_text.splitlines():
        stripped = raw_line.strip()
        if stripped.startswith("package ") and stripped.endswith(";"):
            return stripped[len("package ") : -1].strip()
    return ""


def parse_trigger_selector(raw_selector: str) -> dict[str, Any]:
    selector = compact_ws(raw_selector)
    if selector.startswith("--- "):
        selector = selector[4:].strip()
    class_name, method_name = selector, ""
    if "::" in selector:
        class_name, method_name = selector.split("::", 1)
    return {
        "raw_selector": compact_ws(raw_selector),
        "selector": selector,
        "class_name": compact_ws(class_name),
        "method_name": compact_ws(method_name),
    }


def load_framework_sidecars(record: dict[str, Any]) -> dict[str, Any]:
    project_dir = resolve_framework_project_dir(record)
    bug_id = parse_bug_id(record)
    modified_classes_path = project_dir / "modified_classes" / f"{bug_id}.src"
    prod_patch_path = project_dir / "patches" / f"{bug_id}.src.patch"
    build_xml_candidates = sorted(project_dir.glob("*.build.xml"))
    build_xml_path = build_xml_candidates[0] if build_xml_candidates else None
    modified_classes = [line.strip() for line in load_text_if_exists(modified_classes_path).splitlines() if line.strip()]
    return {
        "project_dir": project_dir,
        "bug_id": bug_id,
        "active_bug_row": load_active_bug_row(project_dir, bug_id),
        "modified_classes": modified_classes,
        "prod_patch_text": load_text_if_exists(prod_patch_path),
        "build_xml_path": str(build_xml_path.resolve()) if build_xml_path else None,
        "build_xml_text": load_text_if_exists(build_xml_path) if build_xml_path else "",
        "project_dir_layout": layout_for_commit(project_dir, str(record.get("fixed_commit") or "")),
        "project_dir_path": str(project_dir.resolve()),
    }


def make_stage_config() -> dict[str, Any]:
    return {
        "defects4j_root": (
            str(os.environ.get("BUGFORGE_DEFECTS4J_ROOT") or "").strip()
            or str(os.environ.get("DEFECTS4J_ROOT") or "").strip()
            or str(os.environ.get("DEFECTS4J_HOME") or "").strip()
        )
    }


def make_recovery_config(output_root: Path) -> dict[str, Any]:
    paths = context_paths(output_root)
    return {"_output_root": output_root.resolve(), "_repo_cache_root": paths["cache_dir"] / "repos"}


def defects4j_fixed_checkout_dir(output_root: Path, record: dict[str, Any]) -> Path:
    project_id = str(record.get("project_id") or "project")
    bug_id = parse_bug_id(record) or "bug"
    return context_paths(output_root)["cache_dir"] / "defects4j_fixed_checkouts" / f"{project_id}_{bug_id}f"


def materialize_defects4j_fixed_checkout(record: dict[str, Any], output_root: Path) -> Path | None:
    try:
        framework_project_dir = resolve_framework_project_dir(record)
        command = resolve_defects4j_command(framework_project_dir, make_stage_config())
        if not command:
            return None
        return ensure_defects4j_checkout(
            command=command,
            stage_config=make_stage_config(),
            project_id=str(record.get("project_id") or ""),
            bug_token=parse_bug_id(record),
            version_suffix="f",
            checkout_dir=defects4j_fixed_checkout_dir(output_root, record),
        )
    except Exception:
        return None


def read_defects4j_fixed_checkout_file(record: dict[str, Any], file_path: str, output_root: Path) -> str:
    normalized = normalize_local_source_path(file_path)
    if not normalized:
        return ""
    checkout_dir = materialize_defects4j_fixed_checkout(record, output_root)
    if checkout_dir is None:
        return ""
    return read_local_source_file(checkout_dir, normalized)


def overlay_prod_sources_with_defects4j_fixed_checkout(
    record: dict[str, Any],
    prod_sources: dict[str, dict[str, Any]],
    *,
    output_root: Path,
    prefer_ast: bool,
) -> dict[str, dict[str, Any]]:
    if not prod_sources:
        return prod_sources
    cache_dir = context_paths(output_root)["cache_dir"] / "source_index"
    ensure_dir(cache_dir)
    overlaid: dict[str, dict[str, Any]] = {}
    for file_path, snapshot in prod_sources.items():
        next_snapshot = dict(snapshot)
        fixed_source = ""
        try:
            fixed_source = read_defects4j_fixed_checkout_file(record, file_path, output_root)
        except Exception as exc:
            next_snapshot.setdefault("fixed_checkout_overlay_warnings", []).append(str(exc))
        if compact_ws(fixed_source):
            before_source = str(next_snapshot.get("before_source") or "")
            before_index = next_snapshot.get("before_index") or {"classes": [], "parseMode": "heuristic"}
            _unused_before_index, fixed_index, parse_meta = build_source_indices(
                "",
                fixed_source,
                file_path,
                is_test_file=False,
                prefer_ast=prefer_ast,
                cache_dir=cache_dir,
            )
            next_snapshot.update(
                {
                    "before_source": before_source,
                    "after_source": fixed_source,
                    "before_index": before_index,
                    "after_index": fixed_index,
                    "fixed_checkout_overlay": True,
                    "fixed_checkout_parse_meta": parse_meta,
                }
            )
        else:
            next_snapshot.setdefault("fixed_checkout_overlay", False)
        overlaid[file_path] = next_snapshot
    return overlaid


def read_instance_file(recovery_handle: Any, record: dict[str, Any], file_path: str, version: str = "fixed") -> str:
    normalized = normalize_local_source_path(file_path)
    if not normalized:
        return ""
    commit = str(record.get("fixed_commit") if version == "fixed" else record.get("buggy_commit") or "").strip()
    if not commit and recovery_handle.mode == "git":
        return ""
    if recovery_handle.mode == "git":
        return read_git_file(recovery_handle.repo_dir, commit, normalized)
    if recovery_handle.mode == "defects4j_checkout":
        root = recovery_handle.fixed_root if version == "fixed" else recovery_handle.buggy_root
        if root is None:
            return ""
        return read_local_source_file(root, normalized)
    if recovery_handle.mode == "defects4j_svn":
        if not recovery_handle.defects4j_svn_command or not recovery_handle.defects4j_svn_url:
            return ""
        return read_defects4j_svn_file(recovery_handle.defects4j_svn_command, recovery_handle.defects4j_svn_url, commit, normalized)
    return ""


def try_read_repo_readme(recovery_handle: Any, record: dict[str, Any]) -> dict[str, Any] | None:
    for candidate in README_CANDIDATES:
        try:
            text = read_instance_file(recovery_handle, record, candidate, version="fixed")
        except Exception:
            continue
        if compact_ws(text):
            return {"file_path": candidate.replace("\\", "/"), "text": text}
    return None


def load_trigger_selectors(project_dir: Path, bug_id: str) -> list[dict[str, Any]]:
    """Read Defects4J selectors in isolation. Never add them to a context record."""
    if not bug_id.isdigit():
        return []
    path = project_dir / "trigger_tests" / bug_id
    if not path.is_file():
        return []
    headers = [
        line.strip() for line in load_text_if_exists(path).splitlines()
        if line.strip().startswith("---")
    ]
    if not headers or any(not line.startswith("--- ") for line in headers):
        return []
    return [parse_trigger_selector(line) for line in headers]


def fixed_test_sources(
    checkout: Path | None,
    test_root: str,
    target_files: list[str],
    excluded_tests: list[dict[str, Any]],
) -> Iterable[tuple[str, str]]:
    """Find related tests by production class references in the fixed tree only.

    Exclude entire files before indexing, including class context and helper
    methods. A method-name veto also covers inherited and parameterized tests.
    Without usable exclusions, provide no test context.
    """
    if not checkout or not excluded_tests:
        return
    blocked = set()
    for entry in excluded_tests:
        owner = str(entry.get("class_name") or "").rsplit(".", 1)[-1].split("$", 1)[0]
        method = re.split(r"[\[(]", str(entry.get("method_name") or ""), maxsplit=1)[0]
        if not owner.isidentifier() or (method and not method.replace("$", "_").isidentifier()):
            return
        blocked.add(owner)
        if method:
            blocked.add(method)
    classes = {Path(name).stem for name in target_files if name.endswith(".java")}
    checkout = checkout.resolve()
    directory = (checkout / test_root).resolve()
    if not classes or not directory.is_relative_to(checkout) or directory == checkout or not directory.is_dir():
        return
    for path in sorted(directory.rglob("*.java")):
        if path.stem in blocked or path.is_symlink() or not path.resolve().is_relative_to(directory):
            continue
        source = path.read_text(encoding="utf-8", errors="replace")
        if not any(cls in source for cls in classes):
            continue
        names = set(re.findall(r"[\w$]+", source))
        if blocked.isdisjoint(names) and not classes.isdisjoint(names):
            yield path.relative_to(checkout).as_posix(), source


def serialize_change_block(block: Any) -> dict[str, Any]:
    return {
        "file_path": block.file_path,
        "source_path": block.source_path,
        "target_path": block.target_path,
        "hunk_index": int(block.hunk_index),
        "block_index": int(block.block_index),
        "hunk_header": block.hunk_header,
        "before_start": block.before_start,
        "before_end": block.before_end,
        "after_start": block.after_start,
        "after_end": block.after_end,
        "before_line_numbers": list(block.before_line_numbers),
        "after_line_numbers": list(block.after_line_numbers),
        "before_lines": list(block.before_lines),
        "after_lines": list(block.after_lines),
    }


def parse_patch_file_summaries(diff_text: str) -> list[dict[str, Any]]:
    if not compact_ws(diff_text):
        return []
    try:
        patch = PatchSet(diff_text)
    except Exception:
        return []
    results: list[dict[str, Any]] = []
    for file_patch in patch:
        source_path = normalize_patch_path(file_patch.source_file)
        target_path = normalize_patch_path(file_patch.target_file)
        hunks: list[dict[str, Any]] = []
        for index, hunk in enumerate(file_patch, start=1):
            hunks.append(
                {
                    "hunk_index": index,
                    "source_start": hunk.source_start,
                    "source_length": hunk.source_length,
                    "target_start": hunk.target_start,
                    "target_length": hunk.target_length,
                    "section_header": compact_ws(getattr(hunk, "section_header", "") or ""),
                }
            )
        results.append(
            {
                "source_path": source_path,
                "target_path": target_path,
                "file_path": target_path or source_path,
                "hunks": hunks,
            }
        )
    return results


def strip_comment_lines(lines: list[str]) -> list[str]:
    return [line for line in lines if not compact_ws(line).startswith("//")]


def extract_line_span(source_text: str, start_line: int | None, end_line: int | None, *, with_numbers: bool = False) -> str:
    if not source_text:
        return ""
    lines = source_text.splitlines()
    if not lines:
        return ""
    start = max(int(start_line or 1), 1)
    end = min(int(end_line or start), len(lines))
    if end < start:
        return ""
    selected: list[str] = []
    for line_no in range(start, end + 1):
        text = lines[line_no - 1]
        selected.append(f"{line_no}: {text}" if with_numbers else text)
    return "\n".join(selected).strip()


def extract_window(source_text: str, center_start: int | None, center_end: int | None, window: int = 4) -> str:
    if not source_text:
        return ""
    start = max((center_start or center_end or 1) - window, 1)
    end = (center_end or center_start or start) + window
    return extract_line_span(source_text, start, end, with_numbers=True)


def find_block_end(lines: list[str], open_index: int) -> int:
    balance = 0
    seen_open = False
    for idx in range(open_index, len(lines)):
        line = lines[idx]
        balance += line.count("{")
        balance -= line.count("}")
        if "{" in line:
            seen_open = True
        if seen_open and balance <= 0:
            return idx + 1
    return len(lines)


def infer_return_type(signature_text: str, method_name: str, class_name: str) -> str:
    prefix = signature_text.split("(", 1)[0]
    prefix = re.sub(r"@\w+(?:\([^)]*\))?\s*", "", prefix)
    tokens = [token for token in prefix.replace("<", " < ").replace(">", " > ").split() if token]
    cleaned = [token for token in tokens if token not in METHOD_MODIFIERS and token != method_name]
    if method_name == class_name:
        return "constructor"
    if cleaned:
        return cleaned[-1]
    return "unknown"


def extract_parameter_names(signature_text: str) -> list[str]:
    if "(" not in signature_text or ")" not in signature_text:
        return []
    inside = signature_text.split("(", 1)[1].rsplit(")", 1)[0]
    if not compact_ws(inside):
        return []
    result: list[str] = []
    for chunk in inside.split(","):
        tokens = IDENT_RE.findall(chunk)
        if not tokens:
            continue
        candidate = tokens[-1]
        if candidate in {"final", "extends", "super"}:
            continue
        result.append(candidate)
    return unique_list(result)


def guess_method_candidate(lines: list[str], start_index: int) -> tuple[int, str, str] | None:
    collected: list[str] = []
    open_index = -1
    for idx in range(start_index, min(len(lines), start_index + 8)):
        stripped = lines[idx].strip()
        if extract_field_names_from_declaration_line(stripped):
            return None
        if not stripped and not collected:
            return None
        collected.append(stripped)
        code_parts = [
            part
            for part in collected
            if part
            and not part.startswith("//")
            and not part.startswith("/*")
            and not part.startswith("*")
            and part != "*/"
        ]
        joined = " ".join(part for part in code_parts if part)
        if not joined:
            continue
        if ";" in stripped and "{" not in joined:
            return None
        if "{" not in joined:
            continue
        signature_text = compact_ws(joined.split("{", 1)[0])
        signature_without_annotations = compact_ws(re.sub(r"@\w+(?:\([^)]*\))?\s*", " ", signature_text))
        if "(" not in signature_text or ")" not in signature_text:
            return None
        if CLASS_DECL_RE.search(signature_text) or CLASS_DECL_RE.search(signature_without_annotations):
            return None
        if "=" in signature_text and signature_text.find("=") < signature_text.find("("):
            return None
        before_paren = signature_text.split("(", 1)[0]
        identifiers = IDENT_RE.findall(before_paren)
        if not identifiers:
            return None
        method_name = identifiers[-1]
        if method_name in CONTROL_KEYWORDS:
            return None
        open_index = idx
        return open_index, method_name, signature_text
    return None


def is_valid_method_index_entry(method: dict[str, Any]) -> bool:
    signature_text = compact_ws(method.get("signature") or method.get("name") or "")
    if not signature_text:
        return False
    signature_without_annotations = compact_ws(re.sub(r"@\w+(?:\([^)]*\))?\s*", " ", signature_text))
    if "(" not in signature_text or ")" not in signature_text:
        return False
    if CLASS_DECL_RE.search(signature_text) or CLASS_DECL_RE.search(signature_without_annotations):
        return False
    if "=" in signature_without_annotations and signature_without_annotations.find("=") < signature_without_annotations.find("("):
        return False
    method_name = str(method.get("name") or "").strip()
    if method_name in CONTROL_KEYWORDS:
        return False
    if method_name:
        simple_tokens = IDENT_RE.findall(signature_without_annotations.split("(", 1)[0])
        if simple_tokens and method_name != simple_tokens[-1]:
            return False
    return True


def sanitize_source_index_payload(index_payload: dict[str, Any]) -> dict[str, Any]:
    classes = []
    for class_info in index_payload.get("classes") or []:
        next_class = dict(class_info)
        methods = []
        for method in class_info.get("methods") or []:
            if is_valid_method_index_entry(method):
                methods.append(dict(method))
        next_class["methods"] = methods
        classes.append(next_class)
    sanitized = dict(index_payload)
    sanitized["classes"] = classes
    return sanitized


def extract_class_spans(source_text: str) -> list[ClassSpan]:
    lines = source_text.splitlines()
    package_name = extract_java_package(source_text)
    spans: list[ClassSpan] = []
    for index, raw_line in enumerate(lines):
        stripped = raw_line.strip()
        if stripped.startswith("//") or stripped.startswith("/*") or stripped.startswith("*"):
            continue
        match = CLASS_DECL_RE.search(raw_line)
        if not match:
            continue
        end_line = find_block_end(lines, index)
        class_name = match.group(2)
        fqcn = f"{package_name}.{class_name}" if package_name else class_name
        spans.append(ClassSpan(class_name=fqcn, start_line=index + 1, end_line=end_line))
    return spans


def find_enclosing_class(line_no: int, class_spans: list[ClassSpan], default_name: str) -> str:
    matching = [span for span in class_spans if span.start_line <= line_no <= span.end_line]
    if not matching:
        return default_name
    matching.sort(key=lambda span: (span.end_line - span.start_line, span.start_line))
    return matching[0].class_name


def extract_heuristic_methods(source_text: str, file_path: str, *, is_test_file: bool) -> dict[str, Any]:
    raw_lines = source_text.splitlines()
    code_source_text = strip_java_comments_preserve_lines(source_text)
    lines = code_source_text.splitlines()
    package_name = extract_java_package(source_text)
    default_class_name = f"{package_name}.{Path(file_path).stem}" if package_name else Path(file_path).stem
    class_spans = extract_class_spans(source_text)
    methods: list[MethodSpan] = []
    pending_annotation_start: int | None = None
    index = 0
    while index < len(lines):
        stripped = lines[index].strip()
        if stripped.startswith("@"):
            if pending_annotation_start is None:
                pending_annotation_start = index
            index += 1
            continue
        if not compact_ws(stripped):
            if pending_annotation_start is not None and index > pending_annotation_start + 4:
                pending_annotation_start = None
            index += 1
            continue
        candidate_start = pending_annotation_start if pending_annotation_start is not None else index
        candidate = guess_method_candidate(lines, candidate_start)
        if not candidate:
            pending_annotation_start = None
            index += 1
            continue
        open_index, method_name, signature_text = candidate
        end_line = find_block_end(lines, open_index)
        class_name = find_enclosing_class(candidate_start + 1, class_spans, default_class_name)
        body_text = extract_line_span(source_text, candidate_start + 1, end_line, with_numbers=False)
        code_body_text = extract_line_span(code_source_text, candidate_start + 1, end_line, with_numbers=False)
        parameter_names = extract_parameter_names(signature_text)
        direct_calls = unique_list(
            [
                name
                for name in METHOD_CALL_RE.findall(code_body_text)
                if name not in CONTROL_KEYWORDS and name != method_name
            ]
        )
        local_names = unique_list(LOCAL_VAR_RE.findall(code_body_text))
        constants = unique_list(CONSTANT_RE.findall(code_body_text))
        field_refs = []
        is_test_method = is_test_file and (method_name.startswith("test") or "@Test" in body_text or "org.junit.Test" in body_text)
        methods.append(
            MethodSpan(
                class_name=class_name,
                method_name=method_name,
                method_signature=signature_text,
                return_type=infer_return_type(signature_text, method_name, class_name),
                start_line=candidate_start + 1,
                end_line=end_line,
                body_text=body_text,
                parameter_names=parameter_names,
                local_variable_names=local_names,
                direct_method_calls=direct_calls,
                direct_constant_refs=constants,
                direct_field_refs=field_refs,
                is_test_method=is_test_method,
            )
        )
        pending_annotation_start = None
        index = max(end_line, index + 1)
    classes: dict[str, dict[str, Any]] = {}
    for span in class_spans or [ClassSpan(class_name=default_class_name, start_line=1, end_line=len(lines) or 1)]:
        classes[span.class_name] = {
            "className": span.class_name,
            "startLine": span.start_line,
            "endLine": span.end_line,
            "implementedInterfaces": [],
            "fields": [],
            "methods": [],
        }
    for method in methods:
        classes.setdefault(
            method.class_name,
            {
                "className": method.class_name,
                "startLine": method.start_line,
                "endLine": method.end_line,
                "implementedInterfaces": [],
                "fields": [],
                "methods": [],
            },
        )
        classes[method.class_name]["methods"].append(
            {
                "name": method.method_name,
                "signature": method.method_signature,
                "startLine": method.start_line,
                "endLine": method.end_line,
                "parameterNames": method.parameter_names,
                "returnType": method.return_type,
                "localVariableNames": method.local_variable_names,
                "directMethodCalls": method.direct_method_calls,
                "directFieldRefs": method.direct_field_refs,
                "directConstantRefs": method.direct_constant_refs,
                "isTestMethod": method.is_test_method,
            }
        )
    return {"classes": list(classes.values()), "parseMode": "heuristic"}


def choose_modern_java_home() -> Path | None:
    env_java_home = os.environ.get("JAVA_HOME")
    if env_java_home:
        env_path = Path(env_java_home)
        if env_path.exists() and (env_path / "bin" / "java.exe").exists():
            name = env_path.name.lower()
            if any(token in name for token in ("17", "18", "19", "20", "21", "22")):
                return env_path
    candidates: list[Path] = []
    for base_dir in JAVA_HOME_CANDIDATES:
        if not base_dir.exists():
            continue
        for child in sorted(base_dir.iterdir(), reverse=True):
            if child.is_dir() and (child / "bin" / "java.exe").exists():
                candidates.append(child)
    for candidate in candidates:
        lowered = candidate.name.lower()
        if any(token in lowered for token in ("17", "18", "19", "20", "21", "22")):
            return candidate
    return None


def prepare_java_env_for_ast() -> None:
    java_home = choose_modern_java_home()
    if java_home is None:
        return
    java_bin = str(java_home / "bin")
    current_path = os.environ.get("PATH", "")
    if java_bin not in current_path.split(os.pathsep):
        os.environ["PATH"] = java_bin + os.pathsep + current_path
    os.environ["JAVA_HOME"] = str(java_home)


def try_ast_indices(before_source: str, after_source: str, cache_dir: Path) -> tuple[dict[str, Any] | None, dict[str, Any] | None, list[str]]:
    if not before_source and not after_source:
        return None, None, []
    prepare_java_env_for_ast()
    cache_key = hashlib.sha1(f"{before_source}\n<<BUGFORGE_CH9>>\n{after_source}".encode("utf-8")).hexdigest()[:16]
    source_dir = cache_dir / cache_key
    ensure_dir(source_dir)
    before_path = source_dir / "before.java"
    after_path = source_dir / "after.java"
    before_path.write_text(before_source, encoding="utf-8")
    after_path.write_text(after_source, encoding="utf-8")
    try:
        response = run_source_index(before_path, after_path)
    except Exception as exc:
        return None, None, [str(exc)]
    before_index = response.get("beforeIndex") or {}
    after_index = response.get("afterIndex") or {}
    errors = [str(item) for item in response.get("errors") or []]
    if (before_index.get("classes") or after_index.get("classes")):
        before_index["parseMode"] = "ast_primary"
        after_index["parseMode"] = "ast_primary"
        return before_index, after_index, errors
    return None, None, errors or ["ast_index_empty"]


def build_source_indices(
    before_source: str,
    after_source: str,
    file_path: str,
    *,
    is_test_file: bool,
    prefer_ast: bool,
    cache_dir: Path,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    ast_errors: list[str] = []
    if prefer_ast:
        before_ast, after_ast, ast_errors = try_ast_indices(before_source, after_source, cache_dir)
        if before_ast is not None or after_ast is not None:
            sanitized_before_ast = sanitize_source_index_payload(before_ast or {"classes": [], "parseMode": "ast_primary"})
            sanitized_after_ast = sanitize_source_index_payload(after_ast or {"classes": [], "parseMode": "ast_primary"})
            if any(class_info.get("methods") for class_info in sanitized_before_ast.get("classes") or []) or any(
                class_info.get("methods") for class_info in sanitized_after_ast.get("classes") or []
            ):
                return sanitized_before_ast, sanitized_after_ast, {
                    "parse_mode": "ast_primary",
                    "ast_errors": ast_errors,
                }
            if before_source or after_source:
                ast_errors = list(ast_errors) + ["ast_index_sanitized_empty_fallback_heuristic"]
            else:
                return sanitized_before_ast, sanitized_after_ast, {
                    "parse_mode": "ast_primary",
                    "ast_errors": ast_errors,
                }
    before_index = extract_heuristic_methods(before_source, file_path, is_test_file=is_test_file) if before_source else {"classes": [], "parseMode": "heuristic"}
    after_index = extract_heuristic_methods(after_source, file_path, is_test_file=is_test_file) if after_source else {"classes": [], "parseMode": "heuristic"}
    before_index = sanitize_source_index_payload(before_index)
    after_index = sanitize_source_index_payload(after_index)
    return before_index, after_index, {"parse_mode": "heuristic", "ast_errors": ast_errors}


def find_method_match(index_payload: dict[str, Any], anchor_lines: list[int], method_name: str | None = None) -> dict[str, Any] | None:
    candidates: list[tuple[int, dict[str, Any], dict[str, Any]]] = []
    for class_info in index_payload.get("classes") or []:
        for method in class_info.get("methods") or []:
            start = int(method.get("startLine") or 0)
            end = int(method.get("endLine") or start)
            if method_name and str(method.get("name") or "") != method_name:
                continue
            if not anchor_lines:
                continue
            if any(start <= line <= end for line in anchor_lines):
                candidates.append((max(end - start, 0), class_info, method))
    if candidates:
        candidates.sort(key=lambda item: item[0])
        _, class_info, method = candidates[0]
        return {"class_info": class_info, "method": method}
    return None


def find_class_match(index_payload: dict[str, Any], anchor_lines: list[int], class_name_hint: str | None = None) -> dict[str, Any] | None:
    classes = list(index_payload.get("classes") or [])
    if class_name_hint:
        for class_info in classes:
            if str(class_info.get("className") or "") == class_name_hint:
                return class_info
    for class_info in classes:
        start = int(class_info.get("startLine") or 0)
        end = int(class_info.get("endLine") or start)
        if any(start <= line <= end for line in anchor_lines):
            return class_info
    return classes[0] if classes else None


def target_method_entry(
    *,
    instance_id: str,
    file_path: str,
    class_info: dict[str, Any],
    method: dict[str, Any],
    source_text: str,
    resolution_status: str,
    source_version: str,
    anchor_lines: list[int],
    target_role: str,
) -> dict[str, Any]:
    start_line = int(method.get("startLine") or 0)
    end_line = int(method.get("endLine") or start_line)
    signature = compact_ws(method.get("signature") or method.get("name") or "<unknown_method>")
    class_name = str(class_info.get("className") or Path(file_path).stem)
    symbol_id = stable_id("symbol", instance_id, file_path, "method", class_name, signature, start_line, end_line)
    return {
        "symbol_id": symbol_id,
        "file_path": file_path,
        "class_name": class_name,
        "method_name": str(method.get("name") or ""),
        "method_signature": signature,
        "start_line": start_line,
        "end_line": end_line,
        "snippet_text": extract_line_span(source_text, start_line, end_line, with_numbers=False),
        "resolution_status": resolution_status,
        "source_version": source_version,
        "anchor_lines": list(anchor_lines),
        "target_role": target_role,
    }


def target_class_scope_entry(
    *,
    instance_id: str,
    file_path: str,
    class_info: dict[str, Any],
    source_text: str,
    anchor_lines: list[int],
    target_role: str,
    resolution_status: str,
    field_dependency_names: list[str] | None = None,
) -> dict[str, Any]:
    start_line = int(class_info.get("startLine") or min(anchor_lines or [1]))
    end_line = int(class_info.get("endLine") or max(anchor_lines or [start_line]))
    class_name = str(class_info.get("className") or Path(file_path).stem)
    symbol_id = stable_id("symbol", instance_id, file_path, "class_scope", class_name, "<class_scope>", start_line, end_line)
    return {
        "symbol_id": symbol_id,
        "file_path": file_path,
        "class_name": class_name,
        "method_name": "",
        "method_signature": "<class_scope>",
        "start_line": start_line,
        "end_line": end_line,
        "snippet_text": extract_window(source_text, min(anchor_lines or [start_line]), max(anchor_lines or [end_line]), window=3),
        "resolution_status": resolution_status,
        "source_version": "fixed",
        "anchor_lines": list(anchor_lines),
        "target_role": target_role,
        "field_dependency_names": unique_list(field_dependency_names or []),
    }


def resolve_prod_targets(
    record: dict[str, Any],
    prod_blocks: list[Any],
    prod_sources: dict[str, dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    grouped_blocks: dict[str, list[Any]] = defaultdict(list)
    for block in prod_blocks:
        grouped_blocks[str(block.file_path)].append(block)
    primary_file = ""
    if grouped_blocks:
        primary_file = sorted(grouped_blocks.items(), key=lambda item: (-len(item[1]), item[0]))[0][0]
    target_methods: list[dict[str, Any]] = []
    unresolved_files: list[str] = []
    class_scope_only = 0
    for file_path, blocks in grouped_blocks.items():
        snapshot = prod_sources.get(file_path) or {}
        after_index = snapshot.get("after_index") or {"classes": []}
        before_index = snapshot.get("before_index") or {"classes": []}
        after_source = str(snapshot.get("after_source") or "")
        before_source = str(snapshot.get("before_source") or "")
        modified_class_hints = snapshot.get("class_hints") or []
        target_role = "primary" if file_path == primary_file else "supporting"
        file_resolved = False
        seen_keys: set[tuple[str, str, int, int]] = set()
        for block in blocks:
            after_anchor = [int(line) for line in getattr(block, "after_line_numbers", []) if line is not None]
            before_anchor = [int(line) for line in getattr(block, "before_line_numbers", []) if line is not None]
            method_match = find_method_match(after_index, after_anchor)
            if method_match:
                entry = target_method_entry(
                    instance_id=str(record.get("instance_id") or ""),
                    file_path=file_path,
                    class_info=method_match["class_info"],
                    method=method_match["method"],
                    source_text=after_source,
                    resolution_status="resolved_heuristic",
                    source_version="fixed",
                    anchor_lines=after_anchor,
                    target_role=target_role,
                )
                key = (entry["file_path"], entry["method_signature"], entry["start_line"], entry["end_line"])
                if key not in seen_keys:
                    seen_keys.add(key)
                    target_methods.append(entry)
                file_resolved = True
                continue
            method_match = find_method_match(before_index, before_anchor) if before_anchor and not after_anchor else None
            if method_match:
                entry = target_method_entry(
                    instance_id=str(record.get("instance_id") or ""),
                    file_path=file_path,
                    class_info=method_match["class_info"],
                    method=method_match["method"],
                    source_text=before_source,
                    resolution_status="resolved_heuristic_buggy_only_hunk",
                    source_version="buggy",
                    anchor_lines=before_anchor,
                    target_role=target_role,
                )
                key = (entry["file_path"], entry["method_signature"], entry["start_line"], entry["end_line"])
                if key not in seen_keys:
                    seen_keys.add(key)
                    target_methods.append(entry)
                file_resolved = True
                continue
            class_hint = modified_class_hints[0] if modified_class_hints else ""
            class_match = find_class_match(after_index, after_anchor or before_anchor, class_hint)
            if class_match:
                field_dependency_names = extract_patch_field_names_for_class(blocks, file_path=file_path, class_info=class_match)
                entry = target_class_scope_entry(
                    instance_id=str(record.get("instance_id") or ""),
                    file_path=file_path,
                    class_info=class_match,
                    source_text=after_source or before_source,
                    anchor_lines=after_anchor or before_anchor,
                    target_role=target_role,
                    resolution_status="no_enclosing_method_found",
                    field_dependency_names=field_dependency_names,
                )
                key = (entry["file_path"], entry["method_signature"], entry["start_line"], entry["end_line"])
                if key not in seen_keys:
                    seen_keys.add(key)
                    target_methods.append(entry)
                class_scope_only += 1
                file_resolved = True
        if not file_resolved:
            unresolved_files.append(file_path)
    overall_status = "resolved"
    if unresolved_files and target_methods:
        overall_status = "partial"
    elif unresolved_files and not target_methods:
        overall_status = "unresolved"
    elif class_scope_only and not [item for item in target_methods if item.get("method_signature") != "<class_scope>"]:
        overall_status = "class_scope_only"
    status = {
        "status": overall_status,
        "resolved_count": len([item for item in target_methods if item.get("resolution_status") == "resolved_heuristic"]),
        "class_scope_count": class_scope_only,
        "unresolved_files": unresolved_files,
    }
    target_methods.sort(key=lambda item: (0 if item.get("target_role") == "primary" else 1, item.get("file_path") or "", int(item.get("start_line") or 0)))
    return target_methods, status


def parameter_count_from_signature(signature: str) -> int:
    left = str(signature or "").find("(")
    right = str(signature or "").rfind(")")
    if left < 0 or right <= left:
        return 0
    blob = str(signature or "")[left + 1 : right].strip()
    if not blob:
        return 0
    return len(split_parameter_blob(blob))


def parameter_type_tokens_from_signature(signature: str) -> list[str]:
    left = str(signature or "").find("(")
    right = str(signature or "").rfind(")")
    if left < 0 or right <= left:
        return []
    tokens: list[str] = []
    for raw_param in split_parameter_blob(str(signature or "")[left + 1 : right]):
        token = re.sub(r"@\w+(?:\([^)]*\))?\s*", "", raw_param).strip()
        token = re.sub(r"\bfinal\b\s*", "", token).strip()
        parts = token.split()
        if len(parts) >= 2:
            tokens.append(simple_java_type_name(" ".join(parts[:-1])))
        elif token:
            tokens.append(simple_java_type_name(token))
    return tokens


def class_names_compatible(left: str, right: str) -> bool:
    left_name = str(left or "").strip()
    right_name = str(right or "").strip()
    if not left_name or not right_name:
        return True
    if left_name == right_name:
        return True
    return simple_java_type_name(left_name) == simple_java_type_name(right_name)


def iter_index_methods(index_payload: dict[str, Any]) -> Iterable[tuple[dict[str, Any], dict[str, Any]]]:
    for class_info in index_payload.get("classes") or []:
        for method in class_info.get("methods") or []:
            yield class_info, method


def find_fixed_method_for_target(after_index: dict[str, Any], target: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any], str] | None:
    target_class = str(target.get("class_name") or "")
    target_signature = compact_ws(str(target.get("method_signature") or ""))
    target_name = str(target.get("method_name") or "") or extract_method_name_from_signature(target_signature)
    target_param_count = parameter_count_from_signature(target_signature)
    target_param_types = parameter_type_tokens_from_signature(target_signature)
    target_start = int(target.get("start_line") or 0)
    anchor_lines = [int(line) for line in target.get("anchor_lines") or [] if line is not None]
    candidates: list[tuple[int, dict[str, Any], dict[str, Any], str]] = []
    for class_info, method in iter_index_methods(after_index):
        class_name = str(class_info.get("className") or "")
        if not class_names_compatible(target_class, class_name):
            continue
        signature = compact_ws(str(method.get("signature") or method.get("name") or ""))
        method_name = str(method.get("name") or "") or extract_method_name_from_signature(signature)
        start_line = int(method.get("startLine") or 0)
        end_line = int(method.get("endLine") or start_line)
        match_kind = ""
        base_score = 0
        if target_signature and signature == target_signature:
            match_kind = "signature"
            base_score = 0
        elif target_name and method_name == target_name and parameter_count_from_signature(signature) == target_param_count:
            candidate_param_types = parameter_type_tokens_from_signature(signature)
            if target_param_types and candidate_param_types and target_param_types != candidate_param_types:
                continue
            match_kind = "name_param_count"
            base_score = 100
        elif target_name and method_name == target_name:
            match_kind = "name_only"
            base_score = 500
        else:
            continue
        line_score = abs(start_line - target_start) if target_start else 0
        anchor_bonus = 0
        if anchor_lines and any(start_line <= line <= end_line for line in anchor_lines):
            anchor_bonus = -25
        candidates.append((base_score + min(line_score, 2000) + anchor_bonus, class_info, method, match_kind))
    if not candidates:
        return None
    candidates.sort(key=lambda item: (item[0], int(item[2].get("startLine") or 0), compact_ws(str(item[2].get("signature") or ""))))
    _, class_info, method, match_kind = candidates[0]
    return class_info, method, match_kind


def find_fixed_class_for_target(after_index: dict[str, Any], target: dict[str, Any]) -> dict[str, Any] | None:
    target_class = str(target.get("class_name") or "")
    anchor_lines = [int(line) for line in target.get("anchor_lines") or [] if line is not None]
    for class_info in after_index.get("classes") or []:
        if class_names_compatible(target_class, str(class_info.get("className") or "")):
            return class_info
    return find_class_match(after_index, anchor_lines, target_class)


def dedupe_rebound_targets(target_methods: list[dict[str, Any]]) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str, int, int]] = set()
    for target in target_methods:
        key = (
            str(target.get("file_path") or ""),
            str(target.get("class_name") or ""),
            str(target.get("method_signature") or ""),
            int(target.get("start_line") or 0),
            int(target.get("end_line") or 0),
        )
        if key in seen:
            continue
        seen.add(key)
        result.append(target)
    return result


def rebind_targets_to_fixed_source(
    record: dict[str, Any],
    target_methods: list[dict[str, Any]],
    prod_sources: dict[str, dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    instance_id = str(record.get("instance_id") or "")
    rebound: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    already_fixed = 0
    rebound_methods = 0
    rebound_by_name = 0
    class_scope_fixed = 0
    for target in target_methods:
        original = dict(target)
        file_path = str(original.get("file_path") or "")
        snapshot = prod_sources.get(file_path) or {}
        after_source = str(snapshot.get("after_source") or "")
        after_index = snapshot.get("after_index") or {"classes": []}
        if not compact_ws(after_source):
            failures.append(
                {
                    "file_path": file_path,
                    "class_name": original.get("class_name"),
                    "method_signature": original.get("method_signature"),
                    "reason": "fixed_after_source_missing",
                    "origin_source_version": original.get("source_version"),
                    "origin_resolution_status": original.get("resolution_status"),
                }
            )
            continue
        if str(original.get("method_signature") or "") == "<class_scope>":
            class_info = find_fixed_class_for_target(after_index, original)
            if class_info is None:
                failures.append(
                    {
                        "file_path": file_path,
                        "class_name": original.get("class_name"),
                        "method_signature": "<class_scope>",
                        "reason": "fixed_class_not_found",
                        "origin_source_version": original.get("source_version"),
                        "origin_resolution_status": original.get("resolution_status"),
                    }
                )
                continue
            entry = target_class_scope_entry(
                instance_id=instance_id,
                file_path=file_path,
                class_info=class_info,
                source_text=after_source,
                anchor_lines=[int(line) for line in original.get("anchor_lines") or [] if line is not None],
                target_role=str(original.get("target_role") or "supporting"),
                resolution_status="resolved_fixed_class_scope",
                field_dependency_names=list(original.get("field_dependency_names") or []),
            )
            entry.update(
                {
                    "source_authority": "defects4j_fixed_checkout",
                    "fixed_rebind_status": "class_scope_fixed",
                    "origin_source_version": original.get("source_version"),
                    "origin_resolution_status": original.get("resolution_status"),
                    "origin_start_line": original.get("start_line"),
                    "origin_end_line": original.get("end_line"),
                    "target_available": True,
                }
            )
            rebound.append(entry)
            class_scope_fixed += 1
            continue
        match = find_fixed_method_for_target(after_index, original)
        if match is None:
            failures.append(
                {
                    "file_path": file_path,
                    "class_name": original.get("class_name"),
                    "method_signature": original.get("method_signature"),
                    "method_name": original.get("method_name"),
                    "reason": "fixed_method_not_found",
                    "origin_source_version": original.get("source_version"),
                    "origin_resolution_status": original.get("resolution_status"),
                    "origin_start_line": original.get("start_line"),
                    "origin_end_line": original.get("end_line"),
                }
            )
            continue
        class_info, method, match_kind = match
        same_span = int(original.get("start_line") or 0) == int(method.get("startLine") or 0) and int(original.get("end_line") or 0) == int(method.get("endLine") or 0)
        was_fixed = str(original.get("source_version") or "") == "fixed"
        if was_fixed and same_span and match_kind == "signature":
            rebind_status = "already_fixed_exact_signature"
            resolution_status = "resolved_fixed_exact"
            already_fixed += 1
        elif match_kind == "signature":
            rebind_status = "rebound_by_signature"
            resolution_status = "resolved_fixed_rebound"
            rebound_methods += 1
        else:
            rebind_status = f"rebound_by_{match_kind}"
            resolution_status = "resolved_fixed_rebound"
            rebound_methods += 1
            rebound_by_name += 1
        entry = target_method_entry(
            instance_id=instance_id,
            file_path=file_path,
            class_info=class_info,
            method=method,
            source_text=after_source,
            resolution_status=resolution_status,
            source_version="fixed",
            anchor_lines=[int(line) for line in original.get("anchor_lines") or [] if line is not None],
            target_role=str(original.get("target_role") or "supporting"),
        )
        entry.update(
            {
                "source_authority": "defects4j_fixed_checkout",
                "fixed_rebind_status": rebind_status,
                "fixed_rebind_match_kind": match_kind,
                "origin_source_version": original.get("source_version"),
                "origin_resolution_status": original.get("resolution_status"),
                "origin_start_line": original.get("start_line"),
                "origin_end_line": original.get("end_line"),
                "target_available": True,
            }
        )
        rebound.append(entry)
    rebound = dedupe_rebound_targets(rebound)
    status = {
        "status": "fixed_consistent" if rebound and not failures else ("partial" if rebound else "unresolved"),
        "input_count": len(target_methods),
        "retained_count": len(rebound),
        "dropped_count": max(len(target_methods) - len(rebound), 0),
        "already_fixed_exact_count": already_fixed,
        "rebound_method_count": rebound_methods,
        "rebound_by_name_count": rebound_by_name,
        "class_scope_fixed_count": class_scope_fixed,
        "failure_count": len(failures),
        "failures": failures,
    }
    rebound.sort(key=lambda item: (0 if item.get("target_role") == "primary" else 1, item.get("file_path") or "", int(item.get("start_line") or 0)))
    return rebound, status


def summarize_primary_supporting_targets(target_methods: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    grouped: dict[tuple[str, str], dict[str, Any]] = {}
    for entry in target_methods:
        key = (str(entry.get("target_role") or "supporting"), str(entry.get("file_path") or ""))
        bucket = grouped.setdefault(
            key,
            {
                "file_path": entry.get("file_path"),
                "target_role": entry.get("target_role"),
                "classes": [],
                "methods": [],
            },
        )
        class_name = str(entry.get("class_name") or "")
        method_sig = str(entry.get("method_signature") or "")
        if class_name and class_name not in bucket["classes"]:
            bucket["classes"].append(class_name)
        if method_sig and method_sig not in bucket["methods"]:
            bucket["methods"].append(method_sig)
    primary = [item for (_, _), item in grouped.items() if item.get("target_role") == "primary"]
    supporting = [item for (_, _), item in grouped.items() if item.get("target_role") != "primary"]
    primary.sort(key=lambda item: str(item.get("file_path") or ""))
    supporting.sort(key=lambda item: str(item.get("file_path") or ""))
    return primary, supporting


def build_issue_refs(record: dict[str, Any], sidecars: dict[str, Any]) -> list[dict[str, Any]]:
    active_bug_row = sidecars.get("active_bug_row") or {}
    issue_id = compact_ws(record.get("issue_id") or active_bug_row.get("report.id"))
    issue_url = compact_ws(record.get("issue_url") or active_bug_row.get("report.url"))
    bug_summary = compact_ws(record.get("bug_summary"))
    refs: list[dict[str, Any]] = []
    if issue_id or issue_url or bug_summary:
        refs.append(
            {
                "type": "issue",
                "issue_id": issue_id,
                "url": issue_url,
                "summary": bug_summary,
            }
        )
    for raw_ref in unique_list(record.get("raw_metadata_refs") or []):
        refs.append({"type": "metadata_ref", "path": raw_ref})
    return refs


def build_checkout_handles(record: dict[str, Any], sidecars: dict[str, Any], recovery_handle: Any) -> dict[str, Any]:
    return {
        "framework_project_dir": str(sidecars.get("project_dir_path") or ""),
        "project_repo_mode": str(recovery_handle.mode),
        "project_repo_dir": str(getattr(recovery_handle, "repo_dir", "") or ""),
        "defects4j_bug_version_buggy": f"{parse_bug_id(record)}b",
        "defects4j_bug_version_fixed": f"{parse_bug_id(record)}f",
        "treeish_buggy": str(record.get("buggy_commit") or ""),
        "treeish_fixed": str(record.get("fixed_commit") or ""),
    }


def build_test_commands(record: dict[str, Any]) -> dict[str, Any]:
    bug_id = parse_bug_id(record)
    return {
        "checkout_buggy": f"defects4j checkout -p {record.get('project_id')} -v {bug_id}b -w <buggy_checkout_dir>",
        "checkout_fixed": f"defects4j checkout -p {record.get('project_id')} -v {bug_id}f -w <fixed_checkout_dir>",
        "compile": "defects4j compile",
        "test_all": "defects4j test",
        "env_hints": [
            "Run inside a Defects4J checkout workspace, not directly in framework/projects.",
            "Use the fixed checkout as the clean target code when preparing injector/tester inputs.",
        ],
    }


def file_class_hints(file_path: str, modified_classes: list[str]) -> list[str]:
    if not modified_classes:
        return []
    suffix = Path(file_path).stem
    matches = [class_name for class_name in modified_classes if class_name.endswith(f".{suffix}") or class_name == suffix]
    return unique_list(matches or modified_classes)


def build_prod_source_artifacts(
    record: dict[str, Any],
    sidecars: dict[str, Any],
    *,
    output_root: Path,
    prefer_ast: bool,
) -> tuple[list[Any], dict[str, dict[str, Any]], dict[str, Any]]:
    prod_patch_text = str(record.get("prod_patch_text") or sidecars.get("prod_patch_text") or "")
    prod_blocks, repair_reason = parse_patch_blocks_with_repair(prod_patch_text) if compact_ws(prod_patch_text) else ([], None)
    recovery_handle = build_source_recovery_handle(record, make_recovery_config(output_root), make_stage_config())
    cache_dir = context_paths(output_root)["cache_dir"] / "source_index"
    ensure_dir(cache_dir)
    artifacts: dict[str, dict[str, Any]] = {}
    warnings: list[str] = []
    for file_path in unique_list([str(block.file_path) for block in prod_blocks]):
        file_blocks = [block for block in prod_blocks if str(block.file_path) == file_path]
        representative_block = file_blocks[0]
        before_source = ""
        after_source = ""
        source_orientation = "unavailable"
        try:
            source_a, source_b = recover_file_versions(recovery_handle, record, representative_block.source_path, representative_block.target_path)
            before_source, after_source, source_orientation = orient_recovered_sources_by_patch(source_a, source_b, file_blocks)
        except Exception as exc:
            warnings.append(f"source_recovery_failed:{file_path}:{exc}")
        before_index, after_index, parse_meta = build_source_indices(
            before_source,
            after_source,
            file_path,
            is_test_file=False,
            prefer_ast=prefer_ast,
            cache_dir=cache_dir,
        )
        artifacts[file_path] = {
            "before_source": before_source,
            "after_source": after_source,
            "before_index": before_index,
            "after_index": after_index,
            "parse_meta": parse_meta,
            "source_orientation": source_orientation,
            "class_hints": file_class_hints(file_path, sidecars.get("modified_classes") or []),
        }
    meta = {
        "repair_reason": repair_reason,
        "warnings": warnings,
        "recovery_mode": str(recovery_handle.mode),
        "source_orientation_by_file": {
            file_path: str(snapshot.get("source_orientation") or "")
            for file_path, snapshot in sorted(artifacts.items())
        },
    }
    return prod_blocks, artifacts, meta


def infer_cross_class_prod_hints(
    target_methods: list[dict[str, Any]],
    prod_sources: dict[str, dict[str, Any]],
    *,
    src_root: str,
) -> list[dict[str, Any]]:
    hints: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, str]] = set()
    for target in target_methods:
        file_path = str(target.get("file_path") or "")
        class_name = str(target.get("class_name") or "")
        method_signature = str(target.get("method_signature") or "")
        snippet_text = str(target.get("snippet_text") or "")
        if not file_path or not class_name or not compact_ws(method_signature) or method_signature == "<class_scope>":
            continue
        snapshot = prod_sources.get(file_path) or {}
        after_source = str(snapshot.get("after_source") or "")
        if not compact_ws(after_source):
            continue
        import_map = source_import_map(after_source)
        package_name = extract_java_package(after_source)
        parameter_types = parameter_type_map_from_signature(method_signature)
        field_types = field_type_map_from_source(after_source)
        receiver_calls = receiver_method_calls_from_text(snippet_text)
        for receiver_name, called_methods in sorted(receiver_calls.items()):
            declared_type = parameter_types.get(receiver_name) or field_types.get(receiver_name) or ""
            fqcn = resolve_java_type_fqcn(declared_type, import_map, package_name)
            if not fqcn or fqcn == class_name:
                continue
            key = (receiver_name, fqcn)
            if key in seen_keys:
                continue
            seen_keys.add(key)
            hints.append(
                {
                    "scope_hint": "cross_class",
                    "source_file_path": file_path,
                    "source_class_name": class_name,
                    "source_method_signature": method_signature,
                    "receiver_name": receiver_name,
                    "declared_type": declared_type,
                    "class_name": fqcn,
                    "simple_class_name": simple_java_type_name(fqcn),
                    "referenced_methods": list(called_methods),
                    "candidate_file_path": class_name_to_java_path(fqcn, src_root),
                }
            )
    return hints


def augment_prod_sources_with_cross_class(
    record: dict[str, Any],
    sidecars: dict[str, Any],
    prod_sources: dict[str, dict[str, Any]],
    target_methods: list[dict[str, Any]],
    *,
    output_root: Path,
    prefer_ast: bool,
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]], list[str]]:
    src_root = str((sidecars.get("project_dir_layout") or {}).get("src_root") or "src/main/java")
    hints = infer_cross_class_prod_hints(target_methods, prod_sources, src_root=src_root)
    if not hints:
        return prod_sources, [], []
    recovery_handle = build_source_recovery_handle(record, make_recovery_config(output_root), make_stage_config())
    cache_dir = context_paths(output_root)["cache_dir"] / "source_index"
    ensure_dir(cache_dir)
    warnings: list[str] = []
    artifacts = dict(prod_sources)
    for hint in hints:
        file_path = str(hint.get("candidate_file_path") or "")
        if not file_path or file_path in artifacts:
            continue
        after_source = ""
        try:
            after_source = read_defects4j_fixed_checkout_file(record, file_path, output_root)
        except Exception as exc:
            warnings.append(f"cross_class_fixed_checkout_read_failed:{file_path}:{exc}")
        if not compact_ws(after_source):
            try:
                after_source = read_instance_file(recovery_handle, record, file_path, version="fixed")
            except Exception as exc:
                warnings.append(f"cross_class_read_failed:{file_path}:{exc}")
                continue
        if not compact_ws(after_source):
            continue
        _before_index, after_index, parse_meta = build_source_indices(
            "",
            after_source,
            file_path,
            is_test_file=False,
            prefer_ast=prefer_ast,
            cache_dir=cache_dir,
        )
        artifacts[file_path] = {
            "before_source": "",
            "after_source": after_source,
            "before_index": {"classes": [], "parseMode": "heuristic"},
            "after_index": after_index,
            "parse_meta": parse_meta,
            "class_hints": [str(hint.get("class_name") or "")],
            "cross_class_hint": dict(hint),
        }
    return artifacts, hints, warnings


def build_instance_record(record: dict[str, Any], *, output_root: Path, prefer_ast: bool = False) -> dict[str, Any]:
    sidecars = load_framework_sidecars(record)
    prod_blocks, prod_sources, prod_meta = build_prod_source_artifacts(record, sidecars, output_root=output_root, prefer_ast=prefer_ast)
    prod_sources = overlay_prod_sources_with_defects4j_fixed_checkout(record, prod_sources, output_root=output_root, prefer_ast=prefer_ast)
    target_methods, target_method_status = resolve_prod_targets(record, prod_blocks, prod_sources)
    target_methods, fixed_target_rebind_status = rebind_targets_to_fixed_source(record, target_methods, prod_sources)
    primary_targets, supporting_targets = summarize_primary_supporting_targets(target_methods)
    target_files = unique_list(list(record.get("changed_files_prod") or []) + [str(block.file_path) for block in prod_blocks])
    target_classes = unique_list(
        [str(entry.get("class_name") or "") for entry in target_methods if str(entry.get("class_name") or "")]
        + list(sidecars.get("modified_classes") or [])
    )
    issue_refs = build_issue_refs(record, sidecars)
    recovery_handle = build_source_recovery_handle(record, make_recovery_config(output_root), make_stage_config())
    auxiliary_refs = [
        {"kind": "issue_refs", "count": len(issue_refs)},
        {
            "kind": "environment_hints",
            "layout": sidecars.get("project_dir_layout") or {},
            "build_xml_path": sidecars.get("build_xml_path"),
        },
    ]
    instance_record = {
        "schema_version": "bugforge.context_base.instance_record.v2",
        "test_context_policy": TEST_CONTEXT_POLICY,
        "instance_id": record.get("instance_id"),
        "dataset": "defects4j",
        "project_id": record.get("project_id"),
        "bug_id": parse_bug_id(record),
        "buggy_commit": record.get("buggy_commit"),
        "fixed_commit": record.get("fixed_commit"),
        "issue_refs": issue_refs,
        "target_files": target_files,
        "target_classes": target_classes,
        "target_methods": target_methods,
        "prod_patch": {
            "text": str(record.get("prod_patch_text") or sidecars.get("prod_patch_text") or ""),
            "blocks": [serialize_change_block(block) for block in prod_blocks],
        },
        "checkout_handles": build_checkout_handles(record, sidecars, recovery_handle),
        "build_test_commands": build_test_commands(record),
        "parse_status": {
            "normalized_source_path": record.get("_normalized_source_path"),
            "prod_patch_block_count": len(prod_blocks),
            "target_method_resolution": target_method_status,
            "source_recovery_mode": prod_meta.get("recovery_mode"),
            "fixed_target_rebind": fixed_target_rebind_status,
            "source_recovery_warnings": prod_meta.get("warnings") or [],
            "patch_repair_reason": prod_meta.get("repair_reason"),
            "framework_sidecars_loaded": {
                "modified_classes": bool(sidecars.get("modified_classes")),
                "build_xml": bool(sidecars.get("build_xml_text")),
            },
        },
        "primary_targets": primary_targets,
        "supporting_targets": supporting_targets,
        "target_code": target_methods,
        "auxiliary_context_refs": auxiliary_refs,
        "framework_refs": {
            "project_dir": sidecars.get("project_dir_path"),
            "build_xml_path": sidecars.get("build_xml_path"),
            "layout": sidecars.get("project_dir_layout") or {},
        },
        "source_record_ref": record.get("source_record_ref"),
        "raw_metadata_refs": unique_list(record.get("raw_metadata_refs") or []),
        "generated_at": now_iso(),
    }
    return instance_record


def build_initial_class_method_info(instance_record: dict[str, Any]) -> dict[str, Any]:
    file_map: dict[str, dict[str, Any]] = {}
    for target in instance_record.get("target_methods") or []:
        file_path = str(target.get("file_path") or "")
        if not file_path:
            continue
        file_entry = file_map.setdefault(
            file_path,
            {
                "file_path": file_path,
                "file_kind": detect_file_kind(file_path),
                "target_role": target.get("target_role") or "supporting",
                "classes": {},
            },
        )
        class_name = str(target.get("class_name") or Path(file_path).stem)
        class_entry = file_entry["classes"].setdefault(
            class_name,
            {
                "class_name": class_name,
                "class_kind": "target_class",
                "start_line": int(target.get("start_line") or 0),
                "end_line": int(target.get("end_line") or 0),
                "is_target_class": True,
                "methods": [],
            },
        )
        method_signature = str(target.get("method_signature") or "")
        if method_signature:
            class_entry["methods"].append(
                {
                    "method_signature": method_signature,
                    "method_kind": "target_method" if method_signature != "<class_scope>" else "class_scope",
                    "start_line": int(target.get("start_line") or 0),
                    "end_line": int(target.get("end_line") or 0),
                    "is_target_method": True,
                    "source_version": target.get("source_version"),
                    "resolution_status": target.get("resolution_status"),
                }
            )
    files: list[dict[str, Any]] = []
    for file_path, file_entry in sorted(file_map.items()):
        classes = []
        for class_name, class_entry in sorted(file_entry["classes"].items()):
            class_entry["methods"].sort(key=lambda item: (int(item.get("start_line") or 0), str(item.get("method_signature") or "")))
            classes.append(class_entry)
        files.append(
            {
                "file_path": file_path,
                "file_kind": file_entry["file_kind"],
                "target_role": file_entry["target_role"],
                "classes": classes,
            }
        )
    return {
        "schema_version": "bugforge.context_base.class_method_info.v1",
        "instance_id": instance_record.get("instance_id"),
        "dataset": instance_record.get("dataset"),
        "project_id": instance_record.get("project_id"),
        "target_files": instance_record.get("target_files") or [],
        "target_classes": instance_record.get("target_classes") or [],
        "target_methods": [item.get("method_signature") for item in instance_record.get("target_methods") or [] if item.get("method_signature")],
        "files": files,
        "source": "instance_record",
        "generated_at": now_iso(),
    }


def build_class_method_info(instance_record: dict[str, Any], repo_context_index: dict[str, Any] | None = None) -> dict[str, Any]:
    if not repo_context_index:
        return build_initial_class_method_info(instance_record)
    target_keys = {
        (
            str(item.get("file_path") or ""),
            str(item.get("class_name") or ""),
            str(item.get("method_signature") or ""),
        )
        for item in instance_record.get("target_methods") or []
    }
    file_map: dict[str, dict[str, Any]] = {}
    for symbol in repo_context_index.get("symbol_nodes") or []:
        file_path = str(symbol.get("file_path") or "")
        if not file_path:
            continue
        file_entry = file_map.setdefault(
            file_path,
            {
                "file_path": file_path,
                "file_kind": detect_file_kind(file_path),
                "classes": {},
            },
        )
        class_name = str(symbol.get("class_name") or Path(file_path).stem)
        symbol_kind = str(symbol.get("symbol_kind") or "")
        if symbol_kind in {"class", "test_class", "class_scope"}:
            class_entry = file_entry["classes"].setdefault(
                class_name,
                {
                    "class_name": class_name,
                    "class_kind": symbol_kind,
                    "start_line": int(symbol.get("start_line") or 0),
                    "end_line": int(symbol.get("end_line") or 0),
                    "is_target_class": False,
                    "methods": [],
                },
            )
            if symbol_kind == "class_scope":
                class_entry["is_target_class"] = True
            continue
        class_entry = file_entry["classes"].setdefault(
            class_name,
            {
                "class_name": class_name,
                "class_kind": "class" if file_entry["file_kind"] != "test_source" else "test_class",
                "start_line": 0,
                "end_line": 0,
                "is_target_class": False,
                "methods": [],
            },
        )
        signature = str(symbol.get("signature") or "")
        class_entry["methods"].append(
            {
                "method_signature": signature,
                "method_kind": symbol_kind,
                "start_line": int(symbol.get("start_line") or 0),
                "end_line": int(symbol.get("end_line") or 0),
                "is_target_method": (file_path, class_name, signature) in target_keys,
            }
        )
    files: list[dict[str, Any]] = []
    for file_path, file_entry in sorted(file_map.items()):
        classes = []
        for class_name, class_entry in sorted(file_entry["classes"].items()):
            if (file_path, class_name, "<class_scope>") in target_keys:
                class_entry["is_target_class"] = True
            class_entry["methods"].sort(key=lambda item: (int(item.get("start_line") or 0), str(item.get("method_signature") or "")))
            classes.append(class_entry)
        files.append({"file_path": file_path, "file_kind": file_entry["file_kind"], "classes": classes})
    return {
        "schema_version": "bugforge.context_base.class_method_info.v1",
        "instance_id": instance_record.get("instance_id"),
        "dataset": instance_record.get("dataset"),
        "project_id": instance_record.get("project_id"),
        "target_files": instance_record.get("target_files") or [],
        "target_classes": instance_record.get("target_classes") or [],
        "target_methods": [item.get("method_signature") for item in instance_record.get("target_methods") or [] if item.get("method_signature")],
        "files": files,
        "source": "repo_context_index",
        "generated_at": now_iso(),
    }


def persist_instance_records(records: list[dict[str, Any]], output_root: Path) -> None:
    paths = context_paths(output_root)
    ensure_dir(paths["manifest_dir"])
    for record in records:
        ensure_dir(instance_dir(output_root, str(record.get("instance_id") or "")))
        write_json(instance_record_path(output_root, str(record.get("instance_id") or "")), record)
        write_json(class_method_info_path(output_root, str(record.get("instance_id") or "")), build_initial_class_method_info(record))
    manifest_records = sorted(records, key=lambda item: str(item.get("instance_id") or ""))
    write_jsonl(paths["instance_manifest"], manifest_records)


def build_instance_records(
    *,
    output_root: Path = DEFAULT_OUTPUT_ROOT,
    instance_id: str | None = None,
    project_id: str | None = None,
    limit: int | None = None,
    prefer_ast: bool = False,
    extra_normalized_paths: list[str] | None = None,
) -> list[dict[str, Any]]:
    instance_map = load_normalized_instance_map(extra_normalized_paths)
    selected = select_instances(instance_map, instance_id=instance_id, project_id=project_id, limit=limit)
    built = [build_instance_record(record, output_root=output_root, prefer_ast=prefer_ast) for record in selected]
    persist_instance_records(built, output_root)
    return built


def load_instance_record(instance_id: str, output_root: Path) -> dict[str, Any]:
    path = instance_record_path(output_root, instance_id)
    payload = load_json_if_exists(path)
    if isinstance(payload, dict) and payload.get("test_context_policy") == TEST_CONTEXT_POLICY:
        return payload
    built = build_instance_records(output_root=output_root, instance_id=instance_id)
    if not built:
        raise KeyError(f"Unable to build instance record for {instance_id}")
    return built[0]


def detect_file_kind(file_path: str) -> str:
    normalized = normalize_local_source_path(file_path).lower()
    if not normalized:
        return "text"
    if normalized.endswith(".java") and ("/src/test/" in normalized or normalized.startswith("src/test/")):
        return "test_source"
    if normalized.endswith(".java"):
        return "prod_source"
    if "readme" in normalized:
        return "doc"
    if normalized.endswith(".xml"):
        return "build"
    return "text"


def add_file_node(index_payload: dict[str, Any], file_path: str, file_kind: str) -> str:
    node_id = stable_id("file", file_path, file_kind)
    index_payload["file_nodes"].append({"node_id": node_id, "node_type": "FileNode", "file_path": file_path, "file_kind": file_kind})
    return node_id


def append_relation(
    index_payload: dict[str, Any],
    relation_type: str,
    from_id: str,
    to_id: str,
    **extra: Any,
) -> None:
    relation = {"type": relation_type, "from_id": from_id, "to_id": to_id}
    if extra:
        relation.update(extra)
    index_payload["relations"].append(relation)


def add_symbol_node(
    index_payload: dict[str, Any],
    *,
    instance_id: str,
    file_path: str,
    symbol_kind: str,
    class_name: str,
    signature: str,
    start_line: int,
    end_line: int,
) -> str:
    node_id = stable_id("symbol", instance_id, file_path, symbol_kind, class_name, signature, start_line, end_line)
    index_payload["symbol_nodes"].append(
        {
            "node_id": node_id,
            "node_type": "SymbolNode",
            "symbol_kind": symbol_kind,
            "file_path": file_path,
            "class_name": class_name,
            "signature": signature,
            "start_line": start_line,
            "end_line": end_line,
        }
    )
    return node_id


def add_text_node(
    index_payload: dict[str, Any],
    *,
    title: str,
    text: str,
    file_path: str = "",
    role: str = "text",
    start_line: int | None = None,
    end_line: int | None = None,
    chunk_index: int | None = None,
    total_chunks: int | None = None,
) -> str:
    node_id = stable_id(
        "text",
        title,
        file_path,
        role,
        start_line or 0,
        end_line or 0,
        chunk_index or 0,
        hashlib.sha1(text.encode("utf-8")).hexdigest()[:8],
    )
    index_payload["text_nodes"].append(
        {
            "node_id": node_id,
            "node_type": "TextNode",
            "title": title,
            "role": role,
            "file_path": file_path,
            "text": text,
            "start_line": start_line,
            "end_line": end_line,
            "chunk_index": chunk_index,
            "total_chunks": total_chunks,
        }
    )
    return node_id


def split_text_into_chunks(text: str, *, max_lines: int = 40, max_chars: int = 2200) -> list[dict[str, Any]]:
    raw_lines = text.splitlines()
    if not raw_lines:
        compact = compact_ws(text)
        if not compact:
            return []
        raw_lines = [compact]
    chunks: list[dict[str, Any]] = []
    current_lines: list[str] = []
    current_start = 1
    current_chars = 0
    total_lines = len(raw_lines)
    for line_no, line in enumerate(raw_lines, start=1):
        next_chars = current_chars + len(line) + (1 if current_lines else 0)
        should_flush = bool(current_lines) and (len(current_lines) >= max_lines or next_chars > max_chars)
        if should_flush:
            chunks.append(
                {
                    "start_line": current_start,
                    "end_line": line_no - 1,
                    "text": "\n".join(current_lines).strip(),
                }
            )
            current_lines = [line]
            current_start = line_no
            current_chars = len(line)
            continue
        current_lines.append(line)
        current_chars = next_chars
    if current_lines:
        chunks.append(
            {
                "start_line": current_start,
                "end_line": total_lines,
                "text": "\n".join(current_lines).strip(),
            }
        )
    return [chunk for chunk in chunks if compact_ws(chunk.get("text"))]


def append_text_chunks(
    *,
    index_payload: dict[str, Any],
    instance_id: str,
    title: str,
    text: str,
    role: str,
    source: str,
    file_path: str = "",
    file_kind: str | None = None,
    max_lines: int = 40,
    max_chars: int = 2200,
) -> list[str]:
    chunks = split_text_into_chunks(text, max_lines=max_lines, max_chars=max_chars)
    if not chunks:
        return []
    file_kind = file_kind or detect_file_kind(file_path)
    file_node_id = ""
    if file_path:
        file_node_id = add_file_node(index_payload, file_path, file_kind)
    text_ids: list[str] = []
    previous_text_id = ""
    total_chunks = len(chunks)
    for idx, chunk in enumerate(chunks, start=1):
        chunk_text = str(chunk.get("text") or "").strip()
        if not chunk_text:
            continue
        text_id = add_text_node(
            index_payload,
            title=title,
            text=chunk_text,
            file_path=file_path,
            role=role,
            start_line=int(chunk.get("start_line") or 0) or None,
            end_line=int(chunk.get("end_line") or 0) or None,
            chunk_index=idx,
            total_chunks=total_chunks,
        )
        if file_node_id:
            append_relation(index_payload, "HAS_TEXT", file_node_id, text_id)
        if previous_text_id:
            append_relation(index_payload, "NEXT_CHUNK", previous_text_id, text_id)
        index_payload["context_units"].append(
            make_context_unit(
                instance_id=instance_id,
                file_path=file_path,
                symbol_id=text_id,
                class_name="",
                method_signature="",
                start_line=int(chunk.get("start_line") or 0) or None,
                end_line=int(chunk.get("end_line") or 0) or None,
                role=role,
                source=source,
                snippet_text=chunk_text,
                extra={
                    "file_kind": file_kind,
                    "chunk_index": idx,
                    "total_chunks": total_chunks,
                },
            )
        )
        previous_text_id = text_id
        text_ids.append(text_id)
    return text_ids


def make_context_unit(
    *,
    instance_id: str,
    file_path: str,
    symbol_id: str,
    class_name: str,
    method_signature: str,
    start_line: int | None,
    end_line: int | None,
    role: str,
    source: str,
    snippet_text: str,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    payload = {
        "context_id": stable_id(
            "ctx",
            instance_id,
            file_path,
            symbol_id,
            role,
            source,
            start_line or 0,
            end_line or 0,
            hashlib.sha1(snippet_text.encode("utf-8")).hexdigest()[:8],
        ),
        "snippet_text": snippet_text,
        "file_path": file_path,
        "symbol_id": symbol_id,
        "class_name": class_name,
        "method_signature": method_signature,
        "start_line": start_line,
        "end_line": end_line,
        "role": role,
        "source": source,
    }
    if extra:
        payload.update(extra)
    return payload


def build_prod_file_context(
    *,
    instance_record: dict[str, Any],
    index_payload: dict[str, Any],
    file_path: str,
    snapshot: dict[str, Any],
    target_methods: list[dict[str, Any]],
) -> None:
    file_node_id = add_file_node(index_payload, file_path, "prod_source")
    after_index = snapshot.get("after_index") or {"classes": []}
    after_source = str(snapshot.get("after_source") or "")
    target_method_keys = {
        (
            str(item.get("class_name") or ""),
            compact_ws(str(item.get("method_signature") or "")),
            int(item.get("start_line") or 0),
            int(item.get("end_line") or 0),
        )
        for item in target_methods
        if str(item.get("file_path") or "") == file_path and str(item.get("method_signature") or "") != "<class_scope>"
    }
    target_file_paths = {str(item.get("file_path") or "") for item in target_methods if str(item.get("file_path") or "")}
    is_target_file = file_path in target_file_paths
    class_ids_in_file: list[str] = []
    for class_info in after_index.get("classes") or []:
        class_id = add_symbol_node(
            index_payload,
            instance_id=str(instance_record.get("instance_id") or ""),
            file_path=file_path,
            symbol_kind="class",
            class_name=str(class_info.get("className") or ""),
            signature=str(class_info.get("className") or ""),
            start_line=int(class_info.get("startLine") or 0),
            end_line=int(class_info.get("endLine") or 0),
        )
        append_relation(index_payload, "DECLARES", file_node_id, class_id)
        class_ids_in_file.append(class_id)
        method_ids_in_class: list[str] = []
        for method in class_info.get("methods") or []:
            signature = compact_ws(method.get("signature") or method.get("name") or "")
            method_id = add_symbol_node(
                index_payload,
                instance_id=str(instance_record.get("instance_id") or ""),
                file_path=file_path,
                symbol_kind="method",
                class_name=str(class_info.get("className") or ""),
                signature=signature,
                start_line=int(method.get("startLine") or 0),
                end_line=int(method.get("endLine") or 0),
            )
            append_relation(index_payload, "CONTAINS", class_id, method_id)
            method_ids_in_class.append(method_id)
            snippet = extract_line_span(after_source, method.get("startLine"), method.get("endLine"), with_numbers=False)
            if not compact_ws(snippet):
                continue
            role = "sibling_method" if is_target_file else "cross_class_method"
            target_key = (str(class_info.get("className") or ""), signature, int(method.get("startLine") or 0), int(method.get("endLine") or 0))
            if target_key in target_method_keys:
                role = "target_method"
            unit = make_context_unit(
                instance_id=str(instance_record.get("instance_id") or ""),
                file_path=file_path,
                symbol_id=method_id,
                class_name=str(class_info.get("className") or ""),
                method_signature=signature,
                start_line=int(method.get("startLine") or 0),
                end_line=int(method.get("endLine") or 0),
                role=role,
                source="repo_context_index",
                snippet_text=snippet,
                extra={"file_kind": "prod_source"},
            )
            index_payload["context_units"].append(unit)
        for previous_method_id, next_method_id in zip(method_ids_in_class, method_ids_in_class[1:]):
            append_relation(index_payload, "SAME_CLASS", previous_method_id, next_method_id)
    for previous_class_id, next_class_id in zip(class_ids_in_file, class_ids_in_file[1:]):
        append_relation(index_payload, "SAME_FILE", previous_class_id, next_class_id)
    for target in target_methods:
        if str(target.get("file_path") or "") != file_path:
            continue
        if str(target.get("method_signature") or "") != "<class_scope>":
            continue
        target_class_id = add_symbol_node(
            index_payload,
            instance_id=str(instance_record.get("instance_id") or ""),
            file_path=file_path,
            symbol_kind="class_scope",
            class_name=str(target.get("class_name") or ""),
            signature="<class_scope>",
            start_line=int(target.get("start_line") or 0),
            end_line=int(target.get("end_line") or 0),
        )
        append_relation(index_payload, "PATCH_TOUCHES", str(instance_record.get("instance_id") or ""), target_class_id)
        index_payload["context_units"].append(
            make_context_unit(
                instance_id=str(instance_record.get("instance_id") or ""),
                file_path=file_path,
                symbol_id=target_class_id,
                class_name=str(target.get("class_name") or ""),
                method_signature="<class_scope>",
                start_line=int(target.get("start_line") or 0),
                end_line=int(target.get("end_line") or 0),
                role="target_class_scope",
                source="repo_context_index",
                snippet_text=str(target.get("snippet_text") or ""),
                extra={"file_kind": "prod_source"},
            )
        )
    for target in target_methods:
        if str(target.get("file_path") or "") != file_path:
            continue
        symbol_id = str(target.get("symbol_id") or "")
        if symbol_id:
            append_relation(index_payload, "PATCH_TOUCHES", str(instance_record.get("instance_id") or ""), symbol_id)
    prod_blocks = instance_record.get("prod_patch", {}).get("blocks") or []
    for block in prod_blocks:
        if str(block.get("file_path") or "") != file_path:
            continue
        patch_snippet = []
        for line in block.get("before_lines") or []:
            patch_snippet.append(f"- {line}")
        for line in block.get("after_lines") or []:
            patch_snippet.append(f"+ {line}")
        if not patch_snippet:
            continue
        index_payload["context_units"].append(
            make_context_unit(
                instance_id=str(instance_record.get("instance_id") or ""),
                file_path=file_path,
                symbol_id="",
                class_name="",
                method_signature="",
                start_line=block.get("after_start") or block.get("before_start"),
                end_line=block.get("after_end") or block.get("before_end"),
                role="patch_hunk",
                source="prod_patch",
                snippet_text="\n".join(patch_snippet),
                extra={"file_kind": "prod_source", "hunk_index": block.get("hunk_index"), "block_index": block.get("block_index")},
            )
        )


def link_prod_cross_class_relations(
    *,
    index_payload: dict[str, Any],
    prod_sources: dict[str, dict[str, Any]],
) -> None:
    method_symbol_by_key: dict[tuple[str, str, str], str] = {}
    class_symbol_by_name: dict[str, str] = {}
    method_symbols_by_class_and_name: dict[tuple[str, str], list[str]] = defaultdict(list)
    for symbol in index_payload.get("symbol_nodes") or []:
        file_path = str(symbol.get("file_path") or "")
        class_name = str(symbol.get("class_name") or "")
        signature = compact_ws(str(symbol.get("signature") or ""))
        symbol_kind = str(symbol.get("symbol_kind") or "")
        node_id = str(symbol.get("node_id") or "")
        if symbol_kind in {"class", "class_scope"} and class_name and node_id and class_name not in class_symbol_by_name:
            class_symbol_by_name[class_name] = node_id
        if symbol_kind != "method" or not file_path or not class_name or not signature or not node_id:
            continue
        method_symbol_by_key[(file_path, class_name, signature)] = node_id
        method_name = extract_method_name_from_signature(signature)
        if method_name:
            method_symbols_by_class_and_name[(class_name, method_name)].append(node_id)

    for file_path, snapshot in sorted(prod_sources.items()):
        after_source = str(snapshot.get("after_source") or "")
        after_index = snapshot.get("after_index") or {"classes": []}
        if not compact_ws(after_source):
            continue
        import_map = source_import_map(after_source)
        package_name = extract_java_package(after_source)
        field_types = field_type_map_from_source(after_source)
        for class_info in after_index.get("classes") or []:
            class_name = str(class_info.get("className") or "")
            for method in class_info.get("methods") or []:
                signature = compact_ws(method.get("signature") or method.get("name") or "")
                method_symbol_id = method_symbol_by_key.get((file_path, class_name, signature))
                if not method_symbol_id:
                    continue
                snippet = extract_line_span(after_source, method.get("startLine"), method.get("endLine"), with_numbers=False)
                receiver_calls = receiver_method_calls_from_text(snippet)
                if not receiver_calls:
                    continue
                parameter_types = parameter_type_map_from_signature(signature)
                for receiver_name, called_methods in receiver_calls.items():
                    declared_type = parameter_types.get(receiver_name) or field_types.get(receiver_name) or ""
                    fqcn = resolve_java_type_fqcn(declared_type, import_map, package_name)
                    if not fqcn or fqcn == class_name:
                        continue
                    target_class_symbol = class_symbol_by_name.get(fqcn)
                    if target_class_symbol:
                        append_relation(
                            index_payload,
                            "USES_TYPE",
                            method_symbol_id,
                            target_class_symbol,
                            receiver_name=receiver_name,
                            referenced_methods=list(called_methods),
                        )
                    for called_method in called_methods:
                        for target_method_symbol in method_symbols_by_class_and_name.get((fqcn, called_method), []):
                            append_relation(
                                index_payload,
                                "CALLS",
                                method_symbol_id,
                                target_method_symbol,
                                receiver_name=receiver_name,
                                call_name=called_method,
                            )


def build_test_file_context(
    *,
    instance_record: dict[str, Any],
    index_payload: dict[str, Any],
    file_path: str,
    fixed_source: str,
    fixed_index: dict[str, Any],
) -> None:
    file_node_id = add_file_node(index_payload, file_path, "test_source")
    class_ids_in_file: list[str] = []
    for class_info in fixed_index.get("classes") or []:
        class_id = add_symbol_node(
            index_payload,
            instance_id=str(instance_record.get("instance_id") or ""),
            file_path=file_path,
            symbol_kind="test_class",
            class_name=str(class_info.get("className") or ""),
            signature=str(class_info.get("className") or ""),
            start_line=int(class_info.get("startLine") or 0),
            end_line=int(class_info.get("endLine") or 0),
        )
        append_relation(index_payload, "DECLARES", file_node_id, class_id)
        class_ids_in_file.append(class_id)
        method_ids_in_class: list[str] = []
        for method in class_info.get("methods") or []:
            start, end = int(method.get("startLine") or 0), int(method.get("endLine") or 0)
            if start <= 0 or end < start:
                continue
            snippet = extract_line_span(fixed_source, start, end, with_numbers=False)
            signature = str(method.get("signature") or method.get("name") or "")
            name = str(method.get("name") or extract_method_name_from_signature(signature))
            is_test = (
                method.get("isTestMethod") or name.startswith("test")
                or re.search(r"@(?:org\.junit\.)?Test\b", snippet)
            )
            if not snippet.strip() or not is_test:
                continue
            args = dict(
                instance_id=str(instance_record.get("instance_id") or ""),
                file_path=file_path, class_name=str(class_info.get("className") or ""),
                start_line=start, end_line=end,
            )
            method_id = add_symbol_node(index_payload, symbol_kind="test_method", signature=signature, **args)
            index_payload["context_units"].append(make_context_unit(
                **args, symbol_id=method_id, method_signature=signature, role="relevant_test",
                source="fixed_test_source", snippet_text=snippet, extra={"file_kind": "test_source"},
            ))
            append_relation(index_payload, "CONTAINS", class_id, method_id)
            method_ids_in_class.append(method_id)
        for previous_method_id, next_method_id in zip(method_ids_in_class, method_ids_in_class[1:]):
            append_relation(index_payload, "SAME_CLASS", previous_method_id, next_method_id)
    for previous_class_id, next_class_id in zip(class_ids_in_file, class_ids_in_file[1:]):
        append_relation(index_payload, "SAME_FILE", previous_class_id, next_class_id)


def build_text_context(index_payload: dict[str, Any], instance_record: dict[str, Any], recovery_handle: Any) -> None:
    issue_parts = []
    for issue_ref in instance_record.get("issue_refs") or []:
        if issue_ref.get("type") != "issue":
            continue
        for key in ("issue_id", "summary", "url"):
            value = compact_ws(issue_ref.get(key))
            if value:
                issue_parts.append(value)
    if issue_parts:
        text = " | ".join(issue_parts)
        append_text_chunks(
            index_payload=index_payload,
            instance_id=str(instance_record.get("instance_id") or ""),
            title="issue_ref",
            text=text,
            role="issue_text",
            source="issue_ref",
        )
    framework_refs = instance_record.get("framework_refs") or {}
    build_xml_path = compact_ws(framework_refs.get("build_xml_path"))
    if build_xml_path:
        build_path = Path(build_xml_path)
        if build_path.exists():
            build_text = build_path.read_text(encoding="utf-8", errors="replace")
            append_text_chunks(
                index_payload=index_payload,
                instance_id=str(instance_record.get("instance_id") or ""),
                title="build_xml",
                text=build_text,
                role="build_hint",
                source="framework_build_xml",
                file_path=build_path.as_posix(),
                file_kind="build",
            )
    readme_payload = try_read_repo_readme(recovery_handle, instance_record)
    if readme_payload:
        file_path = str(readme_payload.get("file_path") or "")
        text = str(readme_payload.get("text") or "")
        append_text_chunks(
            index_payload=index_payload,
            instance_id=str(instance_record.get("instance_id") or ""),
            title="readme",
            text=text,
            role="readme_text",
            source="repo_readme",
            file_path=file_path,
            file_kind="doc",
        )


def link_tests_to_targets(index_payload: dict[str, Any]) -> None:
    """Give a direct edge only to tests that reference the target in their own source."""
    targets = {}
    for unit in index_payload["context_units"]:
        if not unit.get("symbol_id"):
            continue
        if unit.get("role") == "target_method":
            name = extract_method_name_from_signature(str(unit.get("method_signature") or ""))
            if name:
                targets[unit["symbol_id"]] = re.compile(rf"(?<![\w$]){re.escape(name)}\s*\(")
        elif unit.get("role") == "target_class_scope":
            name = str(unit.get("class_name") or "").rsplit(".", 1)[-1]
            if name:
                targets[unit["symbol_id"]] = re.compile(rf"(?<![\w$]){re.escape(name)}(?![\w$])")
    for unit in index_payload["context_units"]:
        if unit.get("role") != "relevant_test" or not unit.get("symbol_id"):
            continue
        snippet = strip_java_comments(str(unit.get("snippet_text") or ""))
        for target_symbol, pattern in targets.items():
            if pattern.search(snippet):
                append_relation(index_payload, "TESTS", unit["symbol_id"], target_symbol)
                append_relation(index_payload, "TESTED_BY", target_symbol, unit["symbol_id"])


def dedupe_relations(relations: list[dict[str, Any]]) -> list[dict[str, Any]]:
    deduped: list[dict[str, Any]] = []
    seen: set[str] = set()
    for relation in relations:
        key = json.dumps(relation, sort_keys=True, ensure_ascii=False)
        if key in seen:
            continue
        seen.add(key)
        deduped.append(relation)
    return deduped


def dedupe_context_units(context_units: list[dict[str, Any]]) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str, int, int]] = set()
    for unit in context_units:
        key = (
            str(unit.get("file_path") or ""),
            str(unit.get("role") or ""),
            hashlib.sha1(str(unit.get("snippet_text") or "").encode("utf-8")).hexdigest()[:12],
            int(unit.get("start_line") or 0),
            int(unit.get("end_line") or 0),
        )
        if key in seen:
            continue
        seen.add(key)
        result.append(unit)
    return result


def dedupe_nodes_by_id(nodes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    seen: set[str] = set()
    for node in nodes:
        node_id = str(node.get("node_id") or "")
        if not node_id or node_id in seen:
            continue
        seen.add(node_id)
        result.append(node)
    return result


def sanitize_runtime_context_unit(unit: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in unit.items() if not str(key).startswith("_")}


def extract_method_name_from_signature(signature: str) -> str:
    match = re.search(r"([A-Za-z_][A-Za-z0-9_]*)\s*\(", signature or "")
    return match.group(1) if match else ""


def runtime_method_symbols(
    runtime_repo_context_index: dict[str, Any],
    *,
    file_path: str | None = None,
    class_name: str | None = None,
) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for symbol in runtime_repo_context_index.get("symbol_nodes") or []:
        if str(symbol.get("symbol_kind") or "") not in RUNTIME_METHOD_SYMBOL_KINDS:
            continue
        if file_path and str(symbol.get("file_path") or "") != file_path:
            continue
        if class_name and str(symbol.get("class_name") or "") != class_name:
            continue
        result.append(symbol)
    result.sort(
        key=lambda item: (
            str(item.get("file_path") or ""),
            str(item.get("class_name") or ""),
            int(item.get("start_line") or 0),
            str(item.get("signature") or ""),
        )
    )
    return result


def runtime_context_unit_by_symbol(runtime_repo_context_index: dict[str, Any]) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for unit in runtime_repo_context_index.get("context_units") or []:
        symbol_id = str(unit.get("symbol_id") or "")
        if not symbol_id or not str(unit.get("snippet_text") or "").strip():
            continue
        result.setdefault(symbol_id, unit)
    return result


def filter_field_related_method_symbols(
    runtime_repo_context_index: dict[str, Any],
    methods: list[dict[str, Any]],
    field_names: list[str],
) -> tuple[list[tuple[dict[str, Any], list[str]]], list[str]]:
    fields = unique_list([str(name) for name in field_names if compact_ws(name)])
    if not fields:
        return [], []
    snippets_by_symbol = runtime_context_unit_by_symbol(runtime_repo_context_index)
    related: list[tuple[dict[str, Any], list[str]]] = []
    for symbol in methods:
        symbol_id = str(symbol.get("node_id") or "")
        unit = snippets_by_symbol.get(symbol_id) or {}
        snippet = str(unit.get("snippet_text") or "")
        if not snippet:
            continue
        matched = [field for field in fields if java_identifier_references(snippet, field)]
        if matched:
            related.append((symbol, matched))
    return related, fields


def find_runtime_method_symbol(
    runtime_repo_context_index: dict[str, Any],
    target: dict[str, Any],
) -> dict[str, Any] | None:
    file_path = str(target.get("file_path") or "")
    class_name = str(target.get("class_name") or "")
    signature = str(target.get("method_signature") or "")
    method_name = str(target.get("method_name") or "")
    anchor_lines = [int(line) for line in target.get("anchor_lines") or [] if line is not None]
    candidates = runtime_method_symbols(runtime_repo_context_index, file_path=file_path or None, class_name=class_name or None)
    if signature:
        for symbol in candidates:
            if str(symbol.get("signature") or "") == signature:
                return symbol
    if method_name:
        for symbol in candidates:
            if extract_method_name_from_signature(str(symbol.get("signature") or "")) == method_name:
                return symbol
    if anchor_lines:
        overlapped: list[tuple[int, dict[str, Any]]] = []
        for symbol in candidates:
            start_line = int(symbol.get("start_line") or 0)
            end_line = int(symbol.get("end_line") or start_line)
            if any(start_line <= line <= end_line for line in anchor_lines):
                overlapped.append((max(end_line - start_line, 0), symbol))
        if overlapped:
            overlapped.sort(key=lambda item: item[0])
            return overlapped[0][1]
    if len(candidates) == 1:
        return candidates[0]
    return None


def method_target_unit_entry(
    instance_id: str,
    symbol: dict[str, Any],
    *,
    source_target_kind: str,
    origin_target: dict[str, Any],
    source_unit: dict[str, Any] | None = None,
    matched_field_dependency_names: list[str] | None = None,
) -> dict[str, Any]:
    file_path = str(symbol.get("file_path") or "")
    class_name = str(symbol.get("class_name") or "")
    signature = str(symbol.get("signature") or "")
    start_line = int(symbol.get("start_line") or 0)
    end_line = int(symbol.get("end_line") or start_line)
    source_unit = dict(source_unit or {})
    method_source = str(source_unit.get("snippet_text") or "")
    return {
        "method_target_id": stable_id("mtu", instance_id, file_path, class_name, signature, start_line, end_line),
        "symbol_id": str(symbol.get("node_id") or ""),
        "file_path": file_path,
        "file_kind": detect_file_kind(file_path),
        "class_name": class_name,
        "method_name": extract_method_name_from_signature(signature),
        "method_signature": signature,
        "start_line": start_line,
        "end_line": end_line,
        "method_source": method_source,
        "source_version": "fixed",
        "source_authority": str(origin_target.get("source_authority") or "runtime_fixed_context_unit"),
        "fixed_rebind_status": str(origin_target.get("fixed_rebind_status") or ""),
        "target_role": str(origin_target.get("target_role") or "supporting"),
        "source_target_kind": source_target_kind,
        "origin_target_signature": str(origin_target.get("method_signature") or ""),
        "origin_target_role": str(origin_target.get("target_role") or "supporting"),
        "origin_field_dependency_names": unique_list(origin_target.get("field_dependency_names") or []),
        "origin_source_version": str(origin_target.get("origin_source_version") or origin_target.get("source_version") or ""),
        "origin_resolution_status": str(origin_target.get("origin_resolution_status") or origin_target.get("resolution_status") or ""),
        "origin_start_line": int(origin_target.get("origin_start_line") or origin_target.get("start_line") or 0),
        "origin_end_line": int(origin_target.get("origin_end_line") or origin_target.get("end_line") or 0),
        "matched_field_dependency_names": unique_list(matched_field_dependency_names or []),
    }


def build_method_target_units(
    instance_record: dict[str, Any],
    runtime_repo_context_index: dict[str, Any],
) -> dict[str, Any]:
    instance_id = str(instance_record.get("instance_id") or "")
    target_units: list[dict[str, Any]] = []
    unresolved_origin_targets: list[dict[str, Any]] = []
    seen: set[str] = set()
    expanded_from_class_scope = 0
    expanded_from_field_related_class_scope = 0
    expanded_from_class_scope_field_fallback = 0
    resolved_from_method = 0
    snippets_by_symbol = runtime_context_unit_by_symbol(runtime_repo_context_index)
    for target in instance_record.get("target_methods") or []:
        signature = str(target.get("method_signature") or "")
        if signature and signature != "<class_scope>":
            symbol = find_runtime_method_symbol(runtime_repo_context_index, target)
            if symbol is None:
                unresolved_origin_targets.append(
                    {
                        "file_path": str(target.get("file_path") or ""),
                        "class_name": str(target.get("class_name") or ""),
                        "method_signature": signature,
                    }
                )
                continue
            unit = method_target_unit_entry(
                instance_id,
                symbol,
                source_target_kind="resolved_method",
                origin_target=target,
                source_unit=snippets_by_symbol.get(str(symbol.get("node_id") or "")),
            )
            method_target_id = str(unit.get("method_target_id") or "")
            if method_target_id in seen:
                continue
            seen.add(method_target_id)
            target_units.append(unit)
            resolved_from_method += 1
            continue
        class_methods = runtime_method_symbols(
            runtime_repo_context_index,
            file_path=str(target.get("file_path") or "") or None,
            class_name=str(target.get("class_name") or "") or None,
        )
        if not class_methods:
            unresolved_origin_targets.append(
                {
                    "file_path": str(target.get("file_path") or ""),
                    "class_name": str(target.get("class_name") or ""),
                    "method_signature": signature or "<class_scope>",
                }
            )
            continue
        field_related_methods, field_dependency_names = filter_field_related_method_symbols(
            runtime_repo_context_index,
            class_methods,
            list(target.get("field_dependency_names") or []),
        )
        if field_related_methods:
            expansion_source = "expanded_from_class_scope_field_related"
            expansion_symbols = field_related_methods
        elif field_dependency_names:
            expansion_source = "expanded_from_class_scope_no_field_match"
            expansion_symbols = [(symbol, []) for symbol in class_methods]
        else:
            expansion_source = "expanded_from_class_scope"
            expansion_symbols = [(symbol, []) for symbol in class_methods]

        for symbol, matched_fields in expansion_symbols:
            unit = method_target_unit_entry(
                instance_id,
                symbol,
                source_target_kind=expansion_source,
                origin_target=target,
                matched_field_dependency_names=matched_fields,
                source_unit=snippets_by_symbol.get(str(symbol.get("node_id") or "")),
            )
            method_target_id = str(unit.get("method_target_id") or "")
            if method_target_id in seen:
                continue
            seen.add(method_target_id)
            target_units.append(unit)
            if expansion_source == "expanded_from_class_scope_field_related":
                expanded_from_field_related_class_scope += 1
            elif expansion_source == "expanded_from_class_scope_no_field_match":
                expanded_from_class_scope_field_fallback += 1
            else:
                expanded_from_class_scope += 1
    target_units.sort(
        key=lambda item: (
            0 if str(item.get("target_role") or "") == "primary" else 1,
            str(item.get("file_path") or ""),
            str(item.get("class_name") or ""),
            int(item.get("start_line") or 0),
            str(item.get("method_signature") or ""),
        )
    )
    return {
        "schema_version": "bugforge.context_base.method_target_units.v2",
        "test_context_policy": TEST_CONTEXT_POLICY,
        "instance_id": instance_record.get("instance_id"),
        "dataset": instance_record.get("dataset"),
        "project_id": instance_record.get("project_id"),
        "target_units": target_units,
        "build_status": {
            "resolved_from_method": resolved_from_method,
            "expanded_from_class_scope": expanded_from_class_scope,
            "expanded_from_class_scope_field_related": expanded_from_field_related_class_scope,
            "expanded_from_class_scope_field_fallback": expanded_from_class_scope_field_fallback,
            "unresolved_origin_targets": unresolved_origin_targets,
        },
        "generated_at": now_iso(),
    }


def summarize_method_target_units(method_target_units: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    target_like_entries = [
        {
            "file_path": item.get("file_path"),
            "class_name": item.get("class_name"),
            "method_signature": item.get("method_signature"),
            "target_role": item.get("target_role"),
        }
        for item in method_target_units
    ]
    return summarize_primary_supporting_targets(target_like_entries)


def build_runtime_instance(
    instance_record: dict[str, Any],
    method_target_units_payload: dict[str, Any],
) -> dict[str, Any]:
    target_units = list(method_target_units_payload.get("target_units") or [])
    primary_targets, supporting_targets = summarize_method_target_units(target_units)
    target_files = unique_list([str(item.get("file_path") or "") for item in target_units if str(item.get("file_path") or "")])
    target_classes = unique_list([str(item.get("class_name") or "") for item in target_units if str(item.get("class_name") or "")])
    build_test_commands = instance_record.get("build_test_commands") or {}
    return {
        "schema_version": "bugforge.context_base.runtime_instance.v2",
        "test_context_policy": TEST_CONTEXT_POLICY,
        "instance_id": instance_record.get("instance_id"),
        "dataset": instance_record.get("dataset"),
        "project_id": instance_record.get("project_id"),
        "fixed_commit": instance_record.get("fixed_commit"),
        "target_files": target_files,
        "target_classes": target_classes,
        "primary_targets": primary_targets,
        "supporting_targets": supporting_targets,
        "method_target_unit_count": len(target_units),
        "build_test_commands": {
            "compile": build_test_commands.get("compile"),
            "test_all": build_test_commands.get("test_all"),
            "env_hints": list(build_test_commands.get("env_hints") or []),
        },
        "view_policy": {
            "fixed_only": True,
            "minimum_execution_unit": "method",
            "forbidden_runtime_sources": [
                "buggy_code",
                "patch_diff",
                "issue_text",
                "bug_description",
                "failure_trace_metadata",
            ],
            "runtime_entrypoints": [
                "method_target_units",
                "retrieve_context",
            ],
        },
        "generated_at": now_iso(),
    }


def build_runtime_class_method_info(
    runtime_instance: dict[str, Any],
    method_target_units_payload: dict[str, Any],
    runtime_repo_context_index: dict[str, Any],
) -> dict[str, Any]:
    runtime_stub_record = {
        "instance_id": runtime_instance.get("instance_id"),
        "dataset": runtime_instance.get("dataset"),
        "project_id": runtime_instance.get("project_id"),
        "target_files": runtime_instance.get("target_files") or [],
        "target_classes": runtime_instance.get("target_classes") or [],
        "target_methods": [
            {
                "file_path": item.get("file_path"),
                "class_name": item.get("class_name"),
                "method_signature": item.get("method_signature"),
            }
            for item in method_target_units_payload.get("target_units") or []
        ],
    }
    payload = build_class_method_info(runtime_stub_record, runtime_repo_context_index)
    payload["schema_version"] = "bugforge.context_base.runtime_class_method_info.v1"
    payload["source"] = "runtime_repo_context_index"
    return payload


def build_runtime_repo_context_index(
    instance_record: dict[str, Any],
    repo_context_index: dict[str, Any],
) -> dict[str, Any]:
    file_nodes = dedupe_nodes_by_id(
        [
            dict(node)
            for node in repo_context_index.get("file_nodes") or []
            if str(node.get("file_kind") or "") in RUNTIME_ALLOWED_FILE_KINDS
        ]
    )
    symbol_nodes = dedupe_nodes_by_id(
        [
            dict(node)
            for node in repo_context_index.get("symbol_nodes") or []
            if detect_file_kind(str(node.get("file_path") or "")) in {"prod_source", "test_source"}
        ]
    )
    text_nodes = dedupe_nodes_by_id(
        [
            dict(node)
            for node in repo_context_index.get("text_nodes") or []
            if str(node.get("role") or "") in RUNTIME_ALLOWED_TEXT_ROLES
            and detect_file_kind(str(node.get("file_path") or "")) in RUNTIME_ALLOWED_FILE_KINDS
        ]
    )
    allowed_node_ids = {
        str(node.get("node_id") or "")
        for node in file_nodes + symbol_nodes + text_nodes
        if str(node.get("node_id") or "")
    }
    relations = []
    for relation in repo_context_index.get("relations") or []:
        relation_type = str(relation.get("type") or "")
        from_id = str(relation.get("from_id") or "")
        to_id = str(relation.get("to_id") or "")
        if relation_type not in RUNTIME_ALLOWED_RELATION_TYPES:
            continue
        if from_id not in allowed_node_ids or to_id not in allowed_node_ids:
            continue
        relations.append(dict(relation))
    context_units = dedupe_context_units(
        [
            sanitize_runtime_context_unit(dict(unit))
            for unit in repo_context_index.get("context_units") or []
            if str(unit.get("role") or "") in RUNTIME_ALLOWED_CONTEXT_ROLES
            and str(unit.get("file_kind") or detect_file_kind(str(unit.get("file_path") or ""))) in RUNTIME_ALLOWED_FILE_KINDS
        ]
    )
    source_build_status = dict(repo_context_index.get("build_status") or {})
    return {
        "schema_version": "bugforge.context_base.runtime_repo_context_index.v2",
        "test_context_policy": TEST_CONTEXT_POLICY,
        "instance_id": instance_record.get("instance_id"),
        "dataset": instance_record.get("dataset"),
        "project_id": instance_record.get("project_id"),
        "file_nodes": file_nodes,
        "symbol_nodes": symbol_nodes,
        "text_nodes": text_nodes,
        "relations": dedupe_relations(relations),
        "context_units": context_units,
        "build_status": {
            "source_index_mode": source_build_status.get("source_index_mode"),
            "source_recovery_mode": source_build_status.get("source_recovery_mode"),
            "source_recovery_warnings": list(source_build_status.get("source_recovery_warnings") or []),
            "cross_class_hint_count": int(source_build_status.get("cross_class_hint_count") or 0),
            "runtime_counts": {
                "file_nodes": len(file_nodes),
                "symbol_nodes": len(symbol_nodes),
                "text_nodes": len(text_nodes),
                "relations": len(relations),
                "context_units": len(context_units),
            },
        },
        "view_policy": {
            "fixed_only": True,
            "allowed_context_roles": sorted(RUNTIME_ALLOWED_CONTEXT_ROLES),
            "allowed_relation_types": sorted(RUNTIME_ALLOWED_RELATION_TYPES),
        },
        "generated_at": now_iso(),
    }


def persist_runtime_artifacts(
    instance_record: dict[str, Any],
    repo_context_index: dict[str, Any],
    output_root: Path,
) -> None:
    runtime_repo_context_index = build_runtime_repo_context_index(instance_record, repo_context_index)
    method_target_units_payload = build_method_target_units(instance_record, runtime_repo_context_index)
    runtime_instance = build_runtime_instance(instance_record, method_target_units_payload)
    runtime_class_method_info = build_runtime_class_method_info(
        runtime_instance,
        method_target_units_payload,
        runtime_repo_context_index,
    )
    runtime_root = runtime_dir(output_root, str(instance_record.get("instance_id") or ""))
    ensure_dir(runtime_root)
    ensure_dir(runtime_context_storage_dir(output_root, str(instance_record.get("instance_id") or "")))
    write_json(runtime_instance_path(output_root, str(instance_record.get("instance_id") or "")), runtime_instance)
    write_json(method_target_units_path(output_root, str(instance_record.get("instance_id") or "")), method_target_units_payload)
    write_json(runtime_class_method_info_path(output_root, str(instance_record.get("instance_id") or "")), runtime_class_method_info)
    write_json(runtime_repo_context_index_path(output_root, str(instance_record.get("instance_id") or "")), runtime_repo_context_index)
    write_json(
        runtime_context_units_path(output_root, str(instance_record.get("instance_id") or "")),
        {
            "schema_version": "bugforge.context_base.runtime_context_units.v1",
            "instance_id": instance_record.get("instance_id"),
            "dataset": instance_record.get("dataset"),
            "project_id": instance_record.get("project_id"),
            "context_units": runtime_repo_context_index.get("context_units") or [],
            "generated_at": now_iso(),
        },
    )


def build_repo_context_index(
    instance_record: dict[str, Any],
    *,
    output_root: Path,
    prefer_ast: bool = False,
) -> dict[str, Any]:
    original_record_map = load_normalized_instance_map()
    original_record = original_record_map.get(str(instance_record.get("instance_id") or ""))
    if original_record is None:
        raise KeyError(f"Normalized record not found for {instance_record.get('instance_id')}")
    sidecars = load_framework_sidecars(original_record)
    prod_blocks, prod_sources, prod_meta = build_prod_source_artifacts(original_record, sidecars, output_root=output_root, prefer_ast=prefer_ast)
    prod_sources = overlay_prod_sources_with_defects4j_fixed_checkout(original_record, prod_sources, output_root=output_root, prefer_ast=prefer_ast)
    prod_target_methods, _target_status = resolve_prod_targets(original_record, prod_blocks, prod_sources)
    prod_target_methods, repo_fixed_rebind_status = rebind_targets_to_fixed_source(original_record, prod_target_methods, prod_sources)
    prod_sources, cross_class_hints, cross_class_warnings = augment_prod_sources_with_cross_class(
        original_record,
        sidecars,
        prod_sources,
        list(instance_record.get("target_methods") or prod_target_methods),
        output_root=output_root,
        prefer_ast=prefer_ast,
    )
    recovery_handle = build_source_recovery_handle(original_record, make_recovery_config(output_root), make_stage_config())
    index_payload = {
        "schema_version": "bugforge.context_base.repo_context_index.v2",
        "test_context_policy": TEST_CONTEXT_POLICY,
        "instance_id": instance_record.get("instance_id"),
        "dataset": "defects4j",
        "project_id": instance_record.get("project_id"),
        "file_nodes": [],
        "symbol_nodes": [],
        "text_nodes": [],
        "relations": [],
        "context_units": [],
        "build_status": {
            "source_recovery_mode": prod_meta.get("recovery_mode"),
            "source_recovery_warnings": list(prod_meta.get("warnings") or []) + list(cross_class_warnings),
            "source_orientation_by_file": dict(prod_meta.get("source_orientation_by_file") or {}),
            "source_index_mode": "heuristic" if not prefer_ast else "ast_or_heuristic",
            "fixed_target_rebind": repo_fixed_rebind_status,
            "cross_class_hint_count": len(cross_class_hints),
        },
        "generated_at": now_iso(),
    }
    target_methods = list(instance_record.get("target_methods") or [])
    for file_path, snapshot in sorted(prod_sources.items()):
        build_prod_file_context(
            instance_record=instance_record,
            index_payload=index_payload,
            file_path=file_path,
            snapshot=snapshot,
            target_methods=target_methods,
        )
    link_prod_cross_class_relations(
        index_payload=index_payload,
        prod_sources=prod_sources,
    )
    excluded_tests = load_trigger_selectors(sidecars["project_dir"], sidecars["bug_id"])
    checkout = materialize_defects4j_fixed_checkout(original_record, output_root)
    test_root = str(sidecars["project_dir_layout"]["test_root"])
    cache_dir = context_paths(output_root)["cache_dir"] / "source_index"
    index_payload["build_status"]["test_context_policy"] = TEST_CONTEXT_POLICY
    index_payload["build_status"]["test_exclusions_available"] = bool(excluded_tests)
    for test_path, fixed_source in fixed_test_sources(
        checkout, test_root, list(instance_record.get("target_files") or []), excluded_tests,
    ):
        _, fixed_index, parse_meta = build_source_indices(
            "",
            fixed_source,
            test_path,
            is_test_file=True,
            prefer_ast=prefer_ast,
            cache_dir=cache_dir,
        )
        index_payload["build_status"].setdefault("test_index_modes", []).append(
            {"file_path": test_path, "parse_mode": parse_meta.get("parse_mode"), "ast_errors": parse_meta.get("ast_errors") or []}
        )
        build_test_file_context(
            instance_record=instance_record,
            index_payload=index_payload,
            file_path=test_path,
            fixed_source=fixed_source,
            fixed_index=fixed_index,
        )
    build_text_context(index_payload, instance_record, recovery_handle)
    link_tests_to_targets(index_payload)
    index_payload["relations"] = dedupe_relations(index_payload["relations"])
    index_payload["context_units"] = dedupe_context_units(index_payload["context_units"])
    path = repo_context_index_path(output_root, str(instance_record.get("instance_id") or ""))
    ensure_dir(path.parent)
    write_json(path, index_payload)
    write_json(
        context_units_path(output_root, str(instance_record.get("instance_id") or "")),
        {
            "schema_version": "bugforge.context_base.context_units.v1",
            "instance_id": instance_record.get("instance_id"),
            "dataset": instance_record.get("dataset"),
            "project_id": instance_record.get("project_id"),
            "context_units": index_payload.get("context_units") or [],
            "generated_at": now_iso(),
        },
    )
    write_json(class_method_info_path(output_root, str(instance_record.get("instance_id") or "")), build_class_method_info(instance_record, index_payload))
    persist_runtime_artifacts(instance_record, index_payload, output_root)
    return index_payload


def load_repo_context_index(instance_id: str, output_root: Path) -> dict[str, Any]:
    path = repo_context_index_path(output_root, instance_id)
    payload = load_json_if_exists(path)
    if isinstance(payload, dict) and payload.get("test_context_policy") == TEST_CONTEXT_POLICY:
        return payload
    instance_record = load_instance_record(instance_id, output_root)
    return build_repo_context_index(instance_record, output_root=output_root)


def load_runtime_instance(instance_id: str, output_root: Path) -> dict[str, Any]:
    path = runtime_instance_path(output_root, instance_id)
    payload = load_json_if_exists(path)
    if isinstance(payload, dict) and payload.get("test_context_policy") == TEST_CONTEXT_POLICY:
        return payload
    instance_record = load_instance_record(instance_id, output_root)
    build_repo_context_index(instance_record, output_root=output_root)
    payload = load_json_if_exists(path)
    if isinstance(payload, dict) and payload.get("test_context_policy") == TEST_CONTEXT_POLICY:
        return payload
    raise KeyError(f"Unable to build runtime instance for {instance_id}")


def load_method_target_units(instance_id: str, output_root: Path) -> dict[str, Any]:
    path = method_target_units_path(output_root, instance_id)
    payload = load_json_if_exists(path)
    if isinstance(payload, dict) and payload.get("test_context_policy") == TEST_CONTEXT_POLICY:
        return payload
    instance_record = load_instance_record(instance_id, output_root)
    build_repo_context_index(instance_record, output_root=output_root)
    payload = load_json_if_exists(path)
    if isinstance(payload, dict) and payload.get("test_context_policy") == TEST_CONTEXT_POLICY:
        return payload
    raise KeyError(f"Unable to build method target units for {instance_id}")


def load_runtime_repo_context_index(instance_id: str, output_root: Path) -> dict[str, Any]:
    path = runtime_repo_context_index_path(output_root, instance_id)
    payload = load_json_if_exists(path)
    if isinstance(payload, dict) and payload.get("test_context_policy") == TEST_CONTEXT_POLICY:
        return payload
    instance_record = load_instance_record(instance_id, output_root)
    build_repo_context_index(instance_record, output_root=output_root)
    payload = load_json_if_exists(path)
    if isinstance(payload, dict) and payload.get("test_context_policy") == TEST_CONTEXT_POLICY:
        return payload
    raise KeyError(f"Unable to build runtime repo context index for {instance_id}")


def load_working_memory(instance_id: str, output_root: Path) -> dict[str, Any]:
    path = working_memory_path(output_root, instance_id)
    payload = load_json_if_exists(path)
    if isinstance(payload, dict) and payload.get("test_context_policy") == TEST_CONTEXT_POLICY:
        payload["schema_version"] = "bugforge.context_base.working_memory.v4"
        payload["instance_id"] = payload.get("instance_id") or instance_id
        payload["items"] = [sanitize_memory_unit(item) for item in payload.get("items") or [] if isinstance(item, dict)]
        payload.setdefault("queries", [])
        payload.setdefault("summary", {})
        payload["navigation_state"] = build_working_memory_navigation_state(payload)
        return refresh_working_memory_summary(payload)
    return refresh_working_memory_summary({
        "schema_version": "bugforge.context_base.working_memory.v4",
        "test_context_policy": TEST_CONTEXT_POLICY,
        "instance_id": instance_id,
        "items": [],
        "queries": [],
        "navigation_state": {
            "schema_version": "bugforge.context_base.memory_navigation_state.v1",
            "role_hotspots": [],
            "file_hotspots": [],
            "class_hotspots": [],
            "reusable_seed_nodes": [],
            "query_trails": [],
            "coaccess_pairs": [],
            "requirement_patterns": [],
            "gap_patterns": [],
            "updated_at": now_iso(),
        },
        "summary": {},
        "updated_at": now_iso(),
    })


def load_runtime_working_memory(instance_id: str, output_root: Path) -> dict[str, Any]:
    path = runtime_working_memory_path(output_root, instance_id)
    payload = load_json_if_exists(path)
    if isinstance(payload, dict) and payload.get("test_context_policy") == TEST_CONTEXT_POLICY:
        payload["schema_version"] = "bugforge.context_base.runtime_working_memory.v3"
        payload["instance_id"] = payload.get("instance_id") or instance_id
        payload["items"] = [sanitize_memory_unit(item) for item in payload.get("items") or [] if isinstance(item, dict)]
        payload.setdefault("queries", [])
        payload.setdefault("summary", {})
        payload["navigation_state"] = build_working_memory_navigation_state(payload)
        return refresh_working_memory_summary(payload)
    return refresh_working_memory_summary({
        "schema_version": "bugforge.context_base.runtime_working_memory.v3",
        "test_context_policy": TEST_CONTEXT_POLICY,
        "instance_id": instance_id,
        "items": [],
        "queries": [],
        "navigation_state": {
            "schema_version": "bugforge.context_base.memory_navigation_state.v1",
            "role_hotspots": [],
            "file_hotspots": [],
            "class_hotspots": [],
            "reusable_seed_nodes": [],
            "query_trails": [],
            "coaccess_pairs": [],
            "requirement_patterns": [],
            "gap_patterns": [],
            "updated_at": now_iso(),
        },
        "summary": {},
        "updated_at": now_iso(),
    })


def persist_working_memory(memory: dict[str, Any], output_root: Path) -> None:
    path = working_memory_path(output_root, str(memory.get("instance_id") or ""))
    ensure_dir(path.parent)
    memory["updated_at"] = now_iso()
    write_json(path, memory)


def persist_runtime_working_memory(memory: dict[str, Any], output_root: Path) -> None:
    path = runtime_working_memory_path(output_root, str(memory.get("instance_id") or ""))
    ensure_dir(path.parent)
    memory["updated_at"] = now_iso()
    write_json(path, memory)


def normalize_query_payload(query: dict[str, Any]) -> dict[str, Any]:
    selector = query.get("target_selector") or {}
    return {
        "target_selector": {
            "files": unique_list(selector.get("files") or []),
            "classes": unique_list(selector.get("classes") or []),
            "methods": unique_list(selector.get("methods") or []),
        },
        "purpose": str(query.get("purpose") or "injection_planning"),
        "constraints": query.get("constraints") or {},
        "budget": query.get("budget") or {"max_context_units": 12, "max_chars": 12000},
        "essential_query": str(query.get("essential_query") or ""),
        "extra_requirements": [str(value) for value in query.get("extra_requirements") or []],
    }


def query_fingerprint(query: dict[str, Any]) -> str:
    normalized = normalize_query_payload(query)
    query_json = json.dumps(normalized, sort_keys=True, ensure_ascii=False)
    return stable_id("query", query_json)


def sanitize_memory_unit(unit: dict[str, Any]) -> dict[str, Any]:
    cleaned = {key: value for key, value in unit.items() if not str(key).startswith("_")}
    if "query_fingerprints" in cleaned:
        cleaned["query_fingerprints"] = unique_list(cleaned.get("query_fingerprints") or [])
    return cleaned


def build_working_memory_navigation_state(memory: dict[str, Any]) -> dict[str, Any]:
    items = [sanitize_memory_unit(dict(item)) for item in memory.get("items") or [] if isinstance(item, dict)]
    queries = [dict(item) for item in memory.get("queries") or [] if isinstance(item, dict)]
    item_by_context_id = {
        str(item.get("context_id") or ""): item
        for item in items
        if str(item.get("context_id") or "")
    }

    role_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    file_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    class_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    symbol_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in items:
        role = str(item.get("role") or "").strip()
        file_path = str(item.get("file_path") or "").strip()
        class_name = str(item.get("class_name") or "").strip()
        symbol_id = str(item.get("symbol_id") or "").strip()
        if role:
            role_groups[role].append(item)
        if file_path:
            file_groups[file_path].append(item)
        if class_name:
            class_groups[class_name].append(item)
        if symbol_id:
            symbol_groups[symbol_id].append(item)

    def _rank_items(group_items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return sorted(
            group_items,
            key=lambda entry: (
                -int(entry.get("hit_count") or 0),
                str(entry.get("last_used_at") or ""),
                str(entry.get("context_id") or ""),
            ),
        )

    role_hotspots = []
    for role, group_items in role_groups.items():
        ranked = _rank_items(group_items)
        role_hotspots.append(
            {
                "role": role,
                "item_count": len(group_items),
                "hit_count_sum": sum(int(entry.get("hit_count") or 0) for entry in group_items),
                "top_context_ids": [str(entry.get("context_id") or "") for entry in ranked[:5] if str(entry.get("context_id") or "")],
                "top_labels": [compact_ws(entry.get("method_signature") or entry.get("class_name") or entry.get("file_path") or entry.get("context_id")) for entry in ranked[:3]],
            }
        )
    role_hotspots.sort(key=lambda entry: (-int(entry.get("hit_count_sum") or 0), -int(entry.get("item_count") or 0), str(entry.get("role") or "")))

    file_hotspots = []
    for file_path, group_items in file_groups.items():
        ranked = _rank_items(group_items)
        file_hotspots.append(
            {
                "file_path": file_path,
                "item_count": len(group_items),
                "hit_count_sum": sum(int(entry.get("hit_count") or 0) for entry in group_items),
                "roles": unique_list([str(entry.get("role") or "") for entry in group_items]),
                "class_names": unique_list([str(entry.get("class_name") or "") for entry in group_items if str(entry.get("class_name") or "")]),
                "top_context_ids": [str(entry.get("context_id") or "") for entry in ranked[:5] if str(entry.get("context_id") or "")],
            }
        )
    file_hotspots.sort(key=lambda entry: (-int(entry.get("hit_count_sum") or 0), str(entry.get("file_path") or "")))

    class_hotspots = []
    for class_name, group_items in class_groups.items():
        ranked = _rank_items(group_items)
        class_hotspots.append(
            {
                "class_name": class_name,
                "item_count": len(group_items),
                "hit_count_sum": sum(int(entry.get("hit_count") or 0) for entry in group_items),
                "file_paths": unique_list([str(entry.get("file_path") or "") for entry in group_items if str(entry.get("file_path") or "")]),
                "roles": unique_list([str(entry.get("role") or "") for entry in group_items]),
                "top_context_ids": [str(entry.get("context_id") or "") for entry in ranked[:5] if str(entry.get("context_id") or "")],
            }
        )
    class_hotspots.sort(key=lambda entry: (-int(entry.get("hit_count_sum") or 0), str(entry.get("class_name") or "")))

    reusable_seed_nodes = []
    for symbol_id, group_items in symbol_groups.items():
        ranked = _rank_items(group_items)
        top_entry = ranked[0] if ranked else {}
        reusable_seed_nodes.append(
            {
                "symbol_id": symbol_id,
                "role": str(top_entry.get("role") or ""),
                "label": compact_ws(
                    top_entry.get("method_signature")
                    or top_entry.get("class_name")
                    or top_entry.get("file_path")
                    or symbol_id
                ),
                "file_path": str(top_entry.get("file_path") or ""),
                "class_name": str(top_entry.get("class_name") or ""),
                "method_signature": str(top_entry.get("method_signature") or ""),
                "hit_count_sum": sum(int(entry.get("hit_count") or 0) for entry in group_items),
                "context_ids": [str(entry.get("context_id") or "") for entry in ranked[:5] if str(entry.get("context_id") or "")],
            }
        )
    reusable_seed_nodes.sort(
        key=lambda entry: (
            -int(entry.get("hit_count_sum") or 0),
            str(entry.get("role") or ""),
            str(entry.get("label") or ""),
        )
    )

    requirement_groups: dict[tuple[str, ...], dict[str, Any]] = {}
    gap_groups: dict[str, dict[str, Any]] = {}
    coaccess_counter: dict[tuple[str, str], int] = defaultdict(int)
    query_trails = []
    requirement_to_roles = {
        "target_method": {"target_method"},
        "same_class": {"sibling_method"},
        "cross_class": {"cross_class_method"},
        "cross_class_method": {"cross_class_method"},
        "foreign_class": {"cross_class_method"},
        "callee_contract_context": {"cross_class_method"},
        "relevant_test": {"relevant_test"},
        "readme": {"readme_text"},
        "readme_text": {"readme_text"},
        "text_context": {"readme_text"},
    }
    for query in sorted(queries, key=lambda entry: str(entry.get("last_used_at") or ""), reverse=True):
        selected_context_ids = unique_list(query.get("selected_context_ids") or [])
        selected_items = [item_by_context_id[item_id] for item_id in selected_context_ids if item_id in item_by_context_id]
        selected_roles = unique_list([str(item.get("role") or "") for item in selected_items])
        selected_files = unique_list([str(item.get("file_path") or "") for item in selected_items if str(item.get("file_path") or "")])
        query_trails.append(
            {
                "query_fingerprint": str(query.get("query_fingerprint") or ""),
                "purpose": str(query.get("purpose") or ""),
                "essential_query": str(query.get("essential_query") or ""),
                "extra_requirements": unique_list(query.get("extra_requirements") or []),
                "selected_context_ids": selected_context_ids,
                "selected_roles": selected_roles,
                "selected_files": selected_files,
                "selected_units": int(query.get("selected_units") or 0),
                "hit_count": int(query.get("hit_count") or 0),
                "last_used_at": str(query.get("last_used_at") or ""),
            }
        )

        requirement_key = tuple(unique_list(query.get("extra_requirements") or []))
        if requirement_key not in requirement_groups:
            requirement_groups[requirement_key] = {
                "requirements": list(requirement_key),
                "query_count": 0,
                "total_hits": 0,
                "last_used_at": "",
            }
        requirement_groups[requirement_key]["query_count"] += 1
        requirement_groups[requirement_key]["total_hits"] += int(query.get("hit_count") or 0)
        requirement_groups[requirement_key]["last_used_at"] = max(
            str(requirement_groups[requirement_key].get("last_used_at") or ""),
            str(query.get("last_used_at") or ""),
        )

        requested_requirements = unique_list(query.get("extra_requirements") or [])
        for requirement in requested_requirements:
            if not requirement:
                continue
            expected_roles = requirement_to_roles.get(requirement, set())
            if expected_roles and expected_roles & set(selected_roles):
                continue
            gap_entry = gap_groups.setdefault(
                requirement,
                {
                    "requirement": requirement,
                    "miss_count": 0,
                    "last_seen_at": "",
                    "example_query_fingerprints": [],
                    "example_essential_queries": [],
                },
            )
            gap_entry["miss_count"] += 1
            gap_entry["last_seen_at"] = max(str(gap_entry.get("last_seen_at") or ""), str(query.get("last_used_at") or ""))
            fingerprint = str(query.get("query_fingerprint") or "")
            essential_query = compact_ws(str(query.get("essential_query") or ""))
            if fingerprint and fingerprint not in gap_entry["example_query_fingerprints"]:
                gap_entry["example_query_fingerprints"].append(fingerprint)
            if essential_query and essential_query not in gap_entry["example_essential_queries"]:
                gap_entry["example_essential_queries"].append(essential_query)

        for index, left_id in enumerate(selected_context_ids):
            if not left_id:
                continue
            for right_id in selected_context_ids[index + 1 :]:
                if not right_id:
                    continue
                pair = tuple(sorted((left_id, right_id)))
                coaccess_counter[pair] += 1

    requirement_patterns = sorted(
        requirement_groups.values(),
        key=lambda entry: (-int(entry.get("query_count") or 0), -int(entry.get("total_hits") or 0), str(entry.get("last_used_at") or "")),
    )
    gap_patterns = sorted(
        gap_groups.values(),
        key=lambda entry: (-int(entry.get("miss_count") or 0), str(entry.get("requirement") or "")),
    )
    coaccess_pairs = []
    for (left_id, right_id), count in sorted(
        coaccess_counter.items(),
        key=lambda entry: (-int(entry[1]), entry[0][0], entry[0][1]),
    )[:20]:
        left_item = item_by_context_id.get(left_id) or {}
        right_item = item_by_context_id.get(right_id) or {}
        coaccess_pairs.append(
            {
                "left_context_id": left_id,
                "right_context_id": right_id,
                "count": int(count),
                "left_role": str(left_item.get("role") or ""),
                "right_role": str(right_item.get("role") or ""),
                "left_label": compact_ws(left_item.get("method_signature") or left_item.get("class_name") or left_item.get("file_path") or left_id),
                "right_label": compact_ws(right_item.get("method_signature") or right_item.get("class_name") or right_item.get("file_path") or right_id),
            }
        )

    return {
        "schema_version": "bugforge.context_base.memory_navigation_state.v1",
        "role_hotspots": role_hotspots[:12],
        "file_hotspots": file_hotspots[:12],
        "class_hotspots": class_hotspots[:12],
        "reusable_seed_nodes": reusable_seed_nodes[:16],
        "query_trails": query_trails[:20],
        "coaccess_pairs": coaccess_pairs,
        "requirement_patterns": requirement_patterns[:12],
        "gap_patterns": gap_patterns[:12],
        "updated_at": now_iso(),
    }


def refresh_working_memory_summary(memory: dict[str, Any]) -> dict[str, Any]:
    summary = dict(memory.get("summary") or {})
    navigation_state = memory.get("navigation_state") or {}
    summary["stored_context_items"] = len(memory.get("items") or [])
    summary["stored_queries"] = len(memory.get("queries") or [])
    summary["reusable_seed_nodes"] = len(navigation_state.get("reusable_seed_nodes") or [])
    summary["gap_patterns"] = len(navigation_state.get("gap_patterns") or [])
    if memory.get("queries"):
        latest_query = sorted(
            [dict(item) for item in memory.get("queries") or [] if isinstance(item, dict)],
            key=lambda item: str(item.get("last_used_at") or ""),
            reverse=True,
        )[0]
        summary["last_query_fingerprint"] = str(latest_query.get("query_fingerprint") or summary.get("last_query_fingerprint") or "")
        summary["last_query_purpose"] = str(latest_query.get("purpose") or summary.get("last_query_purpose") or "")
    memory["summary"] = summary
    return memory


def query_tokens(query: dict[str, Any]) -> set[str]:
    parts: list[str] = []
    parts.extend(str(value) for value in query.get("target_selector", {}).get("files", []) or [])
    parts.extend(str(value) for value in query.get("target_selector", {}).get("classes", []) or [])
    parts.extend(str(value) for value in query.get("target_selector", {}).get("methods", []) or [])
    parts.append(str(query.get("purpose") or ""))
    parts.append(str(query.get("essential_query") or ""))
    parts.extend(str(value) for value in query.get("extra_requirements") or [])
    return {token.lower() for token in re.findall(r"[A-Za-z_][A-Za-z0-9_./:-]*", " ".join(parts))}


def target_selector_or_default(instance_record: dict[str, Any], target_selector: dict[str, Any] | None) -> dict[str, list[str]]:
    if target_selector:
        return {
            "files": unique_list(target_selector.get("files") or []),
            "classes": unique_list(target_selector.get("classes") or []),
            "methods": unique_list(target_selector.get("methods") or []),
        }
    primary_targets = instance_record.get("primary_targets") or []
    return {
        "files": unique_list([item.get("file_path") for item in primary_targets if item.get("file_path")]),
        "classes": unique_list([class_name for item in primary_targets for class_name in item.get("classes") or []]),
        "methods": unique_list([method for item in primary_targets for method in item.get("methods") or []]),
    }


def find_method_target_unit(
    method_target_units_payload: dict[str, Any],
    method_target_id: str,
) -> dict[str, Any] | None:
    for item in method_target_units_payload.get("target_units") or []:
        if str(item.get("method_target_id") or "") == method_target_id:
            return item
    return None


def selector_for_method_target(method_target_unit: dict[str, Any]) -> dict[str, list[str]]:
    return {
        "files": unique_list([str(method_target_unit.get("file_path") or "")]) if str(method_target_unit.get("file_path") or "") else [],
        "classes": unique_list([str(method_target_unit.get("class_name") or "")]) if str(method_target_unit.get("class_name") or "") else [],
        "methods": unique_list([str(method_target_unit.get("method_signature") or "")]) if str(method_target_unit.get("method_signature") or "") else [],
    }


def normalized_extra_requirements(query: dict[str, Any]) -> set[str]:
    normalized: set[str] = set()
    for value in query.get("extra_requirements") or []:
        token = compact_ws(str(value or "")).lower().replace("-", "_").replace(" ", "_")
        if token:
            normalized.add(token)
    return normalized


def score_unit(unit: dict[str, Any], query: dict[str, Any], instance_record: dict[str, Any], *, from_memory: bool) -> float:
    selector = target_selector_or_default(instance_record, query.get("target_selector"))
    purpose = str(query.get("purpose") or "")
    tokens = query_tokens(query)
    extra_requirements = normalized_extra_requirements(query)
    wants_test_context = bool(tokens & {"test", "tests", "regression", "validation", "anchor", "anchors"})
    haystack = " ".join(
        [
            str(unit.get("file_path") or ""),
            str(unit.get("class_name") or ""),
            str(unit.get("method_signature") or ""),
            str(unit.get("role") or ""),
            str(unit.get("snippet_text") or ""),
        ]
    ).lower()
    unit_tokens = set(re.findall(r"[A-Za-z_][A-Za-z0-9_./:-]*", haystack))
    overlap = len(tokens & unit_tokens)
    score = float(overlap * 3)
    role = str(unit.get("role") or "")
    if from_memory:
        score += 25.0
    if str(unit.get("file_path") or "") in selector.get("files", []):
        score += 12.0
    if str(unit.get("class_name") or "") in selector.get("classes", []):
        score += 10.0
    if str(unit.get("method_signature") or "") in selector.get("methods", []):
        score += 12.0
    if role == "target_method":
        score += 18.0
    elif role == "target_class_scope":
        score += 14.0
    elif role == "cross_class_method":
        score += 9.0
    elif role == "patch_hunk":
        score += 8.0
    if "target_method" in extra_requirements and role == "target_method":
        score += 10.0
    if "same_class" in extra_requirements and role == "sibling_method":
        score += 8.0
    if extra_requirements & {"cross_class", "cross_class_method", "foreign_class", "callee_contract_context"} and role == "cross_class_method":
        score += 10.0
    if "relevant_test" in extra_requirements and role == "relevant_test":
        score += 8.0
    if extra_requirements & {"readme", "readme_text", "text_context"} and role == "readme_text":
        score += 6.0
    if purpose in {"injection_planning", "anchor_localization"}:
        if role in {"target_method", "target_class_scope", "sibling_method", "cross_class_method", "patch_hunk"}:
            score += 10.0
        if role == "relevant_test":
            score += 7.0
    if purpose in {"reproduction_context", "regression_selection", "validation_context"}:
        if role in {"relevant_test", "build_hint", "failure_trace"}:
            score += 10.0
    if purpose == "failure_explanation":
        if role in {"failure_trace", "issue_text", "patch_hunk"}:
            score += 10.0
    if wants_test_context:
        if role == "relevant_test":
            score += 6.0
    hit_count = int(unit.get("hit_count") or 0)
    score += min(hit_count, 5)
    return score


def dedupe_ranked_units(units: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[tuple[str, str, int, int]] = set()
    result: list[dict[str, Any]] = []
    for unit in units:
        key = (
            str(unit.get("file_path") or ""),
            hashlib.sha1(str(unit.get("snippet_text") or "").encode("utf-8")).hexdigest()[:12],
            int(unit.get("start_line") or 0),
            int(unit.get("end_line") or 0),
        )
        if key in seen:
            continue
        seen.add(key)
        result.append(unit)
    return result


def collect_ranked_units(
    *,
    units: list[dict[str, Any]],
    query: dict[str, Any],
    instance_record: dict[str, Any],
    from_memory: bool,
) -> list[dict[str, Any]]:
    ranked = []
    for unit in units:
        score = score_unit(unit, query, instance_record, from_memory=from_memory)
        if score <= 0:
            continue
        ranked.append({**unit, "_score": score, "_from_memory": from_memory})
    ranked.sort(
        key=lambda item: (
            -float(item.get("_score") or 0.0),
            0 if str(item.get("role") or "") in {"target_method", "target_class_scope"} else 1,
            str(item.get("file_path") or ""),
            int(item.get("start_line") or 0),
        )
    )
    return ranked


def required_roles_for_query(query: dict[str, Any]) -> list[str]:
    requirements = normalized_extra_requirements(query)
    role_order = [
        ("target_method", "target_method"),
        ("same_class", "sibling_method"),
        ("cross_class", "cross_class_method"),
        ("cross_class_method", "cross_class_method"),
        ("foreign_class", "cross_class_method"),
        ("callee_contract_context", "cross_class_method"),
        ("relevant_test", "relevant_test"),
        ("readme", "readme_text"),
        ("readme_text", "readme_text"),
        ("text_context", "readme_text"),
    ]
    result: list[str] = []
    for requirement, role in role_order:
        if requirement in requirements and role not in result:
            result.append(role)
    return result


def trim_to_budget(units: list[dict[str, Any]], budget: dict[str, Any], *, query: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    max_units = int(budget.get("max_context_units") or budget.get("max_units") or 12)
    max_chars = int(budget.get("max_chars") or 12000)
    selected: list[dict[str, Any]] = []
    current_chars = 0
    selected_ids: set[str] = set()

    def try_take(unit: dict[str, Any]) -> bool:
        nonlocal current_chars
        if len(selected) >= max_units:
            return False
        context_id = str(unit.get("context_id") or "")
        if context_id and context_id in selected_ids:
            return False
        snippet = str(unit.get("snippet_text") or "")
        next_chars = current_chars + len(snippet)
        if selected and next_chars > max_chars:
            return False
        selected.append(unit)
        current_chars = next_chars
        if context_id:
            selected_ids.add(context_id)
        return True

    for required_role in required_roles_for_query(query or {}):
        for unit in units:
            if str(unit.get("role") or "") != required_role:
                continue
            if try_take(unit):
                break

    for unit in units:
        if len(selected) >= max_units:
            break
        try_take(unit)
    return selected


def group_context_units(units: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for unit in units:
        grouped[str(unit.get("file_path") or "<text>")].append(unit)
    result: list[dict[str, Any]] = []
    for file_path, items in grouped.items():
        items.sort(key=lambda item: (int(item.get("start_line") or 0), str(item.get("role") or ""), str(item.get("context_id") or "")))
        result.append(
            {
                "file_path": file_path,
                "file_kind": detect_file_kind(file_path),
                "units": items,
            }
        )
    result.sort(key=lambda item: (0 if item.get("file_path") != "<text>" else 1, str(item.get("file_path") or "")))
    return result

def update_working_memory(
    memory: dict[str, Any],
    context_units: list[dict[str, Any]],
    query: dict[str, Any],
    *,
    repo_units: int,
    memory_units: int,
) -> dict[str, Any]:
    purpose = str(query.get("purpose") or "")
    fingerprint = query_fingerprint(query)
    existing = {str(item.get("context_id") or ""): sanitize_memory_unit(dict(item)) for item in memory.get("items") or []}
    for unit in context_units:
        context_id = str(unit.get("context_id") or "")
        if not context_id:
            continue
        if context_id in existing:
            entry = existing[context_id]
            entry["hit_count"] = int(entry.get("hit_count") or 0) + 1
            entry["last_used_at"] = now_iso()
            purposes = set(entry.get("purposes") or [])
            purposes.add(purpose)
            entry["purposes"] = sorted(purposes)
            query_history = set(entry.get("query_fingerprints") or [])
            query_history.add(fingerprint)
            entry["query_fingerprints"] = sorted(query_history)
            entry["last_query_fingerprint"] = fingerprint
            continue
        entry = sanitize_memory_unit(dict(unit))
        entry["hit_count"] = 1
        entry["first_seen_at"] = now_iso()
        entry["last_used_at"] = now_iso()
        entry["purposes"] = [purpose]
        entry["query_fingerprints"] = [fingerprint]
        entry["last_query_fingerprint"] = fingerprint
        existing[context_id] = entry
    memory["items"] = sorted(existing.values(), key=lambda item: (str(item.get("file_path") or ""), int(item.get("start_line") or 0), str(item.get("context_id") or "")))
    query_entry = {
        "query_fingerprint": fingerprint,
        "purpose": purpose,
        "essential_query": str(query.get("essential_query") or ""),
        "extra_requirements": list(query.get("extra_requirements") or []),
        "target_selector": query.get("target_selector") or {},
        "constraints": query.get("constraints") or {},
        "budget": query.get("budget") or {},
        "selected_context_ids": [str(unit.get("context_id") or "") for unit in context_units if str(unit.get("context_id") or "")],
        "selected_units": len(context_units),
        "repo_units": repo_units,
        "memory_units": memory_units,
        "generated_at": now_iso(),
    }
    query_entries = {str(item.get("query_fingerprint") or ""): dict(item) for item in memory.get("queries") or [] if isinstance(item, dict)}
    if fingerprint in query_entries:
        previous = query_entries[fingerprint]
        previous["last_used_at"] = now_iso()
        previous["hit_count"] = int(previous.get("hit_count") or 0) + 1
        previous["selected_context_ids"] = query_entry["selected_context_ids"]
        previous["selected_units"] = query_entry["selected_units"]
        previous["repo_units"] = repo_units
        previous["memory_units"] = memory_units
    else:
        query_entry["first_seen_at"] = now_iso()
        query_entry["last_used_at"] = query_entry["first_seen_at"]
        query_entry["hit_count"] = 1
        query_entries[fingerprint] = query_entry
    memory["queries"] = sorted(query_entries.values(), key=lambda item: str(item.get("last_used_at") or ""), reverse=True)[:50]
    memory["navigation_state"] = build_working_memory_navigation_state(memory)
    memory["summary"] = {
        "last_query_fingerprint": fingerprint,
        "last_query_purpose": purpose,
    }
    return refresh_working_memory_summary(memory)


def retrieve_context(
    instance_record: dict[str, Any],
    repo_context_index: dict[str, Any],
    working_memory: dict[str, Any],
    query: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    selector = target_selector_or_default(instance_record, query.get("target_selector"))
    query = normalize_query_payload({**query, "target_selector": selector})
    fingerprint = query_fingerprint(query)
    memory_ranked = collect_ranked_units(
        units=list(working_memory.get("items") or []),
        query=query,
        instance_record=instance_record,
        from_memory=True,
    )
    repo_ranked = collect_ranked_units(
        units=list(repo_context_index.get("context_units") or []),
        query=query,
        instance_record=instance_record,
        from_memory=False,
    )
    combined = dedupe_ranked_units(memory_ranked + repo_ranked)
    selected = trim_to_budget(combined, query.get("budget") or {}, query=query)
    grouped = group_context_units(selected)
    memory_units = len([unit for unit in selected if unit.get("_from_memory")])
    repo_units = len([unit for unit in selected if not unit.get("_from_memory")])
    package = {
        "schema_version": "bugforge.context_base.retrieved_context_package.v2",
        "retrieval_id": stable_id("retrieval", instance_record.get("instance_id"), fingerprint, now_iso()),
        "instance_id": instance_record.get("instance_id"),
        "dataset": instance_record.get("dataset"),
        "project_id": instance_record.get("project_id"),
        "query_fingerprint": fingerprint,
        "retrieval_query": query,
        "primary_targets": instance_record.get("primary_targets") or [],
        "supporting_targets": instance_record.get("supporting_targets") or [],
        "memory_hits": [unit.get("context_id") for unit in selected if unit.get("_from_memory")],
        "repo_hits": [unit.get("context_id") for unit in selected if not unit.get("_from_memory")],
        "selected_context_ids": [unit.get("context_id") for unit in selected],
        "context_units": selected,
        "grouped_by_file": grouped,
        "stats": {
            "selected_units": len(selected),
            "memory_units": memory_units,
            "repo_units": repo_units,
            "working_memory_candidates": len(working_memory.get("items") or []),
            "repo_context_candidates": len(repo_context_index.get("context_units") or []),
        },
        "generated_at": now_iso(),
    }
    updated_memory = update_working_memory(
        working_memory,
        selected,
        query,
        repo_units=repo_units,
        memory_units=memory_units,
    )
    package["memory_update"] = {
        "stored_context_items": len(updated_memory.get("items") or []),
        "stored_queries": len(updated_memory.get("queries") or []),
        "last_query_fingerprint": fingerprint,
    }
    return package, updated_memory


def persist_retrieval(package: dict[str, Any], output_root: Path) -> Path:
    path = retrieval_output_path(output_root, str(package.get("instance_id") or ""), str((package.get("retrieval_query") or {}).get("purpose") or "retrieval"))
    ensure_dir(path.parent)
    write_json(path, package)
    return path


def persist_runtime_retrieval(package: dict[str, Any], output_root: Path) -> Path:
    path = runtime_retrieval_output_path(output_root, str(package.get("instance_id") or ""), str((package.get("retrieval_query") or {}).get("purpose") or "retrieval"))
    ensure_dir(path.parent)
    write_json(path, package)
    return path


def ensure_repo_context_index(instance_id: str, output_root: Path, prefer_ast: bool = False) -> dict[str, Any]:
    path = repo_context_index_path(output_root, instance_id)
    payload = load_json_if_exists(path)
    if isinstance(payload, dict) and payload.get("test_context_policy") == TEST_CONTEXT_POLICY:
        return payload
    instance_record = load_instance_record(instance_id, output_root)
    return build_repo_context_index(instance_record, output_root=output_root, prefer_ast=prefer_ast)


def ensure_runtime_repo_context_index(instance_id: str, output_root: Path, prefer_ast: bool = False) -> dict[str, Any]:
    path = runtime_repo_context_index_path(output_root, instance_id)
    payload = load_json_if_exists(path)
    if isinstance(payload, dict) and payload.get("test_context_policy") == TEST_CONTEXT_POLICY:
        return payload
    instance_record = load_instance_record(instance_id, output_root)
    build_repo_context_index(instance_record, output_root=output_root, prefer_ast=prefer_ast)
    payload = load_json_if_exists(path)
    if isinstance(payload, dict) and payload.get("test_context_policy") == TEST_CONTEXT_POLICY:
        return payload
    raise KeyError(f"Unable to ensure runtime repo context index for {instance_id}")


def run_retrieval(
    *,
    instance_id: str,
    output_root: Path = DEFAULT_OUTPUT_ROOT,
    purpose: str = "injection_planning",
    method_target_id: str | None = None,
    target_selector: dict[str, Any] | None = None,
    essential_query: str = "",
    extra_requirements: list[str] | None = None,
    constraints: dict[str, Any] | None = None,
    budget: dict[str, Any] | None = None,
    prefer_ast: bool = False,
) -> tuple[dict[str, Any], Path]:
    runtime_instance = load_runtime_instance(instance_id, output_root)
    repo_context_index = ensure_runtime_repo_context_index(instance_id, output_root, prefer_ast=prefer_ast)
    memory = load_runtime_working_memory(instance_id, output_root)
    method_target_payload = load_method_target_units(instance_id, output_root)
    selected_method_target = None
    selector = target_selector or {"files": [], "classes": [], "methods": []}
    if compact_ws(method_target_id):
        selected_method_target = find_method_target_unit(method_target_payload, str(method_target_id))
        if selected_method_target is None:
            raise KeyError(f"Unknown method_target_id: {method_target_id}")
        method_selector = selector_for_method_target(selected_method_target)
        selector = {
            "files": unique_list(list(selector.get("files") or []) + list(method_selector.get("files") or [])),
            "classes": unique_list(list(selector.get("classes") or []) + list(method_selector.get("classes") or [])),
            "methods": unique_list(list(selector.get("methods") or []) + list(method_selector.get("methods") or [])),
        }
    package, updated_memory = retrieve_context(
        runtime_instance,
        repo_context_index,
        memory,
        {
            "target_selector": selector,
            "purpose": purpose,
            "constraints": constraints or {},
            "budget": budget or {"max_context_units": 12, "max_chars": 12000},
            "essential_query": essential_query,
            "extra_requirements": extra_requirements or [],
        },
    )
    if selected_method_target is not None:
        package["method_target"] = selected_method_target
        package["method_target_id"] = selected_method_target.get("method_target_id")
    persist_runtime_working_memory(updated_memory, output_root)
    output_path = persist_runtime_retrieval(package, output_root)
    return package, output_path


def parse_kv_json(raw_value: str | None) -> dict[str, Any]:
    if not compact_ws(raw_value):
        return {}
    payload = json.loads(raw_value)
    if not isinstance(payload, dict):
        raise ValueError("Expected a JSON object.")
    return payload


def parse_list_arg(values: list[str] | None) -> list[str]:
    return [compact_ws(value) for value in values or [] if compact_ws(value)]


def render_package_summary(package: dict[str, Any]) -> str:
    lines = [
        f"instance_id: {package.get('instance_id')}",
        f"purpose: {(package.get('retrieval_query') or {}).get('purpose')}",
        f"selected_units: {(package.get('stats') or {}).get('selected_units')}",
    ]
    if package.get("method_target_id"):
        lines.append(f"method_target_id: {package.get('method_target_id')}")
    for group in package.get("grouped_by_file") or []:
        file_path = group.get("file_path")
        units = group.get("units") or []
        roles = ", ".join(unique_list([str(unit.get("role") or "") for unit in units]))
        lines.append(f"- {file_path} [{roles}]")
    return "\n".join(lines)


def main_build_instance_records(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build Defects4J InstanceRecord payloads for Chapter 9 context base.")
    parser.add_argument("--output-root", default=str(DEFAULT_OUTPUT_ROOT))
    parser.add_argument("--instance-id")
    parser.add_argument("--project-id")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--prefer-ast", action="store_true")
    parser.add_argument("--extra-normalized-path", action="append", default=[])
    args = parser.parse_args(argv)
    records = build_instance_records(
        output_root=Path(args.output_root),
        instance_id=args.instance_id,
        project_id=args.project_id,
        limit=args.limit,
        prefer_ast=args.prefer_ast,
        extra_normalized_paths=args.extra_normalized_path,
    )
    print(f"built_instance_records={len(records)}")
    for record in records[:20]:
        print(str(record.get("instance_id") or ""))
    return 0


def main_build_repo_context_index(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build Defects4J RepoContextIndex payloads for Chapter 9 context base.")
    parser.add_argument("--output-root", default=str(DEFAULT_OUTPUT_ROOT))
    parser.add_argument("--instance-id")
    parser.add_argument("--project-id")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--prefer-ast", action="store_true")
    parser.add_argument("--extra-normalized-path", action="append", default=[])
    args = parser.parse_args(argv)
    output_root = Path(args.output_root)
    instance_records = build_instance_records(
        output_root=output_root,
        instance_id=args.instance_id,
        project_id=args.project_id,
        limit=args.limit,
        prefer_ast=args.prefer_ast,
        extra_normalized_paths=args.extra_normalized_path,
    )
    built = []
    for instance_record in instance_records:
        built.append(build_repo_context_index(instance_record, output_root=output_root, prefer_ast=args.prefer_ast))
    print(f"built_repo_context_indices={len(built)}")
    for payload in built[:20]:
        print(str(payload.get("instance_id") or ""))
    return 0


def main_retrieve_context(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Retrieve structured context packages from the Chapter 9 Defects4J base.")
    parser.add_argument("--output-root", default=str(DEFAULT_OUTPUT_ROOT))
    parser.add_argument("--instance-id", required=True)
    parser.add_argument("--purpose", default="injection_planning")
    parser.add_argument("--method-target-id", default="")
    parser.add_argument("--target-file", action="append", default=[])
    parser.add_argument("--target-class", action="append", default=[])
    parser.add_argument("--target-method", action="append", default=[])
    parser.add_argument("--essential-query", default="")
    parser.add_argument("--extra-requirement", action="append", default=[])
    parser.add_argument("--constraints-json", default="")
    parser.add_argument("--budget-json", default="")
    parser.add_argument("--max-units", type=int, default=12)
    parser.add_argument("--max-chars", type=int, default=12000)
    parser.add_argument("--prefer-ast", action="store_true")
    args = parser.parse_args(argv)
    constraints = parse_kv_json(args.constraints_json)
    budget = parse_kv_json(args.budget_json)
    budget.setdefault("max_context_units", args.max_units)
    budget.setdefault("max_chars", args.max_chars)
    package, output_path = run_retrieval(
        instance_id=args.instance_id,
        output_root=Path(args.output_root),
        purpose=args.purpose,
        method_target_id=compact_ws(args.method_target_id) or None,
        target_selector={
            "files": parse_list_arg(args.target_file),
            "classes": parse_list_arg(args.target_class),
            "methods": parse_list_arg(args.target_method),
        },
        essential_query=args.essential_query,
        extra_requirements=parse_list_arg(args.extra_requirement),
        constraints=constraints,
        budget=budget,
        prefer_ast=args.prefer_ast,
    )
    print(render_package_summary(package))
    print(f"output_path: {output_path}")
    return 0

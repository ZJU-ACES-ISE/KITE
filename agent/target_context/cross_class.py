from __future__ import annotations

import hashlib
import re
import sys
from pathlib import Path
from typing import Any

from agent.injector.types import TargetHandle
from agent.runtime.fixed_view_loader import resolve_output_root


CODE_ROOT = Path(__file__).resolve().parents[2]
SUPPORT_ROOT = CODE_ROOT / "support"
if str(SUPPORT_ROOT) not in sys.path:
    sys.path.insert(0, str(SUPPORT_ROOT))

from support.defects4j_context import (  # type: ignore
    build_source_recovery_handle,
    class_name_to_java_path,
    extract_heuristic_methods,
    extract_java_package,
    extract_line_span,
    git_run,
    load_instance_record,
    make_recovery_config,
    make_stage_config,
    normalize_local_source_path,
    read_instance_file,
)


RECEIVER_CALL_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\.\s*([A-Za-z_][A-Za-z0-9_]*)\s*\(")
IMPORT_RE = re.compile(r"^\s*import\s+([A-Za-z0-9_.*]+)\s*;\s*$")
PACKAGE_RE = re.compile(r"^\s*package\s+([A-Za-z0-9_.]+)\s*;\s*$")
FIELD_DECL_RE = re.compile(
    r"^\s*(?:public|protected|private|static|final|transient|volatile|\s)+"
    r"([A-Za-z_][A-Za-z0-9_<>,.? \[\]]*)\s+([A-Za-z_][A-Za-z0-9_]*)\s*(?:=|;)"
)
CLASS_DECL_RE = re.compile(r"\bclass\s+([A-Za-z_][A-Za-z0-9_]*)\s*(?:extends\s+([A-Za-z_][A-Za-z0-9_.$<>]*))?")

JAVA_KEYWORDS = {
    "abstract", "assert", "boolean", "break", "byte", "case", "catch", "char",
    "class", "const", "continue", "default", "do", "double", "else", "enum",
    "extends", "final", "finally", "float", "for", "goto", "if", "implements",
    "import", "instanceof", "int", "interface", "long", "native", "new", "package",
    "private", "protected", "public", "return", "short", "static", "strictfp",
    "super", "switch", "synchronized", "this", "throw", "throws", "transient",
    "try", "void", "volatile", "while",
}
EXTERNAL_PACKAGE_PREFIXES = (
    "java.", "javax.", "jdk.", "sun.", "com.sun.", "org.w3c.", "org.xml.",
    "org.junit.", "junit.", "org.hamcrest.", "org.mockito.",
)

JAVA_STD_SIMPLE_TYPES = {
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
    "InputStream",
    "OutputStream",
    "BufferedReader",
    "ByteBuffer",
}


def _compact_ws(text: str | None) -> str:
    return " ".join(str(text or "").split()).strip()


def _simple_name(type_name: str) -> str:
    token = str(type_name or "").strip()
    if not token:
        return ""
    token = re.sub(r"<.*?>", "", token)
    token = token.replace("[]", "").replace("...", "")
    if "." in token:
        token = token.rsplit(".", 1)[-1]
    return token.strip()


def _is_invalid_or_external_class_name(class_name: str) -> bool:
    token = _compact_ws(class_name)
    if not token:
        return True
    simple = _simple_name(token)
    if not simple or not re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", simple):
        return True
    if simple.lower() in JAVA_KEYWORDS or simple in JAVA_STD_SIMPLE_TYPES:
        return True
    normalized = token.replace("$", ".")
    return normalized.startswith(EXTERNAL_PACKAGE_PREFIXES)


def _receiver_tokens(method_source: str) -> dict[str, set[str]]:
    grouped: dict[str, set[str]] = {}
    for receiver, method_name in RECEIVER_CALL_RE.findall(str(method_source or "")):
        grouped.setdefault(receiver, set()).add(method_name)
    return grouped


def _import_map(source_text: str) -> dict[str, str]:
    result: dict[str, str] = {}
    for raw_line in str(source_text or "").splitlines():
        match = IMPORT_RE.match(raw_line)
        if not match:
            continue
        fqcn = match.group(1).strip()
        if fqcn.endswith(".*"):
            continue
        result[fqcn.rsplit(".", 1)[-1]] = fqcn
    return result


def _split_parameters(param_blob: str) -> list[str]:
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


def _parameter_type_map(method_signature: str) -> dict[str, str]:
    signature = str(method_signature or "")
    left = signature.find("(")
    right = signature.rfind(")")
    if left < 0 or right <= left:
        return {}
    params = _split_parameters(signature[left + 1 : right])
    result: dict[str, str] = {}
    for raw_param in params:
        token = re.sub(r"@\w+(?:\([^)]*\))?\s*", "", raw_param).strip()
        token = re.sub(r"\bfinal\b\s*", "", token).strip()
        parts = token.split()
        if len(parts) < 2:
            continue
        param_name = parts[-1].strip()
        type_name = " ".join(parts[:-1]).strip()
        if param_name and type_name:
            result[param_name] = type_name
    return result


def _field_type_map(source_text: str) -> dict[str, str]:
    result: dict[str, str] = {}
    for raw_line in str(source_text or "").splitlines():
        if "(" in raw_line or ")" in raw_line:
            continue
        match = FIELD_DECL_RE.match(raw_line)
        if not match:
            continue
        type_name = _compact_ws(match.group(1))
        field_name = _compact_ws(match.group(2))
        if type_name and field_name:
            result[field_name] = type_name
    return result


def _resolve_type_name(type_name: str, import_map: dict[str, str], package_name: str) -> str:
    token = _compact_ws(type_name)
    if not token:
        return ""
    token = re.sub(r"<.*?>", "", token)
    token = token.replace("[]", "").replace("...", "")
    simple_name = _simple_name(token)
    if not simple_name or _is_invalid_or_external_class_name(token):
        return ""
    if "." in token:
        return token
    if simple_name in import_map:
        return import_map[simple_name]
    if package_name:
        return f"{package_name}.{simple_name}"
    return simple_name


def _infer_src_root(target_handle: TargetHandle) -> str:
    package_parts = str(target_handle.class_name or "").split(".")
    if package_parts:
        package_path = "/".join(package_parts[:-1] + [Path(str(target_handle.file_path or "")).name])
        normalized_file_path = normalize_local_source_path(target_handle.file_path)
        if normalized_file_path.endswith(package_path):
            prefix = normalized_file_path[: -len(package_path)].rstrip("/")
            if prefix:
                return prefix
    normalized_file_path = normalize_local_source_path(target_handle.file_path)
    parent = str(Path(normalized_file_path).parent).replace("\\", "/")
    package_depth = max(len(package_parts) - 1, 0)
    segments = [segment for segment in parent.split("/") if segment]
    if package_depth and len(segments) >= package_depth:
        return "/".join(segments[: len(segments) - package_depth])
    return "src/main/java"


def _score_cross_class_method(
    method_signature: str,
    *,
    referenced_methods: set[str],
    semantic_tokens: set[str],
) -> float:
    score = 0.0
    signature = str(method_signature or "")
    method_name_match = re.search(r"([A-Za-z_][A-Za-z0-9_]*)\s*\(", signature)
    method_name = method_name_match.group(1) if method_name_match else ""
    normalized_referenced = {str(item or "").strip().lower() for item in referenced_methods}
    if method_name and method_name.lower() in normalized_referenced:
        score += 100.0
    signature_tokens = {token.lower() for token in re.findall(r"[A-Za-z_][A-Za-z0-9_]*", signature)}
    overlap = len(signature_tokens.intersection(semantic_tokens))
    if overlap > 0:
        score += 0.2 + min(overlap / max(len(semantic_tokens), 1), 1.0) * 0.5
    return score


def _method_name_from_signature(method_signature: str) -> str:
    match = re.search(r"([A-Za-z_][A-Za-z0-9_]*)\s*\(", str(method_signature or ""))
    return match.group(1) if match else ""


def _declared_superclass(source_text: str) -> str:
    match = CLASS_DECL_RE.search(str(source_text or ""))
    if not match:
        return ""
    return _compact_ws(match.group(2) or "")


def _candidate_class_chain(
    *,
    class_name: str,
    source_text: str,
    import_map: dict[str, str],
    package_name: str,
) -> list[str]:
    result = [class_name]
    superclass = _declared_superclass(source_text)
    if superclass:
        resolved = _resolve_type_name(superclass, import_map, package_name)
        if resolved and resolved not in result:
            result.append(resolved)
    return result


def _method_unit(
    *,
    instance_id: str,
    file_path: str,
    class_name: str,
    method_signature: str,
    start_line: int,
    end_line: int,
    snippet_text: str,
    receiver_name: str,
    referenced_methods: list[str],
) -> dict[str, Any]:
    basis = "||".join(
        [
            str(instance_id or ""),
            str(file_path or ""),
            str(class_name or ""),
            str(method_signature or ""),
            str(start_line or 0),
            str(end_line or 0),
        ]
    )
    digest = hashlib.sha1(basis.encode("utf-8")).hexdigest()[:12]
    return {
        "context_id": f"ctx:cc:{digest}",
        "symbol_id": f"symbol:cc:{digest}",
        "role": "cross_class_method",
        "file_path": str(file_path or ""),
        "class_name": str(class_name or ""),
        "method_signature": _compact_ws(method_signature),
        "start_line": int(start_line or 0),
        "end_line": int(end_line or 0),
        "snippet_text": str(snippet_text or ""),
        "file_kind": "prod_source",
        "source": "cross_class_fixed_repo",
        "receiver_name": str(receiver_name or ""),
        "referenced_methods": list(referenced_methods),
    }


def _fixed_file_exists_in_record(record: dict[str, Any], file_path: str, root: Path) -> bool:
    normalized_path = normalize_local_source_path(file_path)
    if not normalized_path:
        return False
    checkout_handles = dict(record.get("checkout_handles") or {})
    repo_dir = str(checkout_handles.get("project_repo_dir") or "").strip()
    fixed_commit = str(record.get("fixed_commit") or checkout_handles.get("treeish_fixed") or "").strip()
    if repo_dir and fixed_commit and Path(repo_dir).exists():
        try:
            git_run(["git", "-C", repo_dir, "cat-file", "-e", f"{fixed_commit}:{normalized_path}"])
            return True
        except Exception:
            return False
    try:
        recovery_handle = build_source_recovery_handle(
            record,
            make_recovery_config(root),
            make_stage_config(),
        )
        return bool(_compact_ws(read_instance_file(
            recovery_handle,
            record,
            normalized_path,
            version="fixed",
        )))
    except Exception:
        return False


def _read_fixed_file_from_record(record: dict[str, Any], file_path: str, root: Path) -> str:
    normalized_path = normalize_local_source_path(file_path)
    if not normalized_path:
        return ""
    checkout_handles = dict(record.get("checkout_handles") or {})
    repo_dir = str(checkout_handles.get("project_repo_dir") or "").strip()
    fixed_commit = str(record.get("fixed_commit") or checkout_handles.get("treeish_fixed") or "").strip()
    if repo_dir and fixed_commit and Path(repo_dir).exists():
        try:
            return git_run(["git", "-C", repo_dir, "show", f"{fixed_commit}:{normalized_path}"]).stdout
        except Exception:
            return ""
    try:
        recovery_handle = build_source_recovery_handle(
            record,
            make_recovery_config(root),
            make_stage_config(),
        )
        return read_instance_file(
            recovery_handle,
            record,
            normalized_path,
            version="fixed",
        )
    except Exception:
        return ""


def infer_target_cross_class_hints(
    target_handle: TargetHandle,
    *,
    output_root: str | Path | None = None,
) -> list[dict[str, Any]]:
    root = resolve_output_root(output_root)
    instance_record = load_instance_record(target_handle.instance_id, root)
    target_file_source = _read_fixed_file_from_record(instance_record, target_handle.file_path, root)
    if not _compact_ws(target_file_source):
        return []
    import_map = _import_map(target_file_source)
    package_name = extract_java_package(target_file_source)
    parameter_types = _parameter_type_map(target_handle.method_signature)
    field_types = _field_type_map(target_file_source)
    receiver_calls = _receiver_tokens(target_handle.method_source)
    src_root = _infer_src_root(target_handle)

    hints: list[dict[str, Any]] = []
    seen_class_names: set[str] = set()
    for receiver_name, method_names in sorted(receiver_calls.items()):
        declared_type = parameter_types.get(receiver_name) or field_types.get(receiver_name) or ""
        fqcn = _resolve_type_name(declared_type, import_map, package_name)
        if not fqcn:
            continue
        if _is_invalid_or_external_class_name(fqcn):
            continue
        if fqcn == target_handle.class_name or fqcn in seen_class_names:
            continue
        seen_class_names.add(fqcn)
        hints.append(
            {
                "scope_hint": "cross_class",
                "receiver_name": receiver_name,
                "declared_type": declared_type,
                "class_name": fqcn,
                "simple_class_name": _simple_name(fqcn),
                "referenced_methods": sorted(method_names),
                "candidate_file_path": class_name_to_java_path(fqcn, src_root),
                "why_it_matters": (
                    f"`{receiver_name}` is used via {', '.join(sorted(method_names))} inside the target method, "
                    f"so `{_simple_name(fqcn)}` may define cross-class behavior relevant to branch semantics."
                ),
            }
        )
    return hints


def retrieve_cross_class_context(
    target_handle: TargetHandle,
    *,
    class_names: list[str] | None = None,
    receiver_names: list[str] | None = None,
    semantic_hint: str = "",
    method_names: list[str] | None = None,
    limit: int = 6,
    output_root: str | Path | None = None,
) -> dict[str, Any]:
    root = resolve_output_root(output_root)
    instance_record = load_instance_record(target_handle.instance_id, root)
    src_root = _infer_src_root(target_handle)

    inferred_hints = infer_target_cross_class_hints(target_handle, output_root=root)
    desired_class_names = {_compact_ws(item) for item in class_names or [] if _compact_ws(item)}
    desired_receiver_names = {_compact_ws(item) for item in receiver_names or [] if _compact_ws(item)}
    if not desired_class_names and not desired_receiver_names:
        desired_hints = list(inferred_hints)
    else:
        desired_hints = [
            hint
            for hint in inferred_hints
            if (
                str(hint.get("class_name") or "") in desired_class_names
                or str(hint.get("simple_class_name") or "") in desired_class_names
                or str(hint.get("receiver_name") or "") in desired_receiver_names
            )
        ]

    explicit_method_names = {_compact_ws(item) for item in method_names or [] if _compact_ws(item)}
    semantic_tokens = {
        token.lower()
        for token in re.findall(r"[A-Za-z_][A-Za-z0-9_]*", str(semantic_hint or ""))
        if len(token) > 2
    }
    exact_method_names = {str(item or "").strip().lower() for item in explicit_method_names if str(item or "").strip()}

    ranked_units: list[tuple[float, dict[str, Any]]] = []
    skipped_hints: list[dict[str, Any]] = []
    for hint in desired_hints:
        class_name = str(hint.get("class_name") or "").strip()
        file_path = str(hint.get("candidate_file_path") or class_name_to_java_path(class_name, src_root)).strip()
        if _is_invalid_or_external_class_name(class_name):
            skipped_hints.append({"class_name": class_name, "file_path": file_path, "reason": "invalid_or_external_class"})
            continue
        if not file_path:
            skipped_hints.append({"class_name": class_name, "file_path": file_path, "reason": "empty_candidate_file_path"})
            continue
        if not _fixed_file_exists_in_record(instance_record, file_path, root):
            skipped_hints.append({"class_name": class_name, "file_path": file_path, "reason": "candidate_file_missing_in_fixed_repo"})
            continue
        source_text = _read_fixed_file_from_record(instance_record, file_path, root)
        if not _compact_ws(source_text):
            skipped_hints.append({"class_name": class_name, "file_path": file_path, "reason": "candidate_file_unreadable"})
            continue
        class_import_map = _import_map(source_text)
        class_package_name = extract_java_package(source_text)
        candidate_class_names = _candidate_class_chain(
            class_name=class_name,
            source_text=source_text,
            import_map=class_import_map,
            package_name=class_package_name,
        )
        referenced_methods = set(str(item) for item in hint.get("referenced_methods") or [])
        referenced_methods.update(explicit_method_names)
        candidate_sources: list[tuple[str, str, str]] = [(class_name, file_path, source_text)]
        for extra_class_name in candidate_class_names[1:]:
            if _is_invalid_or_external_class_name(extra_class_name):
                skipped_hints.append({"class_name": extra_class_name, "file_path": "", "reason": "invalid_or_external_superclass"})
                continue
            extra_file_path = class_name_to_java_path(extra_class_name, src_root)
            if not extra_file_path:
                continue
            if not _fixed_file_exists_in_record(instance_record, extra_file_path, root):
                skipped_hints.append({"class_name": extra_class_name, "file_path": extra_file_path, "reason": "superclass_file_missing_in_fixed_repo"})
                continue
            extra_source_text = _read_fixed_file_from_record(instance_record, extra_file_path, root)
            if _compact_ws(extra_source_text):
                candidate_sources.append((extra_class_name, extra_file_path, extra_source_text))
        for candidate_class_name, candidate_file_path, candidate_source_text in candidate_sources:
            index = extract_heuristic_methods(candidate_source_text, candidate_file_path, is_test_file=False)
            classes = list(index.get("classes") or [])
            for class_info in classes:
                if str(class_info.get("className") or "") != candidate_class_name:
                    continue
                for method in class_info.get("methods") or []:
                    method_signature = str(method.get("signature") or "").strip()
                    method_name = _method_name_from_signature(method_signature)
                    score = _score_cross_class_method(
                        method_signature,
                        referenced_methods=referenced_methods,
                        semantic_tokens=semantic_tokens,
                    )
                    if exact_method_names and method_name.lower() in exact_method_names:
                        score += 1000.0
                    if score <= 0.0:
                        continue
                    start_line = int(method.get("startLine") or 0)
                    end_line = int(method.get("endLine") or 0)
                    ranked_units.append(
                        (
                            score,
                            _method_unit(
                                instance_id=target_handle.instance_id,
                                file_path=candidate_file_path,
                                class_name=candidate_class_name,
                                method_signature=method_signature,
                                start_line=start_line,
                                end_line=end_line,
                                snippet_text=extract_line_span(candidate_source_text, start_line, end_line, with_numbers=False),
                                receiver_name=str(hint.get("receiver_name") or ""),
                                referenced_methods=sorted(referenced_methods),
                            ),
                        )
                    )
    ranked_units.sort(
        key=lambda pair: (
            -pair[0],
            str(pair[1].get("class_name") or ""),
            int(pair[1].get("start_line") or 0),
        )
    )
    units = [unit for _, unit in ranked_units[: max(int(limit), 0)]]
    return {
        "instance_id": target_handle.instance_id,
        "method_target_id": target_handle.method_target_id,
        "target_method_signature": target_handle.method_signature,
        "cross_class_hints": desired_hints,
        "skipped_cross_class_hints": skipped_hints,
        "context_units": units,
    }

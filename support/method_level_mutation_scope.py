from __future__ import annotations

import re
from typing import Any

from agent.injector.types import TargetHandle


_MUTANT_LOG_RE = re.compile(r'^(?P<line>\d+):(?P<operator>[A-Z0-9_]+):(?P<raw>.*)$')
_MUTANT_DETAIL_RE = re.compile(
    r'^(?P<mutated_statement>.*?):(?P<owner>[A-Za-z0-9_.$]+@[A-Za-z0-9_$<>]+\(.*?\)):(?P<source_line>\d+):(?P<offset>\d+):(?P<detail>.*)$'
)


def _safe_int(value: str | int | float | None) -> int:
    try:
        return int(float(value or 0))
    except Exception:
        return 0


def _compact_ws(text: str | None) -> str:
    return " ".join(str(text or "").split()).strip()


def _without_annotations(text: str) -> str:
    """Remove Java annotations, including nested values and quoted parentheses."""
    result: list[str] = []
    index = 0
    while index < len(text):
        if text[index] != "@":
            result.append(text[index])
            index += 1
            continue
        name = re.match(r'@\s*[A-Za-z_$][\w$]*(?:\s*\.\s*[A-Za-z_$][\w$]*)*', text[index:])
        if name is None:
            result.append(text[index])
            index += 1
            continue
        index += name.end()
        while index < len(text) and text[index].isspace():
            index += 1
        if index < len(text) and text[index] == "(":
            depth = 0
            quote = ""
            while index < len(text):
                char = text[index]
                index += 1
                if quote:
                    if char == "\\":
                        index += 1
                    elif char == quote:
                        quote = ""
                elif char in ('"', "'"):
                    quote = char
                elif char == "(":
                    depth += 1
                elif char == ")":
                    depth -= 1
                    if depth == 0:
                        break
            if depth:
                raise ValueError("mutation_target_signature_unbalanced_annotation")
        result.append(" ")
    return "".join(result)


def _signature_parts(method_signature: str) -> tuple[str, str]:
    signature = _without_annotations(str(method_signature or ""))
    left = signature.find("(")
    if left < 0:
        return "", ""
    name = re.search(r'(?:<init>|<clinit>|[A-Za-z_$][\w$]*)$', signature[:left].strip())
    right = signature.find(")", left + 1)
    if name is None or right < 0:
        return "", ""
    return name.group(), signature[left + 1 : right]


def _split_params(blob: str) -> list[str]:
    result: list[str] = []
    current: list[str] = []
    depth = 0
    for ch in str(blob or ""):
        if ch == "," and depth == 0:
            token = "".join(current).strip()
            if token:
                result.append(token)
            current = []
            continue
        if ch == "<":
            depth += 1
        elif ch == ">" and depth > 0:
            depth -= 1
        current.append(ch)
    token = "".join(current).strip()
    if token:
        result.append(token)
    return result


def _simple_type_name(raw: str, *, has_variable_name: bool) -> str:
    text = str(raw or "").strip()
    if not text:
        return ""
    text = _without_annotations(text)
    text = text.replace("...", "[]")
    # Erase nested generic arguments, not just the innermost pair of brackets.
    erased: list[str] = []
    depth = 0
    for char in text:
        if char == "<":
            depth += 1
        elif char == ">" and depth:
            depth -= 1
        elif not depth:
            erased.append(char)
    text = "".join(erased)
    tokens = [token for token in re.split(r'\s+', text) if token and token not in {"final"}]
    if not tokens:
        return ""
    if has_variable_name and len(tokens) >= 2:
        type_token = "".join(tokens[:-1]).strip()
    else:
        type_token = "".join(tokens).strip()
    type_token = type_token.split(".")[-1]
    return _compact_ws(type_token)


def _target_method_name(method_signature: str, class_name: str = "") -> str:
    name = _signature_parts(method_signature)[0]
    leaf = str(class_name or "").rsplit(".", 1)[-1].rsplit("$", 1)[-1]
    if not name or name != leaf:
        return name
    declaration = _without_annotations(method_signature).split("(", 1)[0].strip()
    prefix = declaration[:-len(name)].strip()
    prefix = re.sub(r"\b(?:public|protected|private)\b", "", prefix).strip()
    # Generic constructors have type parameters but no return type. Erase only
    # their leading type-parameter declaration, preserving a real return type.
    if prefix.startswith("<"):
        depth = 0
        for index, char in enumerate(prefix):
            depth += (char == "<") - (char == ">")
            if depth == 0:
                prefix = prefix[index + 1:].strip()
                break
    return "<init>" if not prefix else name


def _target_param_types(method_signature: str) -> list[str]:
    name, parameters = _signature_parts(method_signature)
    if not name:
        return []
    result: list[str] = []
    for part in _split_params(parameters):
        token = _simple_type_name(part, has_variable_name=True)
        if token:
            result.append(token)
    return result


def _owner_signature_meta(owner: str) -> dict[str, Any]:
    text = str(owner or "").strip()
    if not text or "@" not in text:
        return {
            "class_name": "",
            "method_name": "",
            "param_types": [],
        }
    class_name, _, method_blob = text.partition("@")
    method_name = method_blob.split("(", 1)[0].strip()
    left = method_blob.find("(")
    right = method_blob.rfind(")")
    params: list[str] = []
    if left >= 0 and right > left:
        for part in _split_params(method_blob[left + 1 : right]):
            token = _simple_type_name(part, has_variable_name=False)
            if token:
                params.append(token)
    return {
        "class_name": class_name.strip(),
        "method_name": method_name,
        "param_types": params,
    }


def build_target_scope(
    *,
    target_handle: TargetHandle | None = None,
    target_class_name: str = "",
    target_method_signature: str = "",
    target_start_line: int = 0,
    target_end_line: int = 0,
) -> dict[str, Any] | None:
    resolved_class_name = str(target_class_name or "").strip()
    resolved_signature = _compact_ws(target_method_signature)
    resolved_start_line = int(target_start_line or 0)
    resolved_end_line = int(target_end_line or 0)
    if target_handle is not None:
        resolved_class_name = str(target_handle.class_name or resolved_class_name).strip()
        resolved_signature = _compact_ws(str(target_handle.method_signature or resolved_signature))
        resolved_start_line = int(target_handle.start_line or resolved_start_line)
        resolved_end_line = int(target_handle.end_line or resolved_end_line)
    if not resolved_class_name and not resolved_signature and resolved_start_line <= 0 and resolved_end_line <= 0:
        return None
    method_name = _target_method_name(resolved_signature, resolved_class_name)
    if resolved_signature and not method_name:
        raise ValueError("mutation_target_method_signature_unresolved")
    return {
        "class_name": resolved_class_name,
        "method_signature": resolved_signature,
        "method_name": method_name,
        "param_types": _target_param_types(resolved_signature),
        "parameter_types_known": bool(method_name),
        "start_line": resolved_start_line,
        "end_line": resolved_end_line,
    }


def mutant_scope_meta(raw: str) -> dict[str, Any]:
    match = _MUTANT_LOG_RE.match(str(raw or ""))
    source_text = str(match.group("raw") if match else raw or "")
    detail_match = _MUTANT_DETAIL_RE.match(source_text)
    if not detail_match:
        return {
            "source_line": 0,
            "owner": "",
            "owner_class_name": "",
            "owner_method_name": "",
            "owner_param_types": [],
        }
    owner = str(detail_match.group("owner") or "").strip()
    owner_meta = _owner_signature_meta(owner)
    return {
        "source_line": _safe_int(detail_match.group("source_line")),
        "owner": owner,
        "owner_class_name": str(owner_meta.get("class_name") or ""),
        "owner_method_name": str(owner_meta.get("method_name") or ""),
        "owner_param_types": list(owner_meta.get("param_types") or []),
    }


def classify_mutant_scope(raw: str, target_scope: dict[str, Any] | None) -> dict[str, Any]:
    meta = mutant_scope_meta(raw)
    if not target_scope:
        return {
            "matched": True,
            "match_mode": "no_target_scope",
            "reject_reason": "",
            "meta": meta,
        }

    target_class_name = str(target_scope.get("class_name") or "").strip()
    target_method_name = str(target_scope.get("method_name") or "").strip()
    target_param_types = [str(item or "") for item in list(target_scope.get("param_types") or []) if str(item or "")]
    target_start_line = int(target_scope.get("start_line") or 0)
    target_end_line = int(target_scope.get("end_line") or 0)

    owner_class_name = str(meta.get("owner_class_name") or "").strip()
    owner_method_name = str(meta.get("owner_method_name") or "").strip()
    owner_param_types = [str(item or "") for item in list(meta.get("owner_param_types") or []) if str(item or "")]
    source_line = int(meta.get("source_line") or 0)
    line_in_span = bool(source_line > 0 and target_start_line > 0 and target_end_line >= target_start_line and target_start_line <= source_line <= target_end_line)

    target_class_aliases = {
        str(item or "").strip()
        for item in list(target_scope.get("class_name_aliases") or [])
        if str(item or "").strip()
    }
    target_class_names = {name for name in {target_class_name, *target_class_aliases} if name}

    if owner_class_name and target_class_names and owner_class_name not in target_class_names:
        return {
            "matched": False,
            "match_mode": "",
            "reject_reason": "class_mismatch",
            "meta": meta,
        }

    if owner_method_name:
        if target_method_name and owner_method_name != target_method_name:
            return {
                "matched": False,
                "match_mode": "",
                "reject_reason": "method_mismatch",
                "meta": meta,
            }
        if target_param_types or bool(target_scope.get("parameter_types_known")):
            if target_param_types == owner_param_types:
                return {
                    "matched": True,
                    "match_mode": (
                        "owner_exact_binary_alias"
                        if owner_class_name in target_class_aliases
                        else "owner_exact"
                    ),
                    "reject_reason": "",
                    "meta": meta,
                }
            if line_in_span:
                return {
                    "matched": True,
                    "match_mode": "owner_name_line_fallback",
                    "reject_reason": "",
                    "meta": meta,
                }
            return {
                "matched": False,
                "match_mode": "",
                "reject_reason": "param_mismatch",
                "meta": meta,
            }
        if target_method_name:
            return {
                "matched": True,
                "match_mode": "owner_name_only",
                "reject_reason": "",
                "meta": meta,
            }
        if line_in_span:
            return {
                "matched": True,
                "match_mode": "line_span_fallback",
                "reject_reason": "",
                "meta": meta,
            }
        return {
            "matched": True,
            "match_mode": "owner_method_only",
            "reject_reason": "",
            "meta": meta,
        }

    if line_in_span:
        return {
            "matched": True,
            "match_mode": "line_span_fallback",
            "reject_reason": "",
            "meta": meta,
        }

    return {
        "matched": False,
        "match_mode": "",
        "reject_reason": "missing_owner_and_line",
        "meta": meta,
    }

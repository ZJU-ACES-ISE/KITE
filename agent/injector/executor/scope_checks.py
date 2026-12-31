from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import javalang
from javalang import tree as jt

from skill_library_v2.ast_bug_units_strict_impl import build_source_recovery_handle
from skill_library_v2.common import read_git_file
from support.defects4j_context import load_instance_record, make_recovery_config, make_stage_config, read_instance_file

from agent.injector.target_forest import _clean_target_method_source
from units_library.forest_builder import build_anchor_sig, collect_statement_contexts, iter_nodes, parse_wrapped_method

from ..phase2_types import EditStep, InjectionPlanCandidate, PlanAnchor
from ..types import TargetHandle
from .types import ResolvedAnchor


ROLE_KEYWORDS = {
    "index": {"index", "offset", "position", "cursor", "ordinal"},
    "boundary": {"limit", "max", "min", "length", "size", "count", "end", "start"},
    "path_like": {"path", "file", "dir", "folder", "location", "uri", "url"},
    "identity": {"id", "uuid", "key", "token", "name", "label"},
    "boolean_flag": {"flag", "enabled", "valid", "has", "is", "should", "allow", "stop"},
    "config_state": {"config", "option", "options", "setting", "policy", "mode", "state", "current"},
    "text_like": {"text", "string", "value", "arg", "input", "message", "token", "ch"},
}
KIND_SCOPE_RANK = {
    "field": 3,
    "parameter": 2,
    "local": 1,
    "for_init": 1,
    "enhanced_for_var": 1,
    "catch_parameter": 1,
}
DISTANCE_WEIGHTS = {
    "role": 0.45,
    "scope": 0.30,
    "naming": 0.25,
}


def _issue(code: str, severity: str, message: str, **details: Any) -> dict[str, Any]:
    return {
        "code": str(code or ""),
        "severity": str(severity or ""),
        "message": str(message or ""),
        "details": dict(details),
    }


def _collect_parameter_names(method_decl: Any) -> list[str]:
    names: list[str] = []
    for parameter in getattr(method_decl, "parameters", []) or []:
        name = str(getattr(parameter, "name", "") or "").strip()
        if name:
            names.append(name)
    return names


def _declaration_line(node: Any) -> int:
    position = getattr(node, "position", None)
    return int(getattr(position, "line", 0) or 0)


def _append_declarators(
    declarations: list[dict[str, Any]],
    seen_names: set[str],
    *,
    declarator_owner: Any,
    kind: str,
    declared_line: int,
) -> None:
    type_name = ""
    type_node = getattr(declarator_owner, "type", None)
    if type_node is not None:
        type_name = str(getattr(type_node, "name", "") or type(type_node).__name__)
    for declarator in getattr(declarator_owner, "declarators", []) or []:
        name = str(getattr(declarator, "name", "") or "").strip()
        if not name:
            continue
        declarations.append(
            {
                "name": name,
                "kind": kind,
                "declared_line": declared_line,
                "type": type_name,
            }
        )
        seen_names.add(name)


def _simple_class_name(qualified_name: str) -> str:
    text = str(qualified_name or "").strip()
    if not text:
        return ""
    return text.rsplit(".", 1)[-1].split("$", 1)[0]


def _collect_field_declarations(file_text: str, qualified_class_name: str) -> tuple[list[dict[str, Any]], str | None]:
    if not str(file_text or "").strip():
        return [], "file_text_missing"
    try:
        compilation_unit = javalang.parse.parse(file_text)
    except Exception as exc:
        return [], str(exc)

    simple_name = _simple_class_name(qualified_class_name)
    if not simple_name:
        return [], "class_name_missing"

    for type_decl in getattr(compilation_unit, "types", []) or []:
        if str(getattr(type_decl, "name", "") or "") != simple_name:
            continue
        field_declarations: list[dict[str, Any]] = []
        for body_decl in getattr(type_decl, "body", []) or []:
            if not isinstance(body_decl, jt.FieldDeclaration):
                continue
            line = _declaration_line(body_decl)
            type_node = getattr(body_decl, "type", None)
            type_name = str(getattr(type_node, "name", "") or type(type_node).__name__) if type_node is not None else ""
            for declarator in getattr(body_decl, "declarators", []) or []:
                name = str(getattr(declarator, "name", "") or "").strip()
                if not name:
                    continue
                field_declarations.append(
                    {
                        "name": name,
                        "kind": "field",
                        "declared_line": line,
                        "type": type_name,
                    }
                )
        return field_declarations, None
    return [], f"class_not_found:{simple_name}"


def _camel_tokens(name: str) -> list[str]:
    if not name:
        return []
    raw = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", name)
    raw = raw.replace("_", " ").replace("-", " ")
    return [token.lower() for token in raw.split() if token.strip()]


def _canonical_type_name(type_name: str) -> str:
    text = str(type_name or "").strip()
    if not text:
        return ""
    text = re.sub(r"<.*?>", "", text)
    text = text.replace("[]", "")
    return text.rsplit(".", 1)[-1]


def _infer_role_tags(name: str, type_name: str, kind: str) -> list[str]:
    tokens = set(_camel_tokens(name))
    type_token = _canonical_type_name(type_name).lower()
    role_tags: set[str] = set()
    for role, keywords in ROLE_KEYWORDS.items():
        if tokens & keywords:
            role_tags.add(role)
    if kind == "field":
        role_tags.add("stateful_source")
    elif kind == "parameter":
        role_tags.add("parameter_input")
    else:
        role_tags.add("local_transient")
    if type_token in {"string", "charsequence", "char"}:
        role_tags.add("text_like")
    elif type_token in {"int", "integer", "long", "short", "double", "float"}:
        role_tags.add("numeric_value")
    elif type_token in {"boolean", "bool"}:
        role_tags.add("boolean_flag")
    elif type_token in {"list", "set", "map", "collection", "arraylist", "hashmap"}:
        role_tags.add("container_like")
    return sorted(role_tags)


def _type_family(type_name: str) -> str:
    token = _canonical_type_name(type_name).lower()
    if token in {"int", "integer", "long", "short", "double", "float"}:
        return "numeric"
    if token in {"boolean", "bool"}:
        return "boolean"
    if token in {"string", "charsequence", "char"}:
        return "text"
    if token in {"list", "set", "map", "collection", "arraylist", "hashmap"}:
        return "container"
    if token:
        return "object"
    return ""


def _naming_distance(left_name: str, right_name: str) -> float:
    left_tokens = set(_camel_tokens(left_name))
    right_tokens = set(_camel_tokens(right_name))
    if not left_tokens and not right_tokens:
        return 0.0
    overlap = len(left_tokens & right_tokens)
    union = len(left_tokens | right_tokens) or 1
    return round(1.0 - (overlap / union), 4)


def _role_distance(left_tags: list[str], right_tags: list[str]) -> float:
    left_set = set(left_tags)
    right_set = set(right_tags)
    if not left_set and not right_set:
        return 0.0
    overlap = len(left_set & right_set)
    union = len(left_set | right_set) or 1
    return round(1.0 - (overlap / union), 4)


def _scope_distance(left_kind: str, right_kind: str) -> float:
    if left_kind == right_kind:
        return 0.0
    left_rank = KIND_SCOPE_RANK.get(left_kind, 0)
    right_rank = KIND_SCOPE_RANK.get(right_kind, 0)
    return round(min(abs(left_rank - right_rank) / 2.0, 1.0), 4)


def compatible_type_score(source_type: str, target_type: str) -> float:
    source_token = _canonical_type_name(source_type)
    target_token = _canonical_type_name(target_type)
    if not source_token or not target_token:
        return 0.0
    if source_token == target_token:
        return 1.0
    if _type_family(source_token) and _type_family(source_token) == _type_family(target_token):
        return 0.65
    return 0.0


def symbols_type_compatible(source_symbol: dict[str, Any], target_symbol: dict[str, Any]) -> bool:
    return compatible_type_score(str(source_symbol.get("type") or ""), str(target_symbol.get("type") or "")) > 0.0


def semantic_distance(source_symbol: dict[str, Any], target_symbol: dict[str, Any]) -> dict[str, Any]:
    role_distance = _role_distance(
        list(source_symbol.get("role_tags") or []),
        list(target_symbol.get("role_tags") or []),
    )
    scope_distance = _scope_distance(
        str(source_symbol.get("kind") or ""),
        str(target_symbol.get("kind") or ""),
    )
    naming_distance = _naming_distance(
        str(source_symbol.get("name") or ""),
        str(target_symbol.get("name") or ""),
    )
    total = (
        DISTANCE_WEIGHTS["role"] * role_distance
        + DISTANCE_WEIGHTS["scope"] * scope_distance
        + DISTANCE_WEIGHTS["naming"] * naming_distance
    )
    return {
        "semantic_distance": round(total, 4),
        "role_distance": role_distance,
        "scope_distance": scope_distance,
        "naming_distance": naming_distance,
    }


def load_fixed_file_text(target_handle: TargetHandle, *, output_root: str | Path | None = None) -> str:
    resolved_output_root = Path(output_root) if output_root else Path(__file__).resolve().parents[3] / "output"
    instance_record = load_instance_record(target_handle.instance_id, resolved_output_root)
    try:
        recovery_handle = build_source_recovery_handle(
            instance_record,
            make_recovery_config(resolved_output_root),
            make_stage_config(),
        )
        file_text = read_instance_file(recovery_handle, instance_record, target_handle.file_path, version="fixed")
        if str(file_text or "").strip():
            return file_text
    except Exception:
        pass

    checkout_handles = dict(instance_record.get("checkout_handles") or {})
    repo_dir = Path(str(checkout_handles.get("project_repo_dir") or "")).resolve()
    fixed_commit = str(instance_record.get("fixed_commit") or "").strip()
    if repo_dir.exists() and fixed_commit:
        return read_git_file(repo_dir, fixed_commit, target_handle.file_path)
    raise RuntimeError(
        f"Unable to load fixed file text for {target_handle.instance_id}::{target_handle.file_path}"
    )


def _resolve_fixed_file_text(
    target_handle: TargetHandle,
    *,
    file_text: str = "",
    output_root: str | Path | None = None,
) -> tuple[str, str, str]:
    compact = str(file_text or "").strip()
    if compact:
        return file_text, "provided", ""
    try:
        loaded = load_fixed_file_text(target_handle, output_root=output_root)
    except Exception as exc:
        return "", "method_only_fallback", str(exc)
    return loaded, "fixed_loader", ""


def _visible_scope_snapshot(
    target_handle: TargetHandle,
    *,
    anchor_cleaned_line: int,
    file_text: str = "",
) -> tuple[dict[str, Any], str | None]:
    cleaned_method_text = _clean_target_method_source(target_handle.method_source or "")
    method_decl, parse_error = parse_wrapped_method(
        cleaned_method_text,
        target_handle.class_name,
        target_handle.method_signature,
    )
    if method_decl is None:
        return (
            {
                "parse_ok": False,
                "parse_error": str(parse_error or "unknown"),
                "parameters": [],
                "fields": [],
                "locals": [],
                "symbols": [],
                "visible_identifiers": [],
                "anchor_cleaned_line": int(anchor_cleaned_line or 0),
            },
            str(parse_error or "unknown"),
        )

    parameter_symbols: list[dict[str, Any]] = []
    for parameter in getattr(method_decl, "parameters", []) or []:
        name = str(getattr(parameter, "name", "") or "").strip()
        if not name:
            continue
        type_node = getattr(parameter, "type", None)
        type_name = str(getattr(type_node, "name", "") or type(type_node).__name__) if type_node is not None else ""
        parameter_symbols.append(
            {
                "name": name,
                "kind": "parameter",
                "declared_line": 1,
                "type": type_name,
            }
        )

    local_declarations: list[dict[str, Any]] = []
    field_declarations, field_error = _collect_field_declarations(file_text, target_handle.class_name)
    seen_names = {str(item.get("name") or "").strip() for item in parameter_symbols if str(item.get("name") or "").strip()}
    for field_decl in field_declarations:
        name = str(field_decl.get("name") or "").strip()
        if name:
            seen_names.add(name)

    for node in iter_nodes(method_decl):
        if isinstance(node, jt.LocalVariableDeclaration):
            line = _declaration_line(node)
            if line <= 0 or (anchor_cleaned_line > 0 and line > anchor_cleaned_line):
                continue
            _append_declarators(
                local_declarations,
                seen_names,
                declarator_owner=node,
                kind="local",
                declared_line=line,
            )
        elif isinstance(node, jt.CatchClauseParameter):
            line = _declaration_line(node)
            if line <= 0 or (anchor_cleaned_line > 0 and line > anchor_cleaned_line):
                continue
            name = str(getattr(node, "name", "") or "").strip()
            if not name:
                continue
            local_declarations.append(
                {
                    "name": name,
                    "kind": "catch_parameter",
                    "declared_line": line,
                    "type": "",
                }
            )
            seen_names.add(name)
        elif isinstance(node, jt.ForStatement):
            line = _declaration_line(node)
            if line <= 0 or (anchor_cleaned_line > 0 and line > anchor_cleaned_line):
                continue
            control = getattr(node, "control", None)
            init = getattr(control, "init", None)
            if isinstance(init, jt.VariableDeclaration):
                _append_declarators(
                    local_declarations,
                    seen_names,
                    declarator_owner=init,
                    kind="for_init",
                    declared_line=line,
                )
            enhanced_var = getattr(control, "var", None)
            if isinstance(enhanced_var, jt.VariableDeclaration):
                _append_declarators(
                    local_declarations,
                    seen_names,
                    declarator_owner=enhanced_var,
                    kind="enhanced_for_var",
                    declared_line=line,
                )

    raw_symbols = [*parameter_symbols, *field_declarations, *local_declarations]
    semantic_symbols: list[dict[str, Any]] = []
    for symbol in raw_symbols:
        entry = dict(symbol)
        entry["type_canonical"] = _canonical_type_name(str(entry.get("type") or ""))
        entry["type_family"] = _type_family(str(entry.get("type") or ""))
        entry["role_tags"] = _infer_role_tags(
            str(entry.get("name") or ""),
            str(entry.get("type") or ""),
            str(entry.get("kind") or ""),
        )
        entry["naming_tokens"] = _camel_tokens(str(entry.get("name") or ""))
        entry["scope_rank"] = KIND_SCOPE_RANK.get(str(entry.get("kind") or ""), 0)
        semantic_symbols.append(entry)

    visible_identifiers = sorted({str(item.get("name") or "") for item in semantic_symbols if str(item.get("name") or "")})
    symbol_lookup = {str(item.get("name") or ""): dict(item) for item in semantic_symbols if str(item.get("name") or "")}
    return (
        {
            "parse_ok": True,
            "parse_error": "",
            "parameters": [dict(item) for item in parameter_symbols],
            "fields": [dict(item) for item in field_declarations],
            "field_parse_error": str(field_error or ""),
            "locals": [dict(item) for item in local_declarations],
            "symbols": semantic_symbols,
            "symbol_lookup": symbol_lookup,
            "visible_identifiers": visible_identifiers,
            "anchor_cleaned_line": anchor_cleaned_line,
        },
        None,
    )


def _infer_argument_symbol(argument: Any) -> dict[str, Any]:
    if isinstance(argument, jt.MemberReference):
        qualifier = str(getattr(argument, "qualifier", "") or "").strip()
        member = str(getattr(argument, "member", "") or "").strip()
        if qualifier in {"", "this"} and member:
            return {
                "kind": "symbol_reference",
                "symbol_name": member,
                "text": f"{qualifier + '.' if qualifier and qualifier != 'this' else ''}{member}",
            }
    if isinstance(argument, jt.Literal):
        value = str(getattr(argument, "value", "") or "")
        literal_type = ""
        if value.startswith('"') and value.endswith('"'):
            literal_type = "String"
        elif value in {"true", "false"}:
            literal_type = "boolean"
        elif re.fullmatch(r"[-+]?\d+[lL]?", value):
            literal_type = "int"
        return {
            "kind": "literal",
            "symbol_name": "",
            "text": value,
            "literal_type": literal_type,
        }
    return {
        "kind": "expression",
        "symbol_name": "",
        "text": build_anchor_sig(argument),
    }


def _call_site_dedup_key(call_site: dict[str, Any]) -> tuple[Any, ...]:
    position = dict(call_site.get("position") or {})
    return (
        str(call_site.get("call_name") or ""),
        str(call_site.get("qualifier") or ""),
        int(position.get("line") or 0),
        int(position.get("column") or 0),
        tuple(
            (
                int(argument.get("argument_index") or 0),
                str(argument.get("kind") or ""),
                str(argument.get("text") or ""),
                str(argument.get("symbol_name") or ""),
            )
            for argument in call_site.get("arguments") or []
        ),
    )


def _call_site_specificity_rank(call_site: dict[str, Any]) -> tuple[int, int, int]:
    statement_anchor_sig = str(call_site.get("statement_anchor_sig") or "")
    statement_line = int(call_site.get("statement_line") or 0)
    position = dict(call_site.get("position") or {})
    call_line = int(position.get("line") or 0)
    anchor_bonus = 0
    if "Call$arity=" in statement_anchor_sig:
        anchor_bonus += 3
    if statement_anchor_sig.startswith("ExprStmt(") or statement_anchor_sig.startswith("ReturnStmt("):
        anchor_bonus += 2
    line_proximity = -abs(call_line - statement_line)
    return anchor_bonus, line_proximity, statement_line


def collect_method_call_sites(target_handle: TargetHandle) -> list[dict[str, Any]]:
    cleaned_method_text = _clean_target_method_source(target_handle.method_source or "")
    method_decl, parse_error = parse_wrapped_method(
        cleaned_method_text,
        target_handle.class_name,
        target_handle.method_signature,
    )
    if method_decl is None:
        return [{"parse_error": str(parse_error or "unknown")}]

    statement_contexts = collect_statement_contexts(method_decl)
    call_sites: list[dict[str, Any]] = []
    for context in statement_contexts.values():
        statement = context.statement
        statement_line = int(getattr(getattr(statement, "position", None), "line", 0) or 0)
        for node in iter_nodes(statement):
            if not isinstance(node, jt.MethodInvocation):
                continue
            position = getattr(node, "position", None)
            if position is None:
                continue
            anchor_sig = build_anchor_sig(node)
            arguments = list(getattr(node, "arguments", []) or [])
            argument_descriptors = []
            for index, argument in enumerate(arguments):
                descriptor = _infer_argument_symbol(argument)
                descriptor["argument_index"] = index
                argument_descriptors.append(descriptor)
            call_sites.append(
                {
                    "call_name": str(getattr(node, "member", "") or ""),
                    "qualifier": str(getattr(node, "qualifier", "") or ""),
                    "anchor_sig": anchor_sig,
                    "view_kind": "expression_centered",
                    "statement_line": statement_line,
                    "statement_anchor_sig": build_anchor_sig(statement),
                    "arguments": argument_descriptors,
                    "position": {
                        "line": int(getattr(position, "line", 0) or 0),
                        "column": int(getattr(position, "column", 0) or 0),
                    },
                }
            )
    deduped: dict[tuple[Any, ...], dict[str, Any]] = {}
    for call_site in call_sites:
        key = _call_site_dedup_key(call_site)
        existing = deduped.get(key)
        if existing is None or _call_site_specificity_rank(call_site) > _call_site_specificity_rank(existing):
            deduped[key] = call_site
    return sorted(
        deduped.values(),
        key=lambda item: (
            int(((item.get("position") or {}).get("line") or 0)),
            int(((item.get("position") or {}).get("column") or 0)),
            str(item.get("call_name") or ""),
        ),
    )


def build_semantic_scope_snapshot(
    target_handle: TargetHandle,
    *,
    anchor_statement_line: int,
    file_text: str = "",
    output_root: str | Path | None = None,
) -> dict[str, Any]:
    resolved_file_text, file_text_source, file_text_error = _resolve_fixed_file_text(
        target_handle,
        file_text=file_text,
        output_root=output_root,
    )
    visible_scope, scope_error = _visible_scope_snapshot(
        target_handle,
        anchor_cleaned_line=max(int(anchor_statement_line or 0), 0),
        file_text=resolved_file_text,
    )
    call_sites = collect_method_call_sites(target_handle)
    return {
        "file_text_available": bool(compact := str(resolved_file_text or "").strip()),
        "file_text_source": file_text_source,
        "file_text_error": file_text_error,
        "scope_error": str(scope_error or ""),
        "visible_scope": visible_scope,
        "call_sites": call_sites,
        "anchor_statement_line": int(anchor_statement_line or 0),
        "file_text_length": len(compact),
    }


def build_wrong_binding_candidates(
    target_handle: TargetHandle,
    *,
    anchor_statement_line: int = 0,
    file_text: str = "",
    output_root: str | Path | None = None,
) -> dict[str, Any]:
    snapshot = build_semantic_scope_snapshot(
        target_handle,
        anchor_statement_line=max(int(anchor_statement_line or 0), 1),
        file_text=file_text,
        output_root=output_root,
    )
    resolved_file_text, _, _ = _resolve_fixed_file_text(
        target_handle,
        file_text=file_text,
        output_root=output_root,
    )
    base_call_sites = list(snapshot.get("call_sites") or [])
    candidates: list[dict[str, Any]] = []
    per_call_scope: dict[int, dict[str, Any]] = {}
    for call_site in base_call_sites:
        call_line = int(call_site.get("statement_line") or 0)
        if call_line not in per_call_scope:
            call_snapshot = build_semantic_scope_snapshot(
                target_handle,
                anchor_statement_line=call_line,
                file_text=resolved_file_text,
                output_root=output_root,
            )
            per_call_scope[call_line] = dict(call_snapshot.get("visible_scope") or {})
        visible_scope = per_call_scope.get(call_line) or {}
        symbol_lookup = dict(visible_scope.get("symbol_lookup") or {})
        for argument in call_site.get("arguments") or []:
            symbol_name = str(argument.get("symbol_name") or "")
            if not symbol_name or symbol_name not in symbol_lookup:
                continue
            target_symbol = dict(symbol_lookup[symbol_name])
            for replacement_name, replacement_symbol in symbol_lookup.items():
                if replacement_name == symbol_name:
                    continue
                if not symbols_type_compatible(replacement_symbol, target_symbol):
                    continue
                distance = semantic_distance(replacement_symbol, target_symbol)
                penalty = 0.0
                if replacement_name.lower() == symbol_name.lower():
                    penalty += 0.25
                declaration_gap = abs(
                    int(replacement_symbol.get("declared_line") or 0) - int(target_symbol.get("declared_line") or 0)
                )
                if declaration_gap <= 2:
                    penalty += 0.10
                candidate_score = round(distance["semantic_distance"] - penalty, 4)
                if candidate_score <= 0.15:
                    continue
                candidates.append(
                    {
                        "call_site": dict(call_site),
                        "visible_scope": dict(visible_scope),
                        "target_argument": dict(argument),
                        "target_symbol": dict(target_symbol),
                        "replacement_symbol": dict(replacement_symbol),
                        "distance": {
                            **distance,
                            "penalty": round(penalty, 4),
                            "candidate_score": candidate_score,
                        },
                        "selection_hints": {
                            "prefer_cross_scope_binding": replacement_symbol.get("kind") != target_symbol.get("kind"),
                            "prefer_stateful_source": str(replacement_symbol.get("kind") or "") == "field",
                            "type_compatibility_score": compatible_type_score(
                                str(replacement_symbol.get("type") or ""),
                                str(target_symbol.get("type") or ""),
                            ),
                        },
                    }
                )
    candidates.sort(
        key=lambda item: (
            -float(((item.get("distance") or {}).get("candidate_score") or 0.0)),
            -float(((item.get("selection_hints") or {}).get("prefer_stateful_source") or 0.0)),
            str(((item.get("replacement_symbol") or {}).get("kind") or "")),
            str(((item.get("replacement_symbol") or {}).get("name") or "")),
        )
    )
    snapshot["wrong_binding_candidates"] = candidates
    snapshot["per_call_scope"] = per_call_scope
    return snapshot


def run_scope_checks(
    plan: InjectionPlanCandidate,
    step: EditStep,
    resolved_anchor: ResolvedAnchor,
    *,
    operator: Any,
    file_text: str = "",
) -> list[dict[str, Any]]:
    issues: list[dict[str, Any]] = []
    if resolved_anchor.file_path != plan.target_handle.file_path:
        issues.append(
            _issue(
                "anchor_file_mismatch",
                "error",
                "Resolved anchor file path does not match target handle file path.",
                resolved_file_path=resolved_anchor.file_path,
                target_file_path=plan.target_handle.file_path,
            )
        )
    if resolved_anchor.metadata.get("absolute_line", 0) <= 0:
        issues.append(
            _issue(
                "anchor_line_missing",
                "error",
                "Resolved anchor absolute line is missing.",
                **dict(resolved_anchor.metadata),
            )
        )

    semantic_snapshot = build_semantic_scope_snapshot(
        plan.target_handle,
        anchor_statement_line=int(resolved_anchor.metadata.get("cleaned_method_line", 0) or 0),
        file_text=file_text,
    )
    resolved_anchor.metadata["scope_snapshot"] = semantic_snapshot
    if str(semantic_snapshot.get("scope_error") or "").strip():
        issues.append(
            _issue(
                "scope_snapshot_parse_failed",
                "warning",
                "Scope snapshot could not be parsed from the fixed target method.",
                parse_error=str(semantic_snapshot.get("scope_error") or ""),
                method_signature=plan.target_handle.method_signature,
            )
        )

    for issue in operator.validate(
        resolved_anchor=resolved_anchor,
        plan=plan,
        step=step,
        file_text=file_text,
        scope_snapshot=semantic_snapshot,
    ):
        issues.append(issue)
    return issues

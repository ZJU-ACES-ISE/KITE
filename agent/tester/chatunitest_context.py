from __future__ import annotations

import os
import re
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from agent.injector.types import ContextItem, TargetHandle
from agent.runtime.fixed_view_loader import resolve_output_root
from agent.target_context.cross_class import (
    _read_fixed_file_from_record,
    infer_target_cross_class_hints,
    load_instance_record,
    retrieve_cross_class_context,
)
from agent.target_context.types import SHARED_SESSION_SCHEMA, SharedContextSession, TargetContextBase
from agent.tools.context_tools import expand_same_class
from skill_library_v2.java_ast_primary import run_source_index
from support.method_level_mutation_scope import _without_annotations
from agent.tester.chatunitest_context_resolver import (
    defects4j_chatunitest_build_paths,
    run_chatunitest_dependency_resolution,
)


CODE_ROOT = Path(__file__).resolve().parents[2]
SUPPORT_ROOT = CODE_ROOT / "support"
if str(SUPPORT_ROOT) not in sys.path:
    sys.path.insert(0, str(SUPPORT_ROOT))


def _simple_name(value: str) -> str:
    return str(value or "").replace("$", ".").rsplit(".", 1)[-1]


def _signature_method_name(value: str) -> str:
    # Annotation arguments may contain parentheses before the method declaration.
    signature = _without_annotations(str(value or ""))
    match = re.search(r"([A-Za-z_$][A-Za-z0-9_$]*)\s*\(", signature)
    return match.group(1) if match else ""


def _parse_source_index(source: str) -> dict[str, Any]:
    with TemporaryDirectory(prefix="bugforge_chatunitest_ast_") as temp_dir:
        source_path = Path(temp_dir) / "Source.java"
        source_path.write_text(str(source or ""), encoding="utf-8")
        response = run_source_index(source_path, source_path, include_enum_constant_methods=True)
    index = dict(response.get("afterIndex") or {})
    if not index.get("classes"):
        errors = "; ".join(str(item) for item in response.get("errors") or [])
        raise RuntimeError(errors or "java_ast_index_empty")
    return index


def _find_class(index: dict[str, Any], class_name: str) -> dict[str, Any]:
    expected = _simple_name(class_name)
    return next(
        (
            dict(item)
            for item in index.get("classes") or []
            if _simple_name(str(item.get("className") or "")) == expected
        ),
        {},
    )


def _find_focal_method(class_info: dict[str, Any], target: TargetHandle) -> dict[str, Any]:
    methods = list(class_info.get("methods") or [])
    expected_signature = "".join(str(target.method_signature or "").split())
    expected_name = _signature_method_name(target.method_signature)
    line = int(target.start_line or 0)
    if line > 0:
        for method in methods:
            if (
                "".join(str(method.get("signature") or "").split()) == expected_signature
                and int(method.get("startLine") or 0) <= line <= int(method.get("endLine") or 0)
            ):
                return dict(method)
    for method in methods:
        if "".join(str(method.get("signature") or "").split()) == expected_signature:
            return dict(method)
    for method in methods:
        if (
            str(method.get("name") or "") == expected_name
            and int(method.get("startLine") or 0) <= line <= int(method.get("endLine") or 0)
        ):
            return dict(method)
    return next(
        (dict(method) for method in methods if str(method.get("name") or "") == expected_name),
        {},
    )


def _methods_for_focal_owner(class_info: dict[str, Any], focal: dict[str, Any]) -> list[dict[str, Any]]:
    owner = str(focal.get("ownerClass") or "")
    methods = [dict(method) for method in class_info.get("methods") or []]
    if owner:
        class_owner = str(class_info.get("className") or "")
        return [
            method for method in methods
            if str(method.get("ownerClass") or "") in {owner, class_owner}
        ]
    return [method for method in methods if not str(method.get("ownerClass") or "")]


def _constructor_hints(class_info: dict[str, Any]) -> list[dict[str, str]]:
    return [
        {
            "signature": str(method.get("signature") or ""),
            "declaration": str(method.get("declaration") or ""),
        }
        for method in class_info.get("methods") or []
        if str(method.get("returnType") or "") == "constructor"
    ][:8]


def _build_static_profile(
    target: TargetHandle,
    target_source: str,
    record: dict[str, Any],
    root: Path,
    cross_hints: list[dict[str, Any]],
    cross_units: list[dict[str, Any]],
) -> dict[str, Any]:
    profile: dict[str, Any] = {"parse_status": "failed", "parse_error": ""}
    try:
        index = _parse_source_index(target_source)
        class_info = _find_class(index, target.class_name)
        focal = _find_focal_method(class_info, target)
    except Exception as exc:
        raise RuntimeError(f"chatunitest_target_ast_parse_failed:{type(exc).__name__}:{exc}") from exc

    calls = sorted({str(item) for item in focal.get("directMethodCalls") or [] if str(item)})
    fields = sorted({str(item) for item in focal.get("directFieldRefs") or [] if str(item)})
    focal_signature = str(focal.get("signature") or target.method_signature)
    relevant_method_names = set(calls)
    focal_owner_methods = _methods_for_focal_owner(class_info, focal)
    all_methods = [
        str(method.get("signature") or "")
        for method in focal_owner_methods
        if str(method.get("signature") or "")
    ]
    if focal_signature and focal_signature not in all_methods:
        all_methods.insert(0, focal_signature)
    focal_name = _signature_method_name(focal_signature)
    if focal_name:
        relevant_method_names.add(focal_name)
    method_signatures = [
        signature for signature in all_methods
        if _signature_method_name(signature) in relevant_method_names
    ]
    method_signatures.extend(
        signature for signature in all_methods if signature not in method_signatures
    )
    class_fields = [
        {
            "name": str(field.get("name") or ""),
            "type": str(field.get("type") or ""),
            "declaration": str(field.get("declaration") or ""),
        }
        for field in class_info.get("fields") or []
    ]
    referenced_fields = set(fields)
    class_fields.sort(key=lambda field: field["name"] not in referenced_fields)
    getter_setter_calls = [
        name for name in calls if re.match(r"^(?:get|set|is)[A-Z0-9_]", name)
    ]
    if index:
        profile["parse_status"] = "ast_primary"
    profile["class_structure"] = {
        "package": str(index.get("packageName") or ""),
        "imports": [str(item) for item in index.get("imports") or []],
        "name": str(class_info.get("className") or target.class_name),
        "kind": str(class_info.get("kind") or ""),
        "declaration": str(class_info.get("declaration") or ""),
        "superclass": str(class_info.get("superClassHint") or ""),
        "interfaces": [str(item) for item in class_info.get("implementedInterfaces") or []],
        "fields": class_fields,
        "method_signatures": method_signatures,
    }
    profile["focal_method_analysis"] = {
        "signature": focal_signature,
        "parameter_types": [str(item) for item in focal.get("parameterTypes") or []],
        "direct_field_accesses": fields,
        "direct_method_calls": calls,
        "getter_setter_calls": getter_setter_calls,
        "constant_references": [
            str(item) for item in focal.get("directConstantRefs") or [] if str(item)
        ],
    }

    dependencies: list[dict[str, Any]] = []
    dependency_structures: list[dict[str, Any]] = []
    skipped_dependencies: list[dict[str, str]] = []

    def skip_dependency(hint: dict[str, Any], reason: str, error: Exception | None = None) -> None:
        diagnostic = {
            "class_name": str(hint.get("class_name") or ""),
            "receiver": str(hint.get("receiver_name") or ""),
            "candidate_file_path": str(hint.get("candidate_file_path") or ""),
            "reason": reason,
        }
        if error is not None:
            diagnostic["error"] = f"{type(error).__name__}: {error}"[:300]
        skipped_dependencies.append(diagnostic)

    for hint in cross_hints:
        file_path = str(hint.get("candidate_file_path") or "")
        if not file_path:
            skip_dependency(hint, "candidate_path_missing")
            continue
        try:
            source = _read_fixed_file_from_record(record, file_path, root)
        except Exception as exc:
            skip_dependency(hint, "source_read_failed", exc)
            continue
        if not str(source or "").strip():
            skip_dependency(hint, "source_missing")
            continue
        try:
            dependency_index = _parse_source_index(source)
            dependency_class = _find_class(dependency_index, str(hint.get("class_name") or ""))
        except Exception as exc:
            skip_dependency(hint, "source_ast_parse_failed", exc)
            continue
        if not dependency_class:
            skip_dependency(hint, "class_not_found")
            continue

        dependencies.append(
            {
                "receiver": str(hint.get("receiver_name") or ""),
                "class_name": str(hint.get("class_name") or ""),
                "referenced_methods": [str(item) for item in hint.get("referenced_methods") or []],
                "candidate_file_path": file_path,
            }
        )
        dependency_structures.append(
            {
                "class_name": str(hint.get("class_name") or ""),
                "superclass": str(dependency_class.get("superClassHint") or ""),
                "interfaces": [str(item) for item in dependency_class.get("implementedInterfaces") or []],
                "fields": [
                    {"name": str(field.get("name") or ""), "type": str(field.get("type") or "")}
                    for field in dependency_class.get("fields") or []
                ],
                "constructors": _constructor_hints(dependency_class),
            }
        )

    profile["direct_dependency_slice"] = {
        "scope": "direct_calls_and_field_accesses",
        "method_calls": calls,
        "field_accesses": fields,
        "supporting_methods": [
            {
                "class_name": str(unit.get("class_name") or ""),
                "signature": str(unit.get("method_signature") or ""),
            }
            for unit in cross_units
        ],
    }
    profile["object_construction_hints"] = {
        "scope": "one_hop_static_dependency_hints",
        "dependencies": dependencies,
        "dependency_class_structures": dependency_structures,
        "skipped_dependencies": skipped_dependencies,
        "explicit_new_types": sorted(
            {
                _simple_name(item)
                for item in re.findall(
                    r"\bnew\s+([A-Za-z_$][A-Za-z0-9_$.]*)\s*\(",
                    str(target.method_source or ""),
                )
            }
        ),
    }
    return profile



def _source_range(source: str, start_line: int, end_line: int) -> str:
    lines = str(source or "").splitlines()
    start = max(int(start_line or 1), 1)
    end = max(int(end_line or start), start)
    return "\n".join(lines[start - 1:end]).strip()


def _normalized_signature(signature: str) -> str:
    return "".join(str(signature or "").split())


def _method_source_unit(
    *,
    target: TargetHandle,
    file_path: str,
    class_name: str,
    method: dict[str, Any],
    source: str,
    role: str,
    snippet: str | None = None,
) -> dict[str, Any]:
    signature = str(method.get("signature") or method.get("declaration") or "")
    return {
        "context_id": f"chatunitest:{role}:{file_path}:{signature}",
        "role": role,
        "file_path": file_path,
        "class_name": class_name,
        "method_signature": signature,
        "start_line": int(method.get("startLine") or 0),
        "end_line": int(method.get("endLine") or 0),
        "snippet_text": snippet if snippet is not None else _source_range(
            source, int(method.get("startLine") or 0), int(method.get("endLine") or 0)
        ),
        "symbol_id": signature,
        "file_kind": "java_method",
        "source": "chatunitest_symbol_solver",
        "relevance": 1.0,
    }


def _is_original_getter_setter(method: dict[str, Any]) -> bool:
    name = str(method.get("name") or "")
    if str(method.get("returnType") or "") == "constructor":
        return False
    parameter_count = len(method.get("parameterTypes") or [])
    if name.startswith("get") and parameter_count == 0:
        return True
    if name.startswith("set"):
        return True
    return False


def _find_source_dependency(
    class_name: str,
    source_roots: list[str | Path],
) -> tuple[Path | None, str]:
    normalized = str(class_name or "").replace("$", ".")
    candidates: list[Path] = []
    for root_value in source_roots:
        root = Path(root_value)
        parts = normalized.split(".")
        while parts:
            candidate = root.joinpath(*parts).with_suffix(".java")
            if candidate.is_file():
                candidates.append(candidate)
            parts.pop()
    if not candidates:
        return None, ""
    candidate = sorted(candidates, key=lambda item: len(item.parts))[0]
    return candidate, candidate.read_text(encoding="utf-8", errors="replace")


def _class_dependency_snippet(
    source: str,
    index: dict[str, Any],
    class_info: dict[str, Any],
    dependency: dict[str, Any],
) -> str:
    package = str(index.get("packageName") or "")
    imports = [f"import {item};" for item in index.get("imports") or []]
    header_lines = str(source or "").splitlines()
    start_line = int(class_info.get("startLine") or 1)
    end_line = int(class_info.get("endLine") or start_line)
    class_lines = header_lines[start_line - 1:end_line]
    header: list[str] = []
    for line in class_lines:
        header.append(line)
        if "{" in line:
            break
    pieces: list[str] = []
    if package:
        pieces.append(f"package {package};")
    pieces.extend(imports)
    pieces.extend(header)
    methods = list(class_info.get("methods") or [])
    for field in class_info.get("fields") or []:
        declaration = str(field.get("declaration") or "")
        if declaration:
            pieces.append(declaration)
    dependency_signatures = {
        _normalized_signature(str(item)) for item in dependency.get("method_signatures") or []
    }
    for method in methods:
        is_constructor = str(method.get("returnType") or "") == "constructor"
        is_getter_setter = _is_original_getter_setter(method)
        signature = _normalized_signature(str(method.get("signature") or ""))
        requested = signature in dependency_signatures
        if not (is_constructor or is_getter_setter or requested):
            continue
        if _is_original_getter_setter(method):
            brief = str(method.get("declaration") or "")
            if brief:
                pieces.append(brief + ";")
        if is_constructor or requested:
            code = _source_range(source, int(method.get("startLine") or 0), int(method.get("endLine") or 0))
            if code:
                pieces.append(code)
    pieces.append("}")
    return "\n".join(item for item in pieces if item)


def _build_original_style_units(
    target: TargetHandle,
    target_source: str,
    record: dict[str, Any],
    root: Path,
    build_paths: dict[str, Any],
    resolution: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    index = _parse_source_index(target_source)
    class_info = _find_class(index, target.class_name)
    if not class_info:
        raise RuntimeError(f"chatunitest_target_class_not_found:{target.class_name}")
    focal = _find_focal_method(class_info, target)
    if not focal:
        raise RuntimeError(f"chatunitest_target_method_not_found:{target.method_signature}")
    focal_signature = str(focal.get("signature") or target.method_signature)
    target_file = Path(str(build_paths["checkout_dir"])) / str(target.file_path).replace("/", os.sep)
    target_file = target_file.resolve()
    checkout = Path(str(build_paths["checkout_dir"])).resolve()
    if not target_file.is_relative_to(checkout) or not target_file.is_file():
        raise RuntimeError(f"chatunitest_fixed_target_source_unavailable:{target.file_path}")
    source_roots = [Path(item) for item in build_paths.get("source_roots") or []]
    owner_fqn = ".".join(item for item in [str(index.get("packageName") or ""), str(class_info.get("className") or "")] if item)
    dependencies = [dict(item) for item in resolution.get("dependentMethods") or []]
    constructor_dependencies = [dict(item) for item in resolution.get("constructorDependencies") or []]
    dependency_by_class: dict[str, dict[str, Any]] = {}
    for dependency in dependencies:
        class_name = str(dependency.get("className") or "")
        if not class_name:
            continue
        key = class_name
        if key in dependency_by_class:
            existing = dependency_by_class[key]
            existing["method_signatures"] = list(dict.fromkeys(
                [*(existing.get("method_signatures") or []), *(dependency.get("methodSignatures") or [])]
            ))
        else:
            dependency_by_class[key] = {
                "class_name": class_name,
                "method_signatures": list(dependency.get("methodSignatures") or []),
            }

    focal_dependency_names = {str(item.get("className") or "") for item in dependencies}
    # AbstractRunner only adds constructor dependencies on the withDep path.
    if resolution.get("dependencyMode") != "withoutDep":
        for dependency in constructor_dependencies:
            class_name = str(dependency.get("className") or "")
            if not class_name or class_name in focal_dependency_names:
                continue
            dependency_by_class.setdefault(class_name, {
                "class_name": class_name,
                "method_signatures": list(dependency.get("methodSignatures") or []),
            })
    focal_owner_methods = _methods_for_focal_owner(class_info, focal)
    if resolution.get("dependencyMode") == "withoutDep":
        selected_same_methods = [
            method for method in focal_owner_methods
            if _normalized_signature(str(method.get("signature") or "")) != _normalized_signature(focal_signature)
        ]
    else:
        selected_same_signatures: set[str] = set()
        for dependency in dependencies:
            dep_name = str(dependency.get("className") or "")
            if dep_name == owner_fqn or _simple_name(dep_name) == _simple_name(owner_fqn):
                selected_same_signatures.update(
                    _normalized_signature(str(signature))
                    for signature in dependency.get("methodSignatures") or []
                )
        selected_same_methods = [
            method for method in focal_owner_methods
            if _normalized_signature(str(method.get("signature") or "")) in selected_same_signatures
            or (
                str(method.get("returnType") or "") != "constructor"
                and _is_original_getter_setter(method)
            )
            or str(method.get("returnType") or "") == "constructor"
        ]
        # Constructors are included by AbstractRunner in the dependent path, while no-dependency
        # mode supplies only their signatures. Preserve the original dependency filtering below.

    same_units: list[dict[str, Any]] = []
    if resolution.get("dependencyMode") == "withoutDep":
        constructors = [m for m in selected_same_methods if str(m.get("returnType") or "") == "constructor"]
        for method in constructors:
            declaration = str(method.get("declaration") or "")
            if declaration:
                same_units.append(_method_source_unit(
                    target=target, file_path=target.file_path, class_name=target.class_name,
                    method=method, source=target_source, role="sibling_method", snippet=declaration + ";"
                ))
        selected_same_methods = [m for m in selected_same_methods if str(m.get("returnType") or "") != "constructor"]
    for method in selected_same_methods:
        if _normalized_signature(str(method.get("signature") or "")) == _normalized_signature(focal_signature):
            continue
        same_units.append(_method_source_unit(
            target=target, file_path=target.file_path, class_name=target.class_name,
            method=method, source=target_source, role="sibling_method"
        ))

    cross_units: list[dict[str, Any]] = []
    dependency_structures: list[dict[str, Any]] = []
    skipped: list[dict[str, str]] = []
    for dependency in dependency_by_class.values():
        class_name = str(dependency.get("class_name") or "")
        if class_name == owner_fqn or _simple_name(class_name) == _simple_name(owner_fqn):
            continue
        dependency_file, dependency_source = _find_source_dependency(class_name, source_roots)
        if dependency_file is None:
            skipped.append({"class_name": class_name, "reason": "project_source_not_found"})
            continue
        try:
            dependency_index = _parse_source_index(dependency_source)
            dependency_class = _find_class(dependency_index, class_name)
        except Exception as exc:
            skipped.append({"class_name": class_name, "reason": f"source_ast_parse_failed:{type(exc).__name__}"})
            continue
        if not dependency_class:
            skipped.append({"class_name": class_name, "reason": "class_not_found"})
            continue
        snippet = _class_dependency_snippet(dependency_source, dependency_index, dependency_class, dependency)
        try:
            relative_path = dependency_file.resolve().relative_to(checkout).as_posix()
        except ValueError:
            relative_path = dependency_file.name
        cross_units.append({
            "context_id": f"chatunitest:cross_class:{class_name}:{relative_path}",
            "role": "cross_class_method",
            "file_path": relative_path,
            "class_name": class_name,
            "method_signature": ", ".join(dependency.get("method_signatures") or []) or class_name,
            "start_line": int(dependency_class.get("startLine") or 0),
            "end_line": int(dependency_class.get("endLine") or 0),
            "snippet_text": snippet,
            "symbol_id": class_name,
            "file_kind": "java_class",
            "source": "chatunitest_symbol_solver",
            "relevance": 1.0,
        })
        dependency_structures.append({
            "class_name": class_name,
            "superclass": str(dependency_class.get("superClassHint") or ""),
            "interfaces": [str(item) for item in dependency_class.get("implementedInterfaces") or []],
            "fields": [
                {"name": str(field.get("name") or ""), "type": str(field.get("type") or "")}
                for field in dependency_class.get("fields") or []
            ],
            "constructors": _constructor_hints(dependency_class),
            "referenced_methods": list(dependency.get("method_signatures") or []),
        })

    metadata = {
        "dependency_mode": str(resolution.get("dependencyMode") or "withoutDep"),
        "target_signature": focal_signature,
        "owner_class": owner_fqn,
        "dependent_methods": [
            {
                "class_name": str(item.get("className") or ""),
                "method_signatures": list(item.get("methodSignatures") or []),
            }
            for item in dependencies
        ],
        "constructor_dependencies": constructor_dependencies,
        "skipped_dependencies": skipped,
        "same_class_signatures": [str(item.get("method_signature") or "") for item in same_units],
        "dependency_class_structures": dependency_structures,
        "symbol_resolution": {
            "parameter_resolution_failures": int(resolution.get("parameterResolutionFailures") or 0),
            "method_resolution_failures": int(resolution.get("methodResolutionFailures") or 0),
        },
    }
    return same_units, cross_units, metadata


def build_chatunitest_context_session(
    target_handle: TargetHandle,
    *,
    output_root: str | Path | None = None,
    same_class_limit: int = 2,
    cross_class_limit: int = 4,
) -> SharedContextSession:
    root = resolve_output_root(output_root)
    record = load_instance_record(target_handle.instance_id, root)
    target_source = _read_fixed_file_from_record(record, target_handle.file_path, root)
    dataset = str(record.get("dataset") or "").strip().lower()

    if dataset == "defects4j":
        build_paths = defects4j_chatunitest_build_paths(record, root)
        target_file = Path(str(build_paths["checkout_dir"])) / target_handle.file_path.replace("/", os.sep)
        target_source = target_file.read_text(encoding="utf-8", errors="replace")
        method_name = _signature_method_name(target_handle.method_signature)
        resolution = run_chatunitest_dependency_resolution(
            target_file,
            target_class_name=target_handle.class_name,
            target_method_name=method_name,
            target_start_line=target_handle.start_line,
            classpath_entries=list(build_paths.get("classpath_entries") or []),
            source_roots=list(build_paths.get("source_roots") or []),
        )
        same_units, cross_units, original_context = _build_original_style_units(
            target_handle, target_source, record, root, build_paths, resolution
        )
        cross_hints: list[dict[str, Any]] = []
    else:
        build_paths = {}
        original_context = {}
        resolution = {}
        cross_hints = infer_target_cross_class_hints(target_handle, output_root=root)
        same_payload = expand_same_class(
            target_handle.instance_id,
            target_handle.method_target_id,
            limit=max(int(same_class_limit), 0),
            output_root=root,
        )
        cross_payload = retrieve_cross_class_context(
            target_handle,
            class_names=[str(item.get("class_name") or "") for item in cross_hints],
            limit=max(int(cross_class_limit), 0),
            output_root=root,
        )
        same_units = [
            dict(item) for item in same_payload.get("sibling_methods") or []
            if str(item.get("role") or "") == "sibling_method"
        ]
        cross_units = [
            dict(item) for item in cross_payload.get("context_units") or []
            if str(item.get("role") or "") == "cross_class_method"
        ]

    static_profile = _build_static_profile(
        target_handle, target_source, record, root, cross_hints, cross_units
    )
    if original_context:
        class_structure = dict(static_profile.get("class_structure") or {})
        focal_signature = str(original_context.get("target_signature") or target_handle.method_signature)
        class_structure["method_signatures"] = [focal_signature] + [
            str(item.get("method_signature") or "")
            for item in same_units
            if str(item.get("method_signature") or "") and str(item.get("method_signature") or "") != focal_signature
        ]
        static_profile["class_structure"] = class_structure
        static_profile["dependency_mode"] = original_context["dependency_mode"]
        static_profile["chatunitest_original_context"] = {
            "dependency_mode": original_context["dependency_mode"],
            "target_signature": original_context["target_signature"],
            "owner_class": original_context["owner_class"],
            "dependent_methods": [
                {
                    "class_name": str(item.get("class_name") or ""),
                    "method_signatures": list(item.get("method_signatures") or []),
                }
                for item in original_context.get("dependent_methods") or []
            ],
            "constructor_dependency_classes": [
                str(item.get("className") or "")
                for item in original_context.get("constructor_dependencies") or []
            ],
            "same_class_signatures": list(original_context.get("same_class_signatures") or []),
            "dependency_classes": [
                str(item.get("class_name") or "")
                for item in original_context.get("dependency_class_structures") or []
            ],
            "skipped_dependencies": list(original_context.get("skipped_dependencies") or []),
            "symbol_resolution": dict(original_context.get("symbol_resolution") or {}),
        }
        static_profile["direct_dependency_slice"] = {
            "scope": "chatunitest_symbol_solver",
            "dependency_mode": original_context["dependency_mode"],
            "method_calls": [
                str(signature)
                for item in original_context.get("dependent_methods") or []
                for signature in item.get("method_signatures") or []
            ],
            "field_accesses": list(static_profile.get("focal_method_analysis", {}).get("direct_field_accesses") or []),
            "supporting_methods": [
                {
                    "class_name": str(item.get("class_name") or ""),
                    "signature": str(signature),
                }
                for item in original_context.get("dependent_methods") or []
                for signature in item.get("method_signatures") or []
            ],
        }
        construction = dict(static_profile.get("object_construction_hints") or {})
        construction["scope"] = "chatunitest_symbol_solver"
        construction["dependencies"] = [
            {
                "class_name": str(item.get("class_name") or ""),
                "referenced_methods": list(item.get("method_signatures") or []),
            }
            for item in original_context.get("dependent_methods") or []
        ]
        construction["dependency_class_structures"] = [
            {
                "class_name": str(item.get("class_name") or ""),
                "referenced_methods": list(item.get("referenced_methods") or []),
            }
            for item in original_context.get("dependency_class_structures") or []
        ]
        construction["skipped_dependencies"] = list(original_context.get("skipped_dependencies") or [])
        static_profile["object_construction_hints"] = construction

    items = [
        ContextItem(
            context_id=f"ctx:target:{target_handle.method_target_id}",
            role="target_method",
            file_path=target_handle.file_path,
            class_name=target_handle.class_name,
            method_signature=target_handle.method_signature,
            start_line=target_handle.start_line,
            end_line=target_handle.end_line,
            snippet_text=target_handle.method_source,
            symbol_id=target_handle.method_target_id,
            file_kind="java_method",
            source="target_handle",
            source_tool="chatunitest_static_recall",
            retrieval_round=0,
        )
    ]
    items.extend(
        ContextItem.from_runtime_unit(
            item,
            source_tool="chatunitest_symbol_solver" if original_context else "chatunitest_same_class",
            retrieval_round=1,
        )
        for item in same_units
    )
    items.extend(
        ContextItem.from_runtime_unit(
            item,
            source_tool="chatunitest_symbol_solver" if original_context else "chatunitest_cross_class",
            retrieval_round=1,
        )
        for item in cross_units
    )
    counts = {
        "target_method": 1,
        "same_class_methods": len(same_units),
        "cross_class_dependencies": len(cross_units),
        "related_tests": 0,
    }
    base = TargetContextBase(
        schema_version="bugforge.target_context.chatunitest_static_base.v1",
        target_handle=target_handle,
        summary={"chatunitest_static_profile": static_profile},
    )
    mode = str(original_context.get("dependency_mode") or "heuristic") if original_context else "heuristic"
    return SharedContextSession(
        schema_version=SHARED_SESSION_SCHEMA,
        target_handle=target_handle,
        target_context_base=base,
        context_items=items,
        retrieval_trace=[
            {
                "tool_name": f"chatunitest_symbol_solver_{mode}" if original_context else "chatunitest_static_same_class_recall",
                "selected_units": len(same_units),
                "related_tests_requested": False,
                "dependency_mode": mode,
            },
            {
                "tool_name": "chatunitest_symbol_solver_dependency_classes" if original_context else "chatunitest_static_cross_class_recall",
                "selected_units": len(cross_units),
                "dependency_hints": len(original_context.get("dependent_methods") or []) if original_context else len(cross_hints),
                "related_tests_requested": False,
            },
        ],
        summary={
            "counts": counts,
            "chatunitest_static_profile": static_profile,
            "included_roles": ["target_method", "sibling_method", "cross_class_method"],
            "excluded_roles": ["trigger_test", "relevant_test"],
        },
        retrieval_mode="chatunitest_static",
        options={
            "same_class_limit": max(int(same_class_limit), 0),
            "cross_class_limit": max(int(cross_class_limit), 0),
            "include_related_tests": False,
            "ast_static_analysis": True,
            "chatunitest_context_strategy": "original_symbol_solver" if original_context else "legacy_static_recall",
        },
        notes=["original_chatunitest_context_semantics" if original_context else "paper_inspired_static_focus_context", "related_tests_excluded"],
        stop_reason="symbol_resolved" if original_context else "static_dependencies_resolved",
    )

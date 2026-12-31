from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from agent.runtime.fixed_view_loader import get_method_target, load_runtime_view
from agent.runtime.iterative_retriever import build_iterative_method_context_bundle
from agent.runtime.query_planner import build_method_context_query
from agent.runtime.retrieval_engine import retrieve_context_for_method_target


CODE_ROOT = Path(__file__).resolve().parents[2]
SUPPORT_ROOT = CODE_ROOT / "support"
if str(SUPPORT_ROOT) not in sys.path:
    sys.path.insert(0, str(SUPPORT_ROOT))

from support.defects4j_context import runtime_context_storage_dir  # type: ignore


def _now_stamp() -> str:
    return datetime.now(timezone.utc).isoformat().replace(":", "-")


def _bundle_output_path(output_root: str | Path | None, instance_id: str, profile_name: str, method_target_id: str) -> Path:
    safe_profile = "".join(ch if ch.isalnum() or ch in {"_", "-", "."} else "_" for ch in profile_name) or "generic"
    safe_method_target = "".join(ch if ch.isalnum() or ch in {"_", "-", "."} else "_" for ch in method_target_id) or "method_target"
    root = Path(output_root) if output_root is not None else CODE_ROOT / "output"
    bundle_dir = runtime_context_storage_dir(root, instance_id) / "bundles"
    bundle_dir.mkdir(parents=True, exist_ok=True)
    return bundle_dir / f"{safe_profile}__{safe_method_target}__{_now_stamp()}.json"


def _match_target_method_unit(runtime_view: dict[str, Any], method_target: dict[str, Any]) -> dict[str, Any] | None:
    runtime_repo_context_index = runtime_view.get("runtime_repo_context_index") or {}
    for unit in runtime_repo_context_index.get("context_units") or []:
        if str(unit.get("role") or "") != "target_method":
            continue
        if str(unit.get("symbol_id") or "") and str(unit.get("symbol_id") or "") == str(method_target.get("symbol_id") or ""):
            return dict(unit)
        if (
            str(unit.get("file_path") or "") == str(method_target.get("file_path") or "")
            and str(unit.get("class_name") or "") == str(method_target.get("class_name") or "")
            and str(unit.get("method_signature") or "") == str(method_target.get("method_signature") or "")
        ):
            return dict(unit)
    return None


def _collect_units_by_role(
    runtime_view: dict[str, Any],
    *,
    roles: set[str],
    file_path: str | None = None,
    class_name: str | None = None,
    exclude_signature: str | None = None,
    limit: int = 8,
) -> list[dict[str, Any]]:
    runtime_repo_context_index = runtime_view.get("runtime_repo_context_index") or {}
    result = []
    for unit in runtime_repo_context_index.get("context_units") or []:
        role = str(unit.get("role") or "")
        if role not in roles:
            continue
        if file_path and str(unit.get("file_path") or "") != file_path:
            continue
        if class_name and str(unit.get("class_name") or "") != class_name:
            continue
        if exclude_signature and str(unit.get("method_signature") or "") == exclude_signature:
            continue
        result.append(dict(unit))
    result.sort(
        key=lambda item: (
            str(item.get("file_path") or ""),
            int(item.get("start_line") or 0),
            str(item.get("method_signature") or ""),
        )
    )
    return result[: max(int(limit), 0)]


def _collect_test_units_for_target(runtime_view: dict[str, Any], method_target: dict[str, Any], limit: int = 10) -> list[dict[str, Any]]:
    runtime_repo_context_index = runtime_view.get("runtime_repo_context_index") or {}
    target_symbol_id = str(method_target.get("symbol_id") or "")
    directly_linked_ids: set[str] = set()
    for relation in runtime_repo_context_index.get("relations") or []:
        relation_type = str(relation.get("type") or "")
        from_id = str(relation.get("from_id") or "")
        to_id = str(relation.get("to_id") or "")
        if relation_type == "TESTED_BY" and from_id == target_symbol_id and to_id:
            directly_linked_ids.add(to_id)
        if relation_type == "TESTS" and to_id == target_symbol_id and from_id:
            directly_linked_ids.add(from_id)
    ranked: list[tuple[int, dict[str, Any]]] = []
    for unit in runtime_repo_context_index.get("context_units") or []:
        role = str(unit.get("role") or "")
        if role != "relevant_test":
            continue
        symbol_id = str(unit.get("symbol_id") or "")
        priority = 2
        if symbol_id and symbol_id in directly_linked_ids:
            priority = -1
        ranked.append((priority, dict(unit)))
    ranked.sort(
        key=lambda item: (
            item[0],
            str(item[1].get("file_path") or ""),
            int(item[1].get("start_line") or 0),
        )
    )
    return [item for _, item in ranked[: max(int(limit), 0)]]


def _build_single_pass_method_context_bundle(
    instance_id: str,
    method_target_id: str,
    *,
    profile_name: str = "generic",
    essential_query: str = "",
    extra_requirements: list[str] | None = None,
    constraints: dict[str, Any] | None = None,
    budget: dict[str, Any] | None = None,
    output_root: str | Path | None = None,
    prefer_ast: bool = False,
) -> tuple[dict[str, Any], Path]:
    query = build_method_context_query(
        instance_id,
        method_target_id,
        profile_name=profile_name,
        essential_query=essential_query,
        extra_requirements=extra_requirements,
        constraints=constraints,
        budget=budget,
        output_root=output_root,
    )
    method_target = dict(query.get("method_target") or get_method_target(instance_id, method_target_id, output_root=output_root))
    runtime_view = load_runtime_view(instance_id, output_root=output_root)
    runtime_instance = runtime_view.get("runtime_instance") or {}
    retrieval_package, retrieval_path = retrieve_context_for_method_target(
        instance_id,
        method_target_id,
        purpose=str(query.get("purpose") or "injection_planning"),
        essential_query=str(query.get("essential_query") or ""),
        extra_requirements=list(query.get("extra_requirements") or []),
        constraints=dict(query.get("constraints") or {}),
        budget=dict(query.get("budget") or {}),
        output_root=output_root,
        prefer_ast=prefer_ast,
    )
    target_code = _match_target_method_unit(runtime_view, method_target)
    same_class_methods = _collect_units_by_role(
        runtime_view,
        roles={"sibling_method"},
        file_path=str(method_target.get("file_path") or ""),
        class_name=str(method_target.get("class_name") or ""),
        exclude_signature=str(method_target.get("method_signature") or ""),
        limit=8,
    )
    related_tests = _collect_test_units_for_target(runtime_view, method_target, limit=10)
    text_context = _collect_units_by_role(runtime_view, roles={"readme_text"}, limit=4)
    bundle = {
        "schema_version": "bugforge.agent.method_context_bundle.v1",
        "instance_id": instance_id,
        "profile_name": str(query.get("profile_name") or profile_name),
        "method_target_id": method_target_id,
        "method_target": method_target,
        "target_code": target_code or {
            "file_path": method_target.get("file_path"),
            "class_name": method_target.get("class_name"),
            "method_signature": method_target.get("method_signature"),
            "start_line": method_target.get("start_line"),
            "end_line": method_target.get("end_line"),
            "snippet_text": "",
        },
        "retrieval_query": query,
        "retrieval_output_path": str(retrieval_path),
        "retrieved_context": {
            "selected_context_ids": list(retrieval_package.get("selected_context_ids") or []),
            "grouped_by_file": list(retrieval_package.get("grouped_by_file") or []),
            "stats": dict(retrieval_package.get("stats") or {}),
            "memory_hits": list(retrieval_package.get("memory_hits") or []),
            "repo_hits": list(retrieval_package.get("repo_hits") or []),
        },
        "adjacent_same_class_context": same_class_methods,
        "related_test_context": related_tests,
        "text_context": text_context,
        "build_test_commands": runtime_instance.get("build_test_commands") or {},
        "view_policy": runtime_instance.get("view_policy") or {},
        "generated_at": _now_stamp(),
    }
    output_path = _bundle_output_path(output_root, instance_id, profile_name, method_target_id)
    output_path.write_text(json.dumps(bundle, ensure_ascii=False, indent=2), encoding="utf-8")
    return bundle, output_path


def build_method_context_bundle(
    instance_id: str,
    method_target_id: str,
    *,
    profile_name: str = "repair",
    essential_query: str = "",
    extra_requirements: list[str] | None = None,
    constraints: dict[str, Any] | None = None,
    budget: dict[str, Any] | None = None,
    output_root: str | Path | None = None,
    prefer_ast: bool = False,
    iterative: bool = True,
    max_refined_query_loop: int | None = None,
) -> tuple[dict[str, Any], Path]:
    if iterative:
        return build_iterative_method_context_bundle(
            instance_id,
            method_target_id,
            profile_name=profile_name,
            essential_query=essential_query,
            extra_requirements=extra_requirements,
            constraints=constraints,
            budget=budget,
            output_root=output_root,
            prefer_ast=prefer_ast,
            max_refined_query_loop=max_refined_query_loop,
        )
    return _build_single_pass_method_context_bundle(
        instance_id,
        method_target_id,
        profile_name=profile_name,
        essential_query=essential_query,
        extra_requirements=extra_requirements,
        constraints=constraints,
        budget=budget,
        output_root=output_root,
        prefer_ast=prefer_ast,
    )

from __future__ import annotations

from pathlib import Path
from typing import Any

from agent.runtime.fixed_view_loader import get_method_target, load_runtime_view
from agent.runtime.policy import get_context_profile


def _resolve_output_root(output_root: str | Path | None = None) -> str | Path | None:
    return output_root


def _compact_ws(text: str | None) -> str:
    return " ".join(str(text or "").split()).strip()


def _merge_unique(values: list[str]) -> list[str]:
    result: list[str] = []
    seen: set[str] = set()
    for value in values:
        token = _compact_ws(value)
        if not token:
            continue
        key = token.lower()
        if key in seen:
            continue
        seen.add(key)
        result.append(token)
    return result


def build_method_context_query(
    instance_id: str,
    method_target_id: str,
    *,
    profile_name: str = "generic",
    purpose: str | None = None,
    essential_query: str = "",
    extra_requirements: list[str] | None = None,
    constraints: dict[str, Any] | None = None,
    budget: dict[str, Any] | None = None,
    output_root: str | Path | None = None,
) -> dict[str, Any]:
    target = get_method_target(instance_id, method_target_id, output_root=_resolve_output_root(output_root))
    runtime_view = load_runtime_view(instance_id, output_root=_resolve_output_root(output_root))
    runtime_instance = runtime_view.get("runtime_instance") or {}
    profile = get_context_profile(profile_name)
    merged_constraints = dict(profile.get("constraints") or {})
    merged_constraints.update(constraints or {})
    merged_budget = dict(profile.get("budget") or {})
    merged_budget.update(budget or {})
    merged_requirements = _merge_unique(list(profile.get("extra_requirements") or []) + list(extra_requirements or []))
    resolved_purpose = _compact_ws(purpose) or str(profile.get("purpose") or "injection_planning")
    resolved_essential_query = _compact_ws(essential_query) or str(profile.get("essential_query") or "")
    selector = {
        "files": [str(target.get("file_path") or "")] if str(target.get("file_path") or "") else [],
        "classes": [str(target.get("class_name") or "")] if str(target.get("class_name") or "") else [],
        "methods": [str(target.get("method_signature") or "")] if str(target.get("method_signature") or "") else [],
    }
    return {
        "schema_version": "bugforge.agent.method_context_query.v1",
        "instance_id": instance_id,
        "profile_name": str(profile.get("profile_name") or profile_name),
        "method_target_id": method_target_id,
        "method_target": target,
        "target_selector": selector,
        "purpose": resolved_purpose,
        "essential_query": resolved_essential_query,
        "extra_requirements": merged_requirements,
        "constraints": merged_constraints,
        "budget": merged_budget,
        "retrieval_strategy": {
            "memory_first": True,
            "graph_expansion_ready": True,
            "fixed_only": True,
            "minimum_execution_unit": "method",
        },
        "build_test_commands": runtime_instance.get("build_test_commands") or {},
        "view_policy": runtime_instance.get("view_policy") or {},
    }

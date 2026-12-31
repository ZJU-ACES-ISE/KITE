from __future__ import annotations

from pathlib import Path
from typing import Any

from agent.runtime.context_bundle import build_method_context_bundle as runtime_build_method_context_bundle
from agent.runtime.policy import get_context_profile, runtime_policy_summary, supported_context_profiles
from agent.runtime.query_planner import build_method_context_query as runtime_build_method_context_query


def supported_profiles() -> list[str]:
    return supported_context_profiles()


def get_profile(profile_name: str) -> dict[str, Any]:
    return get_context_profile(profile_name)


def get_runtime_policy() -> dict[str, Any]:
    return runtime_policy_summary()


def plan_method_context_query(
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
    return runtime_build_method_context_query(
        instance_id,
        method_target_id,
        profile_name=profile_name,
        purpose=purpose,
        essential_query=essential_query,
        extra_requirements=extra_requirements,
        constraints=constraints,
        budget=budget,
        output_root=output_root,
    )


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
    return runtime_build_method_context_bundle(
        instance_id,
        method_target_id,
        profile_name=profile_name,
        essential_query=essential_query,
        extra_requirements=extra_requirements,
        constraints=constraints,
        budget=budget,
        output_root=output_root,
        prefer_ast=prefer_ast,
        iterative=iterative,
        max_refined_query_loop=max_refined_query_loop,
    )


def build_injector_context_bundle(
    instance_id: str,
    method_target_id: str,
    *,
    essential_query: str = "",
    extra_requirements: list[str] | None = None,
    constraints: dict[str, Any] | None = None,
    budget: dict[str, Any] | None = None,
    output_root: str | Path | None = None,
    prefer_ast: bool = False,
    iterative: bool = True,
    max_refined_query_loop: int | None = None,
) -> tuple[dict[str, Any], Path]:
    return build_method_context_bundle(
        instance_id,
        method_target_id,
        profile_name="repair",
        essential_query=essential_query,
        extra_requirements=extra_requirements,
        constraints=constraints,
        budget=budget,
        output_root=output_root,
        prefer_ast=prefer_ast,
        iterative=iterative,
        max_refined_query_loop=max_refined_query_loop,
    )


def build_tester_context_bundle(
    instance_id: str,
    method_target_id: str,
    *,
    essential_query: str = "",
    extra_requirements: list[str] | None = None,
    constraints: dict[str, Any] | None = None,
    budget: dict[str, Any] | None = None,
    output_root: str | Path | None = None,
    prefer_ast: bool = False,
    iterative: bool = True,
    max_refined_query_loop: int | None = None,
) -> tuple[dict[str, Any], Path]:
    return build_method_context_bundle(
        instance_id,
        method_target_id,
        profile_name="repair",
        essential_query=essential_query,
        extra_requirements=extra_requirements,
        constraints=constraints,
        budget=budget,
        output_root=output_root,
        prefer_ast=prefer_ast,
        iterative=iterative,
        max_refined_query_loop=max_refined_query_loop,
    )

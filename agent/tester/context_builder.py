from __future__ import annotations

from pathlib import Path
from typing import Any

from agent.tools.bundle_tools import build_tester_context_bundle
from agent.target_context import (
    build_shared_context_session,
    build_target_context_base,
    materialize_shared_context_session,
)


def prepare_tester_context(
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
    return build_tester_context_bundle(
        instance_id,
        method_target_id,
        essential_query=essential_query,
        extra_requirements=extra_requirements,
        constraints=constraints,
        budget=budget,
        output_root=output_root,
        prefer_ast=prefer_ast,
        iterative=iterative,
        max_refined_query_loop=max_refined_query_loop,
    )


def prepare_shared_target_context_for_tester(
    instance_id: str,
    method_target_id: str,
    *,
    output_root: str | Path | None = None,
    same_class_limit: int = 2,
    related_test_limit: int = 2,
    graph_limit: int = 4,
    graph_relation_types: list[str] | None = None,
    materialize: bool = True,
    retrieval_mode: str = "agent_iterative",
    max_recall_rounds: int = 3,
    max_tools_per_round: int = 3,
    config_path: str | None = None,
    allow_agent_fallback: bool = True,
) -> tuple[dict[str, Any], Path]:
    target_context_base = build_target_context_base(
        {
            "instance_id": instance_id,
            "method_target_id": method_target_id,
        },
        output_root=output_root,
    )
    session = build_shared_context_session(
        target_context_base,
        output_root=output_root,
        same_class_limit=same_class_limit,
        related_test_limit=related_test_limit,
        graph_limit=graph_limit,
        graph_relation_types=graph_relation_types,
        materialize_base=materialize,
        retrieval_mode=retrieval_mode,
        max_recall_rounds=max_recall_rounds,
        max_tools_per_round=max_tools_per_round,
        config_path=config_path,
        allow_agent_fallback=allow_agent_fallback,
    )
    output_path = (
        materialize_shared_context_session(session, output_root=output_root)
        if materialize
        else Path("")
    )
    return session.to_dict(), output_path

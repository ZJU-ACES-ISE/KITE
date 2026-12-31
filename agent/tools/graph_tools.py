from __future__ import annotations

from pathlib import Path
from typing import Any

from agent.runtime.graph_walk import graph_subgoal_search as runtime_graph_subgoal_search
from agent.runtime.graph_walk import inspect_graph_node as runtime_inspect_graph_node
from agent.runtime.graph_walk import walk_method_graph as runtime_walk_method_graph


def walk_method_graph(
    instance_id: str,
    method_target_id: str,
    *,
    relation_types: list[str] | None = None,
    max_hops: int = 1,
    limit: int = 20,
    output_root: str | Path | None = None,
) -> dict[str, Any]:
    return runtime_walk_method_graph(
        instance_id,
        method_target_id=method_target_id,
        relation_types=relation_types,
        max_hops=max_hops,
        limit=limit,
        output_root=output_root,
    )


def inspect_graph_node(
    instance_id: str,
    method_target_id: str,
    *,
    node_id: str | None = None,
    context_id: str | None = None,
    relation_types: list[str] | None = None,
    direction: str = "both",
    limit: int = 12,
    output_root: str | Path | None = None,
) -> dict[str, Any]:
    return runtime_inspect_graph_node(
        instance_id,
        method_target_id=method_target_id,
        node_id=node_id,
        context_id=context_id,
        relation_types=relation_types,
        direction=direction,
        limit=limit,
        output_root=output_root,
    )


def graph_subgoal_search(
    instance_id: str,
    method_target_id: str,
    *,
    subgoal: str = "general_neighbors",
    seed_node_ids: list[str] | None = None,
    seed_context_ids: list[str] | None = None,
    relation_types: list[str] | None = None,
    direction: str | None = None,
    max_hops: int | None = None,
    limit: int = 12,
    output_root: str | Path | None = None,
) -> dict[str, Any]:
    return runtime_graph_subgoal_search(
        instance_id,
        method_target_id=method_target_id,
        subgoal=subgoal,
        seed_node_ids=seed_node_ids,
        seed_context_ids=seed_context_ids,
        relation_types=relation_types,
        direction=direction,
        max_hops=max_hops,
        limit=limit,
        output_root=output_root,
    )

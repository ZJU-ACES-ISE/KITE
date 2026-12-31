from __future__ import annotations

from pathlib import Path
from typing import Any

from agent.runtime.working_memory import list_memory_hotspots as runtime_list_memory_hotspots
from agent.runtime.working_memory import list_memory_items as runtime_list_memory_items
from agent.runtime.working_memory import list_memory_queries as runtime_list_memory_queries
from agent.runtime.working_memory import list_memory_trails as runtime_list_memory_trails
from agent.runtime.working_memory import summarize_working_memory as runtime_summarize_working_memory


def list_memory_items(
    instance_id: str,
    *,
    purpose: str | None = None,
    role: str | None = None,
    limit: int = 20,
    output_root: str | Path | None = None,
) -> list[dict[str, Any]]:
    return runtime_list_memory_items(
        instance_id,
        purpose=purpose,
        role=role,
        limit=limit,
        output_root=output_root,
    )


def list_memory_queries(
    instance_id: str,
    *,
    purpose: str | None = None,
    limit: int = 20,
    output_root: str | Path | None = None,
) -> list[dict[str, Any]]:
    return runtime_list_memory_queries(
        instance_id,
        purpose=purpose,
        limit=limit,
        output_root=output_root,
    )


def list_memory_hotspots(
    instance_id: str,
    *,
    scope: str = "seed_node",
    limit: int = 20,
    output_root: str | Path | None = None,
) -> list[dict[str, Any]]:
    return runtime_list_memory_hotspots(
        instance_id,
        scope=scope,
        limit=limit,
        output_root=output_root,
    )


def list_memory_trails(
    instance_id: str,
    *,
    purpose: str | None = None,
    limit: int = 20,
    output_root: str | Path | None = None,
) -> list[dict[str, Any]]:
    return runtime_list_memory_trails(
        instance_id,
        purpose=purpose,
        limit=limit,
        output_root=output_root,
    )


def summarize_working_memory(
    instance_id: str,
    *,
    output_root: str | Path | None = None,
) -> dict[str, Any]:
    return runtime_summarize_working_memory(instance_id, output_root=output_root)

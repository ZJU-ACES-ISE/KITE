from __future__ import annotations

import sys
from pathlib import Path
from typing import Any


CODE_ROOT = Path(__file__).resolve().parents[2]
SUPPORT_ROOT = CODE_ROOT / "support"
if str(SUPPORT_ROOT) not in sys.path:
    sys.path.insert(0, str(SUPPORT_ROOT))

from support.defects4j_context import DEFAULT_OUTPUT_ROOT, load_runtime_working_memory  # type: ignore


def resolve_output_root(output_root: str | Path | None = None) -> Path:
    if output_root is None:
        return Path(DEFAULT_OUTPUT_ROOT)
    return Path(output_root)


def load_working_memory(instance_id: str, output_root: str | Path | None = None) -> dict[str, Any]:
    return load_runtime_working_memory(instance_id, resolve_output_root(output_root))


def _navigation_state(memory: dict[str, Any]) -> dict[str, Any]:
    return dict(memory.get("navigation_state") or {})


def list_memory_items(
    instance_id: str,
    *,
    purpose: str | None = None,
    role: str | None = None,
    limit: int = 20,
    output_root: str | Path | None = None,
) -> list[dict[str, Any]]:
    memory = load_working_memory(instance_id, output_root=output_root)
    items = []
    expected_purpose = str(purpose or "").strip()
    expected_role = str(role or "").strip()
    for item in memory.get("items") or []:
        if expected_purpose and expected_purpose not in set(item.get("purposes") or []):
            continue
        if expected_role and str(item.get("role") or "") != expected_role:
            continue
        items.append(dict(item))
    items.sort(
        key=lambda item: (
            int(item.get("hit_count") or 0),
            str(item.get("last_used_at") or ""),
            str(item.get("file_path") or ""),
            int(item.get("start_line") or 0),
        ),
        reverse=True,
    )
    return items[: max(int(limit), 0)]


def list_memory_queries(
    instance_id: str,
    *,
    purpose: str | None = None,
    limit: int = 20,
    output_root: str | Path | None = None,
) -> list[dict[str, Any]]:
    memory = load_working_memory(instance_id, output_root=output_root)
    queries = []
    expected_purpose = str(purpose or "").strip()
    for item in memory.get("queries") or []:
        if expected_purpose and str(item.get("purpose") or "") != expected_purpose:
            continue
        queries.append(dict(item))
    queries.sort(key=lambda item: str(item.get("last_used_at") or ""), reverse=True)
    return queries[: max(int(limit), 0)]


def list_memory_hotspots(
    instance_id: str,
    *,
    scope: str = "seed_node",
    limit: int = 20,
    output_root: str | Path | None = None,
) -> list[dict[str, Any]]:
    memory = load_working_memory(instance_id, output_root=output_root)
    navigation_state = _navigation_state(memory)
    normalized_scope = str(scope or "seed_node").strip().lower()
    mapping = {
        "seed_node": list(navigation_state.get("reusable_seed_nodes") or []),
        "symbol": list(navigation_state.get("reusable_seed_nodes") or []),
        "file": list(navigation_state.get("file_hotspots") or []),
        "class": list(navigation_state.get("class_hotspots") or []),
        "role": list(navigation_state.get("role_hotspots") or []),
        "gap": list(navigation_state.get("gap_patterns") or []),
        "coaccess": list(navigation_state.get("coaccess_pairs") or []),
        "requirement": list(navigation_state.get("requirement_patterns") or []),
    }
    return [dict(item) for item in mapping.get(normalized_scope, [])[: max(int(limit), 0)]]


def list_memory_trails(
    instance_id: str,
    *,
    purpose: str | None = None,
    limit: int = 20,
    output_root: str | Path | None = None,
) -> list[dict[str, Any]]:
    memory = load_working_memory(instance_id, output_root=output_root)
    navigation_state = _navigation_state(memory)
    trails = []
    expected_purpose = str(purpose or "").strip()
    for item in navigation_state.get("query_trails") or []:
        if expected_purpose and str(item.get("purpose") or "") != expected_purpose:
            continue
        trails.append(dict(item))
    trails.sort(key=lambda item: str(item.get("last_used_at") or ""), reverse=True)
    return trails[: max(int(limit), 0)]


def summarize_working_memory(instance_id: str, output_root: str | Path | None = None) -> dict[str, Any]:
    memory = load_working_memory(instance_id, output_root=output_root)
    navigation_state = _navigation_state(memory)
    return {
        "instance_id": instance_id,
        "summary": dict(memory.get("summary") or {}),
        "items": len(memory.get("items") or []),
        "queries": len(memory.get("queries") or []),
        "navigation_state_summary": {
            "seed_nodes": len(navigation_state.get("reusable_seed_nodes") or []),
            "gap_patterns": len(navigation_state.get("gap_patterns") or []),
            "recent_trails": len(navigation_state.get("query_trails") or []),
            "top_seed_nodes": [dict(item) for item in (navigation_state.get("reusable_seed_nodes") or [])[:5]],
            "top_file_hotspots": [dict(item) for item in (navigation_state.get("file_hotspots") or [])[:5]],
            "top_gap_patterns": [dict(item) for item in (navigation_state.get("gap_patterns") or [])[:5]],
        },
    }

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from agent.runtime.fixed_view_loader import get_method_target, load_runtime_view, resolve_output_root
from agent.target_context import build_target_handle as build_shared_target_handle

from .types import ContextItem, RecallSessionState, TargetHandle, compact_ws


def instance_slug(instance_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(instance_id or "")).strip("_") or "instance"


def safe_fs_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value or "")).strip("_") or "item"


def injector_method_dir(
    target_handle: TargetHandle,
    *,
    output_root: str | Path | None = None,
) -> Path:
    root = resolve_output_root(output_root)
    return root / instance_slug(target_handle.instance_id) / "injector" / safe_fs_name(target_handle.method_target_id)


def recall_artifact_dir(
    target_handle: TargetHandle,
    *,
    output_root: str | Path | None = None,
) -> Path:
    path = injector_method_dir(target_handle, output_root=output_root) / "recall"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _match_target_context_unit(runtime_view: dict[str, Any], method_target: dict[str, Any]) -> dict[str, Any] | None:
    runtime_repo_context_index = runtime_view.get("runtime_repo_context_index") or {}
    target_symbol_id = str(method_target.get("symbol_id") or "")
    target_signature = compact_ws(str(method_target.get("method_signature") or ""))
    target_file_path = str(method_target.get("file_path") or "")
    target_class_name = str(method_target.get("class_name") or "")
    for unit in runtime_repo_context_index.get("context_units") or []:
        if str(unit.get("role") or "") != "target_method":
            continue
        if target_symbol_id and str(unit.get("symbol_id") or "") == target_symbol_id:
            return dict(unit)
        if (
            str(unit.get("file_path") or "") == target_file_path
            and str(unit.get("class_name") or "") == target_class_name
            and compact_ws(str(unit.get("method_signature") or "")) == target_signature
        ):
            return dict(unit)
    return None


def build_target_handle(
    instance_id: str,
    method_target_id: str,
    *,
    output_root: str | Path | None = None,
) -> TargetHandle:
    return build_shared_target_handle(
        instance_id,
        method_target_id,
        output_root=output_root,
    )


def available_context_counts(
    target_handle: TargetHandle,
    *,
    output_root: str | Path | None = None,
) -> dict[str, int]:
    runtime_view = load_runtime_view(target_handle.instance_id, output_root=output_root)
    runtime_repo_context_index = runtime_view.get("runtime_repo_context_index") or {}
    counts = {
        "same_class": 0,
        "relevant_test": 0,
        "readme_text": 0,
    }
    for unit in runtime_repo_context_index.get("context_units") or []:
        role = str(unit.get("role") or "")
        if (
            role == "sibling_method"
            and str(unit.get("file_path") or "") == target_handle.file_path
            and str(unit.get("class_name") or "") == target_handle.class_name
            and compact_ws(str(unit.get("method_signature") or "")) != target_handle.method_signature
        ):
            counts["same_class"] += 1
        elif role == "relevant_test":
            counts["relevant_test"] += 1
        elif role == "readme_text":
            counts["readme_text"] += 1
    counts["related_tests"] = counts["relevant_test"]
    return counts


def initialize_recall_session(
    target_handle: TargetHandle,
    *,
    max_recall_rounds: int = 3,
    output_root: str | Path | None = None,
) -> RecallSessionState:
    return RecallSessionState(
        schema_version="bugforge.injector.recall_session.v1",
        phase="phase1_iterative_recall",
        target_handle=target_handle,
        available_context_counts=available_context_counts(target_handle, output_root=output_root),
        accumulated_context=[],
        recall_rounds=[],
        max_recall_rounds=max(int(max_recall_rounds), 0),
        stagnation_rounds=0,
        last_round_new_units=0,
        stop_reason="",
        notes=[],
    )


def merge_context_units(
    session: RecallSessionState,
    units: list[dict[str, Any]],
    *,
    source_tool: str,
    retrieval_round: int,
) -> list[ContextItem]:
    existing = {item.identity() for item in session.accumulated_context}
    added: list[ContextItem] = []
    for unit in units:
        context_item = ContextItem.from_runtime_unit(
            unit,
            source_tool=source_tool,
            retrieval_round=retrieval_round,
        )
        if not context_item.role:
            continue
        if (
            context_item.role == "target_method"
            and context_item.file_path == session.target_handle.file_path
            and context_item.class_name == session.target_handle.class_name
            and compact_ws(context_item.method_signature) == session.target_handle.method_signature
        ):
            continue
        identity = context_item.identity()
        if identity in existing:
            continue
        existing.add(identity)
        added.append(context_item)
        session.accumulated_context.append(context_item)
    session.accumulated_context.sort(
        key=lambda item: (
            item.file_path,
            item.start_line,
            item.role,
            item.context_id,
        )
    )
    return added


def grouped_context_snapshot(session: RecallSessionState) -> list[dict[str, Any]]:
    grouped: dict[str, list[ContextItem]] = {}
    for item in session.accumulated_context:
        key = item.file_path or "<text>"
        grouped.setdefault(key, []).append(item)
    result: list[dict[str, Any]] = []
    for file_path, items in grouped.items():
        items.sort(key=lambda item: (item.start_line, item.role, item.context_id))
        result.append(
            {
                "file_path": file_path,
                "units": [item.to_dict() for item in items],
            }
        )
    result.sort(key=lambda item: str(item.get("file_path") or ""))
    return result


def accumulated_context_summary(
    session: RecallSessionState,
    *,
    max_items_per_role: int = 3,
    max_snippet_chars: int = 240,
) -> dict[str, Any]:
    buckets: dict[str, list[ContextItem]] = {}
    for item in session.accumulated_context:
        buckets.setdefault(item.role, []).append(item)
    summary_roles: dict[str, list[dict[str, Any]]] = {}
    for role, items in buckets.items():
        summary_roles[role] = [
            {
                "context_id": item.context_id,
                "label": item.short_label(),
                "file_path": item.file_path,
                "start_line": item.start_line,
                "end_line": item.end_line,
                "snippet_preview": item.snippet_text[: max(int(max_snippet_chars), 0)],
            }
            for item in items[: max(int(max_items_per_role), 0)]
        ]
    return {
        "counts": session.context_counts(),
        "roles": summary_roles,
    }


def text_context_seed_ids(session: RecallSessionState) -> list[str]:
    result: list[str] = []
    seen: set[str] = set()
    for item in session.accumulated_context:
        if item.role != "readme_text":
            continue
        if not item.context_id and not item.symbol_id:
            continue
        token = item.context_id or item.symbol_id
        if token in seen:
            continue
        seen.add(token)
        result.append(token)
    return result

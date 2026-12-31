from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from skill_library_v2.common import write_json

from agent.injector.structural_types import TargetSemanticProfile
from agent.injector.target_forest import TargetForestConfig, enumerate_target_forests
from agent.injector.target_semantics import build_target_semantic_profile
from agent.injector.types import TargetHandle, compact_ws
from agent.runtime.fixed_view_loader import get_method_target, load_runtime_view, resolve_output_root

from .cross_class import infer_target_cross_class_hints
from .types import TargetContextBase


def instance_slug(instance_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(instance_id or "")).strip("_") or "instance"


def safe_fs_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value or "")).strip("_") or "item"


def target_context_method_dir(
    target_handle: TargetHandle,
    *,
    output_root: str | Path | None = None,
) -> Path:
    root = resolve_output_root(output_root)
    return root / instance_slug(target_handle.instance_id) / "target_context" / safe_fs_name(target_handle.method_target_id)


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
    method_target = dict(get_method_target(instance_id, method_target_id, output_root=output_root))
    runtime_view = load_runtime_view(instance_id, output_root=output_root)
    target_context = _match_target_context_unit(runtime_view, method_target) or {}
    return TargetHandle(
        instance_id=str(instance_id or "").strip(),
        method_target_id=str(method_target_id or "").strip(),
        file_path=str(method_target.get("file_path") or "").replace("\\", "/").strip(),
        class_name=str(method_target.get("class_name") or "").strip(),
        method_signature=compact_ws(str(method_target.get("method_signature") or "")),
        method_source=str(method_target.get("method_source") or target_context.get("snippet_text") or ""),
        start_line=int(method_target.get("start_line") or 0),
        end_line=int(method_target.get("end_line") or 0),
    )


def normalize_target_handle(
    target_handle: TargetHandle | dict[str, Any],
    *,
    output_root: str | Path | None = None,
) -> TargetHandle:
    if isinstance(target_handle, TargetHandle):
        if target_handle.method_source:
            return target_handle
        return build_target_handle(
            target_handle.instance_id,
            target_handle.method_target_id,
            output_root=output_root,
        )
    payload = dict(target_handle)
    if not str(payload.get("method_source") or "").strip():
        return build_target_handle(
            str(payload.get("instance_id") or ""),
            str(payload.get("method_target_id") or ""),
            output_root=output_root,
        )
    return TargetHandle.from_payload(payload)


def summarize_target_context_base(
    target_handle: TargetHandle,
    target_forests: list[Any],
    target_semantic_profile: TargetSemanticProfile | None,
    *,
    output_root: str | Path | None = None,
) -> dict[str, Any]:
    counts_by_kind: dict[str, int] = {}
    for view in target_forests:
        counts_by_kind[str(view.view_kind or "")] = counts_by_kind.get(str(view.view_kind or ""), 0) + 1
    cross_class_hints = infer_target_cross_class_hints(target_handle, output_root=output_root)
    return {
        "file_path": target_handle.file_path,
        "class_name": target_handle.class_name,
        "method_signature": target_handle.method_signature,
        "method_line_span": {
            "start_line": int(target_handle.start_line or 0),
            "end_line": int(target_handle.end_line or 0),
            "line_count": max(int(target_handle.end_line or 0) - int(target_handle.start_line or 0) + 1, 0),
        },
        "target_view_count": len(target_forests),
        "target_view_counts_by_kind": counts_by_kind,
        "target_cross_class_hints": cross_class_hints,
        "target_cross_class_hint_count": len(cross_class_hints),
        "target_semantic_profile_status": (
            str(target_semantic_profile.normalization_status or "")
            if target_semantic_profile is not None
            else ""
        ),
    }


def build_target_context_base(
    target_handle: TargetHandle | dict[str, Any],
    *,
    output_root: str | Path | None = None,
    target_forest_config: TargetForestConfig | dict[str, Any] | None = None,
    config_path: str | Path | None = None,
    allow_llm_normalization: bool = True,
) -> TargetContextBase:
    resolved_target = normalize_target_handle(target_handle, output_root=output_root)
    resolved_config = (
        target_forest_config
        if isinstance(target_forest_config, TargetForestConfig)
        else TargetForestConfig.from_payload(target_forest_config)
    )
    target_forests = enumerate_target_forests(
        resolved_target,
        config=resolved_config,
    )
    target_semantic_profile = build_target_semantic_profile(
        resolved_target,
        target_forests,
        config_path=str(config_path) if config_path else None,
        allow_llm_normalization=allow_llm_normalization,
    )
    return TargetContextBase(
        schema_version="bugforge.target_context.base.v1",
        target_handle=resolved_target,
        target_forests=target_forests,
        target_semantic_profile=target_semantic_profile,
        summary=summarize_target_context_base(
            resolved_target,
            target_forests,
            target_semantic_profile,
            output_root=output_root,
        ),
    )


def materialize_target_context_base(
    target_context_base: TargetContextBase,
    *,
    output_root: str | Path | None = None,
) -> Path:
    target_dir = target_context_method_dir(
        target_context_base.target_handle,
        output_root=output_root,
    )
    target_dir.mkdir(parents=True, exist_ok=True)
    output_path = target_dir / "context_base.json"
    write_json(output_path, target_context_base.to_dict())
    return output_path

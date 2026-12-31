from __future__ import annotations

import sys
from pathlib import Path
from typing import Any


CODE_ROOT = Path(__file__).resolve().parents[2]
SUPPORT_ROOT = CODE_ROOT / "support"
if str(SUPPORT_ROOT) not in sys.path:
    sys.path.insert(0, str(SUPPORT_ROOT))

from support.defects4j_context import (  # type: ignore
    DEFAULT_OUTPUT_ROOT,
    load_method_target_units,
    load_runtime_instance,
    load_runtime_repo_context_index,
)


def resolve_output_root(output_root: str | Path | None = None) -> Path:
    if output_root is None:
        return Path(DEFAULT_OUTPUT_ROOT)
    return Path(output_root)


def load_runtime_view(instance_id: str, output_root: str | Path | None = None) -> dict[str, Any]:
    root = resolve_output_root(output_root)
    runtime_instance = load_runtime_instance(instance_id, root)
    method_target_units = load_method_target_units(instance_id, root)
    runtime_repo_context_index = load_runtime_repo_context_index(instance_id, root)
    return {
        "runtime_instance": runtime_instance,
        "method_target_units": method_target_units,
        "runtime_repo_context_index": runtime_repo_context_index,
    }


def list_method_targets(instance_id: str, output_root: str | Path | None = None) -> list[dict[str, Any]]:
    payload = load_method_target_units(instance_id, resolve_output_root(output_root))
    return list(payload.get("target_units") or [])


def get_method_target(
    instance_id: str,
    method_target_id: str,
    output_root: str | Path | None = None,
) -> dict[str, Any]:
    targets = list_method_targets(instance_id, output_root=output_root)
    for target in targets:
        if str(target.get("method_target_id") or "") == method_target_id:
            return target
    raise KeyError(f"Unknown method_target_id: {method_target_id}")

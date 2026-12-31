from __future__ import annotations

from pathlib import Path
from typing import Any

from agent.runtime.fixed_view_loader import get_method_target as load_method_target
from agent.runtime.fixed_view_loader import list_method_targets as load_method_targets


def list_method_targets(instance_id: str, output_root: str | Path | None = None) -> list[dict[str, Any]]:
    return load_method_targets(instance_id, output_root=output_root)


def get_method_target(
    instance_id: str,
    method_target_id: str,
    output_root: str | Path | None = None,
) -> dict[str, Any]:
    return load_method_target(instance_id, method_target_id, output_root=output_root)

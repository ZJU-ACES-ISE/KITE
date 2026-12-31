"""Deterministic execution layer for validated injector plans.

Keep imports lazy so utility submodules such as ``compile_gate`` can be used
without pulling in the full runner dependency graph.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any


_EXPORT_MAP: dict[str, tuple[str, str]] = {
    "run_injector_executor": (".runner", "run_injector_executor"),
    "render_executor_summary": (".runner", "render_executor_summary"),
}

__all__ = list(_EXPORT_MAP)


def __getattr__(name: str) -> Any:
    if name not in _EXPORT_MAP:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = _EXPORT_MAP[name]
    module = import_module(module_name, __name__)
    value = getattr(module, attr_name)
    globals()[name] = value
    return value

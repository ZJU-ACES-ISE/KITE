"""Injector runtime package.

This package is reserved for the fixed-only online injector flow.
Public entrypoints expose structural Phase 1 recall and Phase 2 skill-conditioned planning.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any


_EXPORT_MAP: dict[str, tuple[str, str]] = {
    "build_target_handle": (".context_builder", "build_target_handle"),
    "prepare_injector_context": (".context_builder", "prepare_injector_context"),
    "prepare_shared_target_context": (".context_builder", "prepare_shared_target_context"),
    "prepare_injector_phase1": (".context_builder", "prepare_injector_phase1"),
    "run_injector_phase1": (".structural_phase1", "run_injector_phase1"),
    "render_phase1_summary": (".structural_phase1", "render_phase1_summary"),
    "run_injector_phase2": (".phase2", "run_injector_phase2"),
    "run_injector_phase2_from_target": (".phase2", "run_injector_phase2_from_target"),
    "render_phase2_summary": (".phase2", "render_phase2_summary"),
    "run_injector_executor": (".executor", "run_injector_executor"),
    "render_executor_summary": (".executor", "render_executor_summary"),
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

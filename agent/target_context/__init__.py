"""Shared target-context runtime layer.

This package exposes the task-neutral fixed-only target context that can be
reused by both injector and tester.
"""

from .base_builder import (
    build_target_context_base,
    build_target_handle,
    materialize_target_context_base,
    normalize_target_handle,
    summarize_target_context_base,
    target_context_method_dir,
)
from .session_builder import (
    focused_context_items,
    build_shared_context_session,
    focused_context_items,
    load_existing_shared_context_session,
    load_shared_context_session,
    materialize_shared_context_session,
    shared_context_session_path,
)
from .types import SharedContextSession, TargetContextBase

__all__ = [
    "TargetContextBase",
    "SharedContextSession",
    "build_target_handle",
    "normalize_target_handle",
    "build_target_context_base",
    "summarize_target_context_base",
    "materialize_target_context_base",
    "build_shared_context_session",
    "load_existing_shared_context_session",
    "load_shared_context_session",
    "materialize_shared_context_session",
    "shared_context_session_path",
    "target_context_method_dir",
]

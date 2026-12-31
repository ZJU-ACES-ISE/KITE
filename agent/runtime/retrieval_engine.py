from __future__ import annotations

import sys
from pathlib import Path
from typing import Any


CODE_ROOT = Path(__file__).resolve().parents[2]
SUPPORT_ROOT = CODE_ROOT / "support"
if str(SUPPORT_ROOT) not in sys.path:
    sys.path.insert(0, str(SUPPORT_ROOT))

from support.defects4j_context import DEFAULT_OUTPUT_ROOT, run_retrieval  # type: ignore


def resolve_output_root(output_root: str | Path | None = None) -> Path:
    if output_root is None:
        return Path(DEFAULT_OUTPUT_ROOT)
    return Path(output_root)


def retrieve_context_for_method_target(
    instance_id: str,
    method_target_id: str,
    *,
    purpose: str = "injection_planning",
    essential_query: str = "",
    extra_requirements: list[str] | None = None,
    constraints: dict[str, Any] | None = None,
    budget: dict[str, Any] | None = None,
    output_root: str | Path | None = None,
    prefer_ast: bool = False,
) -> tuple[dict[str, Any], Path]:
    return run_retrieval(
        instance_id=instance_id,
        output_root=resolve_output_root(output_root),
        purpose=purpose,
        method_target_id=method_target_id,
        essential_query=essential_query,
        extra_requirements=extra_requirements or [],
        constraints=constraints or {},
        budget=budget or {"max_context_units": 12, "max_chars": 12000},
        prefer_ast=prefer_ast,
    )


def retrieve_context_for_instance(
    instance_id: str,
    *,
    purpose: str = "injection_planning",
    target_selector: dict[str, Any] | None = None,
    essential_query: str = "",
    extra_requirements: list[str] | None = None,
    constraints: dict[str, Any] | None = None,
    budget: dict[str, Any] | None = None,
    output_root: str | Path | None = None,
    prefer_ast: bool = False,
) -> tuple[dict[str, Any], Path]:
    return run_retrieval(
        instance_id=instance_id,
        output_root=resolve_output_root(output_root),
        purpose=purpose,
        target_selector=target_selector,
        essential_query=essential_query,
        extra_requirements=extra_requirements or [],
        constraints=constraints or {},
        budget=budget or {"max_context_units": 12, "max_chars": 12000},
        prefer_ast=prefer_ast,
    )

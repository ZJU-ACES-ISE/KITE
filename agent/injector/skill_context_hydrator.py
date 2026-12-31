from __future__ import annotations

from pathlib import Path
from typing import Any

from agent.target_context import (
    SharedContextSession,
    build_shared_context_session,
    build_target_context_base,
    focused_context_items,
)

from .phase2_types import SkillCandidateAggregate, SkillContextSnapshot
from .types import TargetHandle


def hydrate_skill_context(
    target_handle: TargetHandle,
    aggregate: SkillCandidateAggregate,
    *,
    output_root: str | Path | None = None,
    same_class_limit: int = 2,
    related_test_limit: int = 2,
    graph_limit: int = 4,
    graph_relation_types: list[str] | None = None,
    shared_context_session: SharedContextSession | None = None,
    config_path: str | None = None,
) -> SkillContextSnapshot:
    session = shared_context_session
    if session is None:
        session = build_shared_context_session(
            build_target_context_base(target_handle, output_root=output_root, config_path=config_path),
            output_root=output_root,
            same_class_limit=same_class_limit,
            related_test_limit=related_test_limit,
            graph_limit=graph_limit,
            graph_relation_types=graph_relation_types,
        )

    return SkillContextSnapshot(
        skill_id=aggregate.skill_id,
        target_handle=target_handle,
        primary_unit_id=aggregate.primary_unit_id,
        context_items=list(focused_context_items(session)),
        retrieval_trace=list(session.retrieval_trace),
        summary=dict(session.summary),
    )

from __future__ import annotations

from hashlib import sha1
from typing import Any

from .types import (
    NavigationHandle,
    NavigationHypothesis,
    NavigationMemory,
    NavigationQuestion,
    NavigationToolHistoryEntry,
    TargetContextBase,
)


_CATEGORY_SPECS: dict[str, dict[str, str]] = {
    "same_class": {
        "label": "same-class collaborators",
        "question": "Which same-class methods still need to be inspected to explain the target method's local state flow and collaborator behavior?",
        "question_type": "same_class_behavior",
        "hypothesis": "Same-class methods are likely the main source of additional evidence for understanding the target method's collaborator behavior.",
    },
    "cross_class": {
        "label": "cross-class collaborators",
        "question": "Which foreign-class methods or type contracts still need to be inspected to explain behavior delegated outside the target class?",
        "question_type": "cross_class_behavior",
        "hypothesis": "Cross-class collaborators may define external contracts or state transitions that materially constrain the target method.",
    },
    "related_tests": {
        "label": "related regression tests",
        "question": "Which related tests still need to be inspected to constrain the target method's observable behavior?",
        "question_type": "test_expectation",
        "hypothesis": "Related tests are likely the main constraint source for understanding the target method's expected behavior.",
    },
    "documentation": {
        "label": "repository documentation",
        "question": "Does repository documentation still need to be expanded to explain the target method's semantics or contract?",
        "question_type": "doc_semantics",
        "hypothesis": "Repository documentation may provide additional semantic constraints for the target method.",
    },
    "graph_neighbors": {
        "label": "graph-neighbor context",
        "question": "Do we still need to expand graph neighbors to close the local semantic neighborhood around the target method?",
        "question_type": "graph_navigation",
        "hypothesis": "Graph-neighbor expansion may still provide useful incremental evidence beyond the current context.",
    },
}

_ROLE_PRIORITY = {
    "sibling_method": 0.93,
    "cross_class_method": 0.9,
    "relevant_test": 0.86,
    "readme_text": 0.62,
    "target_method": 1.0,
}

_HANDLE_STATUSES = {"frontier", "explored", "exhausted", "rejected"}
_QUESTION_STATUSES = {"open", "supported", "rejected", "saturated"}


def _stable_id(prefix: str, *parts: Any) -> str:
    material = "||".join(str(part or "").strip() for part in parts if part is not None)
    digest = sha1(material.encode("utf-8")).hexdigest()[:12]
    return f"{prefix}:{digest}"


def _target_view_reason(view: Any) -> str:
    reasons = list(view.trigger_reasons or [])
    anchor_sig = str((view.build_meta or {}).get("anchor_sig") or "").strip()
    if reasons and anchor_sig:
        return f"High-salience target region triggered by {', '.join(reasons[:3])} around {anchor_sig}."
    if reasons:
        return f"High-salience target region triggered by {', '.join(reasons[:3])}."
    if anchor_sig:
        return f"High-salience target region centered on {anchor_sig}."
    return "High-salience target region that may need additional contextual explanation."


def _context_item_reason(item: dict[str, Any]) -> str:
    role = str(item.get("role") or "").strip()
    if role == "sibling_method":
        return "Collected same-class method that may explain state transitions or helper behavior."
    if role == "cross_class_method":
        return "Collected foreign-class method that may define cross-class contracts or delegated behavior used by the target method."
    if role == "relevant_test":
        return "Collected relevant regression test that may constrain edge cases around the target method."
    if role == "readme_text":
        return "Collected documentation chunk that may seed further text expansion or semantic clarification."
    return "Collected context unit that may support follow-up navigation."


def _find_handle(memory: NavigationMemory, handle_id: str) -> NavigationHandle | None:
    for handle in memory.frontier_handles:
        if handle.handle_id == handle_id:
            return handle
    return None


def _find_question(memory: NavigationMemory, question_id: str) -> NavigationQuestion | None:
    for question in memory.open_questions:
        if question.question_id == question_id:
            return question
    return None


def _find_hypothesis(memory: NavigationMemory, hypothesis_id: str) -> NavigationHypothesis | None:
    for hypothesis in memory.hypothesis_board:
        if hypothesis.hypothesis_id == hypothesis_id:
            return hypothesis
    return None


def _upsert_handle(memory: NavigationMemory, handle: NavigationHandle) -> None:
    current = _find_handle(memory, handle.handle_id)
    if current is None:
        memory.frontier_handles.append(handle)
        return
    if not current.label:
        current.label = handle.label
    current.priority = max(float(current.priority or 0.0), float(handle.priority or 0.0))
    if not current.why_it_matters:
        current.why_it_matters = handle.why_it_matters
    current.last_round_touched = max(int(current.last_round_touched or 0), int(handle.last_round_touched or 0))
    current.metadata.update(dict(handle.metadata or {}))
    for token in handle.discovered_from or []:
        if token not in current.discovered_from:
            current.discovered_from.append(token)
    for token in handle.supporting_context_ids or []:
        if token not in current.supporting_context_ids:
            current.supporting_context_ids.append(token)


def _tool_categories(tool_request: dict[str, Any], tool_result: dict[str, Any]) -> list[str]:
    tool_name = str(tool_result.get("tool_name") or tool_request.get("tool_name") or "").strip()
    categories: list[str] = []
    if tool_name == "resolve_context_need_from_memory":
        category = str((tool_result.get("resolved_kwargs") or {}).get("category") or "").strip()
        if category in _CATEGORY_SPECS:
            categories.append(category)
    elif tool_name == "expand_same_class":
        categories.append("same_class")
    elif tool_name == "expand_cross_class":
        categories.append("cross_class")
    elif tool_name == "get_related_tests":
        categories.append("related_tests")
    elif tool_name == "expand_text_context":
        categories.append("documentation")
    elif tool_name in {"walk_method_graph", "inspect_graph_node", "graph_subgoal_search"}:
        categories.append("graph_neighbors")
    elif tool_name == "retrieve_context":
        resolved = dict(tool_result.get("resolved_kwargs") or {})
        requirements = {str(item or "").strip() for item in resolved.get("extra_requirements") or []}
        if "same_class" in requirements:
            categories.append("same_class")
        if "relevant_test" in requirements:
            categories.append("related_tests")
        if "readme_text" in requirements:
            categories.append("documentation")
    deduped: list[str] = []
    seen: set[str] = set()
    for category in categories:
        if category in _CATEGORY_SPECS and category not in seen:
            seen.add(category)
            deduped.append(category)
    return deduped


def _new_roles_from_context_ids(accumulated_items: list[Any], context_ids: list[str]) -> list[str]:
    id_set = {str(item or "").strip() for item in context_ids if str(item or "").strip()}
    roles: list[str] = []
    seen: set[str] = set()
    for item in accumulated_items:
        token = str(item.context_id or item.symbol_id or "").strip()
        if not token or token not in id_set:
            continue
        role = str(item.role or "").strip()
        if role and role not in seen:
            seen.add(role)
            roles.append(role)
    return roles


def _set_category_status(
    memory: NavigationMemory,
    *,
    category: str,
    status: str,
    note: str = "",
    confidence: float | None = None,
    evidence_for: list[str] | None = None,
    evidence_against: list[str] | None = None,
) -> None:
    spec = _CATEGORY_SPECS.get(category) or {}
    gap_handle = _find_handle(memory, f"gap:{category}")
    if gap_handle is not None and status in _HANDLE_STATUSES:
        gap_handle.status = status
        if note:
            gap_handle.metadata["status_note"] = note
    question = _find_question(memory, f"question:{category}")
    if question is not None:
        if status in _QUESTION_STATUSES:
            question.status = status
        if note:
            question.resolution_note = note
        for token in evidence_for or []:
            if token not in question.supporting_context_ids:
                question.supporting_context_ids.append(token)
        for token in evidence_against or []:
            if token not in question.contradicting_context_ids:
                question.contradicting_context_ids.append(token)
    hypothesis = _find_hypothesis(memory, f"hypothesis:{category}")
    if hypothesis is not None:
        if status in _QUESTION_STATUSES:
            hypothesis.status = status
        if confidence is not None:
            hypothesis.confidence = float(confidence)
        if note:
            hypothesis.note = note
        for token in evidence_for or []:
            if token not in hypothesis.evidence_for:
                hypothesis.evidence_for.append(token)
        for token in evidence_against or []:
            if token not in hypothesis.evidence_against:
                hypothesis.evidence_against.append(token)
        if not hypothesis.note and spec.get("label"):
            hypothesis.note = f"Status updated for {spec['label']}."


def summarize_navigation_memory(
    memory: NavigationMemory,
    *,
    max_handles: int = 8,
    max_questions: int = 6,
    max_hypotheses: int = 6,
    max_tool_history: int = 6,
) -> dict[str, Any]:
    frontier_counts_by_status: dict[str, int] = {}
    frontier_counts_by_type: dict[str, int] = {}
    for handle in memory.frontier_handles:
        frontier_counts_by_status[handle.status] = frontier_counts_by_status.get(handle.status, 0) + 1
        frontier_counts_by_type[handle.handle_type] = frontier_counts_by_type.get(handle.handle_type, 0) + 1

    question_counts: dict[str, int] = {}
    for item in memory.open_questions:
        question_counts[item.status] = question_counts.get(item.status, 0) + 1

    hypothesis_counts: dict[str, int] = {}
    for item in memory.hypothesis_board:
        hypothesis_counts[item.status] = hypothesis_counts.get(item.status, 0) + 1

    top_handles = sorted(
        memory.frontier_handles,
        key=lambda item: (
            0 if item.status == "frontier" else 1,
            -float(item.priority or 0.0),
            item.handle_type,
            item.handle_id,
        ),
    )[: max(int(max_handles), 0)]

    open_questions = [
        {
            "question_id": item.question_id,
            "question_type": item.question_type,
            "status": item.status,
            "question": item.question,
            "resolution_note": item.resolution_note,
        }
        for item in memory.open_questions[: max(int(max_questions), 0)]
    ]
    hypothesis_board = [
        {
            "hypothesis_id": item.hypothesis_id,
            "status": item.status,
            "confidence": float(item.confidence or 0.0),
            "statement": item.statement,
            "note": item.note,
        }
        for item in memory.hypothesis_board[: max(int(max_hypotheses), 0)]
    ]
    recent_tool_history = [
        {
            "entry_id": item.entry_id,
            "round_index": int(item.round_index or 0),
            "tool_name": item.tool_name,
            "subgoal": item.subgoal,
            "outcome": item.outcome,
            "new_units": int(item.new_units or 0),
            "new_roles": list(item.new_roles or []),
            "note": item.note,
        }
        for item in memory.tool_history[: max(int(max_tool_history), 0)]
    ]
    return {
        "frontier_counts_by_status": frontier_counts_by_status,
        "frontier_counts_by_type": frontier_counts_by_type,
        "question_counts_by_status": question_counts,
        "hypothesis_counts_by_status": hypothesis_counts,
        "top_frontier_handles": [
            {
                "handle_id": item.handle_id,
                "handle_type": item.handle_type,
                "label": item.label,
                "status": item.status,
                "priority": float(item.priority or 0.0),
                "why_it_matters": item.why_it_matters,
                "last_round_touched": int(item.last_round_touched or 0),
            }
            for item in top_handles
        ],
        "open_questions": open_questions,
        "hypothesis_board": hypothesis_board,
        "recent_tool_history": recent_tool_history,
    }


def build_initial_navigation_memory(
    target_context_base: TargetContextBase,
    available_context_counts: dict[str, int],
) -> NavigationMemory:
    target_handle = target_context_base.target_handle
    memory = NavigationMemory(
        schema_version="bugforge.target_context.navigation_memory.v1",
        target_handle=target_handle,
        frontier_handles=[],
        open_questions=[],
        hypothesis_board=[],
        tool_history=[],
        notes=[],
        summary={},
    )

    for category, spec in _CATEGORY_SPECS.items():
        if category != "graph_neighbors" and int(available_context_counts.get(category) or 0) <= 0:
            continue
        memory.frontier_handles.append(
            NavigationHandle(
                handle_id=f"gap:{category}",
                handle_type="context_gap",
                label=spec.get("label") or category,
                status="frontier",
                priority=0.99 if category in {"same_class", "related_tests"} else 0.72,
                why_it_matters=f"Unresolved retrieval gap around {spec.get('label') or category}.",
                metadata={
                    "category": category,
                    "available_count": int(available_context_counts.get(category) or 0),
                },
            )
        )
        memory.open_questions.append(
            NavigationQuestion(
                question_id=f"question:{category}",
                question=spec.get("question") or "",
                question_type=spec.get("question_type") or "navigation",
                status="open",
                supporting_handle_ids=[f"gap:{category}"],
            )
        )
        memory.hypothesis_board.append(
            NavigationHypothesis(
                hypothesis_id=f"hypothesis:{category}",
                statement=spec.get("hypothesis") or "",
                status="open",
                confidence=0.55 if category in {"same_class", "related_tests"} else 0.35,
                note="Seeded from available fixed-only context counts.",
            )
        )

    sorted_views = sorted(
        list(target_context_base.target_forests),
        key=lambda item: (-float(item.salience_score or 0.0), item.view_kind, item.view_id),
    )
    for view in sorted_views[:6]:
        memory.frontier_handles.append(
            NavigationHandle(
                handle_id=f"view:{view.view_id}",
                handle_type="target_view",
                label=str((view.build_meta or {}).get("anchor_sig") or view.source_summary or view.view_id),
                status="frontier",
                priority=min(max(float(view.salience_score or 0.0) / 3.0, 0.25), 0.95),
                why_it_matters=_target_view_reason(view),
                metadata={
                    "view_id": view.view_id,
                    "view_kind": view.view_kind,
                    "statement_line": int((view.build_meta or {}).get("statement_line") or 0),
                    "anchor_sig": str((view.build_meta or {}).get("anchor_sig") or ""),
                    "trigger_reasons": list(view.trigger_reasons or []),
                },
            )
        )

    for hint in list((target_context_base.summary or {}).get("target_cross_class_hints") or [])[:4]:
        memory.frontier_handles.append(
            NavigationHandle(
                handle_id=f"cross_class_hint:{_stable_id('cross_class_hint', hint.get('class_name'), hint.get('receiver_name'))}",
                handle_type="cross_class_hint",
                label=str(hint.get("class_name") or hint.get("simple_class_name") or "cross_class_hint"),
                status="frontier",
                priority=0.84,
                why_it_matters=str(hint.get("why_it_matters") or "Cross-class receiver hint from the target method."),
                metadata=dict(hint),
            )
        )

    if list((target_context_base.summary or {}).get("target_cross_class_hints") or []):
        if _find_handle(memory, "gap:cross_class") is None:
            memory.frontier_handles.append(
                NavigationHandle(
                    handle_id="gap:cross_class",
                    handle_type="context_gap",
                    label=_CATEGORY_SPECS["cross_class"]["label"],
                    status="frontier",
                    priority=0.9,
                    why_it_matters="Unresolved retrieval gap around foreign-class collaborators used by the target method.",
                    metadata={
                        "category": "cross_class",
                        "available_count": int((target_context_base.summary or {}).get("target_cross_class_hint_count") or 0),
                    },
                )
            )
        if _find_question(memory, "question:cross_class") is None:
            memory.open_questions.append(
                NavigationQuestion(
                    question_id="question:cross_class",
                    question=_CATEGORY_SPECS["cross_class"]["question"],
                    question_type=_CATEGORY_SPECS["cross_class"]["question_type"],
                    status="open",
                    supporting_handle_ids=["gap:cross_class"],
                )
            )
        if _find_hypothesis(memory, "hypothesis:cross_class") is None:
            memory.hypothesis_board.append(
                NavigationHypothesis(
                    hypothesis_id="hypothesis:cross_class",
                    statement=_CATEGORY_SPECS["cross_class"]["hypothesis"],
                    status="open",
                    confidence=0.45,
                    note="Seeded from inferred fixed-version cross-class receiver hints.",
                )
            )

    memory.summary = summarize_navigation_memory(memory)
    return memory


def update_navigation_memory_after_round(
    memory: NavigationMemory,
    *,
    round_index: int,
    tool_requests: list[dict[str, Any]],
    tool_results: list[dict[str, Any]],
    accumulated_items: list[Any],
    available_context_counts: dict[str, int],
    stop_reason: str = "",
    ready_to_stop: bool = False,
    note: str = "",
) -> NavigationMemory:
    context_items = list(accumulated_items or [])
    request_by_tool = {
        str(item.get("tool_name") or "").strip(): dict(item)
        for item in tool_requests or []
        if str(item.get("tool_name") or "").strip()
    }

    for tool_result in tool_results or []:
        tool_name = str(tool_result.get("tool_name") or "").strip()
        if not tool_name:
            continue

        request_payload = request_by_tool.get(tool_name, {})
        new_context_ids = [str(item or "").strip() for item in tool_result.get("new_context_ids") or [] if str(item or "").strip()]
        new_context_id_set = set(new_context_ids)
        new_roles = _new_roles_from_context_ids(context_items, new_context_ids)
        new_units = int(tool_result.get("new_units") or 0)
        skipped = bool(tool_result.get("skipped", False))

        outcome = "info_only"
        if skipped:
            outcome = "skipped"
        elif new_units > 0:
            outcome = "useful"
        elif tool_name in {"expand_same_class", "get_related_tests", "walk_method_graph", "expand_text_context", "retrieve_context"}:
            outcome = "zero_gain"

        entry = NavigationToolHistoryEntry(
            entry_id=_stable_id("tool_history", round_index, tool_name, json_ready_tool_result(tool_result)),
            round_index=round_index,
            tool_name=tool_name,
            request_fingerprint=_stable_id(
                "tool_request",
                tool_name,
                request_payload.get("kwargs"),
                request_payload.get("rationale"),
            ),
            subgoal=str(request_payload.get("rationale") or "").strip(),
            outcome=outcome,
            new_units=new_units,
            new_roles=new_roles,
            new_context_ids=new_context_ids,
            note=str(tool_result.get("reason") or ""),
        )
        memory.tool_history.insert(0, entry)

        categories = _tool_categories(request_payload, tool_result)
        for category in categories:
            gap_handle = _find_handle(memory, f"gap:{category}")
            if gap_handle is not None:
                gap_handle.last_round_touched = round_index
                gap_handle.metadata["attempt_count"] = int(gap_handle.metadata.get("attempt_count") or 0) + 1
                if new_units > 0:
                    gap_handle.status = "explored"
                elif outcome in {"zero_gain", "skipped"} and gap_handle.status == "frontier":
                    gap_handle.status = "explored"
            if new_units > 0:
                _set_category_status(
                    memory,
                    category=category,
                    status="open",
                    note=f"Round {round_index} collected additional {category} evidence; keep the question open until convergence.",
                    confidence=0.68,
                    evidence_for=new_context_ids,
                )

        for item in context_items:
            token = str(item.context_id or item.symbol_id or "").strip()
            if token not in new_context_id_set:
                continue
            handle = NavigationHandle(
                handle_id=f"context:{token}",
                handle_type="context_unit",
                label=item.short_label(),
                status="frontier",
                priority=float(_ROLE_PRIORITY.get(str(item.role or "").strip(), 0.55)),
                discovered_round=round_index,
                discovered_from=[tool_name],
                supporting_context_ids=[token],
                last_round_touched=round_index,
                why_it_matters=_context_item_reason(
                    {
                        "role": item.role,
                        "context_id": item.context_id,
                    }
                ),
                metadata={
                    "role": item.role,
                    "file_path": item.file_path,
                    "class_name": item.class_name,
                    "method_signature": item.method_signature,
                    "start_line": item.start_line,
                    "end_line": item.end_line,
                },
            )
            _upsert_handle(memory, handle)

    collected_counts = {
        "same_class": 0,
        "cross_class": 0,
        "related_tests": 0,
        "documentation": 0,
    }
    for item in context_items:
        role = str(item.role or "").strip()
        if role == "sibling_method":
            collected_counts["same_class"] += 1
        elif role == "cross_class_method":
            collected_counts["cross_class"] += 1
        elif role == "relevant_test":
            collected_counts["related_tests"] += 1
        elif role == "readme_text":
            collected_counts["documentation"] += 1

    if ready_to_stop:
        graph_tool_history = [
            entry
            for entry in memory.tool_history
            if str(entry.tool_name or "").strip() in {"walk_method_graph", "inspect_graph_node", "graph_subgoal_search"}
        ]
        graph_useful = any(int(entry.new_units or 0) > 0 for entry in graph_tool_history)
        graph_attempted = bool(graph_tool_history)
        for category in ("same_class", "cross_class", "related_tests", "documentation"):
            available = int(available_context_counts.get(category) or 0)
            collected = int(collected_counts.get(category) or 0)
            if collected > 0:
                _set_category_status(
                    memory,
                    category=category,
                    status="supported",
                    note=f"Planner converged after collecting {category} evidence.",
                    confidence=0.9,
                )
            elif available > 0:
                _set_category_status(
                    memory,
                    category=category,
                    status="rejected",
                    note="Planner converged without requiring more evidence from this category.",
                    confidence=0.25,
                )
        if graph_useful:
            _set_category_status(
                memory,
                category="graph_neighbors",
                status="supported",
                note="Graph follow-up returned additional navigational evidence before convergence.",
                confidence=0.82,
            )
        elif graph_attempted:
            _set_category_status(
                memory,
                category="graph_neighbors",
                status="saturated" if stop_reason in {"max_recall_rounds_reached", "stagnated"} else "supported",
                note="Graph follow-up was attempted and the planner converged without requiring more graph expansion.",
                confidence=0.55,
            )
        else:
            _set_category_status(
                memory,
                category="graph_neighbors",
                status="saturated" if stop_reason in {"max_recall_rounds_reached", "stagnated"} else "rejected",
                note="Planner stop condition indicates no further graph expansion is currently necessary.",
                confidence=0.3,
            )
    elif stop_reason in {"stagnated", "max_recall_rounds_reached"}:
        for category in _CATEGORY_SPECS:
            hypothesis = _find_hypothesis(memory, f"hypothesis:{category}")
            if hypothesis is not None and hypothesis.status == "open":
                hypothesis.status = "saturated"
                hypothesis.note = f"Stopped with {stop_reason} before fully resolving this navigation hypothesis."
            question = _find_question(memory, f"question:{category}")
            if question is not None and question.status == "open":
                question.status = "saturated"
                question.resolution_note = f"Stopped with {stop_reason} before fully resolving this question."
            handle = _find_handle(memory, f"gap:{category}")
            if handle is not None and handle.status == "frontier":
                handle.status = "exhausted"
                handle.metadata["status_note"] = f"Stopped with {stop_reason}."

    if note:
        memory.notes.append(note)
    memory.tool_history = memory.tool_history[:24]
    memory.summary = summarize_navigation_memory(memory)
    return memory


def json_ready_tool_result(tool_result: dict[str, Any]) -> str:
    compact = {
        "tool_name": str(tool_result.get("tool_name") or ""),
        "selected_units": int(tool_result.get("selected_units") or 0),
        "new_units": int(tool_result.get("new_units") or 0),
        "resolved_kwargs": dict(tool_result.get("resolved_kwargs") or {}),
    }
    return str(compact)

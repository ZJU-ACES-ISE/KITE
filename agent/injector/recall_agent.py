from __future__ import annotations

import re
from typing import Any

from agent.runtime.policy import get_context_profile

from .types import RecallDecision, RecallSessionState, compact_ws, unique_list


def _method_signals(method_source: str, method_signature: str) -> set[str]:
    text = f"{method_signature}\n{method_source}".lower()
    signals: set[str] = set()
    if "if (" in text or " if " in text or "switch" in text:
        signals.add("branching")
    if "for (" in text or "while (" in text or "iterator" in text:
        signals.add("looping")
    if "catch (" in text or "throw " in text or "exception" in text:
        signals.add("exception")
    if "null" in text:
        signals.add("null_handling")
    if re.search(r"\btrue\b|\bfalse\b", text):
        signals.add("boolean_logic")
    if any(token in text for token in ("token", "parse", "option", "arg", "string", "char", "substring")):
        signals.add("string_or_parsing")
    if any(token in text for token in ("add(", "remove(", "clear(", "put(", "get(", "list", "map", "set")):
        signals.add("collection_state")
    if "return " in text:
        signals.add("return_contract")
    return signals


def _coverage_snapshot(session: RecallSessionState) -> dict[str, Any]:
    counts = session.context_counts()
    available = dict(session.available_context_counts or {})
    slots = {
        "target_method": {
            "available_count": 1,
            "collected_count": 1,
            "satisfied": True,
            "status": "provided_by_target_handle",
        },
        "same_class": {
            "available_count": int(available.get("same_class") or 0),
            "collected_count": int(counts.get("same_class") or 0),
        },
        "related_tests": {
            "available_count": int(available.get("related_tests") or 0),
            "collected_count": int(counts.get("related_tests") or 0),
        },
        "readme_text": {
            "available_count": int(available.get("readme_text") or 0),
            "collected_count": int(counts.get("readme_text") or 0),
        },
    }
    for key in ("same_class", "related_tests", "readme_text"):
        slot = slots[key]
        slot["satisfied"] = slot["available_count"] <= 0 or slot["collected_count"] > 0
        slot["status"] = "covered" if slot["satisfied"] else "missing"
    return {
        "available_counts": available,
        "collected_counts": counts,
        "slots": slots,
    }


def _needs_documentation(session: RecallSessionState, signals: set[str], round_index: int) -> bool:
    available_docs = int((session.available_context_counts or {}).get("readme_text") or 0)
    collected_docs = int(session.context_counts().get("readme_text") or 0)
    if available_docs <= 0 or collected_docs > 0:
        return False
    if "string_or_parsing" in signals:
        return True
    return round_index >= 2 and int(session.context_counts().get("total") or 0) <= 2


def _is_ready_for_hypothesis(session: RecallSessionState, coverage: dict[str, Any]) -> bool:
    slots = coverage.get("slots") or {}
    same_class_ready = bool((slots.get("same_class") or {}).get("satisfied"))
    tests_ready = bool((slots.get("related_tests") or {}).get("satisfied"))
    total_context = int((coverage.get("collected_counts") or {}).get("total") or 0)
    if total_context <= 0:
        return same_class_ready and tests_ready
    return same_class_ready and tests_ready


def plan_recall_decision(session: RecallSessionState) -> RecallDecision:
    round_index = len(session.recall_rounds) + 1
    profile = get_context_profile("injector")
    iterative_defaults = dict(profile.get("iterative_defaults") or {})
    max_rounds = max(int(session.max_recall_rounds or iterative_defaults.get("max_refined_query_loop") or 3), 0)
    signals = _method_signals(session.target_handle.method_source, session.target_handle.method_signature)
    coverage = _coverage_snapshot(session)
    counts = coverage.get("collected_counts") or {}
    slots = coverage.get("slots") or {}

    if round_index > max_rounds:
        return RecallDecision(
            round_index=round_index,
            needs_more_context=False,
            ready_for_hypothesis=True,
            reasoning="Recall reached the configured max_recall_rounds. Force convergence and enter hypothesis generation.",
            requested_context_types=[],
            tool_requests=[],
            coverage=coverage,
            stop_reason="max_recall_rounds_reached",
        )

    if session.stagnation_rounds > 0 and int(counts.get("total") or 0) > 0:
        return RecallDecision(
            round_index=round_index,
            needs_more_context=False,
            ready_for_hypothesis=True,
            reasoning="The previous round did not add new fixed-only context. Stop recall and converge with the current accumulated context.",
            requested_context_types=[],
            tool_requests=[],
            coverage=coverage,
            stop_reason="stagnated",
        )

    requested_context_types: list[str] = []
    extra_requirements: list[str] = []
    tool_requests: list[dict[str, Any]] = []

    if not bool((slots.get("same_class") or {}).get("satisfied")):
        requested_context_types.append("same_class")
        extra_requirements.append("same_class")
    if not bool((slots.get("related_tests") or {}).get("satisfied")):
        requested_context_types.append("related_tests")
        extra_requirements.extend(["relevant_test"])
    if _needs_documentation(session, signals, round_index):
        requested_context_types.append("documentation")
        extra_requirements.append("readme_text")

    if not requested_context_types and _is_ready_for_hypothesis(session, coverage):
        return RecallDecision(
            round_index=round_index,
            needs_more_context=False,
            ready_for_hypothesis=True,
            reasoning="Current accumulated context already covers the actionable same-class and test context required for hypothesis generation.",
            requested_context_types=[],
            tool_requests=[],
            coverage=coverage,
            stop_reason="agent_ready",
        )

    if not requested_context_types:
        requested_context_types.append("graph_neighbors")

    essential_parts = []
    if "same_class" in requested_context_types:
        essential_parts.append("same-class helper methods")
    if "related_tests" in requested_context_types:
        essential_parts.append("related regression tests")
    if "documentation" in requested_context_types:
        essential_parts.append("repository documentation")
    if "graph_neighbors" in requested_context_types:
        essential_parts.append("graph-neighbor context")

    essential_query = (
        f"Retrieve additional fixed-only context for {session.target_handle.method_signature} "
        f"with emphasis on {', '.join(essential_parts)}."
    )
    tool_requests.append(
        {
            "tool_name": "retrieve_context",
            "kwargs": {
                "instance_id": session.target_handle.instance_id,
                "method_target_id": session.target_handle.method_target_id,
                "purpose": str(profile.get("purpose") or "injection_planning"),
                "essential_query": essential_query,
                "extra_requirements": unique_list(extra_requirements),
                "constraints": dict(profile.get("constraints") or {}),
                "budget": dict(profile.get("budget") or {}),
            },
        }
    )

    if "same_class" in requested_context_types:
        tool_requests.append(
            {
                "tool_name": "expand_same_class",
                "kwargs": {
                    "instance_id": session.target_handle.instance_id,
                    "method_target_id": session.target_handle.method_target_id,
                    "limit": int(iterative_defaults.get("same_class_limit") or 8),
                },
            }
        )
    if "related_tests" in requested_context_types:
        tool_requests.append(
            {
                "tool_name": "get_related_tests",
                "kwargs": {
                    "instance_id": session.target_handle.instance_id,
                    "method_target_id": session.target_handle.method_target_id,
                    "limit": int(iterative_defaults.get("test_limit") or 10),
                },
            }
        )
    if "documentation" in requested_context_types or "graph_neighbors" in requested_context_types:
        tool_requests.append(
            {
                "tool_name": "walk_method_graph",
                "kwargs": {
                    "instance_id": session.target_handle.instance_id,
                    "method_target_id": session.target_handle.method_target_id,
                    "relation_types": [
                        "CONTAINS",
                        "DECLARES",
                        "HAS_TEXT",
                        "NEXT_CHUNK",
                        "SAME_CLASS",
                        "TESTS",
                        "TESTED_BY",
                    ],
                    "max_hops": int(iterative_defaults.get("graph_max_hops") or 3),
                    "limit": int(iterative_defaults.get("graph_limit") or 12),
                },
            }
        )
        if "documentation" in requested_context_types and round_index >= int(iterative_defaults.get("text_context_after_round") or 2):
            tool_requests.append(
                {
                    "tool_name": "expand_text_context",
                    "kwargs": {
                        "instance_id": session.target_handle.instance_id,
                        "hops": 1,
                    },
                }
            )

    reasoning = (
        f"Round {round_index} is still missing "
        f"{', '.join(requested_context_types)} for fixed-only hypothesis building."
    )
    return RecallDecision(
        round_index=round_index,
        needs_more_context=True,
        ready_for_hypothesis=False,
        reasoning=reasoning,
        requested_context_types=unique_list(requested_context_types),
        tool_requests=tool_requests,
        coverage=coverage,
        stop_reason="",
    )

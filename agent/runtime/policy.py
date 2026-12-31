from __future__ import annotations

from copy import deepcopy
from typing import Any


RUNTIME_VIEW_POLICY: dict[str, Any] = {
    "fixed_only": True,
    "forbidden_runtime_sources": [
        "buggy_code",
        "patch_diff",
        "issue_text",
        "bug_description",
        "failure_trace_metadata",
    ],
    "minimum_execution_unit": "method",
    "retrieval_principles": [
        "memory_first",
        "method_granularity",
        "fixed_only_runtime_view",
        "structured_query_then_expand",
    ],
}


CONTEXT_QUERY_PROFILES: dict[str, dict[str, Any]] = {
    "generic": {
        "purpose": "injection_planning",
        "essential_query": "Retrieve fixed-only method-local context for the current target.",
        "extra_requirements": [
            "target_method",
        ],
        "constraints": {
            "fixed_only": True,
            "minimum_execution_unit": "method",
            "disallow_forbidden_runtime_sources": True,
        },
        "budget": {
            "max_context_units": 8,
            "max_chars": 8000,
        },
        "iterative_defaults": {
            "max_refined_query_loop": 3,
            "max_stagnation_rounds": 1,
            "text_context_after_round": 2,
            "graph_max_hops": 3,
            "same_class_limit": 8,
            "test_limit": 10,
            "text_limit": 4,
            "graph_limit": 12,
        },
    },
    "repair": {
        "purpose": "injection_planning",
        "essential_query": "Retrieve the fixed-side target method, immediate same-class logic, and the most relevant regression tests needed to support fault injection or unit-test generation for the current target.",
        "extra_requirements": [
            "target_method",
            "same_class",
            "relevant_test",
        ],
        "constraints": {
            "fixed_only": True,
            "minimum_execution_unit": "method",
            "disallow_forbidden_runtime_sources": True,
        },
        "budget": {
            "max_context_units": 10,
            "max_chars": 12000,
        },
        "iterative_defaults": {
            "max_refined_query_loop": 3,
            "max_stagnation_rounds": 1,
            "text_context_after_round": 2,
            "graph_max_hops": 3,
            "same_class_limit": 8,
            "test_limit": 10,
            "text_limit": 4,
            "graph_limit": 12,
        },
    },
    "injector": {
        "purpose": "injection_planning",
        "essential_query": "Retrieve the fixed-side target method, immediate same-class logic, and the most relevant regression tests needed to support fault injection or unit-test generation for the current target.",
        "extra_requirements": [
            "target_method",
            "same_class",
            "relevant_test",
        ],
        "constraints": {
            "fixed_only": True,
            "minimum_execution_unit": "method",
            "disallow_forbidden_runtime_sources": True,
        },
        "budget": {
            "max_context_units": 10,
            "max_chars": 12000,
        },
        "iterative_defaults": {
            "max_refined_query_loop": 3,
            "max_stagnation_rounds": 1,
            "text_context_after_round": 2,
            "graph_max_hops": 3,
            "same_class_limit": 8,
            "test_limit": 10,
            "text_limit": 4,
            "graph_limit": 12,
        },
    },
    "tester": {
        "purpose": "injection_planning",
        "essential_query": "Retrieve the fixed-side target method, immediate same-class logic, and the most relevant regression tests needed to support fault injection or unit-test generation for the current target.",
        "extra_requirements": [
            "target_method",
            "same_class",
            "relevant_test",
        ],
        "constraints": {
            "fixed_only": True,
            "minimum_execution_unit": "method",
            "disallow_forbidden_runtime_sources": True,
        },
        "budget": {
            "max_context_units": 10,
            "max_chars": 12000,
        },
        "iterative_defaults": {
            "max_refined_query_loop": 3,
            "max_stagnation_rounds": 1,
            "text_context_after_round": 2,
            "graph_max_hops": 3,
            "same_class_limit": 8,
            "test_limit": 10,
            "text_limit": 4,
            "graph_limit": 12,
        },
    },
}


def supported_context_profiles() -> list[str]:
    return sorted(CONTEXT_QUERY_PROFILES)


def get_context_profile(profile_name: str | None = None) -> dict[str, Any]:
    key = str(profile_name or "generic").strip().lower() or "generic"
    if key not in CONTEXT_QUERY_PROFILES:
        raise KeyError(f"Unsupported context profile: {profile_name}")
    payload = deepcopy(CONTEXT_QUERY_PROFILES[key])
    payload["profile_name"] = key
    payload["view_policy"] = deepcopy(RUNTIME_VIEW_POLICY)
    return payload


def runtime_policy_summary() -> dict[str, Any]:
    return {
        "view_policy": deepcopy(RUNTIME_VIEW_POLICY),
        "context_profiles": supported_context_profiles(),
    }

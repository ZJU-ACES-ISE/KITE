from __future__ import annotations

import json
import os
from copy import deepcopy
from typing import Any

from openai import OpenAI
from pydantic import BaseModel, ConfigDict

from agent.common import compact_prompt_value, load_agent_config, resolve_openai_api_key

from .prompt_compaction import compact_gate_feedback
from .types import TesterCase
from .structured_generation import extract_single_json_object, request_structured_generation


class BaselineDraft(BaseModel):
    model_config = ConfigDict(extra="forbid")
    rationale: str = ""
    test_file_path: str
    test_class_name: str
    test_source: str
    target_test_selector: str = ""
    expected_focus: str = ""
    selected_repair_guideline_id: str = ""
    selected_repair_guideline_reason: str = ""


class BaselineDraftResponse(BaseModel):
    should_accept: bool = True
    rationale: str = ""
    candidates: list[BaselineDraft] = []
    candidate: BaselineDraft | None = None


class SingleBaselineDraftResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")
    should_accept: bool
    rationale: str
    candidate: BaselineDraft | None

class BatchBaselineDraftResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")
    should_accept: bool
    rationale: str
    candidates: list[BaselineDraft]


class DirectLlmDraft(BaseModel):
    model_config = ConfigDict(extra="forbid")
    rationale: str = ""
    test_file_path: str
    test_class_name: str
    test_source: str
    target_test_selector: str = ""
    expected_focus: str = ""


class DirectLlmDraftResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")
    should_accept: bool = True
    rationale: str = ""
    candidate: DirectLlmDraft


DIRECT_LLM_SYSTEM_PROMPT = """You are the Direct LLM one-shot unit-test generation agent.

You receive:
- one target method from the FIXED repository
- a small amount of deterministic fixed-side repository context, when available

Your task is to generate exactly one complete Java unit-test file in a single model round.

Acceptance target:
- no compile error on the FIXED repository
- no runtime error on the FIXED repository
- no assertion failure on the FIXED repository

Rules:
- Work only from the supplied fixed-version target and fixed-side repository context.
- Do not assume access to buggy code, patch diffs, injected variants, external bug descriptions, or auxiliary semantic summaries.
- Do not request or rely on a later model repair round; this is a one-shot baseline.
- Use related tests only as examples of repository APIs, fixtures, imports, and test style.
- Use sibling methods only when they clarify how to construct inputs or observe the target method.
- Prefer matching the repository's existing test framework and coding style.
- Exercise the target method directly or through an obvious local call path.
- Include explicit assertions grounded in behavior visible from the supplied fixed-side code and context.
- Prefer one focused test class with a small number of focused test methods.
- Return exactly one complete Java test candidate and one JSON object matching the schema.
"""


KITE_BASELINE_SYSTEM_PROMPT = """You are the KITE baseline test generation agent.

You receive:
- one fixed-version target method
- one generic LLM-generated semantic summary of that target method
- KITE's fixed-side context bundle, including cross-class code, related tests, and same-class code when available
- optionally the previous failed candidate plus compact compiler/runtime/assertion feedback

Your task is to generate or repair one or more unit test candidates for the FIXED repository only.

The baseline establishes a valid fixed-side test suite before KITE strengthens it against validated synthetic variants.

Acceptance target:
- no compile error
- no runtime error
- no assertion failure

Rules:
- Work only against the fixed repository.
- Use target_method_summary as the primary semantic guide, then ground every test in the target source and context_bundle.
- Treat context_bundle as fixed-side evidence. Its budget policy may have removed lower-priority material; do not invent omitted context.
- Do not optimize against buggy code or an injected variant in this baseline stage.
- Prefer matching the repository's existing test framework and coding style.
- Prefer adding one focused test class or one focused test method rather than broad refactors.
- Exercise the target method directly or through an obvious local call path.
- Include explicit, fixed-side-correct assertions.
- If the repository uses JUnit3/TestCase style nearby, follow that style.
- If generation_mode is "generate_full_test", return one complete Java test file with package, imports, and class.
- If generation_mode is "repair_existing_candidate", repair the previous/current candidate instead of starting over.
- In repair mode, preserve the package/class shape unless it was structurally invalid.
- In repair mode, directly address the canonical previous_feedback without reintroducing forbidden_symbols.
- Preserve already passing test methods.
- If a fixed-version assertion failed, prefer the observed fixed actual value or a less brittle invariant.
- Return exactly one JSON object matching the schema.
"""


CHATUNITEST_SYSTEM_PROMPT = """You are the ChatUniTest-style iterative unit-test generation agent.

You receive:
- one fixed-version target method
- static focal-class information: package, imports, inheritance, interfaces, fields, and method signatures
- static focal-method information: field accesses, method calls, and getter/setter calls
- same-class method context and directly related cross-class dependency context, when available
- object-construction hints derived from the target method's dependencies
- optionally the previous candidate plus compact compiler/runtime/assertion feedback

Your task is to generate or repair a complete Java unit-test file for the FIXED repository.

Rules:
- No related test examples are supplied; do not assume or invent examples from existing tests.
- Use only the target method, same-class methods, cross-class dependencies, and static structure supplied in the context bundle.
- Use dependency signatures and constructor hints to build valid drivers, and ignore unrelated class members.
- Work only against the fixed repository. Do not use PromptMut, mutation feedback, synthetic variants, or KITE strengthening guidance.
- If generation_mode is "generate_full_test", create one complete Java test file with package, imports, and class.
- If generation_mode is "repair_existing_candidate", repair the supplied candidate using the canonical previous_feedback.
- Preserve already passing test methods and make the smallest correction supported by the feedback.
- Prefer the repository's existing test framework and coding style.
- Exercise the target method directly or through an obvious local call path.
- Include explicit assertions grounded in fixed-side behavior.
- Return exactly one JSON object matching the schema.
"""


GENERIC_BASELINE_SYSTEM_PROMPT = """You are a generic fixed-side unit-test generation agent.

Generate or repair a complete Java unit-test file for the supplied fixed-version target method.
Use only the supplied fixed-side source, semantic summary, repository context, and failure feedback.
Do not assume mutation feedback, synthetic variants, buggy code, patch diffs, or external bug descriptions.
Match the repository's existing test framework and style, exercise the target method, and include explicit assertions.
Return exactly one JSON object matching the schema.
"""


MUTGEN_BASELINE_SYSTEM_PROMPT = """You are the tester baseline generation agent.

You receive one fixed-version target method, a small amount of shared context, and optionally the previous failed candidate plus compiler/runtime/assertion feedback.

Your task is to generate or repair one or more unit test candidates for the FIXED repository only.

For mutgen-style generation, treat the prompt as Promptmut(desc, src, R):
- desc = target_method_summary
- src = method_source_without_comments
- R = initial_mutation_feedback for round 1, or the latest mutation/failure feedback in repair rounds

Acceptance target for the baseline stage:
- no compile error
- no runtime error
- no assertion failure

Rules:
- Work only against the fixed repository.
- This mutgen-style baseline optimizes only for fixed-side executability and mutation-guided fault-detection potential.
- Do not optimize for whether the test might fail on a buggy version; any fixed/buggy real-bug evaluation is external and out of loop.
- Prefer matching the repository's existing test framework and coding style.
- Prefer adding one new focused test class or one focused test method rather than broad refactors.
- The test must exercise the target method directly or through an obvious local call path.
- Include explicit assertions.
- Use target_method_summary as the primary semantic guide for purpose, input format, and observable behavior.
- In mutgen-style round 1, use initial_mutation_feedback as the primary fault-detection guide. Prefer tests that exercise live or uncovered mutant locations and expose observable differences.
- In mutgen-style round 1, read promptmut_components.R.mutation_feedback_entries as the paper-like mutant-entry set. Prefer covering uncovered entries first and then killing survived entries with exact assertions.
- If the repository uses JUnit3/TestCase style nearby, follow that style.
- If generation_mode is "generate_full_test", return one complete Java test file with package, imports, and class.
- If candidate_batch_contract.enabled is true, prefer returning 1..candidate_batch_contract.max_candidates distinct candidates in the candidates array.
- If generation_mode is "repair_existing_candidate", repair the previous/current candidate instead of starting over.
- In repair mode, preserve the package/class shape unless the previous candidate was structurally invalid.
- In repair mode, directly address last_gate_feedback and do not reintroduce forbidden_symbols.
- In repair mode, treat repair_case_set.failed_cases as the explicit failed-test set F. Repair the highest-priority failing case first and preserve already passing methods.
- If a fixed-version assertion failed, prefer the observed fixed actual value or weaken brittle order-sensitive assertions.
- In repair mode, select exactly one guideline from mutgen_repair_contract.all_guidelines and repair according to that guideline only.
- selected_repair_guideline_id must match the chosen guideline when generation_mode is repair_existing_candidate.
- selected_repair_guideline_reason must briefly justify why that guideline fits the current error message.
- Return exactly one JSON object matching the schema.
"""


# Backwards-compatible export for callers that imported the old symbol. The
# unqualified default is deliberately generic; MUTGEN must be selected by its
# explicit prompt mode.
BASELINE_SYSTEM_PROMPT = GENERIC_BASELINE_SYSTEM_PROMPT


DEFAULT_BASELINE_CONTEXT_MAX_CHARS = 24000
_CONTEXT_DISCARD_ORDER = ("cross_class_code", "related_tests", "same_class_code")
_CONTEXT_METADATA_KEYS = (
    "relevance_score",
    "similarity",
    "score",
    "rank",
    "relation",
    "edge_type",
    "call_direction",
    "subgoal",
    "reason",
    "selection_reason",
)


def _extract_message_text(completion: Any) -> str:
    message = completion.choices[0].message if getattr(completion, "choices", None) else None
    content = getattr(message, "content", None) if message is not None else None
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
                continue
            if isinstance(item, dict):
                text_value = item.get("text")
                if isinstance(text_value, str):
                    parts.append(text_value)
            else:
                text_value = getattr(item, "text", None)
                if isinstance(text_value, str):
                    parts.append(text_value)
        return "\n".join(part for part in parts if part).strip()
    return ""


def _extract_json_object_text(text: str) -> str:
    return extract_single_json_object(text)


def _resolve_context_char_budget(config: dict[str, Any]) -> int:
    tester_config = dict(config.get("tester") or {})
    candidates = (
        os.environ.get("BUGFORGE_BASELINE_CONTEXT_MAX_CHARS"),
        tester_config.get("baseline_context_max_chars"),
        config.get("baseline_context_max_chars"),
        DEFAULT_BASELINE_CONTEXT_MAX_CHARS,
    )
    for value in candidates:
        try:
            parsed = int(value)
        except (TypeError, ValueError):
            continue
        if parsed > 0:
            return parsed
    return DEFAULT_BASELINE_CONTEXT_MAX_CHARS


def _context_item_payload(item: Any) -> dict[str, Any]:
    metadata = dict(getattr(item, "metadata", {}) or {})
    relevance = {
        key: metadata.get(key)
        for key in _CONTEXT_METADATA_KEYS
        if metadata.get(key) not in (None, "", [], {})
    }
    payload = {
        "context_id": str(getattr(item, "context_id", "") or ""),
        "role": str(getattr(item, "role", "") or ""),
        "file_path": str(getattr(item, "file_path", "") or ""),
        "class_name": str(getattr(item, "class_name", "") or ""),
        "method_signature": str(getattr(item, "method_signature", "") or ""),
        "start_line": int(getattr(item, "start_line", 0) or 0),
        "end_line": int(getattr(item, "end_line", 0) or 0),
        "source_tool": str(getattr(item, "source_tool", "") or ""),
        "retrieval_round": int(getattr(item, "retrieval_round", 0) or 0),
        "snippet_text": str(getattr(item, "snippet_text", "") or ""),
    }
    if relevance:
        payload["relevance"] = relevance
    return payload


def _context_item_identity(payload: dict[str, Any]) -> tuple[str, ...]:
    normalized_snippet = " ".join(str(payload.get("snippet_text") or "").split())
    return (
        str(payload.get("file_path") or ""),
        str(payload.get("class_name") or ""),
        str(payload.get("method_signature") or ""),
        normalized_snippet,
    )


def _context_line_map(payload: dict[str, Any]) -> dict[int, str] | None:
    start_line = int(payload.get("start_line") or 0)
    end_line = int(payload.get("end_line") or 0)
    if start_line <= 0 or end_line < start_line:
        return None
    lines = str(payload.get("snippet_text") or "").replace("\r\n", "\n").replace("\r", "\n").split("\n")
    if len(lines) != end_line - start_line + 1:
        return None
    return {start_line + offset: line for offset, line in enumerate(lines)}


def _same_context_region_family(left: dict[str, Any], right: dict[str, Any]) -> bool:
    if str(left.get("file_path") or "") != str(right.get("file_path") or ""):
        return False
    left_signature = " ".join(str(left.get("method_signature") or "").split())
    right_signature = " ".join(str(right.get("method_signature") or "").split())
    if left_signature or right_signature:
        return left_signature == right_signature
    return (
        str(left.get("class_name") or "") == str(right.get("class_name") or "")
        and str(left.get("role") or "") == str(right.get("role") or "")
    )


def _merge_overlapping_context_items(
    left: dict[str, Any],
    right: dict[str, Any],
) -> dict[str, Any] | None:
    if not _same_context_region_family(left, right):
        return None
    left_lines = _context_line_map(left)
    right_lines = _context_line_map(right)
    if left_lines is None or right_lines is None:
        left_start = int(left.get("start_line") or 0)
        left_end = int(left.get("end_line") or 0)
        right_start = int(right.get("start_line") or 0)
        right_end = int(right.get("end_line") or 0)
        left_text = " ".join(str(left.get("snippet_text") or "").split())
        right_text = " ".join(str(right.get("snippet_text") or "").split())
        if (
            left_start > 0
            and right_start > 0
            and left_start <= right_start
            and left_end >= right_end
            and right_text
            and right_text in left_text
        ):
            return dict(left)
        if (
            right_start > 0
            and left_start > 0
            and right_start <= left_start
            and right_end >= left_end
            and left_text
            and left_text in right_text
        ):
            return dict(right)
        return None
    shared_lines = set(left_lines).intersection(right_lines)
    if not shared_lines:
        return None
    if any(left_lines[line] != right_lines[line] for line in shared_lines):
        return None
    merged_lines = dict(left_lines)
    merged_lines.update(right_lines)
    start_line = min(merged_lines)
    end_line = max(merged_lines)
    if set(merged_lines) != set(range(start_line, end_line + 1)):
        return None
    merged = dict(left)
    merged["start_line"] = start_line
    merged["end_line"] = end_line
    merged["snippet_text"] = "\n".join(merged_lines[line] for line in range(start_line, end_line + 1))
    if len(str(right.get("context_id") or "")) > len(str(merged.get("context_id") or "")):
        merged["context_id"] = right.get("context_id")
    if not merged.get("relevance") and right.get("relevance"):
        merged["relevance"] = right.get("relevance")
    return merged


def _context_content_chars(
    content: dict[str, list[dict[str, Any]]],
    static_focus_context: dict[str, Any] | None = None,
) -> int:
    if static_focus_context is None:
        return len(json.dumps(content, ensure_ascii=False, separators=(",", ":")))
    payload: dict[str, Any] = {"content": content}
    payload["static_focus_context"] = static_focus_context
    return len(json.dumps(payload, ensure_ascii=False, separators=(",", ":")))


def _extract_chatunitest_static_profile(tester_case: TesterCase) -> dict[str, Any] | None:
    session = dict(tester_case.shared_context_session or {})
    base = dict(session.get("target_context_base") or {})
    profile = dict(dict(base.get("summary") or {}).get("chatunitest_static_profile") or {})
    if not profile:
        profile = dict(dict(session.get("summary") or {}).get("chatunitest_static_profile") or {})
    return deepcopy(profile) if profile else None


def _trim_chatunitest_static_profile(
    profile: dict[str, Any],
    content: dict[str, list[dict[str, Any]]],
    *,
    max_chars: int,
) -> tuple[dict[str, Any], dict[str, int]]:
    trimmed = deepcopy(profile)
    removed = {
        "supporting_methods": 0,
        "dependency_fields": 0,
        "dependency_constructors": 0,
        "method_signatures": 0,
        "imports": 0,
        "class_fields": 0,
        "dependency_classes": 0,
    }

    def over_budget() -> bool:
        return _context_content_chars(content, trimmed) > max_chars

    def trim_tail(values: list[Any] | None, key: str) -> None:
        if values is None:
            return
        while values and over_budget():
            values.pop()
            removed[key] += 1

    dependency_slice = dict(trimmed.get("direct_dependency_slice") or {})
    trim_tail(dependency_slice.get("supporting_methods"), "supporting_methods")

    construction = dict(trimmed.get("object_construction_hints") or {})
    dependency_structures = list(construction.get("dependency_class_structures") or [])
    for dependency in reversed(dependency_structures):
        trim_tail(dict(dependency).get("fields"), "dependency_fields")
        trim_tail(dict(dependency).get("constructors"), "dependency_constructors")

    class_structure = dict(trimmed.get("class_structure") or {})
    trim_tail(class_structure.get("method_signatures"), "method_signatures")
    trim_tail(class_structure.get("imports"), "imports")
    trim_tail(class_structure.get("fields"), "class_fields")
    trim_tail(dependency_structures, "dependency_classes")

    if "direct_dependency_slice" in trimmed:
        trimmed["direct_dependency_slice"] = dependency_slice
    if "object_construction_hints" in trimmed:
        construction["dependency_class_structures"] = dependency_structures
        trimmed["object_construction_hints"] = construction
    if "class_structure" in trimmed:
        trimmed["class_structure"] = class_structure
    return trimmed, removed


def _build_budgeted_context_bundle(
    tester_case: TesterCase,
    *,
    max_chars: int,
    include_related_tests: bool = True,
    static_focus_context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    category_sources = {
        "cross_class_code": list(tester_case.cross_class_context or []),
        "same_class_code": list(tester_case.sibling_methods or []),
    }
    if include_related_tests:
        category_sources["related_tests"] = list(tester_case.related_tests or [])
    collection_order = tuple(
        category for category in _CONTEXT_DISCARD_ORDER if category in category_sources
    )
    discard_order = (
        tuple(category for category in ("same_class_code", "cross_class_code") if category in category_sources)
        if static_focus_context is not None and not include_related_tests
        else collection_order
    )
    content: dict[str, list[dict[str, Any]]] = {
        category: [] for category in collection_order
    }
    seen: set[tuple[str, ...]] = set()
    duplicate_counts = {category: 0 for category in collection_order}
    overlap_merged_counts = {category: 0 for category in collection_order}
    original_counts = {
        category: len(items) for category, items in category_sources.items()
    }

    for category in collection_order:
        for item in category_sources[category]:
            payload = _context_item_payload(item)
            identity = _context_item_identity(payload)
            if identity in seen:
                duplicate_counts[category] += 1
                continue
            merged_overlap = False
            for existing_index, existing in enumerate(content[category]):
                merged = _merge_overlapping_context_items(existing, payload)
                if merged is None:
                    continue
                content[category][existing_index] = merged
                seen.add(_context_item_identity(merged))
                overlap_merged_counts[category] += 1
                merged_overlap = True
                break
            if merged_overlap:
                continue
            seen.add(identity)
            content[category].append(payload)

    original_chars = _context_content_chars(content, static_focus_context)
    dropped_counts = {category: 0 for category in collection_order}
    truncated_counts = {category: 0 for category in collection_order}
    truncation_marker = "\n/* ... context truncated to fit baseline budget ... */"
    effective_max_chars = max(int(max_chars), 1)

    for category in discard_order:
        while content[category] and _context_content_chars(content, static_focus_context) > effective_max_chars:
            current_chars = _context_content_chars(content, static_focus_context)
            overflow = current_chars - effective_max_chars
            item = content[category][-1]
            snippet = str(item.get("snippet_text") or "")
            minimum_useful_chars = 320
            removable_chars = max(len(snippet) - minimum_useful_chars, 0)
            if removable_chars > overflow + len(truncation_marker):
                keep_chars = max(
                    minimum_useful_chars,
                    len(snippet) - overflow - len(truncation_marker),
                )
                item["snippet_text"] = snippet[:keep_chars].rstrip() + truncation_marker
                truncated_counts[category] += 1
                continue
            content[category].pop()
            dropped_counts[category] += 1

    static_profile_removed_counts = {
        "supporting_methods": 0,
        "dependency_fields": 0,
        "dependency_constructors": 0,
        "method_signatures": 0,
        "imports": 0,
        "class_fields": 0,
        "dependency_classes": 0,
    }
    if static_focus_context is not None:
        static_focus_context, static_profile_removed_counts = _trim_chatunitest_static_profile(
            static_focus_context,
            content,
            max_chars=effective_max_chars,
        )
    retained_counts = {
        category: len(items) for category, items in content.items()
    }
    final_chars = _context_content_chars(content, static_focus_context)
    bundle = {
        "content": content,
        "budget_policy": {
            "max_context_chars": effective_max_chars,
            "measurement": "compact_json_characters_of_context_bundle",
            "discard_order": list(discard_order),
            "within_category_policy": "drop_or_truncate_tail_items_in_existing_retrieval_order",
            "deduplication": "exact_normalized_snippet_identity",
            "overlap_deduplication": "merge_consistent_overlapping_line_ranges",
            "static_profile_policy": "trim_supporting_and_lower_priority_class_details_after_context_code",
        },
        "budget_report": {
            "original_context_chars": original_chars,
            "retained_context_chars": final_chars,
            "original_item_counts": original_counts,
            "retained_item_counts": retained_counts,
            "duplicate_item_counts": duplicate_counts,
            "overlap_merged_item_counts": overlap_merged_counts,
            "dropped_item_counts": dropped_counts,
            "truncated_item_counts": truncated_counts,
            "static_profile_truncated": any(static_profile_removed_counts.values()),
            "static_profile_removed_counts": static_profile_removed_counts,
            "over_budget_after_truncation": final_chars > effective_max_chars,
        },
    }
    if static_focus_context is not None:
        bundle["static_focus_context"] = static_focus_context
    return bundle


def _baseline_model_payload(trace_payload: dict[str, Any]) -> dict[str, Any]:
    payload = deepcopy(trace_payload)
    prompt_mode = str(payload.get("prompt_mode") or "")
    if prompt_mode in {"kite_default", "chatunitest_iterative", "generic_default", "default"}:
        payload["previous_feedback"] = compact_gate_feedback(
            dict(payload.get("previous_feedback") or {}),
            stage=(
                "baseline_repair"
                if str(payload.get("generation_mode") or "").startswith("repair")
                else "baseline_generation"
            ),
        )
    context_bundle = dict(payload.get("context_bundle") or {})
    if context_bundle:
        report = dict(context_bundle.get("budget_report") or {})
        model_context_bundle = {
            "content": dict(context_bundle.get("content") or {}),
            "context_truncated": bool(
                sum(
                    int(value or 0)
                    for value in dict(report.get("dropped_item_counts") or {}).values()
                )
                or sum(
                    int(value or 0)
                    for value in dict(report.get("truncated_item_counts") or {}).values()
                )
                or report.get("static_profile_truncated")
            ),
            "context_over_budget": bool(report.get("over_budget_after_truncation")),
        }
        if "static_focus_context" in context_bundle:
            model_context_bundle["static_focus_context"] = dict(
                context_bundle.get("static_focus_context") or {}
            )
        payload["context_bundle"] = model_context_bundle
        for items in payload["context_bundle"]["content"].values():
            for item in items:
                item.pop("context_id", None)
                item.pop("source_tool", None)
                item.pop("retrieval_round", None)
                item.pop("relevance", None)
    episode_memory = dict(payload.get("episode_memory") or {})
    episode_memory.pop("current_candidate_source", None)
    episode_memory.pop("unresolved_feedback", None)
    episode_memory.pop("last_gate_feedback", None)
    payload["episode_memory"] = episode_memory
    if not prompt_mode.startswith("mutgen"):
        payload.pop("repair_case_set", None)
    return compact_prompt_value(payload)


class TesterBaselineAgent:
    def __init__(self, *, config_path: str | None = None) -> None:
        self._config_path = config_path

    def _openai_client(self) -> tuple[OpenAI, dict[str, Any], str | None]:
        config = load_agent_config(self._config_path)
        openai_config = dict(config.get("openai") or {})
        api_key, api_key_source = resolve_openai_api_key(openai_config)
        if not api_key:
            raise RuntimeError("Missing OpenAI API key. Configure openai.api_key or openai.api_key_env.")
        client = OpenAI(
            api_key=api_key,
            base_url=openai_config.get("base_url") or None,
            timeout=float(config.get("timeout_seconds") or 60),
            max_retries=0,
        )
        return client, config, api_key_source

    @staticmethod
    def _build_repair_case_set(previous_feedback: dict[str, Any] | None) -> dict[str, Any]:
        payload = dict(previous_feedback or {})
        failure_cases = list(payload.get("failure_summary") or [])
        compile_errors = list(payload.get("compile_error_summary") or [])
        return {
            "failed_cases": failure_cases[:4],
            "compile_error_summary": compile_errors[:8],
            "forbidden_symbols": list(payload.get("forbidden_symbols") or [])[:12],
            "selected_guideline": dict(payload.get("mutgen_repair_contract") or {}),
        }

    def _build_payload(
        self,
        tester_case: TesterCase,
        *,
        round_index: int,
        generation_mode: str = "generate_full_test",
        previous_candidate_source: str = "",
        previous_feedback: dict[str, Any] | None = None,
        episode_memory: dict[str, Any] | None = None,
        prompt_mode: str = "default",
        candidate_batch_size: int = 1,
        context_char_budget: int = DEFAULT_BASELINE_CONTEXT_MAX_CHARS,
    ) -> dict[str, Any]:
        target = tester_case.target_handle
        prompt_mode_normalized = str(prompt_mode or "default").strip().lower()
        is_chatunitest_mode = prompt_mode_normalized == "chatunitest_iterative"
        related_test_items = [] if is_chatunitest_mode else tester_case.related_tests
        related_tests = []
        for item in related_test_items[:3]:
            related_tests.append(
                {
                    "file_path": item.file_path,
                    "class_name": item.class_name,
                    "method_signature": item.method_signature,
                    "snippet_text": item.snippet_text[:1800],
                }
            )
        sibling_methods = []
        for item in (tester_case.sibling_methods if is_chatunitest_mode else tester_case.sibling_methods[:3]):
            sibling_methods.append(
                {
                    "file_path": item.file_path,
                    "method_signature": item.method_signature,
                    "snippet_text": item.snippet_text[:1600],
                }
            )
        if prompt_mode_normalized == "direct_llm_one_shot":
            return {
                "task": "direct_llm_test_generation",
                "round_index": int(round_index),
                "prompt_mode": prompt_mode_normalized,
                "generation_mode": "one_shot",
                "candidate_batch_contract": {
                    "enabled": False,
                    "max_candidates": 1,
                    "prefer_distinct_candidates": False,
                },
                "optimization_contract": {
                    "internal_objective": "generate_one_fixed_green_test_suite",
                    "repository_side": "fixed_only",
                    "external_real_bug_evaluation_is_out_of_loop": True,
                    "method_isolation": "direct_llm_only",
                },
                "target_method": {
                    "instance_id": target.instance_id,
                    "method_target_id": target.method_target_id,
                    "file_path": target.file_path,
                    "class_name": target.class_name,
                    "method_signature": target.method_signature,
                    "method_source": target.method_source,
                    "start_line": target.start_line,
                    "end_line": target.end_line,
                },
                "repository_context": {
                    "related_tests": related_tests,
                    "sibling_methods": sibling_methods,
                },
                "output_contract": {
                    "must_return_complete_java_test_file": True,
                    "must_return_exactly_one_candidate": True,
                    "fixed_side_acceptance": [
                        "no_compile_error",
                        "no_runtime_error",
                        "no_assertion_failure",
                    ],
                },
            }

        if prompt_mode_normalized in {"kite_default", "chatunitest_iterative", "generic_default", "default"}:
            excluded_mutgen_keys = {
                "mutgen_repair_contract",
                "initial_mutation_feedback",
                "initial_mutation_result",
                "promptmut_components",
            }

            def strip_mutgen_fields(value: Any) -> Any:
                if isinstance(value, dict):
                    return {
                        key: strip_mutgen_fields(item)
                        for key, item in value.items()
                        if key not in excluded_mutgen_keys
                    }
                if isinstance(value, list):
                    return [strip_mutgen_fields(item) for item in value]
                return value

            kite_feedback = strip_mutgen_fields(dict(previous_feedback or {}))
            kite_episode_memory = strip_mutgen_fields(dict(episode_memory or {}))
            repair_case_set = self._build_repair_case_set(kite_feedback)
            repair_case_set.pop("selected_guideline", None)
            context_bundle = _build_budgeted_context_bundle(
                tester_case,
                max_chars=context_char_budget,
                include_related_tests=not is_chatunitest_mode,
                static_focus_context=(
                    _extract_chatunitest_static_profile(tester_case)
                    if is_chatunitest_mode
                    else None
                ),
            )
            if prompt_mode_normalized == "kite_default":
                task = "kite_baseline_test_generation"
                method_isolation = "kite_only"
                internal_objective = "fixed_green_baseline_for_kite_strengthening"
                target_method_summary = tester_case.target_method_summary
                summary_source = "target_method_semantic_summarizer"
            elif prompt_mode_normalized == "chatunitest_iterative":
                task = "chatunitest_iterative_test_generation"
                method_isolation = "chatunitest_only"
                internal_objective = "iterative_fixed_green_test_generation"
                target_method_summary = ""
                summary_source = "disabled_for_chatunitest"
            else:
                task = "generic_baseline_test_generation"
                method_isolation = "generic_fixed_side_only"
                internal_objective = "generate_fixed_green_test_suite"
                target_method_summary = tester_case.target_method_summary
                summary_source = "target_method_semantic_summarizer_if_available"
            return {
                "task": task,
                "round_index": int(round_index),
                "prompt_mode": prompt_mode_normalized,
                "generation_mode": str(generation_mode or "generate_full_test"),
                "candidate_batch_contract": {
                    "enabled": int(candidate_batch_size) > 1,
                    "max_candidates": max(int(candidate_batch_size), 1),
                    "prefer_distinct_candidates": True,
                },
                "optimization_contract": {
                    "internal_objective": internal_objective,
                    "external_real_bug_evaluation_is_out_of_loop": True,
                    "must_ignore_buggy_and_injected_side_considerations": True,
                    "method_isolation": method_isolation,
                },
                "baseline_contract": {
                    "max_rounds": int((kite_episode_memory or {}).get("max_rounds") or 5),
                    "accept_condition": [
                        "no_compile_error",
                        "no_runtime_error",
                        "no_assertion_failure",
                    ],
                },
                "target_method": {
                    "instance_id": target.instance_id,
                    "method_target_id": target.method_target_id,
                    "file_path": target.file_path,
                    "class_name": target.class_name,
                    "method_signature": target.method_signature,
                    "method_source": target.method_source,
                    "target_method_summary": target_method_summary,
                    "summary_source": summary_source,
                    "start_line": target.start_line,
                    "end_line": target.end_line,
                },
                "context_bundle": context_bundle,
                "previous_candidate_source": previous_candidate_source,
                "previous_feedback": kite_feedback,
                "repair_case_set": repair_case_set,
                "episode_memory": kite_episode_memory,
            }

        promptmut_components = {
            "desc": tester_case.target_method_summary,
            "src": tester_case.target_method_source_no_comments,
            "R": dict(tester_case.initial_mutation_feedback or {}),
        }
        if (
            prompt_mode_normalized == "mutgen_paper_strict"
            and int(round_index) == 1
            and str(generation_mode or "").startswith("generate_full_test")
        ):
            return {
                "task": "tester_baseline_generation",
                "round_index": int(round_index),
                "prompt_mode": prompt_mode_normalized,
                "generation_mode": str(generation_mode or "generate_full_test"),
                "candidate_batch_contract": {
                    "enabled": int(candidate_batch_size) > 1,
                    "max_candidates": max(int(candidate_batch_size), 1),
                    "prefer_distinct_candidates": True,
                },
                "target_method": {
                    "instance_id": target.instance_id,
                    "method_target_id": target.method_target_id,
                    "file_path": target.file_path,
                    "class_name": target.class_name,
                    "method_signature": target.method_signature,
                    "promptmut_components": promptmut_components,
                },
                "minimal_output_contract": {
                    "must_return_complete_java_test_file": True,
                    "required_candidate_fields": [
                        "test_file_path",
                        "test_class_name",
                        "test_source",
                        "target_test_selector",
                    ],
                    "repository_side": "fixed_only",
                },
            }
        payload = {
            "task": "tester_baseline_generation",
            "round_index": int(round_index),
            "prompt_mode": prompt_mode_normalized,
            "generation_mode": str(generation_mode or "generate_full_test"),
            "candidate_batch_contract": {
                "enabled": int(candidate_batch_size) > 1,
                "max_candidates": max(int(candidate_batch_size), 1),
                "prefer_distinct_candidates": True,
            },
            "optimization_contract": {
                "internal_objective": "fixed_green_plus_mutation_guided_generation",
                "external_real_bug_evaluation_is_out_of_loop": True,
                "must_ignore_buggy_side_considerations": True,
            },
            "baseline_contract": {
                "max_rounds": int((episode_memory or {}).get("max_rounds") or 5),
                "accept_condition": [
                    "no_compile_error",
                    "no_runtime_error",
                    "no_assertion_failure",
                ],
            },
            "target_method": {
                "instance_id": target.instance_id,
                "method_target_id": target.method_target_id,
                "file_path": target.file_path,
                "class_name": target.class_name,
                "method_signature": target.method_signature,
                "method_source": target.method_source,
                "method_source_without_comments": tester_case.target_method_source_no_comments,
                "target_method_summary": tester_case.target_method_summary,
                "target_method_summary_meta": dict(tester_case.mutgen_summary_meta or {}),
                "promptmut_components": promptmut_components,
                "start_line": target.start_line,
                "end_line": target.end_line,
            },
            "initial_mutation_feedback": dict(tester_case.initial_mutation_feedback or {}),
            "initial_mutation_result": dict(tester_case.initial_mutation_result or {}),
            "related_tests": related_tests,
            "sibling_methods": sibling_methods,
            "previous_candidate_source": previous_candidate_source,
            "previous_feedback": dict(previous_feedback or {}),
            "repair_case_set": self._build_repair_case_set(previous_feedback),
            "mutgen_repair_contract": dict((previous_feedback or {}).get("mutgen_repair_contract") or {}),
            "episode_memory": dict(episode_memory or {}),
        }

        mechanism_summary = str(tester_case.mechanism_summary or "").strip()
        behavior_delta = tester_case.behavior_delta
        if mechanism_summary or behavior_delta:
            payload["mechanism_hint"] = {
                "summary": mechanism_summary,
                "behavior_delta": behavior_delta,
            }
        return payload

    def generate(
        self,
        tester_case: TesterCase,
        *,
        round_index: int,
        generation_mode: str = "generate_full_test",
        previous_candidate_source: str = "",
        previous_feedback: dict[str, Any] | None = None,
        episode_memory: dict[str, Any] | None = None,
        prompt_mode: str = "default",
        candidate_batch_size: int = 1,
    ) -> tuple[BaselineDraftResponse | DirectLlmDraftResponse, dict[str, Any]]:
        client, config, api_key_source = self._openai_client()
        context_char_budget = _resolve_context_char_budget(config)
        trace_payload = self._build_payload(
            tester_case,
            round_index=round_index,
            generation_mode=generation_mode,
            previous_candidate_source=previous_candidate_source,
            previous_feedback=previous_feedback,
            episode_memory=episode_memory,
            prompt_mode=prompt_mode,
            candidate_batch_size=candidate_batch_size,
            context_char_budget=context_char_budget,
        )
        payload = _baseline_model_payload(trace_payload)
        prompt_mode_normalized = str(prompt_mode or "").strip().lower()
        if prompt_mode_normalized == "direct_llm_one_shot":
            base_system_prompt = DIRECT_LLM_SYSTEM_PROMPT
            response_model = DirectLlmDraftResponse
        elif prompt_mode_normalized == "kite_default":
            base_system_prompt = KITE_BASELINE_SYSTEM_PROMPT
            response_model = BaselineDraftResponse
        elif prompt_mode_normalized == "chatunitest_iterative":
            base_system_prompt = CHATUNITEST_SYSTEM_PROMPT
            response_model = BaselineDraftResponse
        elif prompt_mode_normalized.startswith("mutgen"):
            base_system_prompt = MUTGEN_BASELINE_SYSTEM_PROMPT
            response_model = BaselineDraftResponse
        else:
            base_system_prompt = GENERIC_BASELINE_SYSTEM_PROMPT
            response_model = BaselineDraftResponse
        single_candidate = int(candidate_batch_size) <= 1
        if response_model is BaselineDraftResponse:
            response_model = SingleBaselineDraftResponse if single_candidate else BatchBaselineDraftResponse
        response, meta = request_structured_generation(
            client=client, config=config, api_key_source=api_key_source,
            response_model=response_model, system_prompt=base_system_prompt,
            payload=payload, trace_payload=trace_payload,
            failure_label="tester_baseline_agent", candidate_limit=max(int(candidate_batch_size), 1),
            extra_meta={"prompt_mode": prompt_mode_normalized,
                "context_char_budget": context_char_budget},
        )
        if isinstance(response, (SingleBaselineDraftResponse, BatchBaselineDraftResponse)):
            response = BaselineDraftResponse.model_validate(response.model_dump())
        return response, meta

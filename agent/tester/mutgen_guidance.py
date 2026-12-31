from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any

from openai import OpenAI
from pydantic import BaseModel, field_validator

from agent.common import (
    compact_json_dumps,
    compact_json_schema_suffix,
    compact_prompt_value,
    is_input_too_large_error,
    load_agent_config,
    make_input_too_large_error,
    resolve_max_retries,
    resolve_openai_api_key,
    prefer_chat_completions,
)
from skill_library_v2.common import add_token_usage, empty_token_usage, normalize_token_usage, write_json

from .types import TesterCase


TARGET_METHOD_SUMMARY_SYSTEM_PROMPT = """You are a target-method semantic summarization agent.

You receive one Java target method with comments removed.

Your job is to produce a concise natural-language summary that helps downstream unit-test generation.

The summary must emphasize:
- the method's purpose
- the expected input format or input shape
- key branch conditions or validity constraints
- the main observable outputs, side effects, or failure behavior

Do not mention missing information. Do not explain your reasoning. Return exactly one JSON object.
"""


# Legacy module-level name retained for callers outside this repository. The
# prompt itself is method-neutral and is not owned by MUTGEN.
SUMMARY_SYSTEM_PROMPT = TARGET_METHOD_SUMMARY_SYSTEM_PROMPT


class MethodSummaryResponse(BaseModel):
    summary: str
    purpose: str = ""
    input_format: str = ""
    constraints: list[str] = []
    observables: list[str] = []

    @field_validator("summary")
    @classmethod
    def nonempty_summary(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("summary must contain a nonempty method description")
        return value.strip()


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
    from agent.structured_output import extract_single_json_object
    return extract_single_json_object(text)


def _compact(text: str) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip()


def build_paper_strict_summary(
    *,
    summary: str,
    purpose: str = "",
    input_format: str = "",
) -> str:
    parts: list[str] = []
    compact_summary = _compact(summary)
    compact_purpose = _compact(purpose)
    compact_input = _compact(input_format)

    if compact_summary:
        parts.append(compact_summary.rstrip("."))
    if compact_purpose and compact_purpose.lower() != compact_summary.lower():
        parts.append(compact_purpose.rstrip("."))
    if compact_input:
        prefix = "Expected input format: "
        normalized_input = compact_input
        lowered = compact_input.lower()
        if lowered.startswith("expected input format"):
            normalized_input = compact_input.split(":", 1)[-1].strip() or compact_input
        parts.append((prefix + normalized_input).rstrip("."))

    merged: list[str] = []
    seen: set[str] = set()
    for item in parts:
        token = item.strip()
        if not token:
            continue
        key = token.lower()
        if key in seen:
            continue
        seen.add(key)
        merged.append(token)
        if len(merged) >= 3:
            break

    if not merged:
        return ""
    return " ".join(sentence if sentence.endswith(".") else sentence + "." for sentence in merged)


def strip_java_comments(source: str) -> str:
    text = str(source or "")
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.DOTALL)
    text = re.sub(r"(?m)//.*$", "", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _openai_client(config_path: str | None = None) -> tuple[OpenAI, dict[str, Any], str | None]:
    config = load_agent_config(config_path)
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


def summarize_target_method(
    tester_case: TesterCase,
    *,
    cache_dir: str | Path,
    config_path: str | None = None,
    consumer_method: str = "generic",
) -> tuple[dict[str, Any], Path]:
    cache_root = Path(cache_dir)
    cache_root.mkdir(parents=True, exist_ok=True)
    summary_path = cache_root / "target_method_summary.json"
    if summary_path.exists():
        return json.loads(summary_path.read_text(encoding="utf-8")), summary_path
    agent_meta_path = cache_root / "agent_meta.json"
    prompt_payload_path = cache_root / "prompt_payload.json"
    prompt_trace_payload_path = cache_root / "prompt_trace_payload.json"

    source_no_comments = strip_java_comments(tester_case.target_handle.method_source)
    trace_payload = {
        "task": "target_method_semantic_summarization",
        "consumer_method": str(consumer_method or "generic"),
        "instance_id": tester_case.target_handle.instance_id,
        "method_target_id": tester_case.target_handle.method_target_id,
        "class_name": tester_case.target_handle.class_name,
        "method_signature": tester_case.target_handle.method_signature,
        "source_code_without_comments": source_no_comments,
    }
    payload = compact_prompt_value(trace_payload)

    client, config, api_key_source = _openai_client(config_path)
    openai_config = dict(config.get("openai") or {})
    model = str(openai_config.get("model") or "gpt-4.1-mini")
    from agent.structured_output import (request_structured_generation,
        write_generation_artifacts)
    started = time.perf_counter()
    try:
        parsed, meta = request_structured_generation(
            client=client, config=config, api_key_source=api_key_source,
            response_model=MethodSummaryResponse, system_prompt=TARGET_METHOD_SUMMARY_SYSTEM_PROMPT,
            payload=payload, trace_payload=trace_payload,
            failure_label="target_method_summary_agent",
            extra_meta={"agent_name": "target_method_semantic_summarizer",
                "consumer_method": str(consumer_method or "generic")},
        )
    except Exception as exc:
        metadata = getattr(exc, "agent_meta", None)
        if isinstance(metadata, dict):
            write_generation_artifacts(cache_root, metadata)
            if config.get("record_full_io", True):
                write_json(cache_root / "summary_response_attempts.json", metadata.get("response_attempts", []))
        raise
    meta["duration_seconds"] = round(time.perf_counter() - started, 4)
    result = {
        "summary": _compact(parsed.summary), "purpose": _compact(parsed.purpose),
        "input_format": _compact(parsed.input_format),
        "constraints": [_compact(item) for item in parsed.constraints if _compact(item)],
        "observables": [_compact(item) for item in parsed.observables if _compact(item)],
        "paper_strict_summary": build_paper_strict_summary(summary=_compact(parsed.summary),
            purpose=_compact(parsed.purpose), input_format=_compact(parsed.input_format)),
        "source_without_comments": source_no_comments, "agent_meta": meta,
    }
    write_json(summary_path, result)
    write_generation_artifacts(cache_root, meta)
    if config.get("record_full_io", True):
        write_json(cache_root / "summary_response_attempts.json", meta.get("response_attempts", []))
    return result, summary_path


def repair_guidelines_catalog() -> list[dict[str, Any]]:
    return [
        {
            "guideline_id": "direct_invocation_errors",
            "label": "Direct invocation errors",
            "applies_to": ["assertion_failure", "compilation_error"],
            "when_to_use": "Assertion functions are called with the wrong method form, wrong arity, or wrong parameter order.",
            "repair_rule": "Repair only the assertion invocation itself. Keep the test intent and input setup unchanged unless the error message proves the invocation shape is invalid.",
        },
        {
            "guideline_id": "assert_equals_mismatches",
            "label": "assertEquals mismatches",
            "applies_to": ["assertion_failure"],
            "when_to_use": "assertEquals fails because the expected value is inconsistent with fixed-side observed behavior.",
            "repair_rule": "Adjust the oracle value or assertion target so it matches the fixed-side behavior. Do not weaken the test into a non-specific assertion unless exact equality is impossible.",
        },
        {
            "guideline_id": "assert_true_false_errors",
            "label": "assertTrue/assertFalse errors",
            "applies_to": ["assertion_failure"],
            "when_to_use": "A boolean assertion is inverted or too coarse for the observed fixed-side behavior.",
            "repair_rule": "Flip or replace the boolean assertion so that it reflects the fixed-side semantics. Prefer exact predicate repair over deleting the assertion.",
        },
        {
            "guideline_id": "ambiguous_assertion_references",
            "label": "Ambiguous assertion references",
            "applies_to": ["compilation_error"],
            "when_to_use": "Assertion overload resolution is ambiguous, especially for assertEquals with null, boxed types, or numeric literals.",
            "repair_rule": "Resolve the ambiguity by adding explicit casts, typed locals, or more precise literals. Keep the asserted semantic target unchanged.",
        },
        {
            "guideline_id": "method_name_conflicts",
            "label": "Method name conflicts",
            "applies_to": ["compilation_error"],
            "when_to_use": "The generated test class introduces a duplicate method name or collides with an existing helper/test method.",
            "repair_rule": "Rename only the conflicting generated method or helper while preserving the test logic and selector shape.",
        },
        {
            "guideline_id": "other_runtime_or_compilation_errors",
            "label": "Other runtime or compilation errors",
            "applies_to": ["compilation_error", "runtime_error"],
            "when_to_use": "The failure does not fit the above categories, including unresolved symbols, invalid setup, or runtime exceptions from bad inputs.",
            "repair_rule": "Make the smallest targeted fix required by the error message. Preserve previously passing assertions and avoid broad rewrites.",
        },
    ]


def classify_repair_guideline(feedback: dict[str, Any]) -> dict[str, Any]:
    feedback = dict(feedback or {})
    compile_categories = [str(item) for item in feedback.get("compile_failure_categories") or []]
    failure_signals = [str(item) for item in feedback.get("failure_signals") or []]
    expected_actual_pairs = list(feedback.get("expected_actual_pairs") or [])
    failing_text = str(feedback.get("failing_tests_text") or "")
    compile_text = "\n".join(
        [
            str(feedback.get("compile_stderr") or ""),
            str(feedback.get("compile_stdout") or ""),
        ]
    )
    lowered_compile = compile_text.lower()
    lowered_failure = failing_text.lower()

    failure_type = "none"
    if feedback.get("compile_status") and str(feedback.get("compile_status")) != "passed":
        failure_type = "compilation_error"
    elif feedback.get("test_status") and str(feedback.get("test_status")) != "passed":
        if any(signal in failure_signals for signal in ["assertion_failed", "comparison_failed"]):
            failure_type = "assertion_failure"
        else:
            failure_type = "runtime_error"

    guideline_id = "other_runtime_or_compilation_errors"
    reason = "fallback_other_error"

    if failure_type == "assertion_failure":
        if expected_actual_pairs:
            guideline_id = "assert_equals_mismatches"
            reason = "expected_actual_pairs_present"
        elif "asserttrue" in lowered_failure or "assertfalse" in lowered_failure:
            guideline_id = "assert_true_false_errors"
            reason = "boolean_assertion_failure_detected"
        elif "assert" in lowered_failure:
            guideline_id = "direct_invocation_errors"
            reason = "generic_assertion_failure_detected"
    elif failure_type == "compilation_error":
        if "reference to assertequals is ambiguous" in lowered_compile or "is ambiguous" in lowered_compile:
            guideline_id = "ambiguous_assertion_references"
            reason = "ambiguous_assertion_overload"
        elif "method " in lowered_compile and " is already defined in class " in lowered_compile:
            guideline_id = "method_name_conflicts"
            reason = "duplicate_method_name"
        elif "cannot find symbol" in lowered_compile and "assert" in lowered_compile:
            guideline_id = "direct_invocation_errors"
            reason = "assertion_invocation_compile_problem"
        elif "no suitable method found for assertequals" in lowered_compile:
            guideline_id = "direct_invocation_errors"
            reason = "assertEquals_signature_mismatch"
    elif failure_type == "runtime_error":
        if any(signal in failure_signals for signal in ["null_pointer_exception", "parse_exception", "unrecognized_option_exception", "missing_option_exception", "missing_argument_exception"]):
            guideline_id = "other_runtime_or_compilation_errors"
            reason = "runtime_exception_signal"

    selected = next(item for item in repair_guidelines_catalog() if item["guideline_id"] == guideline_id)
    return {
        "failure_type": failure_type,
        "selected_guideline_id": guideline_id,
        "selected_guideline_label": selected["label"],
        "selection_reason": reason,
        "guideline": selected,
        "all_guidelines": repair_guidelines_catalog(),
    }

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from openai import OpenAI
from pydantic import ConfigDict, BaseModel

from agent.common import load_agent_config, resolve_openai_api_key

from agent.target_context import focused_context_items
from agent.target_context.types import SharedContextSession

from agent.structured_output import extract_single_json_object, request_structured_generation

from .types import CoverageSegment, CoverageSnapshot, TesterCase


class CoverupDraft(BaseModel):
    model_config = ConfigDict(extra="forbid")
    rationale: str = ""
    test_file_path: str
    test_class_name: str
    test_source: str
    target_test_selector: str = ""
    expected_coverage_gain: str = ""
    needs_more_context: bool = False
    requested_symbols: list[str] = []


class CoverupDraftResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")
    should_accept: bool = True
    rationale: str = ""
    candidate: CoverupDraft | None = None


COVERUP_SYSTEM_PROMPT = """You are the CoverUp-style coverage-guided test generation agent for Java/Defects4J.

Your internal objective is only to increase coverage of the FIXED target method.
Do not optimize for buggy-side behavior here. Real-bug evaluation is external.

You are given:
- one target method
- one uncovered segment inside that target method
- the current target-method coverage snapshot
- a small focused shared-context pack
- optionally the previous candidate and fixed-side compile/test failure feedback
- optionally missing-coverage feedback explaining which target lines/branches are still uncovered

Rules:
- Work only against the fixed repository.
- Return exactly one complete Java test file.
- Preserve package/import/class structure in repair rounds.
- Use explicit assertions.
- Prefer one focused test that drives the target method through the requested uncovered segment.
- If the provided context is insufficient, set needs_more_context=true and request up to 4 symbols/methods/tests by name in requested_symbols.
- If there is compile/runtime/assertion feedback, repair that first.
- If the previous candidate compiled and passed but still did not improve coverage, keep the valid parts and change inputs/assertions so the test reaches the missing segment.
- When previous feedback lists forbidden symbols, do not reintroduce them.
- Return exactly one JSON object matching the schema.
"""


def _coverup_system_prompt(tester_case: TesterCase) -> str:
    return COVERUP_SYSTEM_PROMPT


def _json_schema_suffix(response_model: type[Any]) -> str:
    schema = response_model.model_json_schema()
    required_fields = ", ".join(schema.get("required") or [])
    return (
        "\nReturn only one JSON object and nothing else.\n"
        "The object must validate against the target schema.\n"
        f"Required fields: {required_fields or '(none)'}\n"
        f"Target JSON schema:\n{json.dumps(schema, ensure_ascii=False, indent=2)}"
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


def _focused_context_payload(session: SharedContextSession) -> list[dict[str, Any]]:
    items = focused_context_items(session)
    payload: list[dict[str, Any]] = []
    for item in items:
        payload.append(
            {
                "context_id": item.context_id,
                "role": item.role,
                "file_path": item.file_path,
                "class_name": item.class_name,
                "method_signature": item.method_signature,
                "start_line": item.start_line,
                "end_line": item.end_line,
                "snippet_text": str(item.snippet_text or "")[:2400],
            }
        )
    return payload


def _match_context_items(session: SharedContextSession, requested_symbols: list[str]) -> list[dict[str, Any]]:
    if not requested_symbols:
        return []
    requested = [str(item or "").strip() for item in requested_symbols if str(item or "").strip()]
    if not requested:
        return []
    lowered_requested = [item.lower() for item in requested]
    matched: list[dict[str, Any]] = []
    for item in focused_context_items(session):
        haystacks = [
            str(item.method_signature or ""),
            str(item.class_name or ""),
            str(item.file_path or ""),
            str(item.symbol_id or ""),
        ]
        joined = " | ".join(haystacks).lower()
        if any(token in joined for token in lowered_requested):
            matched.append(
                {
                    "context_id": item.context_id,
                    "role": item.role,
                    "file_path": item.file_path,
                    "class_name": item.class_name,
                    "method_signature": item.method_signature,
                    "start_line": item.start_line,
                    "end_line": item.end_line,
                    "snippet_text": str(item.snippet_text or "")[:2600],
                }
            )
            if len(matched) >= 6:
                break
    return matched


def _coverup_context_pack(
    tester_case: TesterCase,
    *,
    requested_symbols: list[str] | None = None,
) -> dict[str, Any]:
    session_payload = dict(tester_case.shared_context_session or {})
    session = SharedContextSession(
        schema_version=str(session_payload.get("schema_version") or ""),
        target_handle=tester_case.target_handle,
        target_context_base=None,  # type: ignore[arg-type]
        context_items=[],
        retrieval_trace=[],
        planner_trace=[],
        navigation_memory=None,
        summary=dict(session_payload.get("summary") or {}),
        retrieval_mode=str(session_payload.get("retrieval_mode") or ""),
        options=dict(session_payload.get("options") or {}),
        notes=list(session_payload.get("notes") or []),
        stop_reason=str(session_payload.get("stop_reason") or ""),
    )
    from agent.target_context import load_shared_context_session

    session_path = str(tester_case.shared_context_session_path or "").strip()
    if session_path and Path(session_path).exists():
        session = load_shared_context_session(session_path)
    focused = _focused_context_payload(session)
    requested_hits = _match_context_items(session, list(requested_symbols or []))
    return {
        "focused_context_items": focused[:8],
        "requested_context_hits": requested_hits,
        "summary": dict((session.summary or {})),
    }


class CoverupAgent:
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

    def _build_payload(
        self,
        tester_case: TesterCase,
        *,
        snapshot: CoverageSnapshot,
        segment: CoverageSegment,
        round_index: int,
        generation_mode: str,
        candidate_source: str = "",
        previous_feedback: dict[str, Any] | None = None,
        missing_coverage_feedback: dict[str, Any] | None = None,
        requested_symbols: list[str] | None = None,
    ) -> dict[str, Any]:
        target = tester_case.target_handle
        return {
            "task": "coverup_guided_generation",
            "round_index": int(round_index),
            "generation_mode": str(generation_mode or "generate_segment_test"),
            "objective": {
                "internal_objective": "increase_target_method_coverage_on_fixed_side_only",
                "external_real_bug_evaluation_is_out_of_loop": True,
            },
            "iteration_acceptance_contract": {
                "compile_must_pass": True,
                "fixed_side_test_must_pass": True,
                "coverage_must_improve": True,
                "buggy_side_behavior_is_not_part_of_inner_loop": True,
                "synthetic_or_real_bug_detection_is_not_part_of_inner_loop": True,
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
                "start_line": target.start_line,
                "end_line": target.end_line,
            },
            "coverage_snapshot": snapshot.to_dict(),
            "focus_segment": segment.to_dict(),
            "context_pack": _coverup_context_pack(
                tester_case,
                requested_symbols=list(requested_symbols or []),
            ),
            "previous_candidate_source": candidate_source,
            "previous_feedback": dict(previous_feedback or {}),
            "missing_coverage_feedback": dict(missing_coverage_feedback or {}),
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

    def generate(
        self,
        tester_case: TesterCase,
        *,
        snapshot: CoverageSnapshot,
        segment: CoverageSegment,
        round_index: int,
        generation_mode: str,
        candidate_source: str = "",
        previous_feedback: dict[str, Any] | None = None,
        missing_coverage_feedback: dict[str, Any] | None = None,
        requested_symbols: list[str] | None = None,
    ) -> tuple[CoverupDraftResponse, dict[str, Any]]:
        client, config, api_key_source = self._openai_client()
        payload = self._build_payload(
            tester_case,
            snapshot=snapshot,
            segment=segment,
            round_index=round_index,
            generation_mode=generation_mode,
            candidate_source=candidate_source,
            previous_feedback=previous_feedback,
            missing_coverage_feedback=missing_coverage_feedback,
            requested_symbols=requested_symbols,
        )
        return request_structured_generation(
            client=client, config=config, api_key_source=api_key_source,
            response_model=CoverupDraftResponse, system_prompt=_coverup_system_prompt(tester_case),
            payload=payload, trace_payload=payload,
            failure_label="coverup_agent",
            allow_context_request=True,
        )

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Literal

from openai import OpenAI
from pydantic import BaseModel, Field

CODE_ROOT = Path(__file__).resolve().parent.parent
if str(CODE_ROOT) not in sys.path:
    sys.path.append(str(CODE_ROOT))

from agent.model_request_options import model_temperature
from agent.common import (
    is_input_too_large_error,
    load_agent_config,
    make_input_too_large_error,
    resolve_openai_api_key,
)
from common import add_token_usage, empty_token_usage, normalize_token_usage


class GroupSkillReviewRequest(BaseModel):
    group_id: str
    group_size: int
    formation_method: str | None = None
    group_cohesion_score: float | None = None
    centroid_applicability_summary: str | None = None
    centroid_bug_mechanism_summary: str | None = None
    centroid_injection_intent_summary: str | None = None
    representative_examples: list[dict[str, Any]] = Field(default_factory=list)
    source_distribution: dict[str, Any] = Field(default_factory=dict)


class GroupSkillReviewDecision(BaseModel):
    decision: Literal["accept", "reject"]
    confidence: Literal["high", "medium", "low"]
    behavioral_signal: Literal["strong", "mixed", "weak"]
    injectability: Literal["high", "medium", "low"]
    generalizability: Literal["high", "medium", "low"]
    decision_reason: str
    skill_value_summary: str
    caution_notes: list[str] = Field(default_factory=list)


GROUP_SKILL_REVIEW_SYSTEM_PROMPT = """You review one evidence group and decide whether it deserves inclusion in a reusable fault-injection skill library.

Goal:
- accept groups that capture a real, behavior-changing, injectable bug pattern
- reject groups that are mostly cosmetic, non-behavioral, too project-specific, or too incoherent to guide reuse

Evaluation rules:
- Judge from a future injector's viewpoint: could this group guide intentional bug injection in semantically similar code elsewhere?
- A singleton group can still be accepted if it exposes one clear reusable bug mechanism.
- Favor semantic bug mechanisms over project-specific literals, names, or framework trivia.
- Reject groups that are mainly no-op, formatting, renaming, comments, imports, logging text, or other non-behavioral edits.
- Reject groups whose evidence is too contradictory or too underspecified to support one stable skill.
- If the pattern is narrow but still reusable, accept it and put the caveats into caution_notes.

Output fields:
- decision: accept or reject
- confidence: overall confidence in this judgment
- behavioral_signal: whether the group reflects a real behavioral bug signal
- injectability: how feasible it is to intentionally recreate this bug elsewhere
- generalizability: how reusable the mechanism is across projects
- decision_reason: 1-3 short sentences explaining the judgment
- skill_value_summary: one concise sentence describing the reusable pattern if accepted; if rejected, briefly state why it lacks skill value
- caution_notes: short phrases for important caveats; empty list if none

Rules:
- Be concise and concrete.
- Do not mention dataset names, project names, bug ids, unit ids, file paths, or class names unless absolutely necessary.
- Focus on whether the group belongs in the skill library, not on whether the original patch was important.

Return strictly structured JSON matching the requested schema.
"""


def build_group_review_prompt(payload_json: str) -> str:
    return (
        "Review whether this evidence group should become one reusable fault-injection skill.\n\n"
        f"{payload_json}\n"
    )


class GroupSkillReviewAgentClient:
    def __init__(self, config_path: str | None = None) -> None:
        self.config = load_agent_config(config_path)
        self.provider = self._resolve_provider()

    def review_group(
        self,
        request: GroupSkillReviewRequest,
    ) -> tuple[GroupSkillReviewDecision, dict[str, Any], dict[str, Any], dict[str, Any]]:
        if self.provider in {"openai", "right_codes_codex"}:
            return self._openai_review(request)
        raise ValueError(f"Unsupported agent provider: {self.provider}")

    def _resolve_provider(self) -> str:
        raw_provider = str(self.config.get("provider") or "openai").strip().lower()
        openai_config = self.config.get("openai") or {}
        base_url = str(openai_config.get("base_url") or "").strip().lower()
        if raw_provider in {"rightcode", "right_codes", "right_codes_codex", "rightcode_codex"}:
            return "right_codes_codex"
        if raw_provider == "openai" and "right.codes/codex" in base_url:
            return "right_codes_codex"
        return "openai"

    def _openai_client(self) -> tuple[OpenAI, dict[str, Any], str | None]:
        openai_config = self.config.get("openai") or {}
        api_key, api_key_source = resolve_openai_api_key(openai_config)
        if not api_key:
            raise RuntimeError("Missing OpenAI API key. Configure openai.api_key or openai.api_key_env.")
        client = OpenAI(
            api_key=api_key,
            base_url=openai_config.get("base_url") or None,
            timeout=float(self.config.get("timeout_seconds") or 60),
        )
        return client, openai_config, api_key_source

    def _strict_schema_prompt(self, response_model: type[Any]) -> str:
        schema = response_model.model_json_schema()
        required_fields = ", ".join(schema.get("required") or [])
        return (
            "\nReturn only one JSON object and nothing else.\n"
            "The object must validate against the target schema.\n"
            "Do not echo the input payload unless the schema explicitly requires it.\n"
            f"Required fields: {required_fields or '(none)'}\n"
            f"Target JSON schema:\n{json.dumps(schema, ensure_ascii=False, indent=2)}"
        )

    def _extract_message_text(self, completion: Any) -> str:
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

    def _extract_json_object_text(self, text: str) -> str:
        stripped = text.strip()
        if not stripped:
            raise ValueError("Model returned empty content.")
        if stripped.startswith("```"):
            lines = stripped.splitlines()
            if lines and lines[0].startswith("```"):
                lines = lines[1:]
            if lines and lines[-1].startswith("```"):
                lines = lines[:-1]
            stripped = "\n".join(lines).strip()
        if stripped.startswith("{") and stripped.endswith("}"):
            return stripped
        start = stripped.find("{")
        end = stripped.rfind("}")
        if start >= 0 and end > start:
            return stripped[start : end + 1]
        raise ValueError(f"Unable to locate a JSON object in model content: {stripped[:300]}")

    def _right_codes_chat_request(
        self,
        *,
        request_payload: dict[str, Any],
        system_prompt: str,
        user_prompt: str,
        response_model: type[Any],
        failure_label: str,
    ) -> tuple[Any, dict[str, Any], dict[str, int]]:
        client, openai_config, api_key_source = self._openai_client()
        model = str(openai_config.get("model") or "gpt-5.3-codex")
        temperature = model_temperature(openai_config)
        usage_total = empty_token_usage()
        full_system_prompt = system_prompt + self._strict_schema_prompt(response_model)

        def run_chat(messages: list[dict[str, str]]) -> tuple[dict[str, int], str]:
            completion = client.chat.completions.create(
                model=model,
                temperature=temperature,
                response_format={"type": "json_object"},
                messages=messages,
            )
            usage_payload = normalize_token_usage(getattr(completion, "usage", None))
            content_text = self._extract_message_text(completion)
            return usage_payload, content_text

        try:
            first_usage, first_text = run_chat(
                [
                    {"role": "system", "content": full_system_prompt},
                    {"role": "user", "content": user_prompt},
                ]
            )
            usage_total = add_token_usage(usage_total, first_usage)
            first_payload = json.loads(self._extract_json_object_text(first_text))
            response = response_model.model_validate(first_payload)
            return response, response.model_dump(mode="json"), usage_total
        except Exception as first_exc:
            if is_input_too_large_error(first_exc):
                raise make_input_too_large_error(first_exc, failure_label=failure_label) from first_exc
            repair_messages = [
                {
                    "role": "system",
                    "content": (
                        full_system_prompt
                        + "\nYou are repairing a previous invalid JSON response."
                        + "\nPreserve the intended judgment, but ensure every required field is present."
                        + "\nIf a field was omitted, fill it conservatively."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        user_prompt
                        + "\nPrevious invalid response or validation error:\n"
                        + str(first_exc)
                    ),
                },
            ]
            try:
                repair_usage, repair_text = run_chat(repair_messages)
                usage_total = add_token_usage(usage_total, repair_usage)
                repaired_payload = json.loads(self._extract_json_object_text(repair_text))
                response = response_model.model_validate(repaired_payload)
                return response, response.model_dump(mode="json"), usage_total
            except Exception as repair_exc:
                if is_input_too_large_error(repair_exc):
                    raise make_input_too_large_error(repair_exc, failure_label=failure_label) from repair_exc
                raise RuntimeError(
                    f"Right Code {failure_label} failed via chat.completions (key_source={api_key_source}). "
                    f"primary_error={first_exc}; repair_error={repair_exc}"
                ) from repair_exc

    def _openai_structured_request(
        self,
        *,
        request_payload: dict[str, Any],
        system_prompt: str,
        user_prompt: str,
        response_model: type[Any],
        missing_error_message: str,
        fallback_schema_name: str,
        failure_label: str,
    ) -> tuple[Any, dict[str, Any], dict[str, int]]:
        if self.provider == "right_codes_codex":
            return self._right_codes_chat_request(
                request_payload=request_payload,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                response_model=response_model,
                failure_label=failure_label,
            )

        client, openai_config, api_key_source = self._openai_client()
        model = str(openai_config.get("model") or "gpt-4.1-mini")
        temperature = model_temperature(openai_config)

        try:
            parsed = client.responses.parse(
                model=model,
                temperature=temperature,
                input=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                text_format=response_model,
            )
            if parsed.output_parsed is None:
                raise RuntimeError(missing_error_message)
            response = parsed.output_parsed
            response_payload = response.model_dump(mode="json")
            usage_payload = normalize_token_usage(getattr(parsed, "usage", None))
            return response, response_payload, usage_payload
        except Exception as responses_exc:
            if is_input_too_large_error(responses_exc):
                raise make_input_too_large_error(responses_exc, failure_label=failure_label) from responses_exc
            try:
                completion = client.chat.completions.create(
                    model=model,
                    temperature=temperature,
                    response_format={"type": "json_object"},
                    messages=[
                        {
                            "role": "system",
                            "content": (
                                system_prompt
                                + f"\nReturn only a single JSON object matching the {fallback_schema_name} schema."
                            ),
                        },
                        {"role": "user", "content": user_prompt},
                    ],
                )
                content_text = self._extract_message_text(completion)
                response = response_model.model_validate(json.loads(self._extract_json_object_text(content_text)))
                response_payload = response.model_dump(mode="json")
                usage_payload = normalize_token_usage(getattr(completion, "usage", None))
                return response, response_payload, usage_payload
            except Exception as chat_exc:
                if is_input_too_large_error(chat_exc):
                    raise make_input_too_large_error(chat_exc, failure_label=failure_label) from chat_exc
                raise RuntimeError(
                    f"OpenAI {failure_label} failed via both responses.parse and chat.completions fallback "
                    f"(key_source={api_key_source}). parse_error={responses_exc}; chat_error={chat_exc}"
                ) from chat_exc

    def _openai_review(
        self,
        request: GroupSkillReviewRequest,
    ) -> tuple[GroupSkillReviewDecision, dict[str, Any], dict[str, Any], dict[str, Any]]:
        request_payload = request.model_dump(mode="json")
        user_prompt = build_group_review_prompt(json.dumps(request_payload, ensure_ascii=False, indent=2))
        response, response_payload, usage_payload = self._openai_structured_request(
            request_payload=request_payload,
            system_prompt=GROUP_SKILL_REVIEW_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            response_model=GroupSkillReviewDecision,
            missing_error_message="OpenAI response did not produce a structured group skill review decision.",
            fallback_schema_name="GroupSkillReviewDecision",
            failure_label="group skill review",
        )
        return response, request_payload, response_payload, usage_payload


def review_group_for_skill_library(
    payload: dict[str, Any],
    config_path: str | None = None,
) -> tuple[GroupSkillReviewDecision, dict[str, Any], dict[str, Any], dict[str, Any]]:
    request = GroupSkillReviewRequest.model_validate(payload)
    client = GroupSkillReviewAgentClient(config_path)
    response, request_payload, response_payload, usage_payload = client.review_group(request)
    provider_meta = {
        "provider": client.provider,
        "config_path": client.config.get("_config_path"),
        "record_full_io": bool(client.config.get("record_full_io", True)),
        "model": (client.config.get("openai") or {}).get("model"),
        "usage": usage_payload,
    }
    return response, request_payload, response_payload, provider_meta

from __future__ import annotations

from agent.provider_retry import ProviderRetryController

import json
import time
from pathlib import Path
from typing import Any, Callable

from openai.lib._pydantic import to_strict_json_schema
from pydantic import BaseModel, ValidationError

from agent.common import (compact_json_dumps,
    is_input_too_large_error, make_input_too_large_error, prefer_chat_completions,
    resolve_max_retries)
from agent.model_request_options import DEFAULT_TEMPERATURE, model_request_options, model_temperature
from skill_library_v2.common import add_token_usage, empty_token_usage, normalize_token_usage, write_json


class StructuredGenerationError(RuntimeError):
    """A failed provider call with its consumed usage and raw responses attached."""

    def __init__(self, message: str, meta: dict[str, Any], *, format_only: bool) -> None:
        super().__init__(message)
        self.agent_meta = meta
        self.format_only = format_only


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    value: dict[str, Any] = {}
    for key, item in pairs:
        if key in value:
            raise ValueError(f"duplicate_json_key:{key}")
        value[key] = item
    return value


def extract_single_json_object(text: str) -> str:
    """Validate one whole object; never salvage a prefix or nested candidate."""
    stripped = text.strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        if len(lines) < 3 or lines[0].strip().lower() not in {"```", "```json"} or lines[-1].strip() != "```":
            raise ValueError("invalid_json_fence")
        stripped = "\n".join(lines[1:-1]).strip()
    def reject_constant(value: str) -> None:
        raise ValueError("non_json_constant:" + value)
    value = json.loads(stripped, object_pairs_hook=_unique_object, parse_constant=reject_constant)
    if not isinstance(value, dict):
        raise ValueError("expected_one_json_object")
    if "properties" in value and "type" in value:
        raise ValueError("returned_json_schema_instead_of_data")
    return stripped


def _message_text(completion: Any) -> str:
    choices = getattr(completion, "choices", None) or []
    message = choices[0].message if choices else None
    refusal = getattr(message, "refusal", None)
    if refusal:
        raise ValueError("provider_refusal:" + str(refusal)[:200])
    content = getattr(message, "content", None)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(item if isinstance(item, str) else str(
            item.get("text", "") if isinstance(item, dict) else getattr(item, "text", "")
        ) for item in content)
    return ""


def response_format(response_model: type[BaseModel], config: dict[str, Any]) -> dict[str, Any]:
    mode = str(config.get("structured_output_format") or (
        "json_object" if str(config.get("model", "")).lower().startswith("deepseek-") else "json_schema"
    ))
    if mode == "json_object":
        return {"type": "json_object"}
    if mode != "json_schema":
        raise ValueError("unsupported_structured_output_format:" + mode)
    return {"type": "json_schema", "json_schema": {
        "name": response_model.__name__, "strict": True,
        "schema": to_strict_json_schema(response_model),
    }}


def _candidate_submission_instruction(response_model: type[BaseModel], *,
        allow_context_request: bool = False) -> str:
    fields = response_model.model_fields
    if "should_accept" not in fields or not ({"candidate", "candidates"} & set(fields)):
        return ""
    empty = []
    if "candidate" in fields:
        empty.append("candidate=null")
    if "candidates" in fields:
        empty.append("candidates=[]")
    instruction = (
        "\nCandidate submission contract: should_accept means that you are submitting a candidate "
        "for the downstream compiler/test gates to validate; it does not claim that the test has passed. "
        "Set should_accept=true whenever you supply a generated or repaired candidate, including when "
        "the previous candidate failed compilation or tests. The flag describes the NEW candidate, "
        "not the previous candidate or its feedback. Set should_accept=false only when you cannot "
        "supply a candidate, explain why in rationale, and use " + " and ".join(empty) + ". "
        "Never combine should_accept=false with a nonempty candidate. "
        "Provide a complete nonempty test file; never use an empty test placeholder."
    )
    if allow_context_request:
        instruction += (
            " An explicit context request is the exception to the nonempty test source rule: "
            "set should_accept=true, needs_more_context=true, and provide nonempty requested_symbols; "
            "the caller handles that request separately from test acceptance."
        )
    return instruction


def _truncation_retry_messages(submission_instruction: str) -> list[dict[str, str]]:
    """Restart from the original request, without echoing an incomplete answer."""
    instruction = (
        "Your previous response was cut off at the output length limit. "
        "The partial response has been discarded. Do not continue it or reproduce it. "
        "Regenerate exactly one complete JSON object from the ORIGINAL task and schema above. "
        "Keep each rationale/explanation field to at most two short sentences; omit deliberation "
        "and repeated reasoning. Use concise code and compact loops/helpers instead of repeated statements. "
        "Preserve all required fields, requested items and task constraints. Keep code, edits or diffs "
        "complete in the format required by the original task; do not change the requested representation. "
    )
    if submission_instruction:
        instruction += (
            "Preserve meaningful assertions and previously accepted tests. Do not shorten the answer "
            "by dropping requested candidates, returning an empty placeholder, or omitting necessary code. "
            "Every submitted test file must be complete with its required imports and class wrapper. "
        )
    return [{"role": "user", "content": instruction
        + "Return only the complete JSON object." + submission_instruction}]


def request_structured_generation(*, client: Any, config: dict[str, Any],
        api_key_source: str | None, response_model: type[BaseModel],
        system_prompt: str, payload: dict[str, Any], trace_payload: dict[str, Any],
        failure_label: str, temperature: float = DEFAULT_TEMPERATURE, extra_meta: dict[str, Any] | None = None,
        candidate_limit: int = 1, user_content: str | None = None,
        event_callback: Callable[..., None] | None = None,
        allow_context_request: bool = False) -> tuple[BaseModel, dict[str, Any]]:
    openai_config = dict(config.get("openai") or {})
    temperature = model_temperature(openai_config, default=temperature)
    model = str(openai_config.get("model") or "gpt-4.1-mini")
    fmt = response_format(response_model, openai_config)
    attempts: list[str] = []
    response_attempts: list[dict[str, Any]] = []
    token_usage = empty_token_usage()
    record_full_io = bool(config.get("record_full_io", True))
    correction: list[dict[str, str]] = []
    last_exc: Exception | None = None
    format_only = True
    max_attempts = resolve_max_retries(config, default=3)
    provider_retry = ProviderRetryController(config)
    secret_values = [str(value) for value in [openai_config.get("api_key"), getattr(client, "api_key", None)]
                     if isinstance(value, str) and value]
    def safe_error(exc: Exception) -> str:
        message = str(exc)
        for value in secret_values:
            message = message.replace(value, "[redacted]")
        return message
    def emit(event: str, **values: Any) -> None:
        if event_callback is not None:
            event_callback(event, **values)

    submission_instruction = _candidate_submission_instruction(
        response_model, allow_context_request=allow_context_request)
    wire_schema = to_strict_json_schema(response_model)
    schema_instruction = "\nReturn only one JSON object matching this schema:\n" + compact_json_dumps(wire_schema)
    base_messages = [
        {"role": "system", "content": system_prompt + submission_instruction + schema_instruction
            + "\nOutput exactly one complete JSON object. Use only the fields in this schema. "
            "Do not repeat candidate data, append another object, or return an empty test placeholder."},
        {"role": "user", "content": compact_json_dumps(payload) if user_content is None else user_content},
    ]

    def meta(status: str, mode: str) -> dict[str, Any]:
        return {
            "provider": "openai", "model": model, "api_key_source": api_key_source,
            "request_payload": payload, "trace_payload": trace_payload if record_full_io else {},
            "token_usage": token_usage, "attempts": list(attempts), "max_retries": max_attempts,
            "generation_mode": mode, "response_format": fmt["type"], "status": status,
            "response_attempts": list(response_attempts), **dict(extra_meta or {}),
            "temperature": temperature,
        }

    for attempt in range(1, max_attempts + 1):
        use_chat = prefer_chat_completions(config) or attempt > 1
        call_name = "chat.completions" if use_chat else "responses.parse"
        content: str | None = None
        entry: dict[str, Any] = {"attempt": attempt, "api": call_name}
        try:
            provider_retry.before_call()
            emit("attempt_started", attempt=attempt, endpoint=call_name)
            if use_chat:
                completion = client.chat.completions.create(
                    model=model, messages=base_messages + correction, temperature=temperature,
                    response_format=fmt, **model_request_options(openai_config, api="chat"),
                )
                usage = normalize_token_usage(getattr(completion, "usage", None))
                token_usage = add_token_usage(token_usage, usage)
                entry["token_usage"] = usage
                content = _message_text(completion)
                if record_full_io:
                    entry["response_text"] = content
                finish_reason = str(getattr(completion.choices[0], "finish_reason", "stop"))
                entry["finish_reason"] = finish_reason
                if finish_reason in {"length", "content_filter", "tool_calls"}:
                    raise ValueError("incomplete_structured_response:" + finish_reason)
                parsed = response_model.model_validate_json(extract_single_json_object(content))
            else:
                response = client.responses.parse(
                    model=model, input=base_messages, text_format=response_model,
                    temperature=temperature, **model_request_options(openai_config, api="responses"),
                )
                usage = normalize_token_usage(getattr(response, "usage", None))
                token_usage = add_token_usage(token_usage, usage)
                entry["token_usage"] = usage
                if (getattr(response, "status", None) == "incomplete"
                        and getattr(getattr(response, "incomplete_details", None), "reason", None)
                        == "max_output_tokens"):
                    entry["finish_reason"] = "length"
                    if record_full_io:
                        entry["response_text"] = str(getattr(response, "output_text", "") or "")
                    raise ValueError("incomplete_structured_response:length")
                parsed = getattr(response, "output_parsed", None)
                if parsed is None:
                    raise ValueError("missing_structured_response")
                parsed = response_model.model_validate(parsed.model_dump())
                if record_full_io:
                    entry["response_text"] = parsed.model_dump_json()
            emit("response_received", attempt=attempt, endpoint=call_name, response_entry=dict(entry))
            if hasattr(parsed, "should_accept"):
                items = list(getattr(parsed, "candidates", []) or [])
                candidate = getattr(parsed, "candidate", None)
                if candidate is not None:
                    items.append(candidate)
                if parsed.should_accept and not items:
                    raise ValueError("accepted_response_requires_candidate")
                if not parsed.should_accept and items:
                    raise ValueError("rejected_response_must_not_supply_candidate")
                if len(items) > max(candidate_limit, 1):
                    raise ValueError("candidate_count_exceeds_requested_limit")
                for item in items:
                    if (allow_context_request and getattr(item, "needs_more_context", False)
                            and list(getattr(item, "requested_symbols", []) or [])):
                        continue
                    for field in ("test_source", "test_file_path", "test_class_name"):
                        if not str(getattr(item, field, "") or "").strip():
                            raise ValueError("empty_candidate_field:" + field)
            entry["status"] = "passed"
            response_attempts.append(entry)
            attempts.append(f"{call_name}:{attempt}:ok")
            emit("attempt_succeeded", attempt=attempt, endpoint=call_name, token_usage=dict(token_usage))
            return parsed, meta("passed", "chat.completions_structured" if use_chat else "responses.parse")
        except Exception as exc:
            last_exc = exc
            provider_delay = provider_retry.after_error(exc, attempt)
            is_format_error = isinstance(exc, (ValueError, ValidationError))
            format_only = format_only and is_format_error
            entry.update(status="failed", error_type=type(exc).__name__, validation_error=safe_error(exc)[:1500])
            if entry.get("finish_reason") == "length":
                entry["truncation_recovery"] = {
                    "policy": "restart_without_partial_response",
                    "partial_response_replayed": False,
                    "retry_scheduled": attempt < max_attempts,
                }
            response_attempts.append(entry)
            attempts.append(f"{call_name}:{attempt}:{type(exc).__name__}:{safe_error(exc)[:240]}")
            emit("attempt_failed", attempt=attempt, endpoint=call_name,
                 error_type=type(exc).__name__, error=safe_error(exc)[:800],
                 token_usage=dict(token_usage), response_entry=dict(entry))
            if is_input_too_large_error(exc):
                terminal = make_input_too_large_error(exc, failure_label=failure_label)
                terminal.agent_meta = meta("failed", "structured_generation_failed")
                raise terminal from exc
            if entry.get("finish_reason") == "length":
                correction = _truncation_retry_messages(submission_instruction)
            elif content is not None and is_format_error:
                semantic_correction = ""
                if str(exc) == "rejected_response_must_not_supply_candidate":
                    semantic_correction = (
                        " You supplied a candidate while setting should_accept=false. "
                        "If you are submitting that generated or repaired candidate, keep its full code "
                        "and set should_accept=true. If you cannot supply a candidate, return no candidate "
                        "as specified below. Do not reject the new candidate just because the previous test failed."
                    )
                correction = [
                    {"role": "assistant", "content": content},
                    {"role": "user", "content": "Your previous response is invalid: " + safe_error(exc)[:600]
                        + ". Regenerate the full answer as exactly one JSON object matching the schema. "
                        "Do not echo the schema, repeat fields, append candidate data, or omit a class wrapper. "
                        "Use only candidate for a single candidate, or only candidates when the schema requests a batch."
                        + semantic_correction + submission_instruction},
                ]
            if attempt < max_attempts:
                delay = min(2 ** (attempt - 1), 4) if provider_delay is None else provider_delay
                emit("retry_scheduled", attempt=attempt, next_attempt=attempt + 1, backoff_seconds=delay)
                time.sleep(delay)
    emit("request_failed", attempts=list(attempts), token_usage=dict(token_usage))
    failed_meta = meta("failed", "structured_generation_failed")
    raise StructuredGenerationError(f"{failure_label}_empty_or_invalid_response:{attempts}",
        failed_meta, format_only=format_only) from last_exc


def write_generation_artifacts(directory: str | Path, meta: dict[str, Any], *, prefix: str = "") -> None:
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    write_json(root / (prefix + "prompt_payload.json"), meta.get("request_payload") or {})
    if meta.get("trace_payload"):
        write_json(root / (prefix + "prompt_trace_payload.json"), meta["trace_payload"])
    write_json(root / (prefix + "agent_meta.json"), {k: v for k, v in meta.items()
        if k not in {"request_payload", "trace_payload", "response_attempts", "parsed_response", "kite_generation_decision"}})
    if meta.get("response_attempts"):
        write_json(root / (prefix + "response_attempts.json"), meta["response_attempts"])
    if meta.get("parsed_response") is not None:
        write_json(root / (prefix + "parsed_response.json"), meta["parsed_response"])
    if meta.get("kite_generation_decision") is not None:
        write_json(root / (prefix + "generation_decision.json"), meta["kite_generation_decision"])


def generate_with_artifacts(directory: str | Path, generate: Callable[..., Any],
        *args: Any, artifact_prefix: str = "", **kwargs: Any) -> Any:
    """Persist every successful or failed invocation at its caller-owned path."""
    try:
        result, meta = generate(*args, **kwargs)
    except Exception as exc:
        metadata = getattr(exc, "agent_meta", None)
        if isinstance(metadata, dict):
            write_generation_artifacts(directory, metadata, prefix=artifact_prefix)
        raise
    write_generation_artifacts(directory, meta, prefix=artifact_prefix)
    return result, meta

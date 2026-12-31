from __future__ import annotations

from agent.provider_retry import ProviderRetryController
from agent.model_request_options import model_request_options, model_temperature

import json
import time
from typing import Any

from openai import OpenAI
from pydantic import BaseModel, Field

from agent.common import (
    compact_json_dumps,
    compact_json_schema_suffix,
    compact_prompt_value,
    is_input_too_large_error,
    load_agent_config,
    make_input_too_large_error,
    prefer_chat_completions,
    resolve_max_retries,
    resolve_openai_api_key,
)
from skill_library_v2.common import add_token_usage, compact_ws, empty_token_usage, normalize_token_usage

from ..phase2_types import InjectionPlanCandidate
from .trace import now_iso
from .types import ExecutionTrace, OperatorPatch, StepExecutionTrace


ENFORCEMENT_MODE = "reject_only"

SEMANTIC_VALIDATOR_SYSTEM_PROMPT = """You are a lightweight semantic validator for synthetic bug injection.

You receive:
- one selected injection plan for a fixed Java target method
- the actual deterministic patch applied by the executor
- compile-gate status and small source windows around the actual edit

Your task is limited to two checks:
1. intent_aligned: the actual patch implements the plan's stated bug mechanism and expected behavior shift.
2. bug_injected: the patch plausibly changes fixed behavior into a non-equivalent buggy behavior.

Rules:
- Use only the provided plan and actual patch. Do not infer from missing repository context.
- Do not judge whether tests will kill the bug.
- Do not judge whether the synthetic bug matches the real Defects4J bug.
- Do not reject merely because the bug is subtle or not guaranteed to fail every input.
- Return verdict="pass" only when both checks are true.
- Return verdict="reject" only when the patch clearly contradicts the plan intent or clearly leaves behavior unchanged.
- Return verdict="uncertain" when the evidence is insufficient.
- Return exactly one JSON object matching the schema.
"""


class SemanticValidationResponse(BaseModel):
    verdict: str = "uncertain"
    intent_aligned: bool = False
    bug_injected: bool = False
    confidence: float = 0.0
    reason: str = ""
    issues: list[str] = Field(default_factory=list)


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
                continue
            text_value = getattr(item, "text", None)
            if isinstance(text_value, str):
                parts.append(text_value)
        return "\n".join(part for part in parts if part).strip()
    return ""


def _extract_json_object_text(text: str) -> str:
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


def _trim(text: Any, *, max_chars: int = 5000) -> str:
    value = str(text or "")
    if len(value) <= max_chars:
        return value
    head = value[: max_chars // 2]
    tail = value[-max_chars // 2 :]
    return f"{head}\n...<trimmed {len(value) - len(head) - len(tail)} chars>...\n{tail}"


def _numbered_window(file_text: str, start_line: int, end_line: int, *, radius: int = 8) -> str:
    lines = str(file_text or "").replace("\r\n", "\n").replace("\r", "\n").split("\n")
    if not lines:
        return ""
    lo = max(int(start_line or 1) - radius, 1)
    hi = min(int(end_line or start_line or 1) + radius, len(lines))
    width = max(3, len(str(hi)))
    return "\n".join(f"{index:>{width}}: {lines[index - 1]}" for index in range(lo, hi + 1))


def _patch_payload(patch: OperatorPatch | None) -> dict[str, Any]:
    if patch is None:
        return {}
    return {
        "operator": patch.operator,
        "file_path": patch.file_path,
        "span": patch.span.to_dict(),
        "before_text": _trim(patch.before_text, max_chars=2400),
        "after_text": _trim(patch.after_text, max_chars=2400),
        "unified_diff": _trim(patch.unified_diff, max_chars=3200),
        "metadata": dict(patch.metadata or {}),
    }


def _step_payload(step: StepExecutionTrace) -> dict[str, Any]:
    return {
        "step_id": step.step_id,
        "operator": step.operator,
        "role": step.role,
        "status": step.status,
        "resolved_anchor": step.resolved_anchor.to_dict() if step.resolved_anchor is not None else {},
        "patch": _patch_payload(step.patch),
        "errors": list(step.errors or []),
        "warnings": list(step.warnings or []),
    }


def _normal_verdict(response: SemanticValidationResponse) -> str:
    raw = str(response.verdict or "uncertain").strip().lower()
    # Only the model's explicit verdict can veto a patch. Conflicting or
    # missing evidence cannot turn an uncertain result into a pass or reject.
    if raw == "reject":
        return "reject"
    if raw == "pass" and response.intent_aligned and response.bug_injected:
        return "pass"
    return "uncertain"


def _failed_result(
    *,
    reason: str,
    issues: list[str] | None = None,
    request_payload: dict[str, Any] | None = None,
    trace_payload: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "schema_version": "bugforge.injector.semantic_validation.result.v2",
        "status": "llm_failed",
        "enforcement_mode": ENFORCEMENT_MODE,
        "semantic_pass": None,
        "verdict": "uncertain",
        "intent_aligned": None,
        "bug_injected": None,
        "confidence": 0.0,
        "reason": compact_ws(reason),
        "issues": [str(item or "")[:500] for item in (issues or []) if str(item or "").strip()],
        "agent_meta": {
            "token_usage": empty_token_usage(),
            "attempts": [],
            "max_retries": 0,
        },
        "request_payload": request_payload or {},
        "trace_payload": trace_payload or {},
        "generated_at": now_iso(),
    }


def build_semantic_validation_payload(
    plan: InjectionPlanCandidate,
    trace: ExecutionTrace,
    *,
    original_file_text: str,
    updated_file_text: str,
) -> dict[str, Any]:
    target = plan.target_handle
    primary_patch = trace.patch
    start_line = int(primary_patch.span.start_line if primary_patch else target.start_line or 1)
    end_line = int(primary_patch.span.end_line if primary_patch else target.end_line or target.start_line or 1)
    return {
        "schema_version": "bugforge.injector.semantic_validation.request.v1",
        "task": "validate_synthetic_bug_injection_semantics",
        "plan": {
            "plan_id": plan.plan_id,
            "skill_id": plan.skill_id,
            "primary_unit_id": plan.primary_unit_id,
            "supporting_unit_ids": list(plan.supporting_unit_ids or [])[:8],
            "matched_view_ids": list(plan.matched_view_ids or [])[:12],
            "confidence": float(plan.confidence or 0.0),
            "mechanism_intent": plan.mechanism_intent.to_dict() if plan.mechanism_intent is not None else {},
            "behavior_delta": plan.behavior_delta.to_dict() if plan.behavior_delta is not None else {},
            "planned_diffs": [diff.to_dict() for diff in plan.diffs],
        },
        "target_method": {
            "instance_id": target.instance_id,
            "method_target_id": target.method_target_id,
            "file_path": target.file_path,
            "class_name": target.class_name,
            "method_signature": target.method_signature,
            "start_line": target.start_line,
            "end_line": target.end_line,
            "fixed_method_source": _trim(target.method_source, max_chars=7000),
        },
        "executor_result": {
            "execution_id": trace.execution_id,
            "final_status": trace.final_status,
            "compile_gate": trace.compile_gate.to_dict() if trace.compile_gate is not None else {},
            "test_gate": trace.test_gate.to_dict() if trace.test_gate is not None else {},
            "step_results": [_step_payload(step) for step in trace.step_results],
            "actual_primary_patch": _patch_payload(primary_patch),
        },
        "source_windows": {
            "before_patch_window": _trim(_numbered_window(original_file_text, start_line, end_line), max_chars=3600),
            "after_patch_window": _trim(_numbered_window(updated_file_text, start_line, end_line), max_chars=3600),
        },
        "decision_contract": {
            "pass_requires": ["intent_aligned == true", "bug_injected == true"],
            "do_not_check": ["tester_killability", "real_bug_detection", "global_repository_correctness"],
            "enforcement_mode": ENFORCEMENT_MODE,
            "reject_requires": "explicit reject verdict",
        },
    }


def build_semantic_validation_model_payload(trace_payload: dict[str, Any]) -> dict[str, Any]:
    plan = dict(trace_payload.get("plan") or {})
    intent = dict(plan.get("mechanism_intent") or {})
    planned_changes: list[dict[str, Any]] = []
    for raw in list(plan.get("planned_diffs") or []):
        if not isinstance(raw, dict):
            continue
        planned_changes.append(
            compact_prompt_value(
                {
                    "before": _trim(raw.get("before") or raw.get("before_text"), max_chars=1600),
                    "after": _trim(raw.get("after") or raw.get("after_text"), max_chars=1600),
                }
            )
        )

    executor = dict(trace_payload.get("executor_result") or {})
    applied_patches: list[dict[str, Any]] = []
    for raw_step in list(executor.get("step_results") or []):
        if not isinstance(raw_step, dict):
            continue
        patch = dict(raw_step.get("patch") or {})
        if not patch:
            continue
        applied_patches.append(
            compact_prompt_value(
                {
                    "operator": patch.get("operator") or raw_step.get("operator"),
                    "unified_diff": _trim(patch.get("unified_diff"), max_chars=2400),
                    "errors": list(raw_step.get("errors") or [])[:3],
                    "warnings": list(raw_step.get("warnings") or [])[:3],
                }
            )
        )
    if not applied_patches:
        patch = dict(executor.get("actual_primary_patch") or {})
        if patch:
            applied_patches.append(
                compact_prompt_value(
                    {
                        "operator": patch.get("operator"),
                        "unified_diff": _trim(patch.get("unified_diff"), max_chars=2400),
                    }
                )
            )

    target = dict(trace_payload.get("target_method") or {})
    compile_gate = dict(executor.get("compile_gate") or {})
    return compact_prompt_value(
        {
            "task": "validate_synthetic_bug_injection_semantics",
            "plan": {
                "plan_id": plan.get("plan_id"),
                "intent": {
                    "family": intent.get("family"),
                    "subtype": intent.get("subtype"),
                    "summary": intent.get("summary"),
                    "expected_behavior_shift": intent.get("expected_behavior_shift"),
                },
                "behavior_delta": plan.get("behavior_delta") or {},
                "planned_changes": planned_changes,
            },
            "target": {
                "file_path": target.get("file_path"),
                "class_name": target.get("class_name"),
                "method_signature": target.get("method_signature"),
            },
            "execution": {
                "final_status": executor.get("final_status"),
                "compile_status": compile_gate.get("status"),
                "applied_patches": applied_patches,
            },
            "source_windows": trace_payload.get("source_windows") or {},
        }
    )


class SemanticInjectionValidator:
    def __init__(self, *, config_path: str | None = None) -> None:
        self.config = load_agent_config(config_path)

    def _openai_client(self) -> tuple[OpenAI, dict[str, Any], str | None]:
        openai_config = dict(self.config.get("openai") or {})
        api_key, api_key_source = resolve_openai_api_key(openai_config)
        if not api_key:
            raise RuntimeError("Missing OpenAI API key for injector semantic validation.")
        client = OpenAI(
            api_key=api_key,
            base_url=openai_config.get("base_url") or None,
            timeout=float(self.config.get("timeout_seconds") or 60),
            max_retries=0,
        )
        return client, openai_config, api_key_source

    def validate(
        self,
        plan: InjectionPlanCandidate,
        trace: ExecutionTrace,
        *,
        original_file_text: str,
        updated_file_text: str,
    ) -> dict[str, Any]:
        trace_payload = build_semantic_validation_payload(
            plan,
            trace,
            original_file_text=original_file_text,
            updated_file_text=updated_file_text,
        )
        payload = build_semantic_validation_model_payload(trace_payload)
        try:
            client, openai_config, api_key_source = self._openai_client()
        except Exception as exc:
            return _failed_result(
                reason="semantic validation setup failed; deterministic executor result is preserved",
                issues=[str(exc)],
                request_payload=payload if bool(self.config.get("record_full_io", True)) else {},
                trace_payload=trace_payload if bool(self.config.get("record_full_io", True)) else {},
            )

        model = str(openai_config.get("model") or "gpt-4.1-mini")
        temperature = model_temperature(openai_config)
        max_attempts = resolve_max_retries(self.config, default=3)
        provider_retry = ProviderRetryController(self.config)
        token_usage = empty_token_usage()
        attempts: list[str] = []
        last_exc: Exception | None = None
        user_prompt = compact_json_dumps(payload)
        native_system_prompt = SEMANTIC_VALIDATOR_SYSTEM_PROMPT
        chat_system_prompt = SEMANTIC_VALIDATOR_SYSTEM_PROMPT + compact_json_schema_suffix(
            SemanticValidationResponse
        )

        for attempt in range(1, max_attempts + 1):
            use_chat = prefer_chat_completions(self.config) or attempt > 1
            try:
                provider_retry.before_call()
                if use_chat:
                    completion = client.chat.completions.create(
                        model=model,
                        temperature=temperature,
                        **model_request_options(openai_config, api="chat"),
                        response_format={"type": "json_object"},
                        messages=[
                            {
                                "role": "system",
                                "content": chat_system_prompt,
                            },
                            {"role": "user", "content": user_prompt},
                        ],
                    )
                    token_usage = add_token_usage(
                        token_usage,
                        normalize_token_usage(getattr(completion, "usage", None)),
                    )
                    response_text = _extract_message_text(completion)
                    parsed = SemanticValidationResponse.model_validate(
                        json.loads(_extract_json_object_text(response_text))
                    )
                    call_name = "chat.completions"
                else:
                    response = client.responses.parse(
                        model=model,
                        temperature=temperature,
                        input=[
                            {"role": "system", "content": native_system_prompt},
                            {"role": "user", "content": user_prompt},
                        ],
                        text_format=SemanticValidationResponse,
                    )
                    token_usage = add_token_usage(
                        token_usage,
                        normalize_token_usage(getattr(response, "usage", None)),
                    )
                    if response.output_parsed is None:
                        raise RuntimeError("semantic validator did not produce a structured response")
                    parsed = response.output_parsed
                    call_name = "responses.parse"
                verdict = _normal_verdict(parsed)
                return {
                    "schema_version": "bugforge.injector.semantic_validation.result.v2",
                    "status": "completed",
                    "enforcement_mode": ENFORCEMENT_MODE,
                    "semantic_pass": {"pass": True, "reject": False}.get(verdict),
                    "reported_verdict": parsed.verdict,
                    "verdict": verdict,
                    "intent_aligned": bool(parsed.intent_aligned),
                    "bug_injected": bool(parsed.bug_injected),
                    "confidence": float(parsed.confidence or 0.0),
                    "reason": compact_ws(parsed.reason),
                    "issues": [compact_ws(item) for item in parsed.issues if compact_ws(item)],
                    "agent_meta": {
                        "provider": str(self.config.get("provider") or ""),
                        "model": model,
                        "temperature": temperature,
                        "api_key_source": api_key_source,
                        "config_path": str(self.config.get("_config_path") or ""),
                        "token_usage": token_usage,
                        "attempts": attempts + [f"{call_name}:{attempt}:ok"],
                        "max_retries": max_attempts,
                    },
                    "request_payload": payload if bool(self.config.get("record_full_io", True)) else {},
                    "trace_payload": trace_payload if bool(self.config.get("record_full_io", True)) else {},
                    "generated_at": now_iso(),
                }
            except Exception as exc:
                if is_input_too_large_error(exc):
                    exc = make_input_too_large_error(exc, failure_label="injector_semantic_validation")
                provider_delay = provider_retry.after_error(exc, attempt)
                last_exc = exc
                call_name = "chat.completions" if use_chat else "responses.parse"
                attempts.append(f"{call_name}:{attempt}:{type(exc).__name__}:{str(exc)[:160]}")
                if attempt < max_attempts:
                    time.sleep(min(2 ** (attempt - 1), 4) if provider_delay is None else provider_delay)

        return {
            "schema_version": "bugforge.injector.semantic_validation.result.v2",
            "status": "llm_failed",
            "enforcement_mode": ENFORCEMENT_MODE,
            "semantic_pass": None,
            "verdict": "uncertain",
            "intent_aligned": None,
            "bug_injected": None,
            "confidence": 0.0,
            "reason": "semantic validation LLM call failed; deterministic executor result is preserved",
            "issues": [str(last_exc or "unknown_semantic_validation_failure")[:500]],
            "agent_meta": {
                "provider": str(self.config.get("provider") or ""),
                "model": model,
                "temperature": temperature,
                "config_path": str(self.config.get("_config_path") or ""),
                "token_usage": token_usage,
                "attempts": attempts,
                "max_retries": max_attempts,
            },
            "request_payload": payload if bool(self.config.get("record_full_io", True)) else {},
            "trace_payload": trace_payload if bool(self.config.get("record_full_io", True)) else {},
            "generated_at": now_iso(),
        }


def run_semantic_validation(
    plan: InjectionPlanCandidate,
    trace: ExecutionTrace,
    *,
    original_file_text: str,
    updated_file_text: str,
    config_path: str | None = None,
) -> dict[str, Any]:
    try:
        validator = SemanticInjectionValidator(config_path=config_path)
        return validator.validate(
            plan,
            trace,
            original_file_text=original_file_text,
            updated_file_text=updated_file_text,
        )
    except Exception as exc:
        return _failed_result(
            reason="semantic validation crashed; deterministic executor result is preserved",
            issues=[str(exc)],
        )

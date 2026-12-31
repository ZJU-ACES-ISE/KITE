from __future__ import annotations

from copy import deepcopy
from typing import Any

from openai import OpenAI
from pydantic import BaseModel, ConfigDict

from agent.common import compact_prompt_value, load_agent_config, resolve_openai_api_key

from .prompt_compaction import compact_gate_feedback, compact_suite_memory
from .types import TesterCase
from .structured_generation import extract_single_json_object, request_structured_generation


class VariantDraft(BaseModel):
    model_config = ConfigDict(extra="forbid")
    rationale: str = ""
    test_file_path: str
    test_class_name: str
    test_source: str
    target_test_selector: str = ""
    expected_kill_signal: str = ""


class VariantDraftResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")
    should_accept: bool = True
    rationale: str = ""
    candidate: VariantDraft | None = None


VARIANT_SYSTEM_PROMPT = """You are the tester variant strengthening agent.

You receive:
- one fixed-version target method
- one injected bug mechanism summary
- one local code patch summary
- one structured trigger recipe describing how to hit the patched branch
- one working baseline test candidate or the previous strengthened candidate
- the most recent fixed-side and injected-side execution feedback
- the current variant episode memory when episode repair mode is enabled
- the suite-level memory summarizing previously killed injected variants

Your task is to strengthen the test so that:
- it still passes on the FIXED workspace
- it fails on the INJECTED workspace

Rules:
- Always preserve fixed-side correctness.
- Prefer minimal, targeted changes to the existing test candidate.
- If generation_mode is repair_strengthened_candidate, repair the current candidate using variant_episode_memory instead of starting over.
- Never reintroduce forbidden symbols, unavailable APIs, or assertion expectations already contradicted by fixed-side feedback in variant_episode_memory.
- Before writing assertions, make sure the candidate input shape actually enters the patched path described by the trigger recipe.
- If the previous round failed on FIXED, repair the fixed-side semantic misunderstanding first.
- Treat fixed_feedback.failure_summary and expected_actual_pairs as the ground truth for fixed-side behavior. If FIXED says expected X but was Y, the next candidate must use Y as the fixed expectation unless the input shape is intentionally changed.
- If the previous round passed FIXED but also passed INJECTED, keep the fixed-valid assertions and change the input shape to hit the local patch harder instead of weakening the assertion.
- If suite_memory says prior plans were already killed, preserve those tests and only append or tighten the minimum code needed for the current plan.
- If synthetic_variant_pool_focus is present, treat the listed focus variants as the current survivor batch. Prefer one candidate that can kill multiple focus variants in the same round, but never at the cost of breaking FIXED.
- If synthetic_variant_pool_focus is present, treat each listed survivor as an explicit repair target. Use previous_feedback.pooled_focus_feedback and suite_memory.surviving_plan_ids to see which survivors were already examined, which ones remain live, and which failure signals are still strongest. Keep the candidate focused on the highest-priority survivors instead of broadening blindly.
- If scheduler_state is present, follow its current mode. In expand mode, broaden input coverage carefully. In repair mode, keep the file stable and repair the last candidate using fixed-side and pooled variant feedback. In stabilize mode, preserve the strongest existing candidate and only make minimal edits.
- Use exact observable assertions: option presence, option value, args length/order/content, or exact exception expectation.
- When a canonical suite contract is provided, keep editing the same test file and the same test class. Do not rename the file, do not create a second test file, and prefer adding one focused test method or tightening one assertion inside the existing file.
- The generated candidate must remain a valid test file for this repository's existing framework/style.
- Return exactly one JSON object matching the schema.
"""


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


def _variant_model_payload(trace_payload: dict[str, Any]) -> dict[str, Any]:
    payload = deepcopy(trace_payload)
    payload["previous_feedback"] = compact_gate_feedback(
        dict(payload.get("previous_feedback") or {}),
        stage="variant_strengthening",
    )
    episode_memory = dict(payload.get("variant_episode_memory") or {})
    episode_memory.pop("current_candidate_source", None)
    episode_memory.pop("unresolved_feedback", None)
    episode_memory.pop("last_gate_feedback", None)
    payload["variant_episode_memory"] = episode_memory
    payload["suite_memory"] = compact_suite_memory(dict(payload.get("suite_memory") or {}))
    return compact_prompt_value(payload)


class TesterVariantAgent:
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
        round_index: int,
        generation_mode: str,
        candidate_source: str,
        previous_feedback: dict[str, Any] | None = None,
        variant_episode_memory: dict[str, Any] | None = None,
        suite_memory: dict[str, Any] | None = None,
        locked_test_file_path: str = "",
        locked_test_class_name: str = "",
        locked_test_selector: str = "",
        synthetic_focus_batch: list[dict[str, Any]] | None = None,
        scheduler_state: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        target = tester_case.target_handle
        related_tests = []
        for item in tester_case.related_tests[:3]:
            related_tests.append(
                {
                    "file_path": item.file_path,
                    "class_name": item.class_name,
                    "method_signature": item.method_signature,
                    "snippet_text": item.snippet_text[:1800],
                }
            )
        payload = {
            "task": "tester_variant_strengthening",
            "round_index": int(round_index),
            "generation_mode": str(generation_mode or "strengthen_existing_suite"),
            "variant_contract": {
                "max_rounds": int((scheduler_state or {}).get("max_rounds_upper_bound") or 5),
                "accept_condition": [
                    "fixed_compile_pass",
                    "fixed_test_pass",
                    "new_effective_kill_or_injected_test_fail",
                ],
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
            "mechanism_summary": tester_case.mechanism_summary,
            "behavior_delta": tester_case.behavior_delta,
            "local_patch_summary": tester_case.local_patch_summary.to_dict() if tester_case.local_patch_summary else None,
            "trigger_recipe": tester_case.trigger_recipe.to_dict() if tester_case.trigger_recipe else None,
            "current_candidate_source": candidate_source,
            "related_tests": related_tests,
            "previous_feedback": dict(previous_feedback or {}),
            "variant_episode_memory": dict(variant_episode_memory or {}),
            "suite_memory": dict(suite_memory or {}),
        }
        if synthetic_focus_batch:
            payload["synthetic_variant_pool_focus"] = [dict(item) for item in list(synthetic_focus_batch or []) if isinstance(item, dict)]
        if scheduler_state:
            payload["scheduler_state"] = dict(scheduler_state or {})
        if locked_test_file_path or locked_test_class_name or locked_test_selector:
            payload["canonical_suite_contract"] = {
                "test_file_path": locked_test_file_path,
                "test_class_name": locked_test_class_name,
                "test_selector": locked_test_selector,
            }
        return payload

    def generate(
        self,
        tester_case: TesterCase,
        *,
        round_index: int,
        candidate_source: str,
        generation_mode: str = "strengthen_existing_suite",
        previous_feedback: dict[str, Any] | None = None,
        variant_episode_memory: dict[str, Any] | None = None,
        suite_memory: dict[str, Any] | None = None,
        locked_test_file_path: str = "",
        locked_test_class_name: str = "",
        locked_test_selector: str = "",
        synthetic_focus_batch: list[dict[str, Any]] | None = None,
        scheduler_state: dict[str, Any] | None = None,
    ) -> tuple[VariantDraftResponse, dict[str, Any]]:
        client, config, api_key_source = self._openai_client()
        trace_payload = self._build_payload(
            tester_case,
            round_index=round_index,
            generation_mode=generation_mode,
            candidate_source=candidate_source,
            previous_feedback=previous_feedback,
            variant_episode_memory=variant_episode_memory,
            suite_memory=suite_memory,
            locked_test_file_path=locked_test_file_path,
            locked_test_class_name=locked_test_class_name,
            locked_test_selector=locked_test_selector,
            synthetic_focus_batch=synthetic_focus_batch,
            scheduler_state=scheduler_state,
        )
        payload = _variant_model_payload(trace_payload)
        response, meta = request_structured_generation(
            client=client, config=config, api_key_source=api_key_source,
            response_model=VariantDraftResponse, system_prompt=VARIANT_SYSTEM_PROMPT,
            payload=payload, trace_payload=trace_payload,
            failure_label="tester_variant_agent",
        )
        return response, meta

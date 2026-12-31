from __future__ import annotations

import json
from typing import Any

from openai import OpenAI
from pydantic import ConfigDict, BaseModel, Field

from agent.common import load_agent_config, resolve_openai_api_key

from agent.structured_output import extract_single_json_object, request_structured_generation

from .types import TesterCase


class MutationDraft(BaseModel):
    model_config = ConfigDict(extra="forbid")
    rationale: str = ""
    test_file_path: str
    test_class_name: str
    test_source: str
    focused_test_method_name: str = ""
    target_test_selector: str = ""
    expected_mutation_gain: str = ""
    selected_action_family: str = ""
    target_mutant_ids: list[str] = Field(default_factory=list)
    expected_observable_delta: str = ""
    focus_summary: str = ""
    selected_repair_guideline_id: str = ""
    selected_repair_guideline_reason: str = ""


class MutationDraftResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")
    should_accept: bool = True
    rationale: str = ""
    candidate: MutationDraft | None = None


MUTATION_SYSTEM_PROMPT = """You are the tester mutation-guided strengthening agent.

You receive:
- one fixed-version target method
- the current canonical unit test candidate
- mutation feedback for that candidate, especially surviving or uncovered mutants
- the previous fixed-side compile/test feedback
- compact repair memory from prior mutation-guided rounds
- a small amount of local repository context

Your task is to strengthen the SAME canonical test file on the FIXED repository only.

Primary objective:
- increase mutation score by killing surviving mutants or covering uncovered mutants

Hard acceptance constraints:
- the candidate must still compile on FIXED
- the candidate must still pass on FIXED

Rules:
- Work only against the fixed repository.
- Optimize only for fixed-side executability and mutation-guided fault detection.
- Do not optimize for whether the suite would fail on a buggy version; real-bug fixed/buggy evaluation is external and out of loop.
- Keep editing the same test file and the same test class unless the current file shape is structurally invalid.
- You must obey canonical_suite_contract exactly: keep the returned test file path and test class name identical to the locked canonical suite.
- Treat this as an iterative suite-building process: if the updated suite stays FIXED-green, it becomes the next canonical suite for the following round.
- Prefer extending or repairing the current candidate instead of starting over, and preserve previously useful tests unless they are structurally invalid.
- Attack exactly ONE survivor hotspot per round.
- Choose exactly ONE mutation family from attack_contract.candidate_families per round. Do not mix multiple behavior families in one candidate.
- In attack rounds, append AT MOST ONE new focused test method inside the same test class.
- In repair rounds, do not add more methods; repair the focused method you added for the same survivor focus.
- If batch_generation_contract is present, generate one distinct focused test method for this batch slot and do not reuse any name listed in existing_batch_method_names.
- Prefer adding one narrowly targeted new test method over weakening or rewriting existing passing methods.
- Treat survivor_focus as the current attack target. The current suite failed to detect those mutants; write or repair tests specifically to expose their wrong behavior.
- If generation_mode indicates repair for the same survivor focus, preserve the newly added focused methods and only fix the compile/runtime/assertion problems that blocked them.
- Use target_method_summary as the primary semantic guide for purpose, input format, and observable behavior.
- Treat mutation_feedback.mutation_feedback_entries as the paper-like mutant-entry set. Use those entries first, then use hotspot/family summaries only as secondary guidance.
- Do not add generic regression tests unrelated to survivor_focus.focus_mutant_ids.
- Each newly added focused test must target one concrete wrong behavior and use exact assertions tied to that behavior.
- If survivor_focus contains both state-reset and branch-routing hints, choose the single stronger family for this round rather than mixing both in one method.
- Use mutation_feedback.top_live_mutants and focus_hints to decide whether to change input shape or to tighten assertions.
- Use mutation_feedback.live_hotspots, live_operator_counts, and suggested_test_actions to choose one or two concrete survivor families to attack in this round.
- If a mutant is uncovered, first change inputs or call order so the target branch is executed.
- If a mutant is live, keep the execution path but strengthen exact observable assertions.
- In repair rounds, treat repair_case_set.failed_cases as the explicit failed-test set F for the newly added focused methods. Repair the highest-priority failing case first and avoid rewriting unrelated passing methods.
- selected_action_family must match one family listed in attack_contract.candidate_families when that list is non-empty.
- target_mutant_ids must be a subset of attack_contract.focus_mutant_ids and should normally stay within the chosen family.
- focused_test_method_name should be the name of the newly added focused test method in attack rounds, or the repaired focused method in repair rounds.
- expected_observable_delta must say what the FIXED suite should observe and what the targeted mutant family would likely change.
- focus_summary must explain in one or two sentences why this candidate is aimed at the chosen mutant family rather than the other live families.
- In repair rounds, select exactly one guideline from mutgen_repair_contract.all_guidelines and repair according to that guideline only.
- selected_repair_guideline_id must match the chosen guideline when generation_mode indicates repair.
- selected_repair_guideline_reason must briefly justify why that guideline fits the current failure.
- Never reintroduce forbidden symbols or compile-failing APIs from previous_feedback or mutation_episode_memory.
- Treat fixed-side observed behavior as ground truth.
- Mutation score improvement is a round-level optimization target, not a hard per-candidate admission gate.
- Return exactly one JSON object matching the schema.
"""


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


class TesterMutationAgent:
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
        fixed_feedback = dict(payload.get("fixed_feedback") or {})
        merged_feedback = dict(fixed_feedback or payload)
        return {
            "failed_cases": list(merged_feedback.get("failure_summary") or [])[:4],
            "compile_error_summary": list(merged_feedback.get("compile_error_summary") or [])[:8],
            "forbidden_symbols": list(merged_feedback.get("forbidden_symbols") or [])[:12],
            "selected_guideline": dict(merged_feedback.get("mutgen_repair_contract") or {}),
        }

    def _build_payload(
        self,
        tester_case: TesterCase,
        *,
        round_index: int,
        generation_mode: str,
        current_candidate_source: str,
        mutation_feedback: dict[str, Any] | None = None,
        previous_feedback: dict[str, Any] | None = None,
        mutation_episode_memory: dict[str, Any] | None = None,
        survivor_focus: dict[str, Any] | None = None,
        locked_test_file_path: str = "",
        locked_test_class_name: str = "",
        locked_test_selector: str = "",
        batch_slot_index: int = 1,
        batch_size: int = 1,
        existing_batch_method_names: list[str] | None = None,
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
        sibling_methods = []
        for item in tester_case.sibling_methods[:3]:
            sibling_methods.append(
                {
                    "file_path": item.file_path,
                    "method_signature": item.method_signature,
                    "snippet_text": item.snippet_text[:1600],
                }
            )
        attack_contract = self._build_attack_contract(dict(survivor_focus or {}))
        payload = {
            "task": "tester_mutation_guided_strengthening",
            "round_index": int(round_index),
            "generation_mode": str(generation_mode or "strengthen_existing_suite"),
            "optimization_contract": {
                "internal_objective": "mutation_score_improvement_only",
                "external_real_bug_evaluation_is_out_of_loop": True,
                "must_ignore_buggy_side_considerations": True,
            },
            "mutation_contract": {
                "max_rounds": int((mutation_episode_memory or {}).get("max_rounds") or 4),
                "accept_condition": [
                    "fixed_compile_pass",
                    "fixed_test_pass",
                ],
                "iteration_policy": [
                    "fixed_green_candidate_becomes_next_canonical_suite",
                    "mutation_gain_guides_next_round_and_stopping_only",
                ],
            },
            "suite_strategy": {
                "same_file_required": True,
                "same_class_required": True,
                "may_append_new_test_methods": True,
                "prefer_preserving_existing_green_methods": True,
                "must_obey_canonical_suite_contract": True,
            },
            "attack_budget": {
                "max_hotspots_per_round": 1,
                "max_new_test_methods_per_round": 1,
                "repair_rounds_add_no_new_methods": True,
                "max_focus_mutant_ids": 3,
            },
            "batch_generation_contract": {
                "slot_index": int(batch_slot_index),
                "batch_size": int(max(batch_size, 1)),
                "must_return_one_distinct_focused_method": True,
                "existing_batch_method_names": [str(item) for item in list(existing_batch_method_names or []) if str(item).strip()],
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
                "start_line": target.start_line,
                "end_line": target.end_line,
            },
            "current_candidate_source": current_candidate_source,
            "current_test_method_inventory": [
                selector.split("::", 1)[1]
                for selector in self._infer_selectors_from_source(current_candidate_source, locked_test_class_name or target.class_name)
                if "::" in selector
            ],
            "mutation_feedback": dict(mutation_feedback or {}),
            "promptmut_components": {
                "desc": tester_case.target_method_summary,
                "src": tester_case.target_method_source_no_comments,
                "R": dict(mutation_feedback or {}),
            },
            "survivor_focus": dict(survivor_focus or {}),
            "attack_contract": attack_contract,
            "previous_feedback": dict(previous_feedback or {}),
            "repair_case_set": self._build_repair_case_set(previous_feedback),
            "mutgen_repair_contract": dict((previous_feedback or {}).get("mutgen_repair_contract") or {}),
            "mutation_episode_memory": dict(mutation_episode_memory or {}),
            "related_tests": related_tests,
            "sibling_methods": sibling_methods,
        }
        if locked_test_file_path or locked_test_class_name or locked_test_selector:
            payload["canonical_suite_contract"] = {
                "test_file_path": locked_test_file_path,
                "test_class_name": locked_test_class_name,
                "test_selector": locked_test_selector,
                "may_append_new_test_methods": True,
            }
        return payload

    @staticmethod
    def _compact(text: str) -> str:
        return " ".join(str(text or "").split()).strip()

    @classmethod
    def _focus_family_for_mutant(cls, mutant: dict[str, Any]) -> str:
        hint = cls._compact(str(mutant.get("mutant_hint") or ""))
        operator = str(mutant.get("operator") or "").strip().upper()
        if "@init()" in hint or "init();" in hint or "tokens.clear()" in hint or "currentOption = null" in hint:
            return "state_reset_or_reinitialization"
        if 'token.startsWith("--")' in hint:
            return "double_hyphen_long_option_routing"
        if '"-".equals(token)' in hint:
            return "single_hyphen_literal_preservation"
        if 'token.startsWith("-")' in hint:
            return "hyphen_prefixed_token_routing"
        if operator == "STD":
            return "state_update_or_cleanup_side_effect"
        if operator == "COR":
            return "branch_routing_or_condition_guard"
        if operator == "LVR":
            return "literal_or_boolean_guard"
        return "other_live_mutant_family"

    @staticmethod
    def _family_instruction(family: str) -> str:
        instructions = {
            "state_reset_or_reinitialization": "Reuse the same parser/object across at least two invocations and assert that the second invocation does not inherit stale state.",
            "double_hyphen_long_option_routing": "Use a double-hyphen long option input and assert exact option recognition and attached value parsing.",
            "single_hyphen_literal_preservation": "Use a literal single hyphen input and assert that it remains an argument instead of being re-routed as an option token.",
            "hyphen_prefixed_token_routing": "Contrast hyphen-prefixed tokens that should be treated differently and assert exact option/arg routing.",
            "state_update_or_cleanup_side_effect": "Expose a missing side effect by asserting exact post-state rather than only coarse success.",
            "branch_routing_or_condition_guard": "Drive both sides of the guard with contrasting inputs and assert the exact routed outcome.",
            "literal_or_boolean_guard": "Assert the exact boolean-controlled outcome rather than only non-null or no-exception behavior.",
            "other_live_mutant_family": "Choose one precise observable effect for the focused mutant and write assertions that isolate it.",
        }
        return instructions.get(family, instructions["other_live_mutant_family"])

    @classmethod
    def _build_attack_contract(cls, survivor_focus: dict[str, Any]) -> dict[str, Any]:
        focus_mutants = list(survivor_focus.get("focus_mutants") or [])
        focus_ids = [str(item.get("mut_id") or "") for item in focus_mutants if str(item.get("mut_id") or "").strip()]
        grouped: dict[str, dict[str, Any]] = {}
        for mutant in focus_mutants:
            family = cls._focus_family_for_mutant(mutant)
            entry = grouped.setdefault(
                family,
                {
                    "family": family,
                    "mutant_ids": [],
                    "operators": [],
                    "hotspots": [],
                    "mutant_hints": [],
                    "instruction": cls._family_instruction(family),
                },
            )
            mut_id = str(mutant.get("mut_id") or "").strip()
            if mut_id and mut_id not in entry["mutant_ids"]:
                entry["mutant_ids"].append(mut_id)
            operator = str(mutant.get("operator") or "").strip()
            if operator and operator not in entry["operators"]:
                entry["operators"].append(operator)
            hotspot = str(mutant.get("hotspot") or "").strip()
            if hotspot and hotspot not in entry["hotspots"]:
                entry["hotspots"].append(hotspot)
            hint = cls._compact(str(mutant.get("mutant_hint") or ""))
            if hint and hint not in entry["mutant_hints"]:
                entry["mutant_hints"].append(hint[:240])
        candidate_families = sorted(
            grouped.values(),
            key=lambda item: (-len(item.get("mutant_ids") or []), str(item.get("family") or "")),
        )
        recommended_family = str(candidate_families[0].get("family") or "") if candidate_families else ""
        return {
            "focus_hotspot": str(survivor_focus.get("focus_hotspot") or ""),
            "focus_mutant_ids": focus_ids,
            "must_choose_one_family": True,
            "max_new_test_methods": 1,
            "recommended_family": recommended_family,
            "candidate_families": candidate_families,
            "round_objective": "Choose one candidate family, keep the suite FIXED-green, and express one observable difference that should kill that family.",
        }

    @staticmethod
    def _infer_selectors_from_source(source: str, class_name: str) -> list[str]:
        import re

        methods: list[str] = []
        patterns = [
            r'public\s+void\s+(test[A-Za-z0-9_]*)\s*\(',
            r'@Test(?:\s*\([^)]*\))?\s*(?:public\s+)?void\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(',
        ]
        for pattern in patterns:
            for match in re.finditer(pattern, str(source or ''), flags=re.MULTILINE):
                name = str(match.group(1) or '')
                if name and name not in methods:
                    methods.append(name)
        if class_name and methods:
            return [f"{class_name}::{name}" for name in methods]
        return []

    def generate(
        self,
        tester_case: TesterCase,
        *,
        round_index: int,
        generation_mode: str,
        current_candidate_source: str,
        mutation_feedback: dict[str, Any] | None = None,
        previous_feedback: dict[str, Any] | None = None,
        mutation_episode_memory: dict[str, Any] | None = None,
        survivor_focus: dict[str, Any] | None = None,
        locked_test_file_path: str = "",
        locked_test_class_name: str = "",
        locked_test_selector: str = "",
        batch_slot_index: int = 1,
        batch_size: int = 1,
        existing_batch_method_names: list[str] | None = None,
    ) -> tuple[MutationDraftResponse, dict[str, Any]]:
        client, config, api_key_source = self._openai_client()
        payload = self._build_payload(
            tester_case,
            round_index=round_index,
            generation_mode=generation_mode,
            current_candidate_source=current_candidate_source,
            mutation_feedback=mutation_feedback,
            previous_feedback=previous_feedback,
            mutation_episode_memory=mutation_episode_memory,
            survivor_focus=survivor_focus,
            locked_test_file_path=locked_test_file_path,
            locked_test_class_name=locked_test_class_name,
            locked_test_selector=locked_test_selector,
            batch_slot_index=batch_slot_index,
            batch_size=batch_size,
            existing_batch_method_names=existing_batch_method_names,
        )
        return request_structured_generation(
            client=client, config=config, api_key_source=api_key_source,
            response_model=MutationDraftResponse, system_prompt=MUTATION_SYSTEM_PROMPT,
            payload=payload, trace_payload=payload,
            failure_label="tester_mutation_agent",
            allow_context_request=False,
        )

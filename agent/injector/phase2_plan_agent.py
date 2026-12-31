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
    resolve_max_retries,
    resolve_openai_api_key,
    prefer_chat_completions,
)
from skill_library_v2.common import add_token_usage, compact_ws, empty_token_usage, normalize_token_usage

from .phase2_types import (
    BehaviorDelta,
    BehaviorProbe,
    InjectionPlanCandidate,
    MechanismIntent,
    PlanAnchor,
    PlanDiff,
    SkillCandidateAggregate,
    SkillContextSnapshot,
)
from .structural_types import StructuralPhase1Result, TargetForestView


class AgentAnchorCandidate(BaseModel):
    view_id: str
    view_kind: str
    anchor_sig: str
    target_forest_sig: str
    statement_line: int = 0
    statement_ordinal: int = 0
    search_policy: str = ""
    uniqueness_status: str = ""
    line_text: str = ""
    normalized_line_text: str = ""
    source_summary: str = ""


class AgentAnchorHint(BaseModel):
    anchor_view_id: str = ""
    view_kind: str = ""
    anchor_sig: str = ""
    statement_line: int = 0
    statement_ordinal: int = 0
    source_quote: str = ""
    reason: str = ""


class Phase2ValueAssessment(BaseModel):
    should_generate: bool
    value_score: float = 0.0
    rationale: str = ""
    suggested_mechanism_families: list[str] = Field(default_factory=list)
    promising_edit_regions: list[str] = Field(default_factory=list)
    risk_notes: list[str] = Field(default_factory=list)


class AgentDraftDiff(BaseModel):
    before: str
    after: str
    rationale: str = ""
    approx_line: int = 0
    context_hint: str = ""
    anchor_hint: AgentAnchorHint | None = None


class AgentDraftPlan(BaseModel):
    rationale: str = ""
    mechanism_family: str = ""
    mechanism_subtype: str = ""
    mechanism_summary: str = ""
    expected_behavior_shift: str = ""
    confidence: float = 0.0
    evidence_unit_ids: list[str] = Field(default_factory=list)
    diffs: list[AgentDraftDiff] = Field(default_factory=list)
    inferred_test_selector: str = ""
    inferred_observation: str = ""
    behavior_before_value: str = ""
    behavior_after_value: str = ""
    constraints: dict[str, Any] = Field(default_factory=dict)
    risk_notes: list[str] = Field(default_factory=list)


class AgentPlanDraftResponse(BaseModel):
    should_generate: bool
    rationale: str = ""
    candidate_plans: list[AgentDraftPlan] = Field(default_factory=list)


PHASE2_VALUE_SYSTEM_PROMPT = """You are the injector Phase 2 value assessor.

You receive:
- one fixed-version target method
- one candidate mechanism brief derived from a selected skill
- one bounded set of local context snippets
- one hard execution contract

Your task is only to decide whether generating an injection plan is worthwhile.

Rules:
- Only reason over the fixed repository content you are given.
- Prefer conservative rejection over speculative plan generation.
- The final edit must stay inside one target method.
- The plan may be single-step or multi-step, but it must remain a local method rewrite.
- Reject when the skill evidence and target method do not align tightly enough.
- Reject when the target method looks structurally unsuitable for a meaningful bug injection.
- You may mention promising edit regions or mechanism families, but do not generate the plan yet.
- Return exactly one JSON object matching the schema.
"""


PHASE2_PLAN_SYSTEM_PROMPT = """You are the injector Phase 2 agent planner.

You receive:
- one fixed-version target method
- one candidate mechanism brief derived from a selected skill
- a small set of local context snippets
- one hard execution contract

Your task is to draft one or more candidate injection plans for this one target method.

Rules:
- Work only within the target method.
- You are not limited to one diff. A plan may contain multiple local diffs when needed.
- Multiple local diffs are allowed when they cooperate to realize one grounded bug mechanism inside the target method.
- Do not require any cross-file or cross-method edit.
- `before` should be copied exactly from the target method source whenever possible.
- `after` should be a plausible buggy rewrite of that exact snippet.
- Compile-aware hard rules: do not introduce new imports, do not introduce new unqualified types that are not already visible in the target method/file, do not add new helper classes such as Iterator unless already used/imported, and do not change constructor argument counts unless the same arity is already observed in the fixed target method.
- Prefer edits that reuse existing variables, calls, constructors, and in-scope types from the provided fixed method.
- Avoid overlapping or contradictory diffs inside the same plan.
- The selected skill already passed deterministic pooling and ranking. Do not re-audit whether the skill is globally worthwhile.
- Try to produce at least one local plan when a plausible local rewrite exists. Return `should_generate=false` only when no concrete in-method edit can be grounded.
- Prefer grounded local source edits that can be stably localized and applied within the target method.
- Small local structure changes are allowed when they help realize the mechanism.
- Use `approx_line` and `context_hint` to localize each diff inside the target method.
- If you provide `anchor_hint`, treat it as optional supplemental evidence rather than as a requirement.
- If you cannot produce a safe plan, return `should_generate=false`.
- Return exactly one JSON object matching the schema.
"""


def _stable_id(prefix: str, *parts: Any) -> str:
    material = "||".join(compact_ws(str(part)) for part in parts if part is not None)
    digest = __import__("hashlib").sha1(material.encode("utf-8")).hexdigest()[:12]
    return f"{prefix}:{digest}"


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


def _statement_line(view: TargetForestView) -> int:
    try:
        return int((view.build_meta or {}).get("statement_line") or 0)
    except (TypeError, ValueError):
        return 0


def _view_anchor_sig(view: TargetForestView) -> str:
    anchor_sig = str((view.build_meta or {}).get("anchor_sig") or "").strip()
    if anchor_sig:
        return anchor_sig
    if view.forest.anchors:
        return str(view.forest.anchors[0].anchor_sig or "").strip()
    return ""


def _statement_ordinals(target_forests: list[TargetForestView]) -> dict[str, int]:
    grouped: dict[tuple[str, str], list[TargetForestView]] = {}
    for view in target_forests:
        anchor_sig = _view_anchor_sig(view)
        if not anchor_sig:
            continue
        grouped.setdefault((view.view_kind, anchor_sig), []).append(view)
    result: dict[str, int] = {}
    for views in grouped.values():
        views.sort(key=lambda item: (_statement_line(item), item.view_id))
        for index, view in enumerate(views, start=1):
            result[view.view_id] = index
    return result


def _numbered_source(source: str) -> str:
    lines = str(source or "").replace("\r\n", "\n").replace("\r", "\n").split("\n")
    width = max(3, len(str(len(lines))))
    return "\n".join(f"{index:>{width}}| {line}" for index, line in enumerate(lines, start=1))


def _trimmed_snippet(text: str, *, max_chars: int = 2200) -> str:
    snippet = str(text or "")
    if len(snippet) <= max_chars:
        return snippet
    return snippet[: max_chars - 3].rstrip() + "..."


def _build_anchor_catalog(phase1_result: StructuralPhase1Result) -> list[AgentAnchorCandidate]:
    anchors: list[AgentAnchorCandidate] = []
    seen: set[str] = set()
    ordinal_lookup = _statement_ordinals(phase1_result.target_forests)
    for view in phase1_result.target_forests:
        build_meta = dict(view.build_meta or {})
        view_kind = str(view.view_kind or "")
        if view_kind not in {"statement_centered", "expression_centered"}:
            continue
        anchor_sig = str(build_meta.get("anchor_sig") or "").strip()
        if not anchor_sig:
            continue
        line_text = str(build_meta.get("source_line_text") or "").strip()
        normalized_line_text = compact_ws(line_text)
        if not normalized_line_text:
            continue
        key = f"{view.view_id}::{normalized_line_text}"
        if key in seen:
            continue
        seen.add(key)
        anchors.append(
            AgentAnchorCandidate(
                view_id=str(view.view_id or ""),
                view_kind=view_kind,
                anchor_sig=anchor_sig,
                target_forest_sig=str(view.forest.forest_sig or ""),
                statement_line=int(build_meta.get("statement_line") or 0),
                statement_ordinal=int(ordinal_lookup.get(str(view.view_id or "")) or 0),
                search_policy="view_id_then_anchor_sig_then_statement_ordinal",
                uniqueness_status="unknown",
                line_text=line_text,
                normalized_line_text=normalized_line_text,
                source_summary=str(view.source_summary or ""),
            )
        )
    return anchors


def _build_mechanism_brief(aggregate: SkillCandidateAggregate) -> dict[str, Any]:
    skill_card = aggregate.skill_card
    return {
        "skill_id": aggregate.skill_id,
        "skill_name": aggregate.skill_name,
        "focus_keywords": list(skill_card.focus_keywords) if skill_card is not None else [],
        "applicability_summary": str(skill_card.applicability_summary or "") if skill_card is not None else "",
        "mechanism_summary": str(skill_card.bug_mechanism_summary or "") if skill_card is not None else "",
        "injection_intent": str(skill_card.injection_intent_summary or "") if skill_card is not None else "",
        "expected_failure_signal": str(skill_card.expected_failure_signal or "") if skill_card is not None else "",
        "retrieval_rationale": str(aggregate.selection_reason or ""),
    }


def _context_priority(item_role: str) -> tuple[int, str]:
    priority = {
        "sibling_method": 1,
        "relevant_test": 2,
    }
    return priority.get(str(item_role or ""), 9), str(item_role or "")


def _build_context_snippets(context_snapshot: SkillContextSnapshot) -> list[dict[str, Any]]:
    snippets: list[dict[str, Any]] = []
    for item in sorted(context_snapshot.context_items, key=lambda unit: _context_priority(unit.role)):
        if item.role == "target_method":
            continue
        snippets.append(
            {
                "role": item.role,
                "file_path": item.file_path,
                "class_name": item.class_name,
                "method_signature": item.method_signature,
                "start_line": item.start_line,
                "end_line": item.end_line,
                "snippet_text": _trimmed_snippet(item.snippet_text),
            }
        )
    return snippets


def _adapt_plan_payload(target_handle, request_payload):
    return request_payload


def _build_request_payload(
    phase1_result: StructuralPhase1Result,
    aggregate: SkillCandidateAggregate,
    context_snapshot: SkillContextSnapshot,
) -> dict[str, Any]:
    target_handle = phase1_result.target_handle
    payload = {
        "target_method": {
            "class_name": target_handle.class_name,
            "method_signature": target_handle.method_signature,
            "file_path": target_handle.file_path,
            "start_line": target_handle.start_line,
            "end_line": target_handle.end_line,
            "numbered_method_source": _numbered_source(str(target_handle.method_source or "")),
        },
        "mechanism_brief": _build_mechanism_brief(aggregate),
        "context_snippets": _build_context_snippets(context_snapshot),
    }
    return _adapt_plan_payload(target_handle, payload)


def _line_number_from_offset(text: str, offset: int) -> int:
    return str(text[:offset]).count("\n") + 1


def _occurrence_lines(text: str, needle: str) -> list[int]:
    haystack = str(text or "")
    target = str(needle or "")
    if not target:
        return []
    lines: list[int] = []
    cursor = 0
    while True:
        index = haystack.find(target, cursor)
        if index < 0:
            break
        lines.append(_line_number_from_offset(haystack, index))
        cursor = index + 1
    return lines


def _normalize_snippet(text: str) -> str:
    return compact_ws(str(text or ""))


def _pick_anchor_candidate(
    draft_diff: AgentDraftDiff,
    *,
    anchor_catalog: list[AgentAnchorCandidate],
    method_source: str,
) -> tuple[AgentAnchorCandidate | None, dict[str, Any]]:
    hint = draft_diff.anchor_hint
    before_text = str(draft_diff.before or "")
    normalized_before = _normalize_snippet(before_text)
    normalized_context = _normalize_snippet(str(draft_diff.context_hint or ""))
    approx_line = int(draft_diff.approx_line or 0)
    occurrence_lines = _occurrence_lines(method_source, before_text)
    trace: dict[str, Any] = {
        "before_found": bool(occurrence_lines),
        "before_occurrence_lines": occurrence_lines,
        "approx_line": approx_line,
        "anchor_hint": hint.model_dump(mode="json") if hint is not None else {},
        "candidate_count": len(anchor_catalog),
    }
    if not occurrence_lines:
        trace["status"] = "rejected"
        trace["reason"] = "before_not_found_in_target_method"
        return None, trace

    scored: list[tuple[float, int, AgentAnchorCandidate, list[str]]] = []
    for candidate in anchor_catalog:
        score = 0.0
        reasons: list[str] = []
        if hint is not None:
            if hint.anchor_view_id and candidate.view_id == str(hint.anchor_view_id):
                score += 100.0
                reasons.append("anchor_view_id")
            if hint.anchor_sig and candidate.anchor_sig == str(hint.anchor_sig):
                score += 40.0
                reasons.append("anchor_sig")
            if hint.view_kind and candidate.view_kind == str(hint.view_kind):
                score += 8.0
                reasons.append("view_kind")
            if int(hint.statement_line or 0) > 0 and int(candidate.statement_line or 0) > 0:
                delta = abs(int(candidate.statement_line) - int(hint.statement_line))
                score += max(0.0, 14.0 - min(float(delta), 14.0))
                if delta == 0:
                    reasons.append("hint_statement_line")
            if int(hint.statement_ordinal or 0) > 0 and int(candidate.statement_ordinal or 0) == int(hint.statement_ordinal):
                score += 12.0
                reasons.append("statement_ordinal")

        if normalized_before and candidate.normalized_line_text == normalized_before:
            score += 60.0
            reasons.append("line_text_exact")
        elif normalized_before and candidate.normalized_line_text:
            if candidate.normalized_line_text in normalized_before or normalized_before in candidate.normalized_line_text:
                score += 24.0
                reasons.append("line_text_overlap")

        if normalized_context and candidate.normalized_line_text:
            if candidate.normalized_line_text in normalized_context or normalized_context in candidate.normalized_line_text:
                score += 14.0
                reasons.append("context_overlap")

        if approx_line > 0 and int(candidate.statement_line or 0) > 0:
            delta = abs(int(candidate.statement_line) - approx_line)
            score += max(0.0, 18.0 - min(float(delta) * 3.0, 18.0))
            if delta == 0:
                reasons.append("approx_line")

        if occurrence_lines and int(candidate.statement_line or 0) > 0:
            nearest_occurrence_delta = min(abs(int(candidate.statement_line) - line) for line in occurrence_lines)
            score += max(0.0, 30.0 - min(float(nearest_occurrence_delta) * 6.0, 30.0))
            if nearest_occurrence_delta == 0:
                reasons.append("before_occurrence_line")

        if candidate.view_kind == "statement_centered":
            score += 2.0
            reasons.append("statement_centered_bias")

        scored.append((score, -abs(int(candidate.statement_line or 0) - (occurrence_lines[0] if occurrence_lines else 0)), candidate, reasons))

    scored.sort(
        key=lambda item: (
            -item[0],
            item[1],
            int(item[2].statement_line or 0),
            item[2].view_id,
        )
    )
    if not scored:
        trace["status"] = "rejected"
        trace["reason"] = "anchor_catalog_empty"
        return None, trace

    best_score, _neg_distance, best_candidate, best_reasons = scored[0]
    trace["top_candidates"] = [
        {
            "view_id": item[2].view_id,
            "statement_line": item[2].statement_line,
            "statement_ordinal": item[2].statement_ordinal,
            "score": round(item[0], 4),
            "reasons": item[3],
        }
        for item in scored[:5]
    ]
    if len(occurrence_lines) > 1 and best_score < 35.0 and not (hint and str(hint.anchor_view_id or "").strip()):
        trace["status"] = "rejected"
        trace["reason"] = "ambiguous_repeated_before_without_strong_anchor_hint"
        return None, trace
    if best_score <= 0.0:
        trace["status"] = "rejected"
        trace["reason"] = "anchor_alignment_score_too_low"
        return None, trace

    trace["status"] = "selected"
    trace["selected_view_id"] = best_candidate.view_id
    trace["selected_reasons"] = best_reasons
    trace["selected_score"] = round(best_score, 4)
    return best_candidate, trace


class Phase2PlanAgentClient:
    def __init__(self, config_path: str | None = None) -> None:
        self.config = load_agent_config(config_path)
        self.provider = self._resolve_provider()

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
            max_retries=0,
        )
        return client, openai_config, api_key_source

    def _structured_request(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        response_model: type[Any],
        failure_label: str,
        fallback_schema_name: str,
    ) -> tuple[Any, dict[str, Any]]:
        client, openai_config, _api_key_source = self._openai_client()
        model = str(openai_config.get("model") or "gpt-4.1-mini")
        temperature = model_temperature(openai_config)
        usage_total = empty_token_usage()
        max_attempts = resolve_max_retries(self.config, default=3)
        provider_retry = ProviderRetryController(self.config)
        attempts: list[str] = []
        last_exc: Exception | None = None

        for attempt in range(1, max_attempts + 1):
            use_chat = self.provider == "right_codes_codex" or prefer_chat_completions(self.config) or attempt > 1
            try:
                provider_retry.before_call()
                if use_chat:
                    system_content = system_prompt + compact_json_schema_suffix(response_model)
                    completion = client.chat.completions.create(
                        model=model,
                        temperature=temperature,
                        **model_request_options(openai_config, api="chat"),
                        response_format={"type": "json_object"},
                        messages=[
                            {"role": "system", "content": system_content},
                            {"role": "user", "content": user_prompt},
                        ],
                    )
                    usage_total = add_token_usage(usage_total, normalize_token_usage(getattr(completion, "usage", None)))
                    payload = json.loads(_extract_json_object_text(_extract_message_text(completion)))
                    response = response_model.model_validate(payload)
                    return response, {
                        **usage_total,
                        "attempts": attempts + [f"chat.completions:{attempt}:ok"],
                        "max_retries": max_attempts,
                    }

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
                    raise RuntimeError(f"{failure_label} did not produce a structured response.")
                usage_total = add_token_usage(usage_total, normalize_token_usage(getattr(parsed, "usage", None)))
                return parsed.output_parsed, {
                    **usage_total,
                    "attempts": attempts + [f"responses.parse:{attempt}:ok"],
                    "max_retries": max_attempts,
                }
            except Exception as exc:
                if is_input_too_large_error(exc):
                    raise make_input_too_large_error(exc, failure_label=failure_label) from exc
                provider_delay = provider_retry.after_error(exc, attempt)
                last_exc = exc
                call_name = "chat.completions" if use_chat else "responses.parse"
                attempts.append(f"{call_name}:{attempt}:{type(exc).__name__}:{str(exc)[:160]}")
                if attempt < max_attempts:
                    time.sleep(min(2 ** (attempt - 1), 4) if provider_delay is None else provider_delay)
        raise RuntimeError(f"{failure_label}_empty_or_invalid_response:{attempts}") from last_exc

    def assess_value(
        self,
        request_payload: dict[str, Any],
    ) -> tuple[Phase2ValueAssessment, dict[str, Any]]:
        model_payload = compact_prompt_value(request_payload)
        user_prompt = (
            "Decide whether this skill-conditioned injection planning task is worth generating.\n"
            "Return one JSON object with a conservative structured decision.\n\n"
            + compact_json_dumps(model_payload)
        )
        response, usage = self._structured_request(
            system_prompt=PHASE2_VALUE_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            response_model=Phase2ValueAssessment,
            failure_label="phase2 value assessment",
            fallback_schema_name="Phase2ValueAssessment",
        )
        return response, {"usage": usage}

    def generate_plans(
        self,
        request_payload: dict[str, Any],
    ) -> tuple[AgentPlanDraftResponse, dict[str, Any]]:
        model_payload = compact_prompt_value(request_payload)
        user_prompt = (
            "Draft one or more candidate injection plans for this target method.\n"
            "Plans may use multiple local diffs, but they must stay inside the method.\n"
            "Return one JSON object only.\n\n"
            + compact_json_dumps(model_payload)
        )
        response, usage = self._structured_request(
            system_prompt=PHASE2_PLAN_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            response_model=AgentPlanDraftResponse,
            failure_label="phase2 plan generation",
            fallback_schema_name="AgentPlanDraftResponse",
        )
        return response, {"usage": usage}


def build_agent_plan_candidates(
    phase1_result: StructuralPhase1Result,
    aggregate: SkillCandidateAggregate,
    context_snapshot: SkillContextSnapshot,
    *,
    max_plans_per_skill: int = 1,
    config_path: str | None = None,
) -> tuple[list[InjectionPlanCandidate], dict[str, Any]]:
    effective_plan_limit = 1
    anchor_catalog = _build_anchor_catalog(phase1_result)
    request_payload = _build_request_payload(
        phase1_result,
        aggregate,
        context_snapshot,
    )
    client = Phase2PlanAgentClient(config_path)

    trace: dict[str, Any] = {
        "agent_provider": client.provider,
        "model": ((client.config.get("openai") or {}).get("model")),
        "temperature": model_temperature(client.config.get("openai") or {}),
        "generation_mode": "agent_draft_plans_only",
        "target_anchor_catalog_size_internal": len(anchor_catalog),
        "context_snippet_count": len(request_payload.get("context_snippets") or []),
        "request_payload": request_payload if bool(client.config.get("record_full_io", True)) else {},
    }
    request_payload["hard_contract"] = {
        "max_candidate_plans": effective_plan_limit,
        "compile_aware_constraints": {
            "must_compile_without_new_imports": True,
            "no_new_unqualified_types_unless_already_visible": True,
            "no_new_helper_types_requiring_imports": True,
            "preserve_constructor_arities_observed_in_target_method": True,
            "stay_inside_target_method": True,
        },
    }
    draft_response, plan_meta = client.generate_plans(request_payload)
    trace["plan_decision"] = draft_response.model_dump(mode="json")
    trace["plan_decision_meta"] = plan_meta

    if not draft_response.should_generate:
        return [], trace

    method_source = str(phase1_result.target_handle.method_source or "")
    anchor_lookup = {item.view_id: item for item in anchor_catalog}

    normalized_candidates: list[InjectionPlanCandidate] = []
    normalization_trace: list[dict[str, Any]] = []
    seen_plan_keys: set[str] = set()
    for plan_index, draft_plan in enumerate(draft_response.candidate_plans, start=1):
        if len(normalized_candidates) >= effective_plan_limit:
            break
        plan_trace: dict[str, Any] = {
            "candidate_index": plan_index,
            "mechanism_family": str(draft_plan.mechanism_family or ""),
            "mechanism_subtype": str(draft_plan.mechanism_subtype or ""),
            "raw_diff_count": len(draft_plan.diffs),
            "normalized_diffs": [],
            "skipped_diffs": [],
        }
        normalized_diffs: list[PlanDiff] = []
        seen_diff_locations: set[tuple[str, str, str]] = set()
        plan_invalid = False
        for diff_index, draft_diff in enumerate(draft_plan.diffs, start=1):
            before_text = str(draft_diff.before or "")
            after_text = str(draft_diff.after or "")
            if not before_text.strip():
                plan_trace["skipped_diffs"].append(
                    {"diff_index": diff_index, "reason": "missing_before_text"}
                )
                plan_invalid = True
                break
            if before_text == after_text:
                plan_trace["skipped_diffs"].append(
                    {"diff_index": diff_index, "reason": "no_op_diff"}
                )
                plan_invalid = True
                break

            anchor_candidate, anchor_trace = _pick_anchor_candidate(
                draft_diff,
                anchor_catalog=anchor_catalog,
                method_source=method_source,
            )
            if anchor_candidate is None:
                plan_trace["skipped_diffs"].append(
                    {
                        "diff_index": diff_index,
                        "reason": "anchor_normalization_failed",
                        "details": anchor_trace,
                    }
                )
                plan_invalid = True
                break

            location_key = (
                anchor_candidate.view_id,
                before_text,
                after_text,
            )
            if location_key in seen_diff_locations:
                plan_trace["skipped_diffs"].append(
                    {"diff_index": diff_index, "reason": "duplicate_diff_location"}
                )
                plan_invalid = True
                break
            seen_diff_locations.add(location_key)

            diff_id = _stable_id(
                "diff",
                phase1_result.target_handle.instance_id,
                phase1_result.target_handle.method_target_id,
                aggregate.skill_id,
                plan_index,
                diff_index,
                anchor_candidate.view_id,
                before_text,
                after_text,
            )
            normalized_diffs.append(
                PlanDiff(
                    diff_id=diff_id,
                    anchor=PlanAnchor(
                        view_id=anchor_candidate.view_id,
                        view_kind=anchor_candidate.view_kind,
                        anchor_sig=anchor_candidate.anchor_sig,
                        target_forest_sig=anchor_candidate.target_forest_sig,
                        statement_line=int(anchor_candidate.statement_line or 0),
                        statement_ordinal=max(int(anchor_candidate.statement_ordinal or 0), 1),
                        search_policy=anchor_candidate.search_policy or "view_id_then_anchor_sig_then_statement_ordinal",
                        uniqueness_status=anchor_candidate.uniqueness_status or "unknown",
                    ),
                    before=before_text,
                    after=after_text,
                )
            )
            plan_trace["normalized_diffs"].append(
                {
                    "diff_index": diff_index,
                    "diff_id": diff_id,
                    "selected_anchor_view_id": anchor_candidate.view_id,
                    "anchor_trace": anchor_trace,
                }
            )

        if plan_invalid:
            plan_trace["status"] = "skipped_invalid_diff_bundle"
            normalization_trace.append(plan_trace)
            continue

        if not normalized_diffs:
            plan_trace["status"] = "skipped_no_executable_diffs"
            normalization_trace.append(plan_trace)
            continue

        routed_ids = list(dict.fromkeys([aggregate.primary_unit_id, *aggregate.supporting_unit_ids]))
        allowed_ids = aggregate.skill_card.evidence_unit_ids if aggregate.skill_card else routed_ids
        evidence_unit_ids = [uid for uid in draft_plan.evidence_unit_ids if uid in allowed_ids]
        if not evidence_unit_ids:
            evidence_unit_ids = routed_ids

        plan_key = json.dumps(
            {
                "skill_id": aggregate.skill_id,
                "mechanism_family": str(draft_plan.mechanism_family or ""),
                "mechanism_subtype": str(draft_plan.mechanism_subtype or ""),
                "diffs": [(item.anchor.view_id, item.before, item.after) for item in normalized_diffs],
            },
            ensure_ascii=False,
            sort_keys=True,
        )
        if plan_key in seen_plan_keys:
            plan_trace["status"] = "skipped_duplicate_plan"
            normalization_trace.append(plan_trace)
            continue
        seen_plan_keys.add(plan_key)

        plan_id = _stable_id(
            "plan",
            phase1_result.target_handle.instance_id,
            phase1_result.target_handle.method_target_id,
            aggregate.skill_id,
            plan_index,
            draft_plan.mechanism_family,
            draft_plan.mechanism_subtype,
            *(item.diff_id for item in normalized_diffs),
        )
        candidate_trace = dict(trace)
        candidate_trace["normalization"] = plan_trace
        candidate_trace["draft_plan"] = draft_plan.model_dump(mode="json")

        normalized_candidates.append(
            InjectionPlanCandidate(
                plan_id=plan_id,
                skill_id=aggregate.skill_id,
                target_handle=phase1_result.target_handle,
                primary_unit_id=aggregate.primary_unit_id,
                supporting_unit_ids=list(aggregate.supporting_unit_ids),
                matched_view_ids=list(aggregate.matched_view_ids),
                mechanism_intent=MechanismIntent(
                    family=str(
                        draft_plan.mechanism_family
                        or (
                            list((aggregate.aggregation_breakdown or {}).get("pool_sources") or [])[0]
                            if list((aggregate.aggregation_breakdown or {}).get("pool_sources") or [])
                            else ""
                        )
                        or "agent_generated"
                    ),
                    subtype=str(draft_plan.mechanism_subtype or "local_method_rewrite"),
                    summary=str(draft_plan.mechanism_summary or ""),
                    expected_behavior_shift=str(draft_plan.expected_behavior_shift or ""),
                    rationale=str(draft_plan.rationale or draft_response.rationale or aggregate.selection_reason or ""),
                    evidence_unit_ids=[str(item) for item in evidence_unit_ids if str(item).strip()],
                    constraints=dict(draft_plan.constraints or {}),
                ),
                diffs=normalized_diffs,
                behavior_delta=BehaviorDelta(
                    probe=BehaviorProbe(
                        kind="agent_inferred",
                        selector=str(draft_plan.inferred_test_selector or ""),
                        observation=str(draft_plan.inferred_observation or ""),
                    ),
                    before_value=str(draft_plan.behavior_before_value or ""),
                    after_value=str(draft_plan.behavior_after_value or draft_plan.expected_behavior_shift or ""),
                ),
                confidence=float(draft_plan.confidence or aggregate.aggregated_score or 0.0),
                compiler_trace=candidate_trace,
            )
        )
        plan_trace["status"] = "accepted"
        plan_trace["plan_id"] = plan_id
        normalization_trace.append(plan_trace)

    trace["normalization_trace"] = normalization_trace
    return normalized_candidates, trace

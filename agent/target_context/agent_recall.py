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
from skill_library_v2.common import add_token_usage, empty_token_usage, normalize_token_usage

from .tool_runtime import build_tool_catalog, context_summary
from .types import TargetContextBase


RECALL_AGENT_SYSTEM_PROMPT = """You are the shared target-context recall planner.

You operate like a bounded repository-navigation agent with a memory-first retrieval protocol.

You receive:
- one fixed-version target method
- one compact semantic profile for the target method
- one compact structural summary for the target method
- one compact set of cross-class collaborator hints inferred from the fixed target file
- the current accumulated context collected so far
- one navigation memory state that tracks frontier handles, unresolved questions, candidate hypotheses, and prior tool outcomes
- one planner-bias block that tells you when graph-neighbor follow-up should be prioritized over broad retrieval
- recent retrieval history
- a catalog of allowed retrieval tools

Your job is to decide, round by round, whether more context is needed and which missing context units are still required.

Objective:
- collect enough fixed-only context so that a downstream injector or tester can understand the target method's local behavior, collaborators, and expected behavior
- prefer precise, high-value context over large noisy bundles
- stop once the currently accumulated context is sufficient
- express missing information as compact context needs before thinking about concrete tools

Hard constraints:
- fixed repository only
- never request buggy code, patch diffs, issue text, bug descriptions, or failure-trace metadata
- all retrieval must stay method-centric
- you may request multiple tools in one round, but keep the plan compact and non-redundant
- do not repeat the same request unless the prior rounds show a real remaining gap
- use the navigation memory to avoid exhausted regions and to prioritize unresolved questions
- when you have a concrete graph question, prefer inspect_graph_node or graph_subgoal_search over the legacy coarse graph walk
- use working-memory navigation tools to discover reusable seed nodes, prior retrieval trails, and recurring retrieval gaps
- if documentation context has not been collected yet, do not request expand_text_context without a viable text seed
- first declare the minimal context_needs; the runtime will try to satisfy them from accumulated context and working memory before any graph/tool retrieval
- use tool_requests only as optional bounded fallback hints when a concrete retrieval pattern is clearly necessary
- prefer concrete method/test/doc needs over raw graph-expansion needs whenever possible; ask for graph-only needs only when no sharper context target can be named
- when cross-class collaborators are implicated by the target method, express them with `scope_hint: "cross_class"` and name the foreign class or receiver behavior in the need
- when you can infer a concrete same-class method name, test class, or test method, mention it explicitly in `semantic_hint` or `relation_hint` so the runtime can attempt exact retrieval before broader fallback
- return exactly one JSON object matching the schema
"""


class RecallAgentToolRequest(BaseModel):
    tool_name: str
    rationale: str = ""
    kwargs: dict[str, Any] = Field(default_factory=dict)


class RecallAgentContextNeed(BaseModel):
    need_id: str = ""
    kind: str
    scope_hint: str = ""
    why_needed: str = ""
    relation_hint: str = ""
    semantic_hint: str = ""
    priority: float = 0.5


class RecallAgentDecision(BaseModel):
    needs_more_context: bool
    ready_to_stop: bool
    stop_reason: str = ""
    reasoning: str
    missing_context_types: list[str] = Field(default_factory=list)
    sufficient_context_signals: list[str] = Field(default_factory=list)
    context_needs: list[RecallAgentContextNeed] = Field(default_factory=list)
    tool_requests: list[RecallAgentToolRequest] = Field(default_factory=list)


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


def _numbered_source(source: str, *, start_line: int) -> str:
    lines = str(source or "").replace("\r\n", "\n").replace("\r", "\n").split("\n")
    width = max(3, len(str(start_line + len(lines))))
    return "\n".join(
        f"{line_no:>{width}}| {line}"
        for line_no, line in zip(range(start_line, start_line + len(lines)), lines, strict=False)
    )


def _target_forest_summary(target_context_base: TargetContextBase, *, limit: int = 8) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for view in sorted(
        list(target_context_base.target_forests),
        key=lambda item: (-float(item.salience_score or 0.0), item.view_kind, item.view_id),
    )[: max(int(limit), 0)]:
        result.append(
            {
                "view_id": view.view_id,
                "view_kind": view.view_kind,
                "salience_score": float(view.salience_score or 0.0),
                "trigger_reasons": list(view.trigger_reasons or []),
                "source_summary": view.source_summary,
                "anchor_sig": str((view.build_meta or {}).get("anchor_sig") or ""),
                "statement_line": int((view.build_meta or {}).get("statement_line") or 0),
            }
        )
    return result


def _graph_priority_hint(navigation_memory: dict[str, Any], accumulated_context: dict[str, Any]) -> dict[str, Any]:
    question_status = ""
    for item in navigation_memory.get("open_questions") or []:
        if str(item.get("question_id") or "") == "question:graph_neighbors":
            question_status = str(item.get("status") or "")
            break
    collected_counts = dict((accumulated_context or {}).get("counts") or {})
    return {
        "prefer_graph_tools_when_graph_question_open": True,
        "graph_question_status": question_status,
        "graph_priority_triggered": question_status == "open" and int(collected_counts.get("total") or 0) > 1,
        "preferred_graph_tools": ["inspect_graph_node", "graph_subgoal_search"],
        "deprioritized_when_graph_open": ["retrieve_context", "walk_method_graph"],
    }


def build_recall_payload(
    *,
    target_context_base: TargetContextBase,
    available_context_counts: dict[str, int],
    accumulated_items: list[Any],
    navigation_memory: dict[str, Any],
    recent_rounds: list[dict[str, Any]],
    round_index: int,
    max_recall_rounds: int,
    max_tools_per_round: int,
) -> dict[str, Any]:
    target_handle = target_context_base.target_handle
    target_semantic = target_context_base.target_semantic_profile
    accumulated_summary = context_summary(accumulated_items)
    return {
        "task": "shared_target_context_iterative_recall",
        "round_index": round_index,
        "max_recall_rounds": max(int(max_recall_rounds), 0),
        "max_tools_per_round": max(int(max_tools_per_round), 0),
        "target_method": {
            "instance_id": target_handle.instance_id,
            "method_target_id": target_handle.method_target_id,
            "file_path": target_handle.file_path,
            "class_name": target_handle.class_name,
            "method_signature": target_handle.method_signature,
            "line_span": {
                "start_line": int(target_handle.start_line or 0),
                "end_line": int(target_handle.end_line or 0),
            },
            "numbered_source": _numbered_source(
                target_handle.method_source,
                start_line=max(int(target_handle.start_line or 1), 1),
            ),
        },
        "target_semantic_profile": (
            {
                "applicability_summary": target_semantic.applicability_summary,
                "bug_mechanism_summary": target_semantic.bug_mechanism_summary,
                "injection_intent_summary": target_semantic.injection_intent_summary,
                "normalization_status": target_semantic.normalization_status,
            }
            if target_semantic is not None
            else {}
        ),
        "target_structure_summary": {
            "base_summary": dict(target_context_base.summary or {}),
            "top_target_views": _target_forest_summary(target_context_base),
        },
        "target_cross_class_hints": list((target_context_base.summary or {}).get("target_cross_class_hints") or []),
        "available_context_counts": dict(available_context_counts or {}),
        "accumulated_context": accumulated_summary,
        "navigation_memory": dict(navigation_memory or {}),
        "planner_bias": _graph_priority_hint(dict(navigation_memory or {}), accumulated_summary),
        "recent_rounds": list(recent_rounds),
        "tool_catalog": build_tool_catalog(),
        "resolution_protocol": {
            "need_driven": True,
            "memory_first": True,
            "graph_or_tool_followup_only_for_unresolved_needs": True,
            "tool_requests_are_optional_fallback_hints": True,
        },
        "hard_contract": {
            "fixed_only": True,
            "forbidden_runtime_sources": [
                "buggy_code",
                "patch_diff",
                "issue_text",
                "bug_description",
                "failure_trace_metadata",
            ],
            "stop_is_allowed": True,
            "prefer_non_redundant_retrieval": True,
        },
    }


class TargetContextRecallAgentClient:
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

    def decide_next_round(
        self,
        request_payload: dict[str, Any],
    ) -> tuple[RecallAgentDecision, dict[str, Any]]:
        client, openai_config, api_key_source = self._openai_client()
        model = str(openai_config.get("model") or "gpt-4.1-mini")
        temperature = model_temperature(openai_config)
        model_payload = compact_prompt_value(request_payload)
        user_prompt = (
            "Plan the next bounded context-recall round for the shared target-context session.\n"
            "Return one JSON object only.\n\n"
            + compact_json_dumps(model_payload)
        )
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
                    system_content = RECALL_AGENT_SYSTEM_PROMPT + compact_json_schema_suffix(
                        RecallAgentDecision
                    )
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
                    response = RecallAgentDecision.model_validate(payload)
                    return response, {
                        "usage": usage_total,
                        "provider": self.provider,
                        "model": model,
                        "temperature": temperature,
                        "api_key_source": api_key_source,
                        "attempts": attempts + [f"chat.completions:{attempt}:ok"],
                        "max_retries": max_attempts,
                    }

                parsed = client.responses.parse(
                    model=model,
                    temperature=temperature,
                    input=[
                        {"role": "system", "content": RECALL_AGENT_SYSTEM_PROMPT},
                        {"role": "user", "content": user_prompt},
                    ],
                    text_format=RecallAgentDecision,
                )
                if parsed.output_parsed is None:
                    raise RuntimeError("target_context_recall_agent did not produce a structured response.")
                usage_total = add_token_usage(usage_total, normalize_token_usage(getattr(parsed, "usage", None)))
                return parsed.output_parsed, {
                    "usage": usage_total,
                    "provider": self.provider,
                    "model": model,
                    "temperature": temperature,
                    "api_key_source": api_key_source,
                    "attempts": attempts + [f"responses.parse:{attempt}:ok"],
                    "max_retries": max_attempts,
                }
            except Exception as exc:
                if is_input_too_large_error(exc):
                    raise make_input_too_large_error(exc, failure_label="target_context_recall_agent") from exc
                provider_delay = provider_retry.after_error(exc, attempt)
                last_exc = exc
                call_name = "chat.completions" if use_chat else "responses.parse"
                attempts.append(f"{call_name}:{attempt}:{type(exc).__name__}:{str(exc)[:160]}")
                if attempt < max_attempts:
                    time.sleep(min(2 ** (attempt - 1), 4) if provider_delay is None else provider_delay)
        raise RuntimeError(f"target_context_recall_agent_empty_or_invalid_response:{attempts}") from last_exc

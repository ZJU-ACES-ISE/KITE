from __future__ import annotations

import json
import re
import time
from collections import Counter
from typing import Any

from openai import OpenAI
from pydantic import BaseModel

from agent.model_request_options import model_temperature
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
from skill_library_v2.common import add_token_usage, empty_token_usage, normalize_token_usage

from .structural_types import TargetForestView, TargetSemanticProfile
from .target_forest import _clean_target_method_source
from .types import TargetHandle, compact_ws


IDENTIFIER_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
CAMEL_PART_RE = re.compile(r"[A-Z]+(?=[A-Z][a-z]|\b)|[A-Z]?[a-z]+|\d+")
METHOD_NAME_RE = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)\s*\(")
MEMBER_CALL_RE = re.compile(r"\.\s*([A-Za-z_][A-Za-z0-9_]*)\s*\(")

JAVA_KEYWORDS = {
    "if",
    "else",
    "for",
    "while",
    "switch",
    "case",
    "default",
    "try",
    "catch",
    "return",
    "throw",
    "new",
    "this",
    "super",
    "break",
    "continue",
    "do",
    "synchronized",
}
GENERIC_TOKENS = {
    "string",
    "boolean",
    "int",
    "long",
    "double",
    "float",
    "void",
    "public",
    "private",
    "protected",
    "static",
    "final",
    "class",
    "method",
    "value",
    "values",
    "result",
    "data",
    "item",
    "items",
    "current",
    "true",
    "false",
    "null",
    "get",
    "set",
    "has",
    "is",
}

PROFILE_NORMALIZER_SYSTEM_PROMPT = """You normalize a deterministic target-method semantic draft for injector retrieval.

You receive:
- extracted method facts
- a deterministic three-field draft

Your task:
- rewrite the draft into three short normalized fields
- keep the wording compact and retrieval-friendly
- stay strictly inside the supplied facts and draft

Rules:
- Do not invent new facts, APIs, bug descriptions, or execution paths.
- Do not claim the current fixed code is buggy.
- `bug_mechanism_summary` on the target side means the behavior-sensitive surface that a matched historical bug mechanism would likely target.
- `injection_intent_summary` should describe edit surfaces or edit directions, not a full plan.
- Keep each field to 1-2 short sentences.
- Prefer stable technical nouns and verbs.
- Return exactly one JSON object matching the schema.
"""


class TargetSemanticDecision(BaseModel):
    applicability_summary: str
    bug_mechanism_summary: str
    injection_intent_summary: str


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


def _split_identifier_parts(text: str) -> list[str]:
    parts: list[str] = []
    for token in IDENTIFIER_RE.findall(text):
        for piece in CAMEL_PART_RE.findall(token):
            lowered = piece.lower()
            if lowered:
                parts.append(lowered)
    return parts


def _method_name(signature: str) -> str:
    match = METHOD_NAME_RE.search(signature or "")
    return str(match.group(1) or "") if match else ""


def _parameter_tokens(signature: str) -> list[str]:
    start = str(signature or "").find("(")
    end = str(signature or "").rfind(")")
    if start < 0 or end <= start:
        return []
    return _split_identifier_parts(signature[start + 1 : end])


def _boolean_parameter_names(signature: str) -> list[str]:
    params_match = re.search(r"\((.*)\)", str(signature or ""))
    if not params_match:
        return []
    params_text = params_match.group(1)
    result: list[str] = []
    for raw_param in params_text.split(","):
        param = compact_ws(raw_param)
        if not param:
            continue
        pieces = param.split(" ")
        if len(pieces) < 2:
            continue
        type_name = pieces[-2]
        variable_name = pieces[-1]
        if type_name == "boolean":
            result.append(variable_name)
    return result


def _call_names(cleaned_source: str, signature: str) -> list[str]:
    names: list[str] = []
    seen: set[str] = set()
    excluded = JAVA_KEYWORDS | {_method_name(signature).lower()}
    for pattern in (MEMBER_CALL_RE, METHOD_NAME_RE):
        for match in pattern.finditer(cleaned_source):
            token = str(match.group(1) or "").strip()
            lowered = token.lower()
            if not lowered or lowered in excluded:
                continue
            if lowered in seen:
                continue
            seen.add(lowered)
            names.append(token)
    return names[:12]


def _domain_tokens(target_handle: TargetHandle, cleaned_source: str) -> list[str]:
    material = "\n".join(
        [
            str(target_handle.file_path or ""),
            str(target_handle.class_name or ""),
            str(target_handle.method_signature or ""),
            cleaned_source,
        ]
    )
    counter: Counter[str] = Counter()
    for token in _split_identifier_parts(material):
        if len(token) <= 2:
            continue
        if token in JAVA_KEYWORDS or token in GENERIC_TOKENS:
            continue
        counter[token] += 1
    result: list[str] = []
    for token, _count in counter.most_common():
        if token in result:
            continue
        result.append(token)
        if len(result) >= 8:
            break
    return result


def _control_tags(cleaned_source: str, target_views: list[TargetForestView]) -> list[str]:
    lowered = cleaned_source.lower()
    tags: list[str] = []
    if "for (" in lowered or "while (" in lowered or "do {" in lowered:
        tags.append("loop traversal")
    if "if (" in lowered or "switch (" in lowered:
        tags.append("branch routing")
    if "break;" in lowered or "continue;" in lowered or "return " in lowered:
        tags.append("early exit")
    if "throw " in lowered or "catch (" in lowered:
        tags.append("exception path")
    if any("boundary" in reason for view in target_views for reason in view.trigger_reasons):
        tags.append("boundary checks")
    if any("null" in reason for view in target_views for reason in view.trigger_reasons) or "null" in lowered:
        tags.append("null-sensitive guards")
    return tags


def _surface_tags(
    target_handle: TargetHandle,
    cleaned_source: str,
    target_views: list[TargetForestView],
    call_names: list[str],
) -> list[str]:
    lowered = cleaned_source.lower()
    tags: list[str] = []
    method_tokens = set(_split_identifier_parts(target_handle.method_signature))
    call_tokens = set(token.lower() for token in call_names)

    if {"token", "tokens"} & method_tokens:
        tags.append("token accumulation")
    if {"option", "options", "arg", "args"} & method_tokens:
        tags.append("option/argument classification")
    if {"substring", "charat", "length"} & call_tokens:
        tags.append("string slicing and character scanning")
    if "add" in call_tokens:
        tags.append("collection mutation")
    if "process" in call_tokens:
        tags.append("fallback handoff")
    if "hasoption" in call_tokens or "getoption" in call_tokens:
        tags.append("lookup-driven branch choice")
    if _boolean_parameter_names(target_handle.method_signature):
        tags.append("flag-controlled behavior")
    if any(view.view_kind == "expression_centered" for view in target_views):
        tags.append("expression-level guard points")
    return tags


def _edit_tags(
    cleaned_source: str,
    call_names: list[str],
    control_tags: list[str],
    surface_tags: list[str],
) -> list[str]:
    tags: list[str] = []
    lowered = cleaned_source.lower()
    call_tokens = set(token.lower() for token in call_names)
    if "branch routing" in control_tags or "lookup-driven branch choice" in surface_tags:
        tags.append("reroute classification branches")
    if "flag-controlled behavior" in surface_tags:
        tags.append("weaken or invert flag-gated branches")
    if "string slicing and character scanning" in surface_tags:
        tags.append("alter substring or remaining-suffix consumption")
    if "token accumulation" in surface_tags or "collection mutation" in surface_tags:
        tags.append("skip, duplicate, or redirect token writes")
    if "early exit" in control_tags:
        tags.append("move or remove early-break / early-return conditions")
    if ("hasarg" in call_tokens or "length" in call_tokens) and ("!=" in lowered or "==" in lowered):
        tags.append("change argument-consumption guard thresholds")
    return tags


def _join_phrases(items: list[str], *, limit: int = 3, fallback: str = "") -> str:
    trimmed = [compact_ws(item) for item in items if compact_ws(item)]
    if not trimmed:
        return fallback
    if len(trimmed) == 1:
        return trimmed[0]
    selected = trimmed[:limit]
    if len(selected) == 2:
        return f"{selected[0]} and {selected[1]}"
    return ", ".join(selected[:-1]) + f", and {selected[-1]}"


def _draft_profile(
    target_handle: TargetHandle,
    cleaned_source: str,
    target_views: list[TargetForestView],
) -> tuple[dict[str, str], dict[str, Any]]:
    call_names = _call_names(cleaned_source, target_handle.method_signature)
    domain_tokens = _domain_tokens(target_handle, cleaned_source)
    control_tags = _control_tags(cleaned_source, target_views)
    surface_tags = _surface_tags(target_handle, cleaned_source, target_views, call_names)
    edit_tags = _edit_tags(cleaned_source, call_names, control_tags, surface_tags)
    boolean_params = _boolean_parameter_names(target_handle.method_signature)

    domain_text = _join_phrases(domain_tokens, limit=4, fallback="local inputs and parser state")
    control_text = _join_phrases(control_tags, fallback="local control-flow branches")
    surface_text = _join_phrases(surface_tags, limit=4, fallback="local branch and state-update surfaces")
    call_text = _join_phrases(call_names, limit=4, fallback="helper calls")
    edit_text = _join_phrases(edit_tags, limit=4, fallback="adjust local guards or branch routing")
    flag_text = _join_phrases(boolean_params, limit=3, fallback="")

    applicability_summary = (
        f"Applies to method-local {control_text} that manipulates {domain_text}. "
        f"The code shape combines {surface_text} with calls such as {call_text}."
    )
    if flag_text:
        applicability_summary += f" A boolean gate like {flag_text} participates in the routing."

    bug_mechanism_summary = (
        f"Behavior is especially sensitive around {surface_text}. "
        f"A mismatched bug mechanism here would likely mis-handle {domain_text}, reroute the wrong path, or stop processing at the wrong point."
    )

    injection_intent_summary = (
        f"Prefer historical skills that {edit_text}. "
        f"The edit should stay inside the existing {control_text} and preserve the surrounding method shape."
    )

    facts = {
        "method_name": _method_name(target_handle.method_signature),
        "boolean_parameters": boolean_params,
        "domain_tokens": domain_tokens,
        "call_names": call_names,
        "control_tags": control_tags,
        "surface_tags": surface_tags,
        "edit_tags": edit_tags,
        "target_view_count": len(target_views),
    }
    return {
        "applicability_summary": compact_ws(applicability_summary),
        "bug_mechanism_summary": compact_ws(bug_mechanism_summary),
        "injection_intent_summary": compact_ws(injection_intent_summary),
    }, facts


def _normalize_with_llm(
    facts: dict[str, Any],
    draft: dict[str, str],
    *,
    config_path: str | None = None,
) -> tuple[dict[str, str], dict[str, Any]]:
    config = load_agent_config(config_path)
    openai_config = dict(config.get("openai") or {})
    api_key, api_key_source = resolve_openai_api_key(openai_config)
    if not api_key:
        raise RuntimeError("Missing OpenAI API key for target semantic normalization.")

    client = OpenAI(
        api_key=api_key,
        base_url=openai_config.get("base_url") or None,
        timeout=float(config.get("timeout_seconds") or 60),
        max_retries=0,
    )
    model = str(openai_config.get("model") or "gpt-5.3-codex")
    temperature = model_temperature(openai_config)
    usage_total = empty_token_usage()
    max_attempts = resolve_max_retries(config, default=3)
    attempts: list[str] = []
    last_exc: Exception | None = None
    request_payload = compact_prompt_value({
        "facts": facts,
        "draft": draft,
    })
    prompt = (
        "Normalize the following deterministic target-method semantic draft.\n"
        "Use only the provided facts and draft. Do not invent any new behavior or plan.\n\n"
        f"{compact_json_dumps(request_payload)}"
    )
    native_system_prompt = PROFILE_NORMALIZER_SYSTEM_PROMPT
    chat_system_prompt = PROFILE_NORMALIZER_SYSTEM_PROMPT + compact_json_schema_suffix(
        TargetSemanticDecision
    )

    for attempt in range(1, max_attempts + 1):
        use_chat = prefer_chat_completions(config) or attempt > 1
        try:
            if use_chat:
                completion = client.chat.completions.create(
                    model=model,
                    temperature=temperature,
                    extra_body={"thinking": {"type": "disabled"}},
                    response_format={"type": "json_object"},
                    messages=[
                        {"role": "system", "content": chat_system_prompt},
                        {"role": "user", "content": prompt},
                    ],
                )
                usage_total = add_token_usage(
                    usage_total,
                    normalize_token_usage(getattr(completion, "usage", None)),
                )
                parsed = TargetSemanticDecision.model_validate(
                    json.loads(_extract_json_object_text(_extract_message_text(completion)))
                )
                call_name = "chat.completions"
            else:
                response = client.responses.parse(
                    model=model,
                    temperature=temperature,
                    input=[
                        {"role": "system", "content": native_system_prompt},
                        {"role": "user", "content": prompt},
                    ],
                    text_format=TargetSemanticDecision,
                )
                usage_total = add_token_usage(
                    usage_total,
                    normalize_token_usage(getattr(response, "usage", None)),
                )
                if response.output_parsed is None:
                    raise RuntimeError("target semantic normalizer did not produce a structured response")
                parsed = response.output_parsed
                call_name = "responses.parse"
            return {
                "applicability_summary": compact_ws(parsed.applicability_summary),
                "bug_mechanism_summary": compact_ws(parsed.bug_mechanism_summary),
                "injection_intent_summary": compact_ws(parsed.injection_intent_summary),
            }, {
                "provider": str(config.get("provider") or ""),
                "model": model,
                "temperature": temperature,
                "usage": usage_total,
                "api_key_source": api_key_source,
                "config_path": str(config.get("_config_path") or ""),
                "attempts": attempts + [f"{call_name}:{attempt}:ok"],
                "max_retries": max_attempts,
            }
        except Exception as exc:
            if is_input_too_large_error(exc):
                raise make_input_too_large_error(exc, failure_label="target_semantic_normalization") from exc
            last_exc = exc
            call_name = "chat.completions" if use_chat else "responses.parse"
            attempts.append(f"{call_name}:{attempt}:{type(exc).__name__}:{str(exc)[:160]}")
            if attempt < max_attempts:
                time.sleep(min(2 ** (attempt - 1), 4))
    raise RuntimeError(f"target_semantic_normalization_empty_or_invalid_response:{attempts}") from last_exc


def build_target_semantic_profile(
    target_handle: TargetHandle,
    target_views: list[TargetForestView],
    *,
    config_path: str | None = None,
    allow_llm_normalization: bool = True,
) -> TargetSemanticProfile:
    cleaned_source = _clean_target_method_source(target_handle.method_source)
    draft, facts = _draft_profile(target_handle, cleaned_source, target_views)
    normalized = dict(draft)
    normalization_status = "draft_only"
    normalization_meta: dict[str, Any] = {
        "facts": facts,
    }
    if allow_llm_normalization:
        try:
            normalized, llm_meta = _normalize_with_llm(facts, draft, config_path=config_path)
            normalization_status = "llm_normalized"
            normalization_meta["llm"] = llm_meta
        except Exception as exc:
            normalization_status = "draft_fallback"
            normalization_meta["normalization_error"] = str(exc)

    return TargetSemanticProfile(
        applicability_summary=str(normalized.get("applicability_summary") or ""),
        bug_mechanism_summary=str(normalized.get("bug_mechanism_summary") or ""),
        injection_intent_summary=str(normalized.get("injection_intent_summary") or ""),
        draft_applicability_summary=str(draft.get("applicability_summary") or ""),
        draft_bug_mechanism_summary=str(draft.get("bug_mechanism_summary") or ""),
        draft_injection_intent_summary=str(draft.get("injection_intent_summary") or ""),
        normalization_status=normalization_status,
        normalization_meta=normalization_meta,
    )

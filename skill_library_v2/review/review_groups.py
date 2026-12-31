from __future__ import annotations

import argparse
import json
import re
import sys
import textwrap
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

try:
    from openai import OpenAI
except Exception:
    OpenAI = None  # type: ignore[assignment]

try:
    from pydantic import BaseModel, Field, field_validator
except Exception as exc:  # pragma: no cover
    raise RuntimeError("pydantic is required for review_groups.py") from exc


SCRIPT_DIR = Path(__file__).resolve().parent
SKILL_LIBRARY_DIR = SCRIPT_DIR.parent
CODE_ROOT = SCRIPT_DIR.parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.append(str(CODE_ROOT))

try:
    from agent.common import load_agent_config, resolve_openai_api_key
    from agent.model_request_options import model_temperature
except Exception:
    load_agent_config = None  # type: ignore[assignment]
    resolve_openai_api_key = None  # type: ignore[assignment]


DEFAULT_OUTPUT_ROOT = CODE_ROOT / "offline_data" / "skill_library_v2"
DEFAULT_GROUPS_PATH = DEFAULT_OUTPUT_ROOT / "groups" / "evidence_groups.jsonl"
DEFAULT_REVIEWED_GROUPS_PATH = DEFAULT_OUTPUT_ROOT / "groups" / "reviewed_evidence_groups.jsonl"
DEFAULT_SUMMARY_UNITS_PATH = DEFAULT_OUTPUT_ROOT / "units" / "summary_units.jsonl"
DEFAULT_OUTPUT_PATH = DEFAULT_OUTPUT_ROOT / "review" / "manual_group_review_results.jsonl"
DEFAULT_COMPLETE_PATH = DEFAULT_OUTPUT_ROOT / "review" / "manual_group_review_complete.json"
DEFAULT_AGENT_CONFIG_PATH = CODE_ROOT / "agent" / "config.json"

WRAP_WIDTH = 108
LIST_SPLIT_PATTERN = re.compile(r"[\r\n|]+")
COMMA_LIST_SPLIT_PATTERN = re.compile(r"[\r\n|;,]+")


def coerce_json_like(value: Any) -> Any:
    if not isinstance(value, str):
        return value
    stripped = value.strip()
    if not stripped or stripped[0] not in "[{":
        return value
    try:
        return json.loads(stripped)
    except Exception:
        return value


def coerce_text(value: Any) -> str:
    value = coerce_json_like(value)
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, (list, tuple, set)):
        parts = [coerce_text(item) for item in value]
        return "; ".join(part for part in parts if part)
    if isinstance(value, dict):
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    return str(value).strip()


def coerce_string_list(value: Any, *, split_commas: bool = False) -> list[str]:
    value = coerce_json_like(value)
    if value is None:
        return []
    if isinstance(value, (list, tuple, set)):
        items: list[str] = []
        for item in value:
            items.extend(coerce_string_list(item, split_commas=split_commas))
        return items

    text = coerce_text(value)
    if not text:
        return []

    pattern = COMMA_LIST_SPLIT_PATTERN if split_commas else LIST_SPLIT_PATTERN
    parts = [part.strip(" \t-*") for part in pattern.split(text)]
    normalized = [part for part in parts if part]
    return normalized or [text]


def coerce_object_list(value: Any) -> list[Any]:
    value = coerce_json_like(value)
    if value is None:
        return []
    if isinstance(value, list):
        return value
    if isinstance(value, dict):
        dict_values = list(value.values())
        if dict_values and all(isinstance(item, dict) for item in dict_values):
            return dict_values
        return [value]
    return []


class ProposedSplit(BaseModel):
    split_index: int = 0
    unit_ids: list[str] = Field(default_factory=list)
    focus_summary: str = ""
    rationale: str = ""
    direction_tags: list[str] = Field(default_factory=list)

    @field_validator("split_index", mode="before")
    @classmethod
    def normalize_split_index(cls, value: Any) -> int:
        if value is None or value == "":
            return 0
        try:
            return int(value)
        except Exception:
            return 0

    @field_validator("unit_ids", mode="before")
    @classmethod
    def normalize_unit_ids(cls, value: Any) -> list[str]:
        return coerce_string_list(value, split_commas=True)

    @field_validator("focus_summary", "rationale", mode="before")
    @classmethod
    def normalize_text_fields(cls, value: Any) -> str:
        return coerce_text(value)

    @field_validator("direction_tags", mode="before")
    @classmethod
    def normalize_direction_tags(cls, value: Any) -> list[str]:
        return coerce_string_list(value, split_commas=True)


class GroupAdvice(BaseModel):
    recommendation: Literal["pass", "split", "reject"]
    confidence: Literal["high", "medium", "low"]
    reasoning_summary: str = ""
    split_basis: str | None = None
    caution_notes: list[str] = Field(default_factory=list)
    proposed_splits: list[ProposedSplit] = Field(default_factory=list)

    @field_validator("recommendation", mode="before")
    @classmethod
    def normalize_recommendation(cls, value: Any) -> str:
        normalized = coerce_text(value).lower().replace("-", "_")
        aliases = {
            "accept": "pass",
            "approve": "pass",
            "keep": "pass",
            "split_pass": "split",
            "discard": "reject",
            "drop": "reject",
        }
        return aliases.get(normalized, normalized)

    @field_validator("confidence", mode="before")
    @classmethod
    def normalize_confidence(cls, value: Any) -> str:
        normalized = coerce_text(value).lower().replace("-", "_")
        aliases = {
            "very_high": "high",
            "strong": "high",
            "moderate": "medium",
            "weak": "low",
        }
        return aliases.get(normalized, normalized)

    @field_validator("reasoning_summary", "split_basis", mode="before")
    @classmethod
    def normalize_group_text_fields(cls, value: Any) -> str:
        return coerce_text(value)

    @field_validator("caution_notes", mode="before")
    @classmethod
    def normalize_caution_notes(cls, value: Any) -> list[str]:
        return coerce_string_list(value)

    @field_validator("proposed_splits", mode="before")
    @classmethod
    def normalize_proposed_splits(cls, value: Any) -> list[Any]:
        return coerce_object_list(value)


GROUP_REVIEW_SYSTEM_PROMPT = """You are reviewing one evidence group before skill synthesis.

Goal:
- identify whether the group should pass as-is, be split into a minimal number of coherent groups, or be rejected
- focus on direction consistency, mechanism consistency, and whether the group could guide one atomic injector skill

Rules:
- prefer the smallest number of split groups that makes each subgroup internally coherent
- do not oversplit just because examples differ in wording
- if multiple units clearly express the same mutation direction and mechanism family, keep them together
- recommend reject only when the group is not a usable injector skill candidate even after reasonable splitting
- a singleton may still pass if it expresses one clear, behavior-changing, injectable mechanism
- avoid project-specific wording unless needed for correctness

Decision semantics:
- pass: keep the group unchanged
- split: the group should be partitioned into 2+ accepted subgroups
- reject: the group should not proceed to skill synthesis

Return exactly one JSON object with these fields:
- recommendation: pass | split | reject
- confidence: high | medium | low
- reasoning_summary: short explanation of the judgment
- split_basis: short explanation of the split principle when recommendation=split, else empty string
- caution_notes: JSON array of short caveat strings
- proposed_splits: JSON array of split objects; when recommendation=split, it must be a complete partition of all member unit_ids

For each proposed split:
- split_index: 1-based index
- unit_ids: member unit ids belonging to this split
- focus_summary: one short summary of the shared direction/mechanism
- rationale: why these units belong together
- direction_tags: short action-direction tags such as guard:remove, reset:add, fallback:omit

The proposed_splits list must cover every member unit_id exactly once whenever recommendation=split.
Before returning recommendation=split, verify that:
- every member unit_id appears exactly once across proposed_splits
- no unit_id is omitted
- no unknown unit_id is introduced
- no proposed split is empty
Return only the JSON object, with no markdown fences or extra commentary.
"""


@dataclass
class GroupCandidate:
    group: dict[str, Any]
    units: list[dict[str, Any]]
    review_score: int
    review_priority: str

    @property
    def group_id(self) -> str:
        return str(self.group.get("group_id") or "")

    @property
    def group_size(self) -> int:
        return int(self.group.get("group_size") or 0)


class GroupAdviceClient:
    def __init__(self, *, enabled: bool, agent_config_path: Path) -> None:
        self.enabled = enabled
        self.agent_config_path = agent_config_path
        self.status_message = "agent suggestion enabled"
        self.provider = "disabled"
        self.model = ""
        self.client: Any = None
        self.config: dict[str, Any] = {}

        if not enabled:
            self.status_message = "agent suggestion disabled"
            return
        if OpenAI is None or load_agent_config is None or resolve_openai_api_key is None:
            self.enabled = False
            self.status_message = "OpenAI or agent.common is unavailable; agent suggestion disabled"
            return

        try:
            self.config = load_agent_config(str(agent_config_path))
            openai_config = self.config.get("openai") or {}
            api_key, _ = resolve_openai_api_key(openai_config)
            if not api_key:
                self.enabled = False
                self.status_message = "missing API key; agent suggestion disabled"
                return
            self.provider = self._resolve_provider(openai_config)
            self.temperature = model_temperature(openai_config)
            self.model = str(openai_config.get("model") or ("gpt-5.3-codex" if self.provider == "right_codes_codex" else "gpt-4.1-mini"))
            self.client = OpenAI(
                api_key=api_key,
                base_url=openai_config.get("base_url") or None,
                timeout=float(self.config.get("timeout_seconds") or 60),
            )
            self.status_message = f"agent suggestion enabled ({self.provider}, model={self.model})"
        except Exception as exc:
            self.enabled = False
            self.status_message = f"agent initialization failed; disabled: {exc}"

    @staticmethod
    def _resolve_provider(openai_config: dict[str, Any]) -> str:
        raw_provider = str((openai_config or {}).get("provider") or "").strip().lower()
        base_url = str((openai_config or {}).get("base_url") or "").strip().lower()
        if raw_provider in {"rightcode", "right_codes", "right_codes_codex", "rightcode_codex"}:
            return "right_codes_codex"
        if "right.codes/codex" in base_url:
            return "right_codes_codex"
        return "openai"

    @staticmethod
    def _extract_message_text(completion: Any) -> str:
        if isinstance(completion, str):
            chunks: list[str] = []
            for line in completion.splitlines():
                stripped = line.strip()
                if not stripped.startswith("data:"):
                    continue
                payload = stripped[5:].strip()
                if not payload or payload == "[DONE]":
                    continue
                try:
                    event = json.loads(payload)
                except Exception:
                    continue
                for choice in event.get("choices") or []:
                    message = choice.get("message") or {}
                    content = message.get("content")
                    if isinstance(content, str) and content.strip():
                        chunks.append(content)
                    delta = choice.get("delta") or {}
                    delta_content = delta.get("content")
                    if isinstance(delta_content, str) and delta_content.strip():
                        chunks.append(delta_content)
            return "\n".join(chunk for chunk in chunks if chunk).strip()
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

    @staticmethod
    def _extract_response_text(response: Any) -> str:
        output_text = getattr(response, "output_text", None)
        if isinstance(output_text, str) and output_text.strip():
            return output_text.strip()
        output = getattr(response, "output", None) or []
        parts: list[str] = []
        for item in output:
            content_items = getattr(item, "content", None) or []
            for content_item in content_items:
                text_value = getattr(content_item, "text", None)
                if isinstance(text_value, str) and text_value.strip():
                    parts.append(text_value)
        return "\n".join(parts).strip()

    @staticmethod
    def _extract_json_object_text(text: str) -> str:
        stripped = text.strip()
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
        raise ValueError("unable to locate JSON object in model response")

    @staticmethod
    def _ordered_member_unit_ids(payload: dict[str, Any]) -> list[str]:
        unit_ids: list[str] = []
        for unit in payload.get("member_units") or []:
            unit_id = str((unit or {}).get("unit_id") or "").strip()
            if unit_id:
                unit_ids.append(unit_id)
        return unit_ids

    @staticmethod
    def _merge_usage(*payloads: dict[str, int]) -> dict[str, int]:
        merged: dict[str, int] = {}
        for payload in payloads:
            for key, value in (payload or {}).items():
                try:
                    merged[str(key)] = int(merged.get(str(key), 0)) + int(value)
                except Exception:
                    continue
        return merged

    def _parse_and_validate_advice_text(self, text: str, payload: dict[str, Any]) -> dict[str, Any]:
        parsed = GroupAdvice.model_validate(json.loads(self._extract_json_object_text(text)))
        advice = parsed.model_dump(mode="json")
        ordered_unit_ids = self._ordered_member_unit_ids(payload)
        normalized_splits, split_error = normalize_agent_splits(advice, ordered_unit_ids)
        if split_error:
            raise ValueError(split_error)
        if advice.get("recommendation") == "split":
            advice["proposed_splits"] = normalized_splits
        return advice

    def _build_repair_prompt(self, payload: dict[str, Any], *, prior_text: str, error: Exception) -> str:
        ordered_unit_ids = self._ordered_member_unit_ids(payload)
        return (
            "The previous response was invalid. Repair it and return one corrected JSON object only.\n\n"
            "Repair requirements:\n"
            "- preserve the intended judgment when reasonable\n"
            "- keep the same schema fields\n"
            "- if recommendation=split, proposed_splits must be a complete partition of all member unit_ids\n"
            "- every member unit_id must appear exactly once\n"
            "- do not omit any unit_id\n"
            "- do not invent any unknown unit_id\n"
            "- do not leave any subgroup empty\n\n"
            "All member unit_ids:\n"
            + json.dumps(ordered_unit_ids, ensure_ascii=False, indent=2)
            + "\n\nOriginal payload:\n"
            + json.dumps(payload, ensure_ascii=False, indent=2)
            + "\n\nPrevious invalid response:\n"
            + prior_text
            + "\n\nValidation error:\n"
            + str(error)
        )

    def _run_responses_request(self, *, system_prompt: str, user_prompt: str) -> tuple[str, dict[str, int]]:
        if self.client is None:
            raise RuntimeError("OpenAI client is not initialized")
        response = self.client.responses.create(
            model=self.model,
            temperature=self.temperature,
            input=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )
        return self._extract_response_text(response), normalize_usage(getattr(response, "usage", None))

    def _run_chat_request(self, *, system_prompt: str, user_prompt: str) -> tuple[str, dict[str, int]]:
        if self.client is None:
            raise RuntimeError("OpenAI client is not initialized")
        completion = self.client.chat.completions.create(
            model=self.model,
            temperature=self.temperature,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )
        return self._extract_message_text(completion), normalize_usage(getattr(completion, "usage", None))

    def _request_with_optional_repair(
        self,
        *,
        label: str,
        runner: Any,
        payload: dict[str, Any],
        user_prompt: str,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        content_text, usage_payload = runner(system_prompt=GROUP_REVIEW_SYSTEM_PROMPT, user_prompt=user_prompt)
        try:
            advice = self._parse_and_validate_advice_text(content_text, payload)
            return advice, {
                "provider": self.provider,
                "model": self.model,
                "status": f"{self.status_message}; {label}",
                "usage": usage_payload,
            }
        except Exception as first_exc:
            repair_prompt = self._build_repair_prompt(payload, prior_text=content_text, error=first_exc)
            repair_text, repair_usage = runner(
                system_prompt=GROUP_REVIEW_SYSTEM_PROMPT,
                user_prompt=repair_prompt,
            )
            repaired_advice = self._parse_and_validate_advice_text(repair_text, payload)
            return repaired_advice, {
                "provider": self.provider,
                "model": self.model,
                "status": f"{self.status_message}; {label}; repaired",
                "usage": self._merge_usage(usage_payload, repair_usage),
            }

    def suggest(self, payload: dict[str, Any]) -> tuple[dict[str, Any] | None, dict[str, Any]]:
        if not self.enabled or self.client is None:
            return None, {"provider": self.provider, "model": self.model, "status": self.status_message, "usage": {}}

        user_prompt = (
            "Review this evidence group before skill synthesis and decide whether it should pass, split, or reject.\n\n"
            + json.dumps(payload, ensure_ascii=False, indent=2)
        )
        responses_error: Exception | None = None
        responses_usage: dict[str, int] = {}
        try:
            return self._request_with_optional_repair(
                label="responses.create",
                runner=self._run_responses_request,
                payload=payload,
                user_prompt=user_prompt,
            )
        except Exception as exc:
            responses_error = exc
            if isinstance(exc, RuntimeError):
                responses_usage = {}
        try:
            advice, meta = self._request_with_optional_repair(
                label="chat.completions fallback",
                runner=self._run_chat_request,
                payload=payload,
                user_prompt=user_prompt,
            )
            if responses_usage:
                meta["usage"] = self._merge_usage(responses_usage, meta.get("usage") or {})
            return advice, meta
        except Exception as exc:
            if responses_error is not None:
                exc = RuntimeError(f"responses_error={responses_error}; chat_error={exc}")
            return None, {
                "provider": self.provider,
                "model": self.model,
                "status": f"{self.status_message}; request failed: {exc}",
                "usage": responses_usage,
            }


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def normalize_usage(usage: Any) -> dict[str, int]:
    if usage is None:
        return {}
    if isinstance(usage, dict):
        payload = usage
    else:
        payload = {}
        for key in (
            "prompt_tokens",
            "completion_tokens",
            "total_tokens",
            "cached_input_tokens",
            "reasoning_tokens",
        ):
            value = getattr(usage, key, None)
            if value is not None:
                payload[key] = int(value)
    normalized: dict[str, int] = {}
    for key, value in payload.items():
        try:
            normalized[str(key)] = int(value)
        except Exception:
            continue
    return normalized


def wrap_text(text: str, *, indent: str = "") -> str:
    value = text or "-"
    return textwrap.fill(
        value,
        width=WRAP_WIDTH,
        initial_indent=indent,
        subsequent_indent=indent,
        break_long_words=False,
        break_on_hyphens=False,
    )


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def append_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_reviewed_group_ids(path: Path) -> dict[str, dict[str, Any]]:
    reviewed: dict[str, dict[str, Any]] = {}
    for row in load_jsonl(path):
        group_id = str(row.get("group_id") or "")
        if group_id:
            reviewed[group_id] = row
    return reviewed


def is_final_decision(row: dict[str, Any]) -> bool:
    return str(row.get("manual_decision") or "") in {"pass", "split_pass", "reject"}


def file_fingerprint(path: Path) -> dict[str, Any]:
    stat = path.stat()
    return {
        "path": str(path),
        "size_bytes": int(stat.st_size),
        "mtime_ns": int(getattr(stat, "st_mtime_ns", int(stat.st_mtime * 1_000_000_000))),
    }


def count_keys(value: Any) -> int:
    return len(value) if isinstance(value, dict) else 0


def unique_ordered_strings(values: list[Any] | None) -> list[str]:
    ordered: list[str] = []
    seen: set[str] = set()
    for value in values or []:
        text = str(value or "").strip()
        if not text or text in seen:
            continue
        seen.add(text)
        ordered.append(text)
    return ordered


def build_source_distribution(units: list[dict[str, Any]]) -> dict[str, Any]:
    dataset_counts: Counter[str] = Counter()
    project_counts: Counter[str] = Counter()
    instance_counts: Counter[str] = Counter()
    for unit in units:
        dataset = str(unit.get("dataset") or "")
        project_id = str(unit.get("project_id") or "")
        instance_id = str(unit.get("source_instance_id") or "")
        if dataset:
            dataset_counts.update([dataset])
        if project_id:
            project_counts.update([project_id])
        if instance_id:
            instance_counts.update([instance_id])
    return {
        "dataset_counts": dict(sorted(dataset_counts.items())),
        "project_counts": dict(sorted(project_counts.items())),
        "instance_counts": dict(sorted(instance_counts.items())),
    }


def review_score_for_group(group: dict[str, Any]) -> tuple[int, str]:
    group_size = int(group.get("group_size") or 0)
    cohesion = float(group.get("cohesion_score") or 0.0)
    score = 0
    if group_size >= 2:
        score += 3
    if group_size >= 3:
        score += 2
    if group_size >= 5:
        score += 2
    if group_size >= 2 and cohesion < 0.70:
        score += 4
    elif group_size >= 2 and cohesion < 0.85:
        score += 2
    if group_size == 1 and cohesion == 0.0:
        score += 1
    if str(group.get("formation_method") or "") == "hdbscan_leaf" and group_size >= 2:
        score += 1
    if score >= 7:
        return score, "high"
    if score >= 3:
        return score, "medium"
    return score, "low"


def build_candidates(
    groups: list[dict[str, Any]],
    summary_unit_map: dict[str, dict[str, Any]],
    *,
    reviewed_map: dict[str, dict[str, Any]],
    include_reviewed: bool,
    only_group_id: str | None,
) -> list[GroupCandidate]:
    candidates: list[GroupCandidate] = []
    for group in groups:
        group_id = str(group.get("group_id") or "")
        if not group_id:
            continue
        if only_group_id and group_id != only_group_id:
            continue
        prior = reviewed_map.get(group_id)
        if prior and is_final_decision(prior) and not include_reviewed:
            continue
        member_unit_ids = [str(unit_id) for unit_id in group.get("member_unit_ids") or []]
        units = [summary_unit_map[unit_id] for unit_id in member_unit_ids if unit_id in summary_unit_map]
        if not units:
            continue
        score, priority = review_score_for_group(group)
        candidates.append(
            GroupCandidate(
                group=group,
                units=units,
                review_score=score,
                review_priority=priority,
            )
        )
    candidates.sort(
        key=lambda item: (
            {"high": 0, "medium": 1, "low": 2}[item.review_priority],
            -item.review_score,
            -item.group_size,
            float(item.group.get("cohesion_score") or 0.0),
            item.group_id,
        )
    )
    return candidates


def short_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def first_non_empty_text(*values: Any) -> str:
    for value in values:
        text = coerce_text(value)
        if text:
            return text
    return ""


def most_common_unit_text(units: list[dict[str, Any]], field_name: str) -> str:
    counts: Counter[str] = Counter()
    for unit in units:
        text = coerce_text(unit.get(field_name))
        if text:
            counts.update([text])
    if not counts:
        return ""
    return sorted(counts.items(), key=lambda item: (-item[1], -len(item[0]), item[0]))[0][0]


def normalize_approved_splits(
    approved_splits: list[dict[str, Any]] | None,
    expected_unit_ids: list[str],
) -> list[dict[str, Any]]:
    expected = unique_ordered_strings(expected_unit_ids)
    expected_set = set(expected)
    normalized: list[dict[str, Any]] = []
    seen: set[str] = set()
    for offset, split in enumerate(approved_splits or [], start=1):
        unit_ids = unique_ordered_strings(split.get("unit_ids"))
        if not unit_ids:
            raise ValueError("approved split contains an empty subgroup")
        for unit_id in unit_ids:
            if unit_id not in expected_set:
                raise ValueError(f"approved split references unknown unit_id={unit_id}")
            if unit_id in seen:
                raise ValueError(f"approved split repeats unit_id={unit_id}")
            seen.add(unit_id)
        normalized.append(
            {
                "split_index": int(split.get("split_index") or offset),
                "unit_ids": unit_ids,
                "representative_unit_id": str(split.get("representative_unit_id") or unit_ids[0]),
                "focus_summary": coerce_text(split.get("focus_summary")),
                "rationale": coerce_text(split.get("rationale")),
                "direction_tags": unique_ordered_strings(split.get("direction_tags")),
                "manual_source": str(split.get("manual_source") or "").strip(),
            }
        )
    if seen != expected_set:
        missing = [unit_id for unit_id in expected if unit_id not in seen]
        raise ValueError(f"approved splits do not cover all member units; missing={missing}")
    if len(normalized) < 2:
        raise ValueError("split_pass must contain at least two approved subgroups")
    return normalized


def build_reviewed_group_id(source_group_id: str, split_index: int) -> str:
    return f"{source_group_id}:split:{max(int(split_index or 0), 1)}"


def manual_split_cohesion_score(unit_count: int) -> float:
    return 1.0 if unit_count <= 1 else 0.95


def build_passthrough_reviewed_group(
    *,
    group: dict[str, Any],
    review_row: dict[str, Any],
) -> dict[str, Any]:
    exported = dict(group)
    exported.update(
        {
            "schema_version": "bugforge.skill_library.v2.reviewed_evidence_group.v1",
            "source_group_id": str(group.get("group_id") or ""),
            "reviewed_at": review_row.get("reviewed_at"),
            "review_decision": "pass",
            "review_note": coerce_text(review_row.get("manual_note")),
            "original_group_size": int(group.get("group_size") or 0),
            "original_formation_method": group.get("formation_method"),
            "original_group_cohesion_score": group.get("cohesion_score"),
        }
    )
    return exported


def build_split_reviewed_group(
    *,
    group: dict[str, Any],
    review_row: dict[str, Any],
    split_row: dict[str, Any],
    summary_unit_map: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    unit_ids = unique_ordered_strings(split_row.get("unit_ids"))
    explicit_representative = str(split_row.get("representative_unit_id") or "").strip()
    representative_unit_id = explicit_representative if explicit_representative in set(unit_ids) else unit_ids[0]
    split_units = [summary_unit_map[unit_id] for unit_id in unit_ids if unit_id in summary_unit_map]
    representative_unit = summary_unit_map.get(representative_unit_id) or (split_units[0] if split_units else {})

    applicability_text = first_non_empty_text(
        most_common_unit_text(split_units, "applicability_summary"),
        representative_unit.get("applicability_summary"),
        group.get("applicability_centroid_text"),
    )
    mechanism_text = first_non_empty_text(
        split_row.get("focus_summary"),
        most_common_unit_text(split_units, "bug_mechanism_summary"),
        representative_unit.get("bug_mechanism_summary"),
        group.get("mechanism_centroid_text"),
    )
    intent_text = first_non_empty_text(
        most_common_unit_text(split_units, "injection_intent_summary"),
        representative_unit.get("injection_intent_summary"),
        group.get("intent_centroid_text"),
    )

    return {
        "group_id": build_reviewed_group_id(str(group.get("group_id") or ""), int(split_row.get("split_index") or 0)),
        "schema_version": "bugforge.skill_library.v2.reviewed_evidence_group.v1",
        "source_group_id": str(group.get("group_id") or ""),
        "reviewed_at": review_row.get("reviewed_at"),
        "review_decision": "split_pass",
        "review_note": coerce_text(review_row.get("manual_note")),
        "review_split_index": int(split_row.get("split_index") or 0),
        "member_unit_ids": unit_ids,
        "group_size": len(unit_ids),
        "representative_unit_id": representative_unit_id,
        "formation_method": "manual_review_split",
        "cohesion_score": manual_split_cohesion_score(len(unit_ids)),
        "applicability_centroid_text": applicability_text,
        "mechanism_centroid_text": mechanism_text,
        "intent_centroid_text": intent_text,
        "singleton_group": len(unit_ids) == 1,
        "group_status": "manual_review_split_pass",
        "approved_split_focus_summary": coerce_text(split_row.get("focus_summary")),
        "approved_split_rationale": coerce_text(split_row.get("rationale")),
        "approved_split_direction_tags": unique_ordered_strings(split_row.get("direction_tags")),
        "source_distribution": build_source_distribution(split_units),
        "original_group_size": int(group.get("group_size") or 0),
        "original_formation_method": group.get("formation_method"),
        "original_group_cohesion_score": group.get("cohesion_score"),
    }


def build_reviewed_groups(
    *,
    groups: list[dict[str, Any]],
    final_map: dict[str, dict[str, Any]],
    summary_unit_map: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    reviewed_groups: list[dict[str, Any]] = []
    for group in groups:
        group_id = str(group.get("group_id") or "")
        if not group_id:
            continue
        review_row = final_map[group_id]
        decision = str(review_row.get("manual_decision") or "")
        if decision == "reject":
            continue
        if decision == "pass":
            reviewed_groups.append(build_passthrough_reviewed_group(group=group, review_row=review_row))
            continue
        if decision != "split_pass":
            raise ValueError(f"unsupported manual decision for reviewed export: {decision}")
        normalized_splits = normalize_approved_splits(
            review_row.get("approved_splits"),
            [str(unit_id) for unit_id in group.get("member_unit_ids") or []],
        )
        for split_row in normalized_splits:
            reviewed_groups.append(
                build_split_reviewed_group(
                    group=group,
                    review_row=review_row,
                    split_row=split_row,
                    summary_unit_map=summary_unit_map,
                )
            )
    return reviewed_groups


def build_agent_payload(candidate: GroupCandidate) -> dict[str, Any]:
    source_distribution = build_source_distribution(candidate.units)
    return {
        "group_id": candidate.group_id,
        "group_size": candidate.group_size,
        "formation_method": candidate.group.get("formation_method"),
        "group_cohesion_score": candidate.group.get("cohesion_score"),
        "centroid_applicability_summary": candidate.group.get("applicability_centroid_text") or "",
        "centroid_bug_mechanism_summary": candidate.group.get("mechanism_centroid_text") or "",
        "centroid_injection_intent_summary": candidate.group.get("intent_centroid_text") or "",
        "source_distribution": source_distribution,
        "member_units": [
            {
                "unit_id": unit.get("unit_id"),
                "dataset": unit.get("dataset"),
                "project_id": unit.get("project_id"),
                "source_instance_id": unit.get("source_instance_id"),
                "file_path": unit.get("file_path"),
                "focus_class_name": unit.get("focus_class_name"),
                "focus_method_signature": unit.get("focus_method_signature"),
                "applicability_summary": unit.get("applicability_summary"),
                "bug_mechanism_summary": unit.get("bug_mechanism_summary"),
                "injection_intent_summary": unit.get("injection_intent_summary"),
            }
            for unit in candidate.units
        ],
    }


def print_divider(char: str = "=") -> None:
    print(char * WRAP_WIDTH)


def print_list(title: str, items: list[str]) -> None:
    print(title)
    if not items:
        print("  -")
        return
    for item in items:
        print(wrap_text(item, indent="  - "))


def normalize_agent_splits(advice: dict[str, Any] | None, ordered_unit_ids: list[str]) -> tuple[list[dict[str, Any]], str]:
    if not advice or advice.get("recommendation") != "split":
        return [], ""
    proposed = advice.get("proposed_splits") or []
    normalized: list[dict[str, Any]] = []
    seen: set[str] = set()
    for index, split in enumerate(proposed, start=1):
        unit_ids = [str(unit_id) for unit_id in split.get("unit_ids") or []]
        if not unit_ids:
            return [], "agent split suggestion contains an empty subgroup"
        for unit_id in unit_ids:
            if unit_id not in ordered_unit_ids:
                return [], f"agent split suggestion references unknown unit_id={unit_id}"
            if unit_id in seen:
                return [], f"agent split suggestion repeats unit_id={unit_id}"
            seen.add(unit_id)
        normalized.append(
            {
                "split_index": int(split.get("split_index") or index),
                "unit_ids": unit_ids,
                "focus_summary": str(split.get("focus_summary") or "").strip(),
                "rationale": str(split.get("rationale") or "").strip(),
                "direction_tags": [str(tag) for tag in split.get("direction_tags") or []],
            }
        )
    if seen != set(ordered_unit_ids):
        missing = [unit_id for unit_id in ordered_unit_ids if unit_id not in seen]
        return [], f"agent split suggestion does not cover all units; missing={missing}"
    return normalized, ""


def build_agent_split_spec(splits: list[dict[str, Any]], ordered_unit_ids: list[str]) -> str:
    index_map = {unit_id: idx for idx, unit_id in enumerate(ordered_unit_ids, start=1)}
    parts: list[str] = []
    for split in splits:
        indices = [str(index_map[unit_id]) for unit_id in split["unit_ids"]]
        parts.append(",".join(indices))
    return "|".join(parts)


def print_agent_recommendation(
    *,
    advice: dict[str, Any] | None,
    ordered_unit_ids: list[str],
    normalized_splits: list[dict[str, Any]],
    split_error: str,
    split_spec: str,
    title: str,
    detailed: bool,
) -> None:
    print(title)
    if not advice:
        print("  - unavailable")
        return

    print(
        wrap_text(
            f"recommendation={advice.get('recommendation')} confidence={advice.get('confidence')}",
            indent="  ",
        )
    )
    print(wrap_text(f"reasoning: {advice.get('reasoning_summary') or '-'}", indent="  "))
    if split_error:
        print(wrap_text(f"invalid agent split suggestion: {split_error}", indent="  "))
        return
    if normalized_splits:
        print(wrap_text(f"suggested split spec: {split_spec}", indent="  "))

    if not detailed:
        return

    if advice.get("split_basis"):
        print(wrap_text(f"split_basis: {advice.get('split_basis')}", indent="  "))
    print_list("caution_notes", [str(item) for item in advice.get("caution_notes") or []])
    for split in normalized_splits:
        split_indices = [ordered_unit_ids.index(unit_id) + 1 for unit_id in split["unit_ids"]]
        print(
            wrap_text(
                f"split {split.get('split_index')}: indices={split_indices} direction_tags={split.get('direction_tags') or []}",
                indent="  ",
            )
        )
        print(wrap_text(f"focus: {split.get('focus_summary') or '-'}", indent="    "))
        print(wrap_text(f"why: {split.get('rationale') or '-'}", indent="    "))


def display_candidate(
    candidate: GroupCandidate,
    *,
    advice: dict[str, Any] | None,
    advisor_meta: dict[str, Any],
    reviewed_count: int,
    decision_counts: dict[str, int],
    index: int,
    total: int,
) -> tuple[list[dict[str, Any]], str]:
    ordered_unit_ids = [str(unit.get("unit_id") or "") for unit in candidate.units]
    normalized_splits, split_error = normalize_agent_splits(advice, ordered_unit_ids)
    split_spec = build_agent_split_spec(normalized_splits, ordered_unit_ids) if normalized_splits else ""

    print_divider("=")
    print(
        f"[{index}/{total}] group review | reviewed={reviewed_count} | "
        f"pass={decision_counts.get('pass', 0)} split_pass={decision_counts.get('split_pass', 0)} "
        f"reject={decision_counts.get('reject', 0)}"
    )
    print(f"agent status: {advisor_meta.get('status') or '-'}")
    print(f"group_id: {candidate.group_id}")
    print(
        f"priority={candidate.review_priority} score={candidate.review_score} | "
        f"group_size={candidate.group_size} | cohesion={candidate.group.get('cohesion_score')} | "
        f"formation_method={candidate.group.get('formation_method')}"
    )
    print_divider("-")
    print("group centroid")
    print(wrap_text(f"applicability: {candidate.group.get('applicability_centroid_text') or '-'}", indent="  "))
    print(wrap_text(f"mechanism: {candidate.group.get('mechanism_centroid_text') or '-'}", indent="  "))
    print(wrap_text(f"intent: {candidate.group.get('intent_centroid_text') or '-'}", indent="  "))
    print_divider("-")
    print("source distribution")
    source_distribution = build_source_distribution(candidate.units)
    print(wrap_text(f"dataset_counts: {short_json(source_distribution.get('dataset_counts') or {})}", indent="  "))
    print(wrap_text(f"project_counts: {short_json(source_distribution.get('project_counts') or {})}", indent="  "))
    print(wrap_text(f"instance_counts: {short_json(source_distribution.get('instance_counts') or {})}", indent="  "))
    print_divider("-")
    print_agent_recommendation(
        advice=advice,
        ordered_unit_ids=ordered_unit_ids,
        normalized_splits=normalized_splits,
        split_error=split_error,
        split_spec=split_spec,
        title="agent recommendation (summary)",
        detailed=False,
    )
    print_divider("-")
    print(f"member units ({len(candidate.units)})")
    for offset, unit in enumerate(candidate.units, start=1):
        print(f"[unit {offset}] unit_id={unit.get('unit_id')}")
        print(
            wrap_text(
                f"context: {unit.get('source_instance_id')} | {unit.get('focus_class_name')}::{unit.get('focus_method_signature')}",
                indent="  ",
            )
        )
        print(wrap_text(f"applicability: {unit.get('applicability_summary') or '-'}", indent="  "))
        print(wrap_text(f"mechanism: {unit.get('bug_mechanism_summary') or '-'}", indent="  "))
        print(wrap_text(f"intent: {unit.get('injection_intent_summary') or '-'}", indent="  "))
        print("-" * WRAP_WIDTH)

    print_agent_recommendation(
        advice=advice,
        ordered_unit_ids=ordered_unit_ids,
        normalized_splits=normalized_splits,
        split_error=split_error,
        split_spec=split_spec,
        title="agent recommendation",
        detailed=True,
    )
    return normalized_splits, split_spec


def prompt_decision() -> str:
    while True:
        value = input("decision [p=pass, t=split-pass, r=reject, q=quit]: ").strip().lower()
        if value in {"p", "t", "r", "q"}:
            return value
        print("invalid input; use p, t, r, or q")


def parse_split_spec(spec: str, unit_count: int) -> list[list[int]]:
    normalized = spec.strip().replace(" ", "")
    if not normalized:
        raise ValueError("split spec is empty")
    groups: list[list[int]] = []
    seen: set[int] = set()
    for part in normalized.split("|"):
        if not part:
            raise ValueError("split spec contains an empty subgroup")
        indices: list[int] = []
        for token in part.split(","):
            if not token:
                raise ValueError("split spec contains an empty index token")
            index = int(token)
            if index < 1 or index > unit_count:
                raise ValueError(f"split index out of range: {index}")
            if index in seen:
                raise ValueError(f"split index repeated: {index}")
            seen.add(index)
            indices.append(index)
        groups.append(indices)
    if seen != set(range(1, unit_count + 1)):
        missing = sorted(set(range(1, unit_count + 1)) - seen)
        raise ValueError(f"split spec does not cover all units; missing={missing}")
    if len(groups) < 2:
        raise ValueError("split spec must contain at least two subgroups")
    return groups


def prompt_split_groups(
    *,
    candidate: GroupCandidate,
    agent_splits: list[dict[str, Any]],
    agent_split_spec: str,
) -> tuple[list[dict[str, Any]] | None, str, str]:
    ordered_unit_ids = [str(unit.get("unit_id") or "") for unit in candidate.units]
    print("split review")
    if agent_split_spec:
        print(f"  agent suggested split spec: {agent_split_spec}")
        print("  press Enter, 'a', or 'p' to accept it")
        print("  or enter a custom split spec using unit indices, e.g. 1,2|3|4")
    else:
        print("  no valid agent split suggestion is available")
        print("  enter a custom split spec using unit indices, e.g. 1,2|3|4")
    print("  type 'b' to go back to the decision prompt, or 'q' to quit")
    while True:
        raw = input(f"split spec [{agent_split_spec or 'required'}]: ").strip()
        raw_lower = raw.lower()
        if raw_lower in {"q", "quit"}:
            return None, "", "quit"
        if raw_lower in {"b", "back"}:
            return None, "", "back"
        if raw_lower in {"a", "accept", "p"}:
            chosen_spec = agent_split_spec
        elif raw_lower in {"t", "split", "split-pass", "r", "reject"}:
            print("you are editing the split spec now; press Enter to accept the agent suggestion, or type 'b' to go back")
            continue
        else:
            chosen_spec = raw or agent_split_spec
        if not chosen_spec:
            print("no split spec provided")
            continue
        try:
            parsed_groups = parse_split_spec(chosen_spec, len(candidate.units))
            break
        except Exception as exc:
            print(f"invalid split spec: {exc}")
    chosen_unit_groups = [[ordered_unit_ids[index - 1] for index in group] for group in parsed_groups]
    agent_signature = [split["unit_ids"] for split in agent_splits]
    if chosen_unit_groups == agent_signature:
        approved_splits = [
            {
                "split_index": int(split.get("split_index") or offset),
                "unit_ids": list(split["unit_ids"]),
                "representative_unit_id": str(split["unit_ids"][0]),
                "focus_summary": str(split.get("focus_summary") or ""),
                "rationale": str(split.get("rationale") or ""),
                "direction_tags": [str(tag) for tag in split.get("direction_tags") or []],
                "manual_source": "agent",
            }
            for offset, split in enumerate(agent_splits, start=1)
        ]
        return approved_splits, chosen_spec, "agent"

    approved_splits: list[dict[str, Any]] = []
    for offset, unit_ids in enumerate(chosen_unit_groups, start=1):
        unit_map = {str(unit.get("unit_id") or ""): unit for unit in candidate.units}
        first_unit = unit_map[unit_ids[0]]
        approved_splits.append(
            {
                "split_index": offset,
                "unit_ids": list(unit_ids),
                "representative_unit_id": str(unit_ids[0]),
                "focus_summary": str(first_unit.get("bug_mechanism_summary") or "")[:240],
                "rationale": "manual custom split",
                "direction_tags": [],
                "manual_source": "custom",
            }
        )
    return approved_splits, chosen_spec, "custom"


def prompt_note(label: str) -> str:
    while True:
        value = input(f"{label} note: ").strip()
        if value:
            return value
        print("note cannot be empty")


def build_result_record(
    *,
    candidate: GroupCandidate,
    advice: dict[str, Any] | None,
    advisor_meta: dict[str, Any],
    decision: str,
    note: str,
    approved_splits: list[dict[str, Any]] | None,
    split_spec: str,
    split_source: str,
) -> dict[str, Any]:
    source_distribution = build_source_distribution(candidate.units)
    return {
        "reviewed_at": utc_now_iso(),
        "group_id": candidate.group_id,
        "schema_version": "bugforge.skill_library.v2.manual_group_review.v1",
        "manual_decision": decision,
        "manual_note": note,
        "review_priority": candidate.review_priority,
        "review_score": candidate.review_score,
        "group_size": candidate.group_size,
        "formation_method": candidate.group.get("formation_method"),
        "group_cohesion_score": candidate.group.get("cohesion_score"),
        "representative_unit_id": candidate.group.get("representative_unit_id"),
        "member_unit_ids": [str(unit.get("unit_id") or "") for unit in candidate.units],
        "dataset_span": count_keys(source_distribution.get("dataset_counts")),
        "project_span": count_keys(source_distribution.get("project_counts")),
        "instance_span": count_keys(source_distribution.get("instance_counts")),
        "source_distribution": source_distribution,
        "agent_recommendation": (advice or {}).get("recommendation"),
        "agent_confidence": (advice or {}).get("confidence"),
        "agent_reasoning_summary": (advice or {}).get("reasoning_summary"),
        "agent_split_basis": (advice or {}).get("split_basis"),
        "agent_caution_notes": (advice or {}).get("caution_notes") or [],
        "agent_proposed_splits": (advice or {}).get("proposed_splits") or [],
        "agent_provider": advisor_meta.get("provider"),
        "agent_model": advisor_meta.get("model"),
        "agent_status": advisor_meta.get("status"),
        "agent_usage": advisor_meta.get("usage") or {},
        "approved_split_count": len(approved_splits or []),
        "approved_splits": approved_splits or [],
        "manual_split_spec": split_spec,
        "manual_split_source": split_source,
    }


def mark_review_complete(
    *,
    groups_path: Path,
    summary_units_path: Path,
    results_path: Path,
    complete_path: Path,
    reviewed_groups_path: Path,
) -> None:
    groups = load_jsonl(groups_path)
    summary_units = load_jsonl(summary_units_path)
    summary_unit_map = {
        str(row.get("unit_id") or ""): row
        for row in summary_units
        if row.get("unit_id")
    }
    group_ids = [str(row.get("group_id") or "") for row in groups if row.get("group_id")]
    reviewed_map = load_reviewed_group_ids(results_path)
    final_map = {group_id: row for group_id, row in reviewed_map.items() if is_final_decision(row)}

    missing = [group_id for group_id in group_ids if group_id not in final_map]
    if missing:
        preview = ", ".join(missing[:10])
        suffix = "" if len(missing) <= 10 else f" ... (+{len(missing) - 10} more)"
        raise ValueError(
            f"cannot mark review complete: {len(missing)} groups are still missing final decisions: {preview}{suffix}"
        )

    reviewed_groups = build_reviewed_groups(
        groups=groups,
        final_map=final_map,
        summary_unit_map=summary_unit_map,
    )
    write_jsonl(reviewed_groups_path, reviewed_groups)

    decision_counter = Counter(str(row.get("manual_decision") or "") for row in final_map.values())
    reviewed_group_size_counter = Counter(int(row.get("group_size") or 0) for row in reviewed_groups)
    payload = {
        "schema_version": "bugforge.skill_library.v2.manual_group_review_complete.v1",
        "generated_at": utc_now_iso(),
        "groups_path": str(groups_path),
        "summary_units_path": str(summary_units_path),
        "results_path": str(results_path),
        "reviewed_groups_path": str(reviewed_groups_path),
        "group_file_fingerprint": file_fingerprint(groups_path),
        "summary_units_file_fingerprint": file_fingerprint(summary_units_path),
        "results_file_fingerprint": file_fingerprint(results_path),
        "reviewed_groups_file_fingerprint": file_fingerprint(reviewed_groups_path),
        "group_count": len(group_ids),
        "reviewed_group_count": len(final_map),
        "expanded_group_count": len(reviewed_groups),
        "decision_counts": dict(sorted(decision_counter.items())),
        "expanded_group_size_distribution": {
            str(size): count
            for size, count in sorted(reviewed_group_size_counter.items())
        },
    }
    write_json(complete_path, payload)
    print(f"marked manual group review complete: {complete_path}")
    print(f"exported reviewed evidence groups: {reviewed_groups_path} (count={len(reviewed_groups)})")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Interactive manual review for evidence groups before skill synthesis."
    )
    parser.add_argument("--groups-path", type=Path, default=DEFAULT_GROUPS_PATH)
    parser.add_argument("--reviewed-groups-path", type=Path, default=DEFAULT_REVIEWED_GROUPS_PATH)
    parser.add_argument("--summary-units-path", type=Path, default=DEFAULT_SUMMARY_UNITS_PATH)
    parser.add_argument("--output-path", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--complete-path", type=Path, default=DEFAULT_COMPLETE_PATH)
    parser.add_argument("--agent-config-path", type=Path, default=DEFAULT_AGENT_CONFIG_PATH)
    parser.add_argument("--group-id", default="", help="Review only one group_id.")
    parser.add_argument("--limit", type=int, default=0, help="Maximum number of groups to inspect in this run.")
    parser.add_argument("--preview", action="store_true", help="Display candidates without prompting or writing results.")
    parser.add_argument("--no-agent", action="store_true", help="Disable agent split advice.")
    parser.add_argument(
        "--mark-complete",
        action="store_true",
        help="Validate full coverage and write the manual-review completion marker for the current evidence_groups artifact.",
    )
    parser.add_argument(
        "--include-reviewed",
        action="store_true",
        help="Include groups that already have a final manual decision in the output file.",
    )
    args = parser.parse_args()

    if args.mark_complete:
        mark_review_complete(
            groups_path=args.groups_path,
            summary_units_path=args.summary_units_path,
            results_path=args.output_path,
            complete_path=args.complete_path,
            reviewed_groups_path=args.reviewed_groups_path,
        )
        return

    groups = load_jsonl(args.groups_path)
    summary_units = load_jsonl(args.summary_units_path)
    summary_unit_map = {
        str(row.get("unit_id") or ""): row
        for row in summary_units
        if row.get("unit_id")
    }
    reviewed_map = load_reviewed_group_ids(args.output_path)

    candidates = build_candidates(
        groups,
        summary_unit_map,
        reviewed_map=reviewed_map,
        include_reviewed=args.include_reviewed,
        only_group_id=args.group_id or None,
    )
    if args.limit > 0:
        candidates = candidates[: args.limit]

    if not candidates:
        print("no group candidates to review")
        return

    advisor = GroupAdviceClient(
        enabled=not args.no_agent,
        agent_config_path=args.agent_config_path,
    )

    decision_counts: Counter[str] = Counter(
        str(row.get("manual_decision") or "")
        for row in reviewed_map.values()
        if is_final_decision(row)
    )
    reviewed_count = sum(decision_counts.values())

    for index, candidate in enumerate(candidates, start=1):
        agent_payload = build_agent_payload(candidate)
        advice, advisor_meta = advisor.suggest(agent_payload)
        normalized_splits, split_spec = display_candidate(
            candidate,
            advice=advice,
            advisor_meta=advisor_meta,
            reviewed_count=reviewed_count,
            decision_counts=decision_counts,
            index=index,
            total=len(candidates),
        )

        if args.preview:
            continue

        while True:
            action = prompt_decision()
            if action == "q":
                print("review session stopped")
                return

            approved_splits: list[dict[str, Any]] | None = None
            chosen_split_spec = ""
            split_source = ""
            if action == "p":
                manual_decision = "pass"
                note = prompt_note("pass")
                break
            if action == "t":
                manual_decision = "split_pass"
                approved_splits, chosen_split_spec, split_source = prompt_split_groups(
                    candidate=candidate,
                    agent_splits=normalized_splits,
                    agent_split_spec=split_spec,
                )
                if split_source == "quit":
                    print("review session stopped")
                    return
                if split_source == "back":
                    print("returning to decision prompt")
                    continue
                note = prompt_note("split-pass")
                break

            manual_decision = "reject"
            note = prompt_note("reject")
            break

        record = build_result_record(
            candidate=candidate,
            advice=advice,
            advisor_meta=advisor_meta,
            decision=manual_decision,
            note=note,
            approved_splits=approved_splits,
            split_spec=chosen_split_spec,
            split_source=split_source,
        )
        append_jsonl(args.output_path, record)
        reviewed_count += 1
        decision_counts.update([manual_decision])
        print(f"recorded {manual_decision} for {candidate.group_id}")

    if args.preview:
        print("preview complete; no results were written")
    else:
        print("review session complete")
        print(args.output_path)


if __name__ == "__main__":
    main()

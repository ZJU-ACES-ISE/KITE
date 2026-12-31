from __future__ import annotations

import argparse
import json
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any

from common import (
    ProgressBar,
    add_token_usage,
    append_jsonl,
    compact_ws,
    empty_token_usage,
    ensure_dir,
    load_config,
    now_iso,
    read_jsonl,
    read_jsonl_if_exists,
    rel_to_code,
    stable_id,
    unique_list,
    write_json,
    write_jsonl,
)
from schemas import make_skill_group_review_record, make_skill_index_record, make_skill_record, make_skill_review_event
from skill_group_review_agent import review_group_for_skill_library
from skill_synthesis_agent import synthesize_skill_from_group


def score_round(value: float) -> float:
    return round(max(0.0, min(float(value or 0.0), 1.0)), 4)


def clip_text(text: str | None, limit: int) -> str:
    value = text or ""
    if limit <= 0:
        return ""
    if len(value) <= limit:
        return value
    keep = max((limit - 7) // 2, 16)
    return value[:keep] + "\n...\n" + value[-keep:]


def safe_dir_name(value: str) -> str:
    return re.sub(r'[<>:"/\\|?*]+', "_", value).strip() or "skill"


def maybe_agent_io(
    provider_meta: dict[str, Any],
    request_payload: dict[str, Any],
    response_payload: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    if bool(provider_meta.get("record_full_io", True)):
        return request_payload, response_payload
    return {}, {}


def first_non_empty_text(*values: Any) -> str:
    for value in values:
        text = compact_ws(str(value or ""))
        if text:
            return text
    return ""


def build_source_distribution(summary_units: list[dict[str, Any]]) -> dict[str, Any]:
    dataset_counts = Counter(compact_ws(str(unit.get("dataset") or "")) for unit in summary_units)
    dataset_counts.pop("", None)
    project_counts = Counter(compact_ws(str(unit.get("project_id") or "")) for unit in summary_units)
    project_counts.pop("", None)
    instance_counts = Counter(compact_ws(str(unit.get("source_instance_id") or "")) for unit in summary_units)
    instance_counts.pop("", None)
    return {
        "dataset_counts": dict(sorted(dataset_counts.items())),
        "project_counts": dict(sorted(project_counts.items())),
        "instance_counts": dict(sorted(instance_counts.items())),
    }


def select_bug_instance_ids(
    config: dict[str, Any],
    limit: int | None,
    instance_id: str | None,
) -> list[str]:
    bug_instances = read_jsonl(config["_output_paths"]["bug_instances"])
    if instance_id:
        bug_instances = [item for item in bug_instances if str(item.get("instance_id") or "") == instance_id]
    if limit is not None:
        bug_instances = bug_instances[:limit]
    return [
        str(item.get("instance_id") or "")
        for item in bug_instances
        if str(item.get("instance_id") or "")
    ]


def selected_evidence_groups_path(paths: dict[str, Path]) -> Path:
    reviewed_groups_path = paths.get("reviewed_evidence_groups")
    if isinstance(reviewed_groups_path, Path) and reviewed_groups_path.exists():
        return reviewed_groups_path
    return paths["evidence_groups"]


def select_groups(
    config: dict[str, Any],
    limit: int | None,
    instance_id: str | None,
    unit_id: str | None,
    group_id: str | None,
) -> tuple[list[dict[str, Any]], list[str], dict[str, dict[str, Any]], dict[str, dict[str, Any]], Path]:
    paths = config["_output_paths"]
    summary_units = read_jsonl(paths["summary_units"])
    enriched_units = read_jsonl(paths["enriched_units"])
    summary_map = {
        str(item.get("unit_id") or ""): item
        for item in summary_units
        if str(item.get("unit_id") or "")
    }
    enriched_map = {
        str(item.get("unit_id") or ""): item
        for item in enriched_units
        if str(item.get("unit_id") or "")
    }
    groups_path = selected_evidence_groups_path(paths)
    groups = read_jsonl(groups_path)

    if group_id:
        groups = [
            item
            for item in groups
            if (
                str(item.get("group_id") or "") == group_id
                or str(item.get("source_group_id") or "") == group_id
            )
        ]
        groups.sort(key=lambda item: str(item.get("group_id") or ""))
        return groups, [], summary_map, enriched_map, groups_path

    selected_instance_ids = select_bug_instance_ids(config, limit, instance_id)
    selected_instance_id_set = set(selected_instance_ids)
    selection_active = bool(limit is not None or instance_id or unit_id)
    if selection_active:
        restrict_by_instance_scope = bool(limit is not None or instance_id)
        allowed_unit_ids = {
            unit_key
            for unit_key, summary in summary_map.items()
            if (
                not restrict_by_instance_scope
                or str(summary.get("source_instance_id") or "") in selected_instance_id_set
            )
        }
        if restrict_by_instance_scope and not selected_instance_id_set:
            allowed_unit_ids = set()
        if unit_id:
            allowed_unit_ids &= {unit_id}
        filtered_groups: list[dict[str, Any]] = []
        for group in groups:
            member_unit_ids = unique_list(group.get("member_unit_ids"))
            if not member_unit_ids:
                continue
            if unit_id and unit_id not in set(member_unit_ids):
                continue
            if set(member_unit_ids).issubset(allowed_unit_ids):
                filtered_groups.append(group)
        groups = filtered_groups

    groups.sort(
        key=lambda item: (
            -int(item.get("group_size") or 0),
            str(item.get("group_id") or ""),
        )
    )
    return groups, selected_instance_ids, summary_map, enriched_map, groups_path


def append_review(
    review_events: list[dict[str, Any]],
    *,
    group: dict[str, Any] | None,
    reason: str,
    message: str,
    metadata: dict[str, Any] | None = None,
    skill_id: str | None = None,
    unit: dict[str, Any] | None = None,
) -> None:
    payload: dict[str, Any] = {
        "skill_id": skill_id,
        "group_id": group.get("group_id") if group else None,
        "reason": reason,
        "message": message,
        "metadata": metadata or {},
    }
    if unit:
        payload.update(
            {
                "unit_id": unit.get("unit_id"),
                "instance_id": unit.get("source_instance_id"),
                "dataset": unit.get("dataset"),
                "project_id": unit.get("project_id"),
                "file_path": unit.get("file_path"),
            }
        )
    review_events.append(make_skill_review_event(payload))


def is_agent_input_too_large_error(error: Exception) -> bool:
    return "AGENT_INPUT_TOO_LARGE:" in str(error or "")


def shrink_char_levels(max_chars: int) -> list[int]:
    current = max(0, int(max_chars))
    levels: list[int] = []
    while current > 0:
        if current not in levels:
            levels.append(current)
        next_value = int(current * 0.5)
        if next_value >= current:
            next_value = current - 1
        current = next_value
    if 0 not in levels:
        levels.append(0)
    return levels


def descending_int_levels(max_value: int, min_value: int) -> list[int]:
    upper = max(0, int(max_value))
    lower = max(0, int(min_value))
    levels = list(range(upper, lower - 1, -1))
    return levels if levels else [lower]


def payload_char_count(payload: dict[str, Any]) -> int:
    return len(json.dumps(payload, ensure_ascii=False))


def representative_sort_key(summary_unit: dict[str, Any]) -> tuple[str, str, str]:
    return (
        str(summary_unit.get("project_id") or ""),
        str(summary_unit.get("source_instance_id") or ""),
        str(summary_unit.get("unit_id") or ""),
    )


def select_representatives(
    group: dict[str, Any],
    summary_members: list[dict[str, Any]],
    limit: int,
    prefer_cross_project_examples: bool,
) -> list[dict[str, Any]]:
    if limit <= 0 or not summary_members:
        return []
    summary_by_id = {
        str(item.get("unit_id") or ""): item
        for item in summary_members
        if str(item.get("unit_id") or "")
    }
    selected: list[dict[str, Any]] = []
    selected_ids: set[str] = set()
    representative_unit_id = str(group.get("representative_unit_id") or "")
    if representative_unit_id and representative_unit_id in summary_by_id:
        selected.append(summary_by_id[representative_unit_id])
        selected_ids.add(representative_unit_id)

    remaining = [
        item
        for item in sorted(summary_members, key=representative_sort_key)
        if str(item.get("unit_id") or "") not in selected_ids
    ]

    if prefer_cross_project_examples:
        seen_projects = {
            str(item.get("project_id") or "")
            for item in selected
            if str(item.get("project_id") or "")
        }
        diversified: list[dict[str, Any]] = []
        residual: list[dict[str, Any]] = []
        for item in remaining:
            project_id = str(item.get("project_id") or "")
            if project_id and project_id not in seen_projects:
                diversified.append(item)
                seen_projects.add(project_id)
            else:
                residual.append(item)
        remaining = diversified + residual

    for item in remaining:
        if len(selected) >= limit:
            break
        selected.append(item)
        selected_ids.add(str(item.get("unit_id") or ""))
    return selected[:limit]


def build_representative_example(
    summary_unit: dict[str, Any],
    enriched_unit: dict[str, Any] | None,
    stage_config: dict[str, Any],
    *,
    summary_chars: int | None = None,
    raw_snippet_chars: int | None = None,
) -> dict[str, Any]:
    raw = ((enriched_unit or {}).get("representation") or {}).get("raw") or {}
    summary_chars = int(stage_config.get("max_summary_chars") or 320) if summary_chars is None else int(summary_chars)
    raw_snippet_chars = int(stage_config.get("max_raw_snippet_chars") or 220) if raw_snippet_chars is None else int(raw_snippet_chars)
    return {
        "unit_id": summary_unit.get("unit_id"),
        "source_instance_id": summary_unit.get("source_instance_id"),
        "dataset": summary_unit.get("dataset"),
        "project_id": summary_unit.get("project_id"),
        "focus_class_name": summary_unit.get("focus_class_name"),
        "focus_method_signature": summary_unit.get("focus_method_signature"),
        "applicability_summary": clip_text(
            str(summary_unit.get("applicability_summary") or ""),
            summary_chars,
        ),
        "bug_mechanism_summary": clip_text(
            str(summary_unit.get("bug_mechanism_summary") or ""),
            summary_chars,
        ),
        "injection_intent_summary": clip_text(
            str(summary_unit.get("injection_intent_summary") or ""),
            summary_chars,
        ),
        "raw_before": clip_text(
            str(raw.get("before") or ""),
            raw_snippet_chars,
        ),
        "raw_after": clip_text(
            str(raw.get("after") or ""),
            raw_snippet_chars,
        ),
    }


def build_agent_payload(
    group: dict[str, Any],
    representative_examples: list[dict[str, Any]],
    source_distribution: dict[str, Any],
    *,
    centroid_summary_chars: int | None = None,
) -> dict[str, Any]:
    centroid_summary_chars = int(centroid_summary_chars or 320)
    return {
        "group_id": group.get("group_id"),
        "group_size": int(group.get("group_size") or 0),
        "formation_method": group.get("formation_method"),
        "group_cohesion_score": group.get("cohesion_score"),
        "centroid_applicability_summary": clip_text(group.get("applicability_centroid_text"), centroid_summary_chars),
        "centroid_bug_mechanism_summary": clip_text(group.get("mechanism_centroid_text"), centroid_summary_chars),
        "centroid_injection_intent_summary": clip_text(group.get("intent_centroid_text"), centroid_summary_chars),
        "representative_examples": representative_examples,
        "source_distribution": source_distribution,
    }


def stage_config_value(
    stage_config: dict[str, Any],
    field_name: str,
    default: int,
    *,
    prefix: str | None = None,
) -> int:
    if prefix:
        prefixed_key = f"{prefix}_{field_name}"
        prefixed_value = stage_config.get(prefixed_key)
        if prefixed_value is not None:
            return int(prefixed_value)
    value = stage_config.get(field_name)
    if value is None:
        return int(default)
    return int(value)


def build_fitted_agent_payload(
    *,
    group: dict[str, Any],
    summary_members: list[dict[str, Any]],
    enriched_map: dict[str, dict[str, Any]],
    stage_config: dict[str, Any],
    config_prefix: str | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any], dict[str, Any], dict[str, Any]]:
    max_payload_chars = stage_config_value(stage_config, "max_payload_chars", 40000, prefix=config_prefix)
    rep_levels = descending_int_levels(
        stage_config_value(stage_config, "representative_unit_limit", 3, prefix=config_prefix),
        stage_config_value(stage_config, "min_representative_unit_limit", 1, prefix=config_prefix),
    )
    summary_levels = shrink_char_levels(stage_config_value(stage_config, "max_summary_chars", 320, prefix=config_prefix))
    raw_levels = shrink_char_levels(stage_config_value(stage_config, "max_raw_snippet_chars", 220, prefix=config_prefix))
    centroid_levels = shrink_char_levels(stage_config_value(stage_config, "max_centroid_summary_chars", 320, prefix=config_prefix))
    attempts: list[dict[str, Any]] = []
    source_distribution = build_source_distribution(summary_members)
    last_payload: dict[str, Any] | None = None
    last_representatives: list[dict[str, Any]] = []
    last_examples: list[dict[str, Any]] = []
    rep_rounds = [(rep_limit, summary_levels[0], raw_levels[0], centroid_levels[0]) for rep_limit in rep_levels]
    char_rounds = [
        (
            rep_levels[-1],
            summary_levels[min(idx, len(summary_levels) - 1)],
            raw_levels[min(idx, len(raw_levels) - 1)],
            centroid_levels[min(idx, len(centroid_levels) - 1)],
        )
        for idx in range(1, max(len(summary_levels), len(raw_levels), len(centroid_levels)))
    ]
    for rep_limit, summary_chars, raw_chars, centroid_chars in rep_rounds + char_rounds:
        representatives = select_representatives(
            group=group,
            summary_members=summary_members,
            limit=rep_limit,
            prefer_cross_project_examples=bool(stage_config.get("prefer_cross_project_examples", True)),
        )
        representative_examples = [
            build_representative_example(
                summary_unit=summary_member,
                enriched_unit=enriched_map.get(str(summary_member.get("unit_id") or "")),
                stage_config=stage_config,
                summary_chars=summary_chars,
                raw_snippet_chars=raw_chars,
            )
            for summary_member in representatives
        ]
        payload = build_agent_payload(
            group=group,
            representative_examples=representative_examples,
            source_distribution=source_distribution,
            centroid_summary_chars=centroid_chars,
        )
        char_count = payload_char_count(payload)
        attempts.append(
            {
                "representative_limit": rep_limit,
                "summary_chars": summary_chars,
                "raw_snippet_chars": raw_chars,
                "centroid_summary_chars": centroid_chars,
                "payload_chars": char_count,
            }
        )
        last_payload = payload
        last_representatives = representatives
        last_examples = representative_examples
        if char_count <= max_payload_chars:
            return representatives, representative_examples, source_distribution, payload, {
                "fit": True,
                "payload_chars": char_count,
                "max_payload_chars": max_payload_chars,
                "representative_limit": rep_limit,
                "summary_chars": summary_chars,
                "raw_snippet_chars": raw_chars,
                "centroid_summary_chars": centroid_chars,
                "attempts": attempts,
            }
    return last_representatives, last_examples, source_distribution, last_payload or {}, {
        "fit": False,
        "payload_chars": payload_char_count(last_payload or {}),
        "max_payload_chars": max_payload_chars,
        "representative_limit": 0,
        "summary_chars": 0,
        "raw_snippet_chars": 0,
        "centroid_summary_chars": 0,
        "attempts": attempts,
    }


def build_fitted_group_review_agent_payload(
    *,
    group: dict[str, Any],
    summary_members: list[dict[str, Any]],
    enriched_map: dict[str, dict[str, Any]],
    stage_config: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any], dict[str, Any], dict[str, Any]]:
    return build_fitted_agent_payload(
        group=group,
        summary_members=summary_members,
        enriched_map=enriched_map,
        stage_config=stage_config,
        config_prefix="group_review",
    )


def build_fitted_skill_agent_payload(
    *,
    group: dict[str, Any],
    summary_members: list[dict[str, Any]],
    enriched_map: dict[str, dict[str, Any]],
    stage_config: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any], dict[str, Any], dict[str, Any]]:
    return build_fitted_agent_payload(
        group=group,
        summary_members=summary_members,
        enriched_map=enriched_map,
        stage_config=stage_config,
        config_prefix=None,
    )


def group_review_is_accepted(record: dict[str, Any] | None) -> bool:
    if not record:
        return False
    return compact_ws(str(record.get("decision") or "")).lower() == "accept"


def reviewed_group_review_mode(stage_config: dict[str, Any]) -> str:
    if bool(stage_config.get("skip_group_review_for_reviewed_groups", False)):
        return "none"
    raw_mode = compact_ws(str(stage_config.get("reviewed_group_review_mode") or "all")).lower().replace("-", "_")
    if raw_mode in {"all", "split_pass_only", "none"}:
        return raw_mode
    return "all"


def is_reviewed_evidence_group(group: dict[str, Any]) -> bool:
    return compact_ws(str(group.get("schema_version") or "")) == "bugforge.skill_library.v2.reviewed_evidence_group.v1"


def reviewed_group_should_skip_group_review(group: dict[str, Any], stage_config: dict[str, Any]) -> bool:
    if not is_reviewed_evidence_group(group):
        return False
    review_decision = compact_ws(str(group.get("review_decision") or ""))
    mode = reviewed_group_review_mode(stage_config)
    if mode == "none":
        return review_decision in {"pass", "split_pass"}
    if mode == "split_pass_only":
        return review_decision == "pass"
    return False


def build_reviewed_group_accept_record(
    group: dict[str, Any],
    *,
    representative_unit_ids: list[str],
    source_distribution: dict[str, Any],
) -> dict[str, Any]:
    mechanism_summary = clip_text(
        first_non_empty_text(
            group.get("approved_split_focus_summary"),
            group.get("mechanism_centroid_text"),
            group.get("intent_centroid_text"),
        ),
        320,
    )
    review_decision = compact_ws(str(group.get("review_decision") or ""))
    decision_reason = "Accepted directly because this group already passed manual evidence-group review."
    if review_decision == "pass":
        decision_reason += " No extra eligibility review is required for reviewed pass groups."
    elif review_decision == "split_pass":
        decision_reason += " The reviewed subgroup is being promoted directly to skill synthesis."
    return make_skill_group_review_record(
        {
            "group_id": group.get("group_id"),
            "group_size": int(group.get("group_size") or 0),
            "singleton_group": bool(group.get("singleton_group", False)),
            "representative_unit_ids": representative_unit_ids,
            "source_distribution": source_distribution,
            "decision": "accept",
            "confidence": "high",
            "behavioral_signal": "strong",
            "injectability": "high",
            "generalizability": "medium",
            "decision_reason": decision_reason,
            "skill_value_summary": mechanism_summary or "Accepted reviewed evidence group for direct skill synthesis.",
            "caution_notes": [],
            "provider": "manual_review",
            "model": "reviewed_evidence_groups",
            "usage": empty_token_usage(),
            "request": {},
            "response": {},
        }
    )


def mark_group_review_rejected_after_synthesis_failure(
    group_review_record: dict[str, Any],
    *,
    failure_reason: str,
) -> None:
    message = compact_ws(failure_reason) or "Skill synthesis failed and fallback is disabled."
    group_review_record["decision"] = "reject"
    group_review_record["confidence"] = "low"
    group_review_record["decision_reason"] = f"Rejected after skill synthesis failure: {message}"
    group_review_record["skill_value_summary"] = "Rejected because skill synthesis failed and fallback is disabled."
    caution_notes = unique_list(list(group_review_record.get("caution_notes") or []) + ["rejected_after_synthesis_failure"])
    group_review_record["caution_notes"] = caution_notes


def skill_fields_complete(response_payload: dict[str, Any]) -> bool:
    required_fields = (
        "skill_name",
        "applicability_summary",
        "bug_mechanism_summary",
        "injection_intent_summary",
        "expected_failure_signal",
    )
    return all(compact_ws(str(response_payload.get(field_name) or "")) for field_name in required_fields)


def fallback_skill_name(group: dict[str, Any]) -> str:
    base = compact_ws(str(group.get("mechanism_centroid_text") or ""))
    lowered = base.lower()
    if not lowered:
        return "Reusable bug pattern"

    heuristic_patterns = [
        (r"\blacks?\s+([^,.]+)", "Missing {}"),
        (r"\blacked\s+([^,.]+)", "Missing {}"),
        (r"\bmissing\s+(?:a|an|the)?\s*([^,.]+)", "Missing {}"),
        (r"\bomitted\s+([^,.]+)", "Omitted {}"),
        (r"\bignores?\s+([^,.]+)", "Ignored {}"),
        (r"\bunconditionally\s+([^,.]+)", "Unconditional {}"),
    ]
    for pattern, template in heuristic_patterns:
        match = re.search(pattern, lowered)
        if not match:
            continue
        phrase = compact_ws(match.group(1))
        phrase = re.split(r"\b(?:so|because|when|while|and)\b", phrase, maxsplit=1)[0].strip()
        if not phrase:
            continue
        words = phrase.split(" ")
        phrase = " ".join(words[:5])
        candidate = template.format(phrase)
        return candidate[:1].upper() + candidate[1:]

    trimmed = re.split(r"[,.]", base, maxsplit=1)[0].strip()
    words = trimmed.split(" ")
    if not words:
        return "Reusable bug pattern"
    title = " ".join(words[:6])
    return title[:1].upper() + title[1:]


def build_fallback_skill(
    group: dict[str, Any],
    representative_examples: list[dict[str, Any]],
) -> dict[str, Any]:
    applicability = compact_ws(str(group.get("applicability_centroid_text") or ""))
    mechanism = compact_ws(str(group.get("mechanism_centroid_text") or ""))
    intent = compact_ws(str(group.get("intent_centroid_text") or ""))
    if not applicability and representative_examples:
        applicability = compact_ws(str(representative_examples[0].get("applicability_summary") or ""))
    if not mechanism and representative_examples:
        mechanism = compact_ws(str(representative_examples[0].get("bug_mechanism_summary") or ""))
    if not intent and representative_examples:
        intent = compact_ws(str(representative_examples[0].get("injection_intent_summary") or ""))
    return {
        "skill_name": fallback_skill_name(group),
        "focus_keywords": [],
        "applicability_summary": applicability or "Apply only when the local code context clearly matches this evidence group.",
        "bug_mechanism_summary": mechanism or "This evidence group captures one recurring local bug mechanism.",
        "injection_intent_summary": intent or "Recreate the same local fault shape in a semantically similar code site.",
        "unsafe_contexts": [],
        "expected_failure_signal": "Behavior on the corrected scenario should diverge from the fixed implementation.",
    }


def build_skill_eligibility_review(review_record: dict[str, Any]) -> dict[str, Any]:
    return {
        "decision": review_record.get("decision"),
        "confidence": review_record.get("confidence"),
        "behavioral_signal": review_record.get("behavioral_signal"),
        "injectability": review_record.get("injectability"),
        "generalizability": review_record.get("generalizability"),
        "decision_reason": review_record.get("decision_reason"),
        "skill_value_summary": review_record.get("skill_value_summary"),
        "caution_notes": unique_list(review_record.get("caution_notes") or []),
    }


def build_retrieval_text(skill_payload: dict[str, Any]) -> str:
    parts: list[str] = [
        compact_ws(str(skill_payload.get("skill_name") or "")),
        " ".join(unique_list(skill_payload.get("focus_keywords") or [])),
        compact_ws(str(skill_payload.get("applicability_summary") or "")),
        compact_ws(str(skill_payload.get("bug_mechanism_summary") or "")),
        compact_ws(str(skill_payload.get("injection_intent_summary") or "")),
        "; ".join(unique_list(skill_payload.get("unsafe_contexts") or [])),
        compact_ws(str(skill_payload.get("expected_failure_signal") or "")),
    ]
    return "\n".join(part for part in parts if part)


def build_skill_library(
    config_path: str | None = None,
    limit: int | None = None,
    instance_id: str | None = None,
    unit_id: str | None = None,
    group_id: str | None = None,
) -> dict[str, Any]:
    started = time.perf_counter()
    config = load_config(config_path)
    paths = config["_output_paths"]
    stage_config = config["skill_library_stage"]
    checkpoint_every = max(1, int(config.get("agent_output_checkpoint_every") or 100))
    resume_enabled = bool(config.get("skip_existing_agent_outputs", True))

    selected_groups, selected_instance_ids, summary_map, enriched_map, selected_groups_path = select_groups(
        config=config,
        limit=limit,
        instance_id=instance_id,
        unit_id=unit_id,
        group_id=group_id,
    )

    skill_records: list[dict[str, Any]] = read_jsonl_if_exists(paths["skill_registry"]) if resume_enabled else []
    skill_index_records: list[dict[str, Any]] = read_jsonl_if_exists(paths["skill_index"]) if resume_enabled else []
    group_review_records: list[dict[str, Any]] = read_jsonl_if_exists(paths["skill_group_review"]) if resume_enabled else []
    review_events: list[dict[str, Any]] = read_jsonl_if_exists(paths["skill_synthesis_review"]) if resume_enabled else []
    new_skill_records: list[dict[str, Any]] = []
    new_skill_index_records: list[dict[str, Any]] = []
    new_group_review_records: list[dict[str, Any]] = []
    new_review_events: list[dict[str, Any]] = []
    group_review_map = {
        str(item.get("group_id") or ""): item
        for item in group_review_records
        if str(item.get("group_id") or "")
    }
    total_usage = empty_token_usage()
    group_review_usage = empty_token_usage()
    skill_synthesis_usage = empty_token_usage()
    provider_counter: Counter[str] = Counter()
    model_counter: Counter[str] = Counter()
    group_review_provider_counter: Counter[str] = Counter()
    group_review_model_counter: Counter[str] = Counter()
    skill_synthesis_provider_counter: Counter[str] = Counter()
    skill_synthesis_model_counter: Counter[str] = Counter()
    group_review_agent_call_count = 0
    skill_synthesis_agent_call_count = 0
    processed_group_ids = {
        str(item.get("source_group_id") or "")
        for item in skill_records
        if str(item.get("source_group_id") or "")
    }
    processed_group_ids.update(
        group_id_key
        for group_id_key, item in group_review_map.items()
        if compact_ws(str(item.get("decision") or "")).lower() == "reject"
    )
    processed_group_ids.update(
        str(item.get("group_id") or "")
        for item in review_events
        if str(item.get("group_id") or "")
    )
    resume_skipped_group_count = 0
    newly_processed_group_count = 0
    checkpoint_flush_count = 0

    def flush_checkpoint() -> None:
        nonlocal checkpoint_flush_count
        if not (new_skill_records or new_skill_index_records or new_group_review_records or new_review_events):
            return
        append_jsonl(paths["skill_registry"], new_skill_records)
        append_jsonl(paths["skill_index"], new_skill_index_records)
        append_jsonl(paths["skill_group_review"], new_group_review_records)
        append_jsonl(paths["skill_synthesis_review"], new_review_events)
        new_skill_records.clear()
        new_skill_index_records.clear()
        new_group_review_records.clear()
        new_review_events.clear()
        checkpoint_flush_count += 1

    def progress_detail() -> str:
        accepted_count = sum(1 for item in group_review_records if group_review_is_accepted(item))
        rejected_count = sum(1 for item in group_review_records if not group_review_is_accepted(item))
        return (
            f"skills={len(skill_records)} accepted={accepted_count} "
            f"rejected={rejected_count} review={len(review_events)} resumed={resume_skipped_group_count}"
        )

    progress = ProgressBar("6.6 skill library", len(selected_groups))

    for index, group in enumerate(selected_groups, start=1):
        group_key = str(group.get("group_id") or "")
        if resume_enabled and group_key and group_key in processed_group_ids:
            resume_skipped_group_count += 1
            progress.update(current=index, detail=progress_detail())
            continue
        member_unit_ids = unique_list(group.get("member_unit_ids"))
        summary_members = [summary_map[unit_id_value] for unit_id_value in member_unit_ids if unit_id_value in summary_map]
        missing_summary_unit_ids = [unit_id_value for unit_id_value in member_unit_ids if unit_id_value not in summary_map]
        if not summary_members:
            append_review(
                review_events,
                group=group,
                reason="insufficient_summary_evidence",
                message="Evidence group was skipped because no recoverable summary evidence was available for review.",
                metadata={
                    "recoverable_summary_unit_count": len(summary_members),
                    "member_unit_count": len(member_unit_ids),
                    "missing_summary_unit_ids": missing_summary_unit_ids,
                },
            )
            new_review_events.append(review_events[-1])
            if group_key:
                processed_group_ids.add(group_key)
            newly_processed_group_count += 1
            if newly_processed_group_count % checkpoint_every == 0:
                flush_checkpoint()
            progress.update(current=index, detail=progress_detail())
            continue

        group_review_record = group_review_map.get(group_key) if group_key else None
        if group_review_record is None:
            review_representatives, review_examples, review_source_distribution, review_payload, review_payload_fit_meta = build_fitted_group_review_agent_payload(
                group=group,
                summary_members=summary_members,
                enriched_map=enriched_map,
                stage_config=stage_config,
            )
            if reviewed_group_should_skip_group_review(group, stage_config):
                group_review_record = build_reviewed_group_accept_record(
                    group,
                    representative_unit_ids=[str(item.get("unit_id") or "") for item in review_representatives],
                    source_distribution=review_source_distribution,
                )
                group_review_records.append(group_review_record)
                new_group_review_records.append(group_review_record)
                if group_key:
                    group_review_map[group_key] = group_review_record
            else:
                if not review_payload_fit_meta.get("fit"):
                    append_review(
                        review_events,
                        group=group,
                        reason="group_review_input_too_large",
                        message="Skipped group review because the request still exceeded the configured payload budget after truncation.",
                        metadata={"payload_fit": review_payload_fit_meta, "skipped": True},
                    )
                    new_review_events.append(review_events[-1])
                    if group_key:
                        processed_group_ids.add(group_key)
                    newly_processed_group_count += 1
                    if newly_processed_group_count % checkpoint_every == 0:
                        flush_checkpoint()
                    progress.update(current=index, detail=progress_detail())
                    continue

                try:
                    group_review_agent_call_count += 1
                    response, request_payload, response_payload, provider_meta = review_group_for_skill_library(
                        review_payload,
                        config_path=str(config.get("_agent_config_path") or ""),
                    )
                    usage_payload = provider_meta.get("usage") or {}
                    total_usage = add_token_usage(total_usage, usage_payload)
                    group_review_usage = add_token_usage(group_review_usage, usage_payload)
                    provider_name = str(provider_meta.get("provider") or "")
                    model_name = str(provider_meta.get("model") or "")
                    provider_counter.update([provider_name])
                    model_counter.update([model_name])
                    group_review_provider_counter.update([provider_name])
                    group_review_model_counter.update([model_name])
                    review_request, review_response = maybe_agent_io(provider_meta, request_payload, response_payload)
                    group_review_record = make_skill_group_review_record(
                        {
                            "group_id": group.get("group_id"),
                            "group_size": len(member_unit_ids),
                            "singleton_group": bool(group.get("singleton_group", False)),
                            "representative_unit_ids": [str(item.get("unit_id") or "") for item in review_representatives],
                            "source_distribution": review_source_distribution,
                            **response.model_dump(mode="json"),
                            "provider": provider_meta.get("provider"),
                            "model": provider_meta.get("model"),
                            "usage": usage_payload,
                            "request": review_request,
                            "response": review_response,
                        }
                    )
                    group_review_records.append(group_review_record)
                    new_group_review_records.append(group_review_record)
                    if group_key:
                        group_review_map[group_key] = group_review_record
                except Exception as exc:
                    review_failure_reason = str(exc)
                    review_reason = "group_review_input_too_large" if is_agent_input_too_large_error(exc) else "group_review_failed"
                    append_review(
                        review_events,
                        group=group,
                        reason=review_reason,
                        message=review_failure_reason,
                        metadata={"skipped": True, "group_size": len(member_unit_ids)},
                    )
                    new_review_events.append(review_events[-1])
                    if group_key:
                        processed_group_ids.add(group_key)
                    newly_processed_group_count += 1
                    if newly_processed_group_count % checkpoint_every == 0:
                        flush_checkpoint()
                    progress.update(current=index, detail=progress_detail())
                    continue

        if not group_review_is_accepted(group_review_record):
            if group_key:
                processed_group_ids.add(group_key)
            newly_processed_group_count += 1
            if newly_processed_group_count % checkpoint_every == 0:
                flush_checkpoint()
            progress.update(current=index, detail=progress_detail())
            continue

        representatives, representative_examples, source_distribution, agent_payload, payload_fit_meta = build_fitted_skill_agent_payload(
            group=group,
            summary_members=summary_members,
            enriched_map=enriched_map,
            stage_config=stage_config,
        )
        if not payload_fit_meta.get("fit"):
            append_review(
                review_events,
                group=group,
                reason="skill_synthesis_input_too_large",
                message="Skipped skill synthesis because the request still exceeded the configured payload budget after truncation.",
                metadata={"payload_fit": payload_fit_meta, "skipped": True},
            )
            new_review_events.append(review_events[-1])
            if group_key:
                processed_group_ids.add(group_key)
            newly_processed_group_count += 1
            if newly_processed_group_count % checkpoint_every == 0:
                flush_checkpoint()
            progress.update(current=index, detail=progress_detail())
            continue

        synthesis_request: dict[str, Any] = {}
        synthesis_response: dict[str, Any] = {}
        synthesis_failure_reason: str | None = None
        provider_meta: dict[str, Any] = {}
        synthesized_skill: dict[str, Any]
        status = "ready"

        try:
            skill_synthesis_agent_call_count += 1
            response, request_payload, response_payload, provider_meta = synthesize_skill_from_group(
                agent_payload,
                config_path=str(config.get("_agent_config_path") or ""),
            )
            usage_payload = provider_meta.get("usage") or {}
            total_usage = add_token_usage(total_usage, usage_payload)
            skill_synthesis_usage = add_token_usage(skill_synthesis_usage, usage_payload)
            provider_name = str(provider_meta.get("provider") or "")
            model_name = str(provider_meta.get("model") or "")
            provider_counter.update([provider_name])
            model_counter.update([model_name])
            skill_synthesis_provider_counter.update([provider_name])
            skill_synthesis_model_counter.update([model_name])
            synthesis_request, synthesis_response = maybe_agent_io(provider_meta, request_payload, response_payload)
            synthesized_skill = response.model_dump(mode="json")
            if not skill_fields_complete(synthesized_skill):
                raise ValueError("Agent returned incomplete skill fields.")
        except Exception as exc:
            synthesis_failure_reason = str(exc)
            if is_agent_input_too_large_error(exc):
                append_review(
                    review_events,
                    group=group,
                    reason="skill_synthesis_input_too_large",
                    message=synthesis_failure_reason,
                    metadata={"skipped": True, "payload_fit": payload_fit_meta},
                )
                new_review_events.append(review_events[-1])
                if group_key:
                    processed_group_ids.add(group_key)
                newly_processed_group_count += 1
                if newly_processed_group_count % checkpoint_every == 0:
                    flush_checkpoint()
                progress.update(current=index, detail=progress_detail())
                continue
            if not bool(stage_config.get("fallback_on_agent_failure", True)):
                if group_review_record is not None:
                    mark_group_review_rejected_after_synthesis_failure(
                        group_review_record,
                        failure_reason=synthesis_failure_reason,
                    )
                append_review(
                    review_events,
                    group=group,
                    reason="skill_synthesis_failed",
                    message=synthesis_failure_reason,
                    metadata={"fallback_enabled": False, "final_decision": "reject"},
                )
                new_review_events.append(review_events[-1])
                if group_key:
                    processed_group_ids.add(group_key)
                newly_processed_group_count += 1
                if newly_processed_group_count % checkpoint_every == 0:
                    flush_checkpoint()
                progress.update(current=index, detail=progress_detail())
                continue
            synthesized_skill = build_fallback_skill(group, representative_examples)
            status = "draft"
            append_review(
                review_events,
                group=group,
                reason="skill_synthesis_failed",
                message=synthesis_failure_reason,
                metadata={"fallback_enabled": True},
            )
            new_review_events.append(review_events[-1])

        skill_id = stable_id("skill", group.get("group_id"))
        if missing_summary_unit_ids:
            append_review(
                review_events,
                group=group,
                skill_id=skill_id,
                reason="partial_summary_recovery",
                message="Some evidence members were missing from summary_units.jsonl during skill synthesis.",
                metadata={"missing_summary_unit_ids": missing_summary_unit_ids},
            )
            new_review_events.append(review_events[-1])

        skill_payload = {
            "skill_id": skill_id,
            "source_group_id": group.get("group_id"),
            "group_size": len(member_unit_ids),
            "status": status,
            "formation_method": group.get("formation_method"),
            "group_cohesion_score": group.get("cohesion_score"),
            "skill_name": synthesized_skill.get("skill_name"),
            "focus_keywords": synthesized_skill.get("focus_keywords") or [],
            "applicability_summary": synthesized_skill.get("applicability_summary"),
            "bug_mechanism_summary": synthesized_skill.get("bug_mechanism_summary"),
            "injection_intent_summary": synthesized_skill.get("injection_intent_summary"),
            "unsafe_contexts": synthesized_skill.get("unsafe_contexts") or [],
            "expected_failure_signal": synthesized_skill.get("expected_failure_signal"),
            "representative_unit_ids": [str(item.get("unit_id") or "") for item in representatives],
            "evidence_unit_ids": member_unit_ids,
            "source_distribution": source_distribution,
            "representative_examples": representative_examples,
            "eligibility_review": build_skill_eligibility_review(group_review_record),
        }
        skill_payload["retrieval_text"] = build_retrieval_text(skill_payload)
        skill_payload["generation_trace"] = {
            "generated_at": now_iso(),
            "provider": None if synthesis_failure_reason else provider_meta.get("provider"),
            "model": None if synthesis_failure_reason else provider_meta.get("model"),
            "usage": empty_token_usage() if synthesis_failure_reason else (provider_meta.get("usage") or empty_token_usage()),
            "group_review": {
                "decision": group_review_record.get("decision"),
                "confidence": group_review_record.get("confidence"),
                "behavioral_signal": group_review_record.get("behavioral_signal"),
                "injectability": group_review_record.get("injectability"),
                "generalizability": group_review_record.get("generalizability"),
                "decision_reason": group_review_record.get("decision_reason"),
                "skill_value_summary": group_review_record.get("skill_value_summary"),
            },
            "request": synthesis_request,
            "response": synthesis_response,
            "synthesis_failure_reason": synthesis_failure_reason,
        }
        skill_record = make_skill_record(skill_payload)
        skill_records.append(skill_record)
        new_skill_records.append(skill_record)

        item_dir = paths["skill_item_root"] / safe_dir_name(skill_id)
        ensure_dir(item_dir)
        item_path = item_dir / "skill.json"
        write_json(item_path, skill_record)
        skill_index_record = make_skill_index_record(
            {
                "skill_id": skill_id,
                "status": skill_record.get("status"),
                "skill_name": skill_record.get("skill_name"),
                "source_group_id": skill_record.get("source_group_id"),
                "group_size": skill_record.get("group_size"),
                "focus_keywords": skill_record.get("focus_keywords") or [],
                "path": str(item_path.relative_to(paths["output_root"])).replace("\\", "/"),
            }
        )
        skill_index_records.append(skill_index_record)
        new_skill_index_records.append(skill_index_record)
        if group_key:
            processed_group_ids.add(group_key)
        newly_processed_group_count += 1
        if newly_processed_group_count % checkpoint_every == 0:
            flush_checkpoint()
        progress.update(current=index, detail=progress_detail())

    flush_checkpoint()
    progress.close(detail=f"done skills={len(skill_records)}")

    skill_records.sort(key=lambda item: str(item.get("skill_id") or ""))
    skill_index_records.sort(key=lambda item: str(item.get("skill_id") or ""))
    group_review_records.sort(key=lambda item: str(item.get("group_id") or ""))
    review_events.sort(
        key=lambda item: (
            str(item.get("group_id") or ""),
            str(item.get("skill_id") or ""),
            str(item.get("reason") or ""),
        )
    )

    write_jsonl(paths["skill_registry"], skill_records)
    write_jsonl(paths["skill_index"], skill_index_records)
    write_jsonl(paths["skill_group_review"], group_review_records)
    write_jsonl(paths["skill_synthesis_review"], review_events)

    group_sizes = [int(item.get("group_size") or 0) for item in skill_records]
    manifest = {
        "generated_at": now_iso(),
        "stage": "6.6_skill_library",
        "timing": {
            "elapsed_seconds": round(time.perf_counter() - started, 3),
        },
        "agent_usage": {
            "by_provider": dict(sorted(provider_counter.items())),
            "by_model": dict(sorted(model_counter.items())),
            "by_task": {
                "group_review": {
                    "by_provider": dict(sorted(group_review_provider_counter.items())),
                    "by_model": dict(sorted(group_review_model_counter.items())),
                    "total": group_review_usage,
                },
                "skill_synthesis": {
                    "by_provider": dict(sorted(skill_synthesis_provider_counter.items())),
                    "by_model": dict(sorted(skill_synthesis_model_counter.items())),
                    "total": skill_synthesis_usage,
                },
            },
            "total": total_usage,
        },
        "config_path": rel_to_code(config["_config_path"]),
        "inputs": {
            "evidence_groups": rel_to_code(paths["evidence_groups"]),
            "selected_evidence_groups": rel_to_code(selected_groups_path),
            "reviewed_evidence_groups": rel_to_code(paths["reviewed_evidence_groups"]),
            "summary_units": rel_to_code(paths["summary_units"]),
            "enriched_units": rel_to_code(paths["enriched_units"]),
        },
        "outputs": {
            "skill_item_root": rel_to_code(paths["skill_item_root"]),
            "skill_registry": rel_to_code(paths["skill_registry"]),
            "skill_index": rel_to_code(paths["skill_index"]),
            "skill_group_review": rel_to_code(paths["skill_group_review"]),
            "skill_synthesis_review": rel_to_code(paths["skill_synthesis_review"]),
        },
        "selection": {
            "limit": limit,
            "instance_id": instance_id,
            "unit_id": unit_id,
            "group_id": group_id,
        },
        "counts": {
            "selected_instance_count": len(selected_instance_ids),
            "selected_evidence_group_count": len(selected_groups),
            "newly_processed_group_count": newly_processed_group_count,
            "resume_skipped_group_count": resume_skipped_group_count,
            "checkpoint_flush_count": checkpoint_flush_count,
            "group_review_count": len(group_review_records),
            "accepted_group_review_count": sum(1 for item in group_review_records if group_review_is_accepted(item)),
            "rejected_group_review_count": sum(1 for item in group_review_records if not group_review_is_accepted(item)),
            "skill_count": len(skill_records),
            "ready_skill_count": sum(1 for item in skill_records if item.get("status") == "ready"),
            "draft_skill_count": sum(1 for item in skill_records if item.get("status") == "draft"),
            "review_event_count": len(review_events),
            "group_review_agent_call_count": group_review_agent_call_count,
            "skill_synthesis_agent_call_count": skill_synthesis_agent_call_count,
            "agent_call_count": group_review_agent_call_count + skill_synthesis_agent_call_count,
            "insufficient_summary_evidence_count": sum(1 for item in review_events if item.get("reason") == "insufficient_summary_evidence"),
            "group_review_failed_count": sum(1 for item in review_events if item.get("reason") == "group_review_failed"),
            "group_review_input_too_large_count": sum(1 for item in review_events if item.get("reason") == "group_review_input_too_large"),
            "skill_synthesis_failed_count": sum(1 for item in review_events if item.get("reason") == "skill_synthesis_failed"),
            "skill_synthesis_input_too_large_count": sum(1 for item in review_events if item.get("reason") == "skill_synthesis_input_too_large"),
        },
        "group_size_stats": {
            "min": min(group_sizes) if group_sizes else 0,
            "max": max(group_sizes) if group_sizes else 0,
            "avg": round((sum(group_sizes) / len(group_sizes)), 3) if group_sizes else 0.0,
        },
        "group_review_decision_counts": dict(
            sorted(Counter(compact_ws(str(item.get("decision") or "")) for item in group_review_records).items())
        ),
        "review_reason_counts": dict(sorted(Counter(str(item.get("reason") or "") for item in review_events).items())),
    }
    write_json(paths["skill_synthesis_manifest"], manifest)
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description="Review every evidence group with an agent and synthesize skills for accepted groups.")
    parser.add_argument("--config-path", dest="config_path", default=None)
    parser.add_argument("--limit", dest="limit", type=int, default=None)
    parser.add_argument("--instance-id", dest="instance_id", default=None)
    parser.add_argument("--unit-id", dest="unit_id", default=None)
    parser.add_argument("--group-id", dest="group_id", default=None)
    args = parser.parse_args()

    manifest = build_skill_library(
        config_path=args.config_path,
        limit=args.limit,
        instance_id=args.instance_id,
        unit_id=args.unit_id,
        group_id=args.group_id,
    )
    print(f"selected_evidence_group_count={manifest['counts']['selected_evidence_group_count']}")
    print(f"accepted_group_review_count={manifest['counts']['accepted_group_review_count']}")
    print(f"rejected_group_review_count={manifest['counts']['rejected_group_review_count']}")
    print(f"skill_count={manifest['counts']['skill_count']}")
    print(f"ready_skill_count={manifest['counts']['ready_skill_count']}")
    print(f"draft_skill_count={manifest['counts']['draft_skill_count']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

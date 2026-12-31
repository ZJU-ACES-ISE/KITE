from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from typing import Any

from common import (
    ProgressBar,
    add_token_usage,
    append_jsonl,
    compact_ws,
    empty_token_usage,
    load_config,
    now_iso,
    read_jsonl,
    read_jsonl_if_exists,
    rel_to_code,
    write_json,
    write_jsonl,
)
from schemas import make_summary_review_event, make_summary_unit
from unit_summary_agent import summarize_enriched_unit


def select_input_units(
    config: dict[str, Any],
    limit: int | None,
    instance_id: str | None,
    unit_id: str | None,
) -> tuple[list[dict[str, Any]], list[str]]:
    paths = config["_output_paths"]
    bug_instances = read_jsonl(paths["bug_instances"])
    if instance_id:
        bug_instances = [item for item in bug_instances if item.get("instance_id") == instance_id]
    if limit is not None:
        bug_instances = bug_instances[:limit]
    selected_instance_ids = [
        str(item.get("instance_id") or "")
        for item in bug_instances
        if str(item.get("instance_id") or "")
    ]
    selected_instance_id_set = set(selected_instance_ids)
    units = [
        item
        for item in read_jsonl(paths["enriched_units"])
        if str(item.get("source_instance_id") or "") in selected_instance_id_set
    ]
    if unit_id:
        units = [item for item in units if item.get("unit_id") == unit_id]
    units.sort(
        key=lambda item: (
            str(item.get("source_instance_id") or ""),
            str(item.get("file_path") or ""),
            str(item.get("focus_method_signature") or ""),
            str(item.get("unit_id") or ""),
        )
    )
    return units, selected_instance_ids


def append_review(
    review_events: list[dict[str, Any]],
    unit: dict[str, Any],
    reason: str,
    message: str,
    metadata: dict[str, Any] | None = None,
) -> None:
    review_events.append(
        make_summary_review_event(
            {
                "unit_id": unit.get("unit_id"),
                "instance_id": unit.get("source_instance_id"),
                "dataset": unit.get("dataset"),
                "project_id": unit.get("project_id"),
                "file_path": unit.get("file_path"),
                "reason": reason,
                "message": message,
                "metadata": metadata or {},
            }
        )
    )


def is_agent_input_too_large_error(error: Exception) -> bool:
    return "AGENT_INPUT_TOO_LARGE:" in str(error or "")


def clip_text(text: str | None, limit: int) -> str:
    value = text or ""
    if limit <= 0:
        return ""
    if len(value) <= limit:
        return value
    keep = max((limit - 7) // 2, 16)
    return value[:keep] + "\n...\n" + value[-keep:]


def clip_items(items: list[str] | None, max_items: int, max_chars: int) -> list[str]:
    if max_items <= 0 or not items:
        return []
    clipped: list[str] = []
    for item in items[:max_items]:
        compacted = str(item or "")
        if not compacted:
            continue
        clipped_item = clip_text(compacted, max_chars)
        if clipped_item:
            clipped.append(clipped_item)
    return clipped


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


def payload_char_count(payload: dict[str, Any]) -> int:
    return len(json.dumps(payload, ensure_ascii=False))


def build_agent_payload(
    unit: dict[str, Any],
    stage_config: dict[str, Any],
    *,
    focus_method_chars: int | None = None,
    local_window_chars: int | None = None,
    field_context_chars: int | None = None,
    helper_context_chars: int | None = None,
    constant_context_chars: int | None = None,
) -> dict[str, Any]:
    representation = unit.get("representation") or {}
    raw = representation.get("raw") or {}
    focus_method_chars = int(stage_config["max_focus_method_chars"] if focus_method_chars is None else focus_method_chars)
    local_window_chars = int(stage_config["max_local_window_chars"] if local_window_chars is None else local_window_chars)
    field_context_chars = int(stage_config["max_field_context_chars"] if field_context_chars is None else field_context_chars)
    helper_context_chars = int(stage_config["max_helper_context_chars"] if helper_context_chars is None else helper_context_chars)
    constant_context_chars = int(stage_config["max_constant_context_chars"] if constant_context_chars is None else constant_context_chars)
    return {
        "unit_id": unit.get("unit_id"),
        "unit_kind": unit.get("unit_kind"),
        "focus_class_name": unit.get("focus_class_name"),
        "focus_method_signature": unit.get("focus_method_signature"),
        "merge_reason": unit.get("merge_reason"),
        "raw_before": raw.get("before") or "",
        "raw_after": raw.get("after") or "",
        "focus_method_before": clip_text(unit.get("focus_method_before") or "", focus_method_chars),
        "focus_method_after": clip_text(unit.get("focus_method_after") or "", focus_method_chars),
        "local_before_window": clip_text(unit.get("local_before_window") or "", local_window_chars),
        "local_after_window": clip_text(unit.get("local_after_window") or "", local_window_chars),
        "referenced_field_declarations": clip_items(
            unit.get("referenced_field_declarations") or [],
            int(stage_config["max_field_context_items"]),
            field_context_chars,
        ),
        "referenced_helper_methods": clip_items(
            unit.get("referenced_helper_methods") or [],
            int(stage_config["max_helper_context_items"]),
            helper_context_chars,
        ),
        "related_constants": clip_items(
            unit.get("related_constants") or [],
            int(stage_config["max_constant_context_items"]),
            constant_context_chars,
        ),
    }


def build_fitted_summary_payload(unit: dict[str, Any], stage_config: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    max_payload_chars = int(stage_config.get("max_payload_chars") or 48000)
    focus_levels = shrink_char_levels(int(stage_config.get("max_focus_method_chars") or 3200))
    local_levels = shrink_char_levels(int(stage_config.get("max_local_window_chars") or 1600))
    field_max = int(stage_config.get("max_field_context_chars") or 400)
    helper_max = int(stage_config.get("max_helper_context_chars") or 900)
    constant_max = int(stage_config.get("max_constant_context_chars") or 240)
    attempts: list[dict[str, Any]] = []
    last_payload: dict[str, Any] | None = None
    total_levels = max(len(focus_levels), len(local_levels))
    for level_index in range(total_levels):
        focus_chars = focus_levels[min(level_index, len(focus_levels) - 1)]
        local_chars = local_levels[min(level_index, len(local_levels) - 1)]
        focus_ratio = (focus_chars / max(int(stage_config.get("max_focus_method_chars") or 3200), 1)) if int(stage_config.get("max_focus_method_chars") or 3200) > 0 else 0.0
        local_ratio = (local_chars / max(int(stage_config.get("max_local_window_chars") or 1600), 1)) if int(stage_config.get("max_local_window_chars") or 1600) > 0 else 0.0
        context_ratio = max(0.0, min(focus_ratio, local_ratio)) if level_index > 0 else 1.0
        payload = build_agent_payload(
            unit,
            stage_config,
            focus_method_chars=focus_chars,
            local_window_chars=local_chars,
            field_context_chars=max(int(field_max * context_ratio), 0),
            helper_context_chars=max(int(helper_max * context_ratio), 0),
            constant_context_chars=max(int(constant_max * context_ratio), 0),
        )
        char_count = payload_char_count(payload)
        attempts.append(
            {
                "focus_method_chars": focus_chars,
                "local_window_chars": local_chars,
                "payload_chars": char_count,
            }
        )
        last_payload = payload
        if char_count <= max_payload_chars:
            return payload, {
                "fit": True,
                "payload_chars": char_count,
                "max_payload_chars": max_payload_chars,
                "focus_method_chars": focus_chars,
                "local_window_chars": local_chars,
                "attempts": attempts,
            }
    return last_payload or {}, {
        "fit": False,
        "payload_chars": payload_char_count(last_payload or {}),
        "max_payload_chars": max_payload_chars,
        "focus_method_chars": 0,
        "local_window_chars": 0,
        "attempts": attempts,
    }


def summaries_are_complete(response_payload: dict[str, Any]) -> bool:
    return all(
        compact_ws(str(response_payload.get(field_name) or ""))
        for field_name in (
            "applicability_summary",
            "bug_mechanism_summary",
            "injection_intent_summary",
        )
    )


def build_summary_units(
    config_path: str | None = None,
    limit: int | None = None,
    instance_id: str | None = None,
    unit_id: str | None = None,
) -> dict[str, Any]:
    started = time.perf_counter()
    config = load_config(config_path)
    paths = config["_output_paths"]
    stage_config = config["summary_unit_stage"]
    checkpoint_every = max(1, int(config.get("agent_output_checkpoint_every") or 100))
    resume_enabled = bool(config.get("skip_existing_agent_outputs", True))
    selected_units, selected_instance_ids = select_input_units(config, limit, instance_id, unit_id)

    summary_units: list[dict[str, Any]] = read_jsonl_if_exists(paths["summary_units"]) if resume_enabled else []
    review_events: list[dict[str, Any]] = read_jsonl_if_exists(paths["summary_review"]) if resume_enabled else []
    new_summary_units: list[dict[str, Any]] = []
    new_review_events: list[dict[str, Any]] = []
    total_usage = empty_token_usage()
    provider_counter: Counter[str] = Counter()
    model_counter: Counter[str] = Counter()
    agent_call_count = 0
    processed_unit_ids = {
        str(item.get("unit_id") or "")
        for item in summary_units
        if str(item.get("unit_id") or "")
    }
    processed_unit_ids.update(
        str(item.get("unit_id") or "")
        for item in review_events
        if str(item.get("unit_id") or "")
    )
    resume_skipped_unit_count = 0
    newly_processed_unit_count = 0
    checkpoint_flush_count = 0

    def flush_checkpoint() -> None:
        nonlocal checkpoint_flush_count
        if not (new_summary_units or new_review_events):
            return
        append_jsonl(paths["summary_units"], new_summary_units)
        append_jsonl(paths["summary_review"], new_review_events)
        new_summary_units.clear()
        new_review_events.clear()
        checkpoint_flush_count += 1

    progress = ProgressBar("6.4 summary units", len(selected_units))

    for index, unit in enumerate(selected_units, start=1):
        unit_key = str(unit.get("unit_id") or "")
        if resume_enabled and unit_key and unit_key in processed_unit_ids:
            resume_skipped_unit_count += 1
            progress.update(
                current=index,
                detail=f"summaries={len(summary_units)} review={len(review_events)} resumed={resume_skipped_unit_count}",
            )
            continue
        if not bool(stage_config.get("include_filtered_enriched_units", False)) and str(unit.get("enrichment_status") or "") != "ok":
            review_item = make_summary_review_event(
                {
                    "unit_id": unit.get("unit_id"),
                    "instance_id": unit.get("source_instance_id"),
                    "dataset": unit.get("dataset"),
                    "project_id": unit.get("project_id"),
                    "file_path": unit.get("file_path"),
                    "reason": "enriched_unit_filtered",
                    "message": "Skipped because the upstream enriched unit is not marked ok.",
                    "metadata": {"enrichment_status": unit.get("enrichment_status")},
                }
            )
            review_events.append(review_item)
            new_review_events.append(review_item)
            if unit_key:
                processed_unit_ids.add(unit_key)
            newly_processed_unit_count += 1
            if newly_processed_unit_count % checkpoint_every == 0:
                flush_checkpoint()
            progress.update(current=index, detail=f"summaries={len(summary_units)} review={len(review_events)} resumed={resume_skipped_unit_count}")
            continue

        payload, payload_fit_meta = build_fitted_summary_payload(unit, stage_config)
        if not payload_fit_meta.get("fit"):
            append_review(
                review_events,
                unit,
                "summary_input_too_large",
                "Skipped summary generation because the request still exceeded the configured payload budget after context truncation.",
                {"payload_fit": payload_fit_meta},
            )
            new_review_events.append(review_events[-1])
            if unit_key:
                processed_unit_ids.add(unit_key)
            newly_processed_unit_count += 1
            if newly_processed_unit_count % checkpoint_every == 0:
                flush_checkpoint()
            progress.update(current=index, detail=f"summaries={len(summary_units)} review={len(review_events)} resumed={resume_skipped_unit_count}")
            continue
        try:
            response, _, response_payload, provider_meta = summarize_enriched_unit(payload, config["_agent_config_path"])
            agent_call_count += 1
            total_usage = add_token_usage(total_usage, provider_meta.get("usage") or {})
            provider_counter.update([str(provider_meta.get("provider") or "")])
            model_counter.update([str(provider_meta.get("model") or "")])
            result_payload = response.model_dump(mode="json")
            if not summaries_are_complete(result_payload):
                append_review(
                    review_events,
                    unit,
                    "summary_fields_empty",
                    "Agent returned an incomplete three-field summary.",
                    {
                        "provider": provider_meta.get("provider"),
                        "model": provider_meta.get("model"),
                        "response_preview": response_payload,
                    },
                )
                new_review_events.append(review_events[-1])
                if unit_key:
                    processed_unit_ids.add(unit_key)
                newly_processed_unit_count += 1
                if newly_processed_unit_count % checkpoint_every == 0:
                    flush_checkpoint()
                progress.update(current=index, detail=f"summaries={len(summary_units)} review={len(review_events)} resumed={resume_skipped_unit_count}")
                continue
            summary_record = make_summary_unit(
                {
                    "unit_id": unit["unit_id"],
                    "source_instance_id": unit.get("source_instance_id"),
                    "dataset": unit.get("dataset"),
                    "project_id": unit.get("project_id"),
                    "file_path": unit.get("file_path"),
                    "focus_class_name": unit.get("focus_class_name"),
                    "focus_method_signature": unit.get("focus_method_signature"),
                    "unit_kind": unit.get("unit_kind"),
                    "applicability_summary": result_payload.get("applicability_summary"),
                    "bug_mechanism_summary": result_payload.get("bug_mechanism_summary"),
                    "injection_intent_summary": result_payload.get("injection_intent_summary"),
                }
            )
            summary_units.append(summary_record)
            new_summary_units.append(summary_record)
        except Exception as exc:
            reason = "summary_input_too_large" if is_agent_input_too_large_error(exc) else "summary_generation_failed"
            append_review(
                review_events,
                unit,
                reason,
                str(exc),
                {"payload_fit": payload_fit_meta} if reason == "summary_input_too_large" else None,
            )
            new_review_events.append(review_events[-1])
        if unit_key:
            processed_unit_ids.add(unit_key)
        newly_processed_unit_count += 1
        if newly_processed_unit_count % checkpoint_every == 0:
            flush_checkpoint()
        progress.update(current=index, detail=f"summaries={len(summary_units)} review={len(review_events)} resumed={resume_skipped_unit_count}")

    flush_checkpoint()
    progress.close(detail=f"done summaries={len(summary_units)}")

    summary_units.sort(
        key=lambda item: (
            str(item.get("source_instance_id") or ""),
            str(item.get("file_path") or ""),
            str(item.get("focus_method_signature") or ""),
            str(item.get("unit_id") or ""),
        )
    )
    review_events.sort(
        key=lambda item: (
            str(item.get("reason") or ""),
            str(item.get("instance_id") or ""),
            str(item.get("unit_id") or ""),
        )
    )

    write_jsonl(paths["summary_units"], summary_units)
    write_jsonl(paths["summary_review"], review_events)

    manifest = {
        "generated_at": now_iso(),
        "stage": "6.4_summary_units",
        "timing": {
            "elapsed_seconds": round(time.perf_counter() - started, 3),
        },
        "agent_usage": {
            "by_provider": dict(sorted(provider_counter.items())),
            "by_model": dict(sorted(model_counter.items())),
            "total": total_usage,
        },
        "config_path": rel_to_code(config["_config_path"]),
        "input_enriched_units": rel_to_code(paths["enriched_units"]),
        "run_scope": {
            "instance_id": instance_id,
            "unit_id": unit_id,
            "limit": limit,
        },
        "outputs": {
            "summary_units": rel_to_code(paths["summary_units"]),
            "summary_review": rel_to_code(paths["summary_review"]),
        },
        "counts": {
            "selected_instance_count": len(selected_instance_ids),
            "input_enriched_unit_count": len(selected_units),
            "newly_processed_unit_count": newly_processed_unit_count,
            "resume_skipped_unit_count": resume_skipped_unit_count,
            "checkpoint_flush_count": checkpoint_flush_count,
            "summary_unit_count": len(summary_units),
            "review_event_count": len(review_events),
            "agent_call_count": agent_call_count,
            "skipped_filtered_input_count": sum(1 for item in review_events if item.get("reason") == "enriched_unit_filtered"),
            "summary_generation_failed_count": sum(1 for item in review_events if item.get("reason") == "summary_generation_failed"),
            "summary_input_too_large_count": sum(1 for item in review_events if item.get("reason") == "summary_input_too_large"),
            "summary_fields_empty_count": sum(1 for item in review_events if item.get("reason") == "summary_fields_empty"),
        },
        "review_reason_counts": dict(sorted(Counter(str(item.get("reason") or "") for item in review_events).items())),
    }
    write_json(paths["summary_manifest"], manifest)
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description="Build section 6.4 summary units from section 6.3 enriched units.")
    parser.add_argument("--config", dest="config_path", default=None)
    parser.add_argument("--limit", dest="limit", type=int, default=None)
    parser.add_argument("--instance-id", dest="instance_id", default=None)
    parser.add_argument("--unit-id", dest="unit_id", default=None)
    args = parser.parse_args()

    manifest = build_summary_units(
        config_path=args.config_path,
        limit=args.limit,
        instance_id=args.instance_id,
        unit_id=args.unit_id,
    )
    print(f"selected_instance_count={manifest['counts']['selected_instance_count']}")
    print(f"input_enriched_unit_count={manifest['counts']['input_enriched_unit_count']}")
    print(f"summary_unit_count={manifest['counts']['summary_unit_count']}")
    print(f"review_event_count={manifest['counts']['review_event_count']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

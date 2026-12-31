from __future__ import annotations

from collections import defaultdict
import re
from typing import Any

from .structural_types import TargetForestView, TargetSemanticProfile, UnitRecallHit
from .types import TargetHandle
from .unit_recall_store import UnitRecallStore


QUALITY_PRIOR = {
    "high": 1.0,
    "medium": 0.8,
    "low": 0.45,
    "unknown": 0.6,
}

IDENTIFIER_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+")
CAMEL_PART_RE = re.compile(r"[A-Z]+(?=[A-Z][a-z]|\b)|[A-Z]?[a-z]+|\d+")


def _root_label_from_sig(anchor_sig: str) -> str:
    return str(anchor_sig.split("(", 1)[0] or anchor_sig)


def _weighted_jaccard(left_items: list[str], right_items: list[str]) -> float:
    left_counts: dict[str, int] = defaultdict(int)
    right_counts: dict[str, int] = defaultdict(int)
    for item in left_items:
        left_counts[str(item)] += 1
    for item in right_items:
        right_counts[str(item)] += 1
    universe = set(left_counts) | set(right_counts)
    if not universe:
        return 1.0
    numerator = 0
    denominator = 0
    for item in universe:
        numerator += min(left_counts.get(item, 0), right_counts.get(item, 0))
        denominator += max(left_counts.get(item, 0), right_counts.get(item, 0))
    if denominator <= 0:
        return 0.0
    return float(numerator) / float(denominator)


def _anchor_score(view: TargetForestView, record: dict[str, Any]) -> float:
    view_pairs = [f"{item.anchor_kind}::{item.anchor_sig}" for item in view.forest.anchors]
    unit_pairs = [f"{kind}::{sig}" for kind, sig in zip(record.get("anchor_kinds") or [], record.get("anchor_sigs") or [])]
    pair_score = _weighted_jaccard(view_pairs, unit_pairs)
    kind_score = _weighted_jaccard([item.anchor_kind for item in view.forest.anchors], list(record.get("anchor_kinds") or []))
    root_score = _weighted_jaccard(
        sorted(_root_label_from_sig(item.anchor_sig) for item in view.forest.anchors),
        sorted(_root_label_from_sig(sig) for sig in record.get("anchor_sigs") or []),
    )
    return pair_score * 0.65 + kind_score * 0.2 + root_score * 0.15


def _relation_score(view: TargetForestView, record: dict[str, Any]) -> float:
    full_score = _weighted_jaccard(list(view.forest.relation_sigs), list(record.get("relation_sigs") or []))
    type_score = _weighted_jaccard(
        sorted(item.split(":", 1)[1] for item in view.forest.relation_sigs if ":" in item),
        list(record.get("relation_types") or []),
    )
    return full_score * 0.7 + type_score * 0.3


def _composition_score(view: TargetForestView, record: dict[str, Any]) -> float:
    view_anchor_count = len(view.forest.anchors)
    unit_anchor_count = int(record.get("anchor_count") or 0)
    view_relation_count = len(view.forest.relation_sigs)
    unit_relation_count = int(record.get("relation_count") or 0)

    def closeness(left: int, right: int) -> float:
        denom = max(left, right, 1)
        return max(0.0, 1.0 - abs(left - right) / float(denom))

    anchor_count_score = closeness(view_anchor_count, unit_anchor_count)
    relation_count_score = closeness(view_relation_count, unit_relation_count)
    kind_score = _weighted_jaccard([item.anchor_kind for item in view.forest.anchors], list(record.get("anchor_kinds") or []))
    return anchor_count_score * 0.4 + relation_count_score * 0.25 + kind_score * 0.35


def _quality_score(record: dict[str, Any]) -> float:
    return float(QUALITY_PRIOR.get(str(record.get("quality_tier") or "unknown"), 0.6))


def _lexical_tokens(*parts: Any) -> list[str]:
    tokens: list[str] = []
    seen: set[str] = set()
    for part in parts:
        text = str(part or "")
        if not text:
            continue
        for raw_token in IDENTIFIER_RE.findall(text):
            raw_lower = raw_token.lower()
            if raw_lower and raw_lower not in seen:
                seen.add(raw_lower)
                tokens.append(raw_lower)
            for piece in CAMEL_PART_RE.findall(raw_token):
                piece_lower = piece.lower()
                if piece_lower and piece_lower not in seen:
                    seen.add(piece_lower)
                    tokens.append(piece_lower)
    return sorted(tokens)


def _target_metadata_tokens(target_handle: TargetHandle) -> list[str]:
    return _lexical_tokens(
        target_handle.file_path,
        target_handle.class_name,
        target_handle.method_signature,
    )


def _target_snippet_tokens(target_handle: TargetHandle, view: TargetForestView) -> list[str]:
    return _lexical_tokens(
        target_handle.class_name,
        target_handle.method_signature,
        view.source_summary,
        (view.build_meta or {}).get("anchor_sig"),
        (view.build_meta or {}).get("source_line_text"),
    )


def _line_proximity_score(view: TargetForestView, record: dict[str, Any]) -> float:
    target_line = (view.build_meta or {}).get("statement_line")
    if target_line is None:
        return 0.0
    method_start = (view.build_meta or {}).get("method_start_line")
    method_end = (view.build_meta or {}).get("method_end_line")
    try:
        target_line_value = int(target_line)
    except (TypeError, ValueError):
        return 0.0
    relative_target_line = None
    if method_start is not None and method_end is not None:
        try:
            method_start_value = int(method_start)
            method_end_value = int(method_end)
            if method_start_value <= target_line_value <= method_end_value:
                relative_target_line = target_line_value - method_start_value + 1
        except (TypeError, ValueError):
            relative_target_line = None
    record_relative_line = record.get("relative_start_line")
    if relative_target_line is not None and record_relative_line is not None:
        try:
            delta = abs(int(record_relative_line) - int(relative_target_line))
            return max(0.0, 1.0 - min(delta, 12) / 12.0)
        except (TypeError, ValueError):
            pass
    record_ratio = record.get("relative_start_ratio")
    if record_ratio is not None and method_start is not None and method_end is not None:
        try:
            method_start_value = int(method_start)
            method_end_value = int(method_end)
            method_line_count = max(method_end_value - method_start_value + 1, 1)
            target_ratio = float(relative_target_line - 1) / float(max(method_line_count - 1, 1)) if relative_target_line is not None else None
            if target_ratio is not None:
                delta = abs(float(record_ratio) - target_ratio)
                return max(0.0, 1.0 - min(delta, 1.0))
        except (TypeError, ValueError):
            pass
    return 0.0


def _exact_match_tiebreak_score(
    target_handle: TargetHandle,
    view: TargetForestView,
    record: dict[str, Any],
) -> tuple[float, dict[str, Any]]:
    target_metadata = _target_metadata_tokens(target_handle)
    target_snippet = _target_snippet_tokens(target_handle, view)
    metadata_overlap = _weighted_jaccard(target_metadata, list(record.get("metadata_tokens") or []))
    snippet_overlap = _weighted_jaccard(target_snippet, list(record.get("snippet_tokens") or []))
    line_proximity = _line_proximity_score(view, record)
    exact_tiebreak = metadata_overlap * 0.2 + snippet_overlap * 0.55 + line_proximity * 0.25
    return round(exact_tiebreak, 4), {
        "exact_metadata_overlap": round(metadata_overlap, 4),
        "exact_snippet_overlap": round(snippet_overlap, 4),
        "exact_line_proximity": round(line_proximity, 4),
    }


def score_unit_record(
    target_handle: TargetHandle,
    view: TargetForestView,
    record: dict[str, Any],
) -> tuple[float, dict[str, Any]]:
    if str(record.get("forest_sig") or "") and str(record.get("forest_sig") or "") == view.forest.forest_sig:
        exact_tiebreak, exact_breakdown = _exact_match_tiebreak_score(target_handle, view, record)
        return 1.0, {
            "anchor_score": 1.0,
            "relation_score": 1.0,
            "composition_score": 1.0,
            "quality_score": round(_quality_score(record), 4),
            "exact_forest_match": True,
            "exact_tiebreak_score": exact_tiebreak,
            **exact_breakdown,
        }
    anchor_score = _anchor_score(view, record)
    relation_score = _relation_score(view, record)
    composition_score = _composition_score(view, record)
    quality_score = _quality_score(record)
    total_score = (
        anchor_score * 0.45
        + relation_score * 0.30
        + composition_score * 0.15
        + quality_score * 0.10
    )
    return round(total_score, 4), {
        "anchor_score": round(anchor_score, 4),
        "relation_score": round(relation_score, 4),
        "composition_score": round(composition_score, 4),
        "quality_score": round(quality_score, 4),
        "exact_forest_match": False,
        "exact_tiebreak_score": 0.0,
        "exact_metadata_overlap": 0.0,
        "exact_snippet_overlap": 0.0,
        "exact_line_proximity": 0.0,
    }


def _apply_skill_diversification(hits: list[UnitRecallHit], *, penalty: float = 0.08) -> list[UnitRecallHit]:
    result: list[UnitRecallHit] = []
    seen_skill_counts: dict[str, int] = defaultdict(int)
    for hit in hits:
        duplicate_count = seen_skill_counts[hit.skill_id]
        diversified_score = max(float(hit.score) - penalty * float(duplicate_count), 0.0)
        cloned = UnitRecallHit(
            unit_id=hit.unit_id,
            skill_id=hit.skill_id,
            score=hit.score,
            diversified_score=round(diversified_score, 4),
            score_breakdown=dict(hit.score_breakdown),
            matched_view_id=hit.matched_view_id,
            matched_view_kind=hit.matched_view_kind,
            unit_forest_sig=hit.unit_forest_sig,
            target_forest_sig=hit.target_forest_sig,
            strategy=hit.strategy,
            quality_tier=hit.quality_tier,
            hit_count=hit.hit_count,
            matched_view_ids=list(hit.matched_view_ids),
        )
        result.append(cloned)
        seen_skill_counts[hit.skill_id] += 1
    result.sort(
        key=lambda item: (
            -float(item.diversified_score),
            -float(item.score),
            item.skill_id,
            item.unit_id,
        )
    )
    return result


def recall_top_units(
    target_handle: TargetHandle,
    target_views: list[TargetForestView],
    *,
    store: UnitRecallStore,
    target_semantic_profile: TargetSemanticProfile,
    candidate_limit_per_view: int = 400,
    top_n: int = 20,
    semantic_pool_size: int | None = None,
    config_path: str | None = None,
) -> tuple[list[UnitRecallHit], list[UnitRecallHit], list[dict[str, Any]]]:
    raw_hits: dict[str, UnitRecallHit] = {}
    recall_trace: list[dict[str, Any]] = []

    for view in target_views:
        candidate_records = store.candidate_records(view, candidate_limit=candidate_limit_per_view)
        view_hits: list[UnitRecallHit] = []
        for record in candidate_records:
            score, breakdown = score_unit_record(target_handle, view, record)
            if score <= 0:
                continue
            hit = UnitRecallHit(
                unit_id=str(record.get("unit_id") or ""),
                skill_id=str(record.get("skill_id") or ""),
                score=score,
                diversified_score=score,
                score_breakdown=breakdown,
                matched_view_id=view.view_id,
                matched_view_kind=view.view_kind,
                unit_forest_sig=str(record.get("forest_sig") or ""),
                target_forest_sig=view.forest.forest_sig,
                strategy=str(record.get("strategy") or ""),
                quality_tier=str(record.get("quality_tier") or ""),
                hit_count=1,
                matched_view_ids=[view.view_id],
            )
            view_hits.append(hit)

            current = raw_hits.get(hit.unit_id)
            if current is None or float(hit.score) > float(current.score):
                if current is not None:
                    hit.hit_count = current.hit_count + 1
                    hit.matched_view_ids = sorted(set(current.matched_view_ids + [view.view_id]))
                raw_hits[hit.unit_id] = hit
            else:
                current.hit_count += 1
                current.matched_view_ids = sorted(set(current.matched_view_ids + [view.view_id]))

        view_hits.sort(
            key=lambda item: (
                -float(item.score),
                item.skill_id,
                item.unit_id,
            )
        )
        recall_trace.append(
            {
                "view_id": view.view_id,
                "view_kind": view.view_kind,
                "salience_score": view.salience_score,
                "trigger_reasons": list(view.trigger_reasons),
                "candidate_count": len(candidate_records),
                "top_hits": [item.to_dict() for item in view_hits[:10]],
            }
        )

    aggregated_hits = list(raw_hits.values())
    for hit in aggregated_hits:
        bonus = min(0.05, 0.01 * max(hit.hit_count - 1, 0))
        exact_tiebreak = float(hit.score_breakdown.get("exact_tiebreak_score") or 0.0)
        if bool(hit.score_breakdown.get("exact_forest_match")):
            bonus = min(bonus, 0.01)
        hit.score = round(float(hit.score) + bonus + exact_tiebreak * 0.04, 4)
        hit.diversified_score = hit.score
    aggregated_hits.sort(
        key=lambda item: (
            -float(item.score),
            -float(item.score_breakdown.get("exact_tiebreak_score") or 0.0),
            -int(item.hit_count),
            item.skill_id,
            item.unit_id,
        )
    )
    aggregated_hits = aggregated_hits[: max(int(top_n), 0)]
    diversified_hits = _apply_skill_diversification(aggregated_hits)
    diversified_hits = diversified_hits[: max(int(top_n), 0)]
    return aggregated_hits, diversified_hits, recall_trace

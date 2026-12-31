from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .structural_types import TargetForestView
from .knowledge_paths import FORESTS, UNIT_INDEX

_RECORD_CACHE: dict[tuple[str, str], list[dict[str, Any]]] = {}
_SUMMARY_CACHE: dict[str, dict[str, dict[str, Any]]] = {}


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue
            payload = json.loads(line)
            if isinstance(payload, dict):
                records.append(payload)
    return records


def _extract_relation_type(relation_sig: str) -> str:
    if ":" not in relation_sig:
        return "none"
    return str(relation_sig.split(":", 1)[1] or "none")


def _project_units_forest_record(record: dict[str, Any]) -> dict[str, Any]:
    forest = dict(record.get("forest") or {})
    build_meta = dict(record.get("build_meta") or {})
    anchors = [dict(item) for item in forest.get("anchors") or [] if isinstance(item, dict)]
    relation_sigs = [str(item) for item in forest.get("relation_sigs") or [] if str(item or "").strip()]
    anchor_kinds = sorted(str(item.get("anchor_kind") or "") for item in anchors if str(item.get("anchor_kind") or "").strip())
    anchor_sigs = sorted(str(item.get("anchor_sig") or "") for item in anchors if str(item.get("anchor_sig") or "").strip())
    relation_types = sorted({_extract_relation_type(item) for item in relation_sigs}) or ["none"]
    strategy = str(build_meta.get("strategy") or "")
    local_kind = str(build_meta.get("local_forest_kind") or "")
    if strategy == "method_backed_local_forest" and local_kind in {"statement_centered", "expression_centered"}:
        quality_tier = "high"
    elif strategy == "method_backed_local_forest":
        quality_tier = "medium"
    elif strategy == "legacy_snippet_forest":
        quality_tier = "low"
    else:
        quality_tier = "unknown"
    return {
        "unit_id": str(record.get("unit_id") or ""),
        "skill_id": str(record.get("skill_id") or ""),
        "forest_id": str(forest.get("forest_id") or ""),
        "forest_sig": str(forest.get("forest_sig") or ""),
        "bucket_key": str(forest.get("bucket_key") or ""),
        "root_label": str(forest.get("root_label") or ""),
        "strategy": strategy,
        "local_forest_kind": local_kind,
        "quality_tier": quality_tier,
        "anchor_count": len(anchor_sigs),
        "relation_count": len(relation_sigs),
        "anchor_kinds": anchor_kinds,
        "anchor_sigs": anchor_sigs,
        "relation_sigs": sorted(relation_sigs),
        "relation_types": relation_types,
        "project_id": "",
        "file_path": "",
        "focus_class_name": "",
        "focus_method_signature": "",
        "metadata_tokens": [],
        "snippet_tokens": [],
        "symbol_tokens": [],
        "method_line_count": None,
        "relative_start_line": None,
        "relative_end_line": None,
        "relative_start_ratio": None,
        "relative_end_ratio": None,
        "node_after_start_line": None,
        "node_after_end_line": None,
    }


class UnitRecallStore:
    def __init__(
        self,
        *,
        structure_index_path: str | Path | None = None,
        units_forest_path: str | Path | None = None,
        summary_units_path: str | Path | None = None,
        structural_exclude_projects: list[str] | tuple[str, ...] | None = None,
    ) -> None:
        self.structure_index_path = Path(structure_index_path) if structure_index_path else UNIT_INDEX
        self.units_forest_path = Path(units_forest_path) if units_forest_path else FORESTS
        self.summary_units_path = Path(summary_units_path) if summary_units_path else None
        self.summary_units = self._load_summary_units()
        self.records = self._load_records()
        self.structural_project_filter: dict[str, Any] = {}
        if structural_exclude_projects:
            from .structural_project_filter import filter_unit_records
            self.records, self.structural_project_filter = filter_unit_records(
                self.records, structural_exclude_projects,
            )

    def _load_summary_units(self) -> dict[str, dict[str, Any]]:
        if not self.summary_units_path or not self.summary_units_path.exists():
            return {}
        cache_key = str(self.summary_units_path.resolve())
        cached = _SUMMARY_CACHE.get(cache_key)
        if cached is not None:
            return cached
        summary_records: dict[str, dict[str, Any]] = {}
        for record in _read_jsonl(self.summary_units_path):
            unit_id = str(record.get("unit_id") or "").strip()
            if not unit_id:
                continue
            summary_records[unit_id] = {
                "applicability_summary": str(record.get("applicability_summary") or ""),
                "bug_mechanism_summary": str(record.get("bug_mechanism_summary") or ""),
                "injection_intent_summary": str(record.get("injection_intent_summary") or ""),
            }
        _SUMMARY_CACHE[cache_key] = summary_records
        return summary_records

    def _attach_summary_fields(self, records: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if not self.summary_units:
            return records
        enriched: list[dict[str, Any]] = []
        for record in records:
            unit_id = str(record.get("unit_id") or "")
            summary = dict(self.summary_units.get(unit_id) or {})
            if not summary:
                enriched.append(record)
                continue
            merged = dict(record)
            merged.update(summary)
            enriched.append(merged)
        return enriched

    def _load_records(self) -> list[dict[str, Any]]:
        cache_key = (
            str(self.structure_index_path.resolve()),
            str(self.units_forest_path.resolve()),
        )
        cached = _RECORD_CACHE.get(cache_key)
        if cached is not None:
            return self._attach_summary_fields(cached)
        if self.structure_index_path.exists():
            records = _read_jsonl(self.structure_index_path)
            if records:
                _RECORD_CACHE[cache_key] = records
                return self._attach_summary_fields(records)
        if not self.units_forest_path.exists():
            raise FileNotFoundError(f"Units forest not found: {self.units_forest_path}")
        records = [_project_units_forest_record(record) for record in _read_jsonl(self.units_forest_path)]
        _RECORD_CACHE[cache_key] = records
        return self._attach_summary_fields(records)

    def candidate_records(
        self,
        view: TargetForestView,
        *,
        candidate_limit: int = 400,
    ) -> list[dict[str, Any]]:
        view_anchor_kinds = {item.anchor_kind for item in view.forest.anchors}
        view_relation_types = {
            _extract_relation_type(item) for item in view.forest.relation_sigs
        } or {"none"}
        view_kind = str(view.view_kind or "")
        view_anchor_count = len(view.forest.anchors)
        view_relation_count = len(view.forest.relation_sigs)

        candidates: list[tuple[float, dict[str, Any]]] = []
        for record in self.records:
            local_kind = str(record.get("local_forest_kind") or "")
            if view_kind == "statement_centered" and local_kind == "expression_centered":
                continue
            if view_kind == "expression_centered" and local_kind == "method_decl":
                continue
            record_anchor_kinds = set(record.get("anchor_kinds") or [])
            if view_anchor_kinds and record_anchor_kinds and not (view_anchor_kinds & record_anchor_kinds):
                continue
            record_relation_types = set(record.get("relation_types") or [])
            overlap_rel = len(view_relation_types & record_relation_types)
            overlap_anchor = len(view_anchor_kinds & record_anchor_kinds)
            if overlap_anchor <= 0 and overlap_rel <= 0:
                continue
            anchor_delta = abs(int(record.get("anchor_count") or 0) - view_anchor_count)
            relation_delta = abs(int(record.get("relation_count") or 0) - view_relation_count)
            quick_score = float(overlap_anchor) * 1.5 + float(overlap_rel) - 0.15 * float(anchor_delta) - 0.1 * float(relation_delta)
            if quick_score <= 0:
                continue
            candidates.append((quick_score, record))

        candidates.sort(
            key=lambda item: (
                -float(item[0]),
                str((item[1].get("quality_tier") or "")),
                str(item[1].get("unit_id") or ""),
            )
        )
        return [record for _score, record in candidates[: max(int(candidate_limit), 0)]]

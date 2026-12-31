from __future__ import annotations

import json
import math
from copy import copy
from functools import lru_cache
from pathlib import Path
from typing import Any

from agent.common import load_agent_config

from .phase2_types import (
    OrphanUnitRecord,
    SkillCandidateAggregate,
    SkillCardSnapshot,
    UnitEvidenceBinding,
    ViewFeatureVector,
)
from .semantic_similarity import SemanticSimilarityScorer
from .structural_types import StructuralPhase1Result, TargetForestView, UnitRecallHit
from .types import compact_ws, unique_list
from .knowledge_paths import AST_UNITS, ENRICHED_UNITS, MECHANISMS, UNIT_INDEX

SKILL_RETRIEVAL_MODES = {"dual", "semantic_only", "structural_only"}


def normalize_skill_retrieval_mode(raw: str | None) -> str:
    mode = str(raw or "dual").strip().lower().replace("-", "_")
    aliases = {
        "both": "dual",
        "hybrid": "dual",
        "pooled": "dual",
        "semantic": "semantic_only",
        "semantics": "semantic_only",
        "no_structural": "semantic_only",
        "without_structural": "semantic_only",
        "structural": "structural_only",
        "structure": "structural_only",
        "no_semantic": "structural_only",
        "without_semantic": "structural_only",
    }
    mode = aliases.get(mode, mode)
    if mode not in SKILL_RETRIEVAL_MODES:
        raise ValueError(f"unsupported_skill_retrieval_mode:{raw}")
    return mode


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


def _view_anchor_sig(view: TargetForestView) -> str:
    anchor_sig = str((view.build_meta or {}).get("anchor_sig") or "")
    if anchor_sig:
        return anchor_sig
    if view.forest.anchors:
        return str(view.forest.anchors[0].anchor_sig or "")
    return ""


def _statement_line(view: TargetForestView) -> int:
    try:
        return int((view.build_meta or {}).get("statement_line") or 0)
    except (TypeError, ValueError):
        return 0


def _statement_ordinals(target_forests: list[TargetForestView]) -> dict[str, int]:
    grouped: dict[tuple[str, str], list[TargetForestView]] = {}
    for view in target_forests:
        anchor_sig = _view_anchor_sig(view)
        if not anchor_sig:
            continue
        key = (view.view_kind, anchor_sig)
        grouped.setdefault(key, []).append(view)
    ordinals: dict[str, int] = {}
    for views in grouped.values():
        views.sort(
            key=lambda item: (
                _statement_line(item),
                item.view_id,
            )
        )
        for index, view in enumerate(views, start=1):
            ordinals[view.view_id] = index
    return ordinals


class UnitEvidenceStore:
    def __init__(
        self,
        *,
        structure_index_path: str | Path | None = None,
        ast_bug_units_path: str | Path | None = None,
        enriched_units_path: str | Path | None = None,
    ) -> None:
        self.structure_index_path = Path(structure_index_path) if structure_index_path else UNIT_INDEX
        self.ast_bug_units_path = Path(ast_bug_units_path) if ast_bug_units_path else AST_UNITS
        self.enriched_units_path = Path(enriched_units_path) if enriched_units_path else ENRICHED_UNITS
        self.structure_index = self._load_index(self.structure_index_path)
        self.ast_bug_units = self._load_index(self.ast_bug_units_path)
        self.enriched_units = self._load_index(self.enriched_units_path)

    @staticmethod
    @lru_cache(maxsize=12)
    def _load_index(path: Path) -> dict[str, dict[str, Any]]:
        if not path.exists():
            return {}
        records = _read_jsonl(path)
        result: dict[str, dict[str, Any]] = {}
        for record in records:
            unit_id = str(record.get("unit_id") or "").strip()
            if not unit_id:
                continue
            result[unit_id] = dict(record)
        return result

    def unit_metadata(self, unit_id: str) -> dict[str, Any]:
        index_record = dict(self.structure_index.get(unit_id) or {})
        ast_record = dict(self.ast_bug_units.get(unit_id) or {})
        enriched_record = dict(self.enriched_units.get(unit_id) or {})
        representation = dict((enriched_record.get("representation") or {}).get("raw") or {})
        return {
            "project_id": str(index_record.get("project_id") or ast_record.get("project_id") or enriched_record.get("project_id") or ""),
            "file_path": str(index_record.get("file_path") or ast_record.get("file_path") or enriched_record.get("file_path") or ""),
            "focus_class_name": str(index_record.get("focus_class_name") or ast_record.get("focus_class_name") or enriched_record.get("focus_class_name") or ""),
            "focus_method_signature": str(index_record.get("focus_method_signature") or ast_record.get("focus_method_signature") or enriched_record.get("focus_method_signature") or ""),
            "fixed_node_code": str(ast_record.get("fixed_node_code") or ""),
            "representation_after": str(representation.get("after") or ""),
            "changed_symbols": [str(item) for item in ast_record.get("changed_symbols") or []],
            "changed_api_calls": [str(item) for item in ast_record.get("changed_api_calls") or []],
            "node_location": dict(ast_record.get("node_location") or {}),
            "relative_start_line": index_record.get("relative_start_line"),
            "relative_end_line": index_record.get("relative_end_line"),
            "relative_start_ratio": index_record.get("relative_start_ratio"),
            "relative_end_ratio": index_record.get("relative_end_ratio"),
            "quality_tier": str(index_record.get("quality_tier") or ""),
            "strategy": str(index_record.get("strategy") or ""),
        }


class SkillCardStore:
    def __init__(
        self,
        *,
        skill_registry_path: str | Path | None = None,
        online_index_path: str | Path | None = None,
    ) -> None:
        self.skill_registry_path = Path(skill_registry_path) if skill_registry_path else MECHANISMS
        self.online_index_path = Path(online_index_path) if online_index_path else None
        self.skill_registry = self._load_index(self.skill_registry_path)
        self.online_index = self._load_index(self.online_index_path) if self.online_index_path else {}

    @staticmethod
    @lru_cache(maxsize=8)
    def _load_index(path: Path) -> dict[str, dict[str, Any]]:
        if not path.exists():
            return {}
        records = _read_jsonl(path)
        result: dict[str, dict[str, Any]] = {}
        for record in records:
            skill_id = str(record.get("skill_id") or "").strip()
            if not skill_id:
                continue
            result[skill_id] = dict(record)
        return result

    def get(self, skill_id: str) -> SkillCardSnapshot:
        registry = dict(self.skill_registry.get(skill_id) or {})
        online = dict(self.online_index.get(skill_id) or {})
        merged = dict(online)
        merged.update(registry)
        return SkillCardSnapshot(
            skill_id=skill_id,
            skill_name=str(merged.get("skill_name") or skill_id),
            status=str(merged.get("status") or ""),
            source_group_id=str(merged.get("source_group_id") or ""),
            group_size=int(merged.get("group_size") or 0),
            group_cohesion_score=float(merged.get("group_cohesion_score") or 0.0),
            focus_keywords=[str(item) for item in merged.get("focus_keywords") or []],
            applicability_summary=compact_ws(str(merged.get("applicability_summary") or "")),
            bug_mechanism_summary=compact_ws(str(merged.get("bug_mechanism_summary") or "")),
            injection_intent_summary=compact_ws(str(merged.get("injection_intent_summary") or "")),
            expected_failure_signal=compact_ws(str(merged.get("expected_failure_signal") or "")),
            retrieval_text=str(merged.get("retrieval_text") or ""),
            unsafe_contexts=[str(item) for item in merged.get("unsafe_contexts") or []],
            representative_unit_ids=[str(item) for item in merged.get("representative_unit_ids") or []],
            evidence_unit_ids=[str(item) for item in merged.get("evidence_unit_ids") or []],
            path=str(merged.get("path") or ""),
        )

    def excluding_projects(
        self, unit_store: UnitEvidenceStore, projects: list[str] | tuple[str, ...],
    ) -> SkillCardStore:
        """Build a per-target view without changing cached records or rewriting summaries."""
        from .structural_project_filter import filter_unit_records

        cards = [self.get(sid) for sid in self.all_skill_ids()]
        unit_ids = {uid for card in cards for uid in card.evidence_unit_ids}
        allowed, _ = filter_unit_records(
            [{"unit_id": uid, "project_id": unit_store.unit_metadata(uid)["project_id"]}
             for uid in unit_ids],
            projects, ast_bug_units_path=unit_store.ast_bug_units_path,
        )
        eligible = {record["unit_id"] for record in allowed}
        view = copy(self)
        # Snapshots already merge the online index. Keep raw examples out of this view.
        view.skill_registry = {}
        view.online_index = {}
        for card in cards:
            evidence = unique_list([uid for uid in card.evidence_unit_ids if uid in eligible])
            if not evidence:
                continue
            representatives = [uid for uid in card.representative_unit_ids if uid in evidence]
            card.evidence_unit_ids = evidence
            card.representative_unit_ids = representatives or evidence[:1]
            view.skill_registry[card.skill_id] = card.to_dict()
        return view

    def all_skill_ids(self) -> list[str]:
        return sorted(self.skill_registry)


def _view_feature_vector(view: TargetForestView, ordinal_lookup: dict[str, int]) -> ViewFeatureVector:
    anchor_pairs = [f"{item.anchor_kind}::{item.anchor_sig}" for item in view.forest.anchors]
    return ViewFeatureVector(
        view_id=view.view_id,
        view_kind=view.view_kind,
        forest_sig=view.forest.forest_sig,
        bucket_key=view.forest.bucket_key,
        anchor_pairs=anchor_pairs,
        relation_sigs=[str(item) for item in view.forest.relation_sigs],
        trigger_reasons=[str(item) for item in view.trigger_reasons],
        source_summary=str(view.source_summary or ""),
        statement_line=_statement_line(view),
        statement_ordinal=int(ordinal_lookup.get(view.view_id) or 0),
        build_meta=dict(view.build_meta or {}),
    )


def _binding_from_hits(
    unit_id: str,
    raw_hit: UnitRecallHit | None,
    diversified_hit: UnitRecallHit | None,
    *,
    view_lookup: dict[str, TargetForestView],
    ordinal_lookup: dict[str, int],
    unit_store: UnitEvidenceStore,
) -> UnitEvidenceBinding:
    base = raw_hit or diversified_hit
    assert base is not None
    matched_view_ids = unique_list(
        list((raw_hit.matched_view_ids if raw_hit else []) or [])
        + list((diversified_hit.matched_view_ids if diversified_hit else []) or [])
    )
    if not matched_view_ids and base.matched_view_id:
        matched_view_ids = [base.matched_view_id]
    view_feature_vectors = [
        _view_feature_vector(view_lookup[view_id], ordinal_lookup)
        for view_id in matched_view_ids
        if view_id in view_lookup
    ]
    return UnitEvidenceBinding(
        unit_id=unit_id,
        skill_id=str(base.skill_id or ""),
        score=float(raw_hit.score if raw_hit else base.score),
        diversified_score=float(diversified_hit.diversified_score if diversified_hit else base.diversified_score),
        hit_count=int(max(raw_hit.hit_count if raw_hit else 0, diversified_hit.hit_count if diversified_hit else 0, base.hit_count)),
        matched_view_ids=matched_view_ids,
        matched_view_kind=str(base.matched_view_kind or ""),
        unit_forest_sig=str(base.unit_forest_sig or ""),
        target_forest_sig=str(base.target_forest_sig or ""),
        strategy=str(base.strategy or ""),
        quality_tier=str(base.quality_tier or ""),
        score_breakdown=dict((raw_hit.score_breakdown if raw_hit else base.score_breakdown) or {}),
        unit_metadata=unit_store.unit_metadata(unit_id),
        view_feature_vectors=view_feature_vectors,
    )


def _region_keys(bindings: list[UnitEvidenceBinding]) -> list[int]:
    regions = {
        int(vector.statement_line)
        for binding in bindings
        for vector in binding.view_feature_vectors
        if int(vector.statement_line or 0) > 0
    }
    return sorted(regions)


def _coverage_score(bindings: list[UnitEvidenceBinding]) -> tuple[float, float, int]:
    evidence_count = len(bindings)
    regions = _region_keys(bindings)
    region_count = len(regions)
    distinct_view_count = len(
        {
            vector.view_id
            for binding in bindings
            for vector in binding.view_feature_vectors
            if vector.view_id
        }
    )
    coverage = min(
        1.0,
        0.55 * (min(evidence_count, 4) / 4.0) + 0.45 * (min(region_count, 3) / 3.0),
    )
    coverage_bonus = min(
        0.12,
        0.04 * math.log2(1 + max(distinct_view_count, 0)) + 0.03 * min(region_count, 2),
    )
    return round(coverage, 4), round(coverage_bonus, 4), distinct_view_count


def _primary_and_supporting_unit_ids(skill_card: SkillCardSnapshot) -> tuple[str, list[str]]:
    ordered = unique_list(
        [str(item) for item in skill_card.representative_unit_ids]
        + [str(item) for item in skill_card.evidence_unit_ids]
    )
    if not ordered:
        return "", []
    return ordered[0], ordered[1:]


def _aggregate_structural_skills(
    phase1_result: StructuralPhase1Result,
    *,
    unit_store: UnitEvidenceStore,
    skill_store: SkillCardStore,
    structural_exclude_projects: list[str] | tuple[str, ...] | None = None,
) -> tuple[list[SkillCandidateAggregate], list[OrphanUnitRecord]]:
    view_lookup = {view.view_id: view for view in phase1_result.target_forests}
    ordinal_lookup = _statement_ordinals(phase1_result.target_forests)

    raw_by_unit = {hit.unit_id: hit for hit in phase1_result.top_units_raw}
    all_unit_ids = unique_list(list(raw_by_unit))

    bindings: list[UnitEvidenceBinding] = []
    for unit_id in all_unit_ids:
        raw_hit = raw_by_unit.get(unit_id)
        bindings.append(
            _binding_from_hits(
                unit_id,
                raw_hit,
                None,
                view_lookup=view_lookup,
                ordinal_lookup=ordinal_lookup,
                unit_store=unit_store,
            )
        )

    aggregates: list[SkillCandidateAggregate] = []
    orphan_units: list[OrphanUnitRecord] = []
    by_skill: dict[str, list[UnitEvidenceBinding]] = {}
    if structural_exclude_projects:
        from .structural_project_filter import filter_unit_records
        allowed, _ = filter_unit_records(
            [{"unit_id": binding.unit_id, **binding.unit_metadata} for binding in bindings],
            structural_exclude_projects, ast_bug_units_path=unit_store.ast_bug_units_path,
        )
        allowed_ids = {row["unit_id"] for row in allowed}
        bindings = [
            binding for binding in bindings
            if binding.unit_id in allowed_ids and (
                not binding.skill_id or binding.unit_id in skill_store.get(binding.skill_id).evidence_unit_ids
            )
        ]
    for binding in bindings:
        if not str(binding.skill_id or "").strip():
            orphan_units.append(
                OrphanUnitRecord(
                    unit_id=binding.unit_id,
                    reason="missing_skill_id",
                    binding=binding,
                )
            )
            continue
        by_skill.setdefault(binding.skill_id, []).append(binding)

    for skill_id, skill_bindings in by_skill.items():
        skill_bindings.sort(
            key=lambda item: (
                -float(item.diversified_score),
                -float(item.score),
                -int(item.hit_count),
                item.unit_id,
            )
        )
        skill_card = skill_store.get(skill_id)
        structural_unit_scores = [float(item.score) for item in skill_bindings]
        structural_skill_score = (
            sum(structural_unit_scores) / float(max(len(structural_unit_scores), 1))
        )
        coverage, coverage_bonus, distinct_view_count = _coverage_score(skill_bindings)
        regions = _region_keys(skill_bindings)
        matched_view_ids = unique_list(
            [view_id for item in skill_bindings for view_id in item.matched_view_ids]
        )
        primary = skill_bindings[0]
        selection_reason = (
            f"Primary unit {primary.unit_id} leads skill {skill_id} with structural_skill_score={structural_skill_score:.4f}; "
            f"evidence_count={len(skill_bindings)}, distinct_views={distinct_view_count}, "
            f"regions={regions or ['method_scope']}."
        )
        aggregates.append(
            SkillCandidateAggregate(
                skill_id=skill_id,
                skill_name=skill_card.skill_name,
                aggregated_score=round(structural_skill_score, 4),
                aggregation_breakdown={
                    "mean_structural_unit_score": round(structural_skill_score, 4),
                    "structural_unit_count": len(structural_unit_scores),
                    "coverage": coverage,
                    "coverage_bonus": coverage_bonus,
                    "structural_skill_score": round(structural_skill_score, 4),
                    "semantic_skill_score": 0.0,
                    "structural_weight": 1.0,
                    "semantic_weight": 0.0,
                    "semantic_applicability_score": 0.0,
                    "semantic_mechanism_score": 0.0,
                    "semantic_intent_score": 0.0,
                    "semantic_keyword_score": 0.0,
                    "semantic_retrieval_text_score": 0.0,
                    "distinct_view_count": distinct_view_count,
                    "distinct_region_count": len(regions),
                    "pool_sources": ["structural"],
                },
                primary_unit_id=primary.unit_id,
                supporting_unit_ids=[item.unit_id for item in skill_bindings],
                matched_view_ids=matched_view_ids,
                distinct_target_regions=regions,
                evidence_count=len(skill_bindings),
                selection_reason=selection_reason,
                skill_card=skill_card,
                unit_bindings=skill_bindings,
            )
        )

    aggregates.sort(
        key=lambda item: (
            -float((item.aggregation_breakdown or {}).get("structural_skill_score") or 0.0),
            -int(item.evidence_count),
            item.skill_id,
        )
    )
    orphan_units.sort(
        key=lambda item: (
            -float(item.binding.diversified_score),
            -float(item.binding.score),
            item.unit_id,
        )
    )
    return aggregates, orphan_units


def _rank_norm(rank: int, total: int) -> float:
    if rank <= 0 or total <= 0:
        return 0.0
    if total <= 1:
        return 1.0
    return max(0.0, 1.0 - float(rank - 1) / float(total - 1))


def _minmax_norm(value: float, minimum: float, maximum: float) -> float:
    if maximum <= minimum:
        return 1.0 if maximum > 0.0 else 0.0
    return max(0.0, min(1.0, (float(value) - minimum) / float(maximum - minimum)))


def _semantic_skill_candidates(
    phase1_result: StructuralPhase1Result,
    *,
    skill_store: SkillCardStore,
    config_path: str | None,
    candidate_limit: int,
) -> tuple[list[dict[str, Any]], SemanticSimilarityScorer]:
    embedding_config = dict(load_agent_config(config_path).get("embedding") or {})
    require_embeddings = bool(embedding_config.get("required", False))
    use_embeddings = bool(embedding_config.get("enabled", False)) or require_embeddings
    semantic_scorer = SemanticSimilarityScorer(
        config_path=config_path,
        use_embeddings=use_embeddings,
        require_embeddings=require_embeddings,
    )
    skill_cards = [skill_store.get(skill_id) for skill_id in skill_store.all_skill_ids()]
    if use_embeddings:
        profile = phase1_result.target_semantic_profile
        texts = [
            profile.applicability_summary,
            profile.bug_mechanism_summary,
            profile.injection_intent_summary,
            semantic_scorer.target_profile_text(profile),
        ]
        for card in skill_cards:
            texts.extend([
                card.applicability_summary,
                card.bug_mechanism_summary,
                card.injection_intent_summary,
                " ".join(str(item) for item in card.focus_keywords),
                card.retrieval_text,
            ])
        semantic_scorer.prepare_texts(texts)
    candidates: list[dict[str, Any]] = []
    for skill_card in skill_cards:
        skill_id = skill_card.skill_id
        semantic_alignment = semantic_scorer.triplet_similarity(
            phase1_result.target_semantic_profile,
            applicability_summary=skill_card.applicability_summary,
            bug_mechanism_summary=skill_card.bug_mechanism_summary,
            injection_intent_summary=skill_card.injection_intent_summary,
            focus_keywords=skill_card.focus_keywords,
            retrieval_text=skill_card.retrieval_text,
        )
        candidates.append(
            {
                "skill_id": skill_id,
                "skill_card": skill_card,
                "semantic_skill_score": float(semantic_alignment.get("overall") or 0.0),
                "semantic_alignment": semantic_alignment,
            }
        )
    candidates.sort(
        key=lambda item: (
            -float(item.get("semantic_skill_score") or 0.0),
            str(item.get("skill_id") or ""),
        )
    )
    return candidates[: max(int(candidate_limit), 0)], semantic_scorer


def route_units_to_skills(
    phase1_result: StructuralPhase1Result,
    *,
    unit_store: UnitEvidenceStore | None = None,
    skill_store: SkillCardStore | None = None,
    config_path: str | None = None,
    retrieval_mode: str = "dual",
    structural_exclude_projects: list[str] | tuple[str, ...] | None = None,
) -> tuple[list[SkillCandidateAggregate], list[OrphanUnitRecord], dict[str, Any]]:
    normalized_retrieval_mode = normalize_skill_retrieval_mode(retrieval_mode)
    resolved_unit_store = unit_store or UnitEvidenceStore()
    resolved_skill_store = skill_store or SkillCardStore()
    excluded_skill_ids: set[str] = set()
    structural_phase1 = phase1_result
    if structural_exclude_projects:
        from .structural_project_filter import refilter_phase1
        original_ids = set(resolved_skill_store.all_skill_ids())
        resolved_skill_store = resolved_skill_store.excluding_projects(
            resolved_unit_store, structural_exclude_projects)
        excluded_skill_ids = original_ids.difference(resolved_skill_store.all_skill_ids())
        structural_phase1 = refilter_phase1(
            phase1_result, structural_exclude_projects,
            structure_index_path=resolved_unit_store.structure_index_path,
            config_path=config_path,
        )
    structural_aggregates, orphan_units = _aggregate_structural_skills(
        structural_phase1,
        unit_store=resolved_unit_store,
        skill_store=resolved_skill_store,
        **({"structural_exclude_projects": structural_exclude_projects}
           if structural_exclude_projects else {}),
    )
    candidate_limit = max(int(len(phase1_result.top_units_raw) or 0), 0)
    if structural_exclude_projects:
        candidate_limit = max(int(structural_phase1.options.get(
            "semantic_candidate_limit", candidate_limit)), 0)
    use_structural = normalized_retrieval_mode in {"dual", "structural_only"}
    use_semantic = normalized_retrieval_mode in {"dual", "semantic_only"}
    structural_top = list(structural_aggregates[:candidate_limit]) if use_structural and candidate_limit > 0 else []
    if use_semantic:
        semantic_top, semantic_scorer = _semantic_skill_candidates(
            phase1_result,
            skill_store=resolved_skill_store,
            config_path=config_path,
            candidate_limit=candidate_limit,
        )
    else:
        semantic_top = []
        semantic_scorer = SemanticSimilarityScorer(config_path=config_path, use_embeddings=False)

    structural_scores = [
        float((item.aggregation_breakdown or {}).get("structural_skill_score") or 0.0)
        for item in structural_top
    ]
    structural_min = min(structural_scores) if structural_scores else 0.0
    structural_max = max(structural_scores) if structural_scores else 0.0
    semantic_scores = [
        float(item.get("semantic_skill_score") or 0.0)
        for item in semantic_top
    ]
    semantic_min = min(semantic_scores) if semantic_scores else 0.0
    semantic_max = max(semantic_scores) if semantic_scores else 0.0

    structural_map = {item.skill_id: item for item in structural_top}
    structural_rank_map = {
        item.skill_id: index
        for index, item in enumerate(structural_top, start=1)
    }
    semantic_map = {
        str(item.get("skill_id") or ""): item
        for item in semantic_top
        if str(item.get("skill_id") or "").strip()
    }
    semantic_rank_map = {
        str(item.get("skill_id") or ""): index
        for index, item in enumerate(semantic_top, start=1)
        if str(item.get("skill_id") or "").strip()
    }

    pooled_skill_ids = unique_list(
        list(structural_rank_map.keys()) + list(semantic_rank_map.keys())
    )
    pooled_aggregates: list[SkillCandidateAggregate] = []
    for skill_id in pooled_skill_ids:
        structural_item = structural_map.get(skill_id)
        semantic_item = semantic_map.get(skill_id)
        skill_card = (
            structural_item.skill_card
            if structural_item is not None and structural_item.skill_card is not None
            else (
                semantic_item.get("skill_card")
                if isinstance(semantic_item, dict)
                else resolved_skill_store.get(skill_id)
            )
        )
        structural_rank = int(structural_rank_map.get(skill_id) or 0)
        semantic_rank = int(semantic_rank_map.get(skill_id) or 0)
        structural_skill_score = float(
            ((structural_item.aggregation_breakdown or {}).get("structural_skill_score") or 0.0)
            if structural_item is not None
            else 0.0
        )
        semantic_skill_score = float(
            (semantic_item.get("semantic_skill_score") or 0.0)
            if isinstance(semantic_item, dict)
            else 0.0
        )
        semantic_alignment = (
            dict(semantic_item.get("semantic_alignment") or {})
            if isinstance(semantic_item, dict)
            else {}
        )
        struct_rank_norm = _rank_norm(structural_rank, len(structural_top))
        struct_score_norm = _minmax_norm(
            structural_skill_score,
            structural_min,
            structural_max,
        ) if structural_rank > 0 else 0.0
        sem_rank_norm = _rank_norm(semantic_rank, len(semantic_top))
        sem_score_norm = _minmax_norm(
            semantic_skill_score,
            semantic_min,
            semantic_max,
        ) if semantic_rank > 0 else 0.0
        structural_pool_score = round(
            0.6 * struct_rank_norm + 0.4 * struct_score_norm,
            4,
        ) if structural_rank > 0 else 0.0
        semantic_pool_score = round(
            0.6 * sem_rank_norm + 0.4 * sem_score_norm,
            4,
        ) if semantic_rank > 0 else 0.0
        overlap_flag = 1.0 if structural_rank > 0 and semantic_rank > 0 else 0.0
        if normalized_retrieval_mode == "structural_only":
            final_pool_score = structural_pool_score
            structural_weight = 1.0
            semantic_weight = 0.0
            overlap_weight = 0.0
        elif normalized_retrieval_mode == "semantic_only":
            final_pool_score = semantic_pool_score
            structural_weight = 0.0
            semantic_weight = 1.0
            overlap_weight = 0.0
        else:
            final_pool_score = round(
                0.44 * structural_pool_score
                + 0.44 * semantic_pool_score
                + 0.12 * overlap_flag,
                4,
            )
            structural_weight = 0.44
            semantic_weight = 0.44
            overlap_weight = 0.12

        pool_sources: list[str] = []
        if structural_rank > 0:
            pool_sources.append("structural")
        if semantic_rank > 0:
            pool_sources.append("semantic")

        if structural_item is not None:
            primary_unit_id = structural_item.primary_unit_id
            supporting_unit_ids = list(structural_item.supporting_unit_ids)
            matched_view_ids = list(structural_item.matched_view_ids)
            distinct_target_regions = list(structural_item.distinct_target_regions)
            evidence_count = int(structural_item.evidence_count)
            unit_bindings = list(structural_item.unit_bindings)
            coverage = float((structural_item.aggregation_breakdown or {}).get("coverage") or 0.0)
            coverage_bonus = float((structural_item.aggregation_breakdown or {}).get("coverage_bonus") or 0.0)
            distinct_view_count = int((structural_item.aggregation_breakdown or {}).get("distinct_view_count") or 0)
        else:
            primary_unit_id, supporting_unit_ids = _primary_and_supporting_unit_ids(skill_card)
            matched_view_ids = []
            distinct_target_regions = []
            evidence_count = 0
            unit_bindings = []
            coverage = 0.0
            coverage_bonus = 0.0
            distinct_view_count = 0

        selection_reason = (
            f"Pooled from {', '.join(pool_sources)} sources; "
            f"structural_rank={structural_rank or 'none'}, semantic_rank={semantic_rank or 'none'}, "
            f"structural_pool_score={structural_pool_score:.4f}, semantic_pool_score={semantic_pool_score:.4f}, "
            f"final_pool_score={final_pool_score:.4f}."
        )
        pooled_aggregates.append(
            SkillCandidateAggregate(
                skill_id=skill_id,
                skill_name=skill_card.skill_name,
                aggregated_score=final_pool_score,
                aggregation_breakdown={
                    "skill_retrieval_mode": normalized_retrieval_mode,
                    "structural_skill_score": round(structural_skill_score, 4),
                    "semantic_skill_score": round(semantic_skill_score, 4),
                    "structural_rank": structural_rank,
                    "semantic_rank": semantic_rank,
                    "struct_rank_norm": round(struct_rank_norm, 4),
                    "struct_score_norm": round(struct_score_norm, 4),
                    "sem_rank_norm": round(sem_rank_norm, 4),
                    "sem_score_norm": round(sem_score_norm, 4),
                    "structural_pool_score": round(structural_pool_score, 4),
                    "semantic_pool_score": round(semantic_pool_score, 4),
                    "overlap_bonus": round(overlap_flag, 4),
                    "final_pool_score": round(final_pool_score, 4),
                    "structural_weight": structural_weight,
                    "semantic_weight": semantic_weight,
                    "overlap_weight": overlap_weight,
                    "pool_sources": pool_sources,
                    "mean_structural_unit_score": round(structural_skill_score, 4),
                    "structural_unit_count": len(unit_bindings),
                    "coverage": round(coverage, 4),
                    "coverage_bonus": round(coverage_bonus, 4),
                    "semantic_applicability_score": float((semantic_alignment.get("applicability") or {}).get("combined") or 0.0),
                    "semantic_mechanism_score": float((semantic_alignment.get("mechanism") or {}).get("combined") or 0.0),
                    "semantic_intent_score": float((semantic_alignment.get("intent") or {}).get("combined") or 0.0),
                    "semantic_keyword_score": float(semantic_alignment.get("keyword_score") or 0.0),
                    "semantic_retrieval_text_score": float(semantic_alignment.get("retrieval_text_score") or 0.0),
                    "distinct_view_count": distinct_view_count,
                    "distinct_region_count": len(distinct_target_regions),
                    "embedding_enabled": bool(semantic_alignment.get("embedding_enabled") or semantic_scorer.embedding_enabled),
                    "embedding_error": str(semantic_alignment.get("embedding_error") or semantic_scorer.embedding_error or ""),
                },
                primary_unit_id=primary_unit_id,
                supporting_unit_ids=supporting_unit_ids,
                matched_view_ids=matched_view_ids,
                distinct_target_regions=distinct_target_regions,
                evidence_count=evidence_count,
                selection_reason=selection_reason,
                skill_card=skill_card,
                unit_bindings=unit_bindings,
            )
        )

    pooled_aggregates.sort(
        key=lambda item: (
            -float(item.aggregated_score),
            -int(item.evidence_count),
            item.skill_id,
        )
    )
    routing_trace = {
        "skill_retrieval_mode": normalized_retrieval_mode,
        "structural_recall_enabled": use_structural,
        "semantic_recall_enabled": use_semantic,
        "input_raw_units": len(phase1_result.top_units_raw),
        "input_diversified_units": len(phase1_result.top_units_diversified),
        "structural_candidate_limit": candidate_limit,
        "semantic_candidate_limit": candidate_limit,
        "structural_aggregated_skills": len(structural_aggregates),
        "structural_top_skill_count": len(structural_top),
        "semantic_top_skill_count": len(semantic_top),
        "candidate_pool_count": len(pooled_aggregates),
        "orphan_units": len(orphan_units),
        "target_semantic_profile_status": phase1_result.target_semantic_profile.normalization_status,
        "semantic_embeddings_enabled": bool(semantic_scorer.embedding_enabled),
        "semantic_embedding_error": str(semantic_scorer.embedding_error or ""),
        "semantic_embedding_meta": semantic_scorer.embedding_meta,
        "structural_top_skill_ids": [item.skill_id for item in structural_top],
        "semantic_top_skill_ids": [
            str(item.get("skill_id") or "")
            for item in semantic_top
            if str(item.get("skill_id") or "").strip()
        ],
        "selected_skill_ids": [item.skill_id for item in pooled_aggregates],
        "structural_top_skills": [item.to_dict() for item in structural_top],
        "semantic_top_skills": [
            {
                "skill_id": str(item.get("skill_id") or ""),
                "skill_name": item.get("skill_card").skill_name if item.get("skill_card") is not None else str(item.get("skill_id") or ""),
                "semantic_skill_score": round(float(item.get("semantic_skill_score") or 0.0), 4),
                "semantic_rank": int(semantic_rank_map.get(str(item.get("skill_id") or "")) or 0),
                "aggregation_breakdown": {
                    "semantic_applicability_score": float(((item.get("semantic_alignment") or {}).get("applicability") or {}).get("combined") or 0.0),
                    "semantic_mechanism_score": float(((item.get("semantic_alignment") or {}).get("mechanism") or {}).get("combined") or 0.0),
                    "semantic_intent_score": float(((item.get("semantic_alignment") or {}).get("intent") or {}).get("combined") or 0.0),
                    "semantic_keyword_score": float((item.get("semantic_alignment") or {}).get("keyword_score") or 0.0),
                    "semantic_retrieval_text_score": float((item.get("semantic_alignment") or {}).get("retrieval_text_score") or 0.0),
                },
            }
            for item in semantic_top
        ],
    }
    if structural_exclude_projects:
        routing_trace["structural_project_filter"] = dict(
            structural_phase1.options.get("structural_project_filter") or {})
        routing_trace["structural_project_filter"].update({
            "semantic_skill_filtering": use_semantic,
            "semantic_excluded_skill_ids": sorted(excluded_skill_ids),
        })
        routing_trace["structural_project_filter"]["structural_evidence_unit_ids"] = sorted({
            binding.unit_id for aggregate in structural_aggregates
            for binding in aggregate.unit_bindings
        })
    return pooled_aggregates, orphan_units, routing_trace

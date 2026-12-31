from __future__ import annotations

from typing import Any

from common import unique_list


DEFECTS4J_PATH_REWRITES = (
    ("offline_data/datasets/defects4j/", "offline_data/dataset/defects4j/"),
    ("datasets/defects4j/", "offline_data/dataset/defects4j/"),
    ("defects4j/", "offline_data/dataset/defects4j/"),
)


def normalize_defects4j_ref(value: Any) -> Any:
    if not isinstance(value, str):
        return value
    normalized = value.replace("\\", "/")
    for source_prefix, target_prefix in DEFECTS4J_PATH_REWRITES:
        if normalized.startswith(source_prefix):
            return target_prefix + normalized[len(source_prefix) :]
    return normalized


def normalize_defects4j_refs(values: Any) -> Any:
    if not isinstance(values, list):
        return values
    return [normalize_defects4j_ref(item) for item in values]


def normalize_bug_instance_record(record: dict[str, Any]) -> dict[str, Any]:
    if record.get("dataset") != "defects4j":
        return record
    normalized = dict(record)
    normalized["local_dataset_path"] = normalize_defects4j_ref(record.get("local_dataset_path"))
    normalized["source_record_ref"] = normalize_defects4j_ref(record.get("source_record_ref"))
    normalized["raw_metadata_refs"] = normalize_defects4j_refs(record.get("raw_metadata_refs"))
    return normalized


def make_bug_instance(record: dict[str, Any]) -> dict[str, Any]:
    record = normalize_bug_instance_record(record)
    return {
        "instance_id": record.get("instance_id"),
        "schema_version": "bugforge.skill_library.v2.bug_instances.v1",
        "dataset": record.get("dataset"),
        "dataset_bug_id": record.get("dataset_bug_id"),
        "project_id": record.get("project_id"),
        "project_name": record.get("project_name"),
        "language": record.get("language"),
        "source_repo_url": record.get("source_repo_url"),
        "source_record_ref": record.get("source_record_ref"),
        "raw_metadata_refs": unique_list(record.get("raw_metadata_refs")),
        "local_dataset_path": record.get("local_dataset_path"),
        "buggy_commit": record.get("buggy_commit"),
        "fixed_commit": record.get("fixed_commit"),
        "commit_mapping_confidence": record.get("commit_mapping_confidence"),
        "version_pair_source": record.get("version_pair_source"),
        "bug_summary": record.get("bug_summary"),
        "prod_patch_text": record.get("prod_patch_text"),
        "changed_files_prod": unique_list(record.get("changed_files_prod")),
        "trigger_tests": unique_list(record.get("trigger_tests")),
        "normalization_status": record.get("normalization_status"),
        "quality_flags": unique_list(record.get("quality_flags")),
        "split": record.get("split"),
        "benchmark_group": record.get("benchmark_group"),
    }


def make_review_event(record: dict[str, Any], reason: str) -> dict[str, Any]:
    return {
        "instance_id": record.get("instance_id"),
        "dataset": record.get("dataset"),
        "project_id": record.get("project_id"),
        "reason": reason,
        "normalization_status": record.get("normalization_status"),
    }


def make_ast_bug_unit(payload: dict[str, Any]) -> dict[str, Any]:
    return {
        "unit_id": payload["unit_id"],
        "schema_version": "bugforge.skill_library.v2.ast_bug_unit.v1",
        "unit_kind": payload.get("unit_kind", "atomic"),
        "source_instance_id": payload.get("source_instance_id"),
        "dataset": payload.get("dataset"),
        "project_id": payload.get("project_id"),
        "file_path": payload.get("file_path"),
        "focus_method_signature": payload.get("focus_method_signature"),
        "focus_class_name": payload.get("focus_class_name"),
        "change_kind": payload.get("change_kind"),
        "change_subkind": payload.get("change_subkind"),
        "buggy_node_code": payload.get("buggy_node_code"),
        "fixed_node_code": payload.get("fixed_node_code"),
        "ast_node_type_before": payload.get("ast_node_type_before"),
        "ast_node_type_after": payload.get("ast_node_type_after"),
        "node_location": payload.get("node_location") or {},
        "parent_control_context": payload.get("parent_control_context"),
        "changed_symbols": unique_list(payload.get("changed_symbols")),
        "changed_api_calls": unique_list(payload.get("changed_api_calls")),
        "extraction_mode": payload.get("extraction_mode"),
        "source_recovery_mode": payload.get("source_recovery_mode"),
        "hunk_ref": payload.get("hunk_ref") or {},
        "component_atomic_unit_ids": unique_list(payload.get("component_atomic_unit_ids")),
        "merge_strategy": payload.get("merge_strategy"),
        "merge_confidence": payload.get("merge_confidence"),
        "merge_reason": payload.get("merge_reason"),
        "merge_review_required": bool(payload.get("merge_review_required", False)),
    }


def make_ast_review_event(payload: dict[str, Any]) -> dict[str, Any]:
    return {
        "schema_version": "bugforge.skill_library.v2.ast_bug_units_review.v1",
        "stage": "6.2_ast_bug_units",
        "instance_id": payload.get("instance_id"),
        "dataset": payload.get("dataset"),
        "project_id": payload.get("project_id"),
        "file_path": payload.get("file_path"),
        "reason": payload.get("reason"),
        "message": payload.get("message"),
        "metadata": payload.get("metadata") or {},
    }


def make_ast_partition_candidate(payload: dict[str, Any]) -> dict[str, Any]:
    return {
        "candidate_id": payload["candidate_id"],
        "schema_version": "bugforge.skill_library.v2.ast_partition_candidate.v2",
        "source_instance_id": payload.get("source_instance_id"),
        "dataset": payload.get("dataset"),
        "project_id": payload.get("project_id"),
        "file_path": payload.get("file_path"),
        "file_paths": unique_list(payload.get("file_paths")),
        "focus_method_signature": payload.get("focus_method_signature"),
        "focus_method_signatures": unique_list(payload.get("focus_method_signatures")),
        "partition_scope": payload.get("partition_scope"),
        "bucket_kind": payload.get("bucket_kind"),
        "hard_boundary_reason": payload.get("hard_boundary_reason"),
        "candidate_atomic_unit_ids": unique_list(payload.get("candidate_atomic_unit_ids")),
        "candidate_atomic_units": payload.get("candidate_atomic_units") or [],
        "candidate_context": payload.get("candidate_context") or {},
        "review_status": payload.get("review_status"),
        "review_decision": payload.get("review_decision"),
        "review_confidence": payload.get("review_confidence"),
        "review_decision_reason": payload.get("review_decision_reason"),
        "merge_strategy": payload.get("merge_strategy"),
        "merge_review_required": bool(payload.get("merge_review_required", False)),
        "agent_provider": payload.get("agent_provider"),
        "agent_model": payload.get("agent_model"),
        "agent_usage": payload.get("agent_usage") or {},
        "agent_request": payload.get("agent_request") or {},
        "agent_response": payload.get("agent_response") or {},
    }


def make_enriched_unit(payload: dict[str, Any]) -> dict[str, Any]:
    return {
        "unit_id": payload["unit_id"],
        "schema_version": "bugforge.skill_library.v2.enriched_unit.v2",
        "source_instance_id": payload.get("source_instance_id"),
        "dataset": payload.get("dataset"),
        "project_id": payload.get("project_id"),
        "file_path": payload.get("file_path"),
        "focus_class_name": payload.get("focus_class_name"),
        "focus_method_signature": payload.get("focus_method_signature"),
        "unit_kind": payload.get("unit_kind"),
        "component_atomic_unit_ids": unique_list(payload.get("component_atomic_unit_ids")),
        "merge_strategy": payload.get("merge_strategy"),
        "merge_confidence": payload.get("merge_confidence"),
        "merge_reason": payload.get("merge_reason"),
        "merge_review_required": bool(payload.get("merge_review_required", False)),
        "enrichment_status": payload.get("enrichment_status"),
        "focus_method_before": payload.get("focus_method_before"),
        "focus_method_after": payload.get("focus_method_after"),
        "focus_method_before_start_line": payload.get("focus_method_before_start_line"),
        "focus_method_before_end_line": payload.get("focus_method_before_end_line"),
        "focus_method_after_start_line": payload.get("focus_method_after_start_line"),
        "focus_method_after_end_line": payload.get("focus_method_after_end_line"),
        "local_before_window": payload.get("local_before_window"),
        "local_after_window": payload.get("local_after_window"),
        "referenced_field_declarations": unique_list(payload.get("referenced_field_declarations")),
        "referenced_helper_methods": unique_list(payload.get("referenced_helper_methods")),
        "related_constants": unique_list(payload.get("related_constants")),
        "representation": payload.get("representation") or {},
        "representation_quality_flags": unique_list(payload.get("representation_quality_flags")),
    }


def make_enriched_review_event(payload: dict[str, Any]) -> dict[str, Any]:
    return {
        "schema_version": "bugforge.skill_library.v2.enriched_units_review.v1",
        "stage": "6.3_enriched_units",
        "unit_id": payload.get("unit_id"),
        "instance_id": payload.get("instance_id"),
        "dataset": payload.get("dataset"),
        "project_id": payload.get("project_id"),
        "file_path": payload.get("file_path"),
        "reason": payload.get("reason"),
        "message": payload.get("message"),
        "metadata": payload.get("metadata") or {},
    }


def make_summary_unit(payload: dict[str, Any]) -> dict[str, Any]:
    return {
        "unit_id": payload["unit_id"],
        "schema_version": "bugforge.skill_library.v2.summary_unit.v1",
        "source_instance_id": payload.get("source_instance_id"),
        "dataset": payload.get("dataset"),
        "project_id": payload.get("project_id"),
        "file_path": payload.get("file_path"),
        "focus_class_name": payload.get("focus_class_name"),
        "focus_method_signature": payload.get("focus_method_signature"),
        "unit_kind": payload.get("unit_kind"),
        "applicability_summary": payload.get("applicability_summary"),
        "bug_mechanism_summary": payload.get("bug_mechanism_summary"),
        "injection_intent_summary": payload.get("injection_intent_summary"),
    }


def make_summary_review_event(payload: dict[str, Any]) -> dict[str, Any]:
    return {
        "schema_version": "bugforge.skill_library.v2.summary_units_review.v1",
        "stage": "6.4_summary_units",
        "unit_id": payload.get("unit_id"),
        "instance_id": payload.get("instance_id"),
        "dataset": payload.get("dataset"),
        "project_id": payload.get("project_id"),
        "file_path": payload.get("file_path"),
        "reason": payload.get("reason"),
        "message": payload.get("message"),
        "metadata": payload.get("metadata") or {},
    }


def make_semantic_neighbor_record(payload: dict[str, Any]) -> dict[str, Any]:
    return {
        "unit_id": payload["unit_id"],
        "schema_version": "bugforge.skill_library.v2.semantic_neighbor_record.v1",
        "source_instance_id": payload.get("source_instance_id"),
        "dataset": payload.get("dataset"),
        "project_id": payload.get("project_id"),
        "file_path": payload.get("file_path"),
        "resolved_probe_k": int(payload.get("resolved_probe_k") or 0),
        "resolved_intent_probe_k": int(payload.get("resolved_intent_probe_k") or 0),
        "mechanism_candidate_unit_ids": unique_list(payload.get("mechanism_candidate_unit_ids")),
        "intent_candidate_unit_ids": unique_list(payload.get("intent_candidate_unit_ids")),
        "candidate_unit_ids": unique_list(payload.get("candidate_unit_ids")),
        "retained_neighbors": payload.get("retained_neighbors") or [],
        "retained_neighbor_count": int(payload.get("retained_neighbor_count") or 0),
    }


def make_evidence_group(payload: dict[str, Any]) -> dict[str, Any]:
    return {
        "group_id": payload["group_id"],
        "schema_version": "bugforge.skill_library.v2.evidence_group.v1",
        "member_unit_ids": unique_list(payload.get("member_unit_ids")),
        "group_size": int(payload.get("group_size") or 0),
        "formation_method": payload.get("formation_method"),
        "representative_unit_id": payload.get("representative_unit_id"),
        "mechanism_centroid_text": payload.get("mechanism_centroid_text"),
        "intent_centroid_text": payload.get("intent_centroid_text"),
        "applicability_centroid_text": payload.get("applicability_centroid_text"),
        "cohesion_score": payload.get("cohesion_score"),
        "edge_count": int(payload.get("edge_count") or 0),
        "singleton_group": bool(payload.get("singleton_group", False)),
        "group_status": payload.get("group_status"),
    }


def make_evidence_group_review_event(payload: dict[str, Any]) -> dict[str, Any]:
    return {
        "schema_version": "bugforge.skill_library.v2.evidence_groups_review.v1",
        "stage": "6.5_evidence_groups",
        "unit_id": payload.get("unit_id"),
        "group_id": payload.get("group_id"),
        "instance_id": payload.get("instance_id"),
        "dataset": payload.get("dataset"),
        "project_id": payload.get("project_id"),
        "file_path": payload.get("file_path"),
        "reason": payload.get("reason"),
        "message": payload.get("message"),
        "metadata": payload.get("metadata") or {},
    }


def make_skill_group_review_record(payload: dict[str, Any]) -> dict[str, Any]:
    return {
        "group_id": payload["group_id"],
        "schema_version": "bugforge.skill_library.v2.skill_group_review.v1",
        "group_size": int(payload.get("group_size") or 0),
        "singleton_group": bool(payload.get("singleton_group", False)),
        "representative_unit_ids": unique_list(payload.get("representative_unit_ids")),
        "source_distribution": payload.get("source_distribution") or {},
        "decision": payload.get("decision"),
        "confidence": payload.get("confidence"),
        "behavioral_signal": payload.get("behavioral_signal"),
        "injectability": payload.get("injectability"),
        "generalizability": payload.get("generalizability"),
        "decision_reason": payload.get("decision_reason"),
        "skill_value_summary": payload.get("skill_value_summary"),
        "caution_notes": unique_list(payload.get("caution_notes")),
        "provider": payload.get("provider"),
        "model": payload.get("model"),
        "usage": payload.get("usage") or {},
        "request": payload.get("request") or {},
        "response": payload.get("response") or {},
    }


def make_skill_record(payload: dict[str, Any]) -> dict[str, Any]:
    return {
        "skill_id": payload["skill_id"],
        "schema_version": "bugforge.skill_library.v2.skill.v1",
        "source_group_id": payload.get("source_group_id"),
        "group_size": int(payload.get("group_size") or 0),
        "status": payload.get("status"),
        "formation_method": payload.get("formation_method"),
        "group_cohesion_score": payload.get("group_cohesion_score"),
        "skill_name": payload.get("skill_name"),
        "focus_keywords": unique_list(payload.get("focus_keywords")),
        "applicability_summary": payload.get("applicability_summary"),
        "bug_mechanism_summary": payload.get("bug_mechanism_summary"),
        "injection_intent_summary": payload.get("injection_intent_summary"),
        "unsafe_contexts": unique_list(payload.get("unsafe_contexts")),
        "expected_failure_signal": payload.get("expected_failure_signal"),
        "representative_unit_ids": unique_list(payload.get("representative_unit_ids")),
        "evidence_unit_ids": unique_list(payload.get("evidence_unit_ids")),
        "source_distribution": payload.get("source_distribution") or {},
        "representative_examples": payload.get("representative_examples") or [],
        "eligibility_review": payload.get("eligibility_review") or {},
        "retrieval_text": payload.get("retrieval_text"),
        "generation_trace": payload.get("generation_trace") or {},
    }


def make_skill_review_event(payload: dict[str, Any]) -> dict[str, Any]:
    return {
        "schema_version": "bugforge.skill_library.v2.skill_synthesis_review.v1",
        "stage": "6.6_skill_library",
        "skill_id": payload.get("skill_id"),
        "group_id": payload.get("group_id"),
        "unit_id": payload.get("unit_id"),
        "instance_id": payload.get("instance_id"),
        "dataset": payload.get("dataset"),
        "project_id": payload.get("project_id"),
        "file_path": payload.get("file_path"),
        "reason": payload.get("reason"),
        "message": payload.get("message"),
        "metadata": payload.get("metadata") or {},
    }


def make_skill_index_record(payload: dict[str, Any]) -> dict[str, Any]:
    return {
        "skill_id": payload["skill_id"],
        "schema_version": "bugforge.skill_library.v2.skill_index.v1",
        "status": payload.get("status"),
        "skill_name": payload.get("skill_name"),
        "source_group_id": payload.get("source_group_id"),
        "group_size": int(payload.get("group_size") or 0),
        "focus_keywords": unique_list(payload.get("focus_keywords")),
        "path": payload.get("path"),
    }

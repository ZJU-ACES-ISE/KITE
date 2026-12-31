from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
import textwrap
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


SCRIPT_DIR = Path(__file__).resolve().parent
SKILL_LIBRARY_DIR = SCRIPT_DIR.parent
CODE_ROOT = SCRIPT_DIR.parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.append(str(CODE_ROOT))


DEFAULT_OUTPUT_ROOT = CODE_ROOT / "offline_data" / "skill_library_v2"
DEFAULT_SKILL_ROOT = DEFAULT_OUTPUT_ROOT / "skills" / "items"
DEFAULT_OUTPUT_PATH = DEFAULT_OUTPUT_ROOT / "review" / "manual_skill_review_results.jsonl"
DEFAULT_GROUPS_PATH = DEFAULT_OUTPUT_ROOT / "groups" / "reviewed_evidence_groups.jsonl"
DEFAULT_SKILL_REGISTRY_PATH = DEFAULT_OUTPUT_ROOT / "skills" / "skill_registry.jsonl"
DEFAULT_FINAL_LIBRARY_ROOT = DEFAULT_OUTPUT_ROOT / "review" / "final_skill_library"

WRAP_WIDTH = 108
EXAMPLE_LIMIT = 2
SKILL_INDEX_SCHEMA_VERSION = "bugforge.skill_library.v2.skill_index.v1"
ONLINE_SKILL_RECALL_INDEX_SCHEMA_VERSION = "bugforge.skill_library.v2.online_skill_recall_index.v1"
FINAL_DECISIONS_REPORT_NAME = "final_skill_decisions.jsonl"
FINAL_MANIFEST_NAME = "final_skill_library_manifest.json"

AMBIGUOUS_DIRECTION_PATTERNS = [
    re.compile(r"\beither\b", re.IGNORECASE),
    re.compile(r"\bbroaden\b.*\bnarrow\b", re.IGNORECASE),
    re.compile(r"\bnarrow\b.*\bbroaden\b", re.IGNORECASE),
    re.compile(r"\bpublic\b.*\bprivate\b", re.IGNORECASE),
    re.compile(r"\bprivate\b.*\bpublic\b", re.IGNORECASE),
    re.compile(r"\btoo public\b", re.IGNORECASE),
    re.compile(r"\btoo restrictive\b", re.IGNORECASE),
]


def configure_stdio() -> None:
    """Avoid Windows console encode crashes on reviewer-visible Unicode."""
    for stream_name in ("stdout", "stderr"):
        stream = getattr(sys, stream_name, None)
        if stream is not None and hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="backslashreplace")


configure_stdio()


@dataclass
class SkillCandidate:
    skill: dict[str, Any]
    skill_path: Path
    reason_codes: list[str]
    reason_notes: list[str]
    review_score: int
    review_priority: str

    @property
    def skill_id(self) -> str:
        return str(self.skill.get("skill_id") or "")

    @property
    def skill_name(self) -> str:
        return str(self.skill.get("skill_name") or "")


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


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


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_reviewed_skill_ids(path: Path) -> dict[str, dict[str, Any]]:
    reviewed: dict[str, dict[str, Any]] = {}
    for row in load_jsonl(path):
        skill_id = str(row.get("skill_id") or "")
        if skill_id:
            reviewed[skill_id] = row
    return reviewed


def is_final_decision(row: dict[str, Any]) -> bool:
    return str(row.get("manual_decision") or "") in {"pass", "reject"}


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


def print_divider(char: str = "=") -> None:
    print(char * WRAP_WIDTH)


def print_list(title: str, values: list[Any]) -> None:
    print(title)
    if not values:
        print("  -")
        return
    for value in values:
        print(wrap_text(str(value), indent="  - "))


def short_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def count_keys(mapping: Any) -> int:
    return len(mapping) if isinstance(mapping, dict) else 0


def has_ambiguous_direction(texts: list[str]) -> bool:
    blob = "\n".join(text for text in texts if text)
    return any(pattern.search(blob) for pattern in AMBIGUOUS_DIRECTION_PATTERNS)


def has_missing_example_side(examples: list[dict[str, Any]]) -> bool:
    for example in examples:
        raw_before = (example.get("raw_before") or "").strip()
        raw_after = (example.get("raw_after") or "").strip()
        if not raw_before or not raw_after:
            return True
    return False


def collect_reasons(skill: dict[str, Any]) -> tuple[list[str], list[str], int]:
    reasons: list[str] = []
    notes: list[str] = []
    score = 0

    review = skill.get("eligibility_review") or {}
    confidence = review.get("confidence")
    behavioral_signal = review.get("behavioral_signal")
    generalizability = review.get("generalizability")
    group_size = int(skill.get("group_size") or 0)
    cohesion = float(skill.get("group_cohesion_score") or 0.0)
    source_distribution = skill.get("source_distribution") or {}
    representative_examples = skill.get("representative_examples") or []

    dataset_span = count_keys(source_distribution.get("dataset_counts"))
    project_span = count_keys(source_distribution.get("project_counts"))
    instance_span = count_keys(source_distribution.get("instance_counts"))

    if confidence and confidence != "high":
        reasons.append("medium_or_low_confidence")
        notes.append(f"eligibility_review.confidence={confidence}")
        score += 5

    if behavioral_signal and behavioral_signal != "strong":
        reasons.append("behavioral_signal_not_strong")
        notes.append(f"eligibility_review.behavioral_signal={behavioral_signal}")
        score += 5

    if group_size >= 3 and cohesion < 0.70:
        reasons.append("multi_evidence_low_cohesion")
        notes.append(f"group_size={group_size}, group_cohesion_score={cohesion:.4f}")
        score += 4

    if group_size == 1 and generalizability != "high":
        reasons.append("singleton_without_high_generalizability")
        notes.append("singleton evidence and eligibility_review.generalizability is not high")
        score += 3

    if group_size >= 2 and instance_span == 1:
        reasons.append("multi_evidence_but_single_instance_only")
        notes.append(f"group_size={group_size}, instance_span={instance_span}, project_span={project_span}")
        score += 2

    if has_ambiguous_direction(
        [
            skill.get("skill_name") or "",
            skill.get("bug_mechanism_summary") or "",
            skill.get("injection_intent_summary") or "",
            review.get("decision_reason") or "",
        ]
    ):
        reasons.append("possible_direction_or_boundary_ambiguity")
        notes.append("skill text suggests opposite mutation directions or a family-level abstraction")
        score += 4

    if has_missing_example_side(representative_examples):
        reasons.append("representative_example_missing_raw_side")
        notes.append("at least one representative example is missing raw_before or raw_after")
        score += 2

    if (
        group_size == 1
        and dataset_span == 1
        and project_span == 1
        and instance_span == 1
        and generalizability == "medium"
    ):
        reasons.append("narrow_single_case_skill")
        notes.append("evidence comes from exactly one dataset/project/instance")
        score += 1

    return reasons, notes, score


def priority_from_score(score: int) -> str:
    if score >= 8:
        return "high"
    if score >= 4:
        return "medium"
    return "low"


def build_candidates(
    skill_root: Path,
    *,
    reviewed_map: dict[str, dict[str, Any]],
    include_reviewed: bool,
    include_all: bool,
    only_skill_id: str | None,
) -> list[SkillCandidate]:
    candidates: list[SkillCandidate] = []
    for skill_dir in sorted(skill_root.iterdir()):
        skill_path = skill_dir / "skill.json"
        if not skill_path.exists():
            continue
        skill = json.loads(skill_path.read_text(encoding="utf-8"))
        skill_id = str(skill.get("skill_id") or "")
        if not skill_id:
            continue
        if only_skill_id and skill_id != only_skill_id:
            continue
        prior = reviewed_map.get(skill_id)
        if prior and is_final_decision(prior) and not include_reviewed:
            continue
        reason_codes, reason_notes, review_score = collect_reasons(skill)
        if not include_all and not reason_codes:
            continue
        candidates.append(
            SkillCandidate(
                skill=skill,
                skill_path=skill_path,
                reason_codes=reason_codes,
                reason_notes=reason_notes,
                review_score=review_score,
                review_priority=priority_from_score(review_score),
            )
        )
    candidates.sort(
        key=lambda item: (
            {"high": 0, "medium": 1, "low": 2}[item.review_priority],
            -item.review_score,
            item.skill_id,
        )
    )
    return candidates


def display_candidate(
    candidate: SkillCandidate,
    *,
    reviewed_count: int,
    decision_counts: dict[str, int],
    index: int,
    total: int,
) -> None:
    skill = candidate.skill
    review = skill.get("eligibility_review") or {}
    source_distribution = skill.get("source_distribution") or {}
    examples = skill.get("representative_examples") or []

    print_divider("=")
    print(
        f"[{index}/{total}] skill review | reviewed={reviewed_count} | "
        f"pass={decision_counts.get('pass', 0)} reject={decision_counts.get('reject', 0)}"
    )
    print(f"skill_id: {candidate.skill_id}")
    print(f"skill_name: {candidate.skill_name}")
    print(f"skill_path: {candidate.skill_path}")
    print(
        f"priority={candidate.review_priority} score={candidate.review_score} | "
        f"group_size={skill.get('group_size')} | cohesion={skill.get('group_cohesion_score')}"
    )
    print(
        f"AI quality opinion: decision={review.get('decision')} confidence={review.get('confidence')} "
        f"behavioral_signal={review.get('behavioral_signal')} injectability={review.get('injectability')} "
        f"generalizability={review.get('generalizability')}"
    )
    print_divider("-")
    print_list("candidate reason codes", candidate.reason_codes)
    print_list("candidate reason notes", candidate.reason_notes)
    print_divider("-")
    print("AI quality summary")
    print(wrap_text(str(review.get("skill_value_summary") or review.get("decision_reason") or "-"), indent="  "))
    print_list("AI caution notes", review.get("caution_notes") or [])
    print_divider("-")
    print("skill summary")
    print(wrap_text(f"applicability: {skill.get('applicability_summary') or '-'}", indent="  "))
    print(wrap_text(f"mechanism: {skill.get('bug_mechanism_summary') or '-'}", indent="  "))
    print(wrap_text(f"intent: {skill.get('injection_intent_summary') or '-'}", indent="  "))
    print(wrap_text(f"expected_failure_signal: {skill.get('expected_failure_signal') or '-'}", indent="  "))
    print_list("focus keywords", skill.get("focus_keywords") or [])
    print_divider("-")
    print("source distribution")
    print(wrap_text(f"dataset_counts: {short_json(source_distribution.get('dataset_counts') or {})}", indent="  "))
    print(wrap_text(f"project_counts: {short_json(source_distribution.get('project_counts') or {})}", indent="  "))
    print(wrap_text(f"instance_counts: {short_json(source_distribution.get('instance_counts') or {})}", indent="  "))
    print_divider("-")
    print(f"representative examples (showing up to {EXAMPLE_LIMIT})")
    if not examples:
        print("  - none")
        return
    for offset, example in enumerate(examples[:EXAMPLE_LIMIT], start=1):
        print(f"[example {offset}] unit_id={example.get('unit_id')}")
        print(
            wrap_text(
                f"context: {example.get('source_instance_id')} | {example.get('focus_class_name')}::{example.get('focus_method_signature')}",
                indent="  ",
            )
        )
        print(wrap_text(f"applicability: {example.get('applicability_summary') or '-'}", indent="  "))
        print(wrap_text(f"mechanism: {example.get('bug_mechanism_summary') or '-'}", indent="  "))
        print(wrap_text(f"intent: {example.get('injection_intent_summary') or '-'}", indent="  "))
        print(wrap_text(f"raw_before: {example.get('raw_before') or '-'}", indent="  "))
        print(wrap_text(f"raw_after: {example.get('raw_after') or '-'}", indent="  "))
        print("-" * WRAP_WIDTH)


def prompt_decision() -> str:
    while True:
        value = input("decision [p=pass, r=reject, q=quit]: ").strip().lower()
        if value in {"p", "r", "q"}:
            return value
        print("invalid input; use p, r, or q")


def prompt_note(label: str) -> str:
    while True:
        value = input(f"{label} note: ").strip()
        if value:
            return value
        print("note cannot be empty")


def build_result_record(candidate: SkillCandidate, decision: str, note: str) -> dict[str, Any]:
    skill = candidate.skill
    review = skill.get("eligibility_review") or {}
    source_distribution = skill.get("source_distribution") or {}
    return {
        "reviewed_at": utc_now_iso(),
        "skill_id": candidate.skill_id,
        "schema_version": "bugforge.skill_library.v2.manual_skill_review.v1",
        "skill_name": candidate.skill_name,
        "skill_path": str(candidate.skill_path),
        "manual_decision": decision,
        "manual_note": note,
        "review_priority": candidate.review_priority,
        "review_score": candidate.review_score,
        "reason_codes": candidate.reason_codes,
        "reason_notes": candidate.reason_notes,
        "ai_skill_decision": review.get("decision"),
        "ai_confidence": review.get("confidence"),
        "ai_behavioral_signal": review.get("behavioral_signal"),
        "ai_injectability": review.get("injectability"),
        "ai_generalizability": review.get("generalizability"),
        "group_size": skill.get("group_size"),
        "group_cohesion_score": skill.get("group_cohesion_score"),
        "dataset_span": count_keys(source_distribution.get("dataset_counts")),
        "project_span": count_keys(source_distribution.get("project_counts")),
        "instance_span": count_keys(source_distribution.get("instance_counts")),
        "source_distribution": source_distribution,
    }


def build_row_index(rows: list[dict[str, Any]], key: str) -> dict[str, dict[str, Any]]:
    index: dict[str, dict[str, Any]] = {}
    for row in rows:
        row_key = str(row.get(key) or "")
        if row_key:
            index[row_key] = row
    return index


def build_skill_index_record(skill_record: dict[str, Any]) -> dict[str, Any]:
    skill_id = str(skill_record.get("skill_id") or "")
    return {
        "skill_id": skill_id,
        "schema_version": SKILL_INDEX_SCHEMA_VERSION,
        "status": skill_record.get("status"),
        "skill_name": skill_record.get("skill_name"),
        "source_group_id": skill_record.get("source_group_id"),
        "group_size": skill_record.get("group_size"),
        "focus_keywords": list(skill_record.get("focus_keywords") or []),
        "path": f"skills/items/{skill_id.replace('skill:', 'skill_')}/skill.json",
    }


def build_retrieval_text(skill_record: dict[str, Any]) -> str:
    existing = str(skill_record.get("retrieval_text") or "").strip()
    if existing:
        return existing

    sections = [
        str(skill_record.get("skill_name") or "").strip(),
        " ".join(str(item).strip() for item in (skill_record.get("focus_keywords") or []) if str(item).strip()),
        str(skill_record.get("applicability_summary") or "").strip(),
        str(skill_record.get("bug_mechanism_summary") or "").strip(),
        str(skill_record.get("injection_intent_summary") or "").strip(),
    ]
    unsafe_contexts = [str(item).strip() for item in (skill_record.get("unsafe_contexts") or []) if str(item).strip()]
    if unsafe_contexts:
        sections.append("; ".join(unsafe_contexts))
    sections.append(str(skill_record.get("expected_failure_signal") or "").strip())
    return "\n".join(section for section in sections if section)


def build_online_skill_recall_record(skill_record: dict[str, Any]) -> dict[str, Any]:
    index_record = build_skill_index_record(skill_record)
    return {
        **index_record,
        "schema_version": ONLINE_SKILL_RECALL_INDEX_SCHEMA_VERSION,
        "applicability_summary": skill_record.get("applicability_summary"),
        "bug_mechanism_summary": skill_record.get("bug_mechanism_summary"),
        "injection_intent_summary": skill_record.get("injection_intent_summary"),
        "expected_failure_signal": skill_record.get("expected_failure_signal"),
        "retrieval_text": build_retrieval_text(skill_record),
    }


def ensure_output_root_is_safe(path: Path) -> Path:
    resolved = path.resolve()
    offline_root = (CODE_ROOT / "offline_data").resolve()
    if resolved != offline_root and offline_root not in resolved.parents:
        raise ValueError(
            f"final library output must stay under {offline_root}, got {resolved}"
        )
    return resolved


def reset_output_root(path: Path, *, overwrite: bool) -> Path:
    resolved = ensure_output_root_is_safe(path)
    if resolved.exists():
        if not overwrite:
            raise FileExistsError(
                f"final library output already exists: {resolved}. "
                "Pass --overwrite-final-root to replace it."
            )
        if resolved.is_dir():
            shutil.rmtree(resolved)
        else:
            resolved.unlink()
    resolved.mkdir(parents=True, exist_ok=True)
    return resolved


def copy_skill_item(source_root: Path, skill_id: str, destination_root: Path) -> None:
    source_dir = source_root / skill_id.replace("skill:", "skill_")
    if not source_dir.is_dir():
        raise FileNotFoundError(f"missing skill item directory for {skill_id}: {source_dir}")
    destination_dir = destination_root / skill_id.replace("skill:", "skill_")
    shutil.copytree(source_dir, destination_dir, dirs_exist_ok=True)


def build_review_candidate_id_set(skill_root: Path) -> set[str]:
    return {
        candidate.skill_id
        for candidate in build_candidates(
            skill_root,
            reviewed_map={},
            include_reviewed=True,
            include_all=False,
            only_skill_id=None,
        )
    }


def build_final_skill_decision_rows(
    *,
    skill_records: list[dict[str, Any]],
    review_candidate_ids: set[str],
    final_review_rows: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for skill_record in skill_records:
        skill_id = str(skill_record.get("skill_id") or "")
        review_row = final_review_rows.get(skill_id)
        manual_decision = str((review_row or {}).get("manual_decision") or "")
        if manual_decision == "reject":
            final_library_decision = "drop"
            decision_source = "manual_reject"
        elif manual_decision == "pass":
            final_library_decision = "keep"
            decision_source = "manual_pass"
        else:
            final_library_decision = "keep"
            decision_source = "auto_keep_non_candidate"

        rows.append(
            {
                "skill_id": skill_id,
                "skill_name": skill_record.get("skill_name"),
                "source_group_id": skill_record.get("source_group_id"),
                "review_candidate": skill_id in review_candidate_ids,
                "manual_decision": manual_decision or None,
                "manual_note": (review_row or {}).get("manual_note"),
                "final_library_decision": final_library_decision,
                "decision_source": decision_source,
                "skill_path": f"skills/items/{skill_id.replace('skill:', 'skill_')}/skill.json",
            }
        )
    return rows


def build_final_skill_library(
    *,
    skill_root: Path,
    review_results_path: Path,
    groups_path: Path,
    skill_registry_path: Path,
    final_root: Path,
    overwrite_final_root: bool,
) -> dict[str, Any]:
    manual_review_rows = load_jsonl(review_results_path)
    reviewed_map = load_reviewed_skill_ids(review_results_path)
    final_review_rows = {
        skill_id: row for skill_id, row in reviewed_map.items() if is_final_decision(row)
    }

    skill_records = load_jsonl(skill_registry_path)
    if not skill_records:
        raise ValueError(f"no skill records found in registry: {skill_registry_path}")
    skill_record_index = build_row_index(skill_records, "skill_id")

    unknown_review_skill_ids = sorted(
        skill_id for skill_id in final_review_rows if skill_id not in skill_record_index
    )
    if unknown_review_skill_ids:
        raise ValueError(
            "manual review results reference unknown skill ids: "
            f"{unknown_review_skill_ids[:10]}"
        )

    review_candidate_ids = build_review_candidate_id_set(skill_root)
    missing_candidate_reviews = sorted(
        skill_id for skill_id in review_candidate_ids if skill_id not in final_review_rows
    )
    if missing_candidate_reviews:
        raise ValueError(
            "cannot build final skill library because some review candidates have no final decision: "
            f"{missing_candidate_reviews[:10]} (missing {len(missing_candidate_reviews)} total)"
        )

    manual_reject_ids = {
        skill_id
        for skill_id, row in final_review_rows.items()
        if str(row.get("manual_decision") or "") == "reject"
    }
    manual_pass_ids = {
        skill_id
        for skill_id, row in final_review_rows.items()
        if str(row.get("manual_decision") or "") == "pass"
    }

    final_skill_records = [
        row for row in skill_records if str(row.get("skill_id") or "") not in manual_reject_ids
    ]
    final_skill_ids = {
        str(row.get("skill_id") or "")
        for row in final_skill_records
        if str(row.get("skill_id") or "")
    }

    group_records = load_jsonl(groups_path)
    final_group_ids = {
        str(row.get("source_group_id") or "")
        for row in final_skill_records
        if str(row.get("source_group_id") or "")
    }
    final_group_records = [
        row for row in group_records if str(row.get("group_id") or "") in final_group_ids
    ]
    if len(final_group_records) != len(final_group_ids):
        missing_group_ids = sorted(
            group_id
            for group_id in final_group_ids
            if group_id
            and group_id not in {str(row.get("group_id") or "") for row in final_group_records}
        )
        raise ValueError(f"missing source groups for final library: {missing_group_ids[:10]}")

    output_root = reset_output_root(final_root, overwrite=overwrite_final_root)
    final_items_root = output_root / "skills" / "items"
    final_items_root.mkdir(parents=True, exist_ok=True)

    for skill_record in final_skill_records:
        copy_skill_item(skill_root, str(skill_record.get("skill_id") or ""), final_items_root)

    final_skill_index_rows = [build_skill_index_record(row) for row in final_skill_records]
    final_online_index_rows = [build_online_skill_recall_record(row) for row in final_skill_records]
    final_decision_rows = build_final_skill_decision_rows(
        skill_records=skill_records,
        review_candidate_ids=review_candidate_ids,
        final_review_rows=final_review_rows,
    )
    auto_keep_non_candidate_count = sum(
        1
        for row in final_decision_rows
        if str(row.get("decision_source") or "") == "auto_keep_non_candidate"
    )
    dropped_skill_count = sum(
        1
        for row in final_decision_rows
        if str(row.get("final_library_decision") or "") == "drop"
    )

    write_jsonl(output_root / "groups" / "evidence_groups.jsonl", final_group_records)
    write_jsonl(output_root / "skills" / "skill_registry.jsonl", final_skill_records)
    write_jsonl(output_root / "skills" / "index" / "skill_index.jsonl", final_skill_index_rows)
    write_jsonl(
        output_root / "skills" / "index" / "online_skill_recall_index.jsonl",
        final_online_index_rows,
    )
    write_jsonl(
        output_root / "reports" / FINAL_DECISIONS_REPORT_NAME,
        final_decision_rows,
    )

    manifest = {
        "generated_at": utc_now_iso(),
        "source_review_results_path": str(review_results_path),
        "source_skill_root": str(skill_root),
        "source_skill_registry_path": str(skill_registry_path),
        "source_groups_path": str(groups_path),
        "review_result_row_count": len(manual_review_rows),
        "final_reviewed_skill_count": len(final_review_rows),
        "review_candidate_count": len(review_candidate_ids),
        "manual_pass_count": len(manual_pass_ids),
        "manual_reject_count": len(manual_reject_ids),
        "auto_keep_non_candidate_count": auto_keep_non_candidate_count,
        "dropped_skill_count": dropped_skill_count,
        "final_skill_count": len(final_skill_records),
        "final_group_count": len(final_group_records),
        "final_root": str(output_root),
        "decision_report_path": str(output_root / "reports" / FINAL_DECISIONS_REPORT_NAME),
    }
    write_json(output_root / "reports" / FINAL_MANIFEST_NAME, manifest)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Interactive manual review for synthesized skills."
    )
    parser.add_argument("--skill-root", type=Path, default=DEFAULT_SKILL_ROOT)
    parser.add_argument("--output-path", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--groups-path", type=Path, default=DEFAULT_GROUPS_PATH)
    parser.add_argument("--skill-registry-path", type=Path, default=DEFAULT_SKILL_REGISTRY_PATH)
    parser.add_argument("--skill-id", default="", help="Review only one skill_id.")
    parser.add_argument("--limit", type=int, default=0, help="Maximum number of skills to inspect in this run.")
    parser.add_argument("--preview", action="store_true", help="Display candidates without prompting or writing results.")
    parser.add_argument(
        "--build-final-library",
        action="store_true",
        help=(
            "Build a final skill library from the current skill registry by dropping "
            "manual rejects and keeping manual passes plus non-candidate skills."
        ),
    )
    parser.add_argument(
        "--final-root",
        type=Path,
        default=DEFAULT_FINAL_LIBRARY_ROOT,
        help="Output root for the final skill library built from review results.",
    )
    parser.add_argument(
        "--overwrite-final-root",
        action="store_true",
        help="Allow replacing an existing final skill library output root.",
    )
    parser.add_argument(
        "--include-all",
        action="store_true",
        help="Review all skills, not only heuristic candidates.",
    )
    parser.add_argument(
        "--include-reviewed",
        action="store_true",
        help="Include skills that already have a final manual decision in the output file.",
    )
    args = parser.parse_args()

    if args.build_final_library:
        manifest = build_final_skill_library(
            skill_root=args.skill_root,
            review_results_path=args.output_path,
            groups_path=args.groups_path,
            skill_registry_path=args.skill_registry_path,
            final_root=args.final_root,
            overwrite_final_root=args.overwrite_final_root,
        )
        print(json.dumps(manifest, ensure_ascii=False, indent=2))
        return

    reviewed_map = load_reviewed_skill_ids(args.output_path)
    candidates = build_candidates(
        args.skill_root,
        reviewed_map=reviewed_map,
        include_reviewed=args.include_reviewed,
        include_all=args.include_all,
        only_skill_id=args.skill_id or None,
    )
    if args.limit > 0:
        candidates = candidates[: args.limit]

    if not candidates:
        print("no skill candidates to review")
        return

    decision_counts: Counter[str] = Counter(
        str(row.get("manual_decision") or "")
        for row in reviewed_map.values()
        if is_final_decision(row)
    )
    reviewed_count = sum(decision_counts.values())

    for index, candidate in enumerate(candidates, start=1):
        display_candidate(
            candidate,
            reviewed_count=reviewed_count,
            decision_counts=decision_counts,
            index=index,
            total=len(candidates),
        )

        if args.preview:
            continue

        action = prompt_decision()
        if action == "q":
            print("review session stopped")
            return

        if action == "p":
            manual_decision = "pass"
            note = prompt_note("pass")
        else:
            manual_decision = "reject"
            note = prompt_note("reject")

        record = build_result_record(candidate, manual_decision, note)
        append_jsonl(args.output_path, record)
        reviewed_count += 1
        decision_counts.update([manual_decision])
        print(f"recorded {manual_decision} for {candidate.skill_id}")

    if args.preview:
        print("preview complete; no results were written")
    else:
        print("review session complete")
        print(args.output_path)


if __name__ == "__main__":
    main()

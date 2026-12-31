from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
SKILL_ITEMS_DIR = ROOT / "offline_data" / "skill_library_v2" / "skills" / "items"
OUTPUT_DIR = ROOT / "offline_data" / "skill_library_v2" / "review"
OUTPUT_PATH = OUTPUT_DIR / "skill_manual_review_candidates.jsonl"
MANIFEST_PATH = OUTPUT_DIR / "skill_manual_review_candidates_manifest.json"


AMBIGUOUS_DIRECTION_PATTERNS = [
    re.compile(r"\beither\b", re.IGNORECASE),
    re.compile(r"\bbroaden\b.*\bnarrow\b", re.IGNORECASE),
    re.compile(r"\bnarrow\b.*\bbroaden\b", re.IGNORECASE),
    re.compile(r"\bpublic\b.*\bprivate\b", re.IGNORECASE),
    re.compile(r"\bprivate\b.*\bpublic\b", re.IGNORECASE),
    re.compile(r"\btoo public\b", re.IGNORECASE),
    re.compile(r"\btoo restrictive\b", re.IGNORECASE),
]


def load_skill(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def count_keys(mapping: Any) -> int:
    if isinstance(mapping, dict):
        return len(mapping)
    return 0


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
        notes.append(
            "singleton evidence and eligibility_review.generalizability is not high"
        )
        score += 3

    if group_size >= 2 and instance_span == 1:
        reasons.append("multi_evidence_but_single_instance_only")
        notes.append(
            f"group_size={group_size}, instance_span={instance_span}, project_span={project_span}"
        )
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
        notes.append(
            "skill text suggests opposite mutation directions or a family-level abstraction"
        )
        score += 4

    if has_missing_example_side(representative_examples):
        reasons.append("representative_example_missing_raw_side")
        notes.append("at least one representative example is missing raw_before or raw_after")
        score += 2

    # Keep a light signal for very narrow skills even if they avoid the stronger rules.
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


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    candidate_records: list[dict[str, Any]] = []

    for skill_dir in sorted(SKILL_ITEMS_DIR.iterdir()):
        skill_path = skill_dir / "skill.json"
        if not skill_path.exists():
            continue
        skill = load_skill(skill_path)
        reasons, notes, score = collect_reasons(skill)
        if not reasons:
            continue

        review = skill.get("eligibility_review") or {}
        source_distribution = skill.get("source_distribution") or {}
        record = {
            "skill_id": skill.get("skill_id"),
            "skill_name": skill.get("skill_name"),
            "status": skill.get("status"),
            "skill_path": str(skill_path),
            "review_priority": priority_from_score(score),
            "review_score": score,
            "reason_codes": reasons,
            "reason_notes": notes,
            "group_size": skill.get("group_size"),
            "group_cohesion_score": skill.get("group_cohesion_score"),
            "confidence": review.get("confidence"),
            "behavioral_signal": review.get("behavioral_signal"),
            "injectability": review.get("injectability"),
            "generalizability": review.get("generalizability"),
            "dataset_span": count_keys(source_distribution.get("dataset_counts")),
            "project_span": count_keys(source_distribution.get("project_counts")),
            "instance_span": count_keys(source_distribution.get("instance_counts")),
            "source_distribution": source_distribution,
        }
        candidate_records.append(record)

    candidate_records.sort(
        key=lambda item: (
            {"high": 0, "medium": 1, "low": 2}[item["review_priority"]],
            -int(item["review_score"]),
            str(item["skill_id"]),
        )
    )

    with OUTPUT_PATH.open("w", encoding="utf-8", newline="\n") as handle:
        for record in candidate_records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    manifest = {
        "skill_item_root": str(SKILL_ITEMS_DIR),
        "output_path": str(OUTPUT_PATH),
        "candidate_count": len(candidate_records),
        "priority_counts": {
            "high": sum(1 for record in candidate_records if record["review_priority"] == "high"),
            "medium": sum(
                1 for record in candidate_records if record["review_priority"] == "medium"
            ),
            "low": sum(1 for record in candidate_records if record["review_priority"] == "low"),
        },
        "reason_counts": {},
    }

    for record in candidate_records:
        for reason in record["reason_codes"]:
            manifest["reason_counts"][reason] = manifest["reason_counts"].get(reason, 0) + 1

    MANIFEST_PATH.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print(f"wrote {len(candidate_records)} manual-review candidates")
    print(OUTPUT_PATH)
    print(MANIFEST_PATH)


if __name__ == "__main__":
    main()

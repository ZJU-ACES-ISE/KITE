from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

from .types import CandidateSkill, Hypothesis, compact_ws, unique_list
from .knowledge_paths import MECHANISMS

STOPWORDS = {
    "the",
    "and",
    "for",
    "with",
    "into",
    "from",
    "that",
    "this",
    "then",
    "than",
    "when",
    "where",
    "while",
    "should",
    "would",
    "could",
    "uses",
    "using",
    "method",
    "class",
    "code",
    "target",
    "tests",
    "test",
    "context",
    "local",
    "fixed",
    "only",
}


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


def _camel_to_words(text: str) -> str:
    return re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", text)


def _tokenize(text: str) -> list[str]:
    normalized = _camel_to_words(text.replace("_", " ").replace("-", " "))
    tokens = re.findall(r"[A-Za-z0-9]+", normalized.lower())
    return [
        token
        for token in tokens
        if len(token) >= 3 and token not in STOPWORDS
    ]


def _token_set(text: str | list[str] | None) -> set[str]:
    if isinstance(text, list):
        values = []
        for item in text:
            values.extend(_tokenize(str(item or "")))
        return set(values)
    return set(_tokenize(str(text or "")))


def _weighted_overlap(query_tokens: set[str], doc_tokens: set[str]) -> float:
    if not query_tokens or not doc_tokens:
        return 0.0
    overlap = len(query_tokens & doc_tokens)
    if overlap <= 0:
        return 0.0
    return overlap / math.sqrt(len(query_tokens) * len(doc_tokens))


def _online_index_record_from_skill(skill: dict[str, Any]) -> dict[str, Any]:
    return {
        "skill_id": str(skill.get("skill_id") or ""),
        "schema_version": "bugforge.skill_library.v2.online_skill_recall_index.v1",
        "status": str(skill.get("status") or ""),
        "skill_name": str(skill.get("skill_name") or ""),
        "source_group_id": str(skill.get("source_group_id") or ""),
        "group_size": int(skill.get("group_size") or 0),
        "focus_keywords": unique_list(skill.get("focus_keywords") or []),
        "applicability_summary": str(skill.get("applicability_summary") or ""),
        "bug_mechanism_summary": str(skill.get("bug_mechanism_summary") or ""),
        "injection_intent_summary": str(skill.get("injection_intent_summary") or ""),
        "expected_failure_signal": str(skill.get("expected_failure_signal") or ""),
        "retrieval_text": str(skill.get("retrieval_text") or ""),
        "path": str(skill.get("path") or ""),
    }


class SkillStore:
    def __init__(
        self,
        *,
        online_index_path: str | Path | None = None,
        skill_registry_path: str | Path | None = None,
    ) -> None:
        self.online_index_path = Path(online_index_path) if online_index_path else None
        self.skill_registry_path = Path(skill_registry_path) if skill_registry_path else MECHANISMS
        self.records = self._load_records()

    def _load_records(self) -> list[dict[str, Any]]:
        if self.online_index_path and self.online_index_path.exists():
            records = _read_jsonl(self.online_index_path)
            if records:
                return records
        if not self.skill_registry_path.exists():
            raise FileNotFoundError(
                f"Skill registry not found: {self.skill_registry_path}"
            )
        return [_online_index_record_from_skill(skill) for skill in _read_jsonl(self.skill_registry_path)]

    def _score_record(self, hypothesis: Hypothesis, record: dict[str, Any]) -> tuple[float, dict[str, Any]]:
        query_mechanism = _token_set(hypothesis.bug_mechanism_summary)
        query_intent = _token_set(hypothesis.injection_intent_summary)
        query_family = _token_set(hypothesis.family_tags)
        query_summary = _token_set(hypothesis.summary)

        mechanism_tokens = _token_set(record.get("bug_mechanism_summary"))
        intent_tokens = _token_set(record.get("injection_intent_summary"))
        keyword_tokens = _token_set(record.get("focus_keywords"))
        applicability_tokens = _token_set(record.get("applicability_summary"))
        failure_tokens = _token_set(record.get("expected_failure_signal"))
        retrieval_tokens = _token_set(record.get("retrieval_text"))

        mechanism_score = _weighted_overlap(query_mechanism or query_summary, mechanism_tokens or retrieval_tokens)
        intent_score = _weighted_overlap(query_intent or query_summary, intent_tokens or retrieval_tokens)
        keyword_score = _weighted_overlap(query_summary | query_family, keyword_tokens)
        applicability_score = _weighted_overlap(query_summary | query_mechanism, applicability_tokens)
        failure_score = _weighted_overlap(query_intent | query_family, failure_tokens)
        retrieval_score = _weighted_overlap(query_summary | query_mechanism | query_intent, retrieval_tokens)

        total_score = (
            mechanism_score * 0.36
            + intent_score * 0.24
            + keyword_score * 0.14
            + applicability_score * 0.1
            + failure_score * 0.06
            + retrieval_score * 0.1
        )
        breakdown = {
            "mechanism_score": round(mechanism_score, 4),
            "intent_score": round(intent_score, 4),
            "keyword_score": round(keyword_score, 4),
            "applicability_score": round(applicability_score, 4),
            "failure_score": round(failure_score, 4),
            "retrieval_score": round(retrieval_score, 4),
        }
        return round(total_score, 4), breakdown

    def coarse_recall(
        self,
        hypothesis: Hypothesis,
        *,
        top_k: int = 5,
    ) -> list[CandidateSkill]:
        ranked: list[CandidateSkill] = []
        for record in self.records:
            score, breakdown = self._score_record(hypothesis, record)
            if score <= 0:
                continue
            ranked.append(
                CandidateSkill(
                    skill_id=str(record.get("skill_id") or ""),
                    skill_name=str(record.get("skill_name") or ""),
                    score=score,
                    score_breakdown=breakdown,
                    hypothesis_id=hypothesis.hypothesis_id,
                    status=str(record.get("status") or ""),
                    source_group_id=str(record.get("source_group_id") or ""),
                    group_size=int(record.get("group_size") or 0),
                    focus_keywords=unique_list(record.get("focus_keywords") or []),
                    applicability_summary=compact_ws(str(record.get("applicability_summary") or "")),
                    bug_mechanism_summary=compact_ws(str(record.get("bug_mechanism_summary") or "")),
                    injection_intent_summary=compact_ws(str(record.get("injection_intent_summary") or "")),
                    expected_failure_signal=compact_ws(str(record.get("expected_failure_signal") or "")),
                    path=str(record.get("path") or ""),
                )
            )
        ranked.sort(
            key=lambda item: (
                -float(item.score),
                -int(item.group_size or 0),
                item.skill_id,
            )
        )
        return ranked[: max(int(top_k), 0)]

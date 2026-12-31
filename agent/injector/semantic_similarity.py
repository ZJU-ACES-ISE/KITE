from __future__ import annotations

import math
import re
from collections import Counter
from pathlib import Path
from typing import Any

from skill_library_v2.embedding_client import EmbeddingClient

from .structural_types import TargetSemanticProfile
from .types import compact_ws


IDENTIFIER_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+")
CAMEL_PART_RE = re.compile(r"[A-Z]+(?=[A-Z][a-z]|\b)|[A-Z]?[a-z]+|\d+")
TOKEN_STOPWORDS = {
    "the",
    "and",
    "or",
    "a",
    "an",
    "to",
    "of",
    "for",
    "in",
    "on",
    "with",
    "by",
    "that",
    "this",
    "then",
    "into",
    "from",
    "local",
    "method",
    "code",
    "logic",
    "behavior",
    "branch",
    "state",
}
_VECTOR_CACHE: dict[tuple[str, str], list[float]] = {}


def _weighted_jaccard(left_items: list[str], right_items: list[str]) -> float:
    if not left_items or not right_items:
        return 0.0
    left_counts: Counter[str] = Counter(left_items)
    right_counts: Counter[str] = Counter(right_items)
    universe = set(left_counts) | set(right_counts)
    numerator = 0
    denominator = 0
    for item in universe:
        numerator += min(left_counts.get(item, 0), right_counts.get(item, 0))
        denominator += max(left_counts.get(item, 0), right_counts.get(item, 0))
    if denominator <= 0:
        return 0.0
    return float(numerator) / float(denominator)


def _text_tokens(text: str) -> list[str]:
    tokens: list[str] = []
    for raw_token in IDENTIFIER_RE.findall(str(text or "")):
        raw_lower = raw_token.lower()
        if raw_lower and raw_lower not in TOKEN_STOPWORDS:
            tokens.append(raw_lower)
        for piece in CAMEL_PART_RE.findall(raw_token):
            piece_lower = piece.lower()
            if piece_lower and piece_lower not in TOKEN_STOPWORDS:
                tokens.append(piece_lower)
    return tokens


def _safe_dot(left: list[float], right: list[float]) -> float:
    if not left or not right or len(left) != len(right):
        return 0.0
    return sum(float(a) * float(b) for a, b in zip(left, right))


class SemanticSimilarityScorer:
    def __init__(
        self,
        *,
        config_path: str | Path | None = None,
        use_embeddings: bool = True,
        require_embeddings: bool = False,
    ) -> None:
        if require_embeddings and not use_embeddings:
            raise ValueError("Required embeddings cannot be disabled")
        self.config_path = str(Path(config_path).resolve()) if config_path else ""
        self._embedding_required = bool(require_embeddings)
        self._embedding_client: EmbeddingClient | None = None
        self._embedding_enabled: bool | None = None if use_embeddings else False
        self._embedding_error: str = ""
        self._embedding_meta: dict[str, Any] = {}

    @property
    def embedding_enabled(self) -> bool:
        return bool(self._embedding_enabled)

    @property
    def embedding_error(self) -> str:
        return self._embedding_error

    @property
    def embedding_meta(self) -> dict[str, Any]:
        return dict(self._embedding_meta)

    def _handle_embedding_error(self, exc: Exception) -> None:
        self._embedding_enabled = False
        self._embedding_error = str(exc)
        if self._embedding_required:
            raise RuntimeError(f"required_embedding_failed: {exc}") from exc

    def _ensure_client(self) -> EmbeddingClient | None:
        if self._embedding_enabled is False:
            if self._embedding_required:
                raise RuntimeError(f"required_embedding_failed: {self._embedding_error}")
            return None
        if self._embedding_client is not None:
            return self._embedding_client
        try:
            self._embedding_client = EmbeddingClient(self.config_path or None)
            self._embedding_enabled = True
        except Exception as exc:
            self._embedding_client = None
            self._handle_embedding_error(exc)
        return self._embedding_client

    def prepare_texts(self, texts: list[str]) -> None:
        """Populate the vector cache in batches before scoring many skill cards."""
        self._embed_missing(texts)

    def _embed_missing(self, texts: list[str]) -> None:
        client = self._ensure_client()
        if client is None:
            return
        normalized_texts = list(dict.fromkeys(compact_ws(text) for text in texts if compact_ws(text)))
        cache_key_prefix = self.config_path or "__default__"
        missing = [
            text
            for text in normalized_texts
            if (cache_key_prefix, text) not in _VECTOR_CACHE
        ]
        if not missing:
            return
        try:
            vectors, meta = client.embed_texts(missing)
            if len(vectors) != len(missing):
                raise ValueError("Embedding response count does not match the requested texts")
            dimensions = len(vectors[0]) if vectors else 0
            for vector in vectors:
                if not dimensions or len(vector) != dimensions:
                    raise ValueError("Embedding vectors have invalid or inconsistent dimensions")
                if not all(math.isfinite(float(value)) for value in vector):
                    raise ValueError("Embedding vectors contain non-finite values")
                if not any(float(value) != 0.0 for value in vector):
                    raise ValueError("Embedding vectors must not be zero vectors")
            self._embedding_enabled = True
            self._embedding_meta = dict(meta or {})
            self._embedding_meta["required"] = self._embedding_required
            for text, vector in zip(missing, vectors):
                _VECTOR_CACHE[(cache_key_prefix, text)] = list(vector)
        except Exception as exc:
            self._handle_embedding_error(exc)

    def _embedding_similarity(self, left_text: str, right_text: str) -> float | None:
        left = compact_ws(left_text)
        right = compact_ws(right_text)
        if not left or not right:
            return None
        self._embed_missing([left, right])
        if self._embedding_enabled is False:
            return None
        cache_key_prefix = self.config_path or "__default__"
        left_vector = _VECTOR_CACHE.get((cache_key_prefix, left))
        right_vector = _VECTOR_CACHE.get((cache_key_prefix, right))
        if left_vector is None or right_vector is None:
            if self._embedding_required:
                raise RuntimeError("required_embedding_failed: vector missing from cache")
            return None
        if self._embedding_required and len(left_vector) != len(right_vector):
            raise RuntimeError("required_embedding_failed: incompatible cached vector dimensions")
        return max(0.0, min(1.0, _safe_dot(left_vector, right_vector)))

    def text_similarity(self, left_text: str, right_text: str) -> dict[str, float]:
        left = compact_ws(left_text)
        right = compact_ws(right_text)
        if not left or not right:
            return {"lexical": 0.0, "embedding": 0.0, "combined": 0.0}
        lexical_score = _weighted_jaccard(_text_tokens(left), _text_tokens(right))
        embedding_score = self._embedding_similarity(left, right)
        if embedding_score is None:
            if self._embedding_required:
                raise RuntimeError("required_embedding_failed: lexical fallback is forbidden")
            combined = lexical_score
            embedding_value = -1.0
        else:
            combined = lexical_score * 0.85 + embedding_score * 0.15
            embedding_value = embedding_score
        return {
            "lexical": round(lexical_score, 4),
            "embedding": round(embedding_value, 4),
            "combined": round(combined, 4),
        }

    def target_profile_text(self, target_profile: TargetSemanticProfile) -> str:
        return compact_ws(
            " ".join(
                [
                    target_profile.applicability_summary,
                    target_profile.bug_mechanism_summary,
                    target_profile.injection_intent_summary,
                ]
            )
        )

    def triplet_similarity(
        self,
        target_profile: TargetSemanticProfile,
        *,
        applicability_summary: str,
        bug_mechanism_summary: str,
        injection_intent_summary: str,
        focus_keywords: list[str] | None = None,
        retrieval_text: str = "",
    ) -> dict[str, Any]:
        applicability = self.text_similarity(
            target_profile.applicability_summary,
            applicability_summary,
        )
        mechanism = self.text_similarity(
            target_profile.bug_mechanism_summary,
            bug_mechanism_summary,
        )
        intent = self.text_similarity(
            target_profile.injection_intent_summary,
            injection_intent_summary,
        )
        core_score = (
            0.30 * float(applicability["combined"])
            + 0.40 * float(mechanism["combined"])
            + 0.30 * float(intent["combined"])
        )
        keyword_score = 0.0
        retrieval_score = 0.0
        if focus_keywords:
            keyword_score = float(
                self.text_similarity(
                    self.target_profile_text(target_profile),
                    " ".join(str(item) for item in focus_keywords),
                )["combined"]
            )
        if compact_ws(retrieval_text):
            retrieval_score = float(
                self.text_similarity(
                    self.target_profile_text(target_profile),
                    retrieval_text,
                )["combined"]
            )
        overall = min(
            1.0,
            core_score + 0.12 * keyword_score + 0.06 * retrieval_score,
        )
        return {
            "applicability": applicability,
            "mechanism": mechanism,
            "intent": intent,
            "keyword_score": round(keyword_score, 4),
            "retrieval_text_score": round(retrieval_score, 4),
            "core_score": round(core_score, 4),
            "overall": round(overall, 4),
            "embedding_enabled": bool(self._embedding_enabled),
            "embedding_error": self._embedding_error,
        }

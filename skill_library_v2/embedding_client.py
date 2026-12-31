from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

from openai import OpenAI

CODE_ROOT = Path(__file__).resolve().parent.parent
if str(CODE_ROOT) not in sys.path:
    sys.path.append(str(CODE_ROOT))

from agent.common import load_agent_config, resolve_openai_api_key
if __package__:
    from .common import add_token_usage, empty_token_usage, normalize_token_usage
else:
    from common import add_token_usage, empty_token_usage, normalize_token_usage


class EmbeddingClient:
    _hf_model_cache: dict[tuple[str, str, bool], Any] = {}

    def __init__(self, config_path: str | None = None) -> None:
        self.config = load_agent_config(config_path)
        self.openai_config = dict(self.config.get("openai") or {})
        self.embedding_config = self._resolve_embedding_config()
        self.provider = str(self.embedding_config.get("provider") or "huggingface_local")

    def _resolve_embedding_config(self) -> dict[str, Any]:
        openai_config = dict(self.openai_config)
        embedding_config = dict(self.config.get("embedding") or {})

        provider = str(embedding_config.get("provider") or "huggingface_local").strip().lower()
        embedding_config["provider"] = provider

        if provider == "huggingface_local":
            if "model" not in embedding_config:
                embedding_config["model"] = "BAAI/bge-base-en-v1.5"
            if "batch_size" not in embedding_config:
                embedding_config["batch_size"] = 32
            if "device" not in embedding_config:
                embedding_config["device"] = "cpu"
            if "normalize" not in embedding_config:
                embedding_config["normalize"] = True
            if "trust_remote_code" not in embedding_config:
                embedding_config["trust_remote_code"] = False
            if "local_files_only" not in embedding_config:
                embedding_config["local_files_only"] = True
            return embedding_config

        if "api_key" not in embedding_config:
            embedding_config["api_key"] = openai_config.get("api_key")
        if "api_key_env" not in embedding_config:
            embedding_config["api_key_env"] = openai_config.get("api_key_env")
        if not embedding_config.get("base_url"):
            embedding_config["base_url"] = openai_config.get("base_url")
        if "model" not in embedding_config:
            embedding_config["model"] = "text-embedding-3-small"
        if "batch_size" not in embedding_config:
            embedding_config["batch_size"] = 64
        if "dimensions" not in embedding_config:
            embedding_config["dimensions"] = None
        return embedding_config

    def _openai_client(self) -> tuple[OpenAI, dict[str, Any], str | None]:
        api_key, api_key_source = resolve_openai_api_key(self.embedding_config)
        if not api_key:
            api_key, api_key_source = resolve_openai_api_key(self.openai_config)
        if not api_key:
            raise RuntimeError(
                "Missing embedding API key. Configure agent/config.json embedding.api_key or embedding.api_key_env."
            )
        client = OpenAI(
            api_key=api_key,
            base_url=self.embedding_config.get("base_url") or None,
            timeout=float(self.config.get("timeout_seconds") or 60),
        )
        return client, self.embedding_config, api_key_source

    def _hf_model(self) -> Any:
        model_name = str(self.embedding_config.get("model") or "BAAI/bge-base-en-v1.5")
        device = str(self.embedding_config.get("device") or "cpu")
        trust_remote_code = bool(self.embedding_config.get("trust_remote_code", False))
        local_files_only = bool(self.embedding_config.get("local_files_only", True))
        cache_key = (model_name, device, trust_remote_code, local_files_only)
        cached = self._hf_model_cache.get(cache_key)
        if cached is not None:
            return cached
        try:
            from sentence_transformers import SentenceTransformer
        except Exception as exc:
            raise RuntimeError(
                "Missing sentence-transformers dependency for local Hugging Face embeddings. "
                "Install sentence-transformers first."
            ) from exc
        model = SentenceTransformer(
            model_name,
            device=device,
            trust_remote_code=trust_remote_code,
            local_files_only=local_files_only,
        )
        self._hf_model_cache[cache_key] = model
        return model

    def _embed_texts_hf_local(
        self,
        texts: list[str],
    ) -> tuple[list[list[float]], dict[str, Any]]:
        if not texts:
            return [], {
                "provider": self.provider,
                "model": self.embedding_config.get("model"),
                "usage": empty_token_usage(),
                "batch_count": 0,
                "dimensions": 0,
                "config_path": self.config.get("_config_path"),
            }

        model = self._hf_model()
        batch_size = max(int(self.embedding_config.get("batch_size") or 32), 1)
        normalize = bool(self.embedding_config.get("normalize", True))
        embeddings = model.encode(
            texts,
            batch_size=batch_size,
            convert_to_numpy=True,
            normalize_embeddings=normalize,
            show_progress_bar=False,
        )
        vectors = embeddings.tolist()
        resolved_dimensions = len(vectors[0]) if vectors else 0
        batch_count = (len(texts) + batch_size - 1) // batch_size
        return vectors, {
            "provider": self.provider,
            "model": self.embedding_config.get("model"),
            "usage": empty_token_usage(),
            "batch_count": batch_count,
            "dimensions": resolved_dimensions,
            "config_path": self.config.get("_config_path"),
        }

    def _embed_texts_openai_compatible(
        self,
        texts: list[str],
    ) -> tuple[list[list[float]], dict[str, Any]]:
        if not texts:
            return [], {
                "provider": self.provider,
                "model": self.embedding_config.get("model"),
                "usage": empty_token_usage(),
                "batch_count": 0,
                "dimensions": int(self.embedding_config.get("dimensions") or 0),
                "config_path": self.config.get("_config_path"),
            }

        client, embedding_config, api_key_source = self._openai_client()
        model = str(embedding_config.get("model") or "text-embedding-3-small")
        batch_size = max(int(embedding_config.get("batch_size") or 64), 1)
        dimensions = embedding_config.get("dimensions")
        usage_total = empty_token_usage()
        vectors: list[list[float]] = []
        batch_count = 0

        for offset in range(0, len(texts), batch_size):
            batch = texts[offset : offset + batch_size]
            request_kwargs: dict[str, Any] = {
                "model": model,
                "input": batch,
            }
            if dimensions:
                request_kwargs["dimensions"] = int(dimensions)
            response = client.embeddings.create(**request_kwargs)
            usage_total = add_token_usage(usage_total, normalize_token_usage(getattr(response, "usage", None)))
            batch_vectors = [list(item.embedding) for item in sorted(response.data, key=lambda item: int(item.index))]
            vectors.extend(batch_vectors)
            batch_count += 1

        if len(vectors) != len(texts):
            raise RuntimeError(
                f"Embedding response count mismatch (expected {len(texts)}, got {len(vectors)}; key_source={api_key_source})."
            )
        resolved_dimensions = len(vectors[0]) if vectors else int(dimensions or 0)
        return vectors, {
            "provider": self.provider,
            "model": model,
            "usage": usage_total,
            "batch_count": batch_count,
            "dimensions": resolved_dimensions,
            "config_path": self.config.get("_config_path"),
        }

    def embed_texts(
        self,
        texts: list[str],
    ) -> tuple[list[list[float]], dict[str, Any]]:
        if self.provider == "huggingface_local":
            return self._embed_texts_hf_local(texts)
        if self.provider == "openai_compatible":
            return self._embed_texts_openai_compatible(texts)
        raise ValueError(f"Unsupported embedding provider: {self.provider}")


def embed_texts(
    texts: list[str],
    config_path: str | None = None,
) -> tuple[list[list[float]], dict[str, Any]]:
    client = EmbeddingClient(config_path)
    return client.embed_texts(texts)

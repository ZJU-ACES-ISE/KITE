from __future__ import annotations

import json
import os
import re
from copy import deepcopy
from pathlib import Path
from typing import Any


AGENT_ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIG_PATH = AGENT_ROOT / "config.json"
AGENT_INPUT_TOO_LARGE_PREFIX = "AGENT_INPUT_TOO_LARGE:"


_COMPACT_SCHEMA_KEYS = {
    "$defs",
    "$ref",
    "additionalProperties",
    "allOf",
    "anyOf",
    "const",
    "enum",
    "items",
    "maxItems",
    "minItems",
    "oneOf",
    "properties",
    "required",
    "type",
}


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def compact_json_dumps(value: Any, *, sort_keys: bool = False) -> str:
    """Serialize model-visible JSON without indentation or optional whitespace."""
    return json.dumps(
        value,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=sort_keys,
    )


def compact_prompt_value(value: Any) -> Any:
    """Recursively remove empty prompt fields while preserving false and zero."""
    if isinstance(value, dict):
        result: dict[str, Any] = {}
        for key, item in value.items():
            compacted = compact_prompt_value(item)
            if compacted is None or compacted == "" or compacted == [] or compacted == {}:
                continue
            result[str(key)] = compacted
        return result
    if isinstance(value, list):
        result = []
        for item in value:
            compacted = compact_prompt_value(item)
            if compacted is None or compacted == "" or compacted == [] or compacted == {}:
                continue
            result.append(compacted)
        return result
    if isinstance(value, tuple):
        return compact_prompt_value(list(value))
    return value


def _compact_json_schema_node(value: Any) -> Any:
    if isinstance(value, list):
        return [_compact_json_schema_node(item) for item in value]
    if not isinstance(value, dict):
        return value
    result: dict[str, Any] = {}
    for key, item in value.items():
        if key not in _COMPACT_SCHEMA_KEYS:
            continue
        if key in {"properties", "$defs"} and isinstance(item, dict):
            result[key] = {
                str(name): _compact_json_schema_node(schema)
                for name, schema in item.items()
            }
        else:
            result[key] = _compact_json_schema_node(item)
    return result


def compact_json_schema_suffix(response_model: type[Any]) -> str:
    """Return a compact schema contract for providers without native parsing."""
    schema = _compact_json_schema_node(response_model.model_json_schema())
    return (
        "\nReturn only one JSON object matching this compact schema:\n"
        + compact_json_dumps(schema)
    )


def default_config() -> dict[str, Any]:
    return {
        "provider": "openai",
        "timeout_seconds": 60,
        "max_retries": 2,
        "record_full_io": True,
        "openai": {
            "api_key": None,
            "api_key_env": "OPENAI_API_KEY",
            "base_url": None,
            "model": "gpt-4.1-mini",
        },
        "embedding": {
            "provider": "huggingface_local",
            "model": "BAAI/bge-base-en-v1.5",
            "batch_size": 32,
            "device": "cpu",
            "normalize": True,
            "trust_remote_code": False,
            "local_files_only": True,
        },
    }


def load_agent_config(config_path: str | None = None) -> dict[str, Any]:
    config = default_config()
    path = Path(config_path).resolve() if config_path else DEFAULT_CONFIG_PATH
    if path.exists():
        loaded = load_json(path)
        if isinstance(loaded, dict):
            config = deep_merge(config, loaded)
    config["_config_path"] = str(path)
    return config


def resolve_max_retries(config: dict[str, Any], *, default: int = 3) -> int:
    """Return the configured application-level LLM attempt count.

    The OpenAI SDK also has transport retries. Agent code uses this value for
    explicit structured-output retries, so callers should generally disable SDK
    retries to keep the real number of LLM attempts predictable.
    """
    try:
        value = int(config.get("max_retries") or default)
    except (TypeError, ValueError):
        value = int(default)
    return max(value, 1)


def prefer_chat_completions(config: dict[str, Any]) -> bool:
    """Return whether the provider should use Chat Completions first."""
    openai_config = dict(config.get("openai") or {})
    explicit = openai_config.get("force_chat_completions")
    if isinstance(explicit, bool):
        return explicit
    model = str(openai_config.get("model") or "").strip().lower()
    return model.startswith("deepseek-")


def read_env_value(env_name: str | None) -> str | None:
    if not env_name:
        return None
    value = os.getenv(env_name)
    return value.strip() if isinstance(value, str) and value.strip() else None


def looks_like_raw_secret(value: str | None) -> bool:
    if not value or not isinstance(value, str):
        return False
    stripped = value.strip()
    if len(stripped) < 20:
        return False
    if re.fullmatch(r"[A-Z0-9_]+", stripped):
        return False
    return stripped.startswith(("sk-", "rk-", "sess-")) or "." in stripped


def resolve_openai_api_key(openai_config: dict[str, Any]) -> tuple[str | None, str | None]:
    direct_key = openai_config.get("api_key")
    if isinstance(direct_key, str) and direct_key.strip():
        return direct_key.strip(), "config.openai.api_key"

    env_name = openai_config.get("api_key_env")
    env_value = read_env_value(env_name if isinstance(env_name, str) else None)
    if env_value:
        return env_value, f"env:{env_name}"

    if isinstance(env_name, str) and looks_like_raw_secret(env_name):
        return env_name.strip(), "config.openai.api_key_env(raw_key_compat)"
    return None, None


def is_input_too_large_error(error: Any) -> bool:
    text = str(error or "").lower()
    if not text:
        return False
    markers = (
        "string_above_max_length",
        "maximum length",
        "string too long",
        "input too large",
        "request too large",
        "context_length_exceeded",
        "maximum context length",
        "too many tokens",
        "token limit",
    )
    return any(marker in text for marker in markers)


def make_input_too_large_error(error: Any, *, failure_label: str) -> RuntimeError:
    return RuntimeError(f"{AGENT_INPUT_TOO_LARGE_PREFIX} {failure_label}: {error}")

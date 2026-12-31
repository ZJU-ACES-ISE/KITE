from __future__ import annotations

from typing import Any


DEFAULT_TEMPERATURE = 0.1


def model_temperature(openai_config: dict[str, Any], *, default: float = DEFAULT_TEMPERATURE) -> float:
    """Resolve the sampling temperature once, preserving an explicit zero."""
    value = openai_config.get("temperature")
    return float(default if value is None else value)


def model_request_options(openai_config: dict[str, Any], *, api: str) -> dict[str, Any]:
    """Keep provider-specific controls out of incompatible model requests."""
    model = str(openai_config.get("model") or "").strip().lower()
    if model.startswith("deepseek-"):
        return {"extra_body": {"thinking": {"type": "disabled"}}}
    if model.startswith("gpt-6"):
        effort = str(openai_config.get("reasoning_effort") or "none").strip().lower()
        if effort not in {"none", "low", "medium", "high", "xhigh", "max"}:
            raise ValueError("invalid_gpt6_reasoning_effort:" + effort)
        if api == "chat":
            return {"reasoning_effort": effort}
        if api == "responses":
            return {"reasoning": {"effort": effort}}
        raise ValueError("unsupported_openai_api:" + api)
    return {}

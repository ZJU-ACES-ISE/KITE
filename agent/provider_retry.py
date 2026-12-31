"""Opt-in provider pacing and shared cooldown; independent of datasets and prompts."""
from __future__ import annotations

from contextlib import contextmanager
from email.utils import parsedate_to_datetime
import json
import os
from pathlib import Path
import random
import tempfile
import time
from typing import Any


def provider_error_kind(error: Any) -> str | None:
    text = (type(error).__name__ + ":" + str(error)).lower()
    if any(s in text for s in ("insufficient_quota", "invalid_api_key", "authenticationerror",
                              "permissiondeniederror", "billing_hard_limit", "context_length_exceeded")):
        return None
    status = getattr(error, "status_code", None)
    if status == 429 or "ratelimiterror" in text or "429" in text and (
            "too many requests" in text or "rate limit" in text):
        return "rate_limit"
    if status in {500, 502, 503, 504} or any(s in text for s in (
            "internalservererror", "serviceunavailableerror", "503 service_unavailable")):
        return "server"
    if any(s in text for s in ("apitimeouterror", "apiconnectionerror", "serverdisconnectederror",
                              "remoteprotocolerror", "readtimeout", "connecttimeout")):
        return "network"
    return None


class ProviderRetryController:
    """Coordinate only calls using the same explicitly configured state path."""
    def __init__(self, config: dict[str, Any]):
        self.policy = dict(config.get("provider_retry") or {})
        self.enabled = bool(self.policy.get("enabled", False))
        raw = self.policy.get("state_path")
        self.state_path = Path(raw).expanduser() if self.enabled and raw else None

    @contextmanager
    def _locked_state(self):
        import fcntl  # Only the configured shared-file mode requires POSIX locking.
        path = self.state_path
        assert path is not None
        path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(str(path) + ".lock", os.O_CREAT | os.O_RDWR, 0o600)
        with os.fdopen(fd, "a+") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if path.exists():
                state = json.loads(path.read_text())
            else:
                state = {}
            yield state
            tmp = None
            try:
                with tempfile.NamedTemporaryFile("w", dir=path.parent, prefix=path.name + ".",
                                                 delete=False) as stream:
                    tmp = stream.name
                    json.dump(state, stream)
                    stream.write("\n")
                os.replace(tmp, path)
            finally:
                if tmp and os.path.exists(tmp):
                    os.unlink(tmp)

    def before_call(self) -> None:
        if not self.enabled or self.state_path is None:
            return
        spacing = max(0.0, float(self.policy.get("request_spacing_seconds", 0)))
        while True:
            with self._locked_state() as state:
                current = time.time()
                wait = max(float(state.get("cooldown_until", 0)),
                           float(state.get("next_request_at", 0))) - current
                if wait <= 0:
                    state["next_request_at"] = current + spacing
                    state["admitted_requests"] = int(state.get("admitted_requests", 0)) + 1
                    return
            time.sleep(min(wait, 30.0))

    def after_error(self, error: Exception, attempt: int) -> float | None:
        kind = provider_error_kind(error)
        if not self.enabled or kind is None:
            return None
        base = max(0.0, float(self.policy.get("base_backoff_seconds", 15)))
        maximum = max(base, float(self.policy.get("max_backoff_seconds", 120)))
        delay = min(maximum, base * 2 ** min(max(attempt - 1, 0), 12))
        if kind == "rate_limit":
            delay = max(delay, float(self.policy.get("rate_limit_cooldown_seconds", 180)))
        if kind == "server":
            delay = max(delay, float(self.policy.get("server_error_cooldown_seconds", 60)))
        response = getattr(error, "response", None)
        headers = getattr(response, "headers", {}) or {}
        raw = headers.get("retry-after") or headers.get("Retry-After")
        if raw:
            try:
                retry_after = float(raw)
            except (ValueError, TypeError):
                try:
                    retry_after = parsedate_to_datetime(str(raw)).timestamp() - time.time()
                except (ValueError, TypeError, OverflowError):
                    retry_after = 0
            delay = max(delay, retry_after)
        delay += random.uniform(0, max(0.0, float(self.policy.get("jitter_seconds", 5))))
        if self.state_path is not None:
            with self._locked_state() as state:
                state["cooldown_until"] = max(float(state.get("cooldown_until", 0)),
                                              time.time() + delay)
                state["last_error_kind"] = kind
                state["provider_error_count"] = int(state.get("provider_error_count", 0)) + 1
        return delay

"""A hard deadline covers the complete job, including final coverage/mutation metrics."""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import time
import uuid
from pathlib import Path


CHECKPOINT_NAME = 'final_metrics_checkpoint.json'
ATTEMPT_ENV = 'BUGFORGE_JOB_ATTEMPT_ID'
DEFAULT_CASE_TIMEOUT_SECONDS = 7200


def positive_timeout_seconds(value: str) -> int:
    seconds = int(value)
    if seconds <= 0:
        raise argparse.ArgumentTypeError(
            "must be greater than 0; the deadline includes final coverage/mutation metrics"
        )
    return seconds


def checkpoint_final_metrics(experiment_root: Path) -> Path:
    path = experiment_root / 'metrics' / CHECKPOINT_NAME
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {'schema_version': 'bugforge.final_metrics_checkpoint.v1',
               'attempt_id': os.environ.get(ATTEMPT_ENV, ''),
               'phase': 'final_metrics', 'started_monotonic': time.monotonic(),
               'excluded_from_case_timeout': False, 'timeout_scope': 'entire_job'}
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(payload), encoding='utf-8')
    os.replace(temporary, path)
    return path


def run_with_case_timeout(cmd, *, experiment_root: Path, timeout_seconds: float, cwd: str,
                          terminate_process_tree=None, env: dict[str, str] | None = None):
    """Enforce one wall-clock deadline across generation, validation and metrics.

    Checkpoints preserve partial results and phase diagnostics; they never stop
    or reset the deadline. The batch runner cleans up separately grouped tools.
    """
    if timeout_seconds <= 0:
        raise ValueError("case_timeout_must_be_positive")
    process_env = dict(os.environ if env is None else env)
    process_env[ATTEMPT_ENV] = uuid.uuid4().hex
    start = time.monotonic()
    with subprocess.Popen(cmd, cwd=cwd, env=process_env, stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE, text=True, encoding='utf-8',
                          errors='replace', start_new_session=(os.name == 'posix'),
                          creationflags=(subprocess.CREATE_NEW_PROCESS_GROUP if os.name == 'nt' else 0)) as process:
        try:
            remaining = max(0.001, timeout_seconds - (time.monotonic() - start))
            stdout, stderr = process.communicate(timeout=remaining)
            return subprocess.CompletedProcess(cmd, process.returncode, stdout, stderr)
        except BaseException as exc:
            cleanup = None
            if terminate_process_tree is not None:
                cleanup = terminate_process_tree(process)
            elif os.name == 'posix':
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            else:
                process.kill()
            stdout, stderr = process.communicate()
            if isinstance(exc, subprocess.TimeoutExpired):
                exc.stdout, exc.stderr = stdout, stderr
                exc.timeout = timeout_seconds
                exc.timeout_cleanup = cleanup
                exc.timeout_phase = "unknown"
                checkpoint_path = Path(experiment_root) / "metrics" / CHECKPOINT_NAME
                try:
                    checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
                    if (checkpoint.get("attempt_id") == process_env[ATTEMPT_ENV]
                            and start <= float(checkpoint.get("started_monotonic", 0)) <= start + timeout_seconds):
                        exc.timeout_phase = str(checkpoint.get("phase") or "unknown")
                except (OSError, ValueError, TypeError, AttributeError):
                    pass
            raise

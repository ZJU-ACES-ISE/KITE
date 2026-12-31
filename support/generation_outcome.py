"""Shared distinction between rejected generation and interrupted execution."""
from __future__ import annotations
from typing import Any
import json
from pathlib import Path


def is_completed_generation_failure(tester_result: dict[str, Any]) -> bool:
    "Distinguish a rejected generated candidate from an interrupted workflow."
    if str(tester_result.get('final_status') or tester_result.get('status') or '') != 'baseline_generation_failed':
        return False
    baseline = dict(tester_result.get('baseline_result') or {})
    if str(baseline.get('status') or '') != 'exhausted_without_valid_test':
        return False
    rejected = False
    for item in baseline.get('rounds') or []:
        result = dict(item or {})
        if not str(result.get('candidate_test_path') or '').strip():
            continue
        if result.get('compile_status') == 'timeout' or result.get('test_status') == 'timeout':
            return False
        # Candidate records preserve the gate's origin and real Surefire failures.
        records = []
        failure_path = Path(str(result.get('f_fail_path') or ''))
        if failure_path.is_file():
            try:
                records = json.loads(failure_path.read_text(encoding='utf-8')).get('items') or []
            except (OSError, ValueError):
                return False
        for candidate in records:
            feedback = dict(candidate.get('feedback') or {})
            if feedback.get('compile_failure_origin') == 'infrastructure':
                return False
            if feedback.get('test_failure_confirmed'):
                rejected = True
        if str(result.get('compile_status') or '') == 'failed':
            rejected = True
        if str(result.get('compile_status') or '') == 'passed' and bool(result.get('has_assertion_failure')):
            rejected = True
    return rejected

from __future__ import annotations

import os
import re
import time
from pathlib import Path
from typing import Any

from .baseline_runner import _copy_workspace_seed, _run_baseline_round, _selectors_for_source
from .mutation_runner import run_mutation_analysis
from .types import MutationAnalysisResult, TesterCase


def _extract_method_blocks(source: str) -> list[dict[str, Any]]:
    text = str(source or "")
    results: list[dict[str, Any]] = []
    pattern = re.compile(
        r'(?ms)(^[ \t]*@Test[^\n]*\n(?:^[ \t]*@[^\n]*\n)*)?^[ \t]*(?:public|protected|private)\s+(?:static\s+)?(?:final\s+)?(?:void|[A-Za-z0-9_<>\[\]]+)\s+([A-Za-z_][A-Za-z0-9_]*)\s*\([^)]*\)\s*(?:throws\s+[A-Za-z0-9_.,\s]+)?\s*\{'
    )
    for match in pattern.finditer(text):
        start = match.start()
        method_name = str(match.group(2) or "").strip()
        brace_start = text.find("{", match.end() - 1)
        if brace_start < 0:
            continue
        depth = 0
        idx = brace_start
        while idx < len(text):
            ch = text[idx]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    results.append(
                        {
                            "method_name": method_name,
                            "start": start,
                            "end": idx + 1,
                            "body_start": brace_start,
                            "body_end": idx,
                            "block": text[start : idx + 1],
                        }
                    )
                    break
            idx += 1
    return results


def _remove_span(source: str, start: int, end: int) -> str:
    text = str(source or "")
    if start < 0 or end <= start or end > len(text):
        return text
    merged = text[:start] + text[end:]
    merged = re.sub(r"\n{3,}", "\n\n", merged)
    return merged


def _remove_method_block(source: str, block: dict[str, Any]) -> str:
    start = int(block.get("start") or 0)
    end = int(block.get("end") or 0)
    text = _remove_span(source, start, end)
    return text.rstrip() + "\n"


_ASSERTION_CALL_RE = re.compile(
    r"\b(?:assert[A-Z][A-Za-z0-9_]*|assertThat|fail)\s*\(|\b(?:Assert|Assertions|MatcherAssert)\.[A-Za-z_][A-Za-z0-9_]*\s*\("
)
_CONTROL_PREFIX_RE = re.compile(r"^(?:if|for|while|switch|catch|else|do|try|synchronized)\b")
_SUPPORT_ASSIGNMENT_RE = re.compile(
    r"^(?:final\s+)?(?:[A-Za-z_][A-Za-z0-9_<>\[\].]*\s+)+([A-Za-z_][A-Za-z0-9_]*)\s*(?:=|;)"
)


def _is_assertion_statement(statement_text: str) -> bool:
    stripped = str(statement_text or "").strip()
    if not stripped or not stripped.endswith(";"):
        return False
    if _CONTROL_PREFIX_RE.match(stripped):
        return False
    return bool(_ASSERTION_CALL_RE.search(stripped))


def _trim_statement_bounds(source: str, start: int, end: int) -> tuple[int, int]:
    text = str(source or "")
    remove_start = start
    remove_end = end
    while remove_start > 0 and text[remove_start - 1] in " \t":
        remove_start -= 1
    if remove_start > 0 and text[remove_start - 1] == "\n":
        pass
    else:
        remove_start = start
    while remove_end < len(text) and text[remove_end] in " \t":
        remove_end += 1
    if remove_end < len(text) and text[remove_end] == "\r":
        remove_end += 1
    if remove_end < len(text) and text[remove_end] == "\n":
        remove_end += 1
    return remove_start, remove_end


def _declared_local_name(statement_text: str) -> str:
    match = _SUPPORT_ASSIGNMENT_RE.match(str(statement_text or "").strip())
    return str(match.group(1) if match else "")


def _is_supporting_assignment_statement(statement_text: str) -> bool:
    stripped = str(statement_text or "").strip()
    if not stripped or not stripped.endswith(";"):
        return False
    if _CONTROL_PREFIX_RE.match(stripped) or _is_assertion_statement(stripped):
        return False
    return bool(_SUPPORT_ASSIGNMENT_RE.match(stripped) or re.match(r"^[A-Za-z_][A-Za-z0-9_]*\s*=", stripped))


def _statement_sequence_for_method(text: str, method: dict[str, Any]) -> list[dict[str, Any]]:
    statements: list[dict[str, Any]] = []
    body_start = int(method.get("body_start") or 0)
    body_end = int(method.get("body_end") or 0)
    if body_end <= body_start:
        return statements
    statement_start = body_start + 1
    paren_depth = 0
    bracket_depth = 0
    brace_depth = 0
    in_string = False
    in_char = False
    escape = False
    for idx in range(body_start + 1, body_end):
        ch = text[idx]
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            continue
        if in_char:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == "'":
                in_char = False
            continue
        if ch == '"':
            in_string = True
            continue
        if ch == "'":
            in_char = True
            continue
        if ch == "(":
            paren_depth += 1
            continue
        if ch == ")" and paren_depth > 0:
            paren_depth -= 1
            continue
        if ch == "[":
            bracket_depth += 1
            continue
        if ch == "]" and bracket_depth > 0:
            bracket_depth -= 1
            continue
        if ch == "{":
            brace_depth += 1
            continue
        if ch == "}" and brace_depth > 0:
            brace_depth -= 1
            continue
        if ch != ";" or paren_depth > 0 or bracket_depth > 0 or brace_depth > 0:
            continue
        raw_start = statement_start
        raw_end = idx + 1
        statement_text = text[raw_start:raw_end]
        statement_start = idx + 1
        remove_start, remove_end = _trim_statement_bounds(text, raw_start, raw_end)
        statements.append(
            {
                "method_name": str(method.get("method_name") or ""),
                "start": remove_start,
                "end": remove_end,
                "statement_text": statement_text,
                "statement_excerpt": " ".join(statement_text.split())[:240],
            }
        )
    return statements


def _extract_assertion_candidates(source: str) -> list[dict[str, Any]]:
    text = str(source or "")
    candidates: list[dict[str, Any]] = []
    for method in _extract_method_blocks(text):
        statements = _statement_sequence_for_method(text, method)
        for index, statement in enumerate(statements):
            statement_text = str(statement.get("statement_text") or "")
            if not _is_assertion_statement(statement_text):
                continue
            remove_start = int(statement.get("start") or 0)
            remove_end = int(statement.get("end") or 0)
            oracle_kind = "assertion_statement"
            if "assertThrows" in statement_text:
                oracle_kind = "assert_throws_or_lambda"
            elif "assertThat" in statement_text or "\n" in statement_text:
                oracle_kind = "multi_line_assertion_chain"
            expanded_support: list[str] = []
            prev_index = index - 1
            while prev_index >= 0:
                previous = statements[prev_index]
                previous_text = str(previous.get("statement_text") or "")
                local_name = _declared_local_name(previous_text)
                if not local_name or not _is_supporting_assignment_statement(previous_text):
                    break
                if not re.search(rf"\b{re.escape(local_name)}\b", statement_text):
                    break
                tail_after_assertion = text[int(statement.get("end") or 0): int(method.get("body_end") or 0)]
                if re.search(rf"\b{re.escape(local_name)}\b", tail_after_assertion):
                    break
                remove_start = int(previous.get("start") or remove_start)
                expanded_support.append(local_name)
                oracle_kind = "assertion_oracle_group"
                prev_index -= 1
            candidates.append(
                {
                    "method_name": str(method.get("method_name") or ""),
                    "start": remove_start,
                    "end": int(remove_end),
                    "statement_text": statement_text,
                    "statement_excerpt": " ".join(statement_text.split())[:240],
                    "oracle_kind": oracle_kind,
                    "supporting_locals": list(reversed(expanded_support)),
                }
            )
    return candidates


def _count_assertion_candidates(source: str) -> int:
    return len(_extract_assertion_candidates(source))


def _mutation_state_tuple(result: MutationAnalysisResult) -> tuple[float, int, int, int, float]:
    return (
        round(float(result.mutation_score_generated or 0.0), 6),
        int(result.mutants_killed or 0),
        int(result.mutants_generated or 0),
        -int(result.mutants_live or 0),
        round(float(result.mutation_score_covered or 0.0), 6),
    )


def _run_fixed_and_mutation_checks(
    *,
    tester_case: TesterCase,
    suite_source: str,
    relative_test_path: str,
    class_name: str,
    selector_hint: str,
    workspace_dir: Path,
    config_path: str | None,
    top_k_live: int,
) -> tuple[bool, MutationAnalysisResult | None, dict[str, Any]]:
    workspace = _copy_workspace_seed(tester_case.fixed_workspace_dir, workspace_dir)
    candidate_path = workspace / relative_test_path
    candidate_path.parent.mkdir(parents=True, exist_ok=True)
    candidate_path.write_text(suite_source, encoding="utf-8")
    selectors = _selectors_for_source(suite_source, class_name) or _selectors_for_source(suite_source, selector_hint)
    compile_gate, test_gate = _run_baseline_round(
        workspace,
        selectors,
        config_path=config_path,
    )
    fixed_green = (
        str(compile_gate.get("status") or "") == "passed"
        and bool(selectors)
        and str((test_gate or {}).get("status") or "not_run") == "passed"
    )
    if not fixed_green:
        return False, None, {
            "compile_gate": compile_gate,
            "test_gate": test_gate,
            "candidate_path": str(candidate_path),
        }
    mutation_result = run_mutation_analysis(
        workspace_dir=workspace,
        test_selector=str(selectors[0] if selectors else selector_hint or class_name),
        selector_candidates=selectors,
        config_path=config_path,
        top_k_live=top_k_live,
        target_handle=tester_case.target_handle,
    )
    if mutation_result.status != "passed":
        raise RuntimeError(f"mutgen_minimization_mutation_failed:{mutation_result.status}:{workspace}")
    return mutation_result.status == "passed", mutation_result, {
        "compile_gate": compile_gate,
        "test_gate": test_gate,
        "candidate_path": str(candidate_path),
    }


def greedy_minimize_test_suite(
    *,
    tester_case: TesterCase,
    suite_source: str,
    relative_test_path: str,
    class_name: str,
    selector_hint: str,
    mutation_dir: str | Path,
    baseline_result: MutationAnalysisResult,
    config_path: str | None = None,
    workspace_root: str | Path | None = None,
    top_k_live: int = 8,
    minimization_mode: str = "statement_assertion",
    max_attempts: int = 1,
    max_duration_seconds: float = 90.0,
) -> tuple[str, dict[str, Any]]:
    mutation_root = Path(mutation_dir)
    min_dir = mutation_root / "minimization"
    min_dir.mkdir(parents=True, exist_ok=True)
    workspace_base = (
        Path(workspace_root).expanduser().resolve() / "mutgen" / "minimization_workspaces"
        if workspace_root else min_dir
    )

    current_source = str(suite_source or "")
    current_state = baseline_result
    current_tuple = _mutation_state_tuple(baseline_result)
    baseline_tuple = current_tuple
    initial_assertion_count = _count_assertion_candidates(current_source)
    kept_methods = [str(item.get("method_name") or "") for item in _extract_method_blocks(current_source)]
    removed_assertions: list[dict[str, Any]] = []
    attempts: list[dict[str, Any]] = []
    methods_touched: list[str] = []

    candidate_index = 0
    minimization_mode_normalized = str(minimization_mode or "statement_assertion").strip().lower()
    started_at = time.perf_counter()
    stop_reason = "completed"

    env_attempts = os.environ.get("BUGFORGE_MUTGEN_MINIMIZATION_MAX_ATTEMPTS")
    env_duration = os.environ.get("BUGFORGE_MUTGEN_MINIMIZATION_MAX_SECONDS")
    env_candidates = os.environ.get("BUGFORGE_MUTGEN_MINIMIZATION_MAX_CANDIDATES")
    if env_attempts is not None:
        try:
            max_attempts = int(env_attempts)
        except ValueError:
            pass
    if env_duration is not None:
        try:
            max_duration_seconds = float(env_duration)
        except ValueError:
            pass
    max_candidates = 12
    if env_candidates is not None:
        try:
            max_candidates = int(env_candidates)
        except ValueError:
            pass

    max_attempts = max(int(max_attempts or 0), 0)
    max_duration_seconds = max(float(max_duration_seconds or 0.0), 0.0)
    max_candidates = max(int(max_candidates or 0), 0)

    if max_candidates and initial_assertion_count > max_candidates:
        elapsed_seconds = round(time.perf_counter() - started_at, 4)
        return current_source, {
            "status": "skipped",
            "stop_reason": "candidate_budget_guard",
            "elapsed_seconds": elapsed_seconds,
            "max_attempts": max_attempts,
            "max_duration_seconds": max_duration_seconds,
            "max_candidates": max_candidates,
            "attempt_count": 0,
            "granularity": "ast_aware_assertion_group" if minimization_mode_normalized == "ast_aware" else "assertion_statement",
            "removed_methods": [],
            "kept_methods": kept_methods,
            "removed_assertions": [],
            "methods_touched": [],
            "initial_assertion_count": initial_assertion_count,
            "final_assertion_count": initial_assertion_count,
            "baseline_mutation_state": baseline_tuple,
            "final_mutation_state": baseline_tuple,
            "attempts": [],
        }

    while True:
        if max_attempts and len(attempts) >= max_attempts:
            stop_reason = "max_attempts_reached"
            break
        if max_duration_seconds and (time.perf_counter() - started_at) >= max_duration_seconds:
            stop_reason = "time_budget_reached"
            break
        assertion_candidates = _extract_assertion_candidates(current_source)
        if candidate_index >= len(assertion_candidates):
            break
        candidate = assertion_candidates[candidate_index]
        method_name = str(candidate.get("method_name") or "").strip()
        candidate_source = _remove_span(
            current_source,
            int(candidate.get("start") or 0),
            int(candidate.get("end") or 0),
        )
        ok, candidate_result, gate_payload = _run_fixed_and_mutation_checks(
            tester_case=tester_case,
            suite_source=candidate_source,
            relative_test_path=relative_test_path,
            class_name=class_name,
            selector_hint=selector_hint,
            workspace_dir=workspace_base / f"try_remove_assert_{candidate_index + 1:03d}",
            config_path=config_path,
            top_k_live=top_k_live,
        )
        accepted = False
        if ok and candidate_result is not None and _mutation_state_tuple(candidate_result) >= current_tuple:
            accepted = True
        attempts.append(
            {
                "method_name": method_name,
                "statement_excerpt": str(candidate.get("statement_excerpt") or ""),
                "oracle_kind": str(candidate.get("oracle_kind") or "assertion_statement"),
                "supporting_locals": list(candidate.get("supporting_locals") or []),
                "accepted": accepted,
                "candidate_mutation_state": _mutation_state_tuple(candidate_result) if candidate_result is not None else None,
                "baseline_mutation_state": current_tuple,
                "gate_payload": gate_payload,
            }
        )
        if accepted:
            current_source = candidate_source
            current_state = candidate_result
            current_tuple = _mutation_state_tuple(candidate_result)
            removed_assertions.append(
                {
                    "method_name": method_name,
                    "statement_excerpt": str(candidate.get("statement_excerpt") or ""),
                    "oracle_kind": str(candidate.get("oracle_kind") or "assertion_statement"),
                    "supporting_locals": list(candidate.get("supporting_locals") or []),
                }
            )
            if method_name and method_name not in methods_touched:
                methods_touched.append(method_name)
            continue
        candidate_index += 1

    elapsed_seconds = round(time.perf_counter() - started_at, 4)
    completed_all_candidates = stop_reason == "completed"
    return current_source, {
        "status": "completed" if completed_all_candidates else "partial",
        "stop_reason": stop_reason,
        "elapsed_seconds": elapsed_seconds,
        "max_attempts": max_attempts,
        "max_duration_seconds": max_duration_seconds,
        "max_candidates": max_candidates,
        "attempt_count": len(attempts),
        "granularity": "ast_aware_assertion_group" if minimization_mode_normalized == "ast_aware" else "assertion_statement",
        "removed_methods": [],
        "kept_methods": [str(item.get("method_name") or "") for item in _extract_method_blocks(current_source)],
        "removed_assertions": removed_assertions,
        "methods_touched": methods_touched,
        "initial_assertion_count": initial_assertion_count,
        "final_assertion_count": _count_assertion_candidates(current_source),
        "baseline_mutation_state": baseline_tuple,
        "final_mutation_state": _mutation_state_tuple(current_state),
        "attempts": attempts,
    }

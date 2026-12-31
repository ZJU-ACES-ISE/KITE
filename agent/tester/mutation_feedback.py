from __future__ import annotations

import re
from typing import Any

from .types import MutationAnalysisResult


_HOTSPOT_RE = re.compile(r':(?P<owner>[A-Za-z0-9_.$]+@[A-Za-z0-9_$<>]+\(.*?\)):\d+:')
_MUTANT_LINE_RE = re.compile(
    r'^(?P<mutated_statement>.*?):(?P<owner>[A-Za-z0-9_.$]+@[A-Za-z0-9_$<>]+\(.*?\)):(?P<source_line>\d+):(?P<offset>\d+):(?P<detail>.*)$'
)


def _extract_hotspot(mutant_hint: str) -> str:
    text = str(mutant_hint or "")
    match = _HOTSPOT_RE.search(text)
    if not match:
        return ""
    return str(match.group("owner") or "")


def _append_unique(items: list[str], value: str) -> None:
    if value and value not in items:
        items.append(value)


def _focus_family_for_hint(operator: str, hint: str) -> str:
    text = str(hint or "")
    op = str(operator or "").strip().upper()
    if "@init()" in text or "init();" in text or "tokens.clear()" in text or "currentOption = null" in text:
        return "state_reset_or_reinitialization"
    if 'token.startsWith("--")' in text:
        return "double_hyphen_long_option_routing"
    if '"-".equals(token)' in text:
        return "single_hyphen_literal_preservation"
    if 'token.startsWith("-")' in text:
        return "hyphen_prefixed_token_routing"
    if op == "STD":
        return "state_update_or_cleanup_side_effect"
    if op == "COR":
        return "branch_routing_or_condition_guard"
    if op == "LVR":
        return "literal_or_boolean_guard"
    return "other_live_mutant_family"


def _suggest_actions(live_rows: list[dict[str, Any]]) -> list[str]:
    actions: list[str] = []
    hotspot_counts: dict[str, int] = {}
    operator_counts: dict[str, int] = {}
    for row in live_rows:
        hotspot = _extract_hotspot(str(row.get("mutant_hint") or ""))
        if hotspot:
            hotspot_counts[hotspot] = hotspot_counts.get(hotspot, 0) + 1
        operator = str(row.get("operator") or "")
        if operator:
            operator_counts[operator] = operator_counts.get(operator, 0) + 1
        hint = str(row.get("mutant_hint") or "")
        if "@init()" in hint or "clear();" in hint or "currentOption = null" in hint:
            _append_unique(
                actions,
                "Add a repeated-invocation test on the same object and assert that parser state is reset between calls.",
            )
        if "startsWith(" in hint or ":FALSE:TRUE:" in hint:
            _append_unique(
                actions,
                "Add contrasting inputs that force the branch on both sides and assert exact option/argument routing.",
            )
        if "<ASSIGN>:<NO-OP>" in hint or "<CALL>:<NO-OP>" in hint:
            _append_unique(
                actions,
                "Assert state-transition side effects explicitly, such as cleared buffers, null reset state, consumed args, or absent extra tokens.",
            )
    if hotspot_counts:
        hotspot = sorted(hotspot_counts.items(), key=lambda item: (-item[1], item[0]))[0][0]
        _append_unique(
            actions,
            f"Concentrate at least one focused test on hotspot `{hotspot}` and isolate a behavior that would fail if its state update were skipped.",
        )
    if operator_counts.get("LVR", 0) > 0:
        _append_unique(
            actions,
            "For literal/boolean replacement survivors, assert the exact boolean-controlled behavior rather than only coarse success/failure.",
        )
    if operator_counts.get("STD", 0) > 0:
        _append_unique(
            actions,
            "For statement-deletion survivors, add assertions that would fail if initialization or cleanup statements were silently removed.",
        )
    return actions[:6]


def _normalize_mutant_status(result: MutationAnalysisResult) -> str:
    if int(result.mutants_live or 0) > 0:
        return "survived"
    if int(result.uncov_mutant_count or 0) > 0:
        return "uncovered"
    return "killed_or_other"


def _paper_status(raw: str) -> str:
    normalized = str(raw or "").strip().upper()
    if normalized == "LIVE":
        return "survived"
    if normalized == "UNCOV":
        return "uncovered"
    if normalized in {"FAIL", "EXC", "TIME"}:
        return "killed"
    return normalized.lower() if normalized else ""


def _parse_mutant_entry(mutant_hint: str, *, mut_id: str, line: int, operator: str, status: str) -> dict[str, Any]:
    text = str(mutant_hint or "").strip()
    hotspot = _extract_hotspot(text)
    match = _MUTANT_LINE_RE.match(text)
    mutated_statement = text
    source_line = int(line or 0)
    detail = ""
    mutation_description = ""
    if match:
        mutated_statement = str(match.group("mutated_statement") or "").strip()
        source_line = int(match.group("source_line") or source_line or 0)
        detail = str(match.group("detail") or "").strip()
    if operator:
        mutation_description = f"{operator} at line {source_line or line}"
    return {
        "mutant_id": str(mut_id or ""),
        "mutated_statement": mutated_statement,
        "status": _paper_status(status),
        "mutation_operator": str(operator or ""),
        "mutation_description": mutation_description,
        "line_number": int(source_line or 0),
        "owner_method": hotspot,
        "detail": detail,
        "raw_entry": text,
    }


def build_mutation_feedback(result: MutationAnalysisResult, *, top_k: int = 8) -> dict[str, Any]:
    live_rows = []
    mutant_entries = []
    hotspot_counts: dict[str, int] = {}
    operator_counts: dict[str, int] = {}
    source_entries = list(result.mutant_entries or [])
    if source_entries:
        for item in source_entries[: max(int(top_k), 0)]:
            entry = _parse_mutant_entry(
                str(item.source_excerpt or ""),
                mut_id=str(item.mut_id or ""),
                line=int(item.line or 0),
                operator=str(item.operator or ""),
                status=str(item.status or ""),
            )
            mutant_entries.append(entry)
            if entry["status"] != "survived":
                continue
            hotspot = _extract_hotspot(str(item.source_excerpt or ""))
            if hotspot:
                hotspot_counts[hotspot] = hotspot_counts.get(hotspot, 0) + 1
            operator = str(item.operator or '')
            if operator:
                operator_counts[operator] = operator_counts.get(operator, 0) + 1
            live_rows.append(
                {
                    'mut_id': item.mut_id,
                    'status': item.status,
                    'line': int(item.line or 0),
                    'operator': operator,
                    'hotspot': hotspot,
                    'mutant_hint': str(item.source_excerpt or ''),
                }
            )
    else:
        for item in list(result.live_mutants or [])[: max(int(top_k), 0)]:
            hotspot = _extract_hotspot(str(item.source_excerpt or ""))
            if hotspot:
                hotspot_counts[hotspot] = hotspot_counts.get(hotspot, 0) + 1
            operator = str(item.operator or '')
            if operator:
                operator_counts[operator] = operator_counts.get(operator, 0) + 1
            live_rows.append(
                {
                    'mut_id': item.mut_id,
                    'status': item.status,
                    'line': int(item.line or 0),
                    'operator': operator,
                    'hotspot': hotspot,
                    'mutant_hint': str(item.source_excerpt or ''),
                }
            )
            mutant_entries.append(
                _parse_mutant_entry(
                    str(item.source_excerpt or ""),
                    mut_id=str(item.mut_id or ""),
                    line=int(item.line or 0),
                    operator=operator,
                    status=str(item.status or ""),
                )
            )
    focus_hints: list[str] = []
    family_counts: dict[str, int] = {}
    if int(result.uncov_mutant_count or 0) > 0:
        focus_hints.append("Some mutants were not covered. Change the input shape or call path to execute more target-method branches.")
    if int(result.mutants_live or 0) > 0:
        focus_hints.append("Some covered mutants survived. Strengthen exact assertions around the mutated line and observable behavior.")
    if int(result.time_mutant_count or 0) > 0:
        focus_hints.append("Some mutants timed out. Prefer bounded assertions and avoid tests that can hang or wait indefinitely.")
    for item in live_rows:
        family = _focus_family_for_hint(str(item.get("operator") or ""), str(item.get("mutant_hint") or ""))
        family_counts[family] = family_counts.get(family, 0) + 1
        item["focus_family"] = family
    return {
        'mutation_score': float(result.mutation_score_covered or 0.0),
        'mutation_score_generated': float(result.mutation_score_generated or 0.0),
        'mutants_generated': int(result.mutants_generated or 0),
        'mutants_retained': int(result.mutants_retained or 0),
        'mutants_covered': int(result.mutants_covered or 0),
        'mutants_killed': int(result.mutants_killed or 0),
        'mutants_live': int(result.mutants_live or 0),
        'uncov_mutant_count': int(result.uncov_mutant_count or 0),
        'fail_mutant_count': int(result.fail_mutant_count or 0),
        'exc_mutant_count': int(result.exc_mutant_count or 0),
        'time_mutant_count': int(result.time_mutant_count or 0),
        'mutation_feedback_entries': mutant_entries,
        'top_live_mutants': live_rows,
        'live_hotspots': [
            {'hotspot': hotspot, 'live_count': count}
            for hotspot, count in sorted(hotspot_counts.items(), key=lambda item: (-item[1], item[0]))[:6]
        ],
        'live_operator_counts': operator_counts,
        'live_family_counts': family_counts,
        'suggested_test_actions': _suggest_actions(live_rows),
        'focus_hints': focus_hints,
        'target_test_selector': str(result.target_test_selector or ''),
        'notes': list(result.notes or []),
    }

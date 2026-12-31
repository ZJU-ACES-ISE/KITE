from __future__ import annotations

from typing import Any

from .compile_aware import compile_aware_plan_issues
from .phase2_types import InjectionPlanCandidate, PlanDiff, PlanValidationIssue, PlanValidationResult
from .structural_types import StructuralPhase1Result, TargetForestView


def _view_anchor_sig(view: TargetForestView) -> str:
    anchor_sig = str((view.build_meta or {}).get("anchor_sig") or "").strip()
    if anchor_sig:
        return anchor_sig
    if view.forest.anchors:
        return str(view.forest.anchors[0].anchor_sig or "").strip()
    return ""


def _statement_line(view: TargetForestView) -> int:
    build_meta = view.build_meta or {}
    try:
        return int(build_meta.get("statement_line") or 0)
    except (TypeError, ValueError):
        return 0


def _method_line_count(phase1_result: StructuralPhase1Result) -> int:
    source = str(phase1_result.target_handle.method_source or "")
    if not source:
        return 0
    return len(source.replace("\r\n", "\n").replace("\r", "\n").split("\n"))


def _issue(code: str, severity: str, message: str, **details: Any) -> PlanValidationIssue:
    return PlanValidationIssue(
        code=code,
        severity=severity,
        message=message,
        details=dict(details),
    )


def _validate_anchor(
    phase1_result: StructuralPhase1Result,
    plan_diff: PlanDiff,
    *,
    checks: dict[str, Any],
) -> list[PlanValidationIssue]:
    issues: list[PlanValidationIssue] = []
    anchor = plan_diff.anchor
    view_lookup = {view.view_id: view for view in phase1_result.target_forests}
    anchor_view = view_lookup.get(anchor.view_id)
    checks[f"{plan_diff.diff_id}.anchor_view_exists"] = bool(anchor_view)
    if anchor_view is None:
        issues.append(
            _issue(
                "anchor_view_missing",
                "error",
                "Diff anchor view does not exist in the target forests.",
                diff_id=plan_diff.diff_id,
                anchor_view_id=anchor.view_id,
            )
        )
        return issues

    peer_views = [
        view
        for view in phase1_result.target_forests
        if view.view_kind == anchor.view_kind and _view_anchor_sig(view) == anchor.anchor_sig
    ]
    peer_views.sort(key=lambda item: (_statement_line(item), item.view_id))
    checks[f"{plan_diff.diff_id}.anchor_peer_count"] = len(peer_views)
    checks[f"{plan_diff.diff_id}.anchor_statement_line"] = int(anchor.statement_line or 0)
    checks[f"{plan_diff.diff_id}.anchor_statement_ordinal"] = int(anchor.statement_ordinal or 0)

    if not anchor.anchor_sig:
        issues.append(
            _issue(
                "missing_anchor_sig",
                "error",
                "Diff anchor is missing anchor_sig.",
                diff_id=plan_diff.diff_id,
                anchor_view_id=anchor.view_id,
            )
        )
    elif not peer_views:
        issues.append(
            _issue(
                "anchor_sig_not_found",
                "error",
                "Diff anchor_sig could not be resolved in target forests.",
                diff_id=plan_diff.diff_id,
                anchor_sig=anchor.anchor_sig,
                view_kind=anchor.view_kind,
            )
        )
    elif len(peer_views) == 1:
        checks[f"{plan_diff.diff_id}.anchor_resolves_uniquely"] = True
        resolved_view = peer_views[0]
        if resolved_view.view_id != anchor.view_id:
            issues.append(
                _issue(
                    "anchor_view_mismatch",
                    "error",
                    "Anchor view_id does not match the unique resolved view.",
                    diff_id=plan_diff.diff_id,
                    anchor_view_id=anchor.view_id,
                    resolved_view_id=resolved_view.view_id,
                )
            )
    else:
        ordinal = int(anchor.statement_ordinal or 0)
        checks[f"{plan_diff.diff_id}.anchor_resolves_uniquely"] = False
        if ordinal <= 0:
            issues.append(
                _issue(
                    "ambiguous_location",
                    "error",
                    "anchor_sig appears multiple times and requires statement_ordinal.",
                    diff_id=plan_diff.diff_id,
                    anchor_sig=anchor.anchor_sig,
                    view_kind=anchor.view_kind,
                    peer_view_ids=[view.view_id for view in peer_views],
                )
            )
        elif ordinal > len(peer_views):
            issues.append(
                _issue(
                    "invalid_statement_ordinal",
                    "error",
                    "statement_ordinal exceeds the number of matching anchor occurrences.",
                    diff_id=plan_diff.diff_id,
                    statement_ordinal=ordinal,
                    occurrence_count=len(peer_views),
                )
            )
        else:
            resolved_view = peer_views[ordinal - 1]
            checks[f"{plan_diff.diff_id}.resolved_anchor_view_id"] = resolved_view.view_id
            checks[f"{plan_diff.diff_id}.anchor_resolves_uniquely"] = True
            if resolved_view.view_id != anchor.view_id:
                issues.append(
                    _issue(
                        "ordinal_view_mismatch",
                        "error",
                        "statement_ordinal resolves to a different target view than anchor.view_id.",
                        diff_id=plan_diff.diff_id,
                        statement_ordinal=ordinal,
                        anchor_view_id=anchor.view_id,
                        resolved_view_id=resolved_view.view_id,
                    )
                )

    resolved_line = _statement_line(anchor_view)
    checks[f"{plan_diff.diff_id}.resolved_statement_line"] = resolved_line
    if int(anchor.statement_line or 0) > 0 and resolved_line > 0 and resolved_line != int(anchor.statement_line):
        issues.append(
            _issue(
                "statement_line_mismatch",
                "warning",
                "anchor.statement_line does not match the resolved target forest statement line.",
                diff_id=plan_diff.diff_id,
                anchor_statement_line=anchor.statement_line,
                resolved_statement_line=resolved_line,
            )
        )
    return issues


def validate_plan_candidate(
    phase1_result: StructuralPhase1Result,
    candidate: InjectionPlanCandidate,
) -> PlanValidationResult:
    issues: list[PlanValidationIssue] = []
    checks: dict[str, Any] = {}

    checks["single_method_only"] = (
        candidate.target_handle.instance_id == phase1_result.target_handle.instance_id
        and candidate.target_handle.method_target_id == phase1_result.target_handle.method_target_id
    )
    if not checks["single_method_only"]:
        issues.append(
            _issue(
                "cross_method_scope",
                "error",
                "Plan target does not match the Phase 1 target handle.",
                plan_instance_id=candidate.target_handle.instance_id,
                plan_method_target_id=candidate.target_handle.method_target_id,
                phase1_instance_id=phase1_result.target_handle.instance_id,
                phase1_method_target_id=phase1_result.target_handle.method_target_id,
            )
        )

    checks["diffs_present"] = bool(candidate.diffs)
    if not candidate.diffs:
        issues.append(
            _issue(
                "missing_diffs",
                "error",
                "Plan candidate is missing diffs.",
            )
        )

    checks["behavior_delta_present"] = candidate.behavior_delta is not None
    if candidate.behavior_delta is None:
        issues.append(
            _issue(
                "missing_behavior_delta",
                "warning",
                "Plan candidate is missing behavior_delta.",
            )
        )

    seen_diff_ids: set[str] = set()
    seen_anchors: set[tuple[str, int, str]] = set()
    completed_diffs: list[PlanDiff] = []
    for plan_diff in candidate.diffs:
        if plan_diff.diff_id in seen_diff_ids:
            issues.append(
                _issue(
                    "duplicate_diff_id",
                    "error",
                    "Plan contains duplicate diff_id values.",
                    diff_id=plan_diff.diff_id,
                )
            )
            continue
        seen_diff_ids.add(plan_diff.diff_id)

        anchor_key = (
            str(plan_diff.anchor.view_id or ""),
            int(plan_diff.anchor.statement_ordinal or 0),
            str(plan_diff.anchor.anchor_sig or ""),
        )
        if anchor_key in seen_anchors:
            issues.append(
                _issue(
                    "duplicate_anchor_binding",
                    "warning",
                    "Multiple diff blocks target the same anchor location.",
                    diff_id=plan_diff.diff_id,
                    anchor_view_id=plan_diff.anchor.view_id,
                )
            )
        seen_anchors.add(anchor_key)

        if not str(plan_diff.before):
            issues.append(
                _issue(
                    "missing_before_text",
                    "error",
                    "Diff block is missing before text.",
                    diff_id=plan_diff.diff_id,
                )
            )
        if str(plan_diff.before) == str(plan_diff.after):
            issues.append(
                _issue(
                    "no_op_diff",
                    "error",
                    "Diff block does not change the source text.",
                    diff_id=plan_diff.diff_id,
                )
            )

        issues.extend(_validate_anchor(phase1_result, plan_diff, checks=checks))

        compile_issues = compile_aware_plan_issues(
            before=plan_diff.before,
            after=plan_diff.after,
            method_source=phase1_result.target_handle.method_source,
            diff_id=plan_diff.diff_id,
        )
        checks[f"{plan_diff.diff_id}.compile_aware_issue_count"] = len(compile_issues)
        for compile_issue in compile_issues:
            issues.append(
                _issue(
                    compile_issue.code,
                    compile_issue.severity,
                    compile_issue.message,
                    **compile_issue.details,
                )
            )
        completed_diffs.append(plan_diff)

    method_line_count = _method_line_count(phase1_result)
    checks["target_method_line_count"] = method_line_count
    for plan_diff in candidate.diffs:
        statement_line = int(plan_diff.anchor.statement_line or 0)
        if statement_line > 0 and method_line_count > 0:
            in_bounds = 1 <= statement_line <= method_line_count
            checks[f"{plan_diff.diff_id}.statement_line_in_bounds"] = in_bounds
            if not in_bounds:
                issues.append(
                    _issue(
                        "statement_line_out_of_bounds",
                        "error",
                        "Anchor statement line falls outside the target method source.",
                        diff_id=plan_diff.diff_id,
                        statement_line=statement_line,
                        target_method_line_count=method_line_count,
                    )
                )

    status = "failed" if any(issue.severity == "error" for issue in issues) else "passed"
    return PlanValidationResult(
        plan_id=candidate.plan_id,
        status=status,
        issues=issues,
        checks=checks,
    )

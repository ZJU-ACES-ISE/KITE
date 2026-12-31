from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any

from units_library.forest_builder import (
    build_anchor_sig,
    build_expression_local_forest,
    build_single_pending_forest,
    build_statement_local_forest,
    canonicalize_forest,
    collect_statement_contexts,
    first_body_statement,
    is_control_header_node,
    is_expression_center_node,
    iter_nodes,
    jt,
    label_for_node,
    parse_wrapped_method,
)
from units_library.forest_types import ForestRecord

from .structural_types import TargetForestView
from .types import TargetHandle, compact_ws


DEFAULT_STATEMENT_RULE_WEIGHTS = {
    "control_header": 3.0,
    "return_or_throw": 2.4,
    "loop_or_switch": 1.8,
    "null_check": 2.1,
    "boundary_condition": 1.6,
    "method_call": 1.1,
    "assignment": 0.8,
    "assigned_call": 1.2,
    "type_guard": 1.2,
    "safety_or_concurrency": 1.7,
}

DEFAULT_EXPRESSION_RULE_WEIGHTS = {
    "assignment_expr": 1.6,
    "call_expr": 1.4,
    "binary_expr": 1.2,
    "null_sensitive": 1.5,
    "boundary_expr": 1.1,
    "type_guard": 1.0,
    "constructor_expr": 0.9,
}


@dataclass(slots=True)
class TargetForestConfig:
    max_statement_views: int = 40
    max_expression_views: int = 8
    max_total_views: int = 56
    max_guard_body_views: int = 16
    include_method_decl_view: bool = True
    statement_rule_weights: dict[str, float] = field(default_factory=lambda: dict(DEFAULT_STATEMENT_RULE_WEIGHTS))
    expression_rule_weights: dict[str, float] = field(default_factory=lambda: dict(DEFAULT_EXPRESSION_RULE_WEIGHTS))

    @classmethod
    def from_payload(cls, payload: dict[str, Any] | None = None) -> "TargetForestConfig":
        payload = dict(payload or {})
        defaults = cls()
        statement_rule_weights = dict(DEFAULT_STATEMENT_RULE_WEIGHTS)
        statement_rule_weights.update(
            {
                str(key): float(value)
                for key, value in dict(payload.get("statement_rule_weights") or {}).items()
            }
        )
        expression_rule_weights = dict(DEFAULT_EXPRESSION_RULE_WEIGHTS)
        expression_rule_weights.update(
            {
                str(key): float(value)
                for key, value in dict(payload.get("expression_rule_weights") or {}).items()
            }
        )
        return cls(
            max_statement_views=max(int(payload.get("max_statement_views") or defaults.max_statement_views), 0),
            max_expression_views=max(int(payload.get("max_expression_views") or defaults.max_expression_views), 0),
            max_total_views=max(int(payload.get("max_total_views") or defaults.max_total_views), 1),
            max_guard_body_views=max(int(payload.get("max_guard_body_views") or defaults.max_guard_body_views), 0),
            include_method_decl_view=bool(
                payload.get("include_method_decl_view", defaults.include_method_decl_view)
            ),
            statement_rule_weights=statement_rule_weights,
            expression_rule_weights=expression_rule_weights,
        )


def _forest_record_from_pending(
    view_id: str,
    pending_anchors: tuple[Any, ...],
    pending_relations: tuple[tuple[int, int, str], ...],
) -> ForestRecord | None:
    if not pending_anchors:
        return None
    anchor_records, relation_sigs, bucket_key, forest_sig = canonicalize_forest(
        pending_anchors,
        pending_relations,
    )
    return ForestRecord(
        forest_id=view_id,
        root_label="DUMMY_ROOT",
        anchors=anchor_records,
        relation_sigs=relation_sigs,
        bucket_key=bucket_key,
        forest_sig=forest_sig,
    )


def _statement_salience(statement: Any, config: TargetForestConfig) -> tuple[float, list[str], str]:
    label = label_for_node(statement)
    anchor_sig = build_anchor_sig(statement)
    reasons: list[str] = []
    score = 0.0
    weights = config.statement_rule_weights

    if is_control_header_node(statement):
        score += weights.get("control_header", 0.0)
        reasons.append("control_header")
    if label in {"ReturnStmt", "ThrowStmt", "BreakStmt", "ContinueStmt"}:
        score += weights.get("return_or_throw", 0.0)
        reasons.append("terminal_stmt")
    if label in {"WhileStmt", "DoStmt", "ForStmt", "SwitchStmt"}:
        score += weights.get("loop_or_switch", 0.0)
        reasons.append("loop_or_switch")
    if "NULL" in anchor_sig and ("BIN_EQ" in anchor_sig or "BIN_NE" in anchor_sig):
        score += weights.get("null_check", 0.0)
        reasons.append("null_check")
    if any(token in anchor_sig for token in ("BIN_LT", "BIN_LE", "BIN_GT", "BIN_GE")):
        score += weights.get("boundary_condition", 0.0)
        reasons.append("boundary_condition")
    if "Call$arity=" in anchor_sig:
        score += weights.get("method_call", 0.0)
        reasons.append("method_call")
    if "Assign_" in anchor_sig:
        score += weights.get("assignment", 0.0)
        reasons.append("assignment")
    if label == "VarDecl" and "Call$arity=" in anchor_sig:
        score += weights.get("assigned_call", 0.0)
        reasons.append("assigned_call")
    if "InstanceOf" in anchor_sig or "Cast(" in anchor_sig:
        score += weights.get("type_guard", 0.0)
        reasons.append("type_guard")
    if label in {"TryStmt", "SynchronizedStmt"}:
        score += weights.get("safety_or_concurrency", 0.0)
        reasons.append("safety_or_concurrency")

    return score, sorted(set(reasons)), f"{label}::{anchor_sig}"


def _expression_salience(expression_node: Any, config: TargetForestConfig) -> tuple[float, list[str], str]:
    label = label_for_node(expression_node)
    anchor_sig = build_anchor_sig(expression_node)
    reasons: list[str] = []
    score = 0.0
    weights = config.expression_rule_weights

    if label.startswith("Assign_"):
        score += weights.get("assignment_expr", 0.0)
        reasons.append("assignment_expr")
    if label.startswith("Call$arity="):
        score += weights.get("call_expr", 0.0)
        reasons.append("call_expr")
    if label.startswith("BIN_"):
        score += weights.get("binary_expr", 0.0)
        reasons.append("binary_expr")
    if "NULL" in anchor_sig:
        score += weights.get("null_sensitive", 0.0)
        reasons.append("null_sensitive")
    if any(token in anchor_sig for token in ("BIN_LT", "BIN_LE", "BIN_GT", "BIN_GE")):
        score += weights.get("boundary_expr", 0.0)
        reasons.append("boundary_expr")
    if "InstanceOf" in anchor_sig or "Cast(" in anchor_sig:
        score += weights.get("type_guard", 0.0)
        reasons.append("type_guard")
    if label.startswith("New$arity="):
        score += weights.get("constructor_expr", 0.0)
        reasons.append("constructor_expr")
    return score, sorted(set(reasons)), f"{label}::{anchor_sig}"


def _statement_position(statement: Any) -> tuple[int, int]:
    position = getattr(statement, "position", None)
    if position is None:
        return (10**9, 0)
    return (int(getattr(position, "line", 0) or 0), int(getattr(position, "column", 0) or 0))


def _source_line_text(method_source: str, line_number: int) -> str:
    if not method_source:
        return ""
    if line_number <= 0:
        return ""
    lines = method_source.split("\n")
    if line_number > len(lines):
        return ""
    return lines[line_number - 1].strip()


def _trim_views(views: list[TargetForestView], config: TargetForestConfig) -> list[TargetForestView]:
    if len(views) <= config.max_total_views:
        return views
    method_views = [view for view in views if view.view_kind == "method_decl"]
    other_views = [view for view in views if view.view_kind != "method_decl"]
    other_views.sort(
        key=lambda item: (
            -float(item.salience_score),
            item.view_kind,
            item.view_id,
        )
    )
    capacity = max(config.max_total_views - len(method_views), 0)
    trimmed = method_views[:1] + other_views[:capacity]
    trimmed.sort(key=lambda item: item.view_id)
    return trimmed


def _clean_target_method_source(method_source: str) -> str:
    normalized = str(method_source or "").replace("\r\n", "\n").replace("\r", "\n")
    previous = None
    while previous != normalized:
        previous = normalized
        normalized = re.sub(r"^\s*/\*.*?\*/\s*", "", normalized, count=1, flags=re.DOTALL)
        normalized = re.sub(r"^\s*//[^\n]*(?:\n|$)", "", normalized, count=1)
    lines = normalized.split("\n")
    cleaned: list[str] = []
    started = False
    for line in lines:
        stripped = line.strip()
        if not started:
            if not stripped:
                continue
            if stripped.startswith(("*", "/*", "*/")):
                continue
            started = True
        cleaned.append(line)
    return "\n".join(cleaned).strip()


def enumerate_target_forests(
    target_handle: TargetHandle,
    *,
    config: TargetForestConfig | dict[str, Any] | None = None,
) -> list[TargetForestView]:
    resolved_config = config if isinstance(config, TargetForestConfig) else TargetForestConfig.from_payload(config)
    normalized_method_source = _clean_target_method_source(target_handle.method_source)
    method_decl, parse_error = parse_wrapped_method(
        normalized_method_source,
        target_handle.class_name,
        target_handle.method_signature,
    )
    if method_decl is None:
        raise ValueError(f"target_method_parse_failed:{parse_error or 'unknown'}")

    views: list[TargetForestView] = []
    seen_forest_sigs: set[str] = set()
    method_line_count = max(len(normalized_method_source.split("\n")) if normalized_method_source else 0, 1)

    def register_view(
        *,
        view_kind: str,
        salience_score: float,
        trigger_reasons: list[str],
        source_summary: str,
        pending_anchors: tuple[Any, ...],
        pending_relations: tuple[tuple[int, int, str], ...],
        build_meta: dict[str, Any],
    ) -> None:
        view_index = len(views)
        view_id = f"{target_handle.method_target_id}::view::{view_kind}::{view_index:03d}"
        forest = _forest_record_from_pending(view_id, pending_anchors, pending_relations)
        if forest is None:
            return
        if forest.forest_sig in seen_forest_sigs:
            return
        seen_forest_sigs.add(forest.forest_sig)
        views.append(
            TargetForestView(
                view_id=view_id,
                view_kind=view_kind,
                salience_score=round(float(salience_score), 4),
                trigger_reasons=sorted(set(trigger_reasons)),
                forest=forest,
                source_summary=source_summary,
                build_meta=dict(build_meta),
            )
        )

    if resolved_config.include_method_decl_view:
        pending_anchors, pending_relations = build_single_pending_forest(method_decl)
        register_view(
            view_kind="method_decl",
            salience_score=1.0,
            trigger_reasons=["method_fallback"],
            source_summary=compact_ws(target_handle.method_signature),
            pending_anchors=pending_anchors,
            pending_relations=pending_relations,
            build_meta={
                "view_kind": "method_decl",
                "source": "full_method",
                "statement_line": 1,
                "method_start_line": 1,
                "method_end_line": method_line_count,
            },
        )

    statement_contexts = collect_statement_contexts(method_decl)
    statement_candidates: list[tuple[float, tuple[int, int], Any, list[str], str]] = []
    for context in statement_contexts.values():
        score, reasons, source_summary = _statement_salience(context.statement, resolved_config)
        if score <= 0:
            continue
        statement_candidates.append((score, _statement_position(context.statement), context.statement, reasons, source_summary))
    statement_candidates.sort(key=lambda item: (-float(item[0]), item[1], item[4]))
    statement_candidates = statement_candidates[: resolved_config.max_statement_views]
    selected_statement_ids = {id(item[2]) for item in statement_candidates}
    if len(statement_candidates) < resolved_config.max_statement_views:
        coverage_candidates = sorted(
            (
                (_statement_position(context.statement), context.statement)
                for context in statement_contexts.values()
                if id(context.statement) not in selected_statement_ids
            ),
            key=lambda item: item[0],
        )
        for position, statement in coverage_candidates:
            if len(statement_candidates) >= resolved_config.max_statement_views:
                break
            statement_candidates.append(
                (
                    0.25,
                    position,
                    statement,
                    ["coverage_backfill"],
                    f"{label_for_node(statement)}::{build_anchor_sig(statement)}",
                )
            )
            selected_statement_ids.add(id(statement))

    guard_body_candidates: list[tuple[float, tuple[int, int], Any, list[str], str]] = []
    if resolved_config.max_guard_body_views > 0:
        seen_guard_body_ids: set[int] = set(selected_statement_ids)
        for parent_score, _position, statement, reasons, _source_summary in statement_candidates:
            if not is_control_header_node(statement):
                continue
            body_statement = first_body_statement(statement)
            if body_statement is None:
                continue
            body_id = id(body_statement)
            if body_id in seen_guard_body_ids:
                continue
            body_score, body_reasons, body_source_summary = _statement_salience(body_statement, resolved_config)
            promoted_score = max(float(body_score), max(float(parent_score) - 0.25, 0.35))
            guard_body_candidates.append(
                (
                    promoted_score,
                    _statement_position(body_statement),
                    body_statement,
                    sorted(set(body_reasons + ["body_of_salient_guard"] + reasons)),
                    body_source_summary,
                )
            )
            seen_guard_body_ids.add(body_id)
        guard_body_candidates.sort(key=lambda item: (-float(item[0]), item[1], item[4]))
        guard_body_candidates = guard_body_candidates[: resolved_config.max_guard_body_views]
        statement_candidates.extend(guard_body_candidates)

    for score, _position, statement, reasons, source_summary in statement_candidates:
        pending_anchors, pending_relations = build_statement_local_forest(statement_contexts, (statement,))
        source_kind = "guard_body_expansion" if "body_of_salient_guard" in reasons else "salience_prefilter"
        register_view(
            view_kind="statement_centered",
            salience_score=score,
            trigger_reasons=reasons,
            source_summary=source_summary,
            pending_anchors=pending_anchors,
            pending_relations=pending_relations,
            build_meta={
                "view_kind": "statement_centered",
                "source": source_kind,
                "statement_label": label_for_node(statement),
                "anchor_sig": build_anchor_sig(statement),
                "statement_line": _statement_position(statement)[0],
                "method_start_line": 1,
                "method_end_line": method_line_count,
                "source_line_text": _source_line_text(normalized_method_source, _statement_position(statement)[0]),
            },
        )

    expression_candidates: list[tuple[float, tuple[int, int], Any, Any, list[str], str]] = []
    seen_expression_ids: set[int] = set()
    for context in statement_contexts.values():
        for node in iter_nodes(context.statement):
            if not is_expression_center_node(node):
                continue
            if id(node) in seen_expression_ids:
                continue
            seen_expression_ids.add(id(node))
            score, reasons, source_summary = _expression_salience(node, resolved_config)
            if score <= 0:
                continue
            expression_candidates.append((score, _statement_position(context.statement), node, context, reasons, source_summary))
    expression_candidates.sort(key=lambda item: (-float(item[0]), item[1], item[5]))
    expression_candidates = expression_candidates[: resolved_config.max_expression_views]

    for score, _position, expression_node, context, reasons, source_summary in expression_candidates:
        pending_anchors, pending_relations = build_expression_local_forest(context, expression_node)
        register_view(
            view_kind="expression_centered",
            salience_score=score,
            trigger_reasons=reasons,
            source_summary=source_summary,
            pending_anchors=pending_anchors,
            pending_relations=pending_relations,
            build_meta={
                "view_kind": "expression_centered",
                "source": "salience_prefilter",
                "statement_label": label_for_node(context.statement),
                "anchor_sig": build_anchor_sig(expression_node),
                "statement_line": _statement_position(context.statement)[0],
                "method_start_line": 1,
                "method_end_line": method_line_count,
                "source_line_text": _source_line_text(normalized_method_source, _statement_position(context.statement)[0]),
            },
        )

    views = _trim_views(views, resolved_config)
    views.sort(key=lambda item: item.view_id)
    return views

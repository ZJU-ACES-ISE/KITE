from __future__ import annotations

import hashlib
import re
from typing import Any

from .types import ContextItem, Hypothesis, TargetHandle, compact_ws, unique_list


def _stable_id(prefix: str, *parts: Any) -> str:
    material = "||".join(compact_ws(str(part)) for part in parts if part is not None)
    digest = hashlib.sha1(material.encode("utf-8")).hexdigest()[:12]
    return f"{prefix}:{digest}"


def _method_signals(target_handle: TargetHandle) -> set[str]:
    text = f"{target_handle.method_signature}\n{target_handle.method_source}".lower()
    signals: set[str] = set()
    if "if (" in text or "switch" in text:
        signals.add("branching")
    if "for (" in text or "while (" in text or "iterator" in text:
        signals.add("looping")
    if "null" in text:
        signals.add("null_handling")
    if "catch (" in text or "throw " in text or "exception" in text:
        signals.add("exception")
    if any(token in text for token in ("token", "parse", "option", "arg", "substring", "char", "string")):
        signals.add("string_or_parsing")
    if any(token in text for token in ("add(", "remove(", "clear(", "put(", "set", "current")):
        signals.add("state_update")
    if "return " in text:
        signals.add("return_contract")
    return signals


def _related_context_labels(context_items: list[ContextItem], role: str, limit: int = 3) -> list[str]:
    result: list[str] = []
    for item in context_items:
        if item.role != role:
            continue
        label = item.short_label()
        if label in result:
            continue
        result.append(label)
        if len(result) >= max(int(limit), 0):
            break
    return result


def _supporting_context_ids(context_items: list[ContextItem], roles: set[str], limit: int = 4) -> list[str]:
    result: list[str] = []
    for item in context_items:
        if item.role not in roles:
            continue
        context_id = item.context_id or item.symbol_id
        if not context_id or context_id in result:
            continue
        result.append(context_id)
        if len(result) >= max(int(limit), 0):
            break
    return result


def _hypothesis_templates(target_handle: TargetHandle, context_items: list[ContextItem]) -> list[dict[str, Any]]:
    signals = _method_signals(target_handle)
    same_class_labels = _related_context_labels(context_items, "sibling_method")
    test_labels = _related_context_labels(context_items, "relevant_test")
    readme_labels = _related_context_labels(context_items, "readme_text", limit=1)

    templates: list[dict[str, Any]] = []

    if signals & {"branching", "string_or_parsing", "return_contract"}:
        templates.append(
            {
                "family_tags": ["boundary_guard", "condition_logic"],
                "confidence": 0.82,
                "summary": "Weaken a local guard or branch condition in the target method.",
                "bug_mechanism_summary": (
                    f"The target method likely depends on a small branch or boundary guard to classify, parse, or route inputs. "
                    f"A subtle condition weakening in {target_handle.method_signature} can preserve compilation while changing behavior on edge-case inputs."
                ),
                "injection_intent_summary": (
                    "Drop or loosen one conjunct, invert a local boolean check, or broaden a token/option parsing branch "
                    "so the method accepts or routes cases that the fixed implementation should reject."
                ),
                "rationale": (
                    f"Method-level signals show branching/parsing logic. Same-class context: {', '.join(same_class_labels) or 'none'}. "
                    f"Observed tests: {', '.join(test_labels[:3]) or 'none'}."
                ),
                "supporting_context_ids": _supporting_context_ids(context_items, {"sibling_method", "relevant_test"}),
            }
        )

    if signals & {"state_update", "string_or_parsing", "looping"}:
        templates.append(
            {
                "family_tags": ["state_update", "order_of_operations"],
                "confidence": 0.77,
                "summary": "Reorder or omit a local state update around the main processing path.",
                "bug_mechanism_summary": (
                    f"The target method appears to mutate intermediate parser or collection state while processing inputs. "
                    f"An update-order mistake in {target_handle.method_signature} can leave stale state or skip a required reset."
                ),
                "injection_intent_summary": (
                    "Move one assignment/reset later, remove an initialization step, or let state mutation happen only on a partial path "
                    "so later logic observes stale or incomplete method-local state."
                ),
                "rationale": (
                    f"Target code shows stateful operations, and same-class helpers such as {', '.join(same_class_labels[:2]) or 'neighboring methods'} "
                    "suggest coordination between local mutation and downstream handling."
                ),
                "supporting_context_ids": _supporting_context_ids(context_items, {"sibling_method"}),
            }
        )

    if signals & {"looping", "string_or_parsing"}:
        templates.append(
            {
                "family_tags": ["iteration_progress", "token_expansion"],
                "confidence": 0.74,
                "summary": "Break token iteration or element expansion in a non-obvious path.",
                "bug_mechanism_summary": (
                    f"The method appears to iterate through structured input and expand or consume tokens incrementally. "
                    f"A small iteration-progress mistake can duplicate, skip, or prematurely stop processing."
                ),
                "injection_intent_summary": (
                    "Alter the path that bursts, consumes, or appends elements so an edge-case token is skipped, duplicated, "
                    "or causes processing to stop too early."
                ),
                "rationale": (
                    f"Looping/parsing signals are strong in the target method. Tests like {', '.join(test_labels[:2]) or 'existing regression tests'} "
                    "are likely to observe malformed token handling."
                ),
                "supporting_context_ids": _supporting_context_ids(context_items, {"sibling_method", "relevant_test"}),
            }
        )

    if signals & {"null_handling", "exception", "return_contract"}:
        templates.append(
            {
                "family_tags": ["error_path", "early_return"],
                "confidence": 0.69,
                "summary": "Distort the method's exceptional or early-return path.",
                "bug_mechanism_summary": (
                    f"The fixed implementation likely protects one error path, special token, or early-return branch. "
                    f"A localized error-path mutation in {target_handle.method_signature} can preserve the happy path while breaking a narrow scenario."
                ),
                "injection_intent_summary": (
                    "Remove a null/exception guard, return too early, or bypass a fallback branch so a boundary scenario no longer reaches the intended handling path."
                ),
                "rationale": (
                    f"Method signals show null/exception/return handling. Documentation context: {', '.join(readme_labels) or 'none'}."
                ),
                "supporting_context_ids": _supporting_context_ids(context_items, {"relevant_test", "readme_text"}),
            }
        )

    if not templates:
        templates.append(
            {
                "family_tags": ["generic_local_behavior"],
                "confidence": 0.55,
                "summary": "Inject a small local behavioral divergence in the focus method.",
                "bug_mechanism_summary": (
                    f"Without extra structural clues, the safest assumption is that {target_handle.method_signature} contains a small local decision point "
                    "whose behavior can be made inconsistent with the fixed implementation."
                ),
                "injection_intent_summary": (
                    "Choose one localized expression, branch, or state update in the target method and mutate it in a way that keeps the method compilable "
                    "but changes observable behavior on a narrow scenario."
                ),
                "rationale": "Current fixed-only context is thin, so keep the hypothesis local and conservative.",
                "supporting_context_ids": _supporting_context_ids(context_items, {"sibling_method", "relevant_test", "readme_text"}),
            }
        )
    return templates


def build_hypotheses(
    target_handle: TargetHandle,
    accumulated_context: list[ContextItem],
    *,
    max_hypotheses: int = 4,
) -> list[Hypothesis]:
    templates = _hypothesis_templates(target_handle, accumulated_context)
    hypotheses: list[Hypothesis] = []
    for template in templates[: max(int(max_hypotheses), 1)]:
        bug_mechanism_summary = compact_ws(str(template.get("bug_mechanism_summary") or ""))
        injection_intent_summary = compact_ws(str(template.get("injection_intent_summary") or ""))
        summary = compact_ws(str(template.get("summary") or bug_mechanism_summary))
        family_tags = unique_list(template.get("family_tags") or [])
        supporting_context_ids = unique_list(template.get("supporting_context_ids") or [])
        hypothesis_id = _stable_id(
            "hyp",
            target_handle.instance_id,
            target_handle.method_target_id,
            summary,
            bug_mechanism_summary,
        )
        hypotheses.append(
            Hypothesis(
                hypothesis_id=hypothesis_id,
                summary=summary,
                bug_mechanism_summary=bug_mechanism_summary,
                injection_intent_summary=injection_intent_summary,
                rationale=compact_ws(str(template.get("rationale") or "")),
                confidence=round(float(template.get("confidence") or 0.0), 4),
                family_tags=family_tags,
                supporting_context_ids=supporting_context_ids,
            )
        )
    return hypotheses

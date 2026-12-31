from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from skill_library_v2.common import write_json
from support.frozen_method_target import java_callables
from support.method_level_mutation_scope import _signature_parts, _without_annotations

from .baseline_runner import _copy_workspace_seed
from .mutation_feedback import build_mutation_feedback
from .mutation_runner import run_mutation_analysis
from .types import MutationAnalysisResult, TesterCase


@dataclass(slots=True)
class MutationPreprocessResult:
    status: str
    workspace_dir: str = ""
    selector_candidates: list[str] = field(default_factory=list)
    primary_selector: str = ""
    selector_exclusions: list[dict[str, str]] = field(default_factory=list)
    selector_resolutions: list[dict[str, str]] = field(default_factory=list)
    mutation_result: dict[str, Any] = field(default_factory=dict)
    mutation_feedback: dict[str, Any] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "workspace_dir": self.workspace_dir,
            "selector_candidates": list(self.selector_candidates),
            "primary_selector": self.primary_selector,
            "selector_exclusions": list(self.selector_exclusions),
            "selector_resolutions": list(self.selector_resolutions),
            "mutation_result": dict(self.mutation_result),
            "mutation_feedback": dict(self.mutation_feedback),
            "notes": list(self.notes),
        }


def mutgen_measurement_unavailable_reason(result: Any) -> str:
    payload = result.to_dict() if hasattr(result, "to_dict") else dict(result or {})
    if isinstance(payload.get("mutation_result"), dict):
        payload = payload["mutation_result"]
    if str(payload.get("status") or "") == "passed":
        return ""
    notes = {str(note or "") for note in list(payload.get("notes") or [])}
    diagnostics = dict(payload.get("scope_diagnostics") or {})
    selector_measurements = list(diagnostics.get("selector_measurements") or [])
    has_passed_measurement_gate = any(
        str(item.get("gate_status") or "") == "passed"
        for item in selector_measurements
        if isinstance(item, dict)
    )
    if "mutation_gate_passed_but_no_measurement_artifacts" in notes:
        return "mutation_gate_passed_but_no_measurement_artifacts"
    if has_passed_measurement_gate and "mutation_target_scope_unmatched_measurement_invalid" in notes:
        return "mutation_target_scope_unmatched_measurement_invalid"
    if has_passed_measurement_gate and "summary_csv_missing_or_unparseable" in notes:
        return "summary_csv_missing_or_unparseable_after_mutation_gate_passed"
    if "mutant_generation_failed" in notes:
        workspace_dir = str(payload.get("workspace_dir") or "").strip()
        mutation_log = Path(workspace_dir) / ".bugforge_method_mutate.log" if workspace_dir else None
        if mutation_log is not None:
            try:
                with mutation_log.open(encoding="utf-8", errors="replace") as handle:
                    if any("code too large" in line.lower() for line in handle):
                        return "major_mutant_generation_code_too_large"
            except OSError:
                pass
    return ""


def _extract_selector_from_test_item(item: Any) -> str:
    class_name = str(getattr(item, "class_name", "") or "").strip()
    method_signature = str(getattr(item, "method_signature", "") or "").strip()
    if not class_name:
        return ""
    method_name, _params = _signature_parts(method_signature)
    return f"{class_name}::{method_name}" if method_name else class_name


def _non_test_method_reason(item: Any) -> str:
    signature = str(getattr(item, "method_signature", "") or "").strip()
    name, params = _signature_parts(signature)
    if not name:
        return ""
    declaration = _without_annotations(signature).split("(", 1)[0].strip()
    if re.search(r"\b(?:private|protected|static)\b", declaration):
        return "not_a_junit_instance_test"
    if params.strip():
        return "junit_test_method_has_parameters"
    if not re.search(r"\bvoid\s+" + re.escape(name) + r"$", declaration):
        return "junit_test_method_not_void"
    return ""


def _resolve_related_test_selector(
    item: Any,
    *,
    workspace: Path | None,
    source_cache: dict[Path, list[dict[str, Any]]],
    resolutions: list[dict[str, str]] | None,
) -> str:
    original = _extract_selector_from_test_item(item)
    file_path = str(getattr(item, "file_path", "") or "").strip()
    if workspace is None or not file_path or "::" not in original:
        return original
    source = workspace / file_path
    if not source.is_file():
        raise ValueError(f"mutgen_test_source_missing:{file_path}")
    if source not in source_cache:
        try:
            source_cache[source] = java_callables(
                source.read_text(encoding="utf-8-sig"), file_path
            )
        except Exception as exc:
            raise ValueError(f"mutgen_test_source_parse_failed:{file_path}") from exc
    method_name = original.split("::", 1)[1]
    matches = [
        row for row in source_cache[source]
        if row["callable_identity"] == ["method", method_name, []]
    ]
    start = int(getattr(item, "start_line", 0) or 0)
    end = int(getattr(item, "end_line", 0) or start)
    if start > 0 and end >= start:
        matches = [
            row for row in matches
            if row["start_line"] <= end and row["end_line"] >= start
        ]
    if len(matches) != 1:
        raise ValueError(
            f"mutgen_test_owner_match_count:{len(matches)}:{file_path}:{method_name}:{start}"
        )
    match = matches[0]
    package = match["class_name"].rpartition(".")[0]
    declaring = match["declaring_class_name"]
    local_name = declaring[len(package) + 1:] if package else declaring
    binary_owner = (package + "." if package else "") + local_name.replace(".", "$")
    resolved = f"{binary_owner}::{method_name}"
    if resolved != original and resolutions is not None:
        resolutions.append({
            "original_selector": original, "resolved_selector": resolved,
            "file_path": file_path, "method_start_line": str(match["start_line"]),
            "resolution": "java_source_method_owner",
        })
    return resolved


def build_mutgen_r0_selector_candidates(
    tester_case: TesterCase, *, exclusions: list[dict[str, str]] | None = None,
    resolutions: list[dict[str, str]] | None = None,
) -> list[str]:
    selectors: list[str] = []
    seen: set[str] = set()
    fixed_workspace = str(getattr(tester_case, "fixed_workspace_dir", "") or "").strip()
    workspace = Path(fixed_workspace) if fixed_workspace else None
    source_cache: dict[Path, list[dict[str, Any]]] = {}
    for item in list(tester_case.related_tests or []):
        selector = _extract_selector_from_test_item(item)
        reason = _non_test_method_reason(item)
        if reason:
            if exclusions is not None:
                exclusions.append({"selector": selector, "reason": reason,
                                   "method_signature": str(getattr(item, "method_signature", "") or "")})
            continue
        selector = _resolve_related_test_selector(
            item, workspace=workspace, source_cache=source_cache,
            resolutions=resolutions,
        )
        if selector and selector not in seen:
            selectors.append(selector)
            seen.add(selector)
    # Related test files can contain private helpers; only runnable methods
    # participate in preprocessing. Execution failures remain hard failures.
    return selectors


def run_mutgen_preprocessing(
    tester_case: TesterCase,
    *,
    preprocess_dir: str | Path,
    config_path: str | None = None,
    workspace_root: str | Path | None = None,
    top_k_live: int = 8,
    mutation_reuse_mode: str = 'fresh',
) -> tuple[MutationPreprocessResult, Path]:
    preprocess_root = Path(preprocess_dir)
    preprocess_root.mkdir(parents=True, exist_ok=True)
    selector_exclusions: list[dict[str, str]] = []
    selector_resolutions: list[dict[str, str]] = []
    selector_candidates = build_mutgen_r0_selector_candidates(
        tester_case, exclusions=selector_exclusions, resolutions=selector_resolutions
    )
    workspace_dir = (
        Path(workspace_root).expanduser().resolve() / "mutgen" / "preprocess_workspace"
        if workspace_root else preprocess_root / "workspace"
    )
    _copy_workspace_seed(tester_case.fixed_workspace_dir, workspace_dir)

    primary_selector = str(selector_candidates[0] if selector_candidates else "").strip()
    mutation_result = run_mutation_analysis(
        workspace_dir=workspace_dir,
        test_selector=primary_selector,
        selector_candidates=selector_candidates,
        config_path=config_path,
        top_k_live=top_k_live,
        target_handle=tester_case.target_handle,
        mutation_reuse_mode=mutation_reuse_mode,
    )
    mutation_feedback = build_mutation_feedback(mutation_result, top_k=top_k_live)
    measurement_unavailable_reason = mutgen_measurement_unavailable_reason(mutation_result)
    mutation_result_payload = mutation_result.to_dict()
    if measurement_unavailable_reason:
        mutation_result_payload["analysis_status"] = str(mutation_result_payload.get("status") or "failed")
        mutation_result_payload["status"] = "measurement_unavailable"
        mutation_result_payload["mutation_score_covered"] = None
        mutation_result_payload["mutation_score_generated"] = None
        mutation_feedback = dict(mutation_feedback)
        mutation_feedback["status"] = "measurement_unavailable"
        mutation_feedback["mutation_score"] = None
        mutation_feedback["mutation_score_generated"] = None
    payload = MutationPreprocessResult(
        status=(
            "measurement_unavailable"
            if measurement_unavailable_reason
            else str(mutation_result.status or "failed")
        ),
        workspace_dir=str(workspace_dir),
        selector_candidates=selector_candidates,
        selector_exclusions=selector_exclusions,
        selector_resolutions=selector_resolutions,
        primary_selector=str(mutation_result.target_test_selector or primary_selector),
        mutation_result=mutation_result_payload,
        mutation_feedback=mutation_feedback,
        notes=[
            *list(mutation_result.notes or []),
            *([f"mutation_score_unavailable:{measurement_unavailable_reason}"]
              if measurement_unavailable_reason else []),
        ],
    )
    result_path = preprocess_root / "mutation_preprocess_result.json"
    write_json(result_path, payload.to_dict())
    write_json(preprocess_root / "mutation_feedback.json", mutation_feedback)
    write_json(preprocess_root / "mutation_result.json", mutation_result_payload)
    if mutation_result.status != "passed":
        if measurement_unavailable_reason:
            return payload, result_path
        raise RuntimeError(f"mutgen_preprocess_mutation_failed:{mutation_result.status}:{result_path}")
    return payload, result_path

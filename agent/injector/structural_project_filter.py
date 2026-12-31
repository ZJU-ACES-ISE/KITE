"""Project identities and retrieval evidence for the current Defects4J case."""
from __future__ import annotations

import json
import re
from dataclasses import replace
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable

from .knowledge_paths import AST_UNITS, SOURCES

POLICY = "project_exclusion.cross_project_evidence.v2"
_PROJECTS = {
    "accumulo": "apache/accumulo", "camel": "apache/camel",
    "commons-math": "apache/commons-math", "flink": "apache/flink",
    "jackrabbit-oak": "apache/jackrabbit-oak",
    "logging-log4j2": "apache/logging-log4j2", "maven": "apache/maven",
    "wicket": "apache/wicket", "cli": "apache/commons-cli",
    "compress": "apache/commons-compress", "csv": "apache/commons-csv",
    "jacksondatabind": "fasterxml/jackson-databind", "jsoup": "jhy/jsoup",
    "math": "apache/commons-math",
}
_ALIASES = dict(_PROJECTS)
for _repo in set(_PROJECTS.values()):
    _owner, _name = _repo.split("/")
    for _alias in (_repo, _name, _owner + "-" + _name, _owner + "_" + _name,
                   "bugs-dot-jar/" + _name):
        _ALIASES[_alias] = _repo


def _repo_token(value: str) -> str:
    token = str(value or "").strip().lower().rstrip("/")
    match = re.search(r"github\.com[/:]([^/]+/[^/#?]+)", token)
    if match:
        token = match.group(1)
    token = re.sub(r"\.git$", "", token)
    if re.fullmatch(r"fasterxml-jackson-databind-\d+-\d+", token):
        return "fasterxml/jackson-databind"
    return _ALIASES.get(token, token)


@lru_cache(maxsize=1)
def _library_project_aliases() -> dict[str, str]:
    """Resolve unambiguous aliases from the source table."""
    path = SOURCES
    candidates: dict[str, set[str]] = {}
    if path.is_file():
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                if not line.strip():
                    continue
                record = json.loads(line)
                project = _repo_token(record.get("project_id") or "")
                repo = _repo_token(record.get("source_repo_url") or project)
                if not project or not repo:
                    continue
                for alias in (project, repo, repo.replace("/", "-"), repo.replace("/", "_")):
                    candidates.setdefault(alias, set()).add(repo)
    # Ambiguous aliases are never guessed. Explicit benchmark aliases take priority.
    return {alias: next(iter(repos)) for alias, repos in candidates.items()
            if len(repos) == 1 and alias not in _ALIASES}


def canonical_project(value: str) -> str:
    token = _repo_token(value)
    return _ALIASES.get(token, _library_project_aliases().get(token, token))


def normalize_excluded_projects(values: str | Iterable[str] | None) -> tuple[str, ...]:
    if not values:
        return ()
    entries = [values] if isinstance(values, str) else values
    projects = set()
    for entry in entries:
        for token in str(entry).split(","):
            if not token.strip():
                raise ValueError("empty_structural_excluded_project")
            project = canonical_project(token)
            if not project:
                raise ValueError("empty_structural_excluded_project")
            projects.add(project)
    return tuple(sorted(projects))


@lru_cache(maxsize=8)
def _unit_project_index(path: Path) -> dict[str, dict[str, Any]]:
    if not path.is_file():
        return {}
    records = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                record = json.loads(line)
                records[str(record.get("unit_id") or "")] = {
                    key: record.get(key) for key in ("project_id", "source_instance_id", "source_repo_url")
                }
    return records


def default_unit_projects_path() -> Path:
    return AST_UNITS


def filter_unit_records(
    records: list[dict[str, Any]], excluded_projects: str | Iterable[str],
    *, ast_bug_units_path: str | Path | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    excluded = normalize_excluded_projects(excluded_projects)
    if not excluded:
        return records, {}
    kept, removed = [], []
    fallback = None
    for record in records:
        project = str(record.get("project_id") or "").strip()
        source = str(record.get("source_instance_id") or "")
        if not project:
            if fallback is None:
                fallback = _unit_project_index(Path(ast_bug_units_path) if ast_bug_units_path
                                              else default_unit_projects_path())
            metadata = fallback.get(str(record.get("unit_id") or ""), {})
            project = str(metadata.get("project_id") or "").strip()
            source = source or str(metadata.get("source_instance_id") or "")
        if not project and ":" in source:
            parts = source.split(":", 2)
            project = parts[1] if len(parts) > 1 else ""
        canonical = canonical_project(project) if project else ""
        if not canonical or canonical in excluded:
            removed.append({
                "unit_id": str(record.get("unit_id") or ""),
                "skill_id": str(record.get("skill_id") or ""),
                "source_project": canonical,
                "reason": "excluded_project" if canonical else "unresolved_unit_project",
            })
        else:
            kept.append(record)
    return kept, {
        "policy": POLICY, "excluded_projects": list(excluded),
        "input_unit_count": len(records), "eligible_unit_count": len(kept),
        "excluded_unit_count": len(removed), "excluded_units": removed,
    }


def refilter_phase1(
    phase1_result, excluded_projects, *, structure_index_path=None,
    units_forest_path=None, config_path=None,
):
    """Rebuild structural recall from stored target views, without target/LLM work."""
    excluded = normalize_excluded_projects(excluded_projects)
    if not excluded:
        return phase1_result
    options = dict(phase1_result.options or {})
    prior = dict(options.get("structural_project_filter") or {})
    if (prior.get("policy") == POLICY
            and tuple(prior.get("excluded_projects") or []) == excluded):
        return phase1_result
    from .unit_recall import recall_top_units
    from .unit_recall_store import UnitRecallStore
    if phase1_result.top_units_raw and not phase1_result.target_forests:
        raise ValueError("structural_project_filter_requires_phase1_target_forests")
    store = UnitRecallStore(
        structure_index_path=structure_index_path, units_forest_path=units_forest_path,
        structural_exclude_projects=excluded,
    )
    raw, diversified, trace = recall_top_units(
        phase1_result.target_handle, phase1_result.target_forests, store=store,
        target_semantic_profile=phase1_result.target_semantic_profile,
        candidate_limit_per_view=int(options.get("candidate_limit_per_view", 400)),
        top_n=int(options.get("top_n", len(phase1_result.top_units_raw))),
        config_path=config_path,
    )
    options["semantic_candidate_limit"] = max(int(options.get("top_n", len(raw))), 0)
    options["structural_exclude_projects"] = list(excluded)
    options["structural_project_filter"] = {
        **store.structural_project_filter,
        "recall_mode": "recomputed_from_stored_target_views",
        "selected_structural_unit_count": len(raw),
        "semantic_candidate_limit": options["semantic_candidate_limit"],
        "recall_trace": trace,
    }
    return replace(phase1_result, top_units_raw=raw, top_units_diversified=diversified,
                   options=options)


def current_case_project(instance_id: str, project: str = "") -> str:
    """Resolve one benchmark target, never a batch-wide union of projects."""
    parts = str(instance_id or "").split(":", 2)
    if len(parts) != 3 or parts[0] != "defects4j" or not parts[2]:
        raise ValueError("structural_current_project_requires_benchmark_instance_id")
    if parts[1].lower() not in _PROJECTS:
        raise ValueError("unsupported_structural_current_project: " + parts[1])
    resolved = canonical_project(parts[1])
    if project and canonical_project(project) != resolved:
        raise ValueError("structural_current_project_identity_mismatch")
    return resolved


def resolve_current_project_options(args) -> None:
    project = current_case_project(args.instance_id, args.project)
    args.project = args.project or args.instance_id.split(":", 2)[1]
    args.structural_exclude_current_project = args.method in {"kite", "ours"}
    args.structural_exclude_projects = [project] if args.structural_exclude_current_project else None


def validate_reuse_options(args) -> None:
    """Do not let an explicitly filtered run silently consume unfiltered products."""
    excluded = normalize_excluded_projects(getattr(args, "structural_exclude_projects", None))
    if not excluded and not getattr(args, "structural_exclude_current_project", False):
        return
    if str(getattr(args, "method", "")).lower() not in {"ours", "kite"}:
        raise ValueError("Structural project exclusion applies only to KITE (ours/kite)")
    if getattr(args, "reuse_tester_result_path", "") or getattr(args, "resume_tester_suite", False):
        raise ValueError("structural_project_filter_requires_new_tester_run")
    path = getattr(args, "phase2_result_path", "")
    if path:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        artifact = (payload.get("artifacts") or {}).get("structural_project_filter")
        trace = json.loads(Path(artifact).read_text(encoding="utf-8")) if artifact else {}
        if (trace.get("policy") != POLICY
                or tuple(trace.get("excluded_projects") or []) != excluded):
            raise ValueError("phase2_structural_project_filter_mismatch: rerun Phase-2 from Phase-1")

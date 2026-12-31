from __future__ import annotations

import json
import re
import subprocess
import sys
import time
from copy import deepcopy
from datetime import datetime, timezone
from hashlib import sha1
from pathlib import Path
from typing import Any, TextIO


SCRIPT_DIR = Path(__file__).resolve().parent
CODE_ROOT = SCRIPT_DIR.parent
OFFLINE_DATA = CODE_ROOT / "offline_data"
DEFAULT_CONFIG_PATH = SCRIPT_DIR / "config.json"
DEFAULT_INPUT_RECORDS = OFFLINE_DATA / "normalized" / "records.jsonl"
DEFAULT_HOLDOUT_MANIFEST = OFFLINE_DATA / "normalized" / "holdout" / "manifest.json"
DEFAULT_OUTPUT_ROOT = OFFLINE_DATA / "skill_library_v2"
DEFAULT_REPO_CACHE_ROOT = DEFAULT_OUTPUT_ROOT / "cache" / "repos"


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def resolve_path(path_value: str | Path) -> Path:
    path = Path(path_value)
    if path.is_absolute():
        return path
    return (CODE_ROOT / path).resolve()


def rel_to_code(path: str | Path) -> str:
    return str(resolve_path(path).relative_to(CODE_ROOT)).replace("\\", "/")


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: Any) -> None:
    ensure_dir(path.parent)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at {path}:{line_number}") from exc
            if isinstance(payload, dict):
                records.append(payload)
    return records


def read_jsonl_if_exists(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return read_jsonl(path)


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False))
            handle.write("\n")


def append_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    if not records:
        return
    ensure_dir(path.parent)
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False))
            handle.write("\n")


def unique_list(values: list[Any] | None) -> list[Any]:
    if not values:
        return []
    result: list[Any] = []
    seen: set[Any] = set()
    for value in values:
        if value is None:
            continue
        if isinstance(value, str):
            value = value.strip()
            if not value:
                continue
        if value in seen:
            continue
        seen.add(value)
        result.append(value)
    return result


def compact_ws(text: str | None) -> str:
    if not text:
        return ""
    return re.sub(r"\s+", " ", text).strip()


def stable_id(prefix: str, *parts: Any) -> str:
    material = "||".join(compact_ws(str(part)) for part in parts if part is not None)
    return f"{prefix}:{sha1(material.encode('utf-8')).hexdigest()[:12]}"


class ProgressBar:
    def __init__(
        self,
        label: str,
        total: int,
        *,
        width: int = 28,
        stream: TextIO | None = None,
    ) -> None:
        self.label = compact_ws(label) or "progress"
        self.total = max(int(total or 0), 0)
        self.width = max(int(width or 0), 10)
        self.stream = stream or sys.stdout
        self.current = 0
        self.detail = ""
        self.started = time.perf_counter()
        self._last_render_width = 0
        self._last_checkpoint = -1
        self._interactive = bool(getattr(self.stream, "isatty", lambda: False)())
        self.render(force=True)

    def _percent(self) -> float:
        if self.total <= 0:
            return 1.0
        return max(0.0, min(self.current / self.total, 1.0))

    def _elapsed_seconds(self) -> float:
        return max(time.perf_counter() - self.started, 0.0)

    def _eta_seconds(self) -> float | None:
        if self.total <= 0 or self.current <= 0:
            return None
        elapsed = self._elapsed_seconds()
        if elapsed <= 0:
            return None
        rate = self.current / elapsed
        if rate <= 0:
            return None
        return max((self.total - self.current) / rate, 0.0)

    def _bar_text(self) -> str:
        ratio = self._percent()
        filled = int(round(self.width * ratio))
        filled = max(0, min(filled, self.width))
        return "#" * filled + "-" * (self.width - filled)

    def _status_text(self) -> str:
        percent = self._percent() * 100.0
        elapsed = self._elapsed_seconds()
        eta = self._eta_seconds()
        base = f"{self.label} [{self._bar_text()}] {self.current}/{self.total} {percent:5.1f}% elapsed {elapsed:6.1f}s"
        if eta is not None and self.current < self.total:
            base += f" eta {eta:6.1f}s"
        if self.detail:
            sanitized = re.sub(r"\s+", " ", self.detail).strip()
            if sanitized:
                base += f" | {sanitized[:72]}"
        return base

    def render(self, *, force: bool = False) -> None:
        text = self._status_text()
        if self._interactive:
            padded = text.ljust(max(self._last_render_width, len(text)))
            self.stream.write("\r" + padded)
            self.stream.flush()
            self._last_render_width = len(padded)
            if self.current >= self.total and self.total > 0:
                self.stream.write("\n")
                self.stream.flush()
            return

        checkpoint = 100 if self.total <= 0 else int(self._percent() * 100)
        should_print = force or self.current == 0 or self.current >= self.total
        if not should_print and checkpoint >= self._last_checkpoint + 10:
            should_print = True
        if should_print:
            self.stream.write(text + "\n")
            self.stream.flush()
            self._last_checkpoint = checkpoint

    def update(self, *, advance: int = 1, current: int | None = None, detail: str | None = None) -> None:
        if current is None:
            self.current += int(advance or 0)
        else:
            self.current = int(current or 0)
        if self.total > 0:
            self.current = max(0, min(self.current, self.total))
        else:
            self.current = max(self.current, 0)
        if detail is not None:
            self.detail = detail
        self.render()

    def close(self, *, detail: str | None = None) -> None:
        if detail is not None:
            self.detail = detail
        if self.total > 0:
            self.current = self.total
        self.render(force=True)


def int_or_zero(value: Any) -> int:
    try:
        if value is None:
            return 0
        return int(value)
    except (TypeError, ValueError):
        return 0


def usage_to_dict(raw_usage: Any) -> dict[str, Any]:
    if raw_usage is None:
        return {}
    if isinstance(raw_usage, dict):
        return raw_usage
    if hasattr(raw_usage, "model_dump"):
        try:
            payload = raw_usage.model_dump(mode="json")
            if isinstance(payload, dict):
                return payload
        except Exception:
            pass
    result: dict[str, Any] = {}
    for key in (
        "prompt_tokens",
        "completion_tokens",
        "total_tokens",
        "input_tokens",
        "output_tokens",
        "prompt_tokens_details",
        "completion_tokens_details",
        "input_tokens_details",
        "output_tokens_details",
    ):
        if hasattr(raw_usage, key):
            result[key] = getattr(raw_usage, key)
    return result


def usage_field(raw_usage: Any, key: str) -> Any:
    payload = usage_to_dict(raw_usage)
    value = payload.get(key)
    if isinstance(value, dict):
        return value
    if value is not None:
        return value
    if hasattr(raw_usage, key):
        return getattr(raw_usage, key)
    return None


def normalize_token_usage(raw_usage: Any) -> dict[str, int]:
    prompt_details = usage_field(raw_usage, "prompt_tokens_details") or usage_field(raw_usage, "input_tokens_details") or {}
    completion_details = usage_field(raw_usage, "completion_tokens_details") or usage_field(raw_usage, "output_tokens_details") or {}
    return {
        "prompt_tokens": int_or_zero(usage_field(raw_usage, "prompt_tokens") or usage_field(raw_usage, "input_tokens")),
        "completion_tokens": int_or_zero(usage_field(raw_usage, "completion_tokens") or usage_field(raw_usage, "output_tokens")),
        "total_tokens": int_or_zero(usage_field(raw_usage, "total_tokens")),
        "cached_input_tokens": int_or_zero(usage_field(prompt_details, "cached_tokens")),
        "reasoning_tokens": int_or_zero(usage_field(completion_details, "reasoning_tokens")),
    }


def empty_token_usage() -> dict[str, int]:
    return {
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
        "cached_input_tokens": 0,
        "reasoning_tokens": 0,
    }


def add_token_usage(total: dict[str, int] | None, usage: dict[str, Any] | None) -> dict[str, int]:
    result = dict(total or empty_token_usage())
    incoming = usage or {}
    for key in empty_token_usage():
        result[key] = int_or_zero(result.get(key)) + int_or_zero(incoming.get(key))
    return result


def default_config() -> dict[str, Any]:
    return {
        "input_records_path": rel_to_code(DEFAULT_INPUT_RECORDS),
        "holdout_manifest_path": rel_to_code(DEFAULT_HOLDOUT_MANIFEST),
        "output_root": rel_to_code(DEFAULT_OUTPUT_ROOT),
        "repo_cache_root": rel_to_code(DEFAULT_REPO_CACHE_ROOT),
        "agent_config_path": "agent/config.json",
        "skip_existing_agent_outputs": True,
        "agent_output_checkpoint_every": 100,
        "include_holdout_projects": False,
        "allowed_status": ["ok", "partial"],
        "allowed_datasets": ["defects4j", "bears", "bugsjar", "gitbug-java", "ghrb"],
        "excluded_projects": [],
        "ast_unit_stage": {
            "primary_ast_enabled": True,
            "fallback_patch_mode_enabled": True,
            "source_fetch_enabled": True,
            "defects4j_root": "",
            "defects4j_command": "",
            "defects4j_perl_path": "",
            "defects4j_svn_path": "",
            "defects4j_java_home": "",
            "defects4j_checkout_cache_root": rel_to_code(DEFAULT_OUTPUT_ROOT / "cache" / "defects4j_checkouts"),
            "skip_comment_only_blocks": True,
            "max_atomic_units_per_file": 16,
            "max_final_units_per_instance": 24,
            "context_window_lines": 4,
            "partition_max_context_chars": 1200,
            "partition_max_payload_chars": 5000000,
            "partition_max_focus_method_signature_chars": 320,
        },
        "enriched_unit_stage": {
            "local_context_window_lines": 4,
            "max_referenced_fields": 6,
            "max_referenced_helpers": 4,
            "max_related_constants": 6,
            "large_compound_line_threshold": 20,
            "lossy_delta_threshold": 0.5,
        },
        "summary_unit_stage": {
            "include_filtered_enriched_units": False,
            "max_focus_method_chars": 3200,
            "max_local_window_chars": 1600,
            "max_field_context_items": 3,
            "max_field_context_chars": 400,
            "max_helper_context_items": 2,
            "max_helper_context_chars": 900,
            "max_constant_context_items": 4,
            "max_constant_context_chars": 240,
            "max_payload_chars": 200000,
        },
        "evidence_group_stage": {
            "final_score_mode": "weighted",
            "mechanism_weight": 0.6,
            "intent_weight": 0.2,
            "applicability_weight": 0.2,
            "probe_k_min": 24,
            "probe_k_scale": 6.0,
            "probe_k_max": 96,
            "intent_probe_ratio": 0.34,
            "intent_probe_k_min": 8,
            "mechanism_floor": 0.74,
            "final_score_floor": 0.72,
            "local_delta": 0.05,
            "average_gap_multiplier": 2.0,
            "max_retained_neighbors": 8,
            "sparse_graph_enabled": True,
            "sparse_graph_symmetrization": "union",
            "sparse_graph_missing_edge_distance": 1.0,
            "hdbscan_min_cluster_size": 2,
            "hdbscan_min_samples": 2,
            "hdbscan_cluster_selection_method": "leaf",
            "hdbscan_cluster_selection_epsilon": 0.0,
            "hdbscan_allow_single_cluster": False,
            "hdbscan_alpha": 1.0,
            "hdbscan_n_jobs": 1,
            "clustering_progress_enabled": True,
            "umap_enabled": True,
            "umap_verbose": True,
            "umap_n_components": 10,
            "umap_n_neighbors": 20,
            "umap_min_dist": 0.0,
            "umap_random_state": 42,
            "umap_n_epochs": 200,
            "umap_init": "random",
            "singleton_enabled": True,
            "graph_enabled": True,
            "graph_max_label_chars": 18,
        },
        "skill_library_stage": {
            "min_group_size": 2,
            "skip_group_review_for_reviewed_groups": False,
            "reviewed_group_review_mode": "all",
            "group_review_representative_unit_limit": 3,
            "group_review_min_representative_unit_limit": 1,
            "group_review_max_centroid_summary_chars": 320,
            "group_review_max_summary_chars": 320,
            "group_review_max_raw_snippet_chars": 220,
            "group_review_max_payload_chars": 120000,
            "representative_unit_limit": 3,
            "min_representative_unit_limit": 1,
            "prefer_cross_project_examples": True,
            "max_centroid_summary_chars": 320,
            "max_summary_chars": 320,
            "max_raw_snippet_chars": 220,
            "max_payload_chars": 200000,
            "fallback_on_agent_failure": True,
        },
    }


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def output_paths(config: dict[str, Any]) -> dict[str, Path]:
    output_root = resolve_path(config["output_root"])
    return {
        "output_root": output_root,
        "bug_instances": output_root / "instances" / "bug_instances.jsonl",
        "review": output_root / "review" / "bug_instances_review.jsonl",
        "manifest": output_root / "reports" / "bug_instances_manifest.json",
        "ast_atomic_units": output_root / "units" / "ast_atomic_units.jsonl",
        "ast_bug_units": output_root / "units" / "ast_bug_units.jsonl",
        "ast_review": output_root / "review" / "ast_bug_units_review.jsonl",
        "ast_partition_candidates": output_root / "review" / "ast_partition_candidates.jsonl",
        "ast_manifest": output_root / "reports" / "ast_bug_units_manifest.json",
        "enriched_units": output_root / "units" / "enriched_units.jsonl",
        "enriched_review": output_root / "review" / "enriched_units_review.jsonl",
        "enriched_manifest": output_root / "reports" / "enriched_units_manifest.json",
        "summary_units": output_root / "units" / "summary_units.jsonl",
        "summary_review": output_root / "review" / "summary_units_review.jsonl",
        "summary_manifest": output_root / "reports" / "summary_units_manifest.json",
        "semantic_neighbors": output_root / "groups" / "semantic_neighbors.jsonl",
        "evidence_groups": output_root / "groups" / "evidence_groups.jsonl",
        "reviewed_evidence_groups": output_root / "groups" / "reviewed_evidence_groups.jsonl",
        "evidence_group_review": output_root / "review" / "evidence_groups_review.jsonl",
        "evidence_group_manifest": output_root / "reports" / "evidence_groups_manifest.json",
        "evidence_group_graph": output_root / "reports" / "evidence_groups_graph.png",
        "manual_group_review_results": output_root / "review" / "manual_group_review_results.jsonl",
        "manual_group_review_complete": output_root / "review" / "manual_group_review_complete.json",
        "manual_skill_review_results": output_root / "review" / "manual_skill_review_results.jsonl",
        "skill_item_root": output_root / "skills" / "items",
        "skill_registry": output_root / "skills" / "skill_registry.jsonl",
        "skill_index": output_root / "skills" / "index" / "skill_index.jsonl",
        "skill_group_review": output_root / "review" / "skill_group_review.jsonl",
        "skill_synthesis_review": output_root / "review" / "skill_synthesis_review.jsonl",
        "skill_synthesis_manifest": output_root / "reports" / "skill_synthesis_manifest.json",
        "skill_library_pipeline_manifest": output_root / "reports" / "skill_library_pipeline_manifest.json",
    }


def load_config(config_path: str | None = None) -> dict[str, Any]:
    config = default_config()
    path = resolve_path(config_path) if config_path else DEFAULT_CONFIG_PATH
    if path.exists():
        loaded = load_json(path)
        if isinstance(loaded, dict):
            config = deep_merge(config, loaded)
    config["_config_path"] = str(path)
    config["_input_records_path"] = resolve_path(config["input_records_path"])
    config["_holdout_manifest_path"] = resolve_path(config["holdout_manifest_path"])
    config["_output_root"] = resolve_path(config["output_root"])
    config["_repo_cache_root"] = resolve_path(config["repo_cache_root"])
    config["_agent_config_path"] = resolve_path(config["agent_config_path"])
    config["_output_paths"] = output_paths(config)
    return config


def load_holdout_projects(config: dict[str, Any]) -> set[str]:
    manifest_path = config["_holdout_manifest_path"]
    if not manifest_path.exists():
        return set()
    payload = load_json(manifest_path)
    projects = payload.get("projects")
    if not isinstance(projects, list):
        return set()
    return {str(project).strip() for project in projects if str(project).strip()}


def should_include_record(record: dict[str, Any], config: dict[str, Any], holdout_projects: set[str]) -> tuple[bool, str | None]:
    if record.get("language") != "Java":
        return False, "non_java_language"
    if record.get("dataset") not in set(config["allowed_datasets"]):
        return False, "dataset_filtered"
    if record.get("normalization_status") not in set(config["allowed_status"]):
        return False, "status_filtered"
    if record.get("project_id") in set(config["excluded_projects"]):
        return False, "project_excluded"
    if not config["include_holdout_projects"] and record.get("project_id") in holdout_projects:
        return False, "holdout_project"
    if not record.get("prod_patch_text"):
        return False, "missing_prod_patch_text"
    if not record.get("buggy_commit"):
        return False, "missing_buggy_commit"
    if not record.get("fixed_commit"):
        return False, "missing_fixed_commit"
    return True, None


def normalize_repo_url(repo_url: str | None) -> str:
    if not repo_url:
        return ""
    normalized = repo_url.strip()
    if normalized.endswith(".git"):
        normalized = normalized[:-4]
    return normalized


def repo_cache_dir(repo_url: str, repo_cache_root: Path) -> Path:
    normalized = normalize_repo_url(repo_url)
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", normalized).strip("_")[:96] or "repo"
    return repo_cache_root / f"{slug}_{sha1(normalized.encode('utf-8')).hexdigest()[:10]}"


def _with_safe_directory(args: list[str]) -> list[str]:
    if len(args) >= 3 and args[0] == "git" and args[1] == "-C":
        repo_dir = str(Path(args[2]).resolve()).replace("\\", "/")
        return ["git", "-c", f"safe.directory={repo_dir}", *args[1:]]
    return args


def git_run(args: list[str], cwd: Path | None = None, check: bool = True) -> subprocess.CompletedProcess[str]:
    command_args = _with_safe_directory(args)
    completed = subprocess.run(
        command_args,
        cwd=str(cwd) if cwd else None,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if check and completed.returncode != 0:
        command = " ".join(command_args)
        stderr = completed.stderr.strip() or completed.stdout.strip()
        raise RuntimeError(f"Git command failed ({completed.returncode}): {command}\n{stderr}")
    return completed


def ensure_repo_cache(repo_url: str, repo_cache_root: Path) -> Path:
    repo_dir = repo_cache_dir(repo_url, repo_cache_root)
    if repo_dir.exists():
        return repo_dir
    ensure_dir(repo_cache_root)
    completed = git_run(
        ["git", "clone", "--filter=blob:none", "--no-checkout", normalize_repo_url(repo_url), str(repo_dir)],
        check=False,
    )
    if completed.returncode != 0:
        if repo_dir.exists() and (repo_dir / ".git").exists():
            return repo_dir
        stderr = completed.stderr.strip() or completed.stdout.strip()
        raise RuntimeError(f"Git command failed ({completed.returncode}): git clone {normalize_repo_url(repo_url)} {repo_dir}\n{stderr}")
    return repo_dir


def git_object_exists(repo_dir: Path, object_expr: str) -> bool:
    completed = git_run(["git", "-C", str(repo_dir), "cat-file", "-e", object_expr], check=False)
    return completed.returncode == 0


def ensure_commit_available(repo_dir: Path, commit: str) -> None:
    if git_object_exists(repo_dir, f"{commit}^{{commit}}"):
        return
    fetch_attempts = [
        ["git", "-C", str(repo_dir), "fetch", "--depth=1", "origin", commit],
        ["git", "-C", str(repo_dir), "fetch", "--tags", "origin"],
    ]
    last_error = ""
    for attempt in fetch_attempts:
        completed = git_run(attempt, check=False)
        if completed.returncode == 0 and git_object_exists(repo_dir, f"{commit}^{{commit}}"):
            return
        last_error = completed.stderr.strip() or completed.stdout.strip()
    raise RuntimeError(f"Unable to fetch commit {commit}: {last_error}")


def read_git_file(repo_dir: Path, commit: str, file_path: str) -> str:
    normalized = file_path.replace("\\", "/").lstrip("/")
    completed = git_run(["git", "-C", str(repo_dir), "show", f"{commit}:{normalized}"], check=False)
    if completed.returncode != 0:
        stderr = completed.stderr.strip() or completed.stdout.strip()
        raise RuntimeError(f"Unable to read {normalized} at {commit}: {stderr}")
    return completed.stdout

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Any

from build_skill_library import build_retrieval_text
from common import load_config, now_iso, read_jsonl, write_json, write_jsonl


def safe_dir_name(value: str) -> str:
    return re.sub(r'[<>:"/\\|?*]+', "_", value).strip() or "skill"


def online_index_record(
    skill: dict[str, Any],
    *,
    skill_path: str,
) -> dict[str, Any]:
    return {
        "skill_id": str(skill.get("skill_id") or ""),
        "schema_version": "bugforge.skill_library.v2.online_skill_recall_index.v1",
        "status": str(skill.get("status") or ""),
        "skill_name": str(skill.get("skill_name") or ""),
        "source_group_id": str(skill.get("source_group_id") or ""),
        "group_size": int(skill.get("group_size") or 0),
        "focus_keywords": list(skill.get("focus_keywords") or []),
        "applicability_summary": str(skill.get("applicability_summary") or ""),
        "bug_mechanism_summary": str(skill.get("bug_mechanism_summary") or ""),
        "injection_intent_summary": str(skill.get("injection_intent_summary") or ""),
        "expected_failure_signal": str(skill.get("expected_failure_signal") or ""),
        "retrieval_text": str(skill.get("retrieval_text") or build_retrieval_text(skill)),
        "path": skill_path,
    }


def build_online_skill_recall_index(
    *,
    config_path: str | None = None,
    include_draft: bool = False,
    output_path: str | None = None,
) -> dict[str, Any]:
    config = load_config(config_path)
    paths = config["_output_paths"]
    skill_registry_path = paths["skill_registry"]
    skill_index_path = paths["skill_index"]
    output_root = paths["output_root"]

    if not skill_registry_path.exists():
        raise FileNotFoundError(f"Skill registry not found: {skill_registry_path}")

    skills = read_jsonl(skill_registry_path)
    index_map = {
        str(item.get("skill_id") or ""): str(item.get("path") or "")
        for item in (read_jsonl(skill_index_path) if skill_index_path.exists() else [])
        if str(item.get("skill_id") or "")
    }
    selected = []
    for skill in skills:
        status = str(skill.get("status") or "").strip().lower()
        if not include_draft and status != "ready":
            continue
        skill_id = str(skill.get("skill_id") or "")
        if not skill_id:
            continue
        relative_path = index_map.get(skill_id) or f"skills/items/{safe_dir_name(skill_id)}/skill.json"
        selected.append(online_index_record(skill, skill_path=relative_path))
    selected.sort(key=lambda item: str(item.get("skill_id") or ""))

    resolved_output_path = Path(output_path).resolve() if output_path else output_root / "skills" / "index" / "online_skill_recall_index.jsonl"
    manifest_path = resolved_output_path.parent.parent.parent / "reports" / "online_skill_recall_index_manifest.json"

    write_jsonl(resolved_output_path, selected)
    manifest = {
        "generated_at": now_iso(),
        "schema_version": "bugforge.skill_library.v2.online_skill_recall_index_manifest.v1",
        "config_path": str(config.get("_config_path") or ""),
        "include_draft": bool(include_draft),
        "inputs": {
            "skill_registry": str(skill_registry_path),
            "skill_index": str(skill_index_path),
        },
        "outputs": {
            "online_skill_recall_index": str(resolved_output_path),
        },
        "counts": {
            "skill_registry_count": len(skills),
            "selected_count": len(selected),
        },
    }
    write_json(manifest_path, manifest)
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description="Build an online skill recall index for injector hypothesis-based coarse recall.")
    parser.add_argument("--config-path", default=None)
    parser.add_argument("--include-draft", action="store_true")
    parser.add_argument("--output-path", default=None)
    args = parser.parse_args()

    manifest = build_online_skill_recall_index(
        config_path=args.config_path,
        include_draft=args.include_draft,
        output_path=args.output_path,
    )
    print(f"selected_count={manifest['counts']['selected_count']}")
    print(f"output_path={manifest['outputs']['online_skill_recall_index']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

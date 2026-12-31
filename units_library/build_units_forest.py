from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any


CODE_ROOT = Path(__file__).resolve().parent.parent
UNITS_LIBRARY_ROOT = Path(__file__).resolve().parent
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))
if str(UNITS_LIBRARY_ROOT) not in sys.path:
    sys.path.insert(0, str(UNITS_LIBRARY_ROOT))

from forest_builder import build_unit_forest_outcome
from skill_library_v2.common import ProgressBar, ensure_dir, now_iso, read_jsonl, write_json, write_jsonl


DEFAULT_INPUT_UNITS = CODE_ROOT / "offline_data" / "skill_library_v2" / "units" / "enriched_units.jsonl"
DEFAULT_AST_UNITS = CODE_ROOT / "offline_data" / "skill_library_v2" / "units" / "ast_bug_units.jsonl"
DEFAULT_SKILL_REGISTRY = CODE_ROOT / "offline_data" / "skill_library_v2" / "skills" / "skill_registry.jsonl"
DEFAULT_OUTPUT_DIR = CODE_ROOT / "offline_data" / "skill_library_v2" / "units_forest"


def build_unit_to_skill_map(skill_records: list[dict[str, Any]]) -> tuple[dict[str, str], dict[str, list[str]]]:
    mapping: dict[str, str] = {}
    collisions: dict[str, list[str]] = {}
    for skill in skill_records:
        skill_id = str(skill.get("skill_id") or "").strip()
        if not skill_id:
            continue
        for field_name in ("evidence_unit_ids", "representative_unit_ids"):
            for unit_id in skill.get(field_name) or []:
                normalized_unit_id = str(unit_id or "").strip()
                if not normalized_unit_id:
                    continue
                if normalized_unit_id in mapping and mapping[normalized_unit_id] != skill_id:
                    collisions.setdefault(normalized_unit_id, sorted({mapping[normalized_unit_id], skill_id}))
                    continue
                mapping[normalized_unit_id] = skill_id
    return mapping, collisions


def read_jsonl_loose(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    import json

    with path.open(encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line or not line.startswith("{"):
                continue
            try:
                payload = json.loads(line)
            except Exception:
                continue
            if isinstance(payload, dict):
                records.append(payload)
    return records


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build v1 units_forest records from enriched units.")
    parser.add_argument("--input-units", type=Path, default=DEFAULT_INPUT_UNITS)
    parser.add_argument("--ast-units", type=Path, default=DEFAULT_AST_UNITS)
    parser.add_argument("--skills", type=Path, default=DEFAULT_SKILL_REGISTRY)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--unit-id", type=str, default=None)
    parser.add_argument("--skill-id", type=str, default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    input_units = read_jsonl(args.input_units)
    ast_units = read_jsonl_loose(args.ast_units)
    skill_records = [item for item in read_jsonl(args.skills) if str(item.get("status") or "") == "ready"]
    ast_unit_map = {str(item.get("unit_id") or ""): item for item in ast_units if str(item.get("unit_id") or "")}

    unit_to_skill, collisions = build_unit_to_skill_map(skill_records)
    selected_units = []
    for unit in input_units:
        unit_id = str(unit.get("unit_id") or "").strip()
        if not unit_id:
            continue
        if args.unit_id and unit_id != args.unit_id:
            continue
        skill_id = unit_to_skill.get(unit_id)
        if not skill_id:
            continue
        if args.skill_id and skill_id != args.skill_id:
            continue
        merged_unit = dict(unit)
        ast_unit = ast_unit_map.get(unit_id)
        if ast_unit:
            for field_name in (
                "fixed_node_code",
                "buggy_node_code",
                "ast_node_type_after",
                "ast_node_type_before",
                "change_kind",
                "change_subkind",
                "node_location",
                "parent_control_context",
            ):
                if field_name in ast_unit:
                    merged_unit[field_name] = ast_unit.get(field_name)
        selected_units.append(merged_unit)
    selected_units.sort(key=lambda item: (str(item.get("unit_id") or ""), str(item.get("focus_method_signature") or "")))
    if args.limit is not None:
        selected_units = selected_units[: max(args.limit, 0)]

    output_dir = args.output_dir.resolve()
    ensure_dir(output_dir)

    progress = ProgressBar("units_forest", len(selected_units))
    records: list[dict[str, Any]] = []
    degraded: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    forest_count = 0
    anchor_count = 0
    for index, unit in enumerate(selected_units, start=1):
        unit_id = str(unit.get("unit_id") or "")
        skill_id = unit_to_skill[unit_id]
        try:
            record, degraded_record, skip_reason = build_unit_forest_outcome(unit, skill_id)
        except Exception as exc:
            record = None
            degraded_record = None
            skip_reason = f"builder_exception:{exc.__class__.__name__}:{exc}"
        if record is not None:
            payload = record.to_dict()
            records.append(payload)
            forest_count += 1
            anchor_count += len((payload.get("forest") or {}).get("anchors") or [])
        elif degraded_record is not None:
            degraded.append(dict(degraded_record))
        else:
            skipped.append(
                {
                    "unit_id": unit_id,
                    "skill_id": skill_id,
                    "reason": skip_reason or "unknown",
                }
            )
        progress.update(current=index, detail=unit_id)
    progress.close(detail="done")

    units_forest_path = output_dir / "units_forest.jsonl"
    degraded_path = output_dir / "units_forest_degraded.jsonl"
    manifest_path = output_dir / "units_forest_manifest.json"
    skipped_path = output_dir / "units_forest_skipped.jsonl"
    write_jsonl(units_forest_path, records)
    write_jsonl(degraded_path, degraded)
    write_jsonl(skipped_path, skipped)
    write_json(
        manifest_path,
        {
            "generated_at": now_iso(),
            "input_units_path": str(args.input_units.resolve()),
            "ast_units_path": str(args.ast_units.resolve()),
            "skills_path": str(args.skills.resolve()),
            "output_path": str(units_forest_path),
            "degraded_output_path": str(degraded_path),
            "selected_unit_count": len(selected_units),
            "written_record_count": len(records),
            "written_forest_count": forest_count,
            "written_anchor_count": anchor_count,
            "degraded_unit_count": len(degraded),
            "skipped_unit_count": len(skipped),
            "skill_collision_count": len(collisions),
            "default_scope": {
                "input": "enriched_units.jsonl",
                "representation": (
                    "focus_method_after primary parse carrier; "
                    "fixed_node_code and representation.raw.after act as unit locators inside the parsed method; "
                    "legacy snippet parsing is restricted to missing or unparseable method carriers; "
                    "method-locator failures are emitted as degraded records instead of weak snippet-only forests"
                ),
                "max_sig_depth": 3,
            },
        },
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

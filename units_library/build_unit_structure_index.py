from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import Any

CODE_ROOT = Path(__file__).resolve().parent.parent
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from skill_library_v2.common import ensure_dir, now_iso, read_jsonl, write_json, write_jsonl

DEFAULT_UNITS_FOREST = CODE_ROOT / "offline_data" / "skill_library_v2" / "units_forest" / "units_forest.jsonl"
DEFAULT_AST_BUG_UNITS = CODE_ROOT / "offline_data" / "skill_library_v2" / "units" / "ast_bug_units.jsonl"
DEFAULT_ENRICHED_UNITS = CODE_ROOT / "offline_data" / "skill_library_v2" / "units" / "enriched_units.jsonl"
DEFAULT_OUTPUT_DIR = DEFAULT_UNITS_FOREST.parent

IDENTIFIER_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+")
CAMEL_PART_RE = re.compile(r"[A-Z]+(?=[A-Z][a-z]|\b)|[A-Z]?[a-z]+|\d+")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a lightweight structural recall index from units_forest.")
    parser.add_argument("--units-forest", type=Path, default=DEFAULT_UNITS_FOREST)
    parser.add_argument("--ast-bug-units", type=Path, default=DEFAULT_AST_BUG_UNITS)
    parser.add_argument("--enriched-units", type=Path, default=DEFAULT_ENRICHED_UNITS)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--limit", type=int, default=None)
    return parser.parse_args()


def extract_relation_type(relation_sig: str) -> str:
    if ":" not in relation_sig:
        return "none"
    return str(relation_sig.split(":", 1)[1] or "none")


def quality_tier(build_meta: dict[str, Any]) -> str:
    strategy = str(build_meta.get("strategy") or "")
    local_kind = str(build_meta.get("local_forest_kind") or "")
    if strategy == "method_backed_local_forest" and local_kind in {"statement_centered", "expression_centered"}:
        return "high"
    if strategy == "method_backed_local_forest":
        return "medium"
    if strategy == "legacy_snippet_forest":
        return "low"
    return "unknown"


def _int_or_none(value: Any) -> int | None:
    try:
        if value is None or value == "":
            return None
        return int(value)
    except (TypeError, ValueError):
        return None


def _normalize_line_span(start_line: Any, end_line: Any) -> tuple[int | None, int | None]:
    start_value = _int_or_none(start_line)
    end_value = _int_or_none(end_line)
    if start_value is None and end_value is None:
        return None, None
    if start_value is None:
        start_value = end_value
    if end_value is None:
        end_value = start_value
    if start_value is None or end_value is None:
        return None, None
    if end_value < start_value:
        start_value, end_value = end_value, start_value
    return start_value, end_value


def _lexical_tokens(*parts: Any) -> list[str]:
    tokens: list[str] = []
    seen: set[str] = set()
    for part in parts:
        text = str(part or "")
        if not text:
            continue
        for raw_token in IDENTIFIER_RE.findall(text):
            raw_lower = raw_token.lower()
            if raw_lower and raw_lower not in seen:
                seen.add(raw_lower)
                tokens.append(raw_lower)
            for piece in CAMEL_PART_RE.findall(raw_token):
                piece_lower = piece.lower()
                if piece_lower and piece_lower not in seen:
                    seen.add(piece_lower)
                    tokens.append(piece_lower)
    return sorted(tokens)


def _line_features(ast_unit: dict[str, Any], enriched_unit: dict[str, Any]) -> dict[str, Any]:
    method_start, method_end = _normalize_line_span(
        enriched_unit.get("focus_method_after_start_line"),
        enriched_unit.get("focus_method_after_end_line"),
    )
    node_after = ((ast_unit.get("node_location") or {}).get("after") or {})
    node_start, node_end = _normalize_line_span(
        node_after.get("start_line", node_after.get("startLine")),
        node_after.get("end_line", node_after.get("endLine")),
    )
    if method_start is None or method_end is None:
        return {
            "method_line_count": None,
            "relative_start_line": None,
            "relative_end_line": None,
            "relative_start_ratio": None,
            "relative_end_ratio": None,
            "node_after_start_line": node_start,
            "node_after_end_line": node_end,
        }
    method_line_count = max(method_end - method_start + 1, 1)
    relative_start_line = None
    relative_end_line = None
    relative_start_ratio = None
    relative_end_ratio = None
    if node_start is not None and method_start <= node_start <= method_end:
        relative_start_line = node_start - method_start + 1
        relative_start_ratio = round(float(relative_start_line - 1) / float(max(method_line_count - 1, 1)), 4)
    if node_end is not None and method_start <= node_end <= method_end:
        relative_end_line = node_end - method_start + 1
        relative_end_ratio = round(float(relative_end_line - 1) / float(max(method_line_count - 1, 1)), 4)
    return {
        "method_line_count": method_line_count,
        "relative_start_line": relative_start_line,
        "relative_end_line": relative_end_line,
        "relative_start_ratio": relative_start_ratio,
        "relative_end_ratio": relative_end_ratio,
        "node_after_start_line": node_start,
        "node_after_end_line": node_end,
    }


def make_index_record(
    record: dict[str, Any],
    *,
    ast_unit: dict[str, Any] | None = None,
    enriched_unit: dict[str, Any] | None = None,
) -> dict[str, Any]:
    forest = dict(record.get("forest") or {})
    build_meta = dict(record.get("build_meta") or {})
    ast_unit = dict(ast_unit or {})
    enriched_unit = dict(enriched_unit or {})
    anchors = [dict(item) for item in forest.get("anchors") or [] if isinstance(item, dict)]
    relation_sigs = [str(item) for item in forest.get("relation_sigs") or [] if str(item or "").strip()]
    anchor_kinds = [str(item.get("anchor_kind") or "") for item in anchors if str(item.get("anchor_kind") or "").strip()]
    anchor_sigs = [str(item.get("anchor_sig") or "") for item in anchors if str(item.get("anchor_sig") or "").strip()]
    root_labels = sorted({sig.split("(", 1)[0] for sig in anchor_sigs if sig})
    relation_types = sorted({extract_relation_type(item) for item in relation_sigs}) or ["none"]
    file_path = str(enriched_unit.get("file_path") or ast_unit.get("file_path") or "")
    focus_class_name = str(enriched_unit.get("focus_class_name") or ast_unit.get("focus_class_name") or "")
    focus_method_signature = str(enriched_unit.get("focus_method_signature") or ast_unit.get("focus_method_signature") or "")
    project_id = str(enriched_unit.get("project_id") or ast_unit.get("project_id") or "")
    fixed_node_code = str(ast_unit.get("fixed_node_code") or "")
    raw_after = str((((enriched_unit.get("representation") or {}).get("raw") or {}).get("after") or ""))
    line_features = _line_features(ast_unit, enriched_unit)
    metadata_tokens = _lexical_tokens(project_id, file_path, focus_class_name, focus_method_signature)
    snippet_tokens = _lexical_tokens(fixed_node_code, raw_after)
    symbol_tokens = _lexical_tokens(
        *(ast_unit.get("changed_symbols") or []),
        *(ast_unit.get("changed_api_calls") or []),
    )
    return {
        "unit_id": str(record.get("unit_id") or ""),
        "skill_id": str(record.get("skill_id") or ""),
        "schema_version": "bugforge.skill_library.v2.unit_structure_index.v1",
        "forest_id": str(forest.get("forest_id") or ""),
        "forest_sig": str(forest.get("forest_sig") or ""),
        "bucket_key": str(forest.get("bucket_key") or ""),
        "root_label": str(forest.get("root_label") or ""),
        "strategy": str(build_meta.get("strategy") or ""),
        "local_forest_kind": str(build_meta.get("local_forest_kind") or ""),
        "locator_source": str(build_meta.get("locator_source") or build_meta.get("snippet_source") or ""),
        "locator_parse_mode": str(build_meta.get("locator_parse_mode") or ""),
        "quality_tier": quality_tier(build_meta),
        "anchor_count": len(anchor_sigs),
        "relation_count": len(relation_sigs),
        "anchor_kinds": sorted(anchor_kinds),
        "anchor_sigs": sorted(anchor_sigs),
        "relation_sigs": sorted(relation_sigs),
        "root_labels": root_labels,
        "relation_types": relation_types,
        "project_id": project_id,
        "file_path": file_path,
        "focus_class_name": focus_class_name,
        "focus_method_signature": focus_method_signature,
        "metadata_tokens": metadata_tokens,
        "snippet_tokens": snippet_tokens,
        "symbol_tokens": symbol_tokens,
        **line_features,
    }


def main() -> int:
    args = parse_args()
    units_forest = read_jsonl(args.units_forest)
    if args.limit is not None:
        units_forest = units_forest[: max(int(args.limit), 0)]
    ast_bug_units = {
        str(item.get("unit_id") or ""): item
        for item in read_jsonl(args.ast_bug_units)
        if str(item.get("unit_id") or "").strip()
    }
    enriched_units = {
        str(item.get("unit_id") or ""): item
        for item in read_jsonl(args.enriched_units)
        if str(item.get("unit_id") or "").strip()
    }

    output_dir = args.output_dir.resolve()
    ensure_dir(output_dir)

    records = [
        make_index_record(
            record,
            ast_unit=ast_bug_units.get(str(record.get("unit_id") or "")),
            enriched_unit=enriched_units.get(str(record.get("unit_id") or "")),
        )
        for record in units_forest
    ]
    index_path = output_dir / "unit_structure_index.jsonl"
    manifest_path = output_dir / "unit_structure_index_manifest.json"

    write_jsonl(index_path, records)
    write_json(
        manifest_path,
        {
            "generated_at": now_iso(),
            "schema_version": "bugforge.skill_library.v2.unit_structure_index_manifest.v1",
            "units_forest_path": str(args.units_forest.resolve()),
            "ast_bug_units_path": str(args.ast_bug_units.resolve()),
            "enriched_units_path": str(args.enriched_units.resolve()),
            "output_path": str(index_path),
            "record_count": len(records),
        },
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Validate the published files and their relationships using only Python."""

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FILES = {
    "sources": ("instance_id", 2069),
    "mechanisms": ("skill_id", 1325),
    "ast_bug_units": ("unit_id", 1686),
    "enriched_units": ("unit_id", 1686),
    "unit_structure_index": ("unit_id", 1686),
    "units_forest": ("unit_id", 1686),
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_table(path, metadata, key, count):
    content = path.read_bytes()
    digest = hashlib.sha256(content).hexdigest()
    require(digest == metadata["sha256"], f"File checksum mismatch for {path.name}")
    records = {}
    for line_no, line in enumerate(content.splitlines(), 1):
        row = json.loads(line)
        identity = row[key]
        require(identity and identity not in records, f"Invalid {key} at {path.name} line {line_no}")
        records[identity] = row
    require(len(records) == metadata["records"] == count, f"Unexpected record count in {path.name}")
    return records


def verify(root=ROOT):
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    expected = {name + ".jsonl" for name in FILES}
    require(manifest["version"] == 1 and set(manifest["files"]) == expected, "Unexpected manifest")
    require({p.name for p in root.glob("*.jsonl")} == expected, "Unexpected knowledge files")

    def table(name):
        filename = name + ".jsonl"
        return read_table(root / filename, manifest["files"][filename], *FILES[name])

    sources = table("sources")
    cards = table("mechanisms")
    index = table("unit_structure_index")
    ast = table("ast_bug_units")
    forests = table("units_forest")
    enriched = table("enriched_units")
    require(ast.keys() == index.keys() == forests.keys() == enriched.keys(), "Unit inventories differ")
    linked = set()
    for skill, card in cards.items():
        require(card["status"] == "ready" and card["retrieval_text"], f"Incomplete mechanism {skill}")
        units = set(card["evidence_unit_ids"])
        require(units and set(card["representative_unit_ids"]) <= units, f"Invalid evidence for {skill}")
        for unit in units:
            require(unit in index and index[unit]["skill_id"] == skill, f"Broken mechanism link for {unit}")
        linked.update(units)
    require(linked == index.keys(), "Unlinked structural evidence")
    used = set()
    for unit, row in index.items():
        require(forests[unit]["skill_id"] == row["skill_id"], f"Wrong forest owner for {unit}")
        source_id = ast[unit]["source_instance_id"]
        require(source_id in sources and enriched[unit]["source_instance_id"] == source_id,
                f"Broken provenance for {unit}")
        for field in ("dataset", "project_id"):
            require(sources[source_id][field] == ast[unit][field] == enriched[unit][field],
                    f"Inconsistent {field} for {unit}")
        require(row["project_id"] == ast[unit]["project_id"], f"Invalid project for {unit}")
        used.add(source_id)
    return {"mechanisms": len(cards), "structural_units": len(index),
            "source_records": len(sources), "sources_with_retained_units": len(used)}

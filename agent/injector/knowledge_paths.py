"""One published snapshot for both retrieval channels."""

from pathlib import Path

KNOWLEDGE_BASE = Path(__file__).resolve().parents[2] / "knowledge_base"
MECHANISMS = KNOWLEDGE_BASE / "mechanisms.jsonl"
UNIT_INDEX = KNOWLEDGE_BASE / "unit_structure_index.jsonl"
FORESTS = KNOWLEDGE_BASE / "units_forest.jsonl"
AST_UNITS = KNOWLEDGE_BASE / "ast_bug_units.jsonl"
ENRICHED_UNITS = KNOWLEDGE_BASE / "enriched_units.jsonl"
SOURCES = KNOWLEDGE_BASE / "sources.jsonl"

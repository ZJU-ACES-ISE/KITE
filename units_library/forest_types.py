from __future__ import annotations

from dataclasses import dataclass
from typing import Any


ANCHOR_KINDS = (
    "statement_center",
    "expression_center",
    "control_header",
)


@dataclass(frozen=True)
class AnchorRecord:
    anchor_kind: str
    anchor_sig: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "anchor_kind": self.anchor_kind,
            "anchor_sig": self.anchor_sig,
        }


@dataclass(frozen=True)
class ForestRecord:
    forest_id: str
    root_label: str
    anchors: tuple[AnchorRecord, ...]
    relation_sigs: tuple[str, ...]
    bucket_key: str
    forest_sig: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "forest_id": self.forest_id,
            "root_label": self.root_label,
            "anchors": [item.to_dict() for item in self.anchors],
            "relation_sigs": list(self.relation_sigs),
            "bucket_key": self.bucket_key,
            "forest_sig": self.forest_sig,
        }


@dataclass(frozen=True)
class UnitForestRecord:
    unit_id: str
    skill_id: str
    forest: ForestRecord
    build_meta: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "unit_id": self.unit_id,
            "skill_id": self.skill_id,
            "forest": self.forest.to_dict(),
        }
        if self.build_meta:
            payload["build_meta"] = dict(self.build_meta)
        return payload

"""End-to-end offline checks for the distributed KITE snapshot and entry points."""

import json
from types import SimpleNamespace

import pytest

import run
from agent.injector.skill_router import SkillCardStore, UnitEvidenceStore, _semantic_skill_candidates
from agent.injector.skill_store import SkillStore
from agent.injector.structural_project_filter import canonical_project
from agent.injector.structural_types import TargetSemanticProfile
from agent.injector.unit_recall_store import UnitRecallStore
from agent.preview import preview
from knowledge_base.verify import ROOT, read_table, verify
from support import pipeline
from units_library.build_unit_structure_index import make_index_record

EXAMPLES = ROOT.parent / "examples"
CONFIG = ROOT.parent / "configs" / "gpt54.example.json"


def test_snapshot_is_closed():
    assert verify() == {
        "mechanisms": 1325, "structural_units": 1686,
        "source_records": 2069, "sources_with_retained_units": 1096,
    }


def test_bad_checksum_fails_before_parsing(tmp_path):
    corrupted = tmp_path / "mechanisms.jsonl"
    corrupted.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="checksum mismatch"):
        read_table(corrupted, {"sha256": "0" * 64}, "skill_id", 1)


def test_full_index_can_be_rebuilt():
    def units(name):
        with (ROOT / (name + ".jsonl")).open(encoding="utf-8") as stream:
            return {entry["unit_id"]: entry for entry in map(json.loads, stream)}

    ast = units("ast_bug_units")
    enriched = units("enriched_units")
    index = units("unit_structure_index")
    forests = units("units_forest")
    assert len(forests) == 1686
    for uid, row in forests.items():
        assert make_index_record(row, ast_unit=ast[uid], enriched_unit=enriched[uid]) == index[uid]


def test_retrieval_channels_share_one_inventory(tmp_path):
    cards = SkillCardStore()
    structural = UnitRecallStore()
    inventory = {entry["skill_id"] for entry in structural.records}
    assert len(inventory) == 1325
    assert inventory == set(cards.all_skill_ids()) == {entry["skill_id"] for entry in SkillStore().records}
    # Use the lexical scorer to exercise candidate enumeration without model downloads.
    config = tmp_path / "offline.json"
    config.write_text('{"embedding":{"enabled":false,"required":false}}')
    profile = TargetSemanticProfile.from_payload({"applicability_summary": "boundary check"})
    ranked, _ = _semantic_skill_candidates(
        SimpleNamespace(target_semantic_profile=profile), skill_store=cards,
        config_path=str(config), candidate_limit=2000,
    )
    assert {entry["skill_id"] for entry in ranked} == inventory
    filtered = UnitRecallStore(structural_exclude_projects=["wicket"])
    assert 0 < len(filtered.records) < len(structural.records)
    assert all(canonical_project(row["project_id"]) != "apache/wicket" for row in filtered.records)
    assert set(cards.all_skill_ids()) == inventory


def test_project_views_keep_exactly_the_mechanisms_with_external_units():
    cards = SkillCardStore()
    units = UnitEvidenceStore()
    targets = ROOT.parent / "benchmarks" / "defects4j.jsonl"
    projects = {json.loads(line)["project"] for line in targets.read_text(encoding="utf-8").splitlines()}
    for project in projects:
        view = cards.excluding_projects(units, [project])
        structural = UnitRecallStore(structural_exclude_projects=[project])
        expected = {}
        for row in structural.records:
            expected.setdefault(row["skill_id"], set()).add(row["unit_id"])
        assert set(view.all_skill_ids()) == set(expected)
        for sid, ids in expected.items():
            card = view.get(sid)
            assert set(card.evidence_unit_ids) == ids
            assert card.representative_unit_ids and set(card.representative_unit_ids) <= ids
            assert all(canonical_project(units.ast_bug_units[uid]["project_id"]) != canonical_project(project)
                       for uid in ids)
    assert len(cards.all_skill_ids()) == 1325


def test_preview_has_linked_candidates():
    report = preview(EXAMPLES / "Bounds.java", "clamp")
    assert report["retrieved_units"] == 50
    assert len(report["mechanisms"]) == 4
    mapping = {row["unit_id"]: row["skill_id"] for row in UnitRecallStore().records}
    for candidate in report["mechanisms"]:
        assert mapping[candidate["evidence"]] == candidate["id"]


def test_overloaded_method_requires_start_line(tmp_path):
    source = tmp_path / "Overloaded.java"
    source.write_text("class Overloaded {\n void f(int a){}\n void f(String s){}\n}\n")
    with pytest.raises(ValueError, match="--line"):
        preview(source, "f")


@pytest.mark.parametrize("filename, excluded", [
    ("cli-2.json", "apache/commons-cli"),
])
def test_dry_run_validates_real_options_without_execution(filename, excluded, tmp_path, capsys, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setattr(pipeline, "main", lambda argv: pytest.fail("Unexpected execution"))
    output = tmp_path / "output"
    assert run.main(["generate", "--target", str(EXAMPLES / filename),
                     "--config", str(CONFIG), "--output", str(output), "--dry-run"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["temperature"] == 0.1
    assert report["structural_exclusions"] == [excluded]
    assert report["retrieval"] == "dual"
    assert (report["top_n"], report["top_k"]) == (50, 4)
    assert (report["base_rounds"], report["rounds_per_plan"]) == (5, 5)
    assert not output.exists()


def test_inconsistent_target_is_rejected(tmp_path):
    item = json.loads((EXAMPLES / "cli-2.json").read_text(encoding="utf-8"))
    item["frozen_target"]["instance_id"] = "defects4j:Cli:3"
    path = tmp_path / "wrong.json"
    path.write_text(json.dumps(item), encoding="utf-8")
    with pytest.raises(ValueError, match="Inconsistent instance_id"):
        run.read_target(path)

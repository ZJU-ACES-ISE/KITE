"""Structural and semantic retrieval and target identity checks without model calls."""
from __future__ import annotations

import copy
import contextlib
import io
import json
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from agent.injector import phase2, skill_router, structural_phase1
from agent.injector.phase2_types import SkillContextSnapshot
from agent.injector.structural_project_filter import (
    POLICY, canonical_project, filter_unit_records, normalize_excluded_projects,
    refilter_phase1, validate_reuse_options,
)
from agent.injector.structural_types import StructuralPhase1Result
from agent.injector.unit_recall import recall_top_units
from agent.injector.unit_recall_store import UnitRecallStore
from support import pipeline as run


class StructuralProjectFilterTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.index = self.root / "index.jsonl"
        self.ast = self.root / "ast.jsonl"
        self.registry = self.root / "skills.jsonl"
        self.empty = self.root / "missing.jsonl"
        self.records = []
        for uid, project, sid in [
            ("u0", "accumulo", "mixed"), ("u1", "accumulo", "same"),
            ("u2", "flink", "mixed"), ("u3", "camel", "other"),
        ]:
            self.records.append(dict(
                unit_id=uid, skill_id=sid, project_id=project,
                local_forest_kind="statement_centered", quality_tier="high",
                anchor_kinds=["call"], anchor_sigs=["f()"], relation_sigs=[],
                relation_types=["none"], anchor_count=1, relation_count=0,
                forest_sig="f", focus_method_signature="f()", file_path="A.java",
            ))
        self.index.write_text("".join(json.dumps(x) + "\n" for x in self.records))
        self.ast.write_text("".join(json.dumps({
            **x, "source_instance_id": "bugsjar:" + x["project_id"] + ":case",
        }) + "\n" for x in self.records))
        self.registry.write_text("".join(json.dumps(dict(
            skill_id=sid, skill_name=sid, applicability_summary=sid,
            bug_mechanism_summary=sid, injection_intent_summary=sid,
            representative_unit_ids=[uid], evidence_unit_ids=["u0", "u2"] if sid == "mixed" else [uid],
            source_distribution={"project_counts": {"accumulo": 1}},
        )) + "\n" for sid, uid in [("mixed", "u0"), ("same", "u1"), ("other", "u3")]))
        self.unit_store = skill_router.UnitEvidenceStore(
            structure_index_path=self.index, ast_bug_units_path=self.ast,
            enriched_units_path=self.empty,
        )
        self.skill_store = skill_router.SkillCardStore(
            skill_registry_path=self.registry, online_index_path=self.empty,
        )
        self.phase1 = StructuralPhase1Result.from_payload(dict(
            target_handle={"instance_id": "bugsjar:accumulo:case", "method_target_id": "mtu:test",
                           "file_path": "A.java", "class_name": "A",
                           "method_signature": "f()", "method_source": "void f() {}"},
            target_semantic_profile={"applicability_summary": "x",
                "bug_mechanism_summary": "x", "injection_intent_summary": "x"},
            target_forests=[{"view_id": "v", "view_kind": "statement_centered",
                "forest": {"forest_sig": "f", "anchors": [
                    {"anchor_kind": "call", "anchor_sig": "f()"}], "relation_sigs": []}}],
            options={"top_n": 3, "candidate_limit_per_view": 400},
        ))
        store = self.store()
        raw, diversified, _ = self.recall(store)
        self.phase1.top_units_raw = raw
        self.phase1.top_units_diversified = diversified
        self.assertEqual(len(raw), 3)

    def store(self, excluded=None):
        return UnitRecallStore(structure_index_path=self.index, units_forest_path=self.empty,
            summary_units_path=self.empty,
            **({"structural_exclude_projects": excluded} if excluded else {}))

    def recall(self, store, candidate_limit=400):
        return recall_top_units(self.phase1.target_handle, self.phase1.target_forests,
            store=store, target_semantic_profile=self.phase1.target_semantic_profile,
            top_n=3, candidate_limit_per_view=candidate_limit)

    def semantic(self, p1, *, skill_store, config_path, candidate_limit):
        scorer = SimpleNamespace(embedding_enabled=True, embedding_error="",
                                 embedding_meta={"test": "stored_scores"})
        return [dict(skill_id=sid, skill_card=skill_store.get(sid),
                     semantic_skill_score=score, semantic_alignment={})
                for sid, score in [("same", 1.0), ("mixed", 0.8), ("other", 0.6)]
                if sid in skill_store.all_skill_ids()][:candidate_limit], scorer

    def route(self, mode="dual", excluded=None):
        with patch.object(skill_router, "_semantic_skill_candidates", side_effect=self.semantic) as semantic:
            result = skill_router.route_units_to_skills(
                self.phase1, unit_store=self.unit_store, skill_store=self.skill_store,
                retrieval_mode=mode,
                **({"structural_exclude_projects": excluded} if excluded else {}))
        return result, semantic

    def test_aliases_and_multiple_explicit_projects(self):
        self.assertEqual(canonical_project("Math"), canonical_project("commons-math"))
        self.assertEqual(canonical_project("https://github.com/apache/commons-math.git"),
                         canonical_project("apache_commons-math"))
        self.assertEqual(normalize_excluded_projects(["Math,flink", "commons-math"]),
                         ("apache/commons-math", "apache/flink"))
        self.assertNotEqual(canonical_project("maven"), canonical_project("maven-plugin"))

    def test_no_flag_does_not_load_project_metadata_or_change_pool(self):
        with patch("agent.injector.structural_project_filter.filter_unit_records",
                   side_effect=AssertionError("optional filter used")):
            store = self.store()
            result, _ = self.route()
        self.assertEqual(len(store.records), 4)
        self.assertNotIn("structural_project_filter", result[2])

    def test_filter_does_not_mutate_shared_cached_records(self):
        original = copy.deepcopy(self.store().records)
        filtered = self.store(["accumulo"])
        self.assertEqual([x["unit_id"] for x in filtered.records], ["u2", "u3"])
        self.assertEqual(self.store().records, original)
        self.assertEqual(filtered.structural_project_filter["excluded_unit_count"], 2)

    def test_filter_precedes_per_view_candidate_limit_and_backfills(self):
        raw, _, _ = self.recall(self.store(["accumulo"]), candidate_limit=1)
        self.assertEqual([x.unit_id for x in raw], ["u2"])

    def test_exclusion_is_explicit_not_implicitly_the_current_project(self):
        filtered = self.store(["flink"])
        self.assertIn("u0", [x["unit_id"] for x in filtered.records])
        self.assertNotIn("u2", [x["unit_id"] for x in filtered.records])

    def test_unknown_project_uses_unit_provenance_or_records_reason(self):
        records = [{"unit_id": "u0"}, {"unit_id": "unresolved"}]
        kept, trace = filter_unit_records(records, ["accumulo"], ast_bug_units_path=self.ast)
        self.assertEqual(kept, [])
        self.assertEqual([x["reason"] for x in trace["excluded_units"]],
                         ["excluded_project", "unresolved_unit_project"])

    def test_mixed_skill_keeps_other_project_match_and_reselects_primary(self):
        result, _ = self.route(excluded=["accumulo"])
        mixed = next(x for x in result[0] if x.skill_id == "mixed")
        self.assertEqual(mixed.primary_unit_id, "u2")
        self.assertEqual([x.unit_id for x in mixed.unit_bindings], ["u2"])
        self.assertEqual(mixed.evidence_count, 1)
        self.assertIn("structural", mixed.aggregation_breakdown["pool_sources"])
        self.assertEqual(mixed.skill_card.representative_unit_ids, ["u2"])
        self.assertEqual(mixed.skill_card.evidence_unit_ids, ["u2"])
        self.assertEqual(self.skill_store.get("mixed").representative_unit_ids, ["u0"])
        self.assertEqual(self.skill_store.get("mixed").evidence_unit_ids, ["u0", "u2"])

    def test_current_project_singleton_removed_before_both_rankings(self):
        for mode in ("dual", "semantic_only"):
            result, sem = self.route(mode=mode, excluded=["accumulo"])
            self.assertEqual(result[2]["structural_project_filter"]["semantic_excluded_skill_ids"], ["same"])
            mixed = next(x for x in result[0] if x.skill_id == "mixed")
            self.assertEqual(mixed.primary_unit_id, "u2")
            self.assertNotIn("u0", mixed.supporting_unit_ids)
            self.assertEqual(mixed.skill_card.evidence_unit_ids, ["u2"])
            self.assertEqual(sem.call_args.kwargs["candidate_limit"], 3)
            self.assertEqual({x.skill_id for x in result[0]}, {"mixed", "other"})
            self.assertEqual(result[2]["semantic_top_skill_ids"], ["mixed", "other"])
        unfiltered, _ = self.route(mode="semantic_only")
        self.assertIn("same", unfiltered[2]["semantic_top_skill_ids"])

    def test_no_external_evidence_means_no_candidates(self):
        result, sem = self.route(excluded=["accumulo", "flink", "camel"])
        self.assertEqual(sem.call_args.kwargs["candidate_limit"], 3)
        self.assertEqual(result[0], [])

    def test_same_project_multi_unit_is_removed_before_semantic_scoring(self):
        store = copy.copy(self.skill_store)
        store.skill_registry = copy.deepcopy(store.skill_registry)
        store.skill_registry["same"]["evidence_unit_ids"] = ["u0", "u1"]
        store.skill_registry["mixed"]["evidence_unit_ids"] = ["u0", "u1", "u2"]
        scored = []
        def record_score(profile, **kwargs):
            scored.append(kwargs["bug_mechanism_summary"])
            return {"overall": 0.5}
        with patch.object(skill_router, "load_agent_config", return_value={"embedding": {}}), \
             patch.object(skill_router.SemanticSimilarityScorer, "triplet_similarity", side_effect=record_score):
            ranked, _, _ = skill_router.route_units_to_skills(
                self.phase1, unit_store=self.unit_store, skill_store=store,
                retrieval_mode="semantic_only", structural_exclude_projects=["apache/accumulo"])
        self.assertEqual(scored, ["mixed", "other"])
        self.assertEqual([(x.skill_id, x.primary_unit_id) for x in ranked],
                         [("mixed", "u2"), ("other", "u3")])

    def test_structural_only_never_turns_excluded_matches_into_semantic_hits(self):
        result, sem = self.route(mode="structural_only", excluded=["accumulo"])
        sem.assert_not_called()
        self.assertEqual({x.skill_id for x in result[0]}, {"mixed", "other"})
        self.assertTrue(all(x.aggregation_breakdown["pool_sources"] == ["structural"]
                            for x in result[0]))

    def test_reused_phase1_rebuilds_and_backfills_without_mutation(self):
        before = self.phase1.to_dict()
        result = refilter_phase1(self.phase1, ["accumulo"], structure_index_path=self.index,
                                units_forest_path=self.empty)
        self.assertEqual({x.unit_id for x in result.top_units_raw}, {"u2", "u3"})
        self.assertEqual(result.options["semantic_candidate_limit"], 3)
        self.assertEqual(self.phase1.to_dict(), before)
        with patch("agent.injector.unit_recall.recall_top_units",
                   side_effect=AssertionError("duplicate recall")):
            self.assertIs(refilter_phase1(result, ["accumulo"]), result)

    def test_fresh_phase1_persists_filter_and_semantic_budget_without_models(self):
        base = SimpleNamespace(target_forests=self.phase1.target_forests,
                               target_semantic_profile=self.phase1.target_semantic_profile)
        with patch.object(structural_phase1, "build_target_context_base", return_value=base), \
             patch.object(structural_phase1, "recall_top_units", wraps=recall_top_units) as recall:
            result, path = structural_phase1.run_injector_phase1(
                self.phase1.target_handle, output_root=self.root / "out",
                structure_index_path=self.index, units_forest_path=self.empty,
                top_n=3, structural_exclude_projects=["accumulo"])
        recall.assert_called_once()
        self.assertEqual([r["unit_id"] for r in recall.call_args.kwargs["store"].records], ["u2", "u3"])
        self.assertEqual({x.unit_id for x in result.top_units_raw}, {"u2", "u3"})
        self.assertEqual(result.options["semantic_candidate_limit"], 3)
        self.assertEqual(json.loads(path.read_text())["options"]["structural_project_filter"]["policy"], POLICY)

    def test_phase2_sends_only_filtered_structural_bindings_to_planner(self):
        captured = []
        def hydrate(target, aggregate, **kwargs):
            captured.append(aggregate)
            return SkillContextSnapshot(skill_id=aggregate.skill_id, target_handle=target, primary_unit_id=aggregate.primary_unit_id)
        with patch.object(phase2, "UnitEvidenceStore", return_value=self.unit_store), \
             patch.object(phase2, "SkillCardStore", return_value=self.skill_store), \
             patch.object(skill_router, "_semantic_skill_candidates", side_effect=self.semantic), \
             patch.object(phase2, "load_existing_shared_context_session",
                          return_value=(object(), self.root / "shared.json")), \
             patch.object(phase2, "hydrate_skill_context", side_effect=hydrate), \
             patch.object(phase2, "build_agent_plan_candidates", return_value=([], {})):
            result, path = phase2.run_injector_phase2(self.phase1, output_root=self.root / "p2",
                top_m=3, structural_exclude_projects=["accumulo"])
        self.assertEqual(len(captured), 2)
        self.assertEqual({b.unit_id for x in captured for b in x.unit_bindings}, {"u2", "u3"})
        report = json.loads(Path(result.artifacts["structural_project_filter"]).read_text())
        self.assertFalse(report["top_k_filled"])
        self.assertTrue(report["semantic_skill_filtering"])
        self.assertEqual(report["semantic_excluded_skill_ids"], ["same"])
        self.assertEqual(report["excluded_projects"], ["apache/accumulo"])

    def test_reuse_cannot_silently_bypass_explicit_filter(self):
        validate_reuse_options(SimpleNamespace(structural_exclude_projects=None,
                                               method="direct_llm"))
        with self.assertRaisesRegex(ValueError, "only to KITE"):
            validate_reuse_options(SimpleNamespace(structural_exclude_projects=["Math"],
                                                   method="direct_llm"))
        with self.assertRaisesRegex(ValueError, "new_tester_run"):
            validate_reuse_options(SimpleNamespace(structural_exclude_projects=["Math"],
                method="ours", reuse_tester_result_path="old.json"))
        p = self.root / "old_phase2.json";p.write_text("{}")
        args = SimpleNamespace(structural_exclude_projects=["Math"], method="ours",
                               phase2_result_path=str(p))
        with self.assertRaisesRegex(ValueError, "filter_mismatch"):
            validate_reuse_options(args)
        trace = self.root / "filter.json"
        trace.write_text(json.dumps({"policy": POLICY,
                                     "excluded_projects": ["apache/commons-math"]}))
        p.write_text(json.dumps({"artifacts": {"structural_project_filter": str(trace)}}))
        validate_reuse_options(args)

    def test_single_job_entry_forwards_only_explicit_filter(self):
        @contextmanager
        def stage(name):
            yield {}
        recorder = SimpleNamespace(stage=stage, record_stage=Mock())
        for excluded in (None, ["accumulo"]):
            with self.subTest(excluded=excluded):
                args = run.build_parser().parse_args([])
                args.structural_exclude_projects = excluded
                with patch.object(run, "_run_full_target_context",
                        return_value=(self.phase1.target_handle.to_dict(), self.root / "shared.json", self.root)), \
                     patch.object(run, "run_injector_phase2_from_target",
                        return_value=(SimpleNamespace(selected_skills=[]), self.root / "p2.json")) as injector, \
                     patch.object(run, "_phase2_plan_generation_failures", return_value=[]), \
                     patch.object(run, "_selected_plan_paths", return_value=[]):
                    run._run_full_context_and_injector(args=args, experiment_root=self.root, recorder=recorder)
                if excluded:
                    self.assertEqual(injector.call_args.kwargs["structural_exclude_projects"], excluded)
                else:
                    self.assertNotIn("structural_exclude_projects", injector.call_args.kwargs)

    def test_run_config_records_only_explicit_filter(self):
        from support.run_manifest import write_run_config
        for excluded in (None, ["Math"]):
            args = run.build_parser().parse_args([])
            args.structural_exclude_projects = excluded
            path = write_run_config(experiment_root=self.root, experiment_id="x",
                                    args=args, defects4j_root="")
            data = json.loads(path.read_text())
            if excluded:
                self.assertEqual(data["structural_exclude_projects"], ["Math"])
            else:
                self.assertNotIn("structural_exclude_projects", data)

    def test_filtered_phase2_reports_shortfall_and_zero_topk(self):
        for top_k in (0, 4):
            with self.subTest(top_k=top_k), \
                 patch.object(phase2, "UnitEvidenceStore", return_value=self.unit_store), \
                 patch.object(phase2, "SkillCardStore", return_value=self.skill_store), \
                 patch.object(phase2, "load_existing_shared_context_session",
                              return_value=(object(), self.root / "shared.json")), \
                 patch.object(phase2, "hydrate_skill_context",
                     side_effect=lambda target, aggregate, **kwargs: SkillContextSnapshot(
                         skill_id=aggregate.skill_id, target_handle=target, primary_unit_id=aggregate.primary_unit_id)), \
                 patch.object(phase2, "build_agent_plan_candidates", return_value=([], {})):
                result, path = phase2.run_injector_phase2(self.phase1,
                    output_root=self.root / str(top_k), top_m=top_k,
                    skill_retrieval_mode="structural_only",
                    structural_exclude_projects=["accumulo", "flink", "camel"])
                report = json.loads(Path(result.artifacts["structural_project_filter"]).read_text())
                self.assertEqual(result.selected_skills, [])
                self.assertEqual(report["top_k_filled"], top_k == 0)
                self.assertEqual(report["shortfall_reason"],
                    "" if top_k == 0 else "eligible_recall_pool_exhausted")

    def test_cli_rejects_unfiltered_reuse_before_any_job(self):
        with patch.object(run, "_run_full_context_and_injector",
                          side_effect=AssertionError("job launched")):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
                run.main(["--reuse-tester-result-path", "old.json"])
        self.assertEqual(error.exception.code, 2)


    def test_auto_project_rejects_wrong_or_unknown_identity(self):
        from agent.injector.structural_project_filter import current_case_project
        for instance, project in [("", ""), ("defects4j:Unknown:1", "Unknown"),
                ("defects4j:Cli:1", "Csv"), ("bugsjar:accumulo:1", "accumulo")]:
            with self.subTest(instance=instance), self.assertRaises(ValueError):
                current_case_project(instance, project)


if __name__ == "__main__":
    unittest.main()

"""Offline regression tests for preparation, matrix selection and RQ calculations."""

from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

import reproduce
from reproduction import batch
from reproduction.catalog import (BASELINES, DEFAULT, MODELS, ROOT, Setting, catalog, key,
                                  settings)
from reproduction.measure import measure
from reproduction.report import check_row, collect, comparison, feedback_stats, tables
from support.pipeline import build_parser, parse_pipeline_args
from run import BASELINE_METHODS

MECHANISM = "skill:44728f1e9e4e"
EXAMPLE = ROOT / "configs/ds41.example.json"


@pytest.fixture(scope="module")
def jobs():
    return catalog()


def test_complete_catalog_and_plans(jobs):
    from support.defects4j_context import load_normalized_instance_map
    assert set(load_normalized_instance_map()) == {r["instance_id"] for r in jobs["defects4j"]}
    assert len({key(r) for group in jobs.values() for r in group}) == 241
    assert len(settings("grid")) == 27
    assert len(settings("rq2")) == 5
    assert len(settings("rq4")) == 28
    assert len(set(settings("all"))) == 32
    parser = reproduce.parser()
    plan = list(batch.plan(jobs, parser.parse_args(["run", "--rq", "all"])))
    assert len(plan) == len({(s.name, key(j)) for s, j in plan}) == 7712
    assert sum(s.metrics for s, _ in plan) == 1446
    assert settings("rq1") == settings("rq3") == settings("rq5")


@pytest.mark.parametrize("variant,mode", [("no-str", "semantic_only"), ("no-sem", "structural_only"),
                                          ("no-sbf", "dual"), ("no-ctx", "dual"), ("full", "dual")])
def test_native_flags(jobs, variant, mode):
    s = Setting("defects4j", "ds41", variant)
    opts = parse_pipeline_args(batch.native_args(s, jobs[s.dataset][0], EXAMPLE, ROOT))
    assert opts.skill_retrieval_mode == mode
    assert opts.structural_exclude_projects == ["apache/commons-cli"]
    assert not opts.skip_coverage_mutation_metrics
    assert opts.disable_injection_enhancement == (variant == "no-sbf")
    assert (opts.retrieval_mode == "direct_llm_light_context") == (variant == "no-ctx")


def test_grid_changes_effective_limits(jobs):
    parser = build_parser()
    for s in settings("grid"):
        opts = parser.parse_args(batch.native_args(s, jobs[s.dataset][0], EXAMPLE, ROOT))
        assert (opts.topM_skills, opts.baseline_max_rounds, opts.variant_max_rounds) == s.budgets
        assert opts.skip_coverage_mutation_metrics == (s.budgets != DEFAULT)
        assert opts.variant_loop_strategy == "per_plan"


def test_preview_never_executes_or_creates_output(tmp_path, monkeypatch):
    monkeypatch.setattr(batch, "execute_one", lambda *_: pytest.fail("Unexpected execution"))
    args = reproduce.parser().parse_args(["run", "--rq", "rq1", "--dataset", "defects4j",
                                         "--instance", "defects4j:Cli:2", "--limit", "1",
                                         "--output", str(tmp_path / "out")])
    assert reproduce.run(args)["method_runs"] == 2
    assert not (tmp_path / "out").exists()
    args.instance = "invalid"
    with pytest.raises(ValueError, match="Empty"):
        reproduce.run(args)


def fixture_run(root, job):
    """Native-file fixture only. No archived experiment output is used."""
    frozen = job["frozen_target"]
    inj = root / "instance/injector/target"
    suite = root / "instance/tester/target/single_suite/tester_run_result.json"
    write = batch.write_json
    write(inj / "phase2/phase2_result.json", {
        "target_handle": frozen,
        "per_skill_results": [{"selected_plan_id": p, "aggregate": {"skill_id": MECHANISM}} for p in "abc"],
    })
    for p in "abc":
        write(inj / "executor" / p / "execution_trace.json",
              {"plan_id": p, "final_status": "rejected_compile" if p == "c" else "accepted_structural"})
    write(suite, {"target_handle": frozen, "killed_plan_ids": ["a", "b"],
                  "variant_outcome_summary": {"infra_hang_plan_ids": ["b"]}})
    metrics = {"coverage_status": "measured", "mutation_status": "passed",
               "target_method_executable_line_covered": 3, "target_method_executable_line_total": 5,
               "target_method_branch_site_covered": 2, "target_method_branch_site_total": 4,
               "target_method_mutants_generated": 10, "target_method_mutants_killed": 2}
    ev = {"instance_id": job["instance_id"], "method_target_id": job["method_target_id"],
          "fixed_compile_status": "passed", "fixed_test_status": "passed",
          "buggy_compile_status": "passed", "buggy_test_status": "failed", "strict_real_bug_detected": True,
          "target_metrics_summary": metrics}
    write(root / "experiment_manifest.json", {"status": "completed", "evaluation_result": ev})
    (root / "metrics").mkdir()
    phases = ["target_context", "synthetic_injection", "semantic_injection_validation",
              "baseline_test_generation", "variant_strengthening"]
    (root / "metrics/agent_calls.jsonl").write_text("".join(
        json.dumps({"phase": phase, "total_tokens": 100}) + "\n" for phase in phases))


@pytest.mark.parametrize("dataset", ["defects4j"])
def test_native_measurement_and_identity_check(tmp_path, jobs, dataset):
    job = jobs[dataset][0]
    fixture_run(tmp_path, job)
    row = measure(tmp_path, job, Setting(dataset, "ds41"))
    assert row["generated"] and row["detected"]
    assert row["stages"] == {"BCR": 100, "BRI": 200, "BTG": 100, "ITE": 100}
    assert row["metrics"] == {"BC": [2, 4], "LC": [3, 5], "MS": [2, 10]}
    assert row["feedback"]["killed"] == ["a"]
    assert feedback_stats([row]) == {"plans": 3, "accepted": 2, "killed": 1, "with_feedback": 1,
                                     "EMR": 66.6667, "AvgIM": 2, "SKR": 50, "FAR": 100}
    altered = deepcopy(job)
    altered["frozen_target"]["file_path"] = "Other.java"
    with pytest.raises(ValueError, match="frozen"):
        measure(tmp_path, altered, Setting(dataset, "ds41"))


def test_rq3_keeps_rejected_plans_only_in_the_plan_count(tmp_path, jobs):
    job = jobs["defects4j"][0]
    fixture_run(tmp_path, job)
    executor = tmp_path / "instance/injector/target/executor"
    # The tester fixture lists both as killed. A rejected plan must never count as a kill.
    for pid, status, verdict in [("a", "rejected_semantic", "reject"),
                                 ("b", "accepted_structural", "uncertain")]:
        batch.write_json(executor / pid / "execution_trace.json", {
            "plan_id": pid, "final_status": status,
            "semantic_validation": {"status": "completed", "enforcement_mode": "reject_only",
                                    "verdict": verdict},
        })
    row = measure(tmp_path, job, Setting("defects4j", "ds41"))
    assert row["feedback"] == {"planned": 3, "accepted": [{"plan": "b", "mechanism": MECHANISM}],
                               "killed": []}
    assert feedback_stats([row]) == {"plans": 3, "accepted": 1, "killed": 0, "with_feedback": 1,
                                     "EMR": 33.3333, "AvgIM": 1, "SKR": 0, "FAR": 100}


def test_completed_run_reused_only_with_same_inputs(tmp_path, jobs, monkeypatch):
    s, job = Setting("defects4j", "ds41"), jobs["defects4j"][0]

    def fake_worker(cmd, **kwargs):
        fixture_run(Path(cmd[-1]).parent / "native", job)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(batch.subprocess, "run", fake_worker)
    assert batch.execute_one(s, job, EXAMPLE, tmp_path, "same") == "completed"
    assert batch.execute_one(s, job, EXAMPLE, tmp_path, "same") == "reused"
    with pytest.raises(ValueError, match="Conflicting"):
        batch.execute_one(s, job, EXAMPLE, tmp_path, "changed")
    assert len(list(tmp_path.glob("*/*/attempt-*"))) == 1


def test_common_success_is_a_weighted_intersection():
    def item(case, n, d, ok=True):
        return dict(instance_id=case, generated=ok, detected=ok, tokens=100, metrics={"BC": [n, d]} if ok else {})
    a = {1: item("a", 1, 2), 2: item("a", 3, 8), 3: item("b", 0, 1)}
    b = {1: item("a", 2, 2), 2: item("a", 1, 8), 3: item("b", 0, 1, False)}
    rows = comparison({"a": a, "b": b}, ("a", "b"), 3)
    assert rows[0]["BC"] == 40 and rows[1]["BC"] == 30
    assert rows[1]["RBDR"] == 50 and rows[1]["GS"] == 50
    assert rows[0]["BC_methods"] == 2 and rows[0]["BC_standalone_methods"] == 3
    lone = comparison({"a": a}, ("a", "b"), 3)[0]
    assert lone["BC"] is None and lone["BC_standalone"] == 36.3636


def test_import_and_two_backend_overlap(tmp_path, jobs):
    job = jobs["defects4j"][0]
    valid = {"defects4j": {key(job)}}
    fixture_run(tmp_path / "sample", job)
    row = measure(tmp_path / "sample", job, Setting("defects4j", "ds41"))
    mechanisms = {MECHANISM: "Guard"}
    baseline = tmp_path / "baselines.jsonl"
    external = [{**row, "method": m, "backend": b, "detected": False}
                for m in BASELINES for b in (("independent",) if m == "evosuite" else MODELS)]
    baseline.write_text("".join(json.dumps(r) + "\n" for r in external))
    groups = collect(tmp_path, baseline, valid, mechanisms)
    for b in MODELS:
        groups[Setting("defects4j", b), "kite"][key(job)] = {**row, "backend": b}
    data = tables(groups, valid, mechanisms)
    assert data["rq5_cases"] == [{"instance_id": job["instance_id"], "methods": "kite", "kite_only": True}]
    assert data["rq3"][-1]["accepted"] == 4
    assert data["rq4_stages"][-1]["AvTok_K"] == .5
    groups[Setting("defects4j", "ds41"), "mutgen"].clear()
    assert not tables(groups, valid, mechanisms)["rq5_cases"]
    with pytest.raises(ValueError, match="Inconsistent stage"):
        check_row({**row, "tokens": 1}, valid, mechanisms)
    with baseline.open("a") as stream:
        stream.write(json.dumps(external[0]) + "\n")
    with pytest.raises(ValueError, match="Duplicate"):
        collect(tmp_path, baseline, valid, mechanisms)


def test_prepare_rejects_wrong_revision_before_network(tmp_path, jobs):
    from reproduction.prepare import prepare_d4j
    record = json.loads((ROOT / "benchmarks/defects4j_records.jsonl").read_text().splitlines()[0])
    csv = tmp_path / "framework/projects" / record["project_id"] / "active-bugs.csv"
    csv.parent.mkdir(parents=True)
    csv.write_text("bug.id,revision.id.buggy,revision.id.fixed\n" + record["dataset_bug_id"] + ",wrong,wrong\n")
    with pytest.raises(ValueError, match="revision mismatch"):
        prepare_d4j(tmp_path, True)


def test_defects4j_only_and_current_project_in_every_job(jobs):
    from agent.injector.structural_project_filter import canonical_project
    assert set(jobs) == {"defects4j"}
    for job in jobs["defects4j"]:
        argv = batch.native_args(Setting("defects4j", "gpt54"), job, EXAMPLE, ROOT)
        assert not any(x.startswith("--structural-exclude") for x in argv)
        parsed = parse_pipeline_args(argv)
        assert parsed.structural_exclude_projects == [canonical_project(job["project"])]
    for args in (["--structural-exclude-projects", "Math"], ["--structural-exclude-current-project"],
                 ["--project", "Cli", "--instance-id", "defects4j:Csv:1"],
                 ["--instance-id", "bugsjar:wicket:1"]):
        with pytest.raises(SystemExit):
            parse_pipeline_args(args)


def test_baseline_plan_and_budgets(jobs):
    args = reproduce.parser().parse_args(["run", "--rq", "rq1", "--technique", "all", "--limit", "1"])
    work = list(batch.plan(jobs, args))
    assert len(work) == len({s.name for s, j in work}) == 13
    assert {s.technique for s, j in work} == {"kite", *BASELINES}
    for s, job in work:
        if s.technique == "kite":
            continue
        argv = batch.native_args(s, job, None if s.technique == "evosuite" else EXAMPLE, ROOT)
        opt = parse_pipeline_args(argv)
        assert opt.method == BASELINE_METHODS[s.technique] and not opt.structural_exclude_projects
        assert not opt.skip_coverage_mutation_metrics
        if s.technique == "evosuite":
            assert s.backend == "independent" and not opt.config_path
            assert (opt.evosuite_seed, opt.evosuite_search_budget, opt.evosuite_timeout_seconds) == (1, 60, 180)
        elif s.technique == "ktester":
            assert (opt.ktester_repair_rounds, opt.ktester_timeout_seconds, opt.ktester_max_workers) == (5, 1800, 1)
        else:
            assert opt.variant_max_rounds == 0
            assert opt.baseline_max_rounds == {"direct_llm": 1, "chatunitest": 8, "mutgen": 4, "coverup": 5}[s.technique]
            if s.technique == "mutgen":
                assert (opt.mutation_max_rounds, opt.mutation_plateau_patience, opt.mutation_topk_live,
                        opt.mutation_reuse_mode) == (4, 1, 5, "reuse_mutants")
    args.backend = "ds41"
    assert len(list(batch.plan(jobs, args))) == 7
    args.rq = "rq2"
    with pytest.raises(ValueError, match="Baseline comparisons"):
        list(batch.plan(jobs, args))


def test_local_seven_way_report_without_external_import(tmp_path, jobs):
    job = jobs["defects4j"][0]
    valid = {"defects4j": {key(job)}}
    args = reproduce.parser().parse_args(["run", "--rq", "rq1", "--technique", "all", "--limit", "1"])
    for s, _ in batch.plan(jobs, args):
        folder = tmp_path / s.name
        root = folder / "target/native"
        fixture_run(root, job)
        if s.technique != "kite":
            manifest = root / "experiment_manifest.json"
            data = json.loads(manifest.read_text())
            data["evaluation_result"].update(method=BASELINE_METHODS[s.technique], strict_real_bug_detected=False)
            batch.write_json(manifest, data)
            batch.write_json(root / "injector/task/phase2/phase2_result.json", {"target_handle": job["frozen_target"]})
            usage = root / "metrics/agent_calls.jsonl"
            usage.write_text("" if s.technique == "evosuite" else json.dumps({
                "phase": "coverage_guided_generation", "total_tokens": 72}))
        row = measure(root, job, s)
        batch.write_json(folder / "setting.json", {"fingerprint": "sample"})
        batch.write_json(root.parent / "measurement.json", dict(row, setting=s.name, fingerprint="sample"))
    groups = collect(tmp_path, None, valid, {MECHANISM: "Guard"})
    assert len(groups) == 14
    for b in MODELS:
        for m in BASELINES:
            row = groups[Setting("defects4j", b), m][key(job)]
            assert row["tokens"] == (0 if m == "evosuite" else 72)
    data = tables(groups, valid, {MECHANISM: "Guard"})
    assert len(data["rq1"]) == 14 and all(row["common_success"] == 1 for row in data["rq1"])
    assert data["rq5_cases"] == [{"instance_id": job["instance_id"], "methods": "kite", "kite_only": True}]
    assert data["rq3"][-1]["methods"] == 2


def test_ktester_call_accounting_is_idempotent(tmp_path):
    from support.pipeline import _record_ktester_agent_calls, _record_persisted_generation_calls
    from support.run_metrics import MetricsRecorder, read_jsonl
    recorder = MetricsRecorder(experiment_id="test", metrics_dir=tmp_path / "metrics", method="ktester",
                               project="Cli", instance_id="defects4j:Cli:2", method_target_id="mtu:1")
    usage = tmp_path / "runs/ktester/cli/target/metrics/ktester_usage.jsonl"
    usage.parent.mkdir(parents=True)
    usage.write_text("".join(json.dumps({"model": "local", "token_usage": {"total_tokens": n}}) + "\n"
                             for n in (7, 11)))
    result = tmp_path / "tester.json"
    batch.write_json(result, {"artifacts": {"ktester_usage": str(usage)}})
    _record_ktester_agent_calls(recorder=recorder, tester_result_path=result)
    _record_persisted_generation_calls(recorder=recorder, experiment_root=tmp_path)
    assert [r["total_tokens"] for r in read_jsonl(recorder.paths["agent_calls"])] == [7, 11]

"""Exercise all six Defects4J dispatch paths without model, Java or network access."""

import json
from pathlib import Path
from subprocess import CompletedProcess
from types import SimpleNamespace
from unittest.mock import create_autospec

import pytest

from reproduction.batch import native_args, write_json
from reproduction.catalog import BASELINES, ROOT, Setting, catalog
from reproduction.measure import measure
from run import BASELINE_METHODS
from support import java_build, ktester_baseline, ktester_output_protocol, pipeline
from support.ktester_baseline import _resolve_ktester_llm_config


@pytest.mark.parametrize("technique", BASELINES)
def test_baseline_worker_dispatch(technique, tmp_path, monkeypatch):
    job = catalog()["defects4j"][0]
    backend = "independent" if technique == "evosuite" else "ds41"
    setting = Setting("defects4j", backend, technique=technique)
    args = native_args(setting, job, ROOT / "configs/ds41.example.json", tmp_path)
    target = job["frozen_target"]
    output = tmp_path / "native"
    native = BASELINE_METHODS[technique]
    external = technique in {"ktester", "evosuite"}
    calls = []

    def stand_in(name, side_effect):
        mock = create_autospec(getattr(pipeline, name), side_effect=side_effect)
        monkeypatch.setattr(pipeline, name, mock)
        return mock

    for name in ("write_repo_state", "write_environment", "_materialize_m4_artifacts"):
        stand_in(name, lambda **kw: None)
    stand_in("_run_full_context_and_injector", AssertionError("baseline used KITE injection"))
    stand_in("_resolve_precise_target_handle_for_baseline", lambda **kw: target)
    session = tmp_path / "shared_context_session.json"
    write_json(session, {})
    stand_in("_run_full_target_context", lambda **kw: (target, session, tmp_path))

    def light_context(**kw):
        stub = pipeline._write_baseline_only_phase2_stub(
            experiment_root=output, target_handle=target, shared_context_session_path=session,
            mode=kw["phase2_stub_mode"])
        return target, stub, tmp_path

    stand_in("_run_full_direct_llm_baseline", light_context)
    stand_in("materialize_fixed_and_buggy_workspaces", lambda **kw: (tmp_path, tmp_path, []))
    stand_in("_compile_checkout", lambda **kw: {"status": "passed"})

    def generator(**kw):
        calls.append("generate")
        if technique == "ktester":
            assert kw["ktester_temperature"] is None  # Inherit the selected configuration.
        if external:
            assert kw["target_handle"] == target
        else:
            assert kw["suite_mode"] == native
            assert kw["variant_max_rounds"] == 0
            assert kw["baseline_allow_candidate_repair"] == (technique != "direct_llm")
        suite = output / "suite/T.java"
        suite.parent.mkdir()
        suite.write_text("class T {}")
        result = {"target_handle": target, "artifacts": {"generated_suite_dir": str(suite.parent)}
                  if external else {}, "final_test_suite_path": "" if external else str(suite)}
        path = output / "tester_run_result.json"
        write_json(path, result)
        return result, path

    for m, name in [("ktester", "run_ktester_baseline"), ("evosuite", "run_evosuite_baseline"),
                    ("suite", "run_tester_suite")]:
        expected = technique if external else "suite"
        stand_in(name, generator if m == expected else AssertionError("wrong generator"))

    def evaluate(**kw):
        calls.append("evaluate")
        assert kw["method"] == native
        assert ("generated_suite_dir" in kw) == external
        return dict(method=native, instance_id=job["instance_id"], method_target_id=job["method_target_id"],
                    fixed_compile_status="passed", fixed_test_status="passed", buggy_compile_status="passed",
                    buggy_test_status="failed", strict_real_bug_detected=True)

    stand_in("run_evosuite_fixed_buggy_evaluation", evaluate if external else AssertionError())
    stand_in("run_fixed_buggy_evaluation", evaluate if not external else AssertionError())

    def metrics(**kw):
        calls.append("metrics")
        assert kw["method"] == native
        assert ("generated_suite_dir" in kw) == external
        return {"status": "passed", "target_method_branch_site_covered": 1,
                "target_method_branch_site_total": 2}, output / "metrics/test.json"

    stand_in("collect_target_metrics", metrics)
    monkeypatch.delenv("BUGFORGE_FAST_WORKSPACE_ROOT", raising=False)
    monkeypatch.delenv("BUGFORGE_TEMPORARY_WORKSPACE_ROOT", raising=False)
    monkeypatch.setenv("BUGFORGE_DEFECTS4J_ROOT", str(tmp_path))
    assert pipeline.main([*args, "--experiment-id", "native"]) == 0
    assert calls == ["generate", "evaluate", "metrics"]
    row = measure(output, job, setting)
    assert row["method"] == technique and row["detected"]
    assert row["metrics"]["BC"] == [1, 2]


def test_ktester_uses_selected_provider_without_credentials_in_task(tmp_path, monkeypatch):
    path = tmp_path / "model.json"
    write_json(path, {"openai": {"model": "selected", "base_url": "https://example.invalid",
                                  "api_key_env": "TEST_KTESTER_KEY"}})
    monkeypatch.setenv("TEST_KTESTER_KEY", "fixture-value")
    monkeypatch.setenv("OPENAI_API_KEY", "wrong-provider")
    values = _resolve_ktester_llm_config(explicit_model="", explicit_api_key="",
                                         explicit_api_base_url="", config_path=path)
    assert values["model"] == "selected" and values["api_key"] == "fixture-value"
    job = catalog()["defects4j"][0]
    argv = native_args(Setting("defects4j", "ds41", technique="ktester"), job, path, tmp_path)
    assert "fixture-value" not in json.dumps(argv)


@pytest.mark.parametrize("exit_code,has_test", [(0, True), (0, False), (1, False)])
def test_evosuite_generator_outcomes(tmp_path, monkeypatch, exit_code, has_test):
    job = catalog()["defects4j"][0]
    monkeypatch.setattr(java_build, "ensure_evosuite_ready", lambda _: {"status": "ready"})
    monkeypatch.setattr(java_build, "_export_property", lambda **kw: ".")
    monkeypatch.setattr(java_build, "_resolve_evosuite_target_symbols", lambda **kw: {})
    monkeypatch.setattr(java_build, "build_gate_env", lambda _: {})

    def generate(command, **kw):
        assert "-Dsearch_budget=60" in command and command[command.index("-seed") + 1] == "1"
        out = Path(next(arg.split("=", 1)[1] for arg in command if arg.startswith("-Dtest_dir=")))
        name = "test0" if has_test else "notGeneratedAnyTest"
        (out / "T_ESTest.java").write_text("class T_ESTest { @Test public void " + name + "() {} }")
        return CompletedProcess(command, exit_code, "", "")

    monkeypatch.setattr(java_build, "_run", generate)
    args = dict(experiment_root=tmp_path, instance_id=job["instance_id"], target_handle=job["frozen_target"],
                fixed_workspace_dir=tmp_path, defects4j_root=tmp_path)
    if exit_code:
        with pytest.raises(RuntimeError, match="EvoSuite exited"):
            java_build.run_evosuite_baseline(**args)
    else:
        result, _ = java_build.run_evosuite_baseline(**args)
        assert bool(result["artifacts"]["generated_suite_dir"]) == has_test
        assert bool(result["final_test_suite_path"]) == has_test


@pytest.mark.parametrize("failure", [True, False])
def test_ktester_runs_only_in_isolated_copy(tmp_path, monkeypatch, failure):
    job = catalog()["defects4j"][0]
    source = tmp_path / "upstream/code/tools/llm_api.py"
    source.parent.mkdir(parents=True)
    original = "class LLMCaller:\n    def _generation(self, prompt):\n        pass\n"
    source.write_text(original)
    fixed = tmp_path / "fixed"
    fixed.mkdir()
    monkeypatch.setattr(ktester_baseline, "_export_property", lambda **kw: "src/test/java")
    monkeypatch.setattr(ktester_baseline, "_reset_symlink", lambda *args: None)
    monkeypatch.setattr(ktester_baseline, "_align_dataset_info_with_ktester_index", lambda **kw: {})
    commands = []

    def generate(command, *, cwd, env, **kw):
        commands.append(command[1])
        assert cwd != source.parents[1] and (cwd / "tools/_bugforge_output_protocol.py").is_file()
        assert env["KTESTER_OPENAI_API_KEY"] == "test-only-value"
        settings = (cwd / "settings.py").read_text()
        assert "test-only-value" not in settings
        assert "TEMPERATURE = 0.0" in settings
        assert env["BUGFORGE_KTESTER_RECORD_FULL_IO"] == "0"
        assert json.loads(env["BUGFORGE_KTESTER_REQUEST_OPTIONS"]) == {
            "temperature": 0.0, "extra_body": {"thinking": {"type": "disabled"}}}
        return {"status": "failed" if failure else "passed"}

    monkeypatch.setattr(ktester_baseline, "_run", generate)
    config = json.loads((ROOT / "configs/ds41.example.json").read_text())
    config["openai"]["temperature"] = 0.0
    write_json(tmp_path / "model.json", config)
    args = dict(experiment_root=tmp_path / "out", instance_id=job["instance_id"],
                method_target_id=job["method_target_id"], target_handle=job["frozen_target"],
                fixed_workspace_dir=fixed, defects4j_root=tmp_path, ktester_root=tmp_path / "upstream",
                ktester_api_key="test-only-value", config_path=tmp_path / "model.json",
                keep_workspace=False)
    if failure:
        with pytest.raises(RuntimeError, match="KTester preparation_project_index failed"):
            ktester_baseline.run_ktester_baseline(**args)
        assert commands == ["preparation.py"]
    else:
        result, _ = ktester_baseline.run_ktester_baseline(**args)
        assert commands == ["preparation.py", "generate_unit_test.py"]
        assert result["failure_class"] == "ktester_no_generated_tests"
        assert not result["artifacts"]["generated_suite_dir"]
    assert source.read_text() == original
    assert not (source.parent / "_bugforge_output_protocol.py").exists()


def test_ktester_protocol_passes_options_and_logs_usage_only(tmp_path, monkeypatch):
    request = {}
    reply = '{"groups":[{"group":"example","cases":[]}]}'

    def complete(**kwargs):
        request.update(kwargs)
        choice = SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content=reply))
        return SimpleNamespace(choices=[choice], usage={"prompt_tokens": 6, "completion_tokens": 4})

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=complete)))
    caller = SimpleNamespace(gpt=client, model="deepseek-test", temperature=0.2, base_message=[])
    usage, log = tmp_path / "usage.jsonl", tmp_path / "format.jsonl"
    monkeypatch.setenv("BUGFORGE_KTESTER_REQUEST_OPTIONS", json.dumps({
        "temperature": 0.1, "extra_body": {"thinking": {"type": "disabled"}}}))
    monkeypatch.setenv("BUGFORGE_KTESTER_USAGE_PATH", str(usage))
    monkeypatch.setenv("BUGFORGE_KTESTER_FORMAT_LOG", str(log))
    monkeypatch.delenv("BUGFORGE_KTESTER_RECORD_FULL_IO", raising=False)
    result = ktester_output_protocol.generation(caller, "test", json_mode=True)
    assert ktester_output_protocol.parse_cases(result) == json.loads(reply)["groups"]
    assert request["temperature"] == 0.1
    assert request["extra_body"]["thinking"]["type"] == "disabled"
    assert request["response_format"] == {"type": "json_object"}
    assert json.loads(usage.read_text())["token_usage"]["total_tokens"] == 10
    assert "response_text" not in json.loads(log.read_text())

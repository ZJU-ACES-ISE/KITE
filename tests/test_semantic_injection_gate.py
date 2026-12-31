"""Exercise injection, selection and counting without Defects4J or a model service."""
import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from support import pipeline
from agent.injector.executor import runner, semantic_validator as validator
from agent.injector.executor.types import GateResult
from agent.tester.case_builder import build_tester_case_from_injector
from agent.tester.suite_runner import _load_phase2_plan_bundles


@pytest.mark.parametrize("reported,aligned,bug,expected", [
    ("reject", False, False, "reject"),
    (" REJECT ", True, True, "reject"),
    ("pass", True, True, "pass"),
    ("pass", False, True, "uncertain"),
    ("pass", True, False, "uncertain"),
    ("uncertain", True, True, "uncertain"),
    ("uncertain", False, False, "uncertain"),
    ("", True, True, "uncertain"),
    ("not reject", False, False, "uncertain"),
])
def test_only_explicit_reject_can_veto(reported, aligned, bug, expected):
    response = validator.SemanticValidationResponse(
        verdict=reported, intent_aligned=aligned, bug_injected=bug)
    assert validator._normal_verdict(response) == expected


@pytest.mark.parametrize("review,expected,semantic_pass", [
    ("reject", "rejected_semantic", False),
    ("uncertain", "accepted_structural", None),
    ("pass", "accepted_structural", True),
    ("llm_failed", "accepted_structural", None),
    ("compile_failed", "rejected_compile", None),
])
def test_executor_feedback_and_diagnostics(tmp_path, monkeypatch, review, expected, semantic_pass):
    phase_dir = tmp_path / "example/injector/target/phase2"
    phase = phase_dir / "phase2_result.json"
    selected = phase_dir / "skills/skill/selected_plan.json"
    selected.parent.mkdir(parents=True)
    phase.write_text(json.dumps({
        "selected_skills": [{"skill_id": "skill"}],
        "per_skill_results": [{"selected_plan_id": "p"}],
    }))
    method = "public boolean valid(int value) { return value >= 0; }"
    target = dict(instance_id="example", method_target_id="target", file_path="Example.java",
                  class_name="Example", method_signature="valid(int)", method_source=method,
                  start_line=2, end_line=2)
    plan = dict(plan_id="p", skill_id="skill", target_handle=target, primary_unit_id="u",
                diffs=[dict(diff_id="d", anchor={"view_kind": "method_decl"},
                            before="value >= 0", after="value > 0")])
    selected.write_text(json.dumps(dict(status="passed", selected_plan_id="p",
                                        skill_id="skill", plan=plan)))
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / ".defects4j.config").touch()
    source = workspace / "Example.java"
    original = "class Example {\n" + method + "\n}\n"
    source.write_text(original)
    monkeypatch.setenv("BUGFORGE_INJECTOR_SEMANTIC_VALIDATION", "1")
    monkeypatch.setattr(runner, "_prepare_workspace",
                        lambda *a, **kw: (tmp_path, workspace, ["defects4j"], [], []))
    compile_status = "failed" if review == "compile_failed" else "passed"
    monkeypatch.setattr(runner, "run_gate", lambda *a, **kw: GateResult("compile", compile_status))
    monkeypatch.setattr(validator, "load_agent_config", lambda _: {})
    monkeypatch.setattr(validator, "prefer_chat_completions", lambda _: False)
    client = Mock()
    client.responses.parse.return_value = SimpleNamespace(
        output_parsed=validator.SemanticValidationResponse(
            verdict=review, intent_aligned=True, bug_injected=True),
        usage=None,
    )
    setup = Mock(return_value=(client, {}, "offline"))
    if review == "llm_failed":
        setup.side_effect = RuntimeError("review unavailable")
    monkeypatch.setattr(validator.SemanticInjectionValidator, "_openai_client", setup)

    stage = pipeline._execute_selected_plans(phase, tmp_path, None)
    trace_path, = (phase_dir.parent / "executor").glob("*/execution_trace.json")
    trace = json.loads(trace_path.read_text())
    assert trace["final_status"] == expected, trace
    assert stage["executor_final_statuses"] == [expected]
    assert bool(stage["semantic_validation_failures"]) == (review == "llm_failed")
    if review == "compile_failed":
        setup.assert_not_called()
    else:
        result = trace["semantic_validation"]
        assert result["enforcement_mode"] == "reject_only"
        assert result["semantic_pass"] is semantic_pass
        assert result["status"] == ("llm_failed" if review == "llm_failed" else "completed")
        if review != "llm_failed":
            assert result["verdict"] == result["reported_verdict"] == review
    accepted = ["p"] if expected == "accepted_structural" else []
    assert source.read_text() == (original.replace(">=", ">") if accepted else original)
    assert [b["plan_id"] for b in _load_phase2_plan_bundles(phase)] == accepted
    diagnostics = pipeline._build_executor_diagnostics(phase)
    assert diagnostics["selected_plan_count"] == 1
    assert diagnostics["accepted_plan_ids"] == accepted
    assert diagnostics["executor_rejected_semantic_count"] == int(review == "reject")
    assert diagnostics["semantic_validation_pass_count"] == int(review == "pass")
    if review == "llm_failed":
        assert diagnostics["semantic_validation_status_counts"] == {"llm_failed": 1}
        assert not diagnostics["semantic_validation_verdict_counts"]
    if review == "uncertain":
        assert diagnostics["semantic_validation_verdict_counts"] == {"uncertain": 1}
    if review == "reject":
        with pytest.raises(ValueError, match="semantically rejected"):
            build_tester_case_from_injector(selected_plan_path=selected, execution_trace_path=trace_path)

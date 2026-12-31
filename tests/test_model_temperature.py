"""Check sampling options at the SDK boundary without contacting a provider."""

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from agent.injector import phase2_plan_agent, target_semantics
from agent.injector.executor import semantic_validator
from agent.model_request_options import model_temperature
from agent.target_context import agent_recall
from agent.tester import baseline_agent, coverup_agent, mutation_agent, mutgen_guidance, variant_agent

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


class RequestCaptured(BaseException):
    """Stop at the first call, before any agent error handling or retries."""


def test_temperature_defaults():
    assert model_temperature({}) == 0.1
    assert model_temperature({"temperature": None}) == 0.1
    assert model_temperature({"temperature": 0}) == 0.0


@pytest.fixture(params=["gpt54", "ds41", "responses"])
def capture(request, tmp_path, monkeypatch):
    native = request.param == "responses"
    backend = "gpt54" if native else request.param
    config = json.loads((CONFIGS / f"{backend}.example.json").read_text(encoding="utf-8"))
    options = config["openai"]
    options["api_key"] = "offline-only"
    if native:
        options.update(force_chat_completions=False, temperature=0.0)
    path = tmp_path / "model.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    client = Mock()
    client.chat.completions.create.side_effect = RequestCaptured
    client.responses.parse.side_effect = RequestCaptured
    endpoint = client.responses.parse if native else client.chat.completions.create

    def check(module, invoke):
        monkeypatch.setattr(module, "OpenAI", Mock(return_value=client))
        client.reset_mock()
        with pytest.raises(RequestCaptured):
            invoke(str(path))
        endpoint.assert_called_once()
        assert endpoint.call_args.kwargs["model"] == options["model"]
        assert endpoint.call_args.kwargs["temperature"] == (0.0 if native else 0.1)

    return check


def test_context_and_injection_temperature(capture, monkeypatch):
    capture(target_semantics, lambda p: target_semantics._normalize_with_llm({}, {}, config_path=p))
    capture(agent_recall, lambda p: agent_recall.TargetContextRecallAgentClient(p).decide_next_round({}))
    capture(phase2_plan_agent, lambda p: phase2_plan_agent.Phase2PlanAgentClient(p).generate_plans({}))
    monkeypatch.setattr(semantic_validator, "build_semantic_validation_payload", Mock(return_value={}))
    capture(semantic_validator, lambda p: semantic_validator.SemanticInjectionValidator(config_path=p).validate(
        None, None, original_file_text="", updated_file_text=""))


@pytest.mark.parametrize("module,agent,kwargs", [
    (baseline_agent, baseline_agent.TesterBaselineAgent, {"prompt_mode": mode})
    for mode in ("kite_default", "direct_llm_one_shot", "chatunitest_iterative", "mutgen_paper_strict")
] + [
    (variant_agent, variant_agent.TesterVariantAgent, {"candidate_source": "class T {}"}),
    (mutation_agent, mutation_agent.TesterMutationAgent,
     {"generation_mode": "repair", "current_candidate_source": "class T {}"}),
    (coverup_agent, coverup_agent.CoverupAgent,
     {"generation_mode": "generate_full_test", "snapshot": None, "segment": None}),
])
def test_generation_temperature(capture, monkeypatch, module, agent, kwargs):
    monkeypatch.setattr(agent, "_build_payload", Mock(return_value={}))
    capture(module, lambda p: agent(config_path=p).generate(None, round_index=1, **kwargs))


def test_method_summary_temperature(capture, tmp_path):
    handle = SimpleNamespace(method_source="void f() {}", instance_id="i", method_target_id="t",
                             class_name="A", method_signature="f()")
    case = SimpleNamespace(target_handle=handle)
    capture(mutgen_guidance, lambda p: mutgen_guidance.summarize_target_method(
        case, cache_dir=tmp_path, config_path=p))

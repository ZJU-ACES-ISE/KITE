from contextlib import contextmanager
from types import SimpleNamespace
from pathlib import Path
from unittest.mock import Mock
import pytest
from support import pipeline as run

class Recorder:
    def __init__(self):self.rows=[]
    @contextmanager
    def stage(self,name):
        state={};yield state;self.rows.append({'stage':name,**state})
    def record_stage(self,**row):self.rows.append(row)

def arguments(**overrides):
    values=dict(method='ours',method_target_id='mtu:x',instance_id='defects4j:Cli:19',
        config_path='',same_class_limit=2,related_test_limit=4,graph_limit=4,
        retrieval_mode='agent_iterative',max_recall_rounds=3,max_tools_per_round=3,
        disallow_agent_fallback=True,topN_units=50,topM_skills=4,
        skill_retrieval_mode='dual',disable_injection_enhancement=False)
    return SimpleNamespace(**dict(values,**overrides))

def setup_context(monkeypatch,tmp_path):
    target=run.TargetHandle.from_payload({'instance_id':'defects4j:Cli:19','method_target_id':'mtu:x'})
    monkeypatch.setattr(run,'_load_frozen_target_handle_payload',lambda args:{})
    monkeypatch.setattr(run,'build_instance_records',lambda **kwargs:[{}])
    monkeypatch.setattr(run,'build_repo_context_index',lambda *args,**kwargs:{})
    monkeypatch.setattr(run,'_select_runtime_primary_target',lambda **kwargs:{})
    monkeypatch.setattr(run,'_build_target_handle_from_runtime_primary',lambda **kwargs:target)
    monkeypatch.setattr(run,'_assert_frozen_target_identity',lambda *args,**kwargs:None)
    monkeypatch.setattr(run,'materialize_shared_context_session',lambda *args,**kwargs:tmp_path/'shared.json')
    return target

@pytest.mark.parametrize('light',[True,False])
def test_context_mode_dispatch_and_default_preserved(monkeypatch,tmp_path,light):
    setup_context(monkeypatch,tmp_path)
    mode='direct_llm_light_context' if light else 'agent_iterative'
    session=SimpleNamespace(retrieval_mode=mode,notes=['single_round_baseline'])
    simple=Mock(return_value=session);agent=Mock(return_value=session);base=Mock(return_value='base')
    monkeypatch.setattr('support.kite_static_context.build_kite_class_local_context_session',simple)
    monkeypatch.setattr(run,'build_shared_context_session',agent)
    monkeypatch.setattr(run,'build_target_context_base',base)
    recorder=Recorder();run._run_full_target_context(args=arguments(retrieval_mode=mode),experiment_root=tmp_path,recorder=recorder)
    if light:
        simple.assert_called_once();agent.assert_not_called();base.assert_not_called()
        assert 'single_round_baseline' not in session.notes
        assert 'kite_without_agentic_context' in session.notes
    else:
        simple.assert_not_called();agent.assert_called_once();base.assert_called_once()
        assert agent.call_args.kwargs['allow_agent_fallback'] is False
    assert recorder.rows[0]['extra']['retrieval_mode']==mode

def test_light_context_keeps_directllm_static_content_without_llm_normalization(monkeypatch,tmp_path):
    target=run.TargetHandle.from_payload({'instance_id':'defects4j:Cli:19','method_target_id':'mtu:x'})
    base=Mock(return_value='base');same=Mock(return_value={'sibling_methods':[]});related=Mock(return_value={'tests':[]})
    monkeypatch.setattr(run,'build_target_context_base',base);monkeypatch.setattr(run,'expand_same_class',same);monkeypatch.setattr(run,'get_related_tests',related)
    session=run._build_direct_llm_light_context_session(target_handle=target,experiment_root=tmp_path,same_class_limit=2,related_test_limit=4)
    assert base.call_args.kwargs['allow_llm_normalization'] is False
    assert same.call_args.kwargs['limit']==2 and related.call_args.kwargs['limit']==4
    assert session.planner_trace==[] and session.options['graph_limit']==0
    assert session.options['planner_disabled'] is True

@pytest.mark.parametrize('disabled',[True,False])
def test_injector_bypass_or_explicit_shared_context(monkeypatch,tmp_path,disabled):
    context=Mock(return_value=({'instance_id':'defects4j:Cli:19','method_target_id':'mtu:x'},tmp_path/'shared.json',tmp_path))
    monkeypatch.setattr(run,'_run_full_target_context',context)
    phase2=Mock(return_value=(SimpleNamespace(selected_skills=[]),tmp_path/'phase2.json'))
    monkeypatch.setattr(run,'run_injector_phase2_from_target',phase2)
    monkeypatch.setattr(run,'_phase2_plan_generation_failures',lambda path:[])
    monkeypatch.setattr(run,'_selected_plan_paths',lambda path:[])
    recorder=Recorder();_,path,_=run._run_full_context_and_injector(args=arguments(disable_injection_enhancement=disabled),experiment_root=tmp_path,recorder=recorder)
    context.assert_called_once()
    if disabled:
        phase2.assert_not_called();payload=run.load_json(path)
        assert payload['mode']=='kite_without_synthetic_bug_guidance'
        assert payload['selected_skills']==[] and payload['per_skill_results']==[]
        assert payload['artifacts']['shared_context_session']==str(tmp_path/'shared.json')
        assert recorder.rows[0]['status']=='skipped'
    else:
        phase2.assert_called_once()
        assert phase2.call_args.kwargs['shared_context_session_path']==tmp_path/'shared.json'
        assert phase2.call_args.kwargs['top_m']==4


def test_existing_pool_modes_match_ablation_names():
    from agent.injector.skill_router import normalize_skill_retrieval_mode
    assert normalize_skill_retrieval_mode('without_structural')=='semantic_only'
    assert normalize_skill_retrieval_mode('without_semantic')=='structural_only'

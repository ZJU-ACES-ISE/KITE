from __future__ import annotations

import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from agent.tester.baseline_agent import (SingleBaselineDraftResponse,
    BatchBaselineDraftResponse, BaselineDraftResponse)
from agent.tester.structured_generation import (extract_single_json_object,
    request_structured_generation, StructuredGenerationError, write_generation_artifacts)
from support.pipeline import _record_tester_agent_calls, _write_cost_summary
from support.run_metrics import MetricsRecorder, read_jsonl

CANDIDATE = {"test_file_path": "src/test/java/ExampleTest.java", "test_class_name": "ExampleTest",
    "test_source": 'public class ExampleTest { String v = "{\\\"x\\\":1}"; }'}
VALID = {"should_accept": True, "rationale": "Exercise fixed behavior", "candidate": CANDIDATE}


def completion(text, finish_reason="stop"):
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text, refusal=None),
        finish_reason=finish_reason)], usage={"prompt_tokens": 10, "completion_tokens": 4, "total_tokens": 14})


class ParsingTests(unittest.TestCase):
    def test_preserves_embedded_braces_and_escaped_strings(self):
        self.assertEqual(json.loads(extract_single_json_object(json.dumps(VALID))), VALID)

    def test_accepts_one_complete_json_fence(self):
        self.assertEqual(json.loads(extract_single_json_object("```json\n" + json.dumps(VALID) + "\n```")), VALID)

    def test_rejects_reproduced_duplicate_suffix(self):
        with self.assertRaises(ValueError):
            extract_single_json_object(json.dumps(VALID) + '],"candidate":' + json.dumps(CANDIDATE) + '}')

    def test_rejects_two_objects_prose_and_truncation(self):
        for bad in [json.dumps(VALID) + json.dumps(VALID), "Result: " + json.dumps(VALID),
                    json.dumps(VALID)[:-2], '[{"candidate":{}}]', '{} explanation {x}']:
            with self.subTest(bad=bad[:40]), self.assertRaises(ValueError):
                extract_single_json_object(bad)

    def test_rejects_duplicate_keys_and_schema_echo(self):
        for bad in ['{"should_accept":true,"should_accept":false}',
                    json.dumps(SingleBaselineDraftResponse.model_json_schema())]:
            with self.assertRaises(ValueError):
                extract_single_json_object(bad)

    def test_single_and_batch_wire_contracts_do_not_overlap(self):
        single=SingleBaselineDraftResponse.model_json_schema()["properties"]
        batch=BatchBaselineDraftResponse.model_json_schema()["properties"]
        self.assertIn("candidate",single); self.assertNotIn("candidates",single)
        self.assertIn("candidates",batch); self.assertNotIn("candidate",batch)
        with self.assertRaises(ValueError):
            SingleBaselineDraftResponse.model_validate(dict(VALID,candidates=[CANDIDATE]))

    def test_unknown_candidate_fields_are_rejected(self):
        bad=deepcopy(VALID);bad['candidate']['candidates']=[]
        with self.assertRaises(ValueError):SingleBaselineDraftResponse.model_validate(bad)


class RequestTests(unittest.TestCase):
    def invoke(self, client, *, config=None, response_model=SingleBaselineDraftResponse, candidate_limit=1):
        cfg={"openai":{"model":"gpt-6-luna","force_chat_completions":True,"reasoning_effort":"none"},
            "max_retries":2,"record_full_io":True}
        if config: cfg.update(config)
        with patch("agent.tester.structured_generation.time.sleep"):
            return request_structured_generation(client=client,config=cfg,api_key_source="test",
                response_model=response_model,system_prompt="Generate a test.",payload={"task":"test"},
                trace_payload={"task":"test"},temperature=.1,failure_label="tester_baseline_agent",
                candidate_limit=candidate_limit)

    def test_strict_schema_is_sent_with_luna_options(self):
        client=MagicMock();client.chat.completions.create.return_value=completion(json.dumps(VALID))
        result,meta=self.invoke(client); call=client.chat.completions.create.call_args.kwargs
        self.assertTrue(result.should_accept);self.assertEqual(call["reasoning_effort"],"none")
        fmt=call["response_format"];self.assertEqual(fmt["type"],"json_schema");self.assertTrue(fmt["json_schema"]["strict"])
        schema=fmt["json_schema"]["schema"];self.assertFalse(schema["additionalProperties"])
        self.assertEqual(set(schema["required"]),set(schema["properties"]))
        self.assertNotIn("candidates",schema["properties"]);self.assertEqual(meta["token_usage"]["total_tokens"],14)
        prompt_schema=json.loads(call['messages'][0]['content'].split('matching this schema:\n',1)[1].split('\nOutput exactly',1)[0])
        self.assertEqual(prompt_schema,schema)

    def test_invalid_tail_gets_corrective_retry_and_all_tokens(self):
        bad=json.dumps(VALID)+'] ,"candidate":{} }'
        client=MagicMock();client.chat.completions.create.side_effect=[completion(bad),completion(json.dumps(VALID))]
        result,meta=self.invoke(client);calls=client.chat.completions.create.call_args_list
        self.assertTrue(result.should_accept);self.assertEqual(len(calls),2);self.assertEqual(len(calls[1].kwargs['messages']),4)
        self.assertEqual(calls[1].kwargs['messages'][-2]['content'],bad)
        self.assertIn("invalid",calls[1].kwargs['messages'][-1]['content'])
        self.assertEqual(meta['token_usage']['total_tokens'],28)
        self.assertEqual(meta['response_attempts'][0]['response_text'],bad)

    def test_repair_flag_conflict_gets_specific_correction_without_changing_candidate(self):
        bad = deepcopy(VALID); bad['should_accept'] = False
        client = MagicMock()
        client.chat.completions.create.side_effect = [completion(json.dumps(bad)), completion(json.dumps(VALID))]
        result, meta = self.invoke(client)
        calls = client.chat.completions.create.call_args_list
        self.assertEqual(meta['response_attempts'][0]['validation_error'], 'rejected_response_must_not_supply_candidate')
        self.assertIn('NEW candidate', calls[0].kwargs['messages'][0]['content'])
        correction = calls[1].kwargs['messages'][-1]['content']
        self.assertIn('keep its full code and set should_accept=true', correction)
        self.assertIn('candidate=null', correction)
        self.assertTrue(result.should_accept)
        self.assertEqual(result.candidate.test_source, CANDIDATE['test_source'])
        self.assertEqual(meta['token_usage']['total_tokens'], 28)

    def test_repeated_flag_conflict_still_fails_and_keeps_raw_output(self):
        bad = deepcopy(VALID); bad['should_accept'] = False
        client = MagicMock(); client.chat.completions.create.return_value = completion(json.dumps(bad))
        with self.assertRaises(StructuredGenerationError) as err:
            self.invoke(client)
        self.assertEqual(len(err.exception.agent_meta['response_attempts']), 2)
        self.assertFalse(json.loads(err.exception.agent_meta['response_attempts'][0]['response_text'])['should_accept'])

    def test_legitimate_no_candidate_response_is_preserved_for_single_and_batch(self):
        for model, data in [
            (SingleBaselineDraftResponse, {'should_accept': False, 'rationale': 'insufficient evidence', 'candidate': None}),
            (BatchBaselineDraftResponse, {'should_accept': False, 'rationale': 'insufficient evidence', 'candidates': []}),
        ]:
            with self.subTest(model=model.__name__):
                client = MagicMock(); client.chat.completions.create.return_value = completion(json.dumps(data))
                result, meta = self.invoke(client, response_model=model)
                self.assertFalse(result.should_accept)
                self.assertEqual(meta['status'], 'passed')
                self.assertEqual(client.chat.completions.create.call_count, 1)

    def test_complete_looking_truncated_response_is_retried(self):
        client=MagicMock();client.chat.completions.create.side_effect=[completion(json.dumps(VALID),'length'),completion(json.dumps(VALID))]
        _,meta=self.invoke(client);self.assertEqual(len(meta['response_attempts']),2)
        self.assertIn('incomplete_structured_response',meta['response_attempts'][0]['validation_error'])

    def test_empty_candidate_is_never_accepted(self):
        bad=deepcopy(VALID);bad['candidate']['test_source']=' '
        client=MagicMock();client.chat.completions.create.return_value=completion(json.dumps(bad))
        with self.assertRaises(StructuredGenerationError) as err:self.invoke(client)
        self.assertTrue(err.exception.format_only);self.assertEqual(err.exception.agent_meta['token_usage']['total_tokens'],28)

    def test_exhaustion_keeps_usage_and_raw_responses(self):
        client=MagicMock();client.chat.completions.create.return_value=completion(json.dumps(VALID)+' extra')
        with self.assertRaises(StructuredGenerationError) as err:self.invoke(client)
        with tempfile.TemporaryDirectory() as td:
            write_generation_artifacts(td,err.exception.agent_meta)
            self.assertEqual(json.loads((Path(td)/'agent_meta.json').read_text())['token_usage']['total_tokens'],28)
            self.assertEqual(len(json.loads((Path(td)/'response_attempts.json').read_text())),2)
            self.assertFalse((Path(td)/'baseline_result.json').exists())

    def test_transport_retry_does_not_fabricate_assistant_output(self):
        client=MagicMock();client.chat.completions.create.side_effect=[TimeoutError('network'),completion(json.dumps(VALID))]
        _,meta=self.invoke(client)
        self.assertEqual(len(client.chat.completions.create.call_args.kwargs['messages']),2)
        self.assertEqual(meta['token_usage']['total_tokens'],14)

    def test_deepseek_uses_json_mode_and_original_thinking_flag(self):
        client=MagicMock();client.chat.completions.create.return_value=completion(json.dumps(VALID))
        self.invoke(client,config={'openai':{'model':'deepseek-v4.1-flash','force_chat_completions':True}})
        call=client.chat.completions.create.call_args.kwargs
        self.assertEqual(call['response_format'],{'type':'json_object'})
        self.assertEqual(call['extra_body'],{'thinking':{'type':'disabled'}})

    def test_batch_mode_retains_multiple_candidates(self):
        batch={'should_accept':True,'rationale':'two candidates','candidates':[CANDIDATE,CANDIDATE]}
        client=MagicMock();client.chat.completions.create.return_value=completion(json.dumps(batch))
        result,_=self.invoke(client,response_model=BatchBaselineDraftResponse,candidate_limit=2)
        self.assertEqual(len(result.candidates),2)

    def test_native_responses_route_is_preserved(self):
        client=MagicMock();client.responses.parse.return_value=SimpleNamespace(
            output_parsed=SingleBaselineDraftResponse.model_validate(VALID),usage=None)
        self.invoke(client,config={'openai':{'model':'gpt-4.1-mini'}})
        client.responses.parse.assert_called_once();client.chat.completions.create.assert_not_called()

    def test_temperature_persists_across_endpoint_fallback(self):
        client = MagicMock()
        client.responses.parse.side_effect = ValueError("invalid response")
        client.chat.completions.create.return_value = completion(json.dumps(VALID))
        _, meta = self.invoke(client, config={"openai": {
            "model": "gpt-4.1-mini", "force_chat_completions": False, "temperature": 0.35}})
        self.assertEqual(client.responses.parse.call_args.kwargs["temperature"], 0.35)
        self.assertEqual(client.chat.completions.create.call_args.kwargs["temperature"], 0.35)
        self.assertEqual(meta["temperature"], 0.35)

    def test_full_io_false_does_not_persist_response_text(self):
        client=MagicMock();client.chat.completions.create.return_value=completion(json.dumps(VALID))
        _,meta=self.invoke(client,config={'record_full_io':False})
        self.assertNotIn('response_text',meta['response_attempts'][0]);self.assertFalse(meta['trace_payload'])

    def test_failed_invocation_is_recorded_once_as_failed_and_costed(self):
        client=MagicMock();client.chat.completions.create.return_value=completion(json.dumps(VALID)+'extra')
        with self.assertRaises(StructuredGenerationError) as err:self.invoke(client)
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);method=root/'Demo'/'tester'/'mtu';invocation=method/'baseline'/'round_01'
            write_generation_artifacts(invocation,dict(err.exception.agent_meta,prompt_mode='chatunitest_iterative'))
            recorder=MetricsRecorder(experiment_id='test',metrics_dir=root/'metrics',method='chatunitest_style',
                project='Demo',instance_id='defects4j:Demo:1',method_target_id='mtu:test')
            for _ in range(2):_record_tester_agent_calls(recorder=recorder,tester_result_path=method/'single_suite'/'tester_run_result.json')
            rows=read_jsonl(recorder.paths['agent_calls']);self.assertEqual(len(rows),1);self.assertFalse(rows[0]['success'])
            cost=json.loads(_write_cost_summary(recorder=recorder).read_text());self.assertEqual(cost['total_tokens'],28)


if __name__=='__main__':unittest.main()

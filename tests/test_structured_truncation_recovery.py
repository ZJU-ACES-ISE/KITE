"""Offline regressions for explicit output-length recovery; no provider calls."""
from __future__ import annotations

import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from pydantic import BaseModel

from agent.structured_output import (
    StructuredGenerationError, request_structured_generation, write_generation_artifacts,
)
from agent.tester.baseline_agent import SingleBaselineDraftResponse, BatchBaselineDraftResponse

CANDIDATE = {
    "test_file_path": "src/test/java/ExampleTest.java",
    "test_class_name": "ExampleTest",
    "test_source": "import org.junit.Test; import static org.junit.Assert.*; "
                   "public class ExampleTest { @Test public void value() { assertEquals(2, 1+1); } }",
}
VALID = {"should_accept": True, "rationale": "Check the fixed contract.", "candidate": CANDIDATE}
PARTIAL = '{"should_accept":true,"rationale":"' + "discard_this_partial_response " * 2000


def completion(text, reason="stop"):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=text, refusal=None), finish_reason=reason)],
        usage={"prompt_tokens": 10, "completion_tokens": 4, "total_tokens": 14},
    )


class PlanResponse(BaseModel):
    rationale: str
    diff: str


class TruncationRecoveryTests(unittest.TestCase):
    def invoke(self, client, *, retries=2, record=True, config=None,
               model=SingleBaselineDraftResponse, limit=1, events=None):
        cfg = {"openai": {"model": "deepseek-v4.1-flash"},
               "max_retries": retries, "record_full_io": record}
        if config:
            cfg.update(config)
        with patch("agent.structured_output.time.sleep"):
            return request_structured_generation(
                client=client, config=cfg, api_key_source="offline-test",
                response_model=model, system_prompt="Generate the requested result.",
                payload={"task": "offline-test", "previous_feedback": {"compile_status": "failed"}},
                trace_payload={"task": "offline-test"}, temperature=0.1,
                failure_label="offline", candidate_limit=limit,
                event_callback=(lambda event, **kw: events.append((event, kw))) if events is not None else None,
            )

    def assert_clean_restart(self, first, retry, partial=PARTIAL):
        self.assertEqual(first["messages"], retry["messages"][:2])
        self.assertEqual(len(retry["messages"]), 3)
        self.assertEqual(retry["messages"][-1]["role"], "user")
        correction = retry["messages"][-1]["content"]
        self.assertLess(len(correction), 2500)
        self.assertNotIn(partial, json.dumps(retry["messages"]))
        self.assertNotIn("discard_this_partial_response", json.dumps(retry["messages"]))
        self.assertIn("partial response has been discarded", correction)
        self.assertIn("two short sentences", correction)
        for key in set(first) | set(retry):
            if key != "messages":
                self.assertEqual(first.get(key), retry.get(key))

    def test_length_restart_discards_partial_and_accounts_both_calls(self):
        client = MagicMock()
        client.chat.completions.create.side_effect = [completion(PARTIAL, "length"), completion(json.dumps(VALID))]
        result, meta = self.invoke(client)
        calls = [c.kwargs for c in client.chat.completions.create.call_args_list]
        self.assert_clean_restart(*calls)
        self.assertEqual(result.candidate.test_source, CANDIDATE["test_source"])
        self.assertEqual(meta["token_usage"]["total_tokens"], 28)
        self.assertEqual(meta["response_attempts"][0]["response_text"], PARTIAL)
        recovery = meta["response_attempts"][0]["truncation_recovery"]
        self.assertFalse(recovery["partial_response_replayed"])
        self.assertTrue(recovery["retry_scheduled"])
        self.assertEqual(meta["max_retries"], 2)
        self.assertEqual(calls[0]["extra_body"], {"thinking": {"type": "disabled"}})

    def test_repeated_length_is_bounded_and_never_salvaged(self):
        client = MagicMock()
        client.chat.completions.create.return_value = completion(json.dumps(VALID), "length")
        with self.assertRaises(StructuredGenerationError) as raised:
            self.invoke(client, retries=3)
        self.assertEqual(client.chat.completions.create.call_count, 3)
        meta = raised.exception.agent_meta
        self.assertTrue(raised.exception.format_only)
        self.assertEqual(meta["token_usage"]["total_tokens"], 42)
        self.assertFalse(meta["response_attempts"][-1]["truncation_recovery"]["retry_scheduled"])
        self.assertTrue(all(len(c.kwargs["messages"]) == 3 for c in client.chat.completions.create.call_args_list[1:]))
        with tempfile.TemporaryDirectory() as td:
            write_generation_artifacts(td, meta)
            attempts = json.loads((Path(td) / "response_attempts.json").read_text())
            self.assertEqual(len(attempts), 3)
            self.assertEqual(attempts[0]["response_text"], json.dumps(VALID))
            self.assertFalse((Path(td) / "baseline_result.json").exists())

    def test_record_full_io_false_still_recovers_without_storing_partial(self):
        client = MagicMock()
        client.chat.completions.create.side_effect = [completion(PARTIAL, "length"), completion(json.dumps(VALID))]
        _, meta = self.invoke(client, record=False)
        self.assertTrue(all("response_text" not in a for a in meta["response_attempts"]))
        self.assertEqual(meta["trace_payload"], {})
        self.assertNotIn("discard_this_partial_response", json.dumps(meta))
        self.assert_clean_restart(*[c.kwargs for c in client.chat.completions.create.call_args_list])

    def test_empty_length_response_also_restarts(self):
        client = MagicMock()
        client.chat.completions.create.side_effect = [completion("", "length"), completion(json.dumps(VALID))]
        result, meta = self.invoke(client)
        self.assertTrue(result.should_accept)
        self.assertEqual(len(client.chat.completions.create.call_args.kwargs["messages"]), 3)
        self.assertEqual(meta["response_attempts"][0]["finish_reason"], "length")

    def test_batch_count_and_schema_are_preserved(self):
        batch = {"should_accept": True, "rationale": "Two requested candidates.", "candidates": [CANDIDATE, CANDIDATE]}
        client = MagicMock()
        client.chat.completions.create.side_effect = [completion(PARTIAL, "length"), completion(json.dumps(batch))]
        result, _ = self.invoke(client, model=BatchBaselineDraftResponse, limit=2)
        self.assertEqual(len(result.candidates), 2)
        calls = [c.kwargs for c in client.chat.completions.create.call_args_list]
        self.assert_clean_restart(*calls)
        self.assertIn("dropping requested candidates", calls[1]["messages"][-1]["content"])

    def test_generic_planner_schema_uses_same_length_recovery(self):
        good = {"rationale": "Grounded in the target.", "diff": "complete edit"}
        client = MagicMock()
        client.chat.completions.create.side_effect = [completion(PARTIAL, "length"), completion(json.dumps(good))]
        result, _ = self.invoke(client, model=PlanResponse)
        self.assertEqual(result.diff, good["diff"])
        self.assertNotIn("class wrapper", client.chat.completions.create.call_args.kwargs["messages"][-1]["content"])
        self.assert_clean_restart(*[c.kwargs for c in client.chat.completions.create.call_args_list])

    def test_maximum_one_attempt_does_not_add_an_extra_call(self):
        client = MagicMock()
        client.chat.completions.create.return_value = completion(PARTIAL, "length")
        with self.assertRaises(StructuredGenerationError) as raised:
            self.invoke(client, retries=1)
        self.assertEqual(client.chat.completions.create.call_count, 1)
        self.assertEqual(raised.exception.agent_meta["token_usage"]["total_tokens"], 14)

    def test_length_then_transport_error_retains_clean_restart(self):
        client = MagicMock()
        client.chat.completions.create.side_effect = [
            completion(PARTIAL, "length"), TimeoutError("offline timeout"), completion(json.dumps(VALID))]
        _, meta = self.invoke(client, retries=3)
        calls = [c.kwargs for c in client.chat.completions.create.call_args_list]
        self.assert_clean_restart(calls[0], calls[1])
        self.assertEqual(calls[1], calls[2])
        self.assertEqual(meta["token_usage"]["total_tokens"], 28)

    def test_non_length_invalid_json_keeps_original_correction_path(self):
        bad = json.dumps(VALID) + " extra"
        client = MagicMock()
        client.chat.completions.create.side_effect = [completion(bad), completion(json.dumps(VALID))]
        _, meta = self.invoke(client)
        msgs = client.chat.completions.create.call_args.kwargs["messages"]
        self.assertEqual(len(msgs), 4)
        self.assertEqual(msgs[-2], {"role": "assistant", "content": bad})
        self.assertNotIn("truncation_recovery", meta["response_attempts"][0])

    def test_non_length_finish_reason_does_not_use_length_recovery(self):
        client = MagicMock()
        client.chat.completions.create.side_effect = [
            completion(json.dumps(VALID), "content_filter"), completion(json.dumps(VALID))]
        _, meta = self.invoke(client)
        self.assertEqual(len(client.chat.completions.create.call_args.kwargs["messages"]), 4)
        self.assertNotIn("truncation_recovery", meta["response_attempts"][0])

    def test_first_successful_request_is_unchanged(self):
        client = MagicMock()
        client.chat.completions.create.return_value = completion(json.dumps(VALID))
        _, meta = self.invoke(client)
        self.assertEqual(client.chat.completions.create.call_count, 1)
        msgs = client.chat.completions.create.call_args.kwargs["messages"]
        self.assertEqual(len(msgs), 2)
        self.assertNotIn("partial response has been discarded", msgs[0]["content"])
        self.assertEqual(meta["token_usage"]["total_tokens"], 14)
        self.assertNotIn("truncation_recovery", meta["response_attempts"][0])

    def test_explicit_no_candidate_is_not_converted_into_fake_success(self):
        decline = {"should_accept": False, "rationale": "Insufficient API context.", "candidate": None}
        client = MagicMock()
        client.chat.completions.create.side_effect = [completion(PARTIAL, "length"), completion(json.dumps(decline))]
        result, _ = self.invoke(client)
        self.assertFalse(result.should_accept)
        self.assertIsNone(result.candidate)

    def test_empty_candidate_after_length_is_still_rejected(self):
        bad = deepcopy(VALID)
        bad["candidate"]["test_source"] = " "
        client = MagicMock()
        client.chat.completions.create.side_effect = [completion(PARTIAL, "length"), completion(json.dumps(bad))]
        with self.assertRaises(StructuredGenerationError):
            self.invoke(client)

    def test_recovery_policy_is_available_to_event_observers(self):
        events = []
        client = MagicMock()
        client.chat.completions.create.side_effect = [completion(PARTIAL, "length"), completion(json.dumps(VALID))]
        self.invoke(client, events=events)
        event = next(kw for event, kw in events if event == "attempt_failed")
        self.assertEqual(event["response_entry"]["truncation_recovery"]["policy"], "restart_without_partial_response")

    def test_responses_output_limit_retries_even_if_partial_parsed_exists(self):
        for parsed in [None, SingleBaselineDraftResponse.model_validate(VALID)]:
            with self.subTest(parsed=parsed is not None):
                client = MagicMock()
                client.responses.parse.return_value = SimpleNamespace(
                    status="incomplete", incomplete_details=SimpleNamespace(reason="max_output_tokens"),
                    output_text=PARTIAL, output_parsed=parsed,
                    usage={"prompt_tokens": 10, "completion_tokens": 4, "total_tokens": 14},
                )
                client.chat.completions.create.return_value = completion(json.dumps(VALID))
                result, meta = self.invoke(client, config={"openai": {"model": "gpt-4.1-mini"}})
                self.assertTrue(result.should_accept)
                self.assertEqual(client.responses.parse.call_count, 1)
                self.assertEqual(client.chat.completions.create.call_count, 1)
                self.assertEqual(len(client.chat.completions.create.call_args.kwargs["messages"]), 3)
                self.assertEqual(meta["response_attempts"][0]["response_text"], PARTIAL)
                self.assertEqual(meta["response_attempts"][0]["finish_reason"], "length")
                self.assertEqual(meta["token_usage"]["total_tokens"], 28)
                self.assertNotIn("discard_this_partial_response", json.dumps(
                    client.chat.completions.create.call_args.kwargs["messages"]))


if __name__ == "__main__":
    unittest.main(verbosity=2)

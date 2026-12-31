"""Self-contained output protocol for isolated upstream KTester copies.

Uses only the Python standard library inside the upstream environment.
"""
from __future__ import annotations
import json
import os
import re
import time
import uuid
from pathlib import Path

CASE_SCHEMA = {
    "type": "object", "additionalProperties": False,
    "properties": {"groups": {"type": "array", "items": {
        "type": "object", "additionalProperties": False,
        "properties": {"group": {"type": "string"}, "cases": {"type": "array", "items": {
            "type": "object", "additionalProperties": False,
            "properties": {"input": {"type": "array", "items": {
                "type": "object", "additionalProperties": False,
                "properties": {"parameter": {"type": "string"}, "value": {"type": "string"}},
                "required": ["parameter", "value"]}},
                "expected": {"type": "string"}, "description": {"type": "string"}},
            "required": ["input", "expected", "description"]}}},
        "required": ["group", "cases"]}}}, "required": ["groups"],
}


def _unique(pairs):
    value = {}
    for key, item in pairs:
        if key in value:
            raise ValueError("duplicate_json_key:" + key)
        value[key] = item
    return value


def parse_cases(text):
    raw = text.strip()
    if raw.startswith("```"):
        match = re.fullmatch(r"```(?:json)?\s*\n([\s\S]*?)\n```", raw, re.I)
        if not match:
            raise ValueError("incomplete_json_fence")
        raw = match.group(1)
    value = json.loads(raw, object_pairs_hook=_unique)
    if isinstance(value, dict) and set(value) == {"groups"}:
        value = value["groups"]
    if not isinstance(value, list):
        raise ValueError("expected_case_groups_array")
    for group in value:
        if not isinstance(group, dict) or set(group) != {"group", "cases"} or not isinstance(group["group"], str) or not group["group"].strip() or not isinstance(group["cases"], list):
            raise ValueError("invalid_case_group")
        for case in group["cases"]:
            if not isinstance(case, dict) or set(case) != {"input", "expected", "description"} or not isinstance(case["input"], list):
                raise ValueError("invalid_case_fields")
            if not all(isinstance(case[k], str) and case[k].strip() for k in ("expected", "description")):
                raise ValueError("invalid_case_expectation")
            for parameter in case["input"]:
                if not isinstance(parameter, dict) or set(parameter) != {"parameter", "value"} or not all(isinstance(v, str) for v in parameter.values()):
                    raise ValueError("invalid_case_parameter")
    return value


def extract_java(text):
    match = re.fullmatch(r"\s*```(?:java)?[ \t]*\r?\n([\s\S]*?)\r?\n```\s*", text, re.I)
    if not match:
        raise ValueError("expected_one_complete_java_fence")
    source = match.group(1).strip()
    if "```" in source:
        raise ValueError("multiple_java_blocks")
    # Lex strings/comments before checking delimiters, so braces in literals do
    # not count. Never repair a truncated method or invent closing braces.
    tokens = re.compile(r'//[^\n]*(?:\n|$)|/\*[\s\S]*?\*/|"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'')
    cleaned = tokens.sub(" ", source)
    if '"' in cleaned or "'" in cleaned or "/*" in cleaned:
        raise ValueError("unterminated_java_literal_or_comment")
    stack = []
    pairs = {"}": "{", ")": "(", "]": "["}
    for char in cleaned:
        if char in "{([":
            stack.append(char)
        elif char in pairs:
            if not stack or stack.pop() != pairs[char]:
                raise ValueError("unbalanced_java_delimiters")
    if stack:
        raise ValueError("truncated_java_source")
    if not re.search(r"\b(?:class|void|public|protected|private|assert\w*)\b|@Test\b", cleaned):
        raise ValueError("empty_or_nonjava_output")
    return source


def _dict(value):
    if hasattr(value, "model_dump"):
        return value.model_dump()
    if hasattr(value, "dict"):
        return value.dict()
    return value if isinstance(value, dict) else {}


def _append(path, value):
    if not path:
        return
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    data = (json.dumps(value, ensure_ascii=False) + "\n").encode()
    fd = os.open(target, os.O_CREAT | os.O_APPEND | os.O_WRONLY, 0o600)
    try:
        os.write(fd, data)
    finally:
        os.close(fd)


def create_with_usage(caller, **kwargs):
    kwargs.update(json.loads(os.environ.get("BUGFORGE_KTESTER_REQUEST_OPTIONS", "{}")))
    response = caller.gpt.chat.completions.create(**kwargs)
    usage = _dict(getattr(response, "usage", None))
    details = _dict(usage.get("prompt_tokens_details"))
    completion_details = _dict(usage.get("completion_tokens_details"))
    prompt = int(usage.get("prompt_tokens") or 0)
    completion = int(usage.get("completion_tokens") or 0)
    record = {"model": caller.model, "request_id": str(getattr(response, "_request_id", "") or ""),
        "token_usage": {"prompt_tokens": prompt, "completion_tokens": completion,
            "total_tokens": int(usage.get("total_tokens") or prompt + completion),
            "cached_input_tokens": int(details.get("cached_tokens") or 0),
            "reasoning_tokens": int(completion_details.get("reasoning_tokens") or 0)}}
    caller._bugforge_last_usage = record
    if not getattr(caller, "_bugforge_defer_usage", False):
        _append(os.environ.get("BUGFORGE_KTESTER_USAGE_PATH"), record)
    return response


def generation(caller, prompt, json_mode=False):
    correction = []
    request_id = uuid.uuid4().hex
    schema = {"type": "json_schema", "json_schema": {"name": "KTesterCaseGroups", "strict": True, "schema": CASE_SCHEMA}}
    for attempt in range(1, 4):
        caller._bugforge_last_usage = None
        content = None
        started = time.perf_counter()
        entry = {"model": caller.model, "invocation_id": request_id, "attempt": attempt}
        try:
            messages = list(caller.base_message) + [{"role": "user", "content": prompt}]
            if json_mode:
                contract = "Return exactly one JSON object with the groups field containing the requested case-group array. Use this schema: " + json.dumps(CASE_SCHEMA)
                messages.append({"role": "user", "content": contract})
            else:
                messages.append({"role": "user", "content": "Return exactly one complete ```java code block and no other text. Do not truncate methods or omit closing delimiters."})
            messages += correction
            options = {"response_format": {"type": "json_object"} if str(caller.model).lower().startswith("deepseek") else schema} if json_mode else {}
            caller._bugforge_defer_usage = True
            response = create_with_usage(caller, model=caller.model, messages=messages, temperature=caller.temperature, **options)
            choice = response.choices[0]
            content = choice.message.content or ""
            entry["finish_reason"] = getattr(choice, "finish_reason", "stop")
            if entry["finish_reason"] in {"length", "content_filter", "tool_calls"}:
                raise ValueError("incomplete_output:" + entry["finish_reason"])
            if json_mode:
                value = parse_cases(content)
                result = json.dumps(value, ensure_ascii=False)
            else:
                extract_java(content)
                result = content
            entry["success"] = True
            return result
        except Exception as exc:
            error = str(exc)
            key = getattr(caller.gpt, "api_key", None)
            if isinstance(key, str) and key:
                error = error.replace(key, "[redacted]")
            entry.update(success=False, error_type=type(exc).__name__, error=error[:800])
            if content is not None:
                correction = [{"role": "assistant", "content": content},
                    {"role": "user", "content": "Invalid format: " + error[:400] + ". Regenerate the complete answer using the exact requested format."}]
            if attempt == 3:
                raise RuntimeError("ktester_invalid_model_output:" + error[:400]) from exc
            time.sleep(min(2 ** (attempt - 1), 4))
        finally:
            caller._bugforge_defer_usage = False
            usage_record = getattr(caller, "_bugforge_last_usage", None)
            if usage_record is not None:
                _append(os.environ.get("BUGFORGE_KTESTER_USAGE_PATH"), {**usage_record, "success": entry.get("success", False), "error_type": entry.get("error_type", "")})
                entry["token_usage"] = usage_record["token_usage"]
            entry["elapsed_seconds"] = round(time.perf_counter() - started, 4)
            if os.environ.get("BUGFORGE_KTESTER_RECORD_FULL_IO", "0") != "0" and content is not None:
                entry["response_text"] = content
            _append(os.environ.get("BUGFORGE_KTESTER_FORMAT_LOG"), entry)

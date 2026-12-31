from __future__ import annotations

import json
import hashlib
import os
import re
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

from support.java_build import _export_property, compile_and_run_external_suite
from support.run_manifest import safe_fs_name
from support.run_metrics import ensure_dir, now_iso, write_json

CODE_ROOT = Path(__file__).resolve().parent.parent


def _run(
    command: list[str],
    *,
    cwd: Path,
    env: dict[str, str],
    stdout_path: Path,
    stderr_path: Path,
    timeout_seconds: int,
) -> dict[str, Any]:
    ensure_dir(stdout_path.parent)
    started = time.perf_counter()
    started_at = now_iso()
    with stdout_path.open("w", encoding="utf-8", errors="replace") as stdout, stderr_path.open(
        "w", encoding="utf-8", errors="replace"
    ) as stderr:
        try:
            completed = subprocess.run(
                command,
                cwd=str(cwd),
                env=env,
                stdout=stdout,
                stderr=stderr,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
                timeout=float(timeout_seconds) if timeout_seconds > 0 else None,
            )
            returncode: int | None = int(completed.returncode)
            timed_out = False
        except subprocess.TimeoutExpired:
            returncode = None
            timed_out = True
    ended_at = now_iso()
    return {
        "command": command,
        "cwd": str(cwd),
        "returncode": returncode,
        "timed_out": timed_out,
        "status": "timeout" if timed_out else ("passed" if returncode == 0 else "failed"),
        "started_at": started_at,
        "ended_at": ended_at,
        "duration_seconds": round(time.perf_counter() - started, 4),
        "stdout_path": str(stdout_path),
        "stderr_path": str(stderr_path),
        "stdout_excerpt": stdout_path.read_text(encoding="utf-8", errors="replace")[-4000:] if stdout_path.exists() else "",
        "stderr_excerpt": stderr_path.read_text(encoding="utf-8", errors="replace")[-4000:] if stderr_path.exists() else "",
    }


def _copytree_clean(src: Path, dst: Path) -> None:
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns(".git", "target", ".gradle", "build"))


def _copy_ktester_code_template(src: Path, dst: Path) -> None:
    if dst.exists():
        shutil.rmtree(dst)
    ensure_dir(dst.parent)
    shutil.copytree(
        src,
        dst,
        ignore=shutil.ignore_patterns(
            ".git",
            "target",
            ".gradle",
            "build",
            "__pycache__",
            ".pytest_cache",
            ".mypy_cache",
            ".bugforge_runs",
        ),
    )


def _read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace") if path.exists() else ""


def _class_source(workspace: Path, relative_file: str) -> str:
    return _read_text(workspace / relative_file)


def _package_from_class(class_name: str) -> str:
    parts = str(class_name or "").split(".")
    return ".".join(parts[:-1]) if len(parts) > 1 else ""


def _simple_class_name(class_name: str) -> str:
    return str(class_name or "").split(".")[-1] or "KTesterTarget"


def _method_name_from_signature(signature: str) -> str:
    text = str(signature or "").strip()
    if "(" not in text:
        return text
    before = text.split("(", 1)[0].strip()
    return before.split()[-1].split(".")[-1]


def _split_java_params(params: str) -> list[str]:
    items: list[str] = []
    current: list[str] = []
    depth = 0
    for ch in str(params or ""):
        if ch == "<":
            depth += 1
        elif ch == ">" and depth > 0:
            depth -= 1
        if ch == "," and depth == 0:
            item = "".join(current).strip()
            if item:
                items.append(item)
            current = []
        else:
            current.append(ch)
    item = "".join(current).strip()
    if item:
        items.append(item)
    return items


def _java_param_type(param: str) -> str:
    text = re.sub(r"\s+", " ", str(param or "").strip())
    if not text:
        return ""
    text = re.sub(r"^(final|volatile|transient)\s+", "", text)
    if " " not in text:
        return text
    prefix, maybe_name = text.rsplit(" ", 1)
    suffix = ""
    while maybe_name.endswith("[]"):
        maybe_name = maybe_name[:-2]
        suffix += "[]"
    if re.match(r"^[A-Za-z_$][\w$]*$", maybe_name):
        return f"{prefix}{suffix}".strip()
    return text


def _ktester_method_name(target_handle: dict[str, Any]) -> str:
    signature = str(target_handle.get("method_signature") or "")
    method_name = str(target_handle.get("method_name") or "").strip() or _method_name_from_signature(signature)
    params = ""
    if "(" in signature and ")" in signature:
        raw_params = signature.split("(", 1)[1].rsplit(")", 1)[0].strip()
        params = ", ".join(item for item in (_java_param_type(param) for param in _split_java_params(raw_params)) if item)
    return f"{method_name}({params})" if params else f"{method_name}()"


def _strip_java_generics(text: str) -> str:
    stripped = str(text or "")
    while re.search(r"<[^<>]*>", stripped):
        stripped = re.sub(r"<[^<>]*>", "", stripped)
    return stripped


def _normalize_java_signature_for_match(text: str) -> str:
    normalized = _strip_java_generics(text)
    normalized = re.sub(r"\b(?:[a-z_][\w$]*\.)+", "", normalized)
    normalized = re.sub(
        r"\b(public|protected|private|static|final|abstract|native|synchronized|default|strictfp)\b\s*",
        "",
        normalized,
    )
    normalized = re.sub(r"\s+", " ", normalized).strip()
    normalized = re.sub(r"\s*([(),])\s*", r"\1", normalized)
    return normalized


def _callable_tail_for_match(signature: str) -> str:
    normalized = _normalize_java_signature_for_match(signature)
    if "(" not in normalized:
        return normalized
    before, after = normalized.split("(", 1)
    name = before.strip().split()[-1] if before.strip() else ""
    params = after.rsplit(")", 1)[0] if ")" in after else after
    return f"{name}({params})"


def _callable_name(signature: str) -> str:
    tail = _callable_tail_for_match(signature)
    return tail.split("(", 1)[0].strip()


def _callable_param_count(signature: str) -> int:
    tail = _callable_tail_for_match(signature)
    if "(" not in tail:
        return 0
    params = tail.split("(", 1)[1].rsplit(")", 1)[0].strip()
    if not params:
        return 0
    return len([part for part in params.split(",") if part.strip()])


def _index_relative_java_path(path_text: str) -> str:
    path = str(path_text or "").replace("\\", "/").lstrip("/")
    for prefix in ("src/main/java/", "src/java/", "source/", "src/"):
        if path.startswith(prefix):
            return path[len(prefix) :]
    return path


def _index_file_matches(target_source_path: str, index_file: str) -> bool:
    target_rel = _index_relative_java_path(target_source_path)
    index_rel = _index_relative_java_path(index_file)
    return bool(target_rel and index_rel and (target_rel == index_rel or target_rel.endswith(index_rel) or index_rel.endswith(target_rel)))


def _simple_index_class_name(class_name: str) -> str:
    return str(class_name or "").replace("$", ".").split(".")[-1]


def _package_from_index_class(index_class_name: str, index_file: str) -> str:
    file_rel = _index_relative_java_path(index_file)
    if file_rel.endswith(".java"):
        top_level = file_rel.rsplit("/", 1)[-1][:-5]
        marker = f".{top_level}"
        if marker in index_class_name:
            return index_class_name.split(marker, 1)[0]
    return _package_from_class(index_class_name)


def _iter_index_callables(class_info: dict[str, Any]) -> list[tuple[str, str, dict[str, Any]]]:
    callables: list[tuple[str, str, dict[str, Any]]] = []
    for method_infos in (class_info.get("methods") or {}).values():
        for method_info in method_infos or []:
            signature = str(method_info.get("signature") or "")
            callables.append(("method", _callable_tail_for_match(signature), method_info))
    for constructor in class_info.get("constructors") or []:
        signature = str(constructor.get("signature") or "")
        callables.append(("constructor", _callable_tail_for_match(signature), constructor))
    return callables


def _line_overlap_score(target_handle: dict[str, Any], callable_info: dict[str, Any]) -> int:
    try:
        target_start = int(target_handle.get("start_line") or 0)
        target_end = int(target_handle.get("end_line") or target_start)
        candidate_start = int(callable_info.get("start_line") or 0)
        candidate_end = int(callable_info.get("end_line") or candidate_start)
    except (TypeError, ValueError):
        return 0
    if not target_start or not candidate_start:
        return 0
    if candidate_start <= target_end and target_start <= candidate_end:
        return 30
    if abs(candidate_start - target_start) <= 3 or abs(candidate_end - target_end) <= 3:
        return 15
    return 0


def _select_index_callable(class_info: dict[str, Any], target_method_name: str, target_handle: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    target_tail = _callable_tail_for_match(target_method_name)
    target_name = _callable_name(target_method_name)
    target_param_count = _callable_param_count(target_method_name)
    best: tuple[int, str, dict[str, Any]] | None = None
    for kind, tail, callable_info in _iter_index_callables(class_info):
        if not tail:
            continue
        candidate_name = _callable_name(tail)
        score = 0
        if tail == target_tail:
            score += 120
        elif _normalize_java_signature_for_match(tail) == _normalize_java_signature_for_match(target_tail):
            score += 110
        if candidate_name == target_name:
            score += 60
        if candidate_name == target_name and _callable_param_count(tail) == target_param_count:
            score += 45
        if kind == "constructor" and target_name == candidate_name:
            score += 20
        score += _line_overlap_score(target_handle, callable_info)
        if score <= 0:
            continue
        if best is None or score > best[0]:
            best = (score, tail, callable_info)
    if best is None:
        return target_method_name, {}
    return best[1], best[2]


def _class_has_matching_callable(class_info: dict[str, Any], target_method_name: str, target_handle: dict[str, Any]) -> bool:
    selected, info = _select_index_callable(class_info, target_method_name, target_handle)
    return bool(info) and selected


def _select_index_class(
    source_index: dict[str, Any],
    *,
    target_class_name: str,
    target_source_path: str,
    target_method_name: str,
    target_handle: dict[str, Any],
) -> tuple[str, dict[str, Any], list[dict[str, Any]]]:
    target_simple = _simple_index_class_name(target_class_name)
    candidates: list[tuple[int, str, dict[str, Any], dict[str, Any]]] = []
    for class_name, class_info in source_index.items():
        index_file = str((class_info or {}).get("file") or "")
        file_matches = _index_file_matches(target_source_path, index_file)
        simple_matches = _simple_index_class_name(class_name) == target_simple
        callable_matches = _class_has_matching_callable(class_info or {}, target_method_name, target_handle)
        score = 0
        if class_name == target_class_name:
            score += 200
        if file_matches:
            score += 100
        if simple_matches:
            score += 80
        if callable_matches:
            score += 60
        if not score:
            continue
        candidates.append((
            score,
            class_name,
            class_info or {},
            {
                "class": class_name,
                "score": score,
                "file": index_file,
                "file_matches": file_matches,
                "simple_matches": simple_matches,
                "callable_matches": callable_matches,
            },
        ))
    candidates.sort(key=lambda item: item[0], reverse=True)
    if not candidates:
        return target_class_name, {}, []
    return candidates[0][1], candidates[0][2], [item[3] for item in candidates[:8]]


def _align_dataset_info_with_ktester_index(
    *,
    dataset_info_path: Path,
    code_info_dir: Path,
    report_path: Path,
    project_name: str,
    case_id: str,
    target_handle: dict[str, Any],
) -> dict[str, Any]:
    report: dict[str, Any] = {
        "status": "skipped",
        "project_name": project_name,
        "case_id": case_id,
        "changes": [],
        "warnings": [],
    }
    index_path = code_info_dir / "json" / f"{project_name}.json"
    if not dataset_info_path.exists() or not index_path.exists():
        report["warnings"].append({
            "type": "missing_alignment_inputs",
            "dataset_info_exists": dataset_info_path.exists(),
            "index_exists": index_path.exists(),
        })
        write_json(report_path, report)
        return report
    dataset_info = json.loads(dataset_info_path.read_text(encoding="utf-8", errors="replace"))
    project_info = dataset_info.get(project_name) or {}
    focal_methods = project_info.get("focal-methods") or []
    focal = next((item for item in focal_methods if str(item.get("id") or "") == case_id), focal_methods[0] if focal_methods else None)
    if not focal:
        report["warnings"].append({"type": "missing_focal_method"})
        write_json(report_path, report)
        return report
    code_info = json.loads(index_path.read_text(encoding="utf-8", errors="replace"))
    source_index = code_info.get("source") or {}
    original_class = str(focal.get("class") or "")
    original_method = str(focal.get("method-name") or "")
    source_path = str(focal.get("source-path") or target_handle.get("file_path") or "")
    selected_class, selected_class_info, class_candidates = _select_index_class(
        source_index,
        target_class_name=original_class,
        target_source_path=source_path,
        target_method_name=original_method,
        target_handle=target_handle,
    )
    report["class_candidates"] = class_candidates
    if not selected_class_info:
        report["status"] = "no_index_class_match"
        report["warnings"].append({
            "type": "class_not_found_in_index",
            "class": original_class,
            "source_path": source_path,
        })
        write_json(report_path, report)
        return report
    if selected_class != original_class:
        focal["class"] = selected_class
        report["changes"].append({"field": "class", "old": original_class, "new": selected_class})
    selected_file = str(selected_class_info.get("file") or "")
    if selected_file:
        focal["package"] = _package_from_index_class(selected_class, selected_file)
    selected_method, selected_callable_info = _select_index_callable(selected_class_info, original_method, target_handle)
    if selected_callable_info and selected_method != original_method:
        focal["method-name"] = selected_method
        report["changes"].append({"field": "method-name", "old": original_method, "new": selected_method})
    elif not selected_callable_info:
        report["warnings"].append({
            "type": "method_not_matched_in_index",
            "method_name": original_method,
            "class": selected_class,
        })
    report["selected_class"] = selected_class
    report["selected_method"] = focal.get("method-name")
    report["selected_index_file"] = selected_file
    report["selected_callable_signature"] = str((selected_callable_info or {}).get("signature") or "")
    report["status"] = "updated" if report["changes"] else "already_aligned"
    write_json(dataset_info_path, dataset_info)
    write_json(report_path, report)
    return report


def _write_settings(
    *,
    settings_path: Path,
    dataset_path: Path,
    code_info_path: Path,
    evaluation_path: Path,
    project_name: str,
    case_id: str,
    model: str,
    api_base_url: str,
    api_key_env_var: str,
    temperature: float,
    max_workers: int,
    fix_tries: int,
) -> None:
    model_literal = json.dumps(str(model or "gpt-4o-mini"))
    api_base_url_literal = repr(api_base_url or None)
    api_key_env_var_literal = json.dumps(str(api_key_env_var or "KTESTER_OPENAI_API_KEY"))
    temperature_value = float(temperature)
    payload = f'''import os

class FileStructure:
    DEPENDENCY_PATH = "./dependencies"
    DATASET_PATH = r"{dataset_path}"
    CODE_INFO_PATH = r"{code_info_path}"
    BASELINE_PATH = r"{evaluation_path / 'baseline'}"
    PROMPT_PATH = r"{evaluation_path / '<project>' / 'context+prompts'}"
    FIX_PATH = r"{evaluation_path / '<project>' / 'fix'}"
    RESPONSE_PATH = r"{evaluation_path / '<project>' / 'responses'}"
    TESTCLASSS_PATH = r"{evaluation_path / '<project>' / 'test_classes'}"
    REPORT_PATH = r"{evaluation_path / '<project>' / 'reports'}"

class LLMSettings:
    MODEL = {model_literal}
    API_ACCOUNTS = [
        {{
            "base_url": {api_base_url_literal},
            "api_key": os.environ.get({api_key_env_var_literal}, ""),
        }}
    ]
    TEMPERATURE = {temperature_value}

class TaskSettings:
    PROJECTS = ["{project_name}"]
    CASES_LIST = ["{case_id}"]
    PROMPT_LIST = ['condition','io','exception']
    CASE_THEN_CODE = True
    SAVE_INTER_RESULT = True
    COMPILE_TEST = True
    REPETITION_NUM = 1
    MAX_WORKERS = {max_workers}
    FIX_TRIES = {fix_tries}
    SIM_TOP_K = "10"

class BaseLine:
    BASELINES = []
    BASELINE_PATH = r"{evaluation_path / 'baseline'}"
    UTGEN_DATA = ""
    CHATUNITEST_DATA = ""

class TimeRecord:
    START_RECORD = True
    TIME_RECORD_PATH = r"{evaluation_path / project_name / 'time_records'}"
    TIME_FILE_NAME = "time_record.json"
'''
    settings_path.write_text(payload, encoding="utf-8")


BENCHMARK_PROMPT_CONTRACT = """\
@input{benchmark execution contract}
The generated test will be evaluated by a strict Defects4J fixed-side gate before any buggy-side check.
The test is useful only if it compiles and passes on the fixed/correct checkout.
A test that fails on the fixed checkout is invalid, even if it covers branches or fails on the buggy checkout.

Compatibility constraints:
- Generate JUnit4-only tests: use org.junit.Test, org.junit.Before, org.junit.After, and static org.junit.Assert.*.
- Do not use any JUnit5 API, @ExtendWith, MockitoExtension, @ParameterizedTest, @TestFactory, @TestTemplate, assertDoesNotThrow, assertInstanceOf, or JUnit5 assertThrows.
- Prefer Java 8-compatible code. Avoid List.of, Set.of, Map.of, var, and other newer language or library features that are not visible in the provided context.
- Prefer real objects, public constructors, and simple fixtures over mocks. Use Mockito only when the provided context and classpath clearly support it and the scenario genuinely needs mocking.

Evidence hierarchy:
- Only call constructors, methods, fields, enum constants, and nested classes that are directly visible in the provided source, Javadoc, existing tests, or related-function context.
- Do not invent APIs from newer versions or from unrelated project files.
- Avoid private-member access. If the focal method itself is private and no public path exists, use reflection sparingly and only for that method.

Oracle constraints:
- Prefer low-risk assertions such as no unexpected exception, non-null result, expected type, or state observable through public API.
- Use exact values or exact exception types only when they are directly supported by source code, Javadoc, or existing tests.
- If the expected outcome is uncertain, keep the assertion conservative instead of speculative.

Generation scope:
- Write tests for the current focal method only.
- Keep the output limited to the requested test class or JSON test cases.
- For exception and input-combination templates, return an empty result when no explicitly supported scenario exists.
- Coverage goals are secondary to fixed-pass validity.
"""


def _prepend_contract_to_template(text: str) -> tuple[str, bool]:
    if "@input{benchmark execution contract}" in text:
        return text, False
    return f"{BENCHMARK_PROMPT_CONTRACT}\n{text}", True


def _replace_template_text(updated: str, changes: list[str], old: str, new: str, label: str) -> str:
    if old in updated:
        updated = updated.replace(old, new)
        changes.append(label)
    return updated


def _replace_template_regex(updated: str, changes: list[str], pattern: str, new: str, label: str) -> str:
    rewritten, count = re.subn(pattern, new, updated, flags=re.S)
    if count:
        changes.append(label)
    return rewritten


def _patch_ktester_prompt_templates(ktester_code_dir: Path) -> list[dict[str, Any]]:
    patches: list[dict[str, Any]] = []
    template_dir = ktester_code_dir / "templates"
    contract_templates = {
        "init_structure.j2",
        "condition4case_cov.j2",
        "exception4case_check.j2",
        "io4case_guide.j2",
        "gencode_from_case.j2",
        "condition_cov.j2",
        "exception_check.j2",
        "io_guide.j2",
        "testclass_template.j2",
    }
    for name in sorted(contract_templates):
        path = template_dir / name
        if not path.exists():
            continue
        original = path.read_text(encoding="utf-8", errors="replace")
        updated, applied_contract = _prepend_contract_to_template(original)
        changes: list[str] = []
        if applied_contract:
            changes.append("prepended_benchmark_execution_contract")
        if name == "testclass_template.j2":
            updated = _replace_template_regex(
                updated,
                changes,
                r"import org\.junit\.jupiter\.api\.\*;\n(?:import [^\n]+;\n){4}import org\.mockito\.junit\.jupiter\.MockitoExtension;",
                """import org.junit.Before;
import org.junit.After;
import org.junit.Test;
import static org.junit.Assert.*;
// Add project and Mockito imports only when necessary and available""",
                "rewrote_testclass_template_imports_to_junit4",
            )
            updated = _replace_template_text(
                updated,
                changes,
                "@ExtendWith(MockitoExtension.class)\nclass {{ class_name }} {",
                "public class {{ class_name }} {",
                "rewrote_testclass_template_class_header_to_junit4",
            )
            updated = _replace_template_regex(
                updated,
                changes,
                r"@ExtendWith\(MockitoExtension\.class\)\s*class\s+\{\{Class_name\}\}\s+Test\s*\{",
                "public class {{Class_name}}Test {",
                "rewrote_testclass_template_legacy_class_header_to_junit4",
            )
            updated = _replace_template_regex(
                updated,
                changes,
                r"    @BeforeAll\s+static void setupBeforeAll\(\) \{\s+\}\s+\n\s+@BeforeEach\s+void setupBeforeEach\(\) \{\s+\}",
                "    @Before\n    public void setupBeforeEach() throws Exception {\n    }",
                "rewrote_testclass_template_before_lifecycle_to_junit4",
            )
            updated = _replace_template_regex(
                updated,
                changes,
                r"    @AfterEach\s+void teardownAfterEach\(\) \{\s+\}\s+\n\s+@AfterAll\s+static void teardownAfterAll\(\) \{\s+\}",
                "    @After\n    public void teardownAfterEach() throws Exception {\n    }",
                "rewrote_testclass_template_after_lifecycle_to_junit4",
            )
        if name == "gencode_from_case.j2":
            replacements = [
                (
                    "You are a professional Java software testing expert. Your task is to generate high-quality unit test code for a focal method, using **JUnit5** and **Mockito** libraries.",
                    "You are a professional Java software testing expert. Your task is to generate benchmark-safe, Defects4J-compatible JUnit4 unit test code for a focal method.",
                    "rewrote_gencode_framework_goal_to_junit4_fixed_gate",
                ),
                (
                    "- Include clear comments explaining each test scenario.",
                    "- Include clear comments explaining each test scenario.\n- Prioritize fixed-side compile/pass validity over aggressive coverage or speculative assertions.",
                    "added_fixed_pass_priority_to_code_quality",
                ),
                (
                    "- Do not directly access private methods or fields. **Use reflection if the focal method is private.**",
                    "- Do not directly access private methods or fields. Use reflection only if the focal method itself is private and no public path is available.",
                    "restricted_reflection_usage",
                ),
                (
                    "- Include all necessary imports; code must be free of syntax errors.",
                    "- Include all necessary imports; code must be free of syntax errors.\n- Use only APIs visible in the provided source, API/Javadoc context, related-function context, or existing tests.\n- Prefer fixed-version-valid assertions over speculative exact-value assertions.",
                    "added_api_and_oracle_constraints",
                ),
                (
                    "- Use parameterized tests where appropriate.",
                    "- Do not use parameterized tests; write ordinary public JUnit4 @Test methods.",
                    "disabled_parameterized_tests",
                ),
            ]
            for old, new, label in replacements:
                if old in updated:
                    updated = updated.replace(old, new)
                    changes.append(label)
        if name == "init_structure.j2":
            updated = _replace_template_text(
                updated,
                changes,
                "Add necessary import statements and ensure there are no syntax errors in the generated code.",
                "Add necessary JUnit4-compatible import statements and ensure there are no syntax errors in the generated code.",
                "added_junit4_import_requirement",
            )
            updated = _replace_template_regex(
                updated,
                changes,
                r"import org\.junit\.jupiter\.api\.\*;\n.*?class \{\{ class_name \}\} \{\n"
                r"    @BeforeAll\n.*?    static void teardownAfterAll\(\) \{\n    \}\n\}",
                """import org.junit.Before;
import org.junit.After;
import org.junit.Test;
import static org.junit.Assert.*;
// Add project and Mockito imports only when necessary and available

public class {{ class_name }} {
    @Before
    public void setupBeforeEach() throws Exception {
    }

    @After
    public void teardownAfterEach() throws Exception {
    }
}""",
                "rewrote_initial_test_template_to_junit4",
            )
        if name == "condition_cov.j2":
            updated = _replace_template_regex(
                updated,
                changes,
                r"As a professional Java software testing expert, your task is to generate high-quality unit test code for a focal method,\s+using JUnit5 and Mockito libraries\.",
                "As a professional Java software testing expert, your task is to generate benchmark-safe unit test code for a focal method, using JUnit4 and the lightest available dependencies.",
                "rewrote_condition_cov_goal_to_junit4_fixed_gate",
            )
            replacements = [
                (
                    "You are a professional Java software testing expert. Your task is to generate high-quality unit test code for a focal method, using JUnit5 and Mockito libraries.",
                    "You are a professional Java software testing expert. Your task is to generate benchmark-safe unit test code for a focal method, using JUnit4 and the lightest available dependencies.",
                    "rewrote_condition_cov_goal_to_junit4_fixed_gate",
                ),
                (
                    "Generate test cases to cover all condition branches in the target method.",
                    "Generate test cases to cover the observable condition branches in the target method that are directly supported by the provided evidence.",
                    "softened_condition_branch_requirement",
                ),
                (
                    "Do not directly invoke any private methods or fields of the target class and dependent class. **If the focal method is private, try to use reflection to access it.**",
                    "Do not directly invoke any private methods or fields of the target class or dependent class. If the focal method itself is private and no public path exists, use reflection sparingly.",
                    "restricted_reflection_usage",
                ),
                (
                    "Consider merging multiple test cases into parameterized tests, if possible.",
                    "Prefer ordinary JUnit4 test methods; avoid parameterized tests unless the existing project style clearly supports them.",
                    "disabled_parameterized_tests",
                ),
            ]
            for old, new, label in replacements:
                if old in updated:
                    updated = updated.replace(old, new)
                    changes.append(label)
        if name == "exception_check.j2":
            replacements = [
                (
                    "You are a professional software tester. Write a **JUnit 5** test class using **Mockito** library for a focal method in a target class.",
                    "You are a professional software tester. Write a JUnit4 test class using the lightest available dependencies for a focal method in a target class.",
                    "rewrote_exception_check_goal_to_junit4_fixed_gate",
                ),
                (
                    "Identify all exception-throwing scenarios, and design test cases to cover them.",
                    "Identify only exception-throwing scenarios explicitly supported by source code, Javadoc, or existing tests, and design test cases for those scenarios.",
                    "restricted_exception_scenarios",
                ),
                (
                    "Do not access private methods or fields of target class and dependent class directly. **If the focal method is private, try to use reflection to access it.**",
                    "Do not access private methods or fields of target class or dependent class directly. If the focal method itself is private and no public path exists, use reflection sparingly.",
                    "restricted_reflection_usage",
                ),
            ]
            for old, new, label in replacements:
                if old in updated:
                    updated = updated.replace(old, new)
                    changes.append(label)
        if name == "io_guide.j2":
            replacements = [
                (
                    "Write a JUnit5 test class for the focal method in the target class using JUnit5 and Mockito libraries.",
                    "Write a JUnit4 test class for the focal method in the target class using the lightest available dependencies.",
                    "rewrote_io_guide_goal_to_junit4_fixed_gate",
                ),
                (
                    "Analyze the method's functionality and identify possible input combinations including normal cases and boundary conditions.",
                    "Analyze the method's functionality and identify input combinations and boundary conditions that are directly supported by source code, Javadoc, or existing tests.",
                    "softened_io_case_analysis",
                ),
                (
                    "Use parameterized tests when appropriate",
                    "Prefer ordinary JUnit4 test methods; avoid parameterized tests unless the existing project style clearly supports them",
                    "disabled_parameterized_tests",
                ),
                (
                    "Avoid direct access to private methods/fields. **If the focal method is private, try to use reflection to access it.**",
                    "Avoid direct access to private methods/fields. If the focal method itself is private and no public path exists, use reflection sparingly.",
                    "restricted_reflection_usage",
                ),
            ]
            for old, new, label in replacements:
                if old in updated:
                    updated = updated.replace(old, new)
                    changes.append(label)
        case_template_names = {"condition4case_cov.j2", "exception4case_check.j2", "io4case_guide.j2"}
        if name in case_template_names:
            replacements = [
                (
                    "Create test cases to cover all conditional branches in the target method, including `if`, `else if`, `else`, `switch`, and `case` statements.",
                    "Create test cases to cover the observable conditional branches in the target method that are directly supported by source code, Javadoc, or existing tests.",
                    "softened_branch_coverage_requirement",
                ),
                (
                    "Analyze method behavior and identify ALL possible exception scenarios",
                    "Analyze method behavior and identify only exception scenarios explicitly supported by source code, Javadoc, or existing tests",
                    "restricted_exception_scenarios",
                ),
                (
                    "Design test cases to trigger each identified exception",
                    "Design test cases only for explicitly supported exception scenarios",
                    "restricted_exception_generation",
                ),
                (
                    "- Include input parameters, expected output, and a description for each test case.",
                    "- Include input parameters, expected output, and a description for each test case. Mention the source/Javadoc/existing-test evidence for the expected behavior inside the description when possible.",
                    "added_oracle_evidence_to_case_description",
                ),
                (
                    "- Provide an expected return value for each test case, or specify the behavior that should be verified if there's no return value.",
                    "- Provide an expected return value only when it is directly derivable from source/Javadoc/existing tests; otherwise specify a conservative observable behavior.",
                    "made_case_oracles_conservative",
                ),
                (
                    "3. Return empty array if no exception scenarios found",
                    "3. Return empty array if no explicitly supported exception scenarios are found",
                    "restricted_empty_exception_policy",
                ),
            ]
            for old, new, label in replacements:
                if old in updated:
                    updated = updated.replace(old, new)
                    changes.append(label)
        if updated != original:
            path.write_text(updated, encoding="utf-8")
        patches.append({"path": str(path), "applied": changes})
    return patches


def _patch_ktester_llm_api(ktester_code_dir: Path) -> list[dict[str, Any]]:
    """Install the protocol into each isolated copy without changing upstream."""
    import ast
    path = ktester_code_dir / "tools" / "llm_api.py"
    original = path.read_text(encoding="utf-8")
    helper = Path(__file__).with_name("ktester_output_protocol.py")
    helper_target = path.parent / "_bugforge_output_protocol.py"
    marker = "# BUGFORGE_SHARED_OUTPUT_PROTOCOL_V1"
    if marker in original:
        if helper_target.read_bytes() != helper.read_bytes():
            shutil.copy2(helper, helper_target)
        return [{"path": str(path), "applied": []}]
    tree = ast.parse(original)
    klass = next((node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "LLMCaller"), None)
    replacements = []
    if klass is not None:
        methods = {node.name: node for node in klass.body if isinstance(node, ast.FunctionDef)}
        if "_generation" in methods:
            n = methods["_generation"]
            start = min([n.lineno] + [decorator.lineno for decorator in n.decorator_list])
            replacements.append((start, n.end_lineno, '''    def _generation(self, prompt, rps_format=None):
        json_mode = isinstance(rps_format, dict) and rps_format.get("type") in {"json_object", "json_schema"}
        return _bugforge_generation(self, prompt, json_mode=json_mode)
'''))
            for method_name, body in {
                "get_response_code": "    def get_response_code(self, prompt):\n        response = self._generation(prompt)\n        return [self._filter_code(response), response]\n",
                "get_response_json": "    def get_response_json(self, prompt):\n        response = self._generation(prompt, {'type': 'json_object'})\n        return [self._handle_json_response(response), response]\n",
            }.items():
                if method_name in methods:
                    node = methods[method_name]
                    replacements.append((node.lineno, node.end_lineno, body))
            if "_filter_code" in methods:
                n = methods["_filter_code"]
                replacements.append((n.lineno, n.end_lineno, '    def _filter_code(self, output):\n        return _bugforge_extract_java(output)\n'))
            if "_handle_json_response" in methods:
                n = methods["_handle_json_response"]
                replacements.append((n.lineno, n.end_lineno, '    def _handle_json_response(self, response):\n        return _bugforge_parse_cases(response)\n'))
    if replacements:
        lines = original.splitlines(True)
        for start, end, replacement in sorted(replacements, reverse=True):
            lines[start - 1:end] = [replacement]
        updated = "".join(lines)
    else:
        anchor = "self.gpt.chat.completions.create("
        if original.count(anchor) != 1:
            raise ValueError(f"ktester_llm_request_patch_unmatched:{path}")
        updated = original.replace(anchor, "_bugforge_create_with_usage(self, ")
    imports = (marker + "\nimport importlib.util as _bugforge_importlib\n"
        + "_bugforge_spec = _bugforge_importlib.spec_from_file_location('_bugforge_output_protocol', " + repr(str(helper_target)) + ")\n"
        + "_bugforge_protocol = _bugforge_importlib.module_from_spec(_bugforge_spec)\n"
        + "_bugforge_spec.loader.exec_module(_bugforge_protocol)\n"
        + "_bugforge_generation = _bugforge_protocol.generation\n"
        + "_bugforge_extract_java = _bugforge_protocol.extract_java\n"
        + "_bugforge_parse_cases = _bugforge_protocol.parse_cases\n"
        + "_bugforge_create_with_usage = _bugforge_protocol.create_with_usage\n")
    updated = imports + updated
    compile(updated, str(path), "exec")
    shutil.copy2(helper, helper_target)
    path.write_text(updated, encoding="utf-8")
    return [{"path": str(path), "applied": ["shared_output_protocol", "provider_token_usage_recording", "model_specific_options"],
        "request_options_source": "agent.model_request_options"}]


def _patch_ktester_linux_assumptions(ktester_code_dir: Path) -> list[dict[str, Any]]:
    patches: list[dict[str, Any]] = []
    patches.extend(_patch_ktester_prompt_templates(ktester_code_dir))
    replacements = {
        "preparation.py": [
            (
                '"-Djava.class.path=./Java/project-info-process.jar;./Java/project-index-builder.jar"',
                '"-Djava.class.path=./Java/project-info-process.jar:./Java/project-index-builder.jar"',
            ),
            (
                'ProjectPreprocessor.main([dataset_abs, f"{root_path}/{code_info_path}/json"])',
                'ProjectPreprocessor.main([dataset_abs, f"{root_path}/{code_info_path}"])',
            ),
        ],
        "generate_unit_test.py": [
            (
                '"-Djava.class.path=./Java/project-info-process.jar;./Java/project-index-builder.jar"',
                '"-Djava.class.path=./Java/project-info-process.jar:./Java/project-index-builder.jar"',
            )
        ],
        "procedure/workspace_preparation.py": [
            ('libs ="target/classes;"+ \';\'.join(lib_list)', 'libs ="target/classes:"+ \':\'.join(lib_list)'),
        ],
        "procedure/preprocess_project.py": [
            (
                '''        for target in target_nodes:
            paths = nx.all_shortest_paths(cfg, start_node, target)
            for path in paths:
                for node in path:
                    visited.update(cfg.nodes[node]["lines"])
        return list(visited)
''',
                '''        for target in target_nodes:
            try:
                paths = nx.all_shortest_paths(cfg, start_node, target)
                for path in paths:
                    for node in path:
                        visited.update(cfg.nodes[node]["lines"])
            except nx.NetworkXNoPath:
                continue
        return list(visited)
''',
            ),
        ],
        "tools/execute_test.py": [
            ('test_dependencies = f"libs/*;target/test-classes;target/classes;{self.dependency_fd}/*"', 'test_dependencies = f"libs/*:target/test-classes:target/classes:{self.dependency_fd}/*"'),
            ('split_str = class_path.replace("/", "\\\\")', 'split_str = class_path'),
        ],
        "tools/code_search.py": [
            (
                re.compile(r"(?ms)^    def _get_method_info\(self, class_info: str, method_name: str\) -> dict:\n"
                           r"(?:(?:        [^\n]*|)\n)*?        return method_info\n"),
                """    def _normalize_signature_for_match(self, signature: str) -> str:
        processed = self._process_signature(signature)
        processed = re.sub(r"\\b(public|protected|private|static|final|abstract|native|synchronized|default|strictfp)\\b\\s*", "", processed)
        processed = re.sub(r"\\s+", " ", processed).strip()
        processed = re.sub(r"\\s*([(),])\\s*", r"\\1", processed)
        return processed

    def _callable_tail_for_match(self, signature: str) -> str:
        processed = self._normalize_signature_for_match(signature)
        if "(" not in processed:
            return processed
        before, after = processed.split("(", 1)
        name = before.strip().split()[-1] if before.strip() else ""
        params = after.rsplit(")", 1)[0] if ")" in after else after
        return f"{name}({params})"

    def _with_constructor_defaults(self, method_info: dict) -> dict:
        if method_info is None:
            return None
        copied = copy.deepcopy(method_info)
        copied.setdefault("return_type", "void")
        copied.setdefault("call_methods", [])
        copied.setdefault("external_fields", [])
        copied["_bugforge_callable_kind"] = "constructor"
        return copied

    def _get_method_info(self, class_info: str, method_name: str) -> dict:
        '''
        get the method or constructor info in the class info
        '''
        target_tail = self._callable_tail_for_match(method_name)
        target_name = target_tail.split("(", 1)[0]
        target_param_text = target_tail.split("(", 1)[1].rsplit(")", 1)[0] if "(" in target_tail else ""
        target_param_count = 0 if target_param_text.strip() == "" else len([p for p in target_param_text.split(",") if p.strip()])
        best = None
        for method, m_infos in class_info.get("methods", {}).items():
            for m_info in m_infos:
                candidate_tail = self._callable_tail_for_match(m_info.get("signature", ""))
                candidate_name = candidate_tail.split("(", 1)[0]
                score = 0
                if candidate_tail == target_tail:
                    score += 100
                if candidate_name == target_name:
                    score += 50
                candidate_param_text = candidate_tail.split("(", 1)[1].rsplit(")", 1)[0] if "(" in candidate_tail else ""
                candidate_param_count = 0 if candidate_param_text.strip() == "" else len([p for p in candidate_param_text.split(",") if p.strip()])
                if candidate_name == target_name and candidate_param_count == target_param_count:
                    score += 30
                if score and (best is None or score > best[0]):
                    best = (score, m_info)
        simple_class = class_info.get("file", "").replace("\\\\", "/").rsplit("/", 1)[-1].replace(".java", "")
        for c_info in class_info.get("constructors", []):
            candidate_tail = self._callable_tail_for_match(c_info.get("signature", ""))
            candidate_name = candidate_tail.split("(", 1)[0]
            score = 0
            if candidate_tail == target_tail:
                score += 100
            if candidate_name == target_name or simple_class == target_name:
                score += 55
            candidate_param_text = candidate_tail.split("(", 1)[1].rsplit(")", 1)[0] if "(" in candidate_tail else ""
            candidate_param_count = 0 if candidate_param_text.strip() == "" else len([p for p in candidate_param_text.split(",") if p.strip()])
            if (candidate_name == target_name or simple_class == target_name) and candidate_param_count == target_param_count:
                score += 35
            if score and (best is None or score > best[0]):
                best = (score, self._with_constructor_defaults(c_info))
        return best[1] if best is not None else None
""",
            ),
            (
                '''        code_lines = self.invoke_pattern[class_name].get(processed_sig)
''',
                '''        code_lines = self.invoke_pattern.get(class_name, {}).get(processed_sig)
''',
            ),
            (
                re.compile(r'(?m)^        method_sig = method_info\["signature"\]\n'
                           r'        return_type = method_info\["return_type"\][^\n]*\n'
                           r'        query_list = \[\{\n(?:            [^\n]+\n){3}        \}\]\n'),
                '''        method_sig = method_info["signature"]
        return_type = method_info.get("return_type", "void").split('.')[-1] + " "
        if return_type in method_sig:
            query_sig_tail = method_sig[method_sig.index(return_type)+len(return_type):]
        else:
            query_sig_tail = self._callable_tail_for_match(method_sig)
        query_list = [{
            "sig": class_name + "." + query_sig_tail,
            "function": [cm["signature"] for cm in method_info.get("call_methods", [])],
            "field": [cf["name"] for cf in method_info.get("external_fields", [])],
        }]
''',
            ),
            (
                '''        return_type:str = method_info["return_type"]
''',
                '''        return_type:str = method_info.get("return_type", "void")
''',
            ),
            (
                '''        for cmethod in method_info["call_methods"]:
''',
                '''        for cmethod in method_info.get("call_methods", []):
''',
            ),
            (
                '''        for field in method_info["external_fields"]:
''',
                '''        for field in method_info.get("external_fields", []):
''',
            ),
        ],
        "procedure/post_process.py": [
            (
                '''        io_utils.write_text(prompt_path, prompt)
        io_utils.write_text(response_path, response)
''',
                '''        os.makedirs(os.path.dirname(prompt_path), exist_ok=True)
        os.makedirs(os.path.dirname(response_path), exist_ok=True)
        io_utils.write_text(prompt_path, prompt)
        io_utils.write_text(response_path, response)
''',
            ),
        ],
        "tools/time_agent.py": [
            (
                '''        new_records = old_records.copy()
        for id_value in TimeRecorder.records:
            new_records["details"][id_value].update(TimeRecorder.records[id_value])
        io_utils.write_json(time_path, new_records)
''',
                '''        new_records = old_records.copy()
        new_records.setdefault("details", {})
        for id_value in TimeRecorder.records:
            new_records["details"].setdefault(id_value, {})
            new_records["details"][id_value].update(TimeRecorder.records[id_value])
        io_utils.write_json(time_path, new_records)
''',
            ),
        ],
    }
    for rel_path, reps in replacements.items():
        path = ktester_code_dir / rel_path
        if not path.exists():
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        updated = text
        applied = []
        for old, new in reps:
            if isinstance(old, re.Pattern):
                updated, count = old.subn(lambda _: new, updated, count=1)
                if count:
                    applied.append({"pattern": old.pattern, "new": new})
            elif old in updated:
                updated = updated.replace(old, new)
                applied.append({"old": old, "new": new})
        if updated != text:
            path.write_text(updated, encoding="utf-8")
        patches.append({"path": str(path), "applied": applied})
    return patches


def _project_identifier(instance_id: str) -> str:
    return safe_fs_name(instance_id).lower()


def _case_identifier(method_target_id: str, target_handle: dict[str, Any]) -> str:
    raw = str(method_target_id or target_handle.get("method_target_id") or "target")
    raw = raw.replace(":", "_").replace("/", "_").replace("\\", "_").replace("-", "_")
    raw = re.sub(r"[^A-Za-z0-9_]", "_", raw)
    return raw.strip("_") or "target"


def _collect_generated_java_files(generated_suite_dir: Path) -> list[str]:
    if not generated_suite_dir.exists():
        return []
    return [str(path) for path in sorted(generated_suite_dir.rglob("*.java"))]


def _find_matching_delimiter(text: str, open_index: int, open_char: str, close_char: str) -> int:
    depth = 0
    in_string = False
    in_char = False
    in_line_comment = False
    in_block_comment = False
    escaped = False
    for idx in range(open_index, len(text)):
        ch = text[idx]
        nxt = text[idx + 1] if idx + 1 < len(text) else ""
        if in_line_comment:
            if ch == "\n":
                in_line_comment = False
            continue
        if in_block_comment:
            if ch == "*" and nxt == "/":
                in_block_comment = False
            continue
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue
        if in_char:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == "'":
                in_char = False
            continue
        if ch == "/" and nxt == "/":
            in_line_comment = True
            continue
        if ch == "/" and nxt == "*":
            in_block_comment = True
            continue
        if ch == '"':
            in_string = True
            continue
        if ch == "'":
            in_char = True
            continue
        if ch == open_char:
            depth += 1
        elif ch == close_char:
            depth -= 1
            if depth == 0:
                return idx
    return -1


def _split_java_arguments(args: str) -> list[str]:
    items: list[str] = []
    start = 0
    paren = 0
    bracket = 0
    brace = 0
    angle = 0
    in_string = False
    in_char = False
    escaped = False
    for idx, ch in enumerate(args):
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue
        if in_char:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == "'":
                in_char = False
            continue
        if ch == '"':
            in_string = True
        elif ch == "'":
            in_char = True
        elif ch == "(":
            paren += 1
        elif ch == ")" and paren:
            paren -= 1
        elif ch == "[":
            bracket += 1
        elif ch == "]" and bracket:
            bracket -= 1
        elif ch == "{":
            brace += 1
        elif ch == "}" and brace:
            brace -= 1
        elif ch == "<":
            angle += 1
        elif ch == ">" and angle:
            angle -= 1
        elif ch == "," and not (paren or bracket or brace or angle):
            items.append(args[start:idx].strip())
            start = idx + 1
    tail = args[start:].strip()
    if tail:
        items.append(tail)
    return items


def _looks_like_message_arg(arg: str) -> bool:
    text = str(arg or "").strip()
    return text.startswith('"') or text.startswith("String.format(")


def _rewrite_assertion_message_last(source: str) -> tuple[str, list[str]]:
    text = str(source or "")
    changes: list[str] = []
    replacements: list[tuple[int, int, str]] = []
    reorder_three = {"assertEquals", "assertArrayEquals", "assertSame", "assertNotSame"}
    reorder_two = {"assertTrue", "assertFalse", "assertNull", "assertNotNull"}
    names = sorted(reorder_three | reorder_two, key=len, reverse=True)
    pattern = re.compile(r"(?<![\w$.])(" + "|".join(re.escape(name) for name in names) + r")\s*\(")
    for match in pattern.finditer(text):
        name = match.group(1)
        open_index = text.find("(", match.start(), match.end())
        close_index = _find_matching_delimiter(text, open_index, "(", ")")
        if open_index == -1 or close_index == -1:
            continue
        args = _split_java_arguments(text[open_index + 1 : close_index])
        if name in reorder_three and len(args) == 3 and _looks_like_message_arg(args[2]):
            replacements.append((open_index + 1, close_index, f"{args[2]}, {args[0]}, {args[1]}"))
        elif name in reorder_two and len(args) == 2 and _looks_like_message_arg(args[1]):
            replacements.append((open_index + 1, close_index, f"{args[1]}, {args[0]}"))
    if not replacements:
        return text, changes
    for start, end, replacement in reversed(replacements):
        text = f"{text[:start]}{replacement}{text[end:]}"
    changes.append(f"reordered_junit5_message_last_assertions:{len(replacements)}")
    return text, changes


def _remove_java_method_named(source: str, method_name: str) -> tuple[str, int]:
    text = str(source or "")
    removed = 0
    pattern = re.compile(
        r"(?m)^[ \t]*(?:public|private|protected|static|final|synchronized|native|\s|<[^>\n]+>\s+)*"
        r"[\w$<>\[\].?,\s]+\s+"
        + re.escape(method_name)
        + r"\s*\([^;{}]*\)\s*(?:throws[^{]+)?\{"
    )
    while True:
        match = pattern.search(text)
        if not match:
            break
        open_index = text.find("{", match.start(), match.end())
        close_index = _find_matching_delimiter(text, open_index, "{", "}") if open_index != -1 else -1
        if close_index == -1:
            break
        end = close_index + 1
        if end < len(text) and text[end] == "\n":
            end += 1
        text = f"{text[:match.start()]}{text[end:]}"
        removed += 1
    return text, removed


def _remove_java_methods_with_annotations(source: str, annotations: list[str]) -> tuple[str, int]:
    text = str(source or "")
    removed = 0
    if not annotations:
        return text, removed
    names = "|".join(re.escape(name) for name in annotations)
    pattern = re.compile(
        r"(?m)^[ \t]*@(?:" + names + r")\b[^\n]*(?:\n[ \t]*@[A-Za-z0-9_$.]+(?:\([^;\n]*\))?[^\n]*)*"
    )
    while True:
        match = pattern.search(text)
        if not match:
            break
        open_index = text.find("{", match.end())
        if open_index == -1:
            break
        close_index = _find_matching_delimiter(text, open_index, "{", "}")
        if close_index == -1:
            break
        end = close_index + 1
        if end < len(text) and text[end] == "\n":
            end += 1
        text = f"{text[:match.start()]}{text[end:]}"
        removed += 1
    return text, removed


def _remove_parameterized_junit5_tests(source: str) -> tuple[str, list[str]]:
    text = str(source or "")
    changes: list[str] = []
    provider_names: set[str] = set()
    for match in re.finditer(r"@MethodSource\s*\(\s*(?:\"([^\"]+)\"|\{\s*\"([^\"]+)\"\s*\})\s*\)", text):
        provider = (match.group(1) or match.group(2) or "").strip()
        if provider:
            provider_names.add(provider)

    removed_tests = 0
    while True:
        match = re.search(r"(?m)^[ \t]*@ParameterizedTest\b[^\n]*(?:\n[ \t]*@[A-Za-z0-9_$.]+(?:\([^;\n]*\))?[^\n]*)*", text)
        if not match:
            break
        open_index = text.find("{", match.end())
        if open_index == -1:
            break
        close_index = _find_matching_delimiter(text, open_index, "{", "}")
        if close_index == -1:
            break
        end = close_index + 1
        if end < len(text) and text[end] == "\n":
            end += 1
        text = f"{text[:match.start()]}{text[end:]}"
        removed_tests += 1

    removed_providers = 0
    for provider in sorted(provider_names):
        text, count = _remove_java_method_named(text, provider)
        removed_providers += count

    removed_patterns = [
        r"(?m)^\s*import\s+org\.junit\.jupiter\.params\.[^;]+;\s*\n",
        r"(?m)^\s*import\s+org\.junit\.jupiter\.params\.provider\.[^;]+;\s*\n",
    ]
    for pattern in removed_patterns:
        updated = re.sub(pattern, "", text)
        if updated != text:
            text = updated
    without_stream_import = re.sub(r"(?m)^\s*import\s+java\.util\.stream\.Stream;\s*\n", "", text)
    if without_stream_import != text and "Stream" not in without_stream_import:
        text = without_stream_import
    if removed_tests or removed_providers:
        changes.append(f"removed_junit5_parameterized_tests:{removed_tests}")
        if removed_providers:
            changes.append(f"removed_junit5_method_sources:{removed_providers}")
    return text, changes


def _rewrite_residual_junit5_features(source: str) -> tuple[str, list[str]]:
    text = str(source or "")
    changes: list[str] = []
    replacements = [
        ("import org.junit.jupiter.api.Assertions;", "import static org.junit.Assert.*;"),
        ("import org.junit.jupiter.api.Assumptions;", "import static org.junit.Assume.*;"),
        ("import org.junit.jupiter.api.Disabled;", ""),
        ("import org.junit.jupiter.api.DisplayName;", ""),
        ("import org.junit.jupiter.api.Nested;", ""),
        ("import org.junit.jupiter.api.RepeatedTest;", "import org.junit.Test;"),
        ("import org.junit.jupiter.api.TestFactory;", ""),
        ("import org.junit.jupiter.api.TestInstance;", ""),
        ("import org.junit.jupiter.api.TestTemplate;", ""),
        ("import org.junit.jupiter.api.io.TempDir;", ""),
        ("import org.junit.jupiter.api.function.Executable;", ""),
    ]
    for old, new in replacements:
        if old in text:
            text = text.replace(old, new)
            changes.append(f"{old}->{new or '<removed>'}")

    updated = re.sub(r"(?m)^\s*@DisplayName\s*\([^;\n]*\)\s*\n", "", text)
    if updated != text:
        changes.append("removed_DisplayName_annotations")
        text = updated
    updated = re.sub(r"(?m)^(\s*)@Disabled(?:\s*\([^;\n]*\))?", r"\1@org.junit.Ignore", text)
    if updated != text:
        changes.append("rewrote_Disabled_to_Ignore")
        text = updated
    updated = re.sub(r"(?m)^\s*@Nested\s*\n", "", text)
    if updated != text:
        changes.append("removed_Nested_annotations")
        text = updated
    updated = re.sub(r"(?m)^\s*@TestInstance\s*\([^;\n]*\)\s*\n", "", text)
    if updated != text:
        changes.append("removed_TestInstance_annotations")
        text = updated
    updated = re.sub(r"(?m)^\s*@TempDir\s*\n", "", text)
    if updated != text:
        changes.append("removed_TempDir_annotations")
        text = updated
    updated = re.sub(r"(?m)^(\s*)@RepeatedTest\s*\([^;\n]*\)", r"\1@Test", text)
    if updated != text:
        changes.append("rewrote_RepeatedTest_to_Test")
        text = updated

    text, removed_dynamic = _remove_java_methods_with_annotations(text, ["TestFactory", "TestTemplate"])
    if removed_dynamic:
        changes.append(f"removed_unsupported_junit5_dynamic_tests:{removed_dynamic}")

    if "Assertions." in text:
        text = text.replace("Assertions.", "")
        changes.append("removed_Assertions_qualifier")
    if "Assumptions." in text:
        text = text.replace("Assumptions.", "")
        changes.append("removed_Assumptions_qualifier")
    if re.search(r"\bExecutable\b", text):
        text = re.sub(r"\bExecutable\b", "BugForgeThrowingRunnable", text)
        changes.append("rewrote_junit5_Executable")
    return text, changes


def _publicize_junit4_test_methods(source: str) -> tuple[str, list[str]]:
    text = str(source or "")
    changes: list[str] = []
    pattern = re.compile(
        r"(?m)^(\s*@Test(?:\s*\([^)]*\))?\s*\n(?:\s*@[\w$.]+(?:\([^;\n]*\))?\s*\n)*)(\s*)"
        r"(?!public\b|protected\b|private\b)(void\s+[A-Za-z_$][\w$]*\s*\()"
    )
    updated = pattern.sub(r"\1\2public \3", text)
    if updated != text:
        count = len(pattern.findall(text))
        text = updated
        changes.append(f"publicized_junit4_test_methods:{count}")
    return text, changes


def _rewrite_java9_collection_factories(source: str) -> tuple[str, list[str]]:
    text = str(source or "")
    changes: list[str] = []
    updated = re.sub(r"(?m)^\s*import\s+java\.io\.(StringBuilder|StringBuffer)\s*;\s*\n", "", text)
    if updated != text:
        changes.append("removed_invalid_java_io_text_builder_import")
        text = updated
    updated = re.sub(r"\bList\s*\.\s*of\s*\(", "bugForgeListOf(", text)
    if updated != text:
        changes.append("rewrote_List.of")
        text = updated
    updated = re.sub(r"\bSet\s*\.\s*of\s*\(", "bugForgeSetOf(", text)
    if updated != text:
        changes.append("rewrote_Set.of")
        text = updated
    updated = re.sub(r"\bMap\s*\.\s*of\s*\(", "bugForgeMapOf(", text)
    if updated != text:
        changes.append("rewrote_Map.of")
        text = updated
    return text, changes


def _rewrite_commons_cli_builder(source: str) -> tuple[str, list[str]]:
    text = str(source or "")
    changes: list[str] = []
    had_option_builder = "OptionBuilder" in text
    pattern = re.compile(r"Option\.builder\s*\(\s*([^\)]+?)\s*\)\s*\.longOpt\s*\(\s*([^\)]+?)\s*\)([^;]*?)\.build\s*\(\s*\)")
    replacements: list[tuple[int, int, str]] = []
    for match in pattern.finditer(text):
        option_name = match.group(1).strip()
        long_opt = match.group(2).strip()
        tail = match.group(3) or ""
        has_arg = ".hasArg()" in tail
        has_optional_arg = ".hasOptionalArg()" in tail
        has_args = ".hasArgs()" in tail
        arg_name_match = re.search(r"\.argName\s*\(\s*([^\)]+?)\s*\)", tail)
        desc_match = re.search(r"\.desc\s*\(\s*([^\)]+?)\s*\)", tail)
        required_match = re.search(r"\.required\s*\(\s*(true|false)\s*\)", tail)
        builder_parts = [f"OptionBuilder.withLongOpt({long_opt})"]
        if has_args:
            builder_parts.append(".hasArgs()")
        elif has_optional_arg:
            builder_parts.append(".hasOptionalArg()")
        elif has_arg:
            builder_parts.append(".hasArg()")
        if arg_name_match:
            builder_parts.append(f".withArgName({arg_name_match.group(1).strip()})")
        if desc_match:
            builder_parts.append(f".withDescription({desc_match.group(1).strip()})")
        if required_match and required_match.group(1) == "true":
            builder_parts.append(".isRequired()")
        if option_name in {"null", '"null"'}:
            option_expr = "".join(builder_parts) + ".create()"
        else:
            option_expr = "".join(builder_parts) + f".create({option_name})"
        replacements.append((match.start(), match.end(), option_expr))
    if replacements:
        for start, end, replacement in reversed(replacements):
            text = f"{text[:start]}{replacement}{text[end:]}"
        if not had_option_builder:
            text = text.replace("import org.apache.commons.cli.Option;", "import org.apache.commons.cli.Option;\nimport org.apache.commons.cli.OptionBuilder;")
        changes.append(f"rewrote_commons_cli_builder:{len(replacements)}")
    return text, changes


def _java_import_present(source: str, fqcn: str) -> bool:
    package_name = fqcn.rsplit(".", 1)[0]
    return bool(
        re.search(rf"(?m)^\s*import\s+{re.escape(fqcn)}\s*;\s*$", source)
        or re.search(rf"(?m)^\s*import\s+{re.escape(package_name)}\.\*\s*;\s*$", source)
    )


def _insert_java_import(source: str, fqcn: str) -> str:
    text = str(source or "")
    import_line = f"import {fqcn};"
    if _java_import_present(text, fqcn):
        return text
    imports = list(re.finditer(r"(?m)^\s*import\s+(?:static\s+)?[\w.]+\*?\s*;\s*$", text))
    if imports:
        insert_at = imports[-1].end()
        return f"{text[:insert_at]}\n{import_line}{text[insert_at:]}"
    package_match = re.search(r"(?m)^\s*package\s+[\w.]+\s*;\s*$", text)
    if package_match:
        insert_at = package_match.end()
        return f"{text[:insert_at]}\n\n{import_line}{text[insert_at:]}"
    return f"{import_line}\n{text}"


def _ensure_mockito_annotation_imports(source: str, *, libs_manifest: dict[str, Any] | None = None) -> tuple[str, list[str]]:
    text = str(source or "")
    changes: list[str] = []
    has_mockito_context = _classpath_has_mockito(libs_manifest or {}) or bool(re.search(r"\borg\.mockito\b|\bMockito\b", text))
    if not has_mockito_context:
        return text, changes
    annotation_imports = {
        "Mock": "org.mockito.Mock",
        "Spy": "org.mockito.Spy",
        "Captor": "org.mockito.Captor",
        "InjectMocks": "org.mockito.InjectMocks",
    }
    for annotation, fqcn in annotation_imports.items():
        if re.search(rf"@{annotation}\b", text) and not _java_import_present(text, fqcn):
            text = _insert_java_import(text, fqcn)
            changes.append(f"added_import:{fqcn}")
    return text, changes


def _rewrite_mockito_compatibility(source: str, *, libs_manifest: dict[str, Any] | None = None) -> tuple[str, list[str]]:
    text = str(source or "")
    changes: list[str] = []
    updated = re.sub(
        r"(?m)^\s*import\s+static\s+org\.mockito\.ArgumentMatchers\.(\*|[A-Za-z_$][\w$]*)\s*;\s*$",
        r"import static org.mockito.Mockito.\1;",
        text,
    )
    if updated != text:
        text = updated
        changes.append("rewrote_ArgumentMatchers_static_imports")
    updated = re.sub(
        r"(?m)^\s*import\s+org\.mockito\.ArgumentMatchers\s*;\s*$",
        "import org.mockito.Mockito;",
        text,
    )
    if updated != text:
        text = updated
        changes.append("rewrote_ArgumentMatchers_import")
    updated = re.sub(r"\bArgumentMatchers\s*\.", "Mockito.", text)
    if updated != text:
        text = updated
        changes.append("rewrote_ArgumentMatchers_qualifier")
    updated = re.sub(r"(?m)^\s*private\s+AutoCloseable\s+[A-Za-z_$][\w$]*\s*;\s*\n", "", text)
    updated = re.sub(
        r"(?m)^(\s*)(?:this\.)?[A-Za-z_$][\w$]*\s*=\s*MockitoAnnotations\.openMocks\s*\(\s*this\s*\)\s*;",
        r"\1MockitoAnnotations.initMocks(this);",
        updated,
    )
    updated = re.sub(r"\bMockitoAnnotations\.openMocks\s*\(\s*this\s*\)\s*;", "MockitoAnnotations.initMocks(this);", updated)
    updated = re.sub(
        r"(?m)^\s*(?:this\.)?[A-Za-z_$][\w$]*\.close\s*\(\s*\)\s*;\s*\n",
        "",
        updated,
    )
    if updated != text:
        text = updated
        changes.append("rewrote_MockitoAnnotations_openMocks")
    text, annotation_import_changes = _ensure_mockito_annotation_imports(text, libs_manifest=libs_manifest)
    changes.extend(annotation_import_changes)
    return text, changes


def _append_java_helper_block(source: str, helper: str) -> str:
    text = str(source or "")
    insert_at = text.rfind("\n}")
    if insert_at == -1:
        return text
    return f"{text[:insert_at]}{helper}{text[insert_at:]}"


def _declares_java_method(source: str, method_name: str) -> bool:
    pattern = re.compile(
        r"(?m)^[ \t]*(?:public|private|protected|static|final|synchronized|native|\s|<[^>\n]+>\s+)*"
        r"[\w$<>\[\].?,\s]+\s+"
        + re.escape(method_name)
        + r"\s*\("
    )
    return bool(pattern.search(str(source or "")))


def _append_compatibility_helpers(source: str) -> tuple[str, list[str]]:
    text = str(source or "")
    changes: list[str] = []
    helper_parts: list[str] = []
    needs_throwing = any(name in text for name in ("assertThrows", "assertDoesNotThrow", "BugForgeThrowingRunnable"))
    if needs_throwing and "private interface BugForgeThrowingRunnable" not in text:
        helper_parts.append("""

    private interface BugForgeThrowingRunnable {
        void run() throws Throwable;
    }
""")
    needs_throwing_supplier = "assertDoesNotThrow" in text
    if needs_throwing_supplier and "private interface BugForgeThrowingSupplier" not in text:
        helper_parts.append("""

    private interface BugForgeThrowingSupplier<T> {
        T get() throws Throwable;
    }
""")
    if "assertThrows" in text:
        assert_throws_parts: list[str] = []
        if "assertThrows(Class<T> expectedType, BugForgeThrowingRunnable runnable)" not in text:
            assert_throws_parts.append("""

    private static <T extends Throwable> T assertThrows(Class<T> expectedType, BugForgeThrowingRunnable runnable) {
        return assertThrows(expectedType, runnable, (String) null);
    }
""")
        if "assertThrows(Class<T> expectedType, BugForgeThrowingRunnable runnable, String message)" not in text:
            assert_throws_parts.append("""

    private static <T extends Throwable> T assertThrows(Class<T> expectedType, BugForgeThrowingRunnable runnable, String message) {
        try {
            runnable.run();
        } catch (Throwable actual) {
            if (expectedType.isInstance(actual)) {
                return expectedType.cast(actual);
            }
            AssertionError error = new AssertionError((message == null ? "Unexpected exception type thrown" : message));
            error.initCause(actual);
            throw error;
        }
        throw new AssertionError((message == null ? "Expected " + expectedType.getName() + " to be thrown" : message));
    }
""")
        if "assertThrows(Class<T> expectedType, BugForgeThrowingRunnable runnable, java.util.function.Supplier<String> messageSupplier)" not in text:
            assert_throws_parts.append("""

    private static <T extends Throwable> T assertThrows(Class<T> expectedType, BugForgeThrowingRunnable runnable, java.util.function.Supplier<String> messageSupplier) {
        return assertThrows(expectedType, runnable, messageSupplier == null ? null : messageSupplier.get());
    }
""")
        if assert_throws_parts:
            helper_parts.append("".join(assert_throws_parts))
            changes.append("added_assertThrows_helper")
    if "assertDoesNotThrow" in text:
        assert_does_not_throw_parts: list[str] = []
        if "assertDoesNotThrow(BugForgeThrowingRunnable runnable)" not in text:
            assert_does_not_throw_parts.append("""

    private static void assertDoesNotThrow(BugForgeThrowingRunnable runnable) {
        assertDoesNotThrow(runnable, (String) null);
    }
""")
        if "assertDoesNotThrow(BugForgeThrowingRunnable runnable, String message)" not in text:
            assert_does_not_throw_parts.append("""

    private static void assertDoesNotThrow(BugForgeThrowingRunnable runnable, String message) {
        try {
            runnable.run();
        } catch (Throwable actual) {
            AssertionError error = new AssertionError(message == null ? "Unexpected exception: " + actual : message);
            error.initCause(actual);
            throw error;
        }
    }
""")
        if "assertDoesNotThrow(BugForgeThrowingRunnable runnable, java.util.function.Supplier<String> messageSupplier)" not in text:
            assert_does_not_throw_parts.append("""

    private static void assertDoesNotThrow(BugForgeThrowingRunnable runnable, java.util.function.Supplier<String> messageSupplier) {
        assertDoesNotThrow(runnable, messageSupplier == null ? null : messageSupplier.get());
    }
""")
        if "assertDoesNotThrow(BugForgeThrowingSupplier<T> supplier)" not in text:
            assert_does_not_throw_parts.append("""

    private static <T> T assertDoesNotThrow(BugForgeThrowingSupplier<T> supplier) {
        return assertDoesNotThrow(supplier, (String) null);
    }
""")
        if "assertDoesNotThrow(BugForgeThrowingSupplier<T> supplier, String message)" not in text:
            assert_does_not_throw_parts.append("""

    private static <T> T assertDoesNotThrow(BugForgeThrowingSupplier<T> supplier, String message) {
        try {
            return supplier.get();
        } catch (Throwable actual) {
            AssertionError error = new AssertionError(message == null ? "Unexpected exception: " + actual : message);
            error.initCause(actual);
            throw error;
        }
    }
""")
        if "assertDoesNotThrow(BugForgeThrowingSupplier<T> supplier, java.util.function.Supplier<String> messageSupplier)" not in text:
            assert_does_not_throw_parts.append("""

    private static <T> T assertDoesNotThrow(BugForgeThrowingSupplier<T> supplier, java.util.function.Supplier<String> messageSupplier) {
        return assertDoesNotThrow(supplier, messageSupplier == null ? null : messageSupplier.get());
    }
""")
        if assert_does_not_throw_parts:
            helper_parts.append("".join(assert_does_not_throw_parts))
            changes.append("added_assertDoesNotThrow_helper")
    if "assertInstanceOf" in text and "static <T> T assertInstanceOf" not in text:
        helper_parts.append("""

    private static <T> T assertInstanceOf(Class<T> expectedType, Object actual) {
        return assertInstanceOf(expectedType, actual, (String) null);
    }

    private static <T> T assertInstanceOf(Class<T> expectedType, Object actual, String message) {
        if (!expectedType.isInstance(actual)) {
            String actualType = actual == null ? "null" : actual.getClass().getName();
            throw new AssertionError(message == null ? "Expected instance of " + expectedType.getName() + " but got " + actualType : message);
        }
        return expectedType.cast(actual);
    }

    private static <T> T assertInstanceOf(Class<T> expectedType, Object actual, java.util.function.Supplier<String> messageSupplier) {
        return assertInstanceOf(expectedType, actual, messageSupplier == null ? null : messageSupplier.get());
    }
""")
        changes.append("added_assertInstanceOf_helper")
    if "assertNotEquals" in text and not _declares_java_method(text, "assertNotEquals"):
        helper_parts.append("""

    private static void assertNotEquals(Object unexpected, Object actual) {
        if (unexpected == null ? actual == null : unexpected.equals(actual)) {
            throw new AssertionError("Values should be different");
        }
    }

    private static void assertNotEquals(Object unexpected, Object actual, String message) {
        if (unexpected == null ? actual == null : unexpected.equals(actual)) {
            throw new AssertionError(message == null ? "Values should be different" : message);
        }
    }

    private static void assertNotEquals(Object unexpected, Object actual, java.util.function.Supplier<String> messageSupplier) {
        assertNotEquals(unexpected, actual, messageSupplier == null ? null : messageSupplier.get());
    }
""")
        changes.append("added_assertNotEquals_helper")
    if "bugForgeListOf(" in text and "bugForgeListOf(T... values)" not in text:
        helper_parts.append("""

    @SafeVarargs
    private static <T> java.util.List<T> bugForgeListOf(T... values) {
        return new java.util.ArrayList<T>(java.util.Arrays.asList(values));
    }
""")
        changes.append("added_List.of_helper")
    if "bugForgeSetOf(" in text and "bugForgeSetOf(T... values)" not in text:
        helper_parts.append("""

    @SafeVarargs
    private static <T> java.util.Set<T> bugForgeSetOf(T... values) {
        return new java.util.LinkedHashSet<T>(java.util.Arrays.asList(values));
    }
""")
        changes.append("added_Set.of_helper")
    if "bugForgeMapOf(" in text and "bugForgeMapOf(Object... entries)" not in text:
        helper_parts.append("""

    @SuppressWarnings("unchecked")
    private static <K, V> java.util.Map<K, V> bugForgeMapOf(Object... entries) {
        java.util.Map<K, V> map = new java.util.LinkedHashMap<K, V>();
        for (int i = 0; i + 1 < entries.length; i += 2) {
            map.put((K) entries[i], (V) entries[i + 1]);
        }
        return map;
    }
""")
        changes.append("added_Map.of_helper")
    if helper_parts:
        text = _append_java_helper_block(text, "".join(helper_parts))
    return text, changes


def _rewrite_junit5_to_junit4(source: str, *, libs_manifest: dict[str, Any] | None = None) -> tuple[str, list[str]]:
    text = str(source or "")
    changes: list[str] = []
    replacements = [
        ("import org.junit.jupiter.api.AfterAll;", "import org.junit.AfterClass;"),
        ("import org.junit.jupiter.api.AfterEach;", "import org.junit.After;"),
        ("import org.junit.jupiter.api.BeforeAll;", "import org.junit.BeforeClass;"),
        ("import org.junit.jupiter.api.BeforeEach;", "import org.junit.Before;"),
        ("import org.junit.jupiter.api.Test;", "import org.junit.Test;"),
        ("import static org.junit.jupiter.api.Assertions.", "import static org.junit.Assert."),
        ("@BeforeEach", "@Before"),
        ("@AfterEach", "@After"),
        ("@BeforeAll", "@BeforeClass"),
        ("@AfterAll", "@AfterClass"),
    ]
    for old, new in replacements:
        if old in text:
            text = text.replace(old, new)
            changes.append(f"{old}->{new}")
    removed_patterns = [
        r"(?m)^\s*import\s+org\.junit\.jupiter\.api\.extension\.ExtendWith;\s*\n",
        r"(?m)^\s*import\s+org\.mockito\.junit\.jupiter\.MockitoExtension;\s*\n",
        r"(?m)^\s*@ExtendWith\s*\(\s*MockitoExtension\.class\s*\)\s*\n",
        r"(?m)^\s*import\s+static\s+org\.junit\.Assert\.(assertThrows|assertDoesNotThrow|assertInstanceOf|assertNotEquals);\s*\n",
        r"(?m)^\s*import\s+static\s+org\.junit\.jupiter\.api\.Assertions\.(assertThrows|assertDoesNotThrow|assertInstanceOf|assertNotEquals);\s*\n",
    ]
    for pattern in removed_patterns:
        updated = re.sub(pattern, "", text)
        if updated != text:
            text = updated
            changes.append(f"removed:{pattern}")
    text, residual_junit5_changes = _rewrite_residual_junit5_features(text)
    changes.extend(residual_junit5_changes)
    text, parameterized_changes = _remove_parameterized_junit5_tests(text)
    changes.extend(parameterized_changes)
    text, message_last_changes = _rewrite_assertion_message_last(text)
    changes.extend(message_last_changes)
    text, collection_changes = _rewrite_java9_collection_factories(text)
    changes.extend(collection_changes)
    text, cli_builder_changes = _rewrite_commons_cli_builder(text)
    changes.extend(cli_builder_changes)
    text, mockito_changes = _rewrite_mockito_compatibility(text, libs_manifest=libs_manifest)
    changes.extend(mockito_changes)
    text = re.sub(r"(?m)^class\s+", "public class ", text)
    text, publicized_changes = _publicize_junit4_test_methods(text)
    changes.extend(publicized_changes)
    text = re.sub(r"(?m)^(\s*)(void\s+test)", r"\1public \2", text)
    text = re.sub(r"(?m)^(\s*)(void\s+(setup|teardown))", r"\1public \2", text)
    updated = re.sub(r"(?m)^(\s*public\s+void\s+test[^{()]*(?:\([^)]*\))\s*)(\{)", r"\1throws Exception \2", text)
    if updated != text:
        text = updated
        changes.append("added_throws_exception_to_test_methods")
    legacy_helper_replacements = [
        ("assertThrows(expectedType, runnable, null);", "assertThrows(expectedType, runnable, (String) null);"),
        ("assertDoesNotThrow(runnable, null);", "assertDoesNotThrow(runnable, (String) null);"),
        ("assertInstanceOf(expectedType, actual, null);", "assertInstanceOf(expectedType, actual, (String) null);"),
    ]
    for old, new in legacy_helper_replacements:
        if old in text:
            text = text.replace(old, new)
            changes.append(f"fixed_legacy_helper_null_overload:{old}")
    text, helper_changes = _append_compatibility_helpers(text)
    changes.extend(helper_changes)
    return text, changes


def _copy_generated_suite(src_dir: Path, dst_dir: Path, *, libs_manifest: dict[str, Any] | None = None, target_handle: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    if dst_dir.exists():
        shutil.rmtree(dst_dir)
    ensure_dir(dst_dir)
    copied: list[dict[str, Any]] = []
    if not src_dir.exists():
        return copied
    for src in sorted(src_dir.rglob("*.java")):
        rel = src.relative_to(src_dir)
        if "temp" in rel.parts:
            continue
        dst = dst_dir / rel
        ensure_dir(dst.parent)
        source = src.read_text(encoding="utf-8", errors="replace")
        rewritten, compatibility_changes = _rewrite_junit5_to_junit4(source, libs_manifest=libs_manifest)
        if "@Test" not in rewritten:
            copied.append({
                "src": str(src),
                "dst": "",
                "relative_path": rel.as_posix(),
                "compatibility_mode": "skipped_no_junit_tests",
                "compatibility_changes": compatibility_changes,
            })
            continue
        dst.write_text(rewritten, encoding="utf-8")
        copied.append({
            "src": str(src),
            "dst": str(dst),
            "relative_path": rel.as_posix(),
            "compatibility_mode": "junit4" if compatibility_changes else "unchanged",
            "compatibility_changes": compatibility_changes,
        })
    return copied


def _test_method_sort_key(method: dict[str, Any]) -> tuple[int, str]:
    return (int(method.get("start") or 0), str(method.get("name") or ""))


def _line_start_before(text: str, index: int) -> int:
    return text.rfind("\n", 0, max(0, index)) + 1


def _expand_test_annotation_start(text: str, annotation_start: int) -> int:
    start = _line_start_before(text, annotation_start)
    while start > 0:
        previous_end = start - 1
        previous_start = _line_start_before(text, previous_end)
        previous_line = text[previous_start:previous_end].strip()
        if previous_line.startswith("@"):
            start = previous_start
            continue
        if previous_line == "":
            break
        break
    return start


def _java_method_name_from_signature(signature: str) -> str:
    compact = re.sub(r"\s+", " ", str(signature or "").strip())
    compact = re.sub(r"\s+throws\s+.+$", "", compact)
    match = re.search(r"([A-Za-z_$][\w$]*)\s*\([^(){};]*\)\s*$", compact)
    return match.group(1) if match else ""


def _extract_junit_test_methods(source: str) -> list[dict[str, Any]]:
    text = str(source or "")
    methods: list[dict[str, Any]] = []
    seen_starts: set[int] = set()
    test_annotation = re.compile(r"(?m)^[ \t]*@(?:org\.junit\.)?Test\b[^\n]*(?:\n[ \t]*@[A-Za-z0-9_$.]+(?:\([^;\n]*\))?[^\n]*)*")
    for match in test_annotation.finditer(text):
        open_index = text.find("{", match.end())
        if open_index == -1:
            continue
        signature = text[match.end():open_index]
        method_name = _java_method_name_from_signature(signature)
        if not method_name:
            continue
        close_index = _find_matching_delimiter(text, open_index, "{", "}")
        if close_index == -1:
            continue
        start = _expand_test_annotation_start(text, match.start())
        if start in seen_starts:
            continue
        seen_starts.add(start)
        end = close_index + 1
        if end < len(text) and text[end] == "\n":
            end += 1
        methods.append({
            "index": len(methods),
            "name": method_name,
            "start": start,
            "end": end,
            "annotation_start": match.start(),
            "signature": signature.strip(),
            "source": text[start:end],
        })
    methods.sort(key=_test_method_sort_key)
    for idx, method in enumerate(methods):
        method["index"] = idx
    return methods


def _java_source_with_selected_tests(source: str, methods: list[dict[str, Any]], retained_indexes: set[int]) -> str:
    text = str(source or "")
    for method in sorted(methods, key=_test_method_sort_key, reverse=True):
        index = int(method.get("index") or 0)
        if index in retained_indexes:
            continue
        start = int(method.get("start") or 0)
        end = int(method.get("end") or start)
        if 0 <= start <= end <= len(text):
            text = f"{text[:start]}{text[end:]}"
    text = re.sub(r"\n{4,}", "\n\n\n", text)
    return text


def _fixed_green_artifact_id(raw: str) -> str:
    """Keep report path components below NAME_MAX without changing test names."""
    candidate = safe_fs_name(raw)
    encoded = candidate.encode("utf-8")
    if len(encoded) <= 200:
        return candidate
    digest = hashlib.sha256(encoded).hexdigest()[:16]
    prefix = encoded[:182].decode("utf-8", errors="ignore")
    return prefix + "__" + digest


def _candidate_method_id(relative_path: Path, method: dict[str, Any]) -> str:
    stem = relative_path.as_posix().removesuffix(".java").replace("/", "__")
    return _fixed_green_artifact_id(f"{stem}__{int(method.get('index') or 0):03d}__{method.get('name') or 'test'}")


def _gate_status(gate: dict[str, Any]) -> str:
    if str(gate.get("adapter_status") or "") == "exception":
        return "exception"
    compile_status = str(((gate.get("compile_gate") or {}).get("status")) or "")
    test_status = str(((gate.get("test_gate") or {}).get("status")) or "")
    if compile_status != "passed":
        return f"compile_{compile_status or 'missing'}"
    if test_status != "passed":
        return f"test_{test_status or 'missing'}"
    return "passed"


def _gate_passed(gate: dict[str, Any]) -> bool:
    return _gate_status(gate) == "passed"


def _compact_gate_result(gate: dict[str, Any]) -> dict[str, Any]:
    compile_gate = dict(gate.get("compile_gate") or {})
    test_gate = dict(gate.get("test_gate") or {})
    return {
        "status": _gate_status(gate),
        "compile_status": str(compile_gate.get("status") or ""),
        "test_status": str(test_gate.get("status") or ""),
        "compile_returncode": compile_gate.get("returncode"),
        "test_returncode": test_gate.get("returncode"),
        "compile_duration_seconds": compile_gate.get("duration_seconds"),
        "test_duration_seconds": test_gate.get("duration_seconds"),
        "compile_stdout_excerpt": str(compile_gate.get("stdout_excerpt") or "")[-2000:],
        "compile_stderr_excerpt": str(compile_gate.get("stderr_excerpt") or "")[-2000:],
        "test_stdout_excerpt": str(test_gate.get("stdout_excerpt") or "")[-2000:],
        "test_stderr_excerpt": str(test_gate.get("stderr_excerpt") or "")[-2000:],
        "failing_tests_text": str(test_gate.get("failing_tests_text") or "")[-4000:],
        "compile_command": compile_gate.get("command") or [],
        "test_command": test_gate.get("command") or [],
    }


def _run_fixed_green_gate(
    *,
    defects4j_root: Path,
    checkout_dir: Path,
    candidate_suite_dir: Path,
    timeout_seconds: int,
) -> dict[str, Any]:
    try:
        gate = compile_and_run_external_suite(
            defects4j_root=defects4j_root,
            checkout_dir=checkout_dir,
            generated_suite_dir=candidate_suite_dir,
            timeout_seconds=timeout_seconds,
        )
        gate["adapter_status"] = _gate_status(gate)
        return gate
    except Exception as exc:  # pragma: no cover - diagnostic path for remote gates
        return {
            "adapter_status": "exception",
            "error_type": type(exc).__name__,
            "error_message": str(exc),
            "compile_gate": {"status": "exception", "command": [], "stdout_excerpt": "", "stderr_excerpt": ""},
            "test_gate": {"status": "not_run", "command": [], "stdout_excerpt": "", "stderr_excerpt": ""},
        }


def _apply_fixed_green_filter(
    *,
    generated_suite_dir: Path,
    fixed_workspace_dir: Path,
    defects4j_root: Path,
    report_dir: Path,
    timeout_seconds: int,
) -> dict[str, Any]:
    report_dir = report_dir.resolve()
    report_path = report_dir / "ktester_fixed_green_filter.json"
    candidate_root = report_dir / "candidate_suites"
    gate_result_root = report_dir / "candidate_gate_results"
    unfiltered_dir = report_dir / "generated_suite_unfiltered"
    filter_workspace = report_dir / "workspaces" / "fixed"
    timeout = max(1, int(timeout_seconds or 120))
    report: dict[str, Any] = {
        "schema_version": "bugforge.ktester.fixed_green_filter.v1",
        "status": "not_run",
        "generated_suite_dir": str(generated_suite_dir),
        "fixed_workspace_dir": str(fixed_workspace_dir),
        "defects4j_root": str(defects4j_root),
        "report_dir": str(report_dir),
        "report_path": str(report_path),
        "generated_suite_unfiltered_dir": str(unfiltered_dir),
        "timeout_seconds": timeout,
        "files": [],
        "summary": {
            "files_before": 0,
            "files_after": 0,
            "methods_before": 0,
            "methods_retained": 0,
            "methods_removed": 0,
            "method_gate_exceptions": 0,
        },
        "final_suite_gate": {"status": "not_run"},
        "generated_at": now_iso(),
    }
    ensure_dir(report_dir)
    ensure_dir(candidate_root)
    ensure_dir(gate_result_root)
    before_files = [Path(path) for path in _collect_generated_java_files(generated_suite_dir)]
    report["summary"]["files_before"] = len(before_files)
    if not before_files:
        report["status"] = "skipped_no_generated_suite"
        write_json(report_path, report)
        return report

    if unfiltered_dir.exists():
        shutil.rmtree(unfiltered_dir)
    shutil.copytree(generated_suite_dir, unfiltered_dir)
    if filter_workspace.exists():
        shutil.rmtree(filter_workspace)
    _copytree_clean(fixed_workspace_dir, filter_workspace)

    try:
        for java_file in before_files:
            if not java_file.exists():
                continue
            relative_path = java_file.relative_to(generated_suite_dir)
            source = java_file.read_text(encoding="utf-8", errors="replace")
            methods = _extract_junit_test_methods(source)
            file_report: dict[str, Any] = {
                "relative_path": relative_path.as_posix(),
                "path": str(java_file),
                "status": "not_run",
                "methods_before": len(methods),
                "methods_retained": 0,
                "methods_removed": 0,
                "method_results": [],
            }
            report["summary"]["methods_before"] += len(methods)
            if not methods:
                candidate_id = _fixed_green_artifact_id(relative_path.as_posix().removesuffix(".java") + "__whole_file")
                candidate_suite_dir = candidate_root / candidate_id
                if candidate_suite_dir.exists():
                    shutil.rmtree(candidate_suite_dir)
                candidate_file = candidate_suite_dir / relative_path
                ensure_dir(candidate_file.parent)
                candidate_file.write_text(source, encoding="utf-8")
                gate = _run_fixed_green_gate(
                    defects4j_root=defects4j_root,
                    checkout_dir=filter_workspace,
                    candidate_suite_dir=candidate_suite_dir,
                    timeout_seconds=timeout,
                )
                gate_summary = _compact_gate_result(gate)
                gate_result_path = gate_result_root / f"{candidate_id}.json"
                write_json(gate_result_path, gate)
                if _gate_passed(gate):
                    file_report["status"] = "retained_whole_file_no_method_split"
                    file_report["methods_retained"] = 1
                    report["summary"]["methods_retained"] += 1
                else:
                    java_file.unlink(missing_ok=True)
                    file_report["status"] = "removed_whole_file_no_method_split"
                    file_report["methods_removed"] = 1
                    report["summary"]["methods_removed"] += 1
                    if gate_summary["status"] == "exception":
                        report["summary"]["method_gate_exceptions"] += 1
                file_report["method_results"].append({
                    "name": "<whole_file>",
                    "candidate_id": candidate_id,
                    "retained": _gate_passed(gate),
                    "gate_result_path": str(gate_result_path),
                    "gate": gate_summary,
                })
                report["files"].append(file_report)
                continue

            retained_indexes: set[int] = set()
            for method in methods:
                candidate_id = _candidate_method_id(relative_path, method)
                candidate_suite_dir = candidate_root / candidate_id
                if candidate_suite_dir.exists():
                    shutil.rmtree(candidate_suite_dir)
                candidate_file = candidate_suite_dir / relative_path
                ensure_dir(candidate_file.parent)
                candidate_source = _java_source_with_selected_tests(source, methods, {int(method.get("index") or 0)})
                candidate_file.write_text(candidate_source, encoding="utf-8")
                gate = _run_fixed_green_gate(
                    defects4j_root=defects4j_root,
                    checkout_dir=filter_workspace,
                    candidate_suite_dir=candidate_suite_dir,
                    timeout_seconds=timeout,
                )
                gate_summary = _compact_gate_result(gate)
                gate_result_path = gate_result_root / f"{candidate_id}.json"
                write_json(gate_result_path, gate)
                retained = _gate_passed(gate)
                if retained:
                    retained_indexes.add(int(method.get("index") or 0))
                    report["summary"]["methods_retained"] += 1
                else:
                    report["summary"]["methods_removed"] += 1
                    if gate_summary["status"] == "exception":
                        report["summary"]["method_gate_exceptions"] += 1
                file_report["method_results"].append({
                    "name": str(method.get("name") or ""),
                    "index": int(method.get("index") or 0),
                    "candidate_id": candidate_id,
                    "retained": retained,
                    "gate_result_path": str(gate_result_path),
                    "gate": gate_summary,
                })

            if retained_indexes:
                java_file.write_text(_java_source_with_selected_tests(source, methods, retained_indexes), encoding="utf-8")
                file_report["status"] = "retained"
                file_report["methods_retained"] = len(retained_indexes)
                file_report["methods_removed"] = len(methods) - len(retained_indexes)
            else:
                java_file.unlink(missing_ok=True)
                file_report["status"] = "removed_no_fixed_green_methods"
                file_report["methods_removed"] = len(methods)
            report["files"].append(file_report)

        after_files = _collect_generated_java_files(generated_suite_dir)
        report["summary"]["files_after"] = len(after_files)
        if after_files:
            if filter_workspace.exists():
                shutil.rmtree(filter_workspace)
            _copytree_clean(fixed_workspace_dir, filter_workspace)
            final_gate = _run_fixed_green_gate(
                defects4j_root=defects4j_root,
                checkout_dir=filter_workspace,
                candidate_suite_dir=generated_suite_dir,
                timeout_seconds=timeout,
            )
            final_gate_path = report_dir / "final_suite_gate_result.json"
            write_json(final_gate_path, final_gate)
            report["final_suite_gate"] = {
                "path": str(final_gate_path),
                "gate": _compact_gate_result(final_gate),
            }
            if not _gate_passed(final_gate):
                fallback_root = candidate_root / "final_singleton_fallback"
                fallback_attempts: list[dict[str, Any]] = []
                singleton_retained = False
                for java_file_text in after_files:
                    java_file = Path(java_file_text)
                    if not java_file.exists():
                        continue
                    relative_path = java_file.relative_to(generated_suite_dir)
                    source = java_file.read_text(encoding="utf-8", errors="replace")
                    methods = _extract_junit_test_methods(source)
                    for method in methods:
                        candidate_id = _candidate_method_id(relative_path, method)
                        candidate_suite_dir = fallback_root / candidate_id
                        if candidate_suite_dir.exists():
                            shutil.rmtree(candidate_suite_dir)
                        candidate_file = candidate_suite_dir / relative_path
                        ensure_dir(candidate_file.parent)
                        candidate_source = _java_source_with_selected_tests(source, methods, {int(method.get("index") or 0)})
                        candidate_file.write_text(candidate_source, encoding="utf-8")
                        if filter_workspace.exists():
                            shutil.rmtree(filter_workspace)
                        _copytree_clean(fixed_workspace_dir, filter_workspace)
                        fallback_gate = _run_fixed_green_gate(
                            defects4j_root=defects4j_root,
                            checkout_dir=filter_workspace,
                            candidate_suite_dir=candidate_suite_dir,
                            timeout_seconds=timeout,
                        )
                        fallback_gate_path = gate_result_root / f"final_singleton__{candidate_id}.json"
                        write_json(fallback_gate_path, fallback_gate)
                        fallback_summary = _compact_gate_result(fallback_gate)
                        fallback_attempts.append({
                            "relative_path": relative_path.as_posix(),
                            "name": str(method.get("name") or ""),
                            "candidate_id": candidate_id,
                            "retained": _gate_passed(fallback_gate),
                            "gate_result_path": str(fallback_gate_path),
                            "gate": fallback_summary,
                        })
                        if _gate_passed(fallback_gate):
                            if generated_suite_dir.exists():
                                shutil.rmtree(generated_suite_dir)
                            final_file = generated_suite_dir / relative_path
                            ensure_dir(final_file.parent)
                            final_file.write_text(candidate_source, encoding="utf-8")
                            final_gate = fallback_gate
                            write_json(final_gate_path, final_gate)
                            report["final_suite_gate"] = {
                                "path": str(final_gate_path),
                                "gate": fallback_summary,
                            }
                            report["final_suite_fallback"] = {
                                "status": "retained_singleton_after_combined_gate_failure",
                                "attempts": fallback_attempts,
                            }
                            singleton_retained = True
                            break
                    if singleton_retained:
                        break
                if not singleton_retained:
                    if generated_suite_dir.exists():
                        shutil.rmtree(generated_suite_dir)
                    ensure_dir(generated_suite_dir)
                    report["final_suite_fallback"] = {
                        "status": "removed_all_after_combined_gate_failure",
                        "attempts": fallback_attempts,
                    }
                after_files = _collect_generated_java_files(generated_suite_dir)
                report["summary"]["files_after"] = len(after_files)
                report["summary"]["methods_retained_after_final_guard"] = sum(
                    len(_extract_junit_test_methods(Path(path).read_text(encoding="utf-8", errors="replace")))
                    for path in after_files
                )
        else:
            report["final_suite_gate"] = {"status": "not_run_empty_suite"}
        if not after_files:
            report["status"] = "removed_all_tests"
        else:
            final_status = str(((report.get("final_suite_gate") or {}).get("gate") or {}).get("status") or "")
            report["status"] = "passed" if final_status == "passed" else "filtered_with_final_gate_failure"
    finally:
        if filter_workspace.exists():
            shutil.rmtree(filter_workspace, ignore_errors=True)
        report["filter_workspace_removed"] = True
        write_json(report_path, report)
    return report


def _fixed_green_filter_payload_summary(report: dict[str, Any]) -> dict[str, Any]:
    final_suite_gate = report.get("final_suite_gate") or {}
    final_gate_summary = final_suite_gate.get("gate") if isinstance(final_suite_gate, dict) else None
    fallback = report.get("final_suite_fallback") or {}
    return {
        "schema_version": str(report.get("schema_version") or "bugforge.ktester.fixed_green_filter.v1"),
        "status": str(report.get("status") or ""),
        "summary": dict(report.get("summary") or {}),
        "report_path": str(report.get("report_path") or ""),
        "report_dir": str(report.get("report_dir") or ""),
        "generated_suite_unfiltered_dir": str(report.get("generated_suite_unfiltered_dir") or ""),
        "final_suite_gate_status": str((final_gate_summary or {}).get("status") or final_suite_gate.get("status") or ""),
        "final_suite_gate_path": str(final_suite_gate.get("path") or "") if isinstance(final_suite_gate, dict) else "",
        "final_suite_fallback_status": str(fallback.get("status") or "") if isinstance(fallback, dict) else "",
        "timeout_seconds": report.get("timeout_seconds"),
    }


def _reset_symlink(link_path: Path, target: Path) -> None:
    if link_path.is_symlink() or link_path.exists():
        if link_path.is_dir() and not link_path.is_symlink():
            shutil.rmtree(link_path)
        else:
            link_path.unlink()
    ensure_dir(link_path.parent)
    link_path.symlink_to(target, target_is_directory=True)


def _prepare_maven_layout_links(project_dir: Path, source_file_path: str) -> list[dict[str, str]]:
    links: list[dict[str, str]] = []
    normalized_source = str(source_file_path or "").replace("\\", "/")
    if normalized_source.startswith("src/main/java/"):
        return links
    if normalized_source.startswith("src/java/"):
        src_java = project_dir / "src" / "java"
        main_java = project_dir / "src" / "main" / "java"
        if src_java.exists() and not main_java.exists():
            shutil.copytree(src_java, main_java)
            links.append({"layout": "copied", "src": str(src_java), "dst": str(main_java)})
    src_test = project_dir / "src" / "test"
    test_java = project_dir / "src" / "test" / "java"
    if src_test.exists() and not test_java.exists():
        ensure_dir(test_java)
    return links


def _prepare_project_libs(*, project_dir: Path, defects4j_root: str | Path) -> dict[str, Any]:
    libs_dir = project_dir / "libs"
    ensure_dir(libs_dir)
    copied: list[dict[str, str]] = []
    try:
        cp_raw = _export_property(defects4j_root=defects4j_root, checkout_dir=project_dir, prop="cp.compile")
    except Exception as exc:
        return {"status": "export_failed", "libs_dir": str(libs_dir), "error": str(exc), "copied": copied}
    cp_test_raw = ""
    cp_test_error = ""
    try:
        cp_test_raw = _export_property(defects4j_root=defects4j_root, checkout_dir=project_dir, prop="cp.test")
    except Exception as exc:
        cp_test_error = str(exc)
    for raw_entry in str(cp_raw or "").split(":"):
        entry = Path(raw_entry.strip())
        if not entry.exists() or not entry.is_file() or entry.suffix.lower() != ".jar":
            continue
        dst = libs_dir / entry.name
        if not dst.exists():
            shutil.copy2(entry, dst)
        copied.append({"src": str(entry), "dst": str(dst)})
    return {
        "status": "prepared",
        "libs_dir": str(libs_dir),
        "copied": copied,
        "classpath": cp_raw,
        "compile_classpath": cp_raw,
        "test_classpath": cp_test_raw,
        "test_classpath_error": cp_test_error,
    }


def _classpath_has_mockito(libs_manifest: dict[str, Any]) -> bool:
    manifest = libs_manifest or {}
    candidates: list[str] = []
    for key in ("classpath", "compile_classpath", "test_classpath"):
        for raw_entry in str(manifest.get(key) or "").split(":"):
            name = Path(raw_entry.strip()).name.lower()
            if name:
                candidates.append(name)
    for item in manifest.get("copied") or []:
        if not isinstance(item, dict):
            continue
        for key in ("src", "dst"):
            name = Path(str(item.get(key) or "")).name.lower()
            if name:
                candidates.append(name)
    return any("mockito" in name for name in candidates)


def _uses_mockito(source: str) -> bool:
    text = str(source or "")
    return bool(re.search(r"\borg\.mockito\b|\bMockito\b|@Mock\b|@Spy\b|@Captor\b|@InjectMocks\b|\bwhen\s*\(|\bverify\s*\(|\bmock\s*\(", text))


def _resolve_ktester_llm_config(
    *,
    explicit_model: str,
    explicit_api_base_url: str,
    explicit_api_key: str,
    config_path: str | Path | None,
) -> dict[str, Any]:
    config_payload: dict[str, Any] = {}
    config_file = Path(config_path) if config_path else CODE_ROOT / "agent" / "config.json"
    if config_file.exists():
        try:
            config_payload = json.loads(config_file.read_text(encoding="utf-8", errors="replace"))
        except Exception:
            config_payload = {}

    openai_cfg = dict(config_payload.get("openai") or {})
    model = str(explicit_model or openai_cfg.get("model") or os.environ.get("KTESTER_MODEL") or "")
    if not model:
        raise ValueError("Set openai.model in the selected model configuration")
    base_url = str(
        explicit_api_base_url
        or openai_cfg.get("base_url")
        or os.environ.get("KTESTER_API_BASE_URL")
        or os.environ.get("OPENAI_BASE_URL")
        or ""
    )

    from agent.common import resolve_openai_api_key
    from agent.model_request_options import model_request_options, model_temperature
    key_value, key_source = resolve_openai_api_key(openai_cfg)
    if explicit_api_key:
        key_value, key_source = explicit_api_key, "explicit"
    if not key_value:
        raise ValueError("Missing KTester model credential. Set the configured API key environment variable.")

    api_key_env_var = "KTESTER_OPENAI_API_KEY"
    return {
        "model": model,
        "base_url": base_url,
        "temperature": model_temperature(openai_cfg),
        "request_options": model_request_options({**openai_cfg, "model": model}, api="chat"),
        "record_full_io": bool(config_payload.get("record_full_io", False)),
        "api_key": key_value,
        "api_key_env_var": api_key_env_var,
        "api_key_source": key_source,
        "config_path": str(config_file) if config_file.exists() else "",
    }


def run_ktester_baseline(
    *,
    experiment_root: str | Path,
    instance_id: str,
    method_target_id: str,
    target_handle: dict[str, Any],
    fixed_workspace_dir: str | Path,
    defects4j_root: str | Path,
    ktester_root: str | Path,
    ktester_python: str = "python3",
    ktester_pythonpath: str = "",
    ktester_timeout_seconds: int = 1800,
    ktester_repair_rounds: int = 5,
    ktester_model: str = "",
    ktester_api_base_url: str = "",
    ktester_api_key: str = "",
    ktester_temperature: float | None = None,
    ktester_max_workers: int = 1,
    ktester_java_home: str = "/usr/lib/jvm/java-17-openjdk-amd64",
    config_path: str | Path | None = None,
    keep_workspace: bool = True,
    workspace_root: str | Path | None = None,
) -> tuple[dict[str, Any], Path]:
    experiment_root = Path(experiment_root).expanduser().resolve()
    fixed_workspace = Path(fixed_workspace_dir).expanduser().resolve()
    ktester_root = Path(ktester_root).expanduser().resolve()
    ktester_source_code_dir = (ktester_root / "code").resolve()
    method_id = str(method_target_id or target_handle.get("method_target_id") or "unknown_target")
    instance_slug = safe_fs_name(instance_id)
    method_slug = safe_fs_name(method_id)
    run_dir = experiment_root / "runs" / "ktester" / instance_slug / method_slug
    ensure_dir(run_dir)
    logs_dir = run_dir / "logs"
    metrics_dir = run_dir / "metrics"
    ensure_dir(metrics_dir)
    usage_path = metrics_dir / "ktester_usage.jsonl"
    usage_path.write_text("", encoding="utf-8")
    transient_root = Path(workspace_root).expanduser().resolve() if workspace_root else run_dir
    transient_root.mkdir(parents=True, exist_ok=True)
    workspace_dir = transient_root / "ktester_workspace"
    code_dir = transient_root / "ktester_code"
    dataset_dir = workspace_dir / "dataset" / "projects"
    code_info_dir = workspace_dir / "dataset" / "project_index"
    evaluation_dir = workspace_dir / "evaluation"
    project_name = _project_identifier(instance_id)
    case_id = _case_identifier(method_id, target_handle)
    project_dir = dataset_dir / project_name
    generated_suite_dir = run_dir / "generated_suite"
    tester_result_path = run_dir / "tester_run_result.json"
    llm_config = _resolve_ktester_llm_config(
        explicit_model=ktester_model,
        explicit_api_base_url=ktester_api_base_url,
        explicit_api_key=ktester_api_key,
        config_path=config_path,
    )
    if ktester_temperature is None:
        ktester_temperature = llm_config["temperature"]

    if workspace_dir.exists():
        shutil.rmtree(workspace_dir)
    _copy_ktester_code_template(ktester_source_code_dir, code_dir)
    ensure_dir(dataset_dir)
    ensure_dir(code_info_dir / "json")
    ensure_dir(code_info_dir / "codegraph")
    ensure_dir(code_info_dir / "lucene")
    ensure_dir(evaluation_dir)
    ensure_dir(evaluation_dir / project_name / "responses" / case_id)
    ensure_dir(evaluation_dir / project_name / "test_classes" / "temp")
    ensure_dir(evaluation_dir / project_name / "time_records")
    ensure_dir(logs_dir)
    _copytree_clean(fixed_workspace, project_dir)
    layout_links = _prepare_maven_layout_links(project_dir, str(target_handle.get("file_path") or ""))
    libs_manifest = _prepare_project_libs(project_dir=project_dir, defects4j_root=defects4j_root)

    tests_dir = _export_property(defects4j_root=defects4j_root, checkout_dir=project_dir, prop="dir.src.tests")
    src_tests = project_dir / str(tests_dir).replace("\\", "/")
    if src_tests.exists() and not (project_dir / "src" / "test-original").exists():
        original = project_dir / "src" / "test-original"
        ensure_dir(original.parent)
        shutil.move(str(src_tests), str(original))
        ensure_dir(src_tests)

    file_path = str(target_handle.get("file_path") or "").replace("\\", "/")
    ktester_source_path = file_path
    if ktester_source_path.startswith("src/java/"):
        ktester_source_path = "src/main/java/" + ktester_source_path[len("src/java/") :]
    class_name = str(target_handle.get("class_name") or "")
    package_name = _package_from_class(class_name)
    test_class_name = f"{class_name}_{case_id}_Test" if class_name else f"{case_id}_Test"
    test_path = f"src/test/java/{test_class_name.replace('.', '/')}.java"
    dataset_info = {
        project_name: {
            "project-name": project_name,
            "project-url": project_name,
            "focal-methods": [
                {
                    "id": case_id,
                    "package": package_name,
                    "class": class_name,
                    "test-class": test_class_name,
                    "method-name": _ktester_method_name(target_handle),
                    "source-path": ktester_source_path,
                    "test-path": test_path,
                    "focal-method": str(target_handle.get("method_source") or ""),
                    "class-code": _class_source(project_dir, file_path),
                }
            ],
        }
    }
    dataset_info_path = dataset_dir / "dataset_info.json"
    write_json(dataset_info_path, dataset_info)
    write_json(run_dir / "ktester_case_manifest.json", {
        "schema_version": "bugforge.ktester.case_manifest.v1",
        "instance_id": instance_id,
        "method_target_id": method_id,
        "project_name": project_name,
        "case_id": case_id,
        "target_handle": dict(target_handle or {}),
        "dataset_info_path": str(dataset_info_path),
        "project_dir": str(project_dir),
        "layout_links": layout_links,
        "libs_manifest": libs_manifest,
        "generated_at": now_iso(),
    })
    write_json(run_dir / "target_handle.json", dict(target_handle or {}))

    link_root = code_dir / ".bugforge_runs" / f"{instance_slug}__{method_slug}"
    relative_dataset_path = Path(".bugforge_runs") / f"{instance_slug}__{method_slug}" / "dataset" / "projects"
    relative_code_info_path = Path(".bugforge_runs") / f"{instance_slug}__{method_slug}" / "dataset" / "project_index"
    relative_evaluation_path = Path(".bugforge_runs") / f"{instance_slug}__{method_slug}" / "evaluation"
    preparation_log_path = (logs_dir / "preparation_project_index.log").resolve()
    generate_log_path = (logs_dir / "generate_unit_test.log").resolve()
    _reset_symlink(link_root, workspace_dir)

    settings_path = code_dir / "settings.py"
    _write_settings(
        settings_path=settings_path,
        dataset_path=relative_dataset_path,
        code_info_path=relative_code_info_path,
        evaluation_path=relative_evaluation_path,
        project_name=project_name,
        case_id=case_id,
        model=str(llm_config.get("model") or ktester_model),
        api_base_url=str(llm_config.get("base_url") or ""),
        api_key_env_var=str(llm_config.get("api_key_env_var") or "KTESTER_OPENAI_API_KEY"),
        temperature=float(ktester_temperature),
        max_workers=max(1, int(ktester_max_workers or 1)),
        fix_tries=max(0, int(ktester_repair_rounds or 0)),
    )
    write_json(run_dir / "ktester_settings_snapshot.json", {
        "path": str(settings_path),
        "text": settings_path.read_text(encoding="utf-8", errors="replace"),
        "source_code_dir": str(ktester_source_code_dir),
        "isolated_code_dir": str(code_dir),
        "redaction": "api_key is read from environment at runtime and is not stored in this snapshot",
    })

    patch_manifest = _patch_ktester_linux_assumptions(code_dir)
    patch_manifest.extend(_patch_ktester_llm_api(code_dir))
    env = os.environ.copy()
    env["BUGFORGE_KTESTER_USAGE_PATH"] = str(usage_path)
    # Enforce the same value even for upstream callers that bypass settings.py.
    env["BUGFORGE_KTESTER_REQUEST_OPTIONS"] = json.dumps({
        **llm_config["request_options"], "temperature": float(ktester_temperature),
    })
    env["BUGFORGE_KTESTER_RECORD_FULL_IO"] = "1" if llm_config["record_full_io"] else "0"
    env["BUGFORGE_KTESTER_FORMAT_LOG"] = str(usage_path.with_name("ktester_format_attempts.jsonl"))
    if ktester_pythonpath:
        env["PYTHONPATH"] = f"{ktester_pythonpath}:{env.get('PYTHONPATH', '')}".rstrip(":")
    if ktester_java_home:
        java_home = Path(ktester_java_home)
        env["JAVA_HOME"] = str(java_home)
        env["PATH"] = f"{java_home / 'bin'}:{env.get('PATH', '')}"
    env.setdefault("_JAVA_OPTIONS", "-Duser.language=en -Duser.country=US -Dfile.encoding=UTF-8")
    env.setdefault("JAVA_TOOL_OPTIONS", "-Duser.language=en -Duser.country=US -Dfile.encoding=UTF-8")
    if llm_config.get("api_key"):
        env[str(llm_config.get("api_key_env_var") or "KTESTER_OPENAI_API_KEY")] = str(llm_config.get("api_key") or "")
        env.setdefault("OPENAI_API_KEY", str(llm_config.get("api_key") or ""))
    if llm_config.get("base_url"):
        env.setdefault("OPENAI_BASE_URL", str(llm_config.get("base_url") or ""))

    commands: list[dict[str, Any]] = []
    index_alignment_report: dict[str, Any] = {"status": "not_run"}
    for name, args in [
        ("preparation_project_index", [ktester_python, "preparation.py", "-P", "-F", str(preparation_log_path)]),
        ("generate_unit_test", [ktester_python, "generate_unit_test.py", "-F", str(generate_log_path)]),
    ]:
        result = _run(
            args,
            cwd=code_dir,
            env=env,
            stdout_path=logs_dir / f"{name}.stdout.log",
            stderr_path=logs_dir / f"{name}.stderr.log",
            timeout_seconds=int(ktester_timeout_seconds or 0),
        )
        result["step"] = name
        result["env_whitelist"] = {
            "JAVA_HOME": env.get("JAVA_HOME", ""),
            "PYTHONPATH_set": bool(env.get("PYTHONPATH")),
            "http_proxy_set": bool(env.get("http_proxy") or env.get("HTTP_PROXY")),
            "https_proxy_set": bool(env.get("https_proxy") or env.get("HTTPS_PROXY")),
            "OPENAI_BASE_URL_set": bool(env.get("OPENAI_BASE_URL")),
            "KTESTER_OPENAI_API_KEY_set": bool(env.get(str(llm_config.get("api_key_env_var") or "KTESTER_OPENAI_API_KEY"))),
            "_JAVA_OPTIONS": env.get("_JAVA_OPTIONS", ""),
            "JAVA_TOOL_OPTIONS": env.get("JAVA_TOOL_OPTIONS", ""),
        }
        commands.append(result)
        if result["status"] != "passed":
            break
        if name == "preparation_project_index":
            index_alignment_report = _align_dataset_info_with_ktester_index(
                dataset_info_path=dataset_info_path,
                code_info_dir=code_info_dir,
                report_path=run_dir / "ktester_index_alignment.json",
                project_name=project_name,
                case_id=case_id,
                target_handle=dict(target_handle or {}),
            )

    raw_gen_dir = evaluation_dir / project_name / "test_classes"
    copied = _copy_generated_suite(raw_gen_dir, generated_suite_dir, libs_manifest=libs_manifest, target_handle=target_handle)
    generated_java_files_before_filter = _collect_generated_java_files(generated_suite_dir)
    fixed_green_filter_report: dict[str, Any] = {"status": "skipped_no_generated_suite"}
    if generated_java_files_before_filter:
        filter_report_dir = run_dir / "fixed_green_filter"
        try:
            fixed_green_filter_report = _apply_fixed_green_filter(
                generated_suite_dir=generated_suite_dir,
                fixed_workspace_dir=fixed_workspace,
                defects4j_root=Path(defects4j_root).expanduser().resolve(),
                report_dir=filter_report_dir,
                timeout_seconds=min(max(1, int(ktester_timeout_seconds or 120)), 300),
            )
        except Exception as exc:  # pragma: no cover - preserves batch flow on adapter bugs
            unfiltered_dir = filter_report_dir / "generated_suite_unfiltered"
            if unfiltered_dir.exists():
                if generated_suite_dir.exists():
                    shutil.rmtree(generated_suite_dir)
                shutil.copytree(unfiltered_dir, generated_suite_dir)
            fixed_green_filter_report = {
                "schema_version": "bugforge.ktester.fixed_green_filter.v1",
                "status": "exception_fallback_unfiltered",
                "error_type": type(exc).__name__,
                "error_message": str(exc),
                "generated_suite_dir": str(generated_suite_dir),
                "generated_suite_unfiltered_dir": str(unfiltered_dir) if unfiltered_dir.exists() else "",
                "generated_at": now_iso(),
            }
            ensure_dir(filter_report_dir)
            write_json(filter_report_dir / "ktester_fixed_green_filter.json", fixed_green_filter_report)
    generated_java_files = _collect_generated_java_files(generated_suite_dir)
    command_failures = [item for item in commands if item.get("status") != "passed"]
    status = "completed" if generated_java_files else "failed"
    final_status = "completed" if status == "completed" else "failed"
    if generated_java_files_before_filter and not generated_java_files:
        failure_class = "ktester_no_fixed_green_tests"
    elif not generated_java_files:
        failure_class = "ktester_no_generated_tests"
    elif command_failures:
        failure_class = "ktester_command_nonzero_after_suite_generated"
    else:
        failure_class = ""

    payload = {
        "schema_version": "bugforge.ktester_baseline.tester_result.v1",
        "method": "ktester",
        "instance_id": instance_id,
        "method_target_id": method_id,
        "target_handle": dict(target_handle or {}),
        "status": status,
        "final_status": final_status,
        "final_test_suite_path": "",
        "artifacts": {
            "generated_suite_dir": str(generated_suite_dir) if generated_java_files else "",
            "ktester_root": str(ktester_root),
            "ktester_source_code_dir": str(ktester_source_code_dir),
            "ktester_code_dir": str(code_dir),
            "ktester_workspace": str(workspace_dir),
            "ktester_settings": str(settings_path),
            "dataset_info": str(dataset_info_path),
            "ktester_index_alignment": str(run_dir / "ktester_index_alignment.json"),
            "ktester_fixed_green_filter": str(run_dir / "fixed_green_filter" / "ktester_fixed_green_filter.json"),
            "ktester_usage": str(usage_path),
            "logs_dir": str(logs_dir),
            "tester_result_path": str(tester_result_path),
        },
        "generation_summary": {
            "generated_java_files": generated_java_files,
            "generated_java_files_before_fixed_green_filter": generated_java_files_before_filter,
            "generated_java_files_after_fixed_green_filter": generated_java_files,
            "generated_test_count": len(generated_java_files),
            "raw_generated_suite_dir": str(raw_gen_dir),
            "copied_files": copied,
            "fixed_green_filter": _fixed_green_filter_payload_summary(fixed_green_filter_report),
        },
        "commands": commands,
        "command_failure_count": len(command_failures),
        "ktester_index_alignment": index_alignment_report,
        "generation_warnings": [
            {
                "type": "official_command_nonzero_after_suite_generated",
                "message": "KTester official command returned non-zero, but final Java tests were generated and staged for unified evaluation.",
                "failed_steps": [str(item.get("step") or "") for item in command_failures],
            }
        ] if generated_java_files and command_failures else [],
        "environment": {
            "ktester_python": ktester_python,
            "ktester_pythonpath": ktester_pythonpath,
            "ktester_model": str(llm_config.get("model") or ktester_model),
            "ktester_temperature": float(ktester_temperature),
            "ktester_java_home": ktester_java_home,
            "ktester_api_base_url_set": bool(llm_config.get("base_url")),
            "ktester_api_key_set": bool(llm_config.get("api_key")),
            "ktester_api_key_source": str(llm_config.get("api_key_source") or "unset"),
            "ktester_config_path": str(llm_config.get("config_path") or ""),
        },
        "patch_manifest": patch_manifest,
        "failure_class": failure_class,
        "error_type": "" if status == "completed" else failure_class,
        "error_message": "" if status == "completed" else f"KTester generation failed: {failure_class}",
        "generated_at": now_iso(),
    }
    if not keep_workspace and status == "completed":
        shutil.rmtree(workspace_dir, ignore_errors=True)
        shutil.rmtree(code_dir, ignore_errors=True)
        payload["artifacts"]["ktester_workspace_removed"] = True
        payload["artifacts"]["ktester_code_removed"] = True
    write_json(tester_result_path, payload)
    write_json(run_dir / "tester_result.json", payload)
    write_json(run_dir / "ktester_command_manifest.json", {
        "schema_version": "bugforge.ktester.command_manifest.v1",
        "commands": commands,
        "patch_manifest": patch_manifest,
        "generated_at": now_iso(),
    })
    if command_failures and not generated_java_files:
        step = command_failures[0]
        raise RuntimeError(f"KTester {step['step']} {step['status']}. See {logs_dir}")
    return payload, tester_result_path

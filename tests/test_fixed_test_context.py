"""Offline Defects4J test-context integration checks."""
import json
from types import SimpleNamespace

import pytest

from agent.injector.types import ContextItem
from agent.target_context.session_builder import shared_context_session_from_payload
from agent.tools import context_tools
from support import defects4j_context as ctx


def test_fixed_source_index_and_reranking(tmp_path, monkeypatch):
    framework = tmp_path / "framework"
    fixed = tmp_path / "fixed"
    root = fixed / "src/test/java/org"
    root.mkdir(parents=True)
    (framework / "trigger_tests").mkdir(parents=True)
    (framework / "trigger_tests/1").write_text(
        "--- org.SecretTest$Nested::testKnown[0]\njava.lang.AssertionError: hidden value\n"
        "--- org.InheritedTest::testInherited\n"
    )
    (framework / "relevant_tests").mkdir()
    (framework / "relevant_tests/1").write_text("org.ByMetadataOnly\n")

    def test_class(name, method, target="Example"):
        (root / (name + ".java")).write_text(
            f"""package org;
public class {name} {{
    public void {method}() {{
        {target}.look();
    }}
    public void helper() {{
        {target}.helper();
    }}
}}
""", encoding="utf-8")

    test_class("OrdinaryTest", "testOrdinary")
    test_class("SecretTest", "testOtherInSameFile")
    test_class("BaseTest", "testInherited")
    test_class("OtherNameTest", "testKnown")
    test_class("ByMetadataOnly", "testExtra", target="Unrelated")

    instance_id = "defects4j:Cli:1"
    record = dict(instance_id=instance_id, project_id="Cli", dataset_bug_id="1",
                  changed_files_test=["src/test/java/org/ByMetadataOnly.java"],
                  trigger_tests=["org.SecretTest::testKnown"], fixed_commit="fixed")
    monkeypatch.setattr(ctx, "load_normalized_instance_map", lambda: {instance_id: record})
    monkeypatch.setattr(ctx, "resolve_framework_project_dir", lambda record: framework)
    monkeypatch.setattr(ctx, "materialize_defects4j_fixed_checkout", lambda *a: fixed)
    monkeypatch.setattr(ctx, "build_source_recovery_handle", lambda *a: SimpleNamespace(mode="fixture"))
    monkeypatch.setattr(ctx, "try_read_repo_readme", lambda *a: None)
    monkeypatch.setattr(ctx, "build_prod_source_artifacts", lambda *a, **kw: ([], {}, {}))
    monkeypatch.setattr(ctx, "augment_prod_sources_with_cross_class", lambda *a, **kw: ({}, [], []))

    output = tmp_path / "run"
    instance = ctx.build_instance_record(record, output_root=output)
    instance["target_files"] = ["src/main/java/org/Example.java"]
    index = ctx.build_repo_context_index(instance, output_root=output)
    runtime = ctx.load_runtime_repo_context_index(instance_id, output)
    for payload in (instance, index, runtime):
        text = json.dumps(payload)
        for forbidden in ("SecretTest", "testKnown", "BaseTest", "InheritedTest",
                          "testInherited", "hidden value", "ByMetadataOnly", "trigger_tests"):
            assert forbidden not in text
    assert [unit["role"] for unit in runtime["context_units"]] == ["relevant_test"]
    ordinary = runtime["context_units"][0]
    assert "testOrdinary" in ordinary["snippet_text"]
    assert "helper" not in ordinary["snippet_text"]
    assert ordinary["source"] == "fixed_test_source"
    runtime["context_units"].append(dict(ordinary, role="trigger_test", class_name="SecretTest",
                                         snippet_text="hidden value", symbol_id="legacy"))
    runtime["relations"].append(dict(type="TESTED_BY", from_id="target", to_id="legacy"))
    monkeypatch.setattr(context_tools, "get_method_target", lambda *a, **kw: {"symbol_id": "target"})
    monkeypatch.setattr(context_tools, "load_runtime_view",
                        lambda *a, **kw: {"runtime_repo_context_index": runtime})
    ranked = context_tools.get_related_tests(instance_id, "method", class_names=["SecretTest"])
    assert [item["class_name"] for item in ranked["tests"]] == ["org.OrdinaryTest"]


@pytest.mark.parametrize("contents", ["", "no header", "---missing delimiter", "--- ::bad"])
def test_unusable_exclusions_give_no_test_context(tmp_path, contents):
    (tmp_path / "trigger_tests").mkdir()
    (tmp_path / "trigger_tests/1").write_text(contents)
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests/ExampleTest.java").write_text("class ExampleTest { Example target; }")
    exclusions = ctx.load_trigger_selectors(tmp_path, "1")
    assert not list(ctx.fixed_test_sources(tmp_path, "tests", ["Example.java"], exclusions))


def test_direct_links_depend_on_references_in_the_test():
    index = {"relations": [], "context_units": [
        dict(role="target_method", symbol_id="target", method_signature="void look()"),
        dict(role="relevant_test", symbol_id="direct", snippet_text="Example.look();"),
        dict(role="relevant_test", symbol_id="other", snippet_text="Example.other(); // look()"),
    ]}
    ctx.link_tests_to_targets(index)
    assert index["relations"] == [
        dict(type="TESTS", from_id="direct", to_id="target"),
        dict(type="TESTED_BY", from_id="target", to_id="direct"),
    ]


def test_old_test_context_cannot_be_restored(tmp_path):
    for path_for, load in [(ctx.runtime_working_memory_path, ctx.load_runtime_working_memory),
                           (ctx.working_memory_path, ctx.load_working_memory)]:
        path = path_for(tmp_path, "example")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"items": [{"role": "relevant_test", "snippet_text": "stale"}]}))
        assert not load("example", tmp_path)["items"]
    with pytest.raises(ValueError, match="Incompatible shared context"):
        shared_context_session_from_payload({"schema_version": "bugforge.target_context.shared_session.v4"})
    with pytest.raises(ValueError, match="Legacy trigger-test"):
        ContextItem.from_runtime_unit({"role": "trigger_test"}, source_tool="old", retrieval_round=0)

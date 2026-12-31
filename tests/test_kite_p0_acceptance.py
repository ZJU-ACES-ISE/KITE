from types import SimpleNamespace

import pytest
from agent.tester.baseline_runner import _verify_baseline_target
from agent.tester.variant_runner import _recover_history_regression
from support.java_suite_union import merge_test_suites, SuiteUnionRejected

BASE = 'package p; public class T extends junit.framework.TestCase { public void testOne() { assertTrue(true); } }'
NEW = BASE.replace('testOne', 'testTwo')

def test_defects4j_preserves_baseline_acceptance():
    record = {"accepted_fixed_green": True}
    case = SimpleNamespace(target_handle=SimpleNamespace(instance_id="defects4j:Cli:2"))
    assert _verify_baseline_target(tester_case=case, record=record, prompt_mode="kite_default",
                                   config_path=None) is record
    assert record == {"accepted_fixed_green": True}


def test_union_preserves_existing_and_renames_changed_test():
    candidate=BASE.replace('assertTrue(true)', 'assertEquals("}", "}")')
    source,info=merge_test_suites(BASE,candidate)
    assert 'void testOne()' in source and 'void testOne_appended_' in source
    assert info['appended_tests']==1
    assert source.count('public void')==2


def test_union_new_helper_import_and_same_name_fixture():
    base=BASE.replace('public void testOne()', 'protected void setUp() {} public void testOne()')
    new=NEW.replace('package p;', 'package p; import java.util.List;').replace('assertTrue(true);','assertTrue(helper());').replace(' } }',' } private boolean helper() { return true; } }')
    merged,info=merge_test_suites(base,new)
    assert 'import java.util.List;' in merged and 'helper()' in merged and 'setUp()' in merged
    assert info['appended_tests']==1

@pytest.mark.parametrize('base,new',[(BASE.replace('public void testOne()', 'private int value=1; public void testOne()'),
    NEW.replace('public void testTwo()', 'private int value=2; public void testTwo()')),
    (BASE,NEW.replace('public void testTwo()', 'protected void setUp() {} public void testTwo()')),
    (BASE,NEW.replace('package p;', 'package q;'))])
def test_conflicts_rejected(base,new):
    with pytest.raises(SuiteUnionRejected): merge_test_suites(base,new)


def test_defects4j_does_not_append_failed_variants(tmp_path):
    assert _recover_history_regression(
        tester_case=SimpleNamespace(target_handle=SimpleNamespace(instance_id="defects4j:Cli:2")),
        baseline_source=BASE, candidate_source=NEW, executed=None, acceptance_gate=None,
        fixed_seed="fixed", injected_seed="injected", relative_test_path="p/T.java",
        class_selector="p.T", effective_variant_dir=tmp_path, round_id="r1", config_path=None,
        variant_workspace_root=None,
    ) is None

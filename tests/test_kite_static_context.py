import unittest
from unittest.mock import patch
from pathlib import Path
from types import SimpleNamespace
from support import kite_static_context as ctx
from agent.injector.types import TargetHandle

SOURCE='''package demo;
import java.util.List;
public class A {
  private int n = 1;
  private String text = "semi;{brace}";
  public A() { n = 3; }
  public int f() { return g(); }
  private int g() { return n; }
}
class Other { public int no() { return 999; } }
'''
def target():
 return TargetHandle.from_payload(dict(instance_id='defects4j:Cli:19',method_target_id='mtu:x',
  file_path='src/A.java',class_name='demo.A',method_signature='public int f()',
  method_source='public int f() { return g(); }',start_line=7,end_line=7))
class StaticContextTests(unittest.TestCase):
 def test_metadata_is_class_local(self):
  text=ctx.class_metadata(SOURCE,target())
  self.assertIn('package demo;',text);self.assertIn('import java.util.List;',text)
  self.assertIn('public class A',text);self.assertIn('private int n = 1;',text)
  self.assertIn('"semi;{brace}"',text);self.assertNotIn('return',text)
  self.assertNotIn('Other',text);self.assertNotIn('n = 3',text)
 def test_session_has_no_tests_and_both_consumers_reuse(self):
  from agent.target_context.cross_class import _read_fixed_file_from_record
  unit=dict(context_id='g',role='sibling_method',file_path='src/A.java',class_name='demo.A',
   method_signature='private int g()',snippet_text='private int g() { return n; }',
   start_line=8,end_line=8,file_kind='prod_source')
  with patch.object(ctx,'build_target_context_base',return_value=SimpleNamespace()),\
       patch.object(ctx,'load_instance_record',return_value={}),\
       patch('agent.target_context.cross_class._read_fixed_file_from_record',return_value=SOURCE),\
       patch.object(ctx,'expand_same_class',return_value={'sibling_methods':[unit]}) as same,\
       patch('agent.tools.context_tools.get_related_tests',side_effect=AssertionError('test recall')):
   session=ctx.build_kite_class_local_context_session(target_handle=target(),experiment_root=Path('/tmp'),same_class_limit=2,related_test_limit=4)
  self.assertEqual(session.options['related_test_limit'],0)
  self.assertEqual(session.planner_trace,[])
  self.assertEqual(len(session.context_items),2)
  self.assertIn('g',same.call_args.kwargs['method_names'])
  from agent.tester.case_builder import _extract_context_items
  self.assertEqual(_extract_context_items(session,{'relevant_test','trigger_test'}),[])
  self.assertEqual(_extract_context_items(session,{'cross_class','graph_neighbor','graph_subgoal'}),[])
  from agent.tester.baseline_agent import _build_budgeted_context_bundle
  case=SimpleNamespace(cross_class_context=[],related_tests=[],
    sibling_methods=_extract_context_items(session,{'sibling_method'}))
  bundle=_build_budgeted_context_bundle(case,max_chars=24000)
  self.assertEqual(bundle['content']['related_tests'],[])
  self.assertEqual(bundle['content']['cross_class_code'],[])
  self.assertTrue(bundle['content']['same_class_code'])
  from agent.injector.skill_context_hydrator import hydrate_skill_context
  agg=SimpleNamespace(skill_id='s',primary_unit_id='p')
  snapshot=hydrate_skill_context(target(),agg,shared_context_session=session)
  self.assertEqual(len(snapshot.context_items),2)
if __name__=='__main__':unittest.main()

import unittest

from support.frozen_method_target import callable_identity, java_callables, resolve_frozen_method


class FrozenMethodTests(unittest.TestCase):
    def test_exact_overload_with_annotations_generics_and_braces_in_string(self):
        source = '''package p;
class A {
  public Object create(String text, Object type) { return null; }
  @SuppressWarnings("unchecked")
  public static <T> T create(final String text, final Class<T> type) {
    String brace = "}";
    return null;
  }
}'''
        frozen = {'file_path': 'p/A.java', 'class_name': 'p.A',
                  'method_signature': 'public static <T> T create(String x, Class<T> y)'}
        match = resolve_frozen_method(source, frozen)
        self.assertEqual((match['start_line'], match['end_line']), (4, 8))
        self.assertIn('return null;', match['method_source'])
        self.assertEqual(callable_identity(match['method_signature'])[2], ('String', 'Class'))

    def test_nested_class_retains_runtime_and_full_declaring_names(self):
        methods = java_callables('package p; class Outer { static class Inner { public int m() { return 1; } } }', 'Outer.java')
        self.assertEqual(methods[0]['class_name'], 'p.Inner')
        self.assertEqual(methods[0]['declaring_class_name'], 'p.Outer.Inner')
        self.assertTrue(methods[0]['method_source'].startswith('public int m()'))

    def test_missing_method_never_selects_another_method(self):
        with self.assertRaisesRegex(RuntimeError, 'frozen_method_source_match_count:0'):
            resolve_frozen_method('class A { public boolean equals(Object o) { return true; } }',
                                  {'class_name': 'A', 'file_path': 'A.java', 'method_signature': 'public int hashCode()'})

    def test_class_declaration_is_rejected(self):
        with self.assertRaisesRegex(RuntimeError, 'invalid_frozen_method_declaration'):
            callable_identity('public class A')

    def test_unqualified_nested_class_ambiguity_is_rejected(self):
        source = 'class A { class Inner { int m() {return 1;} } } class B { class Inner { int m() {return 2;} } }'
        with self.assertRaisesRegex(RuntimeError, 'frozen_method_source_match_count:2'):
            resolve_frozen_method(source, {'class_name': 'Inner', 'file_path': 'A.java', 'method_signature': 'int m()'})

    def test_enum_constant_overrides_use_source_span_to_disambiguate(self):
        source = '''package p;
enum State {
  A { int read() { return 1; } },
  B { int read() { return 2; } };
  abstract int read();
}'''
        frozen = {'class_name': 'p.State', 'file_path': 'State.java',
                  'method_signature': 'int read()', 'start_line': 4, 'end_line': 4}
        match = resolve_frozen_method(source, frozen)
        self.assertEqual(match['declaring_class_name'], 'p.State.B')
        self.assertIn('return 2;', match['method_source'])


if __name__ == '__main__':
    unittest.main()

"""Conservative AST/token based union that keeps all accepted Java test members."""
import hashlib
import javalang
from javalang.tokenizer import Separator


class SuiteUnionRejected(ValueError):
    pass


def _parts(source):
    tree = javalang.parse.parse(source)
    if len(tree.types) != 1 or not isinstance(tree.types[0], javalang.tree.ClassDeclaration):
        raise SuiteUnionRejected('one_top_level_test_class_required')
    node = tree.types[0]
    tokens = list(javalang.tokenizer.tokenize(source))
    offsets = [0]
    for line in source.splitlines(keepends=True):
        offsets.append(offsets[-1] + len(line))
    def offset(token):
        return offsets[token.position.line - 1] + token.position.column - 1
    cls = next(i for i, token in enumerate(tokens) if token.value == 'class')
    start = next(i for i in range(cls + 2, len(tokens)) if tokens[i].value == '{')
    depth = 1; spans = []; member_start = start + 1
    for index in range(start + 1, len(tokens)):
        token = tokens[index]
        if not isinstance(token, Separator):
            continue
        if token.value == '{': depth += 1
        if token.value == '}': depth -= 1
        if depth == 0:
            closing = offset(token); break
        if depth == 1 and token.value in (';', '}'):
            if member_start <= index:
                spans.append((offset(tokens[member_start]), offset(token) + len(token.value)))
            member_start = index + 1
    else:
        raise SuiteUnionRejected('unclosed_class')
    if len(spans) != len(node.body):
        raise SuiteUnionRejected('unsupported_member_layout')
    return tree, node, [(m, source[a:b]) for m, (a,b) in zip(node.body, spans)], closing, tokens, offset


def _fingerprint(source):
    return tuple(token.value for token in javalang.tokenizer.tokenize(source))


def _key(member):
    if isinstance(member, javalang.tree.MethodDeclaration):
        return ('method', member.name, tuple(str(p.type) + str(p.varargs) for p in member.parameters))
    if isinstance(member, javalang.tree.FieldDeclaration):
        return ('field', tuple(d.name for d in member.declarators))
    if isinstance(member, javalang.tree.ClassDeclaration):
        return ('class', member.name)
    if isinstance(member, javalang.tree.ConstructorDeclaration):
        return ('constructor', member.name)
    raise SuiteUnionRejected('unsupported_member_type')


def _is_test(member):
    return isinstance(member, javalang.tree.MethodDeclaration) and (
        any(a.name.split('.')[-1] == 'Test' for a in member.annotations)
        or (member.name.startswith('test') and not member.parameters and 'public' in member.modifiers
            and member.return_type is None))


def _lifecycle(member):
    return (isinstance(member, javalang.tree.MethodDeclaration) and (
        member.name in ('setUp', 'tearDown', 'suite') or
        any(a.name.split('.')[-1] in ('Before', 'After', 'BeforeClass', 'AfterClass') for a in member.annotations)))


def merge_test_suites(accepted_source, candidate_source):
    """Append new tests/helpers; rename changed test names, reject unsafe conflicts."""
    bt, bc, base, closing, tokens, offset = _parts(accepted_source)
    ct, cc, candidate, _, _, _ = _parts(candidate_source)
    if (bt.package.name if bt.package else '') != (ct.package.name if ct.package else '') or bc.name != cc.name:
        raise SuiteUnionRejected('test_class_or_package_mismatch')
    def resolved_type(tree, value):
        if value is None: return ''
        parts = []; current = value
        while current is not None:
            parts.append(current.name); current = current.sub_type
        name = '.'.join(parts)
        for item in tree.imports:
            if not item.wildcard and item.path.split('.')[-1] == name: return item.path
        return name
    if (resolved_type(bt, bc.extends) != resolved_type(ct, cc.extends)
            or str(bc.implements) != str(cc.implements) or str(bc.annotations) != str(cc.annotations)
            or bc.type_parameters != cc.type_parameters):
        raise SuiteUnionRejected('class_contract_changed')
    old = {_key(m): (m, text) for m,text in base}
    occupied = {getattr(m, 'name', '') for m,_ in base + candidate}
    old_fields = {d.name for m,_ in base if isinstance(m, javalang.tree.FieldDeclaration) for d in m.declarators}
    additions = []; renamed = []; tests = 0
    for member, text in candidate:
        key = _key(member)
        prior = old.get(key)
        if prior and _fingerprint(prior[1]) == _fingerprint(text): continue
        if _is_test(member):
            tests += 1
            if prior:
                name = member.name + '_appended_' + hashlib.sha256(text.encode()).hexdigest()[:10]
                if name in occupied: raise SuiteUnionRejected('renamed_test_collision')
                mt = list(javalang.tokenizer.tokenize(text))
                ident = next(t for i,t in enumerate(mt[:-1]) if t.value == member.name and mt[i+1].value == '(')
                lines = text.splitlines(keepends=True)
                pos = sum(map(len, lines[:ident.position.line-1])) + ident.position.column-1
                text = text[:pos] + name + text[pos + len(member.name):]
                renamed.append({'old': member.name, 'new': name}); occupied.add(name)
        elif prior or _lifecycle(member) or isinstance(member, javalang.tree.ConstructorDeclaration):
            raise SuiteUnionRejected('conflicting_helper_or_fixture:' + str(key))
        elif isinstance(member, javalang.tree.FieldDeclaration) and old_fields.intersection(d.name for d in member.declarators):
            raise SuiteUnionRejected('conflicting_field')
        additions.append(text)
    if tests == 0: raise SuiteUnionRejected('no_new_test')
    def import_key(item): return (item.static, item.path, item.wildcard)
    old_imports = {import_key(i) for i in bt.imports}
    imported = {(i.static, i.path.split('.')[-1]): i.path for i in bt.imports if not i.wildcard}
    imports = []
    for item in ct.imports:
        if import_key(item) in old_imports: continue
        if item.wildcard:
            raise SuiteUnionRejected('new_wildcard_import')
        if imported.get((item.static, item.path.split('.')[-1]), item.path) != item.path:
            raise SuiteUnionRejected('conflicting_import')
        imports.append('import ' + ('static ' if item.static else '') + item.path + ';')
    merged = accepted_source[:closing] + '\n\n' + '\n\n'.join(additions) + '\n' + accepted_source[closing:]
    if imports:
        # Insert after the package/import declarations using token positions.
        boundary = 0
        for i,t in enumerate(tokens):
            if t.value in ('package', 'import'):
                end = next(x for x in tokens[i+1:] if isinstance(x, Separator) and x.value == ';')
                boundary = offset(end) + 1
            if t.value == 'class': break
        merged = merged[:boundary] + '\n' + '\n'.join(imports) + '\n' + merged[boundary:]
    javalang.parse.parse(merged)
    return merged, {'appended_tests': tests, 'appended_members': len(additions), 'renamed_tests': renamed}

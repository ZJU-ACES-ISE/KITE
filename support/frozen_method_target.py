"""Resolve an explicit callable against the actual fixed Java source."""
from __future__ import annotations

from typing import Any

import javalang


def callable_identity(signature: str) -> tuple[str, str, tuple[str, ...]]:
    try:
        tree = javalang.parse.parse('class __FrozenTarget { ' + signature + ' {} }')
        node = tree.types[0].body[0]
        if not isinstance(node, (javalang.tree.MethodDeclaration, javalang.tree.ConstructorDeclaration)):
            raise ValueError('not a callable')
        types = []
        for parameter in node.parameters:
            current = parameter.type
            names = []
            while current is not None:
                names.append(current.name)
                current = getattr(current, 'sub_type', None)
            dimensions = len(parameter.type.dimensions or []) + int(bool(parameter.varargs))
            types.append('.'.join(names) + '[]' * dimensions)
        kind = 'constructor' if isinstance(node, javalang.tree.ConstructorDeclaration) else 'method'
        return kind, node.name, tuple(types)
    except Exception as exc:
        raise RuntimeError(f'invalid_frozen_method_declaration:{signature}') from exc


def java_callables(source: str, file_path: str) -> list[dict[str, Any]]:
    tree = javalang.parse.parse(source)
    tokens = list(javalang.tokenizer.tokenize(source))
    token_index = {tuple(token.position): i for i, token in enumerate(tokens)}
    offsets = []
    offset = 0
    for line in source.splitlines(keepends=True):
        offsets.append(offset)
        offset += len(line)

    def char_offset(token):
        return offsets[token.position.line - 1] + token.position.column - 1

    package = tree.package.name + '.' if tree.package else ''
    declarations = (javalang.tree.ClassDeclaration, javalang.tree.InterfaceDeclaration,
                    javalang.tree.EnumDeclaration, javalang.tree.AnnotationDeclaration)
    result = []
    for ancestors, node in tree:
        if not isinstance(node, (javalang.tree.MethodDeclaration, javalang.tree.ConstructorDeclaration)) or node.body is None:
            continue
        classes = [a.name for a in ancestors if isinstance(a, declarations)]
        declaring_classes = [a.name for a in ancestors
                             if isinstance(a, (*declarations, javalang.tree.EnumConstantDeclaration))]
        if not classes or node.position is None:
            continue
        first = min([node.position] + [a.position for a in node.annotations if a.position])
        start = token_index[tuple(first)]
        modifiers = {'public', 'protected', 'private', 'static', 'abstract', 'final',
                     'synchronized', 'native', 'strictfp', 'default'}
        while start > 0 and tokens[start - 1].value in modifiers:
            start -= 1
        cursor = token_index[tuple(node.position)]
        parens = 0
        while cursor < len(tokens):
            value = tokens[cursor].value
            if value == '(':
                parens += 1
            elif value == ')':
                parens -= 1
            elif value == '{' and parens == 0:
                break
            cursor += 1
        body_start = cursor
        depth = 1
        cursor += 1
        while cursor < len(tokens) and depth:
            # String/character literal contents never count as Java braces.
            token = tokens[cursor]
            if isinstance(token, javalang.tokenizer.Separator):
                depth += int(token.value == '{') - int(token.value == '}')
            cursor += 1
        if depth:
            raise RuntimeError(f'unterminated_callable:{file_path}:{node.position}')
        last = tokens[cursor - 1]
        signature = ' '.join(token.value for token in tokens[start:body_start])
        identity = callable_identity(signature)
        result.append({
            'file_path': file_path.replace('\\', '/'),
            # The runtime context index uses package + innermost class name.
            'class_name': package + classes[-1],
            'declaring_class_name': package + '.'.join(declaring_classes),
            'method_signature': signature,
            'start_line': tokens[start].position.line,
            'end_line': last.position.line,
            'method_source': source[char_offset(tokens[start]):char_offset(last) + 1],
            'callable_identity': [identity[0], identity[1], list(identity[2])],
        })
    return result


def resolve_frozen_method(source: str, frozen: dict[str, Any]) -> dict[str, Any]:
    expected = callable_identity(str(frozen.get('method_signature') or ''))
    expected_class = str(frozen.get('class_name') or '')
    matches = [row for row in java_callables(source, str(frozen.get('file_path') or ''))
               if expected_class in (row['class_name'], row['declaring_class_name'])
               and callable_identity(row['method_signature']) == expected]
    declaring_class = frozen.get('declaring_class_name')
    if declaring_class:
        matches = [row for row in matches if row['declaring_class_name'] == declaring_class]
    if len(matches) > 1:
        start, end = int(frozen.get('start_line') or 0), int(frozen.get('end_line') or 0)
        overlaps = [row for row in matches if start > 0 and end >= start
                    and row['start_line'] <= end and row['end_line'] >= start]
        if len(overlaps) == 1:
            matches = overlaps
    if len(matches) != 1:
        raise RuntimeError(f'frozen_method_source_match_count:{len(matches)}:{expected_class}:{expected}')
    match = matches[0]
    return {**frozen, **match, 'class_name': expected_class}

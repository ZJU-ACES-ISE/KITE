"""Static class-local context for the explicit KITE no-agentic ablation."""
from __future__ import annotations
import hashlib
import re
from pathlib import Path
import javalang
from agent.injector.types import ContextItem, TargetHandle
from agent.target_context import build_target_context_base
from agent.target_context.types import SHARED_SESSION_SCHEMA, NavigationMemory, SharedContextSession
from agent.tools.context_tools import expand_same_class
from support.defects4j_context import load_instance_record

def class_metadata(source: str, target: TargetHandle) -> str:
    tree = javalang.parse.parse(source)
    declarations = (javalang.tree.ClassDeclaration, javalang.tree.InterfaceDeclaration,
                    javalang.tree.EnumDeclaration, javalang.tree.AnnotationDeclaration)
    package = tree.package.name if tree.package else ''
    candidates = []
    for ancestors, node in tree:
        if not isinstance(node, declarations):
            continue
        names = [a.name for a in ancestors if isinstance(a, declarations)] + [node.name]
        full = '.'.join(([package] if package else []) + names)
        if full == target.class_name or (package + '.' + node.name).strip('.') == target.class_name:
            candidates.append(node)
    if len(candidates) != 1:
        raise RuntimeError('kite_class_local_context_class_not_unique:' + target.class_name)
    node = candidates[0]
    tokens = list(javalang.tokenizer.tokenize(source))
    offsets = []
    offset = 0
    for line in source.splitlines(keepends=True):
        offsets.append(offset)
        offset += len(line)
    def char(token):
        return offsets[token.position.line - 1] + token.position.column - 1
    index = {tuple(t.position): i for i,t in enumerate(tokens)}
    start = index[tuple(node.position)]
    while start and tokens[start-1].value in {'public','protected','private','static','abstract','final','strictfp'}:
        start -= 1
    end = start
    while tokens[end].value != '{':
        end += 1
    header = source[char(tokens[start]):char(tokens[end])].strip()
    parts = []
    if package:
        parts.append('package ' + package + ';')
    parts.extend('import ' + ('static ' if imp.static else '') + imp.path +
                 ('.*' if imp.wildcard else '') + ';' for imp in tree.imports)
    parts.append(header + ' {')
    for field in getattr(node, 'fields', []):
        cursor = index[tuple(field.position)]
        begin = cursor
        while begin and tokens[begin-1].value in {'public','protected','private','static','final','transient','volatile'}:
            begin -= 1
        depth = 0
        while cursor < len(tokens):
            token = tokens[cursor]
            if isinstance(token, javalang.tokenizer.Separator):
                depth += int(token.value in {'(', '[', '{'}) - int(token.value in {')', ']', '}'})
                if token.value == ';' and depth == 0:
                    break
            cursor += 1
        if cursor == len(tokens):
            raise RuntimeError('kite_class_local_field_unterminated')
        parts.append('    ' + source[char(tokens[begin]):char(tokens[cursor])+1].strip())
    parts.append('}')
    return '\n'.join(parts)

def build_kite_class_local_context_session(*, target_handle: TargetHandle,
        experiment_root: Path, same_class_limit: int, related_test_limit: int = 0,
        config_path: str | None = None) -> SharedContextSession:
    # No test-retrieval or graph/planner call exists in this path.
    base = build_target_context_base(target_handle, output_root=experiment_root,
                                    config_path=config_path, allow_llm_normalization=False)
    record = load_instance_record(target_handle.instance_id, experiment_root)
    from agent.target_context.cross_class import _read_fixed_file_from_record
    source = _read_fixed_file_from_record(record, target_handle.file_path, experiment_root)
    if not source.strip():
        raise RuntimeError('kite_class_local_context_source_missing')
    shell = class_metadata(source, target_handle)
    cid = 'class_local:' + hashlib.sha256((target_handle.file_path + target_handle.class_name).encode()).hexdigest()[:16]
    items = [ContextItem(context_id=cid, role='sibling_method',
            file_path=target_handle.file_path, class_name=target_handle.class_name,
            method_signature='', start_line=0, end_line=0, snippet_text=shell,
            file_kind='prod_source', source='fixed', source_tool='static_class_metadata',
            metadata={'content_kind':'class_metadata','class_local_only':True})]
    called = list(dict.fromkeys(re.findall(r'\b([A-Za-z_$][\w$]*)\s*\(', target_handle.method_source)))
    payload = expand_same_class(target_handle.instance_id, target_handle.method_target_id,
               method_names=called, limit=max(int(same_class_limit),0)+1, output_root=experiment_root)
    for unit in payload.get('sibling_methods') or []:
        if not isinstance(unit, dict):
            continue
        if (unit.get('file_path') != target_handle.file_path or
            unit.get('class_name') != target_handle.class_name or
            unit.get('role') not in {'target_method','sibling_method'} or
            unit.get('file_kind') in {'test','test_source'}):
            raise RuntimeError('kite_class_local_context_nonlocal_unit')
        if (re.sub(r'\s+', '', str(unit.get('method_signature') or '')) ==
                re.sub(r'\s+', '', target_handle.method_signature)):
            continue
        if len(items)-1 >= max(int(same_class_limit),0):
            break
        item = ContextItem.from_runtime_unit(dict(unit,role='sibling_method'),
                                            source_tool='expand_same_class',retrieval_round=0)
        items.append(item)
    ids = [i.context_id for i in items]
    return SharedContextSession(
        schema_version=SHARED_SESSION_SCHEMA,
        target_handle=target_handle,target_context_base=base,context_items=items,
        retrieval_trace=[{'tool_name':'static_class_metadata','selected_units':1},
                         {'tool_name':'expand_same_class','requested_limit':max(int(same_class_limit),0),
                          'selected_units':len(items)-1,'method_names':called}],
        planner_trace=[], navigation_memory=NavigationMemory(
            schema_version='bugforge.target_context.navigation_memory.v1',
            target_handle=target_handle,notes=['class_local_only_no_related_tests']),
        retrieval_mode='direct_llm_light_context',
        options={'same_class_limit':max(int(same_class_limit),0),'related_test_limit':0,
                 'graph_limit':0,'planner_disabled':True,'class_local_only':True},
        summary={'lightweight_context':True,'class_local_only':True,'related_test_count':0,
                 'same_class_count':len(items)-1,'class_metadata_count':1,
                 'necessity_pruning':{'required_context_ids':ids,'supportive_context_ids':[],
                    'noise_context_ids':[],'focused_context_ids':ids}},
        notes=['fixed_only_class_local_context','kite_without_agentic_context'],
        stop_reason='kite_class_local_context_built')

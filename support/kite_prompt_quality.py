"""Pure, bounded prompt helpers; no retrieval, execution, or acceptance decisions."""
from __future__ import annotations

import hashlib
import re
from functools import lru_cache

import javalang


def source_sha256(source):
    return hashlib.sha256(str(source or "").encode("utf-8")).hexdigest()


def _short(value, limit=500):
    return str(value or "")[:limit]


def test_inventory(source, *, verified=False, limit=12):
    """Describe tests, never infer fixed-green status from their names or assertions."""
    source = str(source or "")
    tests = []
    try:
        tree = javalang.parse.parse(source)
        for _, node in tree.filter(javalang.tree.MethodDeclaration):
            annotated = any(a.name.split(".")[-1] == "Test" for a in node.annotations)
            junit3 = node.name.startswith("test") and "public" in node.modifiers and not node.parameters and node.return_type is None
            if not (annotated or junit3):
                continue
            assertions = []
            calls = []
            for _, call in node.filter(javalang.tree.MethodInvocation):
                name = (str(call.qualifier or "") + "." + call.member).strip(".")
                if call.member.startswith("assert") or call.member in {"verify", "fail", "expect"}:
                    assertions.append(name)
                else:
                    calls.append(name)
            tests.append({"name": node.name, "assertion_calls": list(dict.fromkeys(assertions))[:8],
                          "observable_calls": list(dict.fromkeys(calls))[:8]})
    except (javalang.parser.JavaSyntaxError, javalang.tokenizer.LexerError, TypeError, IndexError):
        # Diagnostics only: malformed candidates continue through the existing gates.
        return {"source_sha256": source_sha256(source), "verified_fixed_green": bool(verified),
                "parse_status": "unavailable", "tests": [], "test_count": None}
    return {"source_sha256": source_sha256(source), "verified_fixed_green": bool(verified),
            "parse_status": "parsed", "test_count": len(tests), "tests": tests[:limit],
            "omitted_test_count": max(0, len(tests) - limit)}


def behavior_contracts(source):
    source = str(source or "")
    hints = []
    if re.search(r"\b(?:this\.)?\w+\s*=\s*(?:true|false)\b", source) or re.search(r"\b(?:once|already|state|initializ|shutdown)\w*\b", source, re.I):
        hints.append("If a field records progress or a one-time action, consider repeated calls on the SAME receiver and assert side-effect counts/post-state from the fixed contract.")
    if re.search(r"\bnull\b|\.isEmpty\s*\(|\.length\b|\.size\s*\(", source):
        hints.append("Distinguish null, empty, singleton and populated inputs only where the fixed branch accepts them; assert the specified observable result.")
    if re.search(r"\bcatch\s*\(|\bfinally\s*\{|\bthrow\b", source):
        hints.append("Where feasible, test the fixed exception path and its post-state/resource effects; keep infrastructure failures separate from semantic assertions.")
    if re.search(r"\b(?:repair|decode|encode|normaliz|bound|range|index)\w*\b", source, re.I):
        hints.append("Consider boundary/interior inputs and transformation invariants grounded in the provided fixed helpers; do not invent constructor/API signatures.")
    return {"source_policy": "fixed_source_only", "hints": hints[:4],
            "instruction": "Select a small relevant subset in the EXISTING generation call. These are scenario suggestions, not additional acceptance gates. Preserve budget and explicit assertions."}


def prioritize_context(items, target_source, class_name):
    """Deduplicate equivalent retrieved members, then stably prioritize useful API facts."""
    referenced = set(re.findall(r"\b([A-Za-z_$][\w$]*)\s*\(", str(target_source or "")))
    simple_class = str(class_name or "").split(".")[-1]
    seen = set()
    unique = []
    for index, item in enumerate(items):
        source = str(getattr(item, "snippet_text", "") or "")
        try:
            fingerprint = tuple(t.value for t in javalang.tokenizer.tokenize(source))
        except (javalang.tokenizer.LexerError, TypeError):
            fingerprint = tuple(source.split())
        signature = re.sub(r"\s+", "", str(getattr(item, "method_signature", "") or ""))
        key = (str(getattr(item, "file_path", "")), str(getattr(item, "class_name", "")), signature, fingerprint)
        if key in seen:
            continue
        seen.add(key)
        name_match = re.search(r"([A-Za-z_$][\w$]*)\s*\(", str(getattr(item, "method_signature", "") or source))
        name = name_match.group(1) if name_match else ""
        constructor = name == simple_class or getattr(item, "role", "") == "focal_class_api"
        priority = 0 if constructor else (1 if name in referenced else 2)
        unique.append((priority, index, item))
    return [item for _, _, item in sorted(unique, key=lambda row: (row[0], row[1]))]


def focused_feedback(feedback):
    source = dict(feedback or {})
    result = {}
    for key in ["agent_issue", "agent_rationale", "no_candidate_kind", "discriminative_status",
                "unresolved_objective", "append_recovery"]:
        if source.get(key):
            result[key] = source[key] if isinstance(source[key], dict) else _short(source[key], 900)
    last = source.get("last_round") or {}
    result["last_discriminative_status"] = last.get("discriminative_status", "")
    for name, raw in [("current", source), ("fixed", source.get("fixed_feedback") or {}),
                      ("injected", source.get("injected_feedback") or {})]:
        if not isinstance(raw, dict):
            continue
        entry = {}
        for key in ["compile_status", "test_status", "compile_failure_categories", "forbidden_symbols",
                    "compile_error_summary", "failing_selectors", "failure_summary", "expected_actual_pairs"]:
            value = raw.get(key)
            if value:
                entry[key] = value[:4] if isinstance(value, list) else _short(value, 500)
        if entry:
            result[name] = entry
    gate = source.get("history_regression_gate") or {}
    if gate:
        result["history_regression"] = {k: gate.get(k) for k in
            ["status", "checked_history_count", "failed_history_count", "failed_history_plan_ids"]}
    result["repair_instruction"] = (
        "First repair fixed compile/setup failures using exact available APIs; then repair fixed semantic errors. "
        "If fixed and injected both pass, change trigger input/observation rather than weakening assertions. "
        "When correcting an expected value, retain the scenario and check its intended fixed contract."
    )
    return result


def _type_name(value):
    if value is None:
        return "void"
    name = str(getattr(value, "name", "") or "")
    sub = getattr(value, "sub_type", None)
    while sub is not None:
        name += "." + sub.name
        sub = sub.sub_type
    return name + "[]" * len(getattr(value, "dimensions", None) or [])


@lru_cache(maxsize=16)
def fixed_class_api(source, class_name, focus_source=''):
    """Only declarations of the target class and its enclosing classes in the focal file."""
    try:
        tree = javalang.parse.parse(source)
    except (javalang.parser.JavaSyntaxError, javalang.tokenizer.LexerError, TypeError, IndexError):
        return {"parse_status": "unavailable", "source_policy": "fixed_focal_file_only"}
    package = tree.package.name if tree.package else ""
    requested = str(class_name or "").replace("$", ".")
    classes = []
    for path, node in tree.filter(javalang.tree.ClassDeclaration):
        parents = [p.name for p in path if isinstance(p, javalang.tree.ClassDeclaration)]
        qualified = ".".join(([package] if package else []) + parents + [node.name])
        if not (requested == qualified or requested.startswith(qualified + ".")):
            continue
        fields = []
        constructors = []
        signatures = []
        for member in node.body:
            modifiers = " ".join(sorted(getattr(member, "modifiers", None) or []))
            if isinstance(member, javalang.tree.FieldDeclaration):
                fields.append((any(re.search(r"\b" + re.escape(d.name) + r"\b", focus_source) for d in member.declarators),
                    (modifiers + " " + _type_name(member.type) + " " + ", ".join(d.name for d in member.declarators)).strip()))
            if isinstance(member, (javalang.tree.ConstructorDeclaration, javalang.tree.MethodDeclaration)):
                params = ", ".join(_type_name(p.type) + ("..." if p.varargs else "") + " " + p.name for p in member.parameters)
                text = (modifiers + " " + ("" if isinstance(member, javalang.tree.ConstructorDeclaration) else _type_name(member.return_type) + " ") + member.name + "(" + params + ")").strip()
                if isinstance(member, javalang.tree.ConstructorDeclaration):
                    constructors.append(text)
                else:
                    signatures.append(text)
        classes.append({"class_name": qualified, "modifiers": sorted(node.modifiers),
                        "nonstatic_inner_class": bool(parents and "static" not in node.modifiers),
                        "constructor_signatures": constructors[:8], "fields": [v for _, v in sorted(fields, key=lambda pair: not pair[0])][:14],
                        "fields_omitted": max(0, len(fields) - 14),
                        "method_signatures": signatures[:18] if qualified == requested else [],
                        "construction_note": "A nonstatic inner instance requires an enclosing instance; private members require an access strategy supported by the existing test environment." if parents and "static" not in node.modifiers else ""})
    return {"parse_status": "parsed", "source_policy": "fixed_focal_file_only",
            "classes": classes, "note": "Declarations are context, not new dependencies. Use only the repository's existing framework and APIs."}

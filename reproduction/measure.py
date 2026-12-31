"""Normalize one completed native run, keeping denominators and target identity."""

import json
from run import BASELINE_METHODS
from .catalog import key, load

PHASES = {
    "target_context": "BCR",
    "synthetic_injection": "BRI",
    "semantic_injection_validation": "BRI",
    "baseline_test_generation": "BTG",
    "variant_strengthening": "ITE",
}
FIELDS = {
    "BC": ("branch_site_covered", "branch_site_total"),
    "LC": ("executable_line_covered", "executable_line_total"),
    "MS": ("mutants_killed", "mutants_generated"),
}
VALID = {"passed", "success", "measured", "measured_with_gate_warning"}


def metric_pairs(data):
    pairs = {}
    for metric, names in FIELDS.items():
        status = data.get("mutation_status" if metric == "MS" else "coverage_status") or data.get("status")
        n, d = [data.get("target_method_" + name) for name in names]
        if status in VALID and type(n) is int and type(d) is int and 0 <= n <= d and (d or metric != "MS"):
            pairs[metric] = [n, d]
    return pairs


def token_usage(root):
    tokens = dict.fromkeys(PHASES.values(), 0)
    with (root / "metrics/agent_calls.jsonl").open(encoding="utf8") as stream:
        for line in stream:
            if not line.strip():
                continue
            call = json.loads(line)
            tokens[PHASES[call["phase"]]] += call["total_tokens"]
    return tokens


def check_target(target, job, ev):
    from support.frozen_method_target import callable_identity
    frozen = job["frozen_target"]
    # A Defects4J checkout may assign a different runtime ID to the same Java callable.
    if (target["instance_id"] != job["instance_id"] or
            target["file_path"].replace("\\", "/") != frozen["file_path"] or
            target["class_name"] != frozen["class_name"] or
            callable_identity(target["method_signature"]) != callable_identity(frozen["method_signature"]) or
            ev["method_target_id"] not in (job["method_target_id"], target["method_target_id"])):
        raise ValueError("Runtime method does not match the frozen target")


def feedback(root, job, ev, variant):
    from support.pipeline import _build_executor_diagnostics, _build_process_diagnostics_payload

    phases = list(root.glob("*/injector/*/phase2/phase2_result.json"))
    phases.extend(root.glob("injector/*/phase2/phase2_result.json"))
    suites = list(root.glob("*/tester/*/single_suite/tester_run_result.json"))
    if not phases and not suites and ev.get("generation_failed"):
        return {"planned": 0, "accepted": [], "killed": []}
    if len(phases) != 1 or len(suites) != 1:
        raise ValueError(f"Expected one injection and one suite record in {root}")
    phase, suite = phases[0], suites[0]
    data = load(phase)
    target = data["target_handle"]
    check_target(target, job, ev)
    tester = load(suite)
    if key(tester["target_handle"]) != key(target):
        raise ValueError("Tester and injector targets disagree")
    if variant == "no-sbf":
        return {"planned": 0, "accepted": [], "killed": []}
    plans = {r["selected_plan_id"]: r["aggregate"]["skill_id"]
             for r in data["per_skill_results"] if r.get("selected_plan_id")}
    executor = _build_executor_diagnostics(phase)
    if executor["executor_missing_trace_count"] or len(plans) != executor["selected_plan_count"]:
        raise ValueError(f"Incomplete injection evidence in {phase}")
    diagnostics = _build_process_diagnostics_payload(
        tester_payload=tester, tester_result_path=suite, phase2_result_path=phase)
    accepted = [{"plan": pid, "mechanism": plans[pid]} for pid in executor["accepted_plan_ids"]]
    return {"planned": len(plans), "accepted": accepted,
            "killed": sorted(set(diagnostics["effective_killed_plan_ids"]))}


def measure(root, job, setting):
    manifest = load(root / "experiment_manifest.json")
    ev = manifest["evaluation_result"]
    if manifest["status"] != "completed" or ev.get("instance_id") != job["instance_id"]:
        raise ValueError(f"Missing or mismatched evaluation in {root}")
    success = bool(not ev.get("generation_failed") and
                   ev.get("fixed_compile_status") == ev.get("fixed_test_status") == "passed")
    # RBDR requires a compilable buggy project. Preserve API removal separately.
    detection = bool(success and ev.get("buggy_compile_status") == "passed" and
                     ev.get("buggy_test_status") == "failed" and ev.get("strict_real_bug_detected"))
    if not success and not ev.get("generation_failed"):
        raise ValueError("Unclassified generation or evaluation failure")
    summary = ev.get("target_metrics_summary", {})
    if summary.get("method_target_id") and summary["method_target_id"] != ev["method_target_id"]:
        raise ValueError("Metric target mismatch")
    row = {
        "instance_id": job["instance_id"], "method_target_id": job["method_target_id"],
        "runtime_target_id": ev["method_target_id"], "method": setting.technique,
        "dataset": setting.dataset, "backend": setting.backend, "variant": setting.variant,
        "budgets": list(setting.budgets), "generated": success, "detected": detection,
        "failure_class": ev.get("failure_class", ""), "detection_mode": ev.get("detection_mode", ""),
        "metrics": metric_pairs(summary) if success else {},
    }
    if setting.technique != "kite":
        if ev.get("method") != BASELINE_METHODS[setting.technique]:
            raise ValueError("Baseline method mismatch")
        stubs = list(root.glob("injector/*/phase2/phase2_result.json"))
        if len(stubs) != 1:
            raise ValueError(f"Expected one baseline target record in {root}")
        check_target(load(stubs[0])["target_handle"], job, ev)
        # Guided generation phases vary by baseline. Count every call, including retries.
        with (root / "metrics/agent_calls.jsonl").open(encoding="utf8") as stream:
            row["tokens"] = sum(json.loads(line)["total_tokens"] for line in stream if line.strip())
        if setting.technique == "evosuite" and row["tokens"]:
            raise ValueError("EvoSuite must not record model calls")
        return row
    stages = token_usage(root)
    return {
        **row, "tokens": sum(stages.values()), "stages": stages,
        "feedback": feedback(root, job, ev, setting.variant),
    }

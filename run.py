"""Command-line entry point for KITE."""

import argparse
import json
import os
from pathlib import Path
import sys

from knowledge_base.verify import verify

ROOT = Path(__file__).resolve().parent


def read_target(path):
    return validate_target(json.loads(path.read_text(encoding="utf-8")), path)


def validate_target(job, path="benchmark"):
    target = job["frozen_target"]
    for field in ("instance_id", "method_target_id"):
        if not job[field] or target[field] != job[field]:
            raise ValueError(f"Inconsistent {field} in {path}")
    if not job["project"] or not target["class_name"] or not target["method_signature"]:
        raise ValueError("Missing project, class or method")
    if not 0 < int(target["start_line"]) <= int(target["end_line"]):
        raise ValueError("Invalid method span")
    identity = job["instance_id"].split(":")
    if len(identity) != 3 or identity[:2] != ["defects4j", job["project"]] or not identity[2].isdigit():
        raise ValueError(f"Expected a Defects4J target with a matching project in {path}")
    if not target["method_source"].strip():
        raise ValueError(f"Missing method source in {path}")
    file = Path(target["file_path"].replace("\\", "/"))
    if not file.parts or file.anchor or ".." in file.parts:
        raise ValueError(f"Expected a project-relative path in {job['instance_id']}")
    return job


ABLATIONS = ("full", "no-ctx", "no-str", "no-sem", "no-sbf")


BASELINE_METHODS = {
    "direct_llm": "direct_llm", "chatunitest": "chatunitest_style",
    "coverup": "coverup_style", "mutgen": "mutgen_style",
    "ktester": "ktester", "evosuite": "evosuite",
}


def generation_args(job, config, output, *, variant="full", budgets=(4, 5, 5), metrics=False, technique="kite"):
    if variant not in ABLATIONS or min(budgets) < 1:
        raise ValueError("Invalid variant or budget")
    if technique != "kite" and (variant != "full" or tuple(budgets) != (4, 5, 5)):
        raise ValueError("Variants and budget overrides apply only to KITE")
    native = "kite" if technique == "kite" else BASELINE_METHODS[technique]
    root = os.getenv("BUGFORGE_DEFECTS4J_ROOT") or os.getenv("DEFECTS4J_ROOT")
    args = [
        "--mode", "benchmark", "--method", native, "--project", job["project"],
        "--instance-id", job["instance_id"], "--method-target-id", job["method_target_id"],
        "--frozen-target-handle-json", json.dumps(job["frozen_target"]),
        "--defects4j-root", str(Path(root or ROOT / "external/defects4j").expanduser().resolve()),
        "--output-root", str(output.resolve()),
    ]
    if technique != "evosuite":
        if config is None:
            raise ValueError("A model configuration is required")
        args.extend(["--config-path", str(config.resolve()), "--disallow-agent-fallback"])
    if technique == "kite":
        k, base, enhance = budgets
        mode = {"no-str": "semantic_only", "no-sem": "structural_only"}.get(variant, "dual")
        context = "direct_llm_light_context" if variant == "no-ctx" else "agent_iterative"
        args.extend([
            "--topN-units", "50", "--topM-skills", str(k), "--skill-retrieval-mode", mode,
            "--retrieval-mode", context, "--max-recall-rounds", "3", "--max-tools-per-round", "3",
            "--baseline-max-rounds", str(base), "--baseline-loop-mode", "episode_repair",
            "--variant-max-rounds", str(enhance), "--variant-loop-strategy", "per_plan",
        ])
        if variant == "no-sbf":
            args.append("--disable-injection-enhancement")
    elif technique == "evosuite":
        args.extend(["--evosuite-search-budget", "60", "--evosuite-seed", "1", "--evosuite-timeout-seconds", "180"])
    elif technique == "ktester":
        args.extend(["--ktester-repair-rounds", "5", "--ktester-timeout-seconds", "1800", "--ktester-max-workers", "1"])
    else:
        rounds = {"direct_llm": 1, "chatunitest": 8, "coverup": 5, "mutgen": 4}
        args.extend(["--baseline-max-rounds", str(rounds[technique]), "--variant-max-rounds", "0"])
        if technique == "mutgen":
            args.extend(["--mutation-max-rounds", "4", "--mutation-plateau-patience", "1",
                         "--mutation-topk-live", "5", "--mutation-reuse-mode", "reuse_mutants"])
    if not metrics:
        args.append("--skip-coverage-mutation-metrics")
    return args


def generate(args):
    from agent.common import load_agent_config, resolve_openai_api_key
    from agent.model_request_options import model_temperature
    from support import pipeline

    job = read_target(args.target)
    if not args.config.is_file():
        raise ValueError(f"Configuration not found at {args.config}")
    config = load_agent_config(str(args.config))
    if not config["openai"].get("model"):
        raise ValueError("Set openai.model in the configuration")
    argv = generation_args(job, args.config, args.output, variant=args.variant,
                           budgets=args.budgets, metrics=args.metrics)
    options = pipeline.parse_pipeline_args(argv)
    from support.defects4j_context import load_normalized_instance_map
    if options.instance_id not in load_normalized_instance_map():
        raise ValueError("Missing instance record. Set KITE_DEFECTS4J_RECORDS to a normalized JSONL file")
    stats = verify()
    if args.dry_run:
        print(json.dumps({
            "variant": args.variant, "coverage_and_mutation": args.metrics,
            "dry_run": True, "target": options.instance_id, "method": job["frozen_target"]["method_signature"],
            "model": config["openai"]["model"], "temperature": model_temperature(config["openai"]),
            "knowledge": stats,
            "retrieval": options.skill_retrieval_mode, "structural_exclusions": options.structural_exclude_projects,
            "top_n": options.topN_units, "top_k": options.topM_skills,
            "base_rounds": options.baseline_max_rounds, "rounds_per_plan": options.variant_max_rounds,
        }, indent=2))
        return 0
    if not (Path(options.defects4j_root) / "framework/bin/defects4j").is_file():
        raise ValueError("Set DEFECTS4J_ROOT to an initialized Defects4J checkout")
    if not resolve_openai_api_key(config["openai"])[0]:
        raise ValueError("Set the API key named by openai.api_key_env in the configuration")
    return pipeline.main(argv)


def main(argv=None):
    parser = argparse.ArgumentParser(description="KITE knowledge-guided unit test generation")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("check", help="Check the knowledge files, links and checksums")
    recall = commands.add_parser("recall", help="Preview structural matches for a Java method offline")
    recall.add_argument("source", type=Path)
    recall.add_argument("--method", required=True)
    recall.add_argument("--line", type=int, help="Start line to disambiguate overloaded methods")
    generation = commands.add_parser("generate", help="Generate tests for a frozen target")
    generation.add_argument("--target", type=Path, required=True)
    generation.add_argument("--config", type=Path, required=True)
    generation.add_argument("--output", type=Path, default=ROOT / "output")
    generation.add_argument("--variant", choices=ABLATIONS, default="full")
    generation.add_argument("--metrics", action="store_true", help="Measure coverage and mutation score")
    generation.add_argument("--budgets", type=int, nargs=3, default=(4, 5, 5), metavar=("K", "BASE", "ENHANCE"))
    generation.add_argument("--dry-run", action="store_true", help="Validate inputs without invoking a model or Java")
    args = parser.parse_args(argv)
    try:
        if args.command == "generate":
            return generate(args)
        if args.command == "check":
            result = verify()
        else:
            from agent.preview import preview

            result = preview(args.source, args.method, args.line)
        print(json.dumps(result, indent=2))
        return 0
    except (OSError, ValueError, KeyError, ImportError) as error:
        print(f"KITE error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())

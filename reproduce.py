"""Prepare data, plan KITE runs and summarize locally generated measurements."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from reproduction.catalog import ROOT, SIZES, MODELS, catalog
from run import ABLATIONS, BASELINE_METHODS


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("Expected a positive integer")
    return number


def target_filters(parser):
    parser.add_argument("--project")
    parser.add_argument("--instance", help="Exact instance_id")
    parser.add_argument("--method", help="Exact method_target_id")
    parser.add_argument("--limit", type=positive, help="First N matching methods per setting")
    parser.add_argument("--execute", action="store_true", help="Perform the planned operations")


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="action", required=True)
    commands.add_parser("check", help="Validate the frozen inputs without network or models")
    prepare = commands.add_parser("prepare", help="Preview or install an upstream dataset or metrics dependencies")
    prepare.add_argument("component", choices=[*SIZES, "metrics"])
    prepare.add_argument("--root", type=Path)
    prepare.add_argument("--execute", action="store_true", help="Install the requested dependency")
    batch = commands.add_parser("run", help="Preview or launch Defects4J evaluations")
    target_filters(batch)
    batch.add_argument("--technique", default="kite", choices=["kite", *BASELINE_METHODS, "baselines", "all"],
                       help="Choose a generator, all six baselines, or all seven techniques")
    batch.add_argument("--rq", required=True, choices=["rq1", "rq2", "rq3", "rq4", "grid", "rq5", "all"])
    batch.add_argument("--dataset", choices=SIZES)
    batch.add_argument("--backend", choices=MODELS)
    batch.add_argument("--variant", choices=ABLATIONS)
    batch.add_argument("--budgets", nargs=3, type=positive, metavar=("K", "BASE", "ENHANCE"))
    batch.add_argument("--workers", type=positive, default=1)
    for backend in MODELS:
        batch.add_argument("--config-" + backend, type=Path)
    report = commands.add_parser("report", help="Compute RQ tables and optional figures")
    for sub in (batch, report):
        sub.add_argument("--output", type=Path, default=ROOT / "output/reproduction")
    report.add_argument("--baselines", type=Path, help="Normalized external measurements in JSONL")
    report.add_argument("--report-dir", type=Path)
    report.add_argument("--plots", action="store_true", help="Write SVG plots alongside CSV tables")
    return cli


def run(args):
    jobs = catalog()
    if args.action == "check":
        from knowledge_base.verify import verify
        return {"knowledge": verify(), "benchmarks": {
            d: {"projects": len({j["project"] for j in rows}), "cases": len({j["instance_id"] for j in rows}),
                "methods": len(rows)} for d, rows in jobs.items()}}
    if args.action == "report":
        from reproduction.report import report
        return report(args, jobs)
    if args.action == "run":
        from reproduction.batch import run_batch
        return run_batch(args, jobs)
    from reproduction.prepare import prepare_d4j, prepare_tools
    if args.component == "metrics":
        if args.root:
            raise ValueError("Set M2_REPO to select the Maven repository")
        result = prepare_tools(args.execute)
    else:
        default = os.getenv("BUGFORGE_DEFECTS4J_ROOT") or os.getenv("DEFECTS4J_ROOT") or ROOT / "external/defects4j"
        result = prepare_d4j((args.root or Path(default)).expanduser().resolve(), args.execute)
    return {"execute": args.execute, **result}


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        print(json.dumps(run(args), indent=2))
        return 0
    except (OSError, ValueError, KeyError, RuntimeError, ImportError, subprocess.CalledProcessError) as exc:
        print(f"KITE reproduction error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())

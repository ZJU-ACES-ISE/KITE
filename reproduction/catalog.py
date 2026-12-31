"""Frozen evaluation inputs and paper settings. No run data is needed."""

from dataclasses import dataclass
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import re

from run import ABLATIONS, BASELINE_METHODS, validate_target

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "benchmarks"
SIZES = {"defects4j": (202, 241)}
MODELS = ("gpt54", "ds41")
DEFAULT = (4, 5, 5)
GRID = tuple(product((2, 4, 8), (1, 3, 5), (1, 3, 5)))
BASELINES = tuple(BASELINE_METHODS)


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_table(name):
    file = name + ".jsonl"
    meta = load(DATA / "manifest.json")[file]
    raw = (DATA / file).read_bytes()
    if sha256(raw).hexdigest() != meta["sha256"]:
        raise ValueError(f"Checksum mismatch in {file}")
    rows = [json.loads(line) for line in raw.splitlines()]
    if len(rows) != meta["rows"]:
        raise ValueError(f"Wrong record count in {file}")
    return rows


def key(job):
    return job["instance_id"], job["method_target_id"]


def catalog():
    records = read_table("defects4j_records")
    if len(records) != 202 or any(not re.fullmatch("[0-9a-f]{40}", r[field]) for r in records
                                  for field in ("buggy_commit", "fixed_commit")):
        raise ValueError("Missing Defects4J revisions")
    cases, methods = SIZES["defects4j"]
    entries = read_table("defects4j")
    ids = {r["instance_id"] for r in entries}
    if len(ids) != cases or len(entries) != methods or len({key(t) for t in entries}) != methods:
        raise ValueError("Inconsistent Defects4J target set")
    if ids != {r["instance_id"] for r in records}:
        raise ValueError("Unmatched Defects4J cases")
    for job in entries:
        validate_target(job)
        if not re.fullmatch(r"mtu:[0-9a-f]+", job["method_target_id"]):
            raise ValueError(f"Invalid method identity {key(job)}")
    return {"defects4j": entries}


@dataclass(frozen=True)
class Setting:
    dataset: str
    backend: str
    variant: str = "full"
    budgets: tuple = DEFAULT
    technique: str = "kite"

    @property
    def name(self):
        if self.technique != "kite":
            return f"{self.dataset}-{self.backend}-{self.technique}"
        return "-".join([self.dataset, self.backend, self.variant, *map(str, self.budgets)])

    @property
    def metrics(self):
        return self.budgets == DEFAULT


def settings(rq):
    # RQ3, the stage analysis and RQ5 reuse main runs. The center budget is also shared.
    main = [Setting(d, b) for d in SIZES for b in MODELS]
    ablations = [Setting("defects4j", "ds41", v) for v in ABLATIONS]
    grid = [Setting("defects4j", "ds41", budgets=point) for point in GRID]
    selected = {"rq1": main, "rq2": ablations, "rq3": main, "rq4": main + grid,
                "grid": grid, "rq5": main, "all": main + ablations + grid}
    return list(dict.fromkeys(selected[rq]))


def baseline_settings(technique="baselines"):
    return [Setting("defects4j", backend, technique=method)
            for method in BASELINES if technique in ("baselines", "all", method)
            for backend in (("independent",) if method == "evosuite" else MODELS)]


def subset(entries, args):
    matches = [r for r in entries if
               (not args.project or r["project"] == args.project)
               and (not args.instance or r["instance_id"] == args.instance)
               and (not args.method or r["method_target_id"] == args.method)]
    return matches[:args.limit]

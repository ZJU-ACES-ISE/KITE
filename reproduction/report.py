"""Compute the five RQs from newly measured rows, with explicit comparison scopes."""

from collections import Counter, defaultdict
import csv
import json
import math

from run import ABLATIONS
from .catalog import BASELINES, MODELS, ROOT, Setting, baseline_settings, key, load, settings
from .measure import FIELDS

STAGES = ("BCR", "BRI", "BTG", "ITE")
METHODS = ("kite", *BASELINES)


def number(n, d, scale=100):
    return round(scale * n / d, 4) if d else None


def check_row(row, valid, mechanisms):
    if row["dataset"] not in valid or row["backend"] not in MODELS or row["method"] not in METHODS or key(row) not in valid[row["dataset"]]:
        raise ValueError(f"Unexpected method, backend or target {key(row)}")
    for field in ("generated", "detected"):
        if type(row[field]) is not bool:
            raise ValueError(f"Expected boolean {field}")
    if row["detected"] and not row["generated"]:
        raise ValueError("A detection requires fixed-side success")
    if type(row["tokens"]) not in (float, int) or not math.isfinite(row["tokens"]) or row["tokens"] < 0:
        raise ValueError("Invalid token count")
    for metric, pair in row["metrics"].items():
        n, d = pair
        if metric not in FIELDS or type(n) is not int or type(d) is not int or not 0 <= n <= d:
            raise ValueError(f"Invalid {metric} counts")
        if not row["generated"] or (metric == "MS" and d == 0):
            raise ValueError("Invalid measurement scope")
    if row["method"] == "kite":
        stages = row["stages"]
        if (set(stages) != set(STAGES) or any(type(v) is not int or v < 0 for v in stages.values())
                or sum(stages.values()) != row["tokens"]):
            raise ValueError("Inconsistent stage counts")
        feedback = row["feedback"]
        accepted = {a["plan"] for a in feedback["accepted"]}
        killed = set(feedback["killed"])
        if (type(feedback["planned"]) is not int or feedback["planned"] < len(accepted)
                or len(accepted) != len(feedback["accepted"]) or not killed <= accepted
                or len(killed) != len(feedback["killed"])
                or any(a["mechanism"] not in mechanisms for a in feedback["accepted"])):
            raise ValueError("Inconsistent feedback evidence")


def collect(root, baselines, valid, mechanisms):
    groups = defaultdict(dict)
    by_setting = {s.name: s for s in settings("all") + baseline_settings()}

    def add(row, setting, label):
        check_row(row, valid, mechanisms)
        if key(row) in groups[setting, label]:
            raise ValueError(f"Duplicate row for {setting.name} {label} {key(row)}")
        groups[setting, label][key(row)] = row

    def add_baseline(row):
        if row["method"] not in BASELINES:
            raise ValueError("Only the six comparison methods can be imported")
        backends = MODELS if row["method"] == "evosuite" and row["backend"] == "independent" else [row["backend"]]
        for backend in backends:
            add({**row, "backend": backend}, Setting(row["dataset"], backend), row["method"])

    for path in sorted(root.glob("*/*/measurement.json")):
        row = load(path)
        s = by_setting.get(path.parent.parent.name)
        if (s is None or row["setting"] != s.name or
                Setting(row["dataset"], row["backend"], row["variant"], tuple(row["budgets"]), row["method"]) != s
                or row["fingerprint"] != load(path.parent.parent / "setting.json")["fingerprint"]):
            raise ValueError(f"Unmatched local run {path}")
        if s.technique == "kite":
            add(row, s, "kite")
        else:
            add_baseline(row)
    if baselines:
        with baselines.open(encoding="utf-8") as stream:
            for line in stream:
                if line.strip():
                    add_baseline(json.loads(line))
    if not groups:
        raise ValueError("No measurements found")
    return groups


def summary(rows, expected):
    cases = {r["instance_id"] for r in rows}
    detected = {r["instance_id"] for r in rows if r["detected"]}
    generated = {r["instance_id"] for r in rows if r["generated"]}
    return {"scope": "complete" if len(rows) == expected else "partial", "methods": len(rows),
            "expected_methods": expected, "cases": len(cases), "generated_cases": len(generated),
            "detected_cases": len(detected), "GS": number(len(generated), len(cases)),
            "RBDR": number(len(detected), len(cases)), "AvTok_K": number(sum(r["tokens"] for r in rows), len(rows), .001)}


def comparison(groups, labels, expected):
    # A metric is comparable only when every required technique has valid counts
    # for exactly the same successfully generated methods.
    shared = set.intersection(*[set(groups.get(label, {})) for label in labels])
    eligible = {k for k in shared if all(groups[label][k]["generated"] for label in labels)}
    scopes = {metric: {k for k in eligible if all(metric in groups[label][k]["metrics"] for label in labels)}
              for metric in FIELDS}
    output = []
    for label in labels:
        if not groups.get(label):
            continue
        rows = groups[label]
        row = {"method": label, **summary(list(rows.values()), expected),
               "shared_methods": len(shared), "common_success": len(eligible),
               "comparison_scope": "complete" if len(shared) == expected else "partial"}
        for metric in FIELDS:
            local = [entry["metrics"][metric] for entry in rows.values() if metric in entry["metrics"]]
            row[metric + "_standalone"] = number(sum(p[0] for p in local), sum(p[1] for p in local))
            row[metric + "_standalone_methods"] = len(local)
            scope = scopes[metric]
            pairs = [rows[k]["metrics"][metric] for k in scope]
            n, d = sum(p[0] for p in pairs), sum(p[1] for p in pairs)
            row.update({metric: number(n, d), metric + "_methods": len(scope),
                        metric + "_numerator": n, metric + "_denominator": d})
        output.append(row)
    return output


def feedback_stats(rows):
    data = [r["feedback"] for r in rows]
    plans = sum(r["planned"] for r in data)
    accepted = sum(len(r["accepted"]) for r in data)
    killed = sum(len(r["killed"]) for r in data)
    available = sum(bool(r["accepted"]) for r in data)
    return {"plans": plans, "accepted": accepted, "killed": killed, "with_feedback": available,
            "EMR": number(accepted, plans), "AvgIM": number(accepted, len(rows), 1),
            "SKR": number(killed, accepted), "FAR": number(available, len(rows))}


def overlap(groups, valid):
    # Intersect complete cases before the union across model backends.
    expected = defaultdict(set)
    for keys in valid.values():
        for k in keys:
            expected[k[0]].add(k)
    detections = []
    for case, targets in sorted(expected.items()):
        by_method = {m: [groups.get((Setting(case.split(":")[0], b), m), {}) for b in MODELS]
                     for m in METHODS}
        if not all(targets <= g.keys() for pair in by_method.values() for g in pair):
            continue
        hits = [m for m, pair in by_method.items() if any(g[k]["detected"] for g in pair for k in targets)]
        detections.append({"instance_id": case, "methods": "+".join(hits) or "none",
                           "kite_only": hits == ["kite"]})
    counts = Counter(r["methods"] for r in detections)
    totals = []
    for m in METHODS:
        totals.append({"method": m, "cases": len(detections), "expected_cases": len(expected),
                       "scope": "complete" if len(detections) == len(expected) else "partial",
                       "detected": sum(n for name, n in counts.items() if m in name.split("+")) if detections else None,
                       "unique": counts[m] if detections else None})
    return detections, totals


def tables(groups, valid, mechanisms):
    out = {name: [] for name in ("rq1", "rq2", "rq3", "rq3_mechanisms", "rq4_grid", "rq4_stages",
                                 "rq5_cases", "rq5_overlap")}
    pooled = []
    for s in settings("rq1"):
        selected = {m: groups.get((s, m), {}) for m in METHODS}
        for row in comparison(selected, METHODS, len(valid[s.dataset])):
            out["rq1"].append({"dataset": s.dataset, "backend": s.backend, **row})
        rows = list(selected["kite"].values())
        if rows:
            pooled.extend(rows)
    variants = {v: groups.get((Setting("defects4j", "ds41", v), "kite"), {}) for v in ABLATIONS}
    if any(variants[v] for v in ABLATIONS[1:]):
        out["rq2"] = comparison(variants, ABLATIONS, len(valid["defects4j"]))
    for s in settings("grid"):
        rows = list(groups.get((s, "kite"), {}).values())
        if rows:
            k, base, enhance = s.budgets
            out["rq4_grid"].append({"K": k, "base": base, "enhance": enhance,
                                     **summary(rows, len(valid["defects4j"]))})
    for s in [*settings("rq1"), None]:
        rows = list(groups.get((s, "kite"), {}).values()) if s else pooled
        if not rows:
            continue
        expected = len(valid[s.dataset]) if s else sum(map(len, valid.values())) * len(MODELS)
        common = {"setting": s.name if s else "overall", "methods": len(rows),
                  "expected_methods": expected, "scope": "complete" if len(rows) == expected else "partial"}
        out["rq3"].append({**common, **feedback_stats(rows)})
        tally = Counter(a["mechanism"] for r in rows for a in r["feedback"]["accepted"])
        for code, n in sorted(tally.items(), key=lambda t: (-t[1], t[0])):
            out["rq3_mechanisms"].append({"setting": common["setting"], "id": code,
                                         "mechanism": mechanisms[code], "accepted": n})
        cases = {(r["backend"], r["instance_id"]) for r in rows}
        hits = {(r["backend"], r["instance_id"]) for r in rows if r["detected"]}
        out["rq4_stages"].append({**common, "RBDR": number(len(hits), len(cases)),
                                  **{stage + "_K": number(sum(r["stages"][stage] for r in rows), len(rows), .001)
                                     for stage in STAGES},
                                  "AvTok_K": number(sum(r["tokens"] for r in rows), len(rows), .001)})
    out["rq5_cases"], out["rq5_overlap"] = overlap(groups, valid)
    out["rq5_intersections"] = [{"methods": name, "cases": n} for name, n in
                                Counter(r["methods"] for r in out["rq5_cases"]).most_common()]
    return out


def report(args, jobs):
    from knowledge_base.verify import verify
    verify()
    valid = {d: {key(j) for j in entries} for d, entries in jobs.items()}
    with (ROOT / "knowledge_base/mechanisms.jsonl").open(encoding="utf8") as stream:
        mechanisms = {r["skill_id"]: r["skill_name"] for r in map(json.loads, stream)}
    groups = collect(args.output.resolve(), args.baselines, valid, mechanisms)
    data = tables(groups, valid, mechanisms)
    destination = args.report_dir or args.output / "reports"
    destination.mkdir(parents=True, exist_ok=True)
    for name, rows in data.items():
        with (destination / (name + ".csv")).open("w", newline="", encoding="utf-8") as stream:
            if rows:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
    if args.plots:
        from .plots import render
        render(data, destination)
    return {"directory": str(destination), "rows": {k: len(v) for k, v in data.items()},
            "complete_settings": [s.name for s in settings("all")
                                  if len(groups.get((s, "kite"), {})) == len(valid[s.dataset])],
            "complete_baselines": [f"{s.dataset}-{s.backend}-{m}" for s in settings("rq1") for m in BASELINES
                                   if len(groups.get((s, m), {})) == len(valid[s.dataset])],
            "matched_cases_for_rq5": len(data["rq5_cases"])}

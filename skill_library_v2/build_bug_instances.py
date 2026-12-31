from __future__ import annotations

import argparse
import time
from collections import Counter
from typing import Any

from common import (
    empty_token_usage,
    load_config,
    load_holdout_projects,
    now_iso,
    ProgressBar,
    read_jsonl,
    rel_to_code,
    should_include_record,
    write_json,
    write_jsonl,
)
from schemas import make_bug_instance, make_review_event


def build_bug_instances(config_path: str | None = None) -> dict[str, Any]:
    started = time.perf_counter()
    config = load_config(config_path)
    paths = config["_output_paths"]
    records = read_jsonl(config["_input_records_path"])
    holdout_projects = load_holdout_projects(config)

    bug_instances: list[dict[str, Any]] = []
    review_events: list[dict[str, Any]] = []
    included_by_dataset: Counter[str] = Counter()
    included_by_project: Counter[str] = Counter()
    skipped_by_reason: Counter[str] = Counter()
    progress = ProgressBar("6.1 bug_instances", len(records))

    for index, record in enumerate(records, start=1):
        include, reason = should_include_record(record, config, holdout_projects)
        if not include:
            skipped_by_reason[reason or "unknown"] += 1
            review_events.append(make_review_event(record, reason or "unknown"))
            progress.update(current=index, detail=f"filtered={len(review_events)} included={len(bug_instances)}")
            continue

        bug_instance = make_bug_instance(record)
        bug_instances.append(bug_instance)
        included_by_dataset[str(bug_instance["dataset"])] += 1
        included_by_project[str(bug_instance["project_id"])] += 1
        progress.update(current=index, detail=f"included={len(bug_instances)}")

    progress.close(detail=f"done included={len(bug_instances)} filtered={len(review_events)}")

    bug_instances.sort(key=lambda item: (str(item.get("dataset")), str(item.get("project_id")), str(item.get("instance_id"))))
    review_events.sort(key=lambda item: (item["reason"], str(item.get("dataset")), str(item.get("project_id")), str(item.get("instance_id"))))

    write_jsonl(paths["bug_instances"], bug_instances)
    write_jsonl(paths["review"], review_events)

    manifest = {
        "generated_at": now_iso(),
        "stage": "6.1_bug_instances",
        "timing": {
            "elapsed_seconds": round(time.perf_counter() - started, 3),
        },
        "agent_usage": {
            "total": empty_token_usage(),
        },
        "config_path": rel_to_code(config["_config_path"]),
        "input_records_path": rel_to_code(config["_input_records_path"]),
        "holdout_manifest_path": rel_to_code(config["_holdout_manifest_path"]),
        "output_root": rel_to_code(config["_output_root"]),
        "outputs": {
            "bug_instances": rel_to_code(paths["bug_instances"]),
            "review": rel_to_code(paths["review"]),
        },
        "filters": {
            "include_holdout_projects": config["include_holdout_projects"],
            "allowed_status": list(config["allowed_status"]),
            "allowed_datasets": list(config["allowed_datasets"]),
            "excluded_projects": list(config["excluded_projects"]),
            "holdout_projects": sorted(holdout_projects),
        },
        "counts": {
            "input_records": len(records),
            "included_bug_instances": len(bug_instances),
            "review_event_count": len(review_events),
            "skipped_by_reason": dict(sorted(skipped_by_reason.items())),
        },
        "included_by_dataset": dict(sorted(included_by_dataset.items())),
        "top_included_projects": [
            {"project_id": project_id, "count": count}
            for project_id, count in included_by_project.most_common(20)
        ],
    }
    write_json(paths["manifest"], manifest)
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description="Build section 6.1 bug_instances from normalized records.")
    parser.add_argument("--config", dest="config_path", default=None)
    args = parser.parse_args()
    manifest = build_bug_instances(args.config_path)
    print(f"input_records={manifest['counts']['input_records']}")
    print(f"included_bug_instances={manifest['counts']['included_bug_instances']}")
    print(f"review_event_count={manifest['counts']['review_event_count']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

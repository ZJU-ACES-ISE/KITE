from __future__ import annotations

from pathlib import Path
from typing import Any

from support.run_metrics import ensure_dir, write_json
from support.method_level_evaluator import collect_method_level_metrics


def _write_debug_payloads(
    *,
    output_dir: Path,
    coverage_debug: dict[str, Any],
    mutation_debug: dict[str, Any],
    target_metrics_debug: dict[str, Any],
) -> None:
    write_json(output_dir / "coverage_debug.json", coverage_debug)
    write_json(output_dir / "mutation_debug.json", mutation_debug)
    write_json(output_dir / "target_metrics_debug.json", target_metrics_debug)


def collect_target_metrics(
    *,
    experiment_root: str | Path,
    method: str,
    instance_id: str,
    method_target_id: str,
    target_handle: dict[str, Any],
    fixed_workspace_dir: str | Path,
    defects4j_root: str | Path,
    final_test_suite_path: str | Path = "",
    generated_suite_dir: str | Path = "",
    config_path: str | None = None,
    top_k_live: int = 8,
    workspace_root: str | Path | None = None,
) -> tuple[dict[str, Any], Path]:
    output_dir = (
        Path(experiment_root)
        / "runs"
        / method
        / instance_id.replace(":", "_")
        / method_target_id.replace(":", "_")
        / "target_metrics"
    ).expanduser().resolve()
    ensure_dir(output_dir)

    payload, coverage_debug, mutation_debug, target_metrics_debug = collect_method_level_metrics(
        instance_id=instance_id,
        method=method,
        method_target_id=method_target_id,
        target_handle=target_handle,
        fixed_workspace_dir=fixed_workspace_dir,
        defects4j_root=defects4j_root,
        output_dir=output_dir,
        final_test_suite_path=final_test_suite_path,
        generated_suite_dir=generated_suite_dir,
        config_path=config_path,
        top_k_live=top_k_live,
        workspace_root=workspace_root,
    )
    path = output_dir / "target_metrics.json"
    write_json(path, payload)
    target_metrics_debug["artifacts"] = {
        "target_metrics": str(path),
        "coverage_debug": str(output_dir / "coverage_debug.json"),
        "mutation_debug": str(output_dir / "mutation_debug.json"),
    }
    _write_debug_payloads(
        output_dir=output_dir,
        coverage_debug=coverage_debug,
        mutation_debug=mutation_debug,
        target_metrics_debug=target_metrics_debug,
    )
    return payload, path

# Defects4J evaluation

Run [`reproduce.py`](../reproduce.py) from the repository root. Install the [core dependencies](usage.md#offline-preview) to validate the [targets](../benchmarks/README.md) and preview jobs.

```sh
python reproduce.py check
python reproduce.py run --rq rq1 --technique all --limit 1
```

`prepare` and `run` preview by default. Add `--execute` to install dependencies or start jobs.

KITE retrieves related tests from the fixed checkout. It skips files matching known Defects4J trigger tests and omits test context when the exclusion list is unavailable.

## Environment

Use an isolated Linux environment with Git, Maven, JDK 11, JDK 17 and the [Defects4J v3.0.1 prerequisites](https://github.com/rjust/defects4j/tree/v3.0.1), including Perl and `cpanm`. For model-backed runs, [configure the selected providers](usage.md#configure-models).

```sh
export JAVA_HOME=/absolute/path/to/jdk11
export BUGFORGE_JAVA_AST_JAVA_HOME=/absolute/path/to/jdk17
export TZ=America/Los_Angeles
export DEFECTS4J_ROOT="$PWD/external/defects4j"
export PATH="$JAVA_HOME/bin:$DEFECTS4J_ROOT/framework/bin:$PATH"
python reproduce.py prepare defects4j --execute
python reproduce.py prepare metrics --execute
```

`prepare defects4j` initializes Defects4J and verifies 202 revision pairs. To reuse an installation, set `DEFECTS4J_ROOT` before updating `PATH`. An existing `BUGFORGE_DEFECTS4J_ROOT` takes precedence.

`prepare metrics` fetches JaCoCo and JUnit through Maven. Defects4J supplies Major for mutation testing.

## Run an evaluation

Run one KITE target with the `ds41` configuration.

```sh
python reproduce.py run --rq rq1 --backend ds41 --config-ds41 configs/ds41.local.json --instance defects4j:Cli:2 --limit 1 --execute
```

Select one backend with `--backend ds41` or `--backend gpt54`. Supply `--config-ds41` and `--config-gpt54` when running both.

| `--rq` | Jobs |
| --- | --- |
| `rq1` | Main comparison on both backends |
| `rq2` | Full KITE and four ablations on `ds41` |
| `rq3` | Reuse main KITE jobs for injection and feedback metrics |
| `grid` | 27 budget combinations on `ds41` |
| `rq4` | Budget grid and main KITE jobs for token analysis |
| `rq5` | Reuse main comparison jobs for detection overlap |
| `all` | All unique settings for the selected techniques |

- `--technique` defaults to `kite`. For `rq1`, `rq5` or `all`, select [one baseline](baselines.md), `baselines` for all six, or `all` for all seven techniques.
- Select targets with `--project`, `--instance` or `--method`. `--limit` caps the methods per setting. `--workers` controls concurrency and defaults to one.
- For `rq2`, use `--variant` with `full`, `no-ctx` (class-local context), `no-str` (semantic retrieval only), `no-sem` (structural retrieval only) or `no-sbf` (skip injection and feedback).
- For `grid`, `--budgets` selects the mechanism count (2, 4 or 8), initial rounds (1, 3 or 5) and enhancement rounds (1, 3 or 5). Only the default budget `4 5 5` includes coverage and mutation measurements.

```sh
python reproduce.py run --rq rq2 --variant no-sem --limit 1
python reproduce.py run --rq grid --budgets 8 5 5 --limit 1
```

## Reports and resumption

Each completed task writes `measurement.json` under `--output` (default `output/reproduction`). Repeat the command to reuse compatible results. Use a new output directory after changing inputs or configuration.

```sh
python reproduce.py report --output output/reproduction --plots
```

Reports go to `reports/` under the output directory or to `--report-dir`. `--plots` adds SVG figures using Matplotlib and NumPy. The [baseline guide](baselines.md#import-format) describes external measurements.

| CSV files | Contents |
| --- | --- |
| `rq1`, `rq2` | Generation success, bug detection, average tokens, branch and line coverage, mutation score |
| `rq3`, `rq3_mechanisms` | Accepted injections, variants killed by tests and mechanism counts |
| `rq4_grid`, `rq4_stages` | Budget comparisons and token use by stage |
| `rq5_cases`, `rq5_overlap`, `rq5_intersections` | Shared and unique detections for cases with every target measured across all techniques and both backends |

A case counts once if any target qualifies. Detection requires a passing fixed suite and a confirmed test failure on the compiled buggy version. Coverage and mutation comparisons pool counts over common successful targets with measurements for that metric. `*_standalone` columns use each technique's available counts.

EMR is the percentage of selected plans accepted for feedback. After structural and compilation checks, only an explicit semantic `reject` vetoes a plan. Uncertain verdicts and unavailable reviews are logged separately and do not establish a behavioral difference. SKR is the percentage of accepted variants killed by tests. AvgIM is the mean number of accepted injections per method run. FAR is the percentage of runs with at least one accepted injection.

# Defects4J baselines

Follow the [environment setup](reproduction.md#environment). Choose a generator with `--technique`.

| Generator | Value | Defaults |
| --- | --- | --- |
| [Direct LLM](../agent/tester/baseline_agent.py) | `direct_llm` | One generation with lightweight context |
| [ChatUniTest](../agent/tester/chatunitest_context.py) | `chatunitest` | Static context and up to eight generation and repair rounds |
| [CoverUp](../agent/tester/coverup_loop.py) | `coverup` | Up to five coverage-guided rounds |
| [MutGen](../agent/tester/mutgen_pipeline.py) | `mutgen` | Four initial and four mutation-guided rounds, up to five live mutants |
| [KTester adapter](../support/ktester_baseline.py) | `ktester` | Five repair rounds, one worker, 1,800 seconds per command |
| [EvoSuite adapter](../support/java_build.py) | `evosuite` | Class-level generation, seed 1, 60-second search budget, 180-second timeout |

The first four generators use local implementations. KTester and EvoSuite use external installations.

Preview all six baselines, or run one target with a [configured model](usage.md#configure-models). Replace `direct_llm` with another model-backed generator as needed.

```sh
python reproduce.py run --rq rq1 --technique baselines --limit 1
python reproduce.py run --rq rq1 --technique direct_llm --backend ds41 --config-ds41 configs/ds41.local.json --limit 1 --execute
```

## KTester

Install [KTester](https://github.com/SYSUSELab/KTester/tree/fce83f1a4b9aa3f1d54598b62027bc17bb585383) with Python 3.13, JDK 17 and Maven. Keep the KITE environment active.

```sh
mkdir -p external
export KTESTER_ROOT="$PWD/external/KTester"
git clone https://github.com/SYSUSELab/KTester.git "$KTESTER_ROOT"
git -C "$KTESTER_ROOT" checkout --detach fce83f1a4b9aa3f1d54598b62027bc17bb585383
python3.13 -m venv external/ktester-venv
export KTESTER_PYTHON="$PWD/external/ktester-venv/bin/python"
export KTESTER_JAVA_HOME="$BUGFORGE_JAVA_AST_JAVA_HOME"
"$KTESTER_PYTHON" -m pip install -r "$KTESTER_ROOT/code/requirements.txt"
python reproduce.py run --rq rq1 --technique ktester --backend ds41 --config-ds41 configs/ds41.local.json --limit 1 --execute
```

For an existing installation, set the three `KTESTER_*` variables. Each job adapts a private copy of `code/` for Linux, the selected model and JUnit 4.

## EvoSuite

[Defects4J initialization](https://github.com/rjust/defects4j/blob/v3.0.1/init.sh) installs EvoSuite and its runtime. Check both files, then run one target.

```sh
test -f "$DEFECTS4J_ROOT/framework/lib/test_generation/generation/evosuite-current.jar"
test -f "$DEFECTS4J_ROOT/framework/lib/test_generation/runtime/evosuite-rt.jar"
python reproduce.py run --rq rq1 --technique evosuite --limit 1 --execute
```

EvoSuite requires no model credentials. Both backend comparisons reuse one measurement per target.

## Compare all seven techniques

```sh
python reproduce.py run --rq rq1 --technique all --config-ds41 configs/ds41.local.json --config-gpt54 configs/gpt54.local.json --limit 1 --execute
python reproduce.py report --plots
```

Remove `--limit 1` to run all 241 methods per setting.

## Import format

To include additional baseline measurements, supply one JSON object per line using the [target IDs](../benchmarks/README.md). The example uses illustrative counts.

```json
{"dataset":"defects4j","backend":"ds41","method":"direct_llm","instance_id":"defects4j:Cli:2","method_target_id":"mtu:8a55153fd60c","generated":true,"detected":false,"tokens":1200,"metrics":{"BC":[2,4],"LC":[7,10],"MS":[1,3]}}
```

- Use `ds41` or `gpt54` and count tokens across attempts. Use `independent` and zero tokens for EvoSuite.
- Set `generated` for a passing fixed suite and `detected` for a confirmed failure on the compiled buggy version. Completed generation failures use `false` for both and `{}` for metrics. Omit infrastructure failures.
- Supply integer pairs of covered and total branches (`BC`), covered and total lines (`LC`), and killed and generated mutants (`MS`). Omit missing metrics and `MS` with no mutants.

```sh
python reproduce.py report --baselines /path/to/baselines.jsonl --plots
```

The [reporter](reproduction.md#reports-and-resumption) rejects duplicate measurements, including overlaps with local results.

# Running KITE

Run [`run.py`](../run.py) from the repository root with Python 3.11 or later.

## Offline preview

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-core.txt
python run.py check
python run.py recall examples/Bounds.java --method clamp
python run.py generate --target examples/cli-2.json --config configs/gpt54.example.json --dry-run
```

On Windows PowerShell, activate the environment with `.\.venv\Scripts\Activate.ps1`.

- `check` verifies the [knowledge base](../knowledge_base/README.md).
- `recall` returns up to four structural matches. For overloaded methods, add `--line` with the declaration's start line.
- `generate --dry-run` validates the target and configuration and prints the generation settings without invoking Java or a model.

## Configure models

```sh
python -m pip install -r requirements.txt
cp configs/gpt54.example.json configs/gpt54.local.json
cp configs/ds41.example.json configs/ds41.local.json
```

Edit the local copies for the backends you use.

- Set `openai.model` and `openai.base_url` for your provider. Model requests use `openai.temperature` across generation and validation. Batch runs require 0.1.
- Set `openai.api_key_env` to the name of an environment variable holding the key. Use separate variables for different providers. Prompts include project code.
- For KITE, install CUDA-enabled PyTorch and cache `BAAI/bge-base-en-v1.5` locally or point `embedding.model` to its local directory.

## Generate tests

Complete the [Java and Defects4J setup](reproduction.md#environment). This example runs KITE on [`PosixParser.burstToken`](../examples/cli-2.json).

```sh
python run.py generate --target examples/cli-2.json --config configs/gpt54.local.json --output output/cli
```

Use any record from the [target list](../benchmarks/README.md) as a JSON file. For custom Defects4J records, set `KITE_DEFECTS4J_RECORDS` to the matching revision JSONL file.

| Option | Effect |
| --- | --- |
| `--metrics` | Measure coverage and mutation score |
| `--variant` | Select a [KITE variant](reproduction.md#run-an-evaluation) |
| `--budgets 4 5 5` | Set mechanisms, initial rounds and enhancement rounds per plan |

Under `--output`, open `experiment_manifest.json` for run status and evaluation results. The generated suite path is in `tester_run_result.json`.

## Development

```sh
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

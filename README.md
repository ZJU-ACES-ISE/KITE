# KITE

KITE generates Java unit tests with a large language model. It retrieves bug mechanisms from historical fixes, injects variants into a target method, and strengthens the tests to expose surviving variants.

## Quick start

Use Python 3.11 or later. From the repository root, verify the [knowledge base](knowledge_base/README.md) and preview structural matches for [`Bounds.clamp`](examples/Bounds.java). These commands require no API key, GPU or JDK.

```sh
python -m pip install -r requirements-core.txt
python run.py check
python run.py recall examples/Bounds.java --method clamp
```

See [Running KITE](docs/usage.md) to generate tests for a single method.

## Defects4J evaluation

The [benchmark](benchmarks/README.md) contains **241 methods across 202 cases**. Preview one method per setting for KITE, Direct LLM, ChatUniTest, CoverUp, MutGen, KTester and EvoSuite.

```sh
python reproduce.py run --rq rq1 --technique all --limit 1
```

- [Evaluation guide](docs/reproduction.md) covers setup, batch runs, ablations, budget settings and reports.
- [Baseline guide](docs/baselines.md) lists generator options and setup for KTester and EvoSuite.
- [Knowledge base](knowledge_base/README.md) documents 1,325 mechanisms, 1,686 structural units and the index builder.

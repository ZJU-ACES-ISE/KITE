"""Plan and execute independent KITE targets with resumable, isolated outputs."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import os
import shutil
from pathlib import Path
import subprocess
import sys
from uuid import uuid4

from run import generation_args
from .catalog import ROOT, DATA, baseline_settings, key, load, settings, subset
from .measure import measure


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name("." + uuid4().hex + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf8", newline="\n")
    tmp.replace(path)


def plan(jobs, args):
    selected = settings(args.rq) if args.technique in ("kite", "all") else []
    if args.technique != "kite":
        if args.rq not in {"rq1", "rq5", "all"} or args.variant or args.budgets:
            raise ValueError("Baseline comparisons use rq1, rq5 or all, without variant or budget filters")
        selected += baseline_settings(args.technique)
    for setting in selected:
        if args.dataset and args.dataset != setting.dataset:
            continue
        if args.backend and setting.backend not in (args.backend, "independent"):
            continue
        if args.variant and args.variant != setting.variant:
            continue
        if args.budgets and tuple(args.budgets) != setting.budgets:
            continue
        for job in subset(jobs[setting.dataset], args):
            yield setting, job


def native_args(setting, job, config, output):
    return generation_args(job, config, output, variant=setting.variant,
                           budgets=setting.budgets, metrics=setting.metrics, technique=setting.technique)


def check_config(backend, path, live, *, needs_embeddings=True):
    from agent.common import load_agent_config, resolve_openai_api_key
    raw = load(path)
    config = load_agent_config(str(path))
    if not raw.get("openai", {}).get("model") or config["openai"].get("temperature") != 0.1:
        raise ValueError(f"Expected {backend} model and temperature 0.1 in {path}")
    emb = config["embedding"]
    if needs_embeddings and (not emb.get("required") or not str(emb.get("device", "")).startswith("cuda")):
        raise ValueError(f"Paper runs require CUDA embeddings in {path}")
    if live and not resolve_openai_api_key(config["openai"])[0]:
        raise ValueError(f"Missing {backend} model credentials")
    return config["openai"]["model"]


def fingerprint(config, revision):
    # Do not copy credentials or provider configuration into tracked files.
    digest = sha256(revision.encode())
    for path in (config, DATA / "manifest.json", ROOT / "knowledge_base/manifest.json"):
        if path is not None:
            digest.update(path.read_bytes())
    return digest.hexdigest()


def execute_one(setting, job, config, root, digest):
    # The setting includes the dataset and model. The two-part target key is canonical.
    case = sha256(job["instance_id"].encode()).hexdigest()[:16]
    folder = root / setting.name / (case + "-" + job["method_target_id"].split(":")[1])
    folder.mkdir(parents=True, exist_ok=True)
    saved = folder / "measurement.json"
    lock = folder / ".running"
    with lock.open("x", encoding="ascii") as handle:
        handle.write(str(os.getpid()))
    try:
        if saved.exists():
            row = load(saved)
            if key(row) != key(job) or row["fingerprint"] != digest or row["setting"] != setting.name:
                raise ValueError(f"Conflicting prior run in {folder}. Choose a different output root")
            return "reused"

        # A completed job interrupted during reduction can be summarized again without model calls.
        attempt = None
        for task in sorted(folder.glob("attempt-*/task.json")):
            manifest = task.parent / "native/experiment_manifest.json"
            if manifest.is_file() and load(manifest)["status"] == "completed":
                if load(task)["fingerprint"] != digest:
                    raise ValueError("Prior completed run has different inputs")
                attempt = task.parent
                break
        if attempt is None:
            attempt = folder / ("attempt-" + uuid4().hex[:12])
            argv = native_args(setting, job, config, attempt) + ["--experiment-id", "native"]
            # The native runner uses the experiment ID as a scratch-directory name.
            # Namespace fast workspaces by attempt even when several workers share a disk.
            fast = os.getenv("BUGFORGE_FAST_WORKSPACE_ROOT") or os.getenv("BUGFORGE_TEMPORARY_WORKSPACE_ROOT")
            if fast:
                argv.extend(["--temporary-workspace-root", str(Path(fast).expanduser().resolve() / attempt.name)])
            task = attempt / "task.json"
            write_json(task, {"argv": argv, "fingerprint": digest, "setting": setting.name})
            env = dict(os.environ, KITE_DEFECTS4J_RECORDS=str(DATA / "defects4j_records.jsonl"),
                       PYTHONUTF8="1")
            with (attempt / "run.log").open("wb") as log:
                process = subprocess.run([sys.executable, "-B", "-m", "reproduction.worker", str(task)],
                                         cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
            if process.returncode:
                raise RuntimeError(f"Pipeline exited {process.returncode}. See {attempt / 'run.log'}")
        row = measure(attempt / "native", job, setting)
        row.update(fingerprint=digest, setting=setting.name, attempt=attempt.name)
        write_json(saved, row)
        return "completed"
    finally:
        lock.unlink(missing_ok=True)


def run_batch(args, jobs):
    from support.pipeline import parse_pipeline_args
    from knowledge_base.verify import verify

    work = list(plan(jobs, args))
    if not work:
        raise ValueError("Empty selection. Check the RQ, dataset, model, budget and target filters")
    verify()
    root = args.output.expanduser().resolve()
    groups = Counter(setting for setting, _ in work)
    backends = {s.backend for s in groups}
    configs = {}
    models = {}
    for backend in sorted(backends):
        if backend == "independent":
            configs[backend] = None
            models[backend] = "EvoSuite"
            continue
        path = getattr(args, "config_" + backend)
        if not path and args.execute:
            raise ValueError(f"Pass --config-{backend} with your provider settings to execute")
        configs[backend] = (path or ROOT / "configs" / (backend + ".example.json")).expanduser().resolve()
        needs_embeddings = any(s.technique == "kite" and s.backend == backend for s in groups)
        models[backend] = check_config(backend, configs[backend], args.execute, needs_embeddings=needs_embeddings)
    if len(set(models.values())) != len(models):
        raise ValueError("Two backends point to the same model identifier")

    # Parse every unique native configuration. All targets were validated by catalog().
    checked = set()
    for setting, job in work:
        check = (setting, job["project"])
        if check in checked:
            continue
        checked.add(check)
        opts = parse_pipeline_args(native_args(setting, job, configs[setting.backend], root))
        if args.execute and setting.technique == "ktester":
            code = Path(opts.ktester_root) / "code"
            required = ("preparation.py", "generate_unit_test.py", "tools/llm_api.py",
                        "Java/project-info-process.jar", "Java/project-index-builder.jar")
            missing = [f for f in required if not (code / f).is_file()]
            if missing:
                raise ValueError(f"Check KTESTER_ROOT. Missing files under {code}: {missing}")
            if not shutil.which(opts.ktester_python):
                raise ValueError("Set KTESTER_PYTHON to the KTester environment's Python")
            if not (Path(opts.ktester_java_home) / "bin/java").is_file():
                raise ValueError("Set KTESTER_JAVA_HOME to a JDK 17 installation")
    summary = {"execute": args.execute, "models": models, "method_runs": len(work),
               "settings": {s.name: {"methods": n, "metrics": s.metrics} for s, n in groups.items()}}
    if not args.execute:
        return summary

    from .prepare import check_records
    d4j = Path(os.getenv("BUGFORGE_DEFECTS4J_ROOT") or os.getenv("DEFECTS4J_ROOT")
               or ROOT / "external/defects4j").expanduser().resolve()
    check_records(d4j)
    if not (d4j / "framework/bin/defects4j").is_file():
        raise ValueError("Initialize Defects4J first")
    if any(s.technique == "evosuite" for s in groups):
        from support.java_build import ensure_evosuite_ready
        missing = ensure_evosuite_ready(d4j)["missing"]
        if missing:
            raise ValueError(f"Missing EvoSuite assets. Run Defects4J init.sh. Missing {missing}")
    if any(s.metrics for s in groups):
        from support.jacoco_method_coverage import _jacoco_paths
        _jacoco_paths()
    git = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True)
    revision = git.stdout.strip() if git.returncode == 0 else "source-archive"
    hashes = {b: fingerprint(path, revision) for b, path in configs.items()}
    for setting in groups:
        path = root / setting.name / "setting.json"
        value = {"setting": setting.name, "revision": revision, "model": models[setting.backend],
                 "fingerprint": hashes[setting.backend], "metrics": setting.metrics}
        if path.exists() and load(path) != value:
            raise ValueError(f"Configuration mismatch in {path}. Use a fresh output root")
        write_json(path, value)

    def invoke(item):
        s, job = item
        try:
            return execute_one(s, job, configs[s.backend], root, hashes[s.backend])
        except Exception as exc:
            print(s.name, key(job), str(exc), file=sys.stderr, flush=True)
            return "failed"

    stats = Counter()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for index, status in enumerate(pool.map(invoke, work), 1):
            stats[status] += 1
            print(f"{index}/{len(work)} {dict(stats)}", file=sys.stderr, flush=True)
    if stats["failed"]:
        raise RuntimeError(f"{stats['failed']} jobs failed. Successful measurements are reusable")
    return {**summary, "status": dict(stats)}

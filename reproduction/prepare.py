"""Prepare upstream data in user-selected directories, without overwriting snapshots."""

import csv
import os
import subprocess

from .catalog import read_table

D4J_REV = "6d54320e0db5a357f9ab38a8e4d2e5aead7e1c09"
D4J_URL = "https://github.com/rjust/defects4j.git"


def git_path(value):
    return str(value).removeprefix("\\\\?\\") if os.name == "nt" else str(value)


def command(*argv, cwd=None):
    subprocess.run(list(map(git_path, argv)), check=True,
                   cwd=git_path(cwd) if cwd else None, stdin=subprocess.DEVNULL)


def check_records(root):
    projects = {}
    for row in read_table("defects4j_records"):
        project = row["project_id"]
        if project not in projects:
            path = root / "framework/projects" / project / "active-bugs.csv"
            with path.open(encoding="utf8", newline="") as stream:
                projects[project] = {r["bug.id"]: r for r in csv.DictReader(stream)}
        source = projects[project][row["dataset_bug_id"]]
        for side in ("fixed", "buggy"):
            if source[f"revision.id.{side}"] != row[side + "_commit"]:
                raise ValueError(f"Defects4J revision mismatch for {row['instance_id']}")


def prepare_d4j(root, execute):
    if not execute:
        return {"root": str(root), "upstream": D4J_URL, "revision": D4J_REV, "cases": 202}
    if not root.exists():
        root.parent.mkdir(parents=True, exist_ok=True)
        command("git", "clone", "--branch", "v3.0.1", "--depth", "1", D4J_URL, root)
        actual = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
        if actual != D4J_REV:
            raise ValueError("Unexpected upstream revision")
    check_records(root)
    if not (root / "project_repos").is_dir() or not (root / "major/bin/major").is_file():
        command("cpanm", "--installdeps", ".", cwd=root)
        command("./init.sh", cwd=root)
    command(root / "framework/bin/defects4j", "pids", cwd=root)
    return {"defects4j": str(root), "verified_cases": 202}


def prepare_tools(execute):
    dependencies = ["org.jacoco:org.jacoco.agent:0.8.12:jar:runtime",
                    "org.jacoco:org.jacoco.core:0.8.12", "junit:junit:4.13.2"]
    if execute:
        flags = ["-Dmaven.repo.local=" + os.environ["M2_REPO"]] if os.getenv("M2_REPO") else []
        for coordinate in dependencies:
            command("mvn", "-B", *flags, "org.apache.maven.plugins:maven-dependency-plugin:3.6.1:get",
                    "-Dartifact=" + coordinate)
        from support.jacoco_method_coverage import _jacoco_paths
        _jacoco_paths()
    return {"maven_artifacts": dependencies}

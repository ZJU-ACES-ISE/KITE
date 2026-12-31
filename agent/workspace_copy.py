from __future__ import annotations

import shutil
from pathlib import Path


def copy_workspace_tree(src: str | Path, dst: str | Path) -> Path:
    """Copy a runnable workspace without duplicating Git object storage.

    Defects4J compile/test uses the checked-out files and .defects4j.config, not
    the checkout's Git database.  Excluding only .git keeps build inputs and
    generated files unchanged while avoiding repeated copies of large pack
    files for every tester round.
    """

    source = Path(src)
    destination = Path(dst)
    shutil.copytree(source, destination, ignore=shutil.ignore_patterns(".git"))
    return destination

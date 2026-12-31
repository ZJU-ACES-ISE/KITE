"""One isolated pipeline invocation per process."""

import sys
from pathlib import Path

from .catalog import load


def main(task):
    from support.pipeline import main as pipeline
    spec = load(task)
    return pipeline(spec["argv"])


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1])))

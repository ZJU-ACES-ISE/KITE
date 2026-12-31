from __future__ import annotations

import sys
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parent.parent
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from ast_bug_units_strict_impl import build_ast_bug_units, main


__all__ = ["build_ast_bug_units", "main"]


if __name__ == "__main__":
    raise SystemExit(main())

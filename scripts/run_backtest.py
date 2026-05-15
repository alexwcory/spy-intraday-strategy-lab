"""Run the Phase 1 SPY moving-average crossover backtest."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from spy_lab.cli.main import main


if __name__ == "__main__":
    raise SystemExit(main())

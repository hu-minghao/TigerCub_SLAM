#!/usr/bin/env python3
"""Evaluate sparse or dense point-cloud map quality with MME, spacing and overlap metrics."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from map_quality.evaluation import main

if __name__ == "__main__":
    raise SystemExit(main())

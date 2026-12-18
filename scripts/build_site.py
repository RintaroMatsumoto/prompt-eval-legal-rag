#!/usr/bin/env python3
"""Aggregate reports into site/data/results.json (run after evaluations)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from evallab.site_build import build_site  # noqa: E402

if __name__ == "__main__":
    out = build_site()
    print(f"wrote {out}")

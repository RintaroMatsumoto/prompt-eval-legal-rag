#!/usr/bin/env python3
"""Run both evaluations + rebuild site data (add --provider ollama to use a local model)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from evallab.cli import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main(["all", *sys.argv[1:]]))

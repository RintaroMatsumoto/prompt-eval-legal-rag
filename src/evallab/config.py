from __future__ import annotations

import os
from pathlib import Path

# src/evallab/config.py -> repo root is two levels up from src/evallab
ROOT_DIR = Path(os.environ.get("EVALLAB_ROOT", Path(__file__).resolve().parents[2]))
DATA_DIR = ROOT_DIR / "data"
REPORTS_DIR = ROOT_DIR / "reports"
PROMPT_EVAL_DATA = DATA_DIR / "prompt_eval" / "tasks.jsonl"
LEGAL_CORPUS = DATA_DIR / "legal" / "laws.json"
LEGAL_QUERIES = DATA_DIR / "legal" / "queries.json"

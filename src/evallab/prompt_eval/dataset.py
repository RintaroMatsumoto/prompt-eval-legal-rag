from __future__ import annotations

import json
from pathlib import Path

from ..config import PROMPT_EVAL_DATA


def load_tasks(path: str | Path | None = None) -> list[dict]:
    p = Path(path) if path else PROMPT_EVAL_DATA
    tasks: list[dict] = []
    with p.open(encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            for key in ("id", "input", "expected"):
                if key not in obj:
                    raise ValueError(f"{p}:{line_no}: missing key {key!r}")
            exp = obj["expected"]
            for key in ("category", "urgency", "summary", "reply_points"):
                if key not in exp:
                    raise ValueError(f"{p}:{line_no}: expected missing {key!r}")
            tasks.append(obj)
    if not tasks:
        raise ValueError(f"no tasks found in {p}")
    return tasks

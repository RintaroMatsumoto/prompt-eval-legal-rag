from __future__ import annotations

import json
import re
from typing import Any


def extract_json(text: str) -> Any:
    """Parse a JSON object from an LLM response, tolerating code fences and chatter."""
    if text is None:
        raise ValueError("empty response")
    raw = text.strip()
    if not raw:
        raise ValueError("empty response")

    candidates: list[str] = []
    fence = re.search(r"```(?:json)?\s*(.*?)```", raw, re.S)
    if fence:
        candidates.append(fence.group(1).strip())
    candidates.append(raw)

    first = raw.find("{")
    last = raw.rfind("}")
    if first != -1 and last > first:
        candidates.append(raw[first : last + 1])

    for cand in candidates:
        try:
            return json.loads(cand)
        except Exception:
            continue
    raise ValueError(f"could not parse JSON from response: {raw[:120]!r}")

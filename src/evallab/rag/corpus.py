from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterator

from ..config import LEGAL_CORPUS, LEGAL_QUERIES


def load_laws(path: str | Path | None = None) -> dict[str, Any]:
    p = Path(path) if path else LEGAL_CORPUS
    data = json.loads(p.read_text(encoding="utf-8"))
    if "laws" not in data or not isinstance(data["laws"], list):
        raise ValueError(f"corpus missing 'laws': {p}")
    return data


def load_queries(path: str | Path | None = None) -> list[dict[str, Any]]:
    p = Path(path) if path else LEGAL_QUERIES
    data = json.loads(p.read_text(encoding="utf-8"))
    return list(data.get("queries", []))


def find_law(laws_doc: dict[str, Any], law_id: str) -> dict[str, Any]:
    for law in laws_doc.get("laws", []):
        if law.get("law_id") == law_id:
            return law
    raise KeyError(f"law_id not found: {law_id}")


def latest_version(law: dict[str, Any]) -> str:
    versions = law.get("versions", [])
    if not versions:
        raise ValueError(f"law has no versions: {law.get('law_id')}")
    return str(max(versions, key=lambda v: (v.get("effective_date", ""), v.get("version", "")))["version"])


def get_version(law: dict[str, Any], version: str) -> dict[str, Any]:
    for v in law.get("versions", []):
        if str(v.get("version")) == str(version):
            return v
    raise KeyError(f"version {version!r} not found for law {law.get('law_id')!r}")


def iter_articles(laws_doc: dict[str, Any], latest_only: bool = False) -> Iterator[dict[str, Any]]:
    for law in laws_doc.get("laws", []):
        law_id = law["law_id"]
        latest = latest_version(law)
        for ver in law.get("versions", []):
            version = str(ver["version"])
            if latest_only and version != latest:
                continue
            for art in ver.get("articles", []):
                yield {
                    "doc_id": f"{law_id}:{version}:{art['article_id']}",
                    "law_id": law_id,
                    "law_title": law.get("title", law_id),
                    "version": version,
                    "effective_date": ver.get("effective_date", ""),
                    "is_latest": int(version == latest),
                    "article_id": art["article_id"],
                    "label": art.get("label", art["article_id"]),
                    "title": art.get("title", ""),
                    "text": art.get("text", ""),
                    "refs": list(art.get("refs", [])),
                }

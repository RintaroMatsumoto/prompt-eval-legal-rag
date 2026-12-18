from __future__ import annotations

import difflib
from typing import Any

from .corpus import get_version, latest_version


def _articles_by_id(ver: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {str(a["article_id"]): a for a in ver.get("articles", [])}


def diff_versions(law: dict[str, Any], old_version: str, new_version: str) -> dict[str, Any]:
    old = _articles_by_id(get_version(law, old_version))
    new = _articles_by_id(get_version(law, new_version))
    added: list[dict[str, Any]] = []
    removed: list[dict[str, Any]] = []
    modified: list[dict[str, Any]] = []
    unchanged = 0
    for aid, art in new.items():
        if aid not in old:
            added.append({"article_id": aid, "label": art.get("label", aid), "title": art.get("title", "")})
            continue
        prev = old[aid]
        prev_text = prev.get("text", "")
        cur_text = art.get("text", "")
        if prev_text != cur_text or prev.get("title", "") != art.get("title", "") or prev.get("refs", []) != art.get("refs", []):
            diff_lines = list(
                difflib.unified_diff(
                    prev_text.splitlines(),
                    cur_text.splitlines(),
                    fromfile=f"{old_version}",
                    tofile=f"{new_version}",
                    lineterm="",
                )
            )
            modified.append(
                {
                    "article_id": aid,
                    "label": art.get("label", aid),
                    "title": art.get("title", ""),
                    "old_text": prev_text,
                    "new_text": cur_text,
                    "diff": "\n".join(diff_lines),
                }
            )
        else:
            unchanged += 1
    for aid, art in old.items():
        if aid not in new:
            removed.append({"article_id": aid, "label": art.get("label", aid), "title": art.get("title", "")})
    return {
        "law_id": law.get("law_id"),
        "title": law.get("title", ""),
        "old_version": str(old_version),
        "new_version": str(new_version),
        "added": added,
        "removed": removed,
        "modified": modified,
        "unchanged_count": unchanged,
    }


def impact_analysis(law: dict[str, Any], old_version: str | None = None, new_version: str | None = None) -> dict[str, Any]:
    """Diff two versions and list articles in the new version referencing changed articles."""
    old_version = str(old_version) if old_version is not None else str(latest_version(law))
    new_version = str(new_version) if new_version is not None else str(latest_version(law))
    changes = diff_versions(law, old_version, new_version)
    changed_ids = {c["article_id"] for c in changes["added"] + changes["removed"] + changes["modified"]}
    new_arts = _articles_by_id(get_version(law, new_version))
    affected: list[dict[str, Any]] = []
    for aid, art in new_arts.items():
        refs = [str(r) for r in art.get("refs", [])]
        hit_refs = [r for r in refs if r in changed_ids]
        if hit_refs:
            affected.append(
                {
                    "article_id": aid,
                    "label": art.get("label", aid),
                    "title": art.get("title", ""),
                    "refs": refs,
                    "changed_refs": hit_refs,
                }
            )
    checklist: list[str] = []
    for c in changes["modified"]:
        checklist.append(f"改正された{c['label']}（{c['title']}）の変更内容を確認する")
    for c in changes["added"]:
        checklist.append(f"新設された{c['label']}（{c['title']}）への対応を確認する")
    for c in changes["removed"]:
        checklist.append(f"削除された{c['label']}（{c['title']}）を参照する規定がないか確認する")
    for a in affected:
        refs_text = "・".join(a["changed_refs"])
        checklist.append(f"{a['label']}（{a['title']}）が参照する{refs_text}の改正を踏まえ、規定の見直し要否を確認する")
    return {
        "law_id": law.get("law_id"),
        "title": law.get("title", ""),
        "old_version": old_version,
        "new_version": new_version,
        "changes": changes,
        "affected_articles": affected,
        "checklist": checklist,
    }

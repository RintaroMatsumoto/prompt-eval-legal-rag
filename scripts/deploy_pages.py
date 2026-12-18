#!/usr/bin/env python3
"""Deploy the static portfolio site to Cloudflare Pages (requires `npx wrangler` login)."""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROJECT_NAME = "evallab-portfolio"


def main() -> int:
    site = ROOT / "site"
    if not (site / "index.html").is_file():
        print("site/index.html not found", file=sys.stderr)
        return 1
    npx = shutil.which("npx.cmd") or shutil.which("npx") or "npx"
    cmd = [
        npx, "--yes", "wrangler@latest", "pages", "deploy", str(site),
        "--project-name", PROJECT_NAME,
        "--branch", "main",
        "--commit-dirty=true",
    ]
    print("[deploy] " + " ".join(cmd))
    try:
        subprocess.run(cmd, cwd=str(ROOT), check=True)
    except Exception as exc:
        print(f"deploy failed: {exc}", file=sys.stderr)
        return 1
    print(f"[ok] deployed site/ to Cloudflare Pages project {PROJECT_NAME}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

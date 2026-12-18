from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .config import REPORTS_DIR
from .llm import get_client
from .prompt_eval import load_tasks, run_prompt_eval, save_report as save_prompt_report
from .rag import LegalIndex, load_laws, load_queries, run_legal_eval, save_report as save_legal_report
from .site_build import build_site


def _reconfigure_stdout() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


def _cmd_prompt_eval(args: argparse.Namespace) -> int:
    client = get_client(args.provider, args.model)
    tasks = load_tasks()
    result = run_prompt_eval(client, tasks)
    json_path, md_path = save_prompt_report(result, args.out)
    print(f"[prompt-eval] provider={getattr(client, 'name', '?')} tasks={len(tasks)}")
    for vid, data in result["variants"].items():
        print(f"  {vid:16s} overall={data['overall_mean']:.2f} CI95={data['overall_ci95']}")
    pw = result["pairwise"]
    print(
        f"  pairwise {pw['improved']} vs {pw['baseline']}: "
        f"win_rate={pw['improved_win_rate']} position_consistency={pw['position_consistency']}"
    )
    print(f"  -> {json_path}")
    print(f"  -> {md_path}")
    return 0


def _cmd_legal_eval(args: argparse.Namespace) -> int:
    client = get_client(args.provider, args.model)
    laws = load_laws()
    queries = load_queries()
    index = LegalIndex(laws)
    result = run_legal_eval(index, queries, client, k=args.k)
    json_path, md_path = save_legal_report(result, args.out)
    print(f"[legal-eval] provider={getattr(client, 'name', '?')} queries={len(queries)} k={args.k}")
    for mode, r in result["retrieval"].items():
        print(f"  {mode:8s} Recall@{args.k}={r['recall@k']:.3f} MRR={r['mrr']:.3f} nDCG@{args.k}={r['ndcg@k']:.3f}")
    a = result["answers"]
    print(
        f"  answers: citation_valid={a['citation_valid_rate']:.3f} "
        f"expected_cited={a['expected_citation_hit_rate']:.3f}"
    )
    print(f"  -> {json_path}")
    print(f"  -> {md_path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="evallab", description="Prompt evaluation workbench + legal RAG mini-copilot")
    sub = parser.add_subparsers(dest="cmd", required=True)

    def add_provider(p: argparse.ArgumentParser) -> None:
        p.add_argument("--provider", default=None, help="mock (default) or ollama")
        p.add_argument("--model", default=None, help="model name for ollama (e.g. gemma3:4b)")

    p1 = sub.add_parser("prompt-eval", help="Run prompt variant evaluation")
    add_provider(p1)
    p1.add_argument("--out", default=str(REPORTS_DIR / "prompt_eval"))
    p1.set_defaults(func=_cmd_prompt_eval)

    p2 = sub.add_parser("legal-eval", help="Run legal retrieval/answer evaluation")
    add_provider(p2)
    p2.add_argument("--out", default=str(REPORTS_DIR / "legal_eval"))
    p2.add_argument("--k", type=int, default=5)
    p2.set_defaults(func=_cmd_legal_eval)

    p3 = sub.add_parser("build-site", help="Aggregate reports into site/data/results.json")
    p3.add_argument("--site", default=None)
    p3.add_argument("--reports", default=None)

    def _cmd_build_site(args: argparse.Namespace) -> int:
        out = build_site(args.site, args.reports)
        print(f"[build-site] wrote {out}")
        return 0

    p3.set_defaults(func=_cmd_build_site)

    p4 = sub.add_parser("all", help="Run prompt-eval, legal-eval, then build-site")
    add_provider(p4)
    p4.add_argument("--k", type=int, default=5)

    def _cmd_all(args: argparse.Namespace) -> int:
        ns = argparse.Namespace(provider=args.provider, model=args.model, k=args.k)
        _cmd_prompt_eval(argparse.Namespace(provider=args.provider, model=args.model, out=str(REPORTS_DIR / "prompt_eval")))
        _cmd_legal_eval(argparse.Namespace(provider=args.provider, model=args.model, out=str(REPORTS_DIR / "legal_eval"), k=args.k))
        out = build_site()
        print(f"[all] site data -> {out}")
        return 0

    p4.set_defaults(func=_cmd_all)

    p5 = sub.add_parser("serve", help="Run the FastAPI server (uvicorn)")
    p5.add_argument("--host", default="127.0.0.1")
    p5.add_argument("--port", type=int, default=8000)

    def _cmd_serve(args: argparse.Namespace) -> int:
        import uvicorn

        uvicorn.run("evallab.api.app:app", host=args.host, port=args.port)
        return 0

    p5.set_defaults(func=_cmd_serve)

    p6 = sub.add_parser("mcp", help="Run the MCP stdio server (search_legal / ask_legal / impact_legal)")

    def _cmd_mcp(args: argparse.Namespace) -> int:
        from .mcp_server import mcp

        mcp.run()
        return 0

    p6.set_defaults(func=_cmd_mcp)
    return parser


def main(argv: list[str] | None = None) -> int:
    _reconfigure_stdout()
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())

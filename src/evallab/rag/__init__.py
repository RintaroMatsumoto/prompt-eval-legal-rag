from .corpus import find_law, get_version, iter_articles, latest_version, load_laws, load_queries
from .diff import diff_versions, impact_analysis
from .eval import evaluate_answers, evaluate_retrieval, mrr, ndcg_at_k, recall_at_k
from .generate import answer_question, build_rag_messages, format_contexts
from .index import LegalIndex, char_bigrams, normalize
from .report import render_markdown_report, run_legal_eval, save_report

__all__ = [
    "find_law",
    "get_version",
    "iter_articles",
    "latest_version",
    "load_laws",
    "load_queries",
    "diff_versions",
    "impact_analysis",
    "evaluate_answers",
    "evaluate_retrieval",
    "mrr",
    "ndcg_at_k",
    "recall_at_k",
    "answer_question",
    "build_rag_messages",
    "format_contexts",
    "LegalIndex",
    "char_bigrams",
    "normalize",
    "render_markdown_report",
    "run_legal_eval",
    "save_report",
]

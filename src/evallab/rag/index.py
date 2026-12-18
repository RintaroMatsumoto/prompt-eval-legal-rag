from __future__ import annotations

import math
import re
import sqlite3
import unicodedata
from collections import Counter
from typing import Any, Iterable

from .corpus import iter_articles

_TOKEN_RE = re.compile(r"[0-9a-z\u3040-\u30ff\u4e00-\u9fff]+")
_RRF_K = 60


def normalize(text: str) -> str:
    return unicodedata.normalize("NFKC", text or "").lower()


def char_bigrams(text: str) -> list[str]:
    """Japanese-friendly bigrams over contiguous runs (plus unigrams for 1-char runs)."""
    tokens: list[str] = []
    for run in _TOKEN_RE.findall(normalize(text)):
        if len(run) == 1:
            tokens.append(run)
        else:
            tokens.extend(run[i : i + 2] for i in range(len(run) - 1))
    return tokens


class _TfidfSpace:
    def __init__(self, docs: list[str]) -> None:
        self.idf: dict[str, float] = {}
        tokenized = [Counter(char_bigrams(d)) for d in docs]
        df: Counter[str] = Counter()
        for toks in tokenized:
            df.update(toks.keys())
        n = len(docs)
        for tok, c in df.items():
            self.idf[tok] = math.log((1 + n) / (1 + c)) + 1.0
        self.doc_vecs = [self._vectorize_tf(counter) for counter in tokenized]
        self.doc_norms = [self._norm(v) for v in self.doc_vecs]

    def _vectorize_tf(self, counter: Counter[str]) -> dict[str, float]:
        return {tok: (1.0 + math.log(c)) * self.idf.get(tok, 1.0) for tok, c in counter.items()}

    @staticmethod
    def _norm(vec: dict[str, float]) -> float:
        return math.sqrt(sum(v * v for v in vec.values())) or 1.0

    def query_vector(self, query: str) -> tuple[dict[str, float], float]:
        vec = self._vectorize_tf(Counter(char_bigrams(query)))
        return vec, self._norm(vec)

    @staticmethod
    def cosine(a: dict[str, float], a_norm: float, b: dict[str, float], b_norm: float) -> float:
        if not a or not b:
            return 0.0
        if len(a) > len(b):
            a, b = b, a
        dot = sum(w * b.get(tok, 0.0) for tok, w in a.items())
        return dot / (a_norm * b_norm)


def _quote_fts(term: str) -> str:
    return '"' + term.replace('"', '""') + '"'


class LegalIndex:
    """SQLite FTS5 (trigram) + character-bigram TF-IDF hybrid index for legal articles.

    Works fully offline with stdlib sqlite3.
    """

    def __init__(self, laws_doc: dict[str, Any] | None = None, db_path: str = ":memory:") -> None:
        self.con = sqlite3.connect(db_path, check_same_thread=False)
        self.con.row_factory = sqlite3.Row
        self._create_schema()
        self._docs: dict[str, dict[str, Any]] = {}
        self._doc_ids: list[str] = []
        self._space: _TfidfSpace | None = None
        if laws_doc is not None:
            self.build_from_laws(laws_doc)

    def _create_schema(self) -> None:
        cur = self.con.cursor()
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS articles (
                doc_id TEXT PRIMARY KEY,
                law_id TEXT,
                law_title TEXT,
                version TEXT,
                effective_date TEXT,
                is_latest INTEGER,
                article_id TEXT,
                label TEXT,
                title TEXT,
                text TEXT,
                refs TEXT
            )
            """
        )
        cur.execute(
            """
            CREATE VIRTUAL TABLE IF NOT EXISTS articles_fts USING fts5(
                doc_id UNINDEXED, title, body, tokenize='trigram'
            )
            """
        )
        cur.execute(
            "CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT)"
        )
        self.con.commit()

    # ------------------------------------------------------------------ build
    def build_from_laws(self, laws_doc: dict[str, Any]) -> None:
        cur = self.con.cursor()
        cur.execute("DELETE FROM articles")
        cur.execute("DELETE FROM articles_fts")
        self._docs.clear()
        self._doc_ids.clear()
        import json

        for art in iter_articles(laws_doc, latest_only=False):
            doc_id = art["doc_id"]
            cur.execute(
                "INSERT OR REPLACE INTO articles VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (
                    doc_id,
                    art["law_id"],
                    art["law_title"],
                    art["version"],
                    art["effective_date"],
                    art["is_latest"],
                    art["article_id"],
                    art["label"],
                    art["title"],
                    art["text"],
                    json.dumps(art["refs"], ensure_ascii=False),
                ),
            )
            title_col = f"{art['law_title']} {art['label']} {art['title']}"
            cur.execute(
                "INSERT INTO articles_fts(doc_id, title, body) VALUES (?,?,?)",
                (doc_id, title_col, art["text"]),
            )
            self._docs[doc_id] = art
            self._doc_ids.append(doc_id)
        self.con.commit()
        # TF-IDF over latest versions only? Keep all docs; filters applied at query time.
        texts = [
            f"{d['law_title']} {d['label']} {d['title']} {d['text']}" for d in self._docs.values()
        ]
        self._space = _TfidfSpace(texts) if texts else None

    def count(self) -> int:
        return len(self._docs)

    # ------------------------------------------------------------------ filters
    def _matches_filters(self, doc: dict[str, Any], law_id: str | None, version: str | None, include_old: bool) -> bool:
        if law_id and doc["law_id"] != law_id:
            return False
        if version:
            return doc["version"] == str(version)
        if not include_old and not doc["is_latest"]:
            return False
        return True

    def _filtered_docs(
        self, law_id: str | None, version: str | None, include_old: bool
    ) -> list[dict[str, Any]]:
        return [d for d in self._docs.values() if self._matches_filters(d, law_id, version, include_old)]

    # ------------------------------------------------------------------ bm25
    def _bm25(self, query: str, law_id: str | None, version: str | None, include_old: bool) -> list[tuple[str, float]]:
        terms = [t for t in normalize(query).split() if t]
        if not terms:
            return []
        fts_terms = [t for t in terms if len(t) >= 3]
        rows: list[sqlite3.Row] = []
        if fts_terms:
            sql_base = (
                "SELECT f.doc_id AS doc_id, bm25(articles_fts, 0.0, 2.0, 1.0) AS rank "
                "FROM articles_fts f JOIN articles a ON a.doc_id = f.doc_id "
                "WHERE articles_fts MATCH ?"
            )
            filters: list[str] = []
            fparams: list[Any] = []
            if law_id:
                filters.append("a.law_id = ?")
                fparams.append(law_id)
            if version:
                filters.append("a.version = ?")
                fparams.append(str(version))
            elif not include_old:
                filters.append("a.is_latest = 1")
            sql_tail = (" AND " + " AND ".join(filters) if filters else "") + " ORDER BY rank LIMIT 50"

            def run_match(expr: str) -> list[sqlite3.Row]:
                try:
                    return self.con.execute(sql_base + sql_tail, [expr, *fparams]).fetchall()
                except sqlite3.OperationalError:
                    return []

            # 1) all terms as quoted trigram phrases (AND)
            rows = run_match(" AND ".join(_quote_fts(t) for t in fts_terms))
            # 2) relaxed: OR of 3-char windows (helps Japanese sentences without spaces)
            if not rows:
                trigrams: list[str] = []
                for t in fts_terms:
                    for i in range(max(1, len(t) - 2)):
                        tri = t[i : i + 3]
                        if tri not in trigrams:
                            trigrams.append(tri)
                if trigrams:
                    rows = run_match(" OR ".join(_quote_fts(t) for t in trigrams))
        if rows:
            # bm25() from FTS5 is negative; smaller = better. Convert to positive score.
            return [(r["doc_id"], -float(r["rank"])) for r in rows]

        # Fallback for short queries / trigram misses: LIKE over the filtered docs.
        docs = self._filtered_docs(law_id, version, include_old)
        scored: list[tuple[str, float]] = []
        for d in docs:
            hay = normalize(f"{d['law_title']} {d['label']} {d['title']} {d['text']}")
            if all(t in hay for t in terms):
                score = sum(hay.count(t) for t in terms) / 10.0
                scored.append((d["doc_id"], score))
        scored.sort(key=lambda x: (-x[1], x[0]))
        return scored[:50]

    # ------------------------------------------------------------------ vector
    def _vector(self, query: str, law_id: str | None, version: str | None, include_old: bool) -> list[tuple[str, float]]:
        if self._space is None:
            return []
        qvec, qnorm = self._space.query_vector(query)
        if not qvec:
            return []
        scored: list[tuple[str, float]] = []
        for i, doc_id in enumerate(self._doc_ids):
            d = self._docs[doc_id]
            if not self._matches_filters(d, law_id, version, include_old):
                continue
            sim = self._space.cosine(qvec, qnorm, self._space.doc_vecs[i], self._space.doc_norms[i])
            if sim > 0:
                scored.append((doc_id, sim))
        scored.sort(key=lambda x: (-x[1], x[0]))
        return scored[:50]

    # ------------------------------------------------------------------ search
    def search(
        self,
        query: str,
        *,
        law_id: str | None = None,
        version: str | None = None,
        mode: str = "hybrid",
        limit: int = 5,
        include_old: bool = False,
    ) -> list[dict[str, Any]]:
        if mode not in ("bm25", "vector", "hybrid"):
            raise ValueError(f"unknown mode: {mode}")
        q = (query or "").strip()
        if not q:
            return []
        limit = max(1, min(int(limit), 20))

        if mode == "bm25":
            ranked = self._bm25(q, law_id, version, include_old)
            scores = {doc_id: score for doc_id, score in ranked}
            matched: dict[str, list[str]] = {doc_id: ["bm25"] for doc_id, _ in ranked}
            order = [doc_id for doc_id, _ in ranked[:limit]]
        elif mode == "vector":
            ranked = self._vector(q, law_id, version, include_old)
            scores = {doc_id: score for doc_id, score in ranked}
            matched = {doc_id: ["vector"] for doc_id, _ in ranked}
            order = [doc_id for doc_id, _ in ranked[:limit]]
        else:
            bm = self._bm25(q, law_id, version, include_old)
            vec = self._vector(q, law_id, version, include_old)
            rrf: dict[str, float] = {}
            matched = {}
            for rank, (doc_id, _) in enumerate(bm, start=1):
                rrf[doc_id] = rrf.get(doc_id, 0.0) + 1.0 / (_RRF_K + rank)
                matched.setdefault(doc_id, []).append("bm25")
            for rank, (doc_id, _) in enumerate(vec, start=1):
                rrf[doc_id] = rrf.get(doc_id, 0.0) + 1.0 / (_RRF_K + rank)
                matched.setdefault(doc_id, []).append("vector")
            scores = rrf
            order = sorted(rrf.keys(), key=lambda d: (-rrf[d], d))[:limit]

        hits: list[dict[str, Any]] = []
        for doc_id in order:
            d = self._docs[doc_id]
            hits.append(
                {
                    "doc_id": doc_id,
                    "law_id": d["law_id"],
                    "law_title": d["law_title"],
                    "version": d["version"],
                    "article_id": d["article_id"],
                    "label": d["label"],
                    "title": d["title"],
                    "text": d["text"],
                    "refs": d["refs"],
                    "score": round(float(scores.get(doc_id, 0.0)), 6),
                    "matched_by": matched.get(doc_id, []),
                }
            )
        return hits

    def get_article(self, doc_id: str) -> dict[str, Any] | None:
        return self._docs.get(doc_id)

    def close(self) -> None:
        self.con.close()

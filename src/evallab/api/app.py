from __future__ import annotations

import os
import threading
import time
import uuid
from collections import defaultdict, deque
from typing import Any, Literal

from fastapi import FastAPI, Header, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from .. import __version__
from ..llm import LLMClient, get_client
from ..rag import LegalIndex, answer_question, find_law, impact_analysis, load_laws


class ApiError(Exception):
    def __init__(self, status_code: int, code: str, message: str, headers: dict[str, str] | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message
        self.headers = headers or {}


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=500)
    law_id: str | None = None
    top_k: int = Field(default=5, ge=1, le=10)
    mode: Literal["hybrid", "bm25", "vector"] = "hybrid"


class ImpactRequest(BaseModel):
    law_id: str
    old_version: str
    new_version: str


def _error_body(code: str, message: str, request_id: str, details: Any = None) -> dict[str, Any]:
    err: dict[str, Any] = {"code": code, "message": message, "request_id": request_id}
    if details is not None:
        err["details"] = details
    return {"error": err}


def create_app(
    *,
    index: LegalIndex | None = None,
    client: LLMClient | None = None,
    api_key: str | None = None,
    rate_limit_per_minute: int = 240,
    laws_doc: dict[str, Any] | None = None,
) -> FastAPI:
    app = FastAPI(
        title="evallab API",
        version=__version__,
        description="Prompt evaluation workbench + legal RAG mini-copilot API (local-first).",
    )
    laws = laws_doc if laws_doc is not None else load_laws()
    idx = index if index is not None else LegalIndex(laws)
    llm = client if client is not None else get_client()
    key = api_key if api_key is not None else (os.environ.get("EVALLAB_API_KEY") or None)

    app.state.index = idx
    app.state.client = llm
    app.state.api_key = key
    app.state.laws_doc = laws
    rate_lock = threading.Lock()
    hits_by_ip: dict[str, deque[float]] = defaultdict(deque)

    def request_id_of(request: Request) -> str:
        return getattr(request.state, "request_id", "req-unknown")

    @app.exception_handler(ApiError)
    async def _api_error_handler(request: Request, exc: ApiError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content=_error_body(exc.code, exc.message, request_id_of(request)),
            headers=exc.headers,
        )

    @app.exception_handler(RequestValidationError)
    async def _validation_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
        first = exc.errors()[0] if exc.errors() else {}
        loc = ".".join(str(x) for x in first.get("loc", []))
        msg = f"{loc}: {first.get('msg', 'invalid request')}" if loc else str(first.get("msg", "invalid request"))
        return JSONResponse(
            status_code=400,
            content=_error_body("invalid_request", msg, request_id_of(request)),
        )

    @app.middleware("http")
    async def _middleware(request: Request, call_next):
        rid = f"req-{uuid.uuid4().hex[:12]}"
        request.state.request_id = rid
        path = request.url.path
        if path.startswith("/v1/") and path != "/v1/health" and rate_limit_per_minute > 0:
            ip = request.client.host if request.client else "unknown"
            now = time.monotonic()
            with rate_lock:
                qd = hits_by_ip[ip]
                while qd and now - qd[0] > 60.0:
                    qd.popleft()
                if len(qd) >= rate_limit_per_minute:
                    retry = max(1, int(60.0 - (now - qd[0])))
                    return JSONResponse(
                        status_code=429,
                        content=_error_body("rate_limited", "too many requests", rid),
                        headers={"Retry-After": str(retry), "X-Request-Id": rid},
                    )
                qd.append(now)
        try:
            response = await call_next(request)
        except Exception:
            return JSONResponse(
                status_code=500,
                content=_error_body("internal_error", "internal server error", rid),
                headers={"X-Request-Id": rid},
            )
        response.headers["X-Request-Id"] = rid
        response.headers["X-Content-Type-Options"] = "nosniff"
        return response

    def _check_key(x_api_key: str | None) -> None:
        if key and x_api_key != key:
            raise ApiError(401, "unauthorized", "missing or invalid X-API-Key")

    @app.get("/v1/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "version": __version__,
            "llm": getattr(llm, "name", "unknown"),
            "docs": idx.count(),
        }

    @app.get("/v1/search")
    def search(
        q: str = Query(..., min_length=1, max_length=100),
        law_id: str | None = Query(default=None),
        version: str | None = Query(default=None),
        mode: Literal["hybrid", "bm25", "vector"] = Query(default="hybrid"),
        limit: int = Query(default=5, ge=1, le=20),
        include_old: bool = Query(default=False),
    ) -> dict[str, Any]:
        if not q.strip():
            raise ApiError(400, "invalid_query", "q must not be empty")
        try:
            hits = idx.search(q, law_id=law_id, version=version, mode=mode, limit=limit, include_old=include_old)
        except ValueError as exc:
            raise ApiError(400, "invalid_request", str(exc)) from exc
        return {"query": q, "mode": mode, "count": len(hits), "hits": hits}

    @app.post("/v1/ask")
    def ask(
        body: AskRequest,
        x_api_key: str | None = Header(default=None, alias="X-API-Key"),
    ) -> dict[str, Any]:
        _check_key(x_api_key)
        if not body.question.strip():
            raise ApiError(400, "invalid_question", "question must not be empty")
        try:
            res = answer_question(
                idx, llm, body.question, law_id=body.law_id, top_k=body.top_k, mode=body.mode
            )
        except ValueError as exc:
            raise ApiError(502, "llm_error", str(exc)) from exc
        return {"question": body.question, **res}

    @app.post("/v1/impact")
    def impact(
        body: ImpactRequest,
        x_api_key: str | None = Header(default=None, alias="X-API-Key"),
    ) -> dict[str, Any]:
        _check_key(x_api_key)
        try:
            law = find_law(laws, body.law_id)
            res = impact_analysis(law, body.old_version, body.new_version)
        except KeyError as exc:
            raise ApiError(404, "not_found", str(exc)) from exc
        return res

    @app.get("/")
    def root() -> dict[str, Any]:
        return {"name": "evallab", "version": __version__, "docs": "/docs", "health": "/v1/health"}

    return app


app = create_app()

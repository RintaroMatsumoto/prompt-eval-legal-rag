from __future__ import annotations

import os

import httpx

from .base import Message


class OllamaClient:
    """Minimal Ollama chat client (free/local, no API key required)."""

    name = "ollama"

    def __init__(
        self,
        base_url: str | None = None,
        model: str | None = None,
        timeout: float = 120.0,
    ) -> None:
        self.base_url = (base_url or os.environ.get("OLLAMA_BASE_URL") or "http://127.0.0.1:11434").rstrip("/")
        self.model = model or os.environ.get("OLLAMA_MODEL") or "gemma3:4b"
        self.timeout = timeout

    def generate(
        self,
        messages: list[Message],
        *,
        temperature: float = 0.0,
        max_tokens: int | None = None,
    ) -> str:
        payload: dict = {
            "model": self.model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "stream": False,
            "options": {"temperature": temperature},
        }
        if max_tokens is not None:
            payload["options"]["num_predict"] = max_tokens
        try:
            resp = httpx.post(f"{self.base_url}/api/chat", json=payload, timeout=self.timeout)
            resp.raise_for_status()
        except Exception as exc:  # pragma: no cover - network dependent
            raise RuntimeError(
                f"Ollama request failed ({self.base_url}, model={self.model}). "
                "Is `ollama serve` running and the model pulled? Original error: " + str(exc)
            ) from exc
        data = resp.json()
        return str((data.get("message") or {}).get("content") or "")

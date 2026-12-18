from __future__ import annotations

import os

from .base import LLMClient, Message
from .mock import MockLLM
from .ollama import OllamaClient


def get_client(provider: str | None = None, model: str | None = None) -> LLMClient:
    """Return an LLM client. Default provider: env EVALLAB_LLM or "mock"."""
    p = (provider or os.environ.get("EVALLAB_LLM") or "mock").strip().lower()
    if p == "mock":
        return MockLLM(model=model or "mock-deterministic")
    if p == "ollama":
        return OllamaClient(model=model) if model else OllamaClient()
    raise ValueError(f"unknown provider: {p!r} (expected 'mock' or 'ollama')")


__all__ = ["LLMClient", "Message", "MockLLM", "OllamaClient", "get_client"]

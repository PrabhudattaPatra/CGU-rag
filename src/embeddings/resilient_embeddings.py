"""
Dense embeddings with an offline-first fallback.

Why this file exists:
    `FireworksQwen3Embeddings` is a network call — if Fireworks is down,
    rate-limited, or misconfigured, every embed call (ingestion AND live
    retrieval) fails outright. `ResilientDenseEmbeddings` wraps it so a
    Fireworks failure falls back to a local Qwen3-Embedding-0.6B ONNX
    model (`LocalQwen3FallbackEmbeddings`) instead of raising.

    This is an availability fallback, not a quality-preserving one — see
    the caveat in `fallback_embeddings.py`: the 0.6B model has a
    different embedding space than the 8B model `my_documents` is
    indexed with, so recall is degraded (not equivalent) while the
    fallback is active. Every fallback use is logged via logfire so an
    extended Fireworks outage stays visible instead of silently
    degrading retrieval quality.

    `get_dense_embeddings()` (the factory everything else in the
    codebase imports) lives here rather than in `fireworks_embeddings.py`
    to avoid a circular import: this module needs
    `FireworksQwen3Embeddings`, so the factory that builds both halves
    has to sit above it.
"""

from functools import lru_cache

import logfire
from langchain_core.embeddings import Embeddings

from src.config import get_settings
from src.embeddings.fallback_embeddings import LocalQwen3FallbackEmbeddings
from src.embeddings.fireworks_embeddings import FireworksQwen3Embeddings

settings = get_settings()


class ResilientDenseEmbeddings(Embeddings):
    """Tries Fireworks first; falls back to a local model on any failure."""

    def __init__(self, primary: FireworksQwen3Embeddings, fallback: LocalQwen3FallbackEmbeddings):
        self.primary = primary
        self.fallback = fallback

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        try:
            return self.primary.embed_documents(texts)
        except Exception:
            logfire.error(
                "Fireworks embeddings unavailable — falling back to local "
                "Qwen3-0.6B (availability fallback only; recall is degraded "
                "until Fireworks recovers, see fallback_embeddings.py)",
                primary_model=self.primary.model,
                fallback_model=self.fallback.model_name,
                batch_size=len(texts),
            )
            return self.fallback.embed_documents(texts)

    def embed_query(self, text: str) -> list[float]:
        try:
            return self.primary.embed_query(text)
        except Exception:
            logfire.error(
                "Fireworks embeddings unavailable — falling back to local "
                "Qwen3-0.6B (availability fallback only; recall is degraded "
                "until Fireworks recovers, see fallback_embeddings.py)",
                primary_model=self.primary.model,
                fallback_model=self.fallback.model_name,
            )
            return self.fallback.embed_query(text)


@lru_cache
def get_dense_embeddings() -> ResilientDenseEmbeddings:
    """Cached singleton — build the resilient dense embedder once per process."""
    primary = FireworksQwen3Embeddings(
        model=settings.fireworks_embedding_model,
        dimensions=settings.embedding_dimensions,
    )
    fallback = LocalQwen3FallbackEmbeddings(
        model_name=settings.fallback_embedding_model,
        dimensions=settings.embedding_dimensions,
    )
    return ResilientDenseEmbeddings(primary=primary, fallback=fallback)

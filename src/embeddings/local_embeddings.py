"""
Dense embeddings via a quantized Qwen3-Embedding-0.6B ONNX model (the
`qwen3-embed` package) — runs on CPU, no API key, no network call.

Why local-only:
    Every embed call — ingestion AND live retrieval — used to go to
    Fireworks (qwen3-embedding-8b). That's a network dependency: an
    outage, rate limit, or bad API key failed every embed call outright.
    Running everything through this local ONNX model instead removes that
    dependency entirely — there's no external service to be down, and
    (per bench results) it's also ~25x faster per call, since it's a CPU
    forward pass instead of an API round-trip.

    This only works correctly because it's used consistently everywhere:
    ingestion and querying both embed with this same model, so both sides
    of every cosine-similarity comparison live in the same embedding
    space. (Mixing two different embedding models across that boundary —
    e.g. querying with one model against a collection indexed by another —
    is a well-documented way to collapse retrieval quality even when both
    models are individually fine; a from-scratch collection built by this
    model doesn't have that problem.)

    The ONNX model is lazy-loaded via `cached_property`: importing this
    module, and even constructing `LocalQwen3Embeddings`, does not pull
    the model weights or touch the ONNX runtime. They only load on the
    first actual embed call. The very first call on a fresh machine also
    downloads the model from Hugging Face (one-time, then cached).
"""

from functools import cached_property, lru_cache

from langchain_core.embeddings import Embeddings

from src.config import get_settings


class LocalQwen3Embeddings(Embeddings):
    """Local ONNX Qwen3-Embedding-0.6B — the sole dense embedder for this app."""

    def __init__(self, model_name: str, dimensions: int):
        self.model_name = model_name
        self.dimensions = dimensions

    @cached_property
    def _model(self):
        # Imported here, not at module level, so `qwen3-embed` (and the
        # ONNX runtime it pulls in) only loads once actually needed.
        from qwen3_embed import TextEmbedding

        return TextEmbedding(model_name=self.model_name)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [vec.tolist() for vec in self._model.embed(texts, dim=self.dimensions)]

    def embed_query(self, text: str) -> list[float]:
        """
        Embed a single query string.

        Delegates to embed_documents to keep a single code path for both —
        no separate query-side logic to drift out of sync.
        """
        return self.embed_documents([text])[0]


@lru_cache
def get_dense_embeddings() -> LocalQwen3Embeddings:
    """Cached singleton — build the local dense embedder once per process."""
    settings = get_settings()
    return LocalQwen3Embeddings(
        model_name=settings.embedding_model,
        dimensions=settings.embedding_dimensions,
    )

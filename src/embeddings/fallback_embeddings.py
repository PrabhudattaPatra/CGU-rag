"""
Local fallback dense embeddings via a quantized Qwen3-Embedding-0.6B ONNX
model (the `qwen3-embed` package) — runs on CPU, no API key needed.

Why this file exists:
    The primary dense embedder (`FireworksQwen3Embeddings`) is a network
    call to Fireworks. If Fireworks is down, rate-limited, or the API key
    is bad, every embed call — ingestion AND live retrieval — fails
    outright. `ResilientDenseEmbeddings` (see `resilient_embeddings.py`)
    needs something to fall back to that has zero dependency on Fireworks
    being reachable at all, which rules out just calling a smaller
    Fireworks-hosted model.

    IMPORTANT CAVEAT — this is an availability fallback, not a
    quality-preserving one. `my_documents` in Qdrant is indexed with
    vectors from qwen3-embedding-8b. This 0.6B model is a *different*
    model with a *different* embedding space — even though both happen
    to output 1024-dim vectors, a 0.6B query vector is not reliably
    comparable to an 8B document vector via cosine similarity. Expect
    degraded (not equivalent) recall while this path is active. It
    exists so the app degrades gracefully instead of hard-failing during
    a Fireworks outage, not so it can quietly become the new normal —
    `ResilientDenseEmbeddings` logs every fallback use so an extended
    outage stays visible.

    The ONNX model is lazy-loaded via `cached_property`: importing this
    module, and even constructing `LocalQwen3FallbackEmbeddings`, does
    not pull the model weights or touch the ONNX runtime. They only load
    on the first actual embed call, so normal operation (Fireworks
    healthy) never pays that cost.
"""

from functools import cached_property

from langchain_core.embeddings import Embeddings


class LocalQwen3FallbackEmbeddings(Embeddings):
    """Local ONNX Qwen3-Embedding-0.6B — used only when Fireworks is down."""

    def __init__(self, model_name: str, dimensions: int):
        self.model_name = model_name
        self.dimensions = dimensions

    @cached_property
    def _model(self):
        # Imported here, not at module level, so `qwen3-embed` (and the
        # ONNX runtime it pulls in) never loads unless the fallback path
        # actually fires.
        from qwen3_embed import TextEmbedding

        return TextEmbedding(model_name=self.model_name)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [vec.tolist() for vec in self._model.embed(texts, dim=self.dimensions)]

    def embed_query(self, text: str) -> list[float]:
        """
        Embed a single query string.

        Delegates to embed_documents, same reasoning as
        FireworksQwen3Embeddings.embed_query: keeps the (already
        approximate) fallback path symmetric with the primary embedder
        instead of introducing a second, unverified code path.
        """
        return self.embed_documents([text])[0]

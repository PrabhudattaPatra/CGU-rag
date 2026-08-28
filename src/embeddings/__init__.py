"""
Embeddings package: dense (local Qwen3-0.6B ONNX) + sparse (local BM25).

Both are exposed as cached factory functions (`get_dense_embeddings`,
`get_sparse_embeddings`), not raw instances — always call the function,
don't instantiate the classes directly elsewhere in the codebase, or
you'll lose the single-instance-per-process guarantee.

Both run entirely locally: no API key, no network call, no external
service that can be down. See `local_embeddings.py` for why dense
embeddings moved off Fireworks.
"""

from src.embeddings.local_embeddings import get_dense_embeddings
from src.embeddings.sparse_embeddings import get_sparse_embeddings

__all__ = ["get_dense_embeddings", "get_sparse_embeddings"]

"""
Embeddings package: dense (Fireworks Qwen3, with a local fallback) + sparse
(local BM25).

Both are exposed as cached factory functions (`get_dense_embeddings`,
`get_sparse_embeddings`), not raw instances — always call the function,
don't instantiate the classes directly elsewhere in the codebase, or
you'll lose the single-instance-per-process guarantee.

`get_dense_embeddings()` returns a `ResilientDenseEmbeddings`: Fireworks
qwen3-embedding-8b first, falling back to a local Qwen3-Embedding-0.6B ONNX
model only if Fireworks is unreachable (see `resilient_embeddings.py` and
`fallback_embeddings.py` for why that fallback trades recall for uptime).
"""

from src.embeddings.resilient_embeddings import get_dense_embeddings
from src.embeddings.sparse_embeddings import get_sparse_embeddings

__all__ = ["get_dense_embeddings", "get_sparse_embeddings"]
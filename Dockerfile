# CGU RAG API — container image for Google Cloud Run.
#
# Everything the agent talks to (Qdrant, Redis, Postgres, Gemini, Cohere,
# Groq, Portkey, Logfire) is an external managed service reached by URL +
# API key (src/config.py) — this image only needs to run the FastAPI app
# itself plus the two local, CPU-only embedding models. See DEPLOY.md.

FROM python:3.13-slim

# uv: fast, reproducible installs from the committed uv.lock.
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

WORKDIR /app

# Copy dependency manifests first so this layer is cached across builds
# that only change application code, not dependencies.
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev

# Now the actual application code and the small local assets it serves.
COPY src/ src/
COPY api/ api/
COPY scripts/ scripts/
COPY config/ config/
COPY images/ images/
COPY data/ data/

# Pre-warm both local embedding models (dense Qwen3-0.6B ONNX + sparse
# BM25) at build time so their weights are baked into this image layer.
# Both are lazy-loaded and otherwise download from Hugging Face on the
# first real embed call (src/embeddings/local_embeddings.py,
# sparse_embeddings.py) — without this, every fresh Cloud Run instance
# would pay that download cost (and depend on live HF access) on its
# first request instead of at build time.
#
# Deliberately bypasses src.embeddings/src.config here: that module chain
# calls get_settings() at import time (src/embeddings/sparse_embeddings.py),
# which requires every required .env field (QDRANT_URL, DATABASE_URL,
# etc.) to validate -- fields this build stage has no business needing and
# .dockerignore deliberately keeps out of the image (.env is never baked
# in). Instantiating the two underlying model classes directly warms the
# exact same on-disk cache the app's lazy-loaded singletons read from at
# runtime, without needing any secrets present at build time. Model names
# match the defaults in src/config.py -- if EMBEDDING_MODEL or
# SPARSE_EMBEDDING_MODEL is ever overridden at deploy time, update these too.
RUN uv run python -c "\
from qwen3_embed import TextEmbedding; \
TextEmbedding(model_name='n24q02m/Qwen3-Embedding-0.6B-ONNX').embed(['warmup'], dim=1024); \
from fastembed import SparseTextEmbedding; \
list(SparseTextEmbedding(model_name='Qdrant/bm25').embed(['warmup']))"

EXPOSE 8000

# Reuses the existing entrypoint as-is: binds 0.0.0.0:8000, and its
# Windows-only event-loop branch (scripts/run_api.py) is a no-op here —
# on Linux it falls straight through to uvicorn's normal Server.run().
CMD ["uv", "run", "python", "-m", "scripts.run_api"]

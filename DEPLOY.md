# Deploying to Google Cloud Run

The API (`api/main.py`) is a stateless FastAPI container — every stateful
dependency it uses (Qdrant, Redis, Postgres, Gemini, Cohere, Groq,
Portkey, Logfire) is already an external managed service reached by URL +
API key (`src/config.py`), already confirmed reachable from outside your
machine (Redis on Redis Cloud, Postgres on Neon). This just builds and
runs the container — nothing to provision.

## Prerequisites

- A Google Cloud project with billing enabled, and the [`gcloud` CLI](https://cloud.google.com/sdk/docs/install) installed and authenticated (`gcloud auth login`).
- Your filled-in `.env` values on hand (for `env.yaml`, below).

## 1. One-time project setup

```bash
gcloud config set project PROJECT_ID
gcloud services enable run.googleapis.com artifactregistry.googleapis.com cloudbuild.googleapis.com

# Artifact Registry repo to hold the built image (one-time)
gcloud artifacts repositories create cgu-rag --repository-format=docker --location=REGION
```

Pick a `REGION` close to your users, e.g. `asia-south1` (Mumbai) or
`us-central1`. Use the same region for every command below.

## 2. Fill in your secrets

```bash
cp env.yaml.example env.yaml
```

Edit `env.yaml` with the real values from your `.env` (`QDRANT_URL`,
`QDRANT_API_KEY`, `REDIS_URL`, `DATABASE_URL`, `GOOGLE_API_KEY`,
`COHERE_API_KEY`, `GROQ_API_KEY`, `PORTKEY_API_KEY`, `LOGFIRE_TOKEN`).
`env.yaml` is gitignored — never commit it filled in.

## 3. Build and push the image

No local Docker install needed — Cloud Build does it remotely:

```bash
gcloud builds submit --tag REGION-docker.pkg.dev/PROJECT_ID/cgu-rag/api
```

(Optional local sanity check first, if you do have Docker Desktop:
`docker build -t cgu-rag-api . && docker run -p 8000:8000 --env-file .env cgu-rag-api`,
then `curl http://localhost:8000/api/health`.)

## 4. Deploy

```bash
gcloud run deploy cgu-rag-api \
  --image REGION-docker.pkg.dev/PROJECT_ID/cgu-rag/api \
  --region REGION \
  --port 8000 \
  --memory 2Gi --cpu 2 \
  --min-instances 0 \
  --allow-unauthenticated \
  --set-env-vars-file env.yaml
```

Notes on the flags:
- `--memory 2Gi --cpu 2`: the local ONNX embedding model + NeMo
  Guardrails + LangGraph is more than a trivial API — start here and
  tune down after watching real memory usage in Cloud Run's metrics.
- `--min-instances 0`: scales to zero between requests (cheapest for low
  traffic). A cold-started instance still needs to load the guardrails
  config and embedding models into memory (a few seconds, per this
  session's local timing — the model *download* itself is already baked
  into the image, see the `Dockerfile`). Set `--min-instances 1` instead
  if you want to avoid that cold-start latency and don't mind the
  always-on cost.
- `--allow-unauthenticated`: makes the API publicly reachable, matching
  how the standalone frontend calls it today (no auth layer exists yet
  in `api/main.py`). Drop this and use IAM/Cloud Run auth instead if you
  want to restrict access.
- Prefer `--set-secrets` over `--set-env-vars-file` for the API keys once
  you're past initial setup — it reads from Secret Manager instead of
  plain env vars. Not required to get this working the first time.

## 5. Verify

```bash
curl https://<service-url>/api/health
# {"status":"ok"}
```

Then send one real chat message (replace `<service-url>`):

```bash
curl -N -X POST https://<service-url>/api/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "What is the M.Tech fee per semester?"}'
```

You should see streamed `data: {"type":"token",...}` frames followed by a
final `data: {"type":"done",...}` frame with the full reply.

## After deploying: wiring up the frontend

- `api/main.py`'s `FRONTEND_ORIGINS` CORS allow-list only has
  `http://localhost:5500` right now — add your deployed frontend's real
  origin there (redeploy after editing), or its requests will be blocked
  by CORS.
- `frontend/index.html`'s `API_BASE` (currently `http://localhost:8000`)
  needs to point at `<service-url>` from step 4.
- Hosting the frontend itself (one static HTML file) is a separate,
  simpler step — e.g. Firebase Hosting or a Cloud Storage bucket + CDN —
  not covered here.

## Updating the deployed service later

Re-run steps 3 and 4 (same image tag is fine — Cloud Run always deploys
whatever you just pushed as a new revision):

```bash
gcloud builds submit --tag REGION-docker.pkg.dev/PROJECT_ID/cgu-rag/api
gcloud run deploy cgu-rag-api --image REGION-docker.pkg.dev/PROJECT_ID/cgu-rag/api --region REGION
```

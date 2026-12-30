<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11-blue?style=flat-square&logo=python" alt="Python">
  <img src="https://img.shields.io/badge/FastAPI-Backend-009688?style=flat-square&logo=fastapi" alt="FastAPI">
  <img src="https://img.shields.io/badge/Flask-Frontend-black?style=flat-square&logo=flask" alt="Flask">
  <img src="https://img.shields.io/badge/Qdrant-Hybrid%20Search-DC244C?style=flat-square" alt="Qdrant">
  <img src="https://img.shields.io/badge/LiteLLM-One%20Gateway-6c47ff?style=flat-square" alt="LiteLLM">
  <img src="https://img.shields.io/badge/LangChain-ReAct%20Agent-1C3C3C?style=flat-square&logo=langchain" alt="LangChain">
  <img src="https://img.shields.io/badge/HuggingFace-MiniLM%20%2B%20Cross--Encoder-FFD21E?style=flat-square&logo=huggingface" alt="HuggingFace">
  <img src="https://img.shields.io/badge/Twilio-Optional%20Voice-F22F46?style=flat-square&logo=twilio" alt="Twilio">
</p>

# Vexigent Platform

[![CI](https://github.com/AhmedAslam28/Vexigent---Hybrid-RAG/actions/workflows/ci.yml/badge.svg)](https://github.com/AhmedAslam28/Vexigent---Hybrid-RAG/actions/workflows/ci.yml)
![Status](https://img.shields.io/badge/Status-Continuously%20Updated-00e5ff?style=for-the-badge)

<p align="center">
  <img src="assets/NEWFLOGO1.png" alt="Vexigent logo" width="400">
</p>

**Multimodal document-intelligence platform with hybrid retrieval, per-user isolation and optional voice support.**
Upload PDFs, Word/text files, images, audio and video → ask questions in chat (single-shot RAG or a ReAct agent) → optionally get a phone call from an AI support agent.

Built by **Ahmed Aslam**

▶️ **Watch Full Demo Vexigent v1**

<a href="https://youtu.be/GUrISrwrRaA">
  <img src="https://img.shields.io/badge/Watch%20on%20YouTube-FF0000?style=for-the-badge&logo=youtube&logoColor=white">
</a>

---

## What "Hybrid" means here

**Hybrid = dense + lexical retrieval fused with Reciprocal Rank Fusion (RRF).**

* **Dense**: `all-MiniLM-L6-v2` sentence embeddings (cosine) — finds paraphrases.
* **Lexical**: BM25 over hashed terms, stored as Qdrant sparse vectors with the IDF
  modifier — finds exact identifiers, codes and names (`ZV-338`, `CVE-2031-55102`).
* **RRF**: `score(d) = Σ 1 / (60 + rank_d)` over both ranked lists.
* **Rerank** (on by default): the top 30 fused candidates are re-scored by the
  `ms-marco-MiniLM-L-6-v2` cross-encoder.

Everything above runs locally on open models. The only paid dependency is **one LLM key**.

---

## One key

All LLM calls (chat answers, the ReAct agent, query rewriting, image and video-frame
captioning, video narrative stitching, the voice agent) go through one gateway,
[`backend/llm_gateway.py`](backend/llm_gateway.py), built on [LiteLLM](https://docs.litellm.ai).
A model is just a string:

```env
OPENAI_API_KEY=sk-...
LLM_MODEL=openai/gpt-6-luna
VISION_MODEL=openai/gpt-6-luna
LLM_REASONING_EFFORT=none        # reasoning models take an effort level, not temperature
```

Want several vendors behind one key? Use OpenRouter: `OPENROUTER_API_KEY` +
`LLM_MODEL=openrouter/<vendor>/<model>` and list the options in `LLM_MODEL_CHOICES`. Fully local?
`LLM_MODEL=ollama/llama3.1` + `LLM_API_BASE=http://localhost:11434`.
Users pick from `LLM_MODEL_CHOICES` in the UI; keys never leave the server.

The vector store (Qdrant) is self-hosted or embedded, so it needs no key either.
Twilio is only needed for the optional voice add-on.

---

## Architecture

```mermaid
flowchart LR
    U[Browser] -->|session cookie| FE[Flask UI<br/>frontend/]
    FE -->|Bearer JWT| API[FastAPI<br/>backend/main.py]

    subgraph Backend
      API --> AUTH[auth.py<br/>JWT → tenant_id]
      API -->|BackgroundTasks| ING[Ingestion<br/>loaders · Whisper · vision]
      ING --> CH[Sentence/token-aware chunking]
      CH --> EMB[MiniLM dense + BM25 sparse]
      API --> RET[retrieve&#40;tenant_id&#41;]
      RET --> RRF[RRF fusion] --> RR[Cross-encoder rerank]
      API --> AG[ReAct agent<br/>tenant-bound tools]
      API --> GW[llm_gateway.py<br/>LiteLLM]
      ING --> GW
      AG --> GW
      META[(SQLite<br/>users · files)]
    end

    EMB --> Q[(Qdrant<br/>1 collection<br/>dense + bm25 vectors)]
    RET --> Q
    GW --> LLM[(Any LLM provider<br/>ONE key)]

    subgraph Optional
      V[voice/twilio_server.py] --> RET
      V --> GW
      TW[Twilio] -->|signed webhooks| V
    end
```

Key properties:

* **Real tenant isolation.** Login returns a server-signed JWT. A FastAPI dependency
  turns it into `tenant_id`; every Qdrant search, scroll, count and delete filters on
  `tenant_id` server-side, and the agent's tools are closures bound to one tenant.
  The client can't pass a namespace and there is no shared fallback index.
* **One collection.** Every chunk of every modality lives in one Qdrant collection
  with payload `tenant_id, modality, file_id, filename, text, page / timestamps`.
  File listings come from a small SQLite `files` table.
* **Background ingestion** with per-file status (`queued → parsing → chunking →
  indexing → indexed | error`) and a bounded worker semaphore. Uploaded files and
  extracted video frames are deleted after indexing.
* **Errors are errors.** Provider failures return HTTP 502, never an answer string
  with `success: true`.

### Project structure

```
backend/
  main.py          FastAPI routes (auth, upload, query, agent, files, reset)
  auth.py          werkzeug password hashing, PyJWT tokens, tenant dependency
  db.py            SQLite: users + per-tenant file records / upload status
  llm_gateway.py   the single LiteLLM gateway (chat, JSON, vision, agent model)
  llm_service.py   hybrid_rag_query + LangChain ReAct agent
  rag_service.py   MiniLM embeddings, Qdrant hybrid store, chunking, rerank, agent tools
  hybrid.py        BM25 sparse vectors + Reciprocal Rank Fusion
  loaders.py       per-extension loaders (PDF, DOCX, TXT/MD/JSON, CSV, HTML)
  media_utils.py   Whisper transcription, vision captions, video frames
  security.py      SSRF-safe fetcher, upload sanitisation
  config.py        env vars, domain prompts, model catalogue
frontend/
  app.py           Flask proxy + auth session
  templates/       auth.html, index.html
  static/          css/, js/app.js, img/
voice/             OPTIONAL Twilio voice server + knowledge-base indexer
eval/              retrieval benchmark (corpus, labelled questions, results)
tests/             offline pytest suite
```

---

## Retrieval evaluation

`eval/run_eval.py` ingests a 24-document synthetic corpus and scores 50 labelled
questions (25 identifier-style, 25 paraphrased). No LLM is involved. Full
details and caveats: [eval/README.md](eval/README.md).

| Retriever | Recall@1 | Recall@3 | Recall@5 | MRR |
|---|---|---|---|---|
| dense (MiniLM) | 0.960 | 1.000 | 1.000 | 0.980 |
| BM25 | 0.820 | 0.920 | 0.940 | 0.871 |
| hybrid (RRF) | 0.900 | 0.980 | 0.980 | 0.942 |
| hybrid + rerank (default) | **1.000** | **1.000** | **1.000** | **1.000** |

The honest summary: on this small, topically distinct corpus dense retrieval is already
near the ceiling, and plain RRF costs a few top-1 hits on paraphrased questions while
fixing identifier lookups. The cross-encoder reranker recovers both, which is why it is
on by default. The corpus is small, so treat this as a regression harness, not a
real-world accuracy claim.

---

## Quick start (Docker)

```bash
cp .env.example .env
# set OPENROUTER_API_KEY (or another provider key + LLM_MODEL), JWT_SECRET and SECRET_KEY
docker compose up --build
```

* UI: http://localhost:7860 · API docs: http://localhost:8000/docs
* Services: `qdrant`, `backend`, `frontend`. Data persists in named volumes.
* Optional voice server: `docker compose --profile voice up --build`

## Local development

```bash
python -m venv venv && source venv/bin/activate      # Windows: venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu   # or your CUDA build
pip install -r requirements-dev.txt
cp .env.example .env                                 # add your one LLM key

cd backend && uvicorn main:app --reload               # http://127.0.0.1:8000
cd frontend && python app.py                          # http://127.0.0.1:7860
```

Without `QDRANT_URL`, Qdrant runs embedded under `./data/qdrant` (single process only;
use a Qdrant server when running the voice add-on alongside the API).
Audio/video need `ffmpeg` on the PATH.

## Tests

```bash
pytest -q
```

Fully offline: in-memory Qdrant, temp SQLite, and mocked LiteLLM/Twilio. Covers tenant
isolation (API routes and agent tools), hybrid vs dense on a rare keyword with the real
MiniLM model, RRF maths, SSRF guard, upload sanitisation, Twilio signature validation and
`/make-call` auth, gateway routing and error propagation, per-extension loaders, a full
scripted ReAct loop, and app boot for both the API and the UI. CI runs `ruff` and `pytest`.

---

## Using the platform

1. Register / sign in at http://localhost:7860.
2. **Upload** files (PDF, DOCX, TXT, MD, CSV, JSON, images, audio, video) or index a **web URL**.
   * Images and video frames are captioned by `VISION_MODEL`; audio is transcribed by Whisper
     with `[MM:SS]` timestamps; video gets both plus a stitched scene narrative.
3. Pick a model and a **domain** (Legal, Medical, Finance, Code, ...), which injects an expert
   system prompt into the same general model.
4. Ask questions. **Agent mode** runs a LangChain ReAct loop over six tenant-bound tools
   (`search_documents`, `search_images`, `search_audio`, `search_video`,
   `count_and_list_files`, `list_indexed_content`).
5. Settings → Retrieval: top-K, reranker (default on), query rewriter, content types.
6. **Reset DB** deletes only *your* documents.

## API reference

All routes except `/auth/register`, `/auth/login`, `/models/` and `/health/` need
`Authorization: Bearer <token>`.

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/auth/register` · `/auth/login` | Returns user + `access_token` |
| `GET` | `/auth/me` | Current user (from the token) |
| `POST` | `/upload/` | Upload files (allowlisted extensions, `MAX_UPLOAD_MB`), indexed in background |
| `GET` | `/upload-status/{upload_id}` | Ingestion stage for one of your files |
| `POST` | `/website/` | Index a public URL (SSRF-guarded), in background |
| `POST` | `/s3/` | Admin only (`ADMIN_EMAILS`): index an S3 prefix with the server's AWS creds |
| `POST` | `/query/` | Hybrid RAG answer |
| `POST` | `/query-agent/` | ReAct agent answer |
| `GET` | `/db-files/` | Your indexed files |
| `DELETE` | `/files/{file_id}` | Delete one of your files and its chunks |
| `POST` | `/reset/` | Delete all of your documents |
| `GET` | `/sessions/{id}/logs` · `/sessions/{id}/topics` | Your session logs / topics |
| `GET` | `/models/` · `/health/` · `/config-check/` | Model catalogue, health, config |

Removed for security: `/directory/` (read arbitrary server paths) and `/gdrive/`
(credentials path from the client). The `/query-enhanced/` and `/query-topic/` aliases were
removed (use `/query/`).

## Voice call support (optional)

`voice/twilio_server.py` answers calls from the **same hybrid retrieval** over a support
tenant (`SUPPORT_TENANT_ID`). Index its knowledge base with
`python voice/setup_assistant.py faq.docx troubleshooting.md ...`.

* Every Twilio webhook is validated with `X-Twilio-Signature` (`RequestValidator`).
* `/make-call` requires `VOICE_ADMIN_TOKEN` (the UI proxies it server-side), honours
  `CALL_ALLOWED_PREFIXES` and a per-number/global hourly rate limit.
* The model returns structured `{"answer", "escalate"}` JSON; callers saying "agent" /
  "human" are transferred immediately; provider failures escalate.
* Set the Twilio number's voice webhook to `https://<PUBLIC_URL>/voice-welcome` (POST).

## Deployment notes

* Set `JWT_SECRET`, `SECRET_KEY` and `SESSION_COOKIE_SECURE=true`, and serve behind HTTPS.
* Put a request-size limit on the reverse proxy that matches `MAX_UPLOAD_MB`.
* Use a Qdrant server (`QDRANT_URL`) in production; back up the `qdrant_data` and `app_data` volumes.
* Restrict outbound network access from the backend if you enable URL ingestion.

## Troubleshooting

* **Queries return 502** — the LLM key for `LLM_MODEL` is missing or invalid (`/config-check/` shows `llm_configured`).
* **Audio/video fail** — install `ffmpeg`.
* **"Session expired"** — tokens last `JWT_TTL_HOURS`; sign in again. With no `JWT_SECRET` set, tokens reset on every restart.
* **Qdrant "already accessed by another instance"** — embedded mode is single-process; use `QDRANT_URL`.

### Roadmap

- [ ] **Domain-based live data comparative response** — for Finance, Legal and Medical domains, pull live external data and compare it with uploaded documents in one answer
- [ ] **Natural-sounding conversational voice** — neural TTS with tone shifting based on sentiment
- [ ] **SMS fallback on call silence** — send an SMS recap when a caller drops after unanswered prompts
- [ ] **Multi-language call support** — detect the caller's language and switch voice and response language
- [ ] **Call transcripts → vector store** — make call history queryable like any other document
- [ ] **Streaming answers** and per-user rate limits on the query endpoints

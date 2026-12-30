"""
main.py — FastAPI application: routes only.

All business logic lives in the service modules:
  config.py      → env vars, constants, domain prompts, model catalogue
  auth.py        → password hashing, JWT tokens, tenant dependency
  db.py          → SQLite users + per-tenant file records
  llm_gateway.py → the single LiteLLM gateway for every LLM call
  llm_service.py → hybrid_rag_query, run_langchain_agent
  rag_service.py → embeddings, Qdrant hybrid store, chunking, retrieval
  media_utils.py → image / audio / video processing
  loaders.py     → per-extension document loaders
  security.py    → SSRF guard, upload sanitisation

Every data route depends on `get_current_user`, and the tenant used for
retrieval, listing and deletion comes from the signed token only.

Routes are plain `def` on purpose: they make blocking calls (LLM, Qdrant,
Whisper) and FastAPI runs plain functions in its threadpool.
"""

import logging
import os
import threading
import uuid
from collections import deque
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Any, Dict, List, Optional

from fastapi import BackgroundTasks, Depends, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from langchain_core.documents import Document
from pydantic import BaseModel, Field

import db
import rag_service
from auth import (
    CurrentUser, authenticate, get_current_user, issue_token,
    register_user, require_admin, user_payload,
)
from config import (
    ALLOWED_EXTENSIONS, AVAILABLE_DOMAINS, AWS_ACCESS_KEY, AWS_SECRET_KEY,
    CORS_ORIGINS, INGEST_WORKERS, LLM_MODEL, MAX_UPLOAD_BYTES, QDRANT_PATH,
    QDRANT_URL, UPLOAD_DIR, USE_RERANKER, VISION_MODEL, WEB_FETCH_MAX_BYTES,
    WEB_FETCH_TIMEOUT, model_catalogue,
)
from llm_gateway import LLMError, is_configured
from llm_service import hybrid_rag_query, run_langchain_agent
from loaders import detect_content_type, html_to_documents, load_text_file
from security import (
    FetchError, UnsafeURLError, UploadRejected, check_url,
    safe_display_name, safe_fetch, save_upload,
)

logger = logging.getLogger(__name__)

CONTENT_TYPES = ["text", "image", "audio", "video"]


# ─────────────────────────────────────────────────────────────────────────────
# ENHANCED LOGGER  (per tenant + session, bounded, in memory)
# ─────────────────────────────────────────────────────────────────────────────

class EnhancedLogger:
    MAX_ENTRIES = 200

    def __init__(self):
        self.upload_logs: Dict[tuple, deque] = {}
        self.query_logs:  Dict[tuple, deque] = {}
        self._lock = threading.Lock()

    def _append(self, store: dict, key: tuple, entry: dict):
        with self._lock:
            store.setdefault(key, deque(maxlen=self.MAX_ENTRIES)).append(entry)

    def log_upload(self, tenant_id: str, session_id: str, filename: str, file_type: str, topic: str = None):
        entry = {
            "timestamp":  datetime.now().isoformat(),
            "filename":   filename,
            "file_type":  file_type,
            "topic":      topic,
            "session_id": session_id,
        }
        self._append(self.upload_logs, (tenant_id, session_id), entry)
        logger.info(f"📁 UPLOAD LOG: {filename} ({file_type}) tenant={tenant_id[:10]}")

    def log_query(self, tenant_id: str, session_id: str, query: str, model_used: str, results_count: int):
        entry = {
            "timestamp":     datetime.now().isoformat(),
            "session_id":    session_id,
            "query":         query[:100] + "..." if len(query) > 100 else query,
            "model_used":    model_used,
            "results_count": results_count,
        }
        self._append(self.query_logs, (tenant_id, session_id), entry)
        logger.info(f"🔍 QUERY LOG: model={model_used} results={results_count} tenant={tenant_id[:10]}")

    def get(self, tenant_id: str, session_id: str) -> dict:
        key = (tenant_id, session_id)
        with self._lock:
            return {"uploads": list(self.upload_logs.get(key, [])),
                    "queries": list(self.query_logs.get(key, []))}

    def clear_tenant(self, tenant_id: str):
        with self._lock:
            for store in (self.upload_logs, self.query_logs):
                for key in [k for k in store if k[0] == tenant_id]:
                    del store[key]


enhanced_logger = EnhancedLogger()


# ─────────────────────────────────────────────────────────────────────────────
# FILE STATUS TRACKER  (persisted in the `files` table)
# ─────────────────────────────────────────────────────────────────────────────

class FileStatusTracker:
    STAGES = ["queued", "parsing", "chunking", "indexing", "indexed", "error"]

    def register(self, upload_id: str, tenant_id: str, filename: str, content_type: str,
                 session_id: str = None, topic: str = None, sha256: str = None):
        db.add_file(upload_id, tenant_id, filename, content_type, session_id, topic, sha256)

    def set_stage(self, upload_id: str, stage: str, error: str = None, chunk_count: int = None):
        db.update_file(upload_id, stage=stage, error=error, chunk_count=chunk_count)
        logger.info(f"📊 File status [{upload_id[:8]}] → {stage}" + (f" ({error})" if error else ""))

    def get(self, tenant_id: str, upload_id: str) -> dict:
        rec = db.get_file(tenant_id, upload_id)
        return _file_view(rec) if rec else {}

    def get_session(self, tenant_id: str, session_id: str) -> list:
        return [_file_view(r) for r in db.list_files(tenant_id, session_id=session_id)]


def _file_view(rec: dict) -> dict:
    return {
        "upload_id":    rec["file_id"],
        "file_id":      rec["file_id"],
        "filename":     rec["filename"],
        "content_type": rec["content_type"],
        "session_id":   rec["session_id"],
        "topic":        rec["topic"],
        "stage":        rec["stage"],
        "error":        rec["error"],
        "chunk_count":  rec["chunk_count"],
        "updated_at":   rec["updated_at"],
    }


file_status_tracker = FileStatusTracker()


# ─────────────────────────────────────────────────────────────────────────────
# BACKGROUND INGESTION
# ─────────────────────────────────────────────────────────────────────────────

# BackgroundTasks run in the threadpool; this caps concurrent heavy ingestion
# (Whisper, vision calls, embedding) regardless of how many uploads arrive.
_ingest_slots = threading.BoundedSemaphore(max(1, INGEST_WORKERS))


def _parse_file(path: str, ct: str, display_name: str) -> List[Document]:
    from media_utils import process_audio, process_image, process_video

    if ct == "text":
        return load_text_file(path, display_name)
    if ct == "image":
        return [Document(
            page_content=process_image(path),
            metadata={"source": display_name, "type": "image", "filename": display_name,
                      "origin": "image_upload"},
        )]
    if ct == "audio":
        return process_audio(path, display_name=display_name)
    if ct == "video":
        vr = process_video(path, display_name=display_name)
        vdocs = vr.get("transcript_segments") or ([vr["transcript_doc"]] if vr["transcript_doc"] else [])
        return vdocs + vr["frame_docs"]
    raise ValueError(f"Unsupported content type {ct!r}")


def _index_parsed(docs: List[Document], file_id: str, tenant_id: str, display_name: str,
                  ct: str, topic: str = None, session_id: str = None):
    if not docs:
        raise ValueError("No content could be extracted")
    file_status_tracker.set_stage(file_id, "chunking")
    chunks = rag_service.chunk_documents(docs, ct)
    file_status_tracker.set_stage(file_id, "indexing")
    n = rag_service.index_documents(chunks, tenant_id, file_id, display_name, ct,
                                    topic=topic, session_id=session_id, chunk=False)
    if n == 0:
        raise ValueError("No content could be extracted")
    file_status_tracker.set_stage(file_id, "indexed", chunk_count=n)


def ingest_file_task(path: str, file_id: str, tenant_id: str, display_name: str,
                     ct: str, topic: str = None, session_id: str = None):
    """Parse → chunk → embed → index one uploaded file. Always deletes the temp file."""
    with _ingest_slots:
        try:
            file_status_tracker.set_stage(file_id, "parsing")
            docs = _parse_file(path, ct, display_name)
            _index_parsed(docs, file_id, tenant_id, display_name, ct, topic, session_id)
        except Exception as e:
            logger.exception(f"❌ Ingestion failed for {display_name}")
            file_status_tracker.set_stage(file_id, "error", error=str(e)[:500])
        finally:
            try:
                os.remove(path)
            except OSError:
                pass


def ingest_url_task(url: str, file_id: str, tenant_id: str, session_id: str = None):
    with _ingest_slots:
        try:
            file_status_tracker.set_stage(file_id, "parsing")
            res = safe_fetch(url, timeout=WEB_FETCH_TIMEOUT, max_bytes=WEB_FETCH_MAX_BYTES)
            if "html" not in res.content_type and "text" not in res.content_type:
                raise FetchError(f"Unsupported content type {res.content_type!r}")
            html = res.content.decode("utf-8", errors="replace")
            docs = html_to_documents(html, res.url)
            _index_parsed(docs, file_id, tenant_id, url[:200], "text", session_id=session_id)
        except Exception as e:
            logger.warning(f"❌ Website ingestion failed for {url}: {e}")
            file_status_tracker.set_stage(file_id, "error", error=str(e)[:500])


# ─────────────────────────────────────────────────────────────────────────────
# PYDANTIC MODELS
# ─────────────────────────────────────────────────────────────────────────────

class RegisterRequest(BaseModel):
    username: str
    email:    str
    password: str


class LoginRequest(BaseModel):
    email:    str
    password: str


class HybridQueryRequest(BaseModel):
    query:              str
    session_id:         Optional[str]  = None
    model_name:         Optional[str]  = None    # must be in LLM_MODEL_CHOICES, else default
    domain:             str            = "General"
    top_k:              int            = Field(8, ge=1, le=20)
    use_reranker:       Optional[bool] = None    # None → USE_RERANKER env default
    use_query_rewriter: bool           = False
    content_types:      List[str]      = Field(default_factory=lambda: list(CONTENT_TYPES))


class QueryResponse(BaseModel):
    answer:      str
    explanation: str
    success:     bool


class ProcessResponse(BaseModel):
    status:     str
    success:    bool
    session_id: Optional[str] = None
    upload_ids: List[str]     = []
    warnings:   List[str]     = []


class WebsiteRequest(BaseModel):
    session_id: Optional[str] = None
    url:        str


class S3Request(BaseModel):
    session_id:  Optional[str] = None
    bucket_name: str
    prefix:      Optional[str] = ""


# ─────────────────────────────────────────────────────────────────────────────
# FASTAPI APP
# ─────────────────────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(_app: FastAPI):
    logger.info("🚀 Vexigent API starting up...")
    os.makedirs(UPLOAD_DIR, exist_ok=True)
    db.init_db()
    rag_service.get_client()   # connects and creates the collection if needed
    if not is_configured():
        logger.warning(f"⚠️ No API key found for LLM_MODEL={LLM_MODEL}; queries will fail until one is set")
    yield


app = FastAPI(title="Vexigent — Hybrid RAG API", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS, allow_credentials=False,
    allow_methods=["GET", "POST", "DELETE"], allow_headers=["Authorization", "Content-Type"],
)


# ── Auth routes ───────────────────────────────────────────────────────────────

@app.post("/auth/register")
def auth_register(req: RegisterRequest):
    user = register_user(req.username, req.email, req.password)
    logger.info("✅ Registered user %s", user.user_id[:8])
    return user_payload(user, issue_token(user))


@app.post("/auth/login")
def auth_login(req: LoginRequest):
    if not req.email or not req.password:
        raise HTTPException(status_code=400, detail="email and password are required")
    user = authenticate(req.email, req.password)
    logger.info("✅ Login user %s", user.user_id[:8])
    return user_payload(user, issue_token(user))


@app.get("/auth/me")
def auth_me(user: CurrentUser = Depends(get_current_user)):
    return user_payload(user)


# ── Model / config routes ─────────────────────────────────────────────────────

@app.get("/models/")
def get_available_models():
    return {
        "providers":     model_catalogue(),
        "default_model": LLM_MODEL,
        "domains":       AVAILABLE_DOMAINS,
        "architecture":  "hybrid_prompt_rag_tool",
    }


@app.get("/health/")
def health_check():
    return {"status": "healthy", "architecture": "hybrid_prompt_rag_tool"}


@app.get("/config-check/")
def check_configuration(user: CurrentUser = Depends(get_current_user)):
    try:
        import torch
        cuda = torch.cuda.is_available()
    except Exception:
        cuda = False
    return {
        "llm_model":        LLM_MODEL,
        "vision_model":     VISION_MODEL,
        "llm_configured":   is_configured(),
        "vector_store":     "qdrant-server" if QDRANT_URL else ("qdrant-memory" if QDRANT_PATH == ":memory:" else "qdrant-embedded"),
        "retrieval":        "hybrid (dense MiniLM + BM25, RRF)",
        "reranker_default": USE_RERANKER,
        "cuda_available":   cuda,
        "agent_framework":  "langchain_react_agent_executor",
        "agent_tools":      ["search_images", "search_audio", "search_video",
                             "search_documents", "count_and_list_files", "list_indexed_content"],
        "domains":          AVAILABLE_DOMAINS,
    }


# ── Upload routes ─────────────────────────────────────────────────────────────

@app.post("/upload/", response_model=ProcessResponse)
def upload_files(
    background_tasks: BackgroundTasks,
    files:      List[UploadFile] = File(...),
    session_id: Optional[str]    = Form(None),
    topic:      Optional[str]    = Form(None),
    overwrite:  bool             = Form(False),
    user:       CurrentUser      = Depends(get_current_user),
):
    session_id = session_id or str(uuid.uuid4())
    upload_ids: List[str] = []
    warnings:   List[str] = []
    first_rejection: Optional[UploadRejected] = None

    for file in files:
        display_name = safe_display_name(file.filename)
        try:
            path, sha256, _size = save_upload(file.file, file.filename, UPLOAD_DIR,
                                              ALLOWED_EXTENSIONS, MAX_UPLOAD_BYTES)
        except UploadRejected as e:
            first_rejection = first_rejection or e
            warnings.append(f"{display_name}: {e}")
            continue

        existing = db.find_by_hash(user.tenant_id, sha256)
        if existing and not overwrite:
            os.remove(path)
            warnings.append(f"{display_name} already exists")
            continue
        for old in existing:   # overwrite → replace the previous copy, don't duplicate it
            rag_service.delete_file_vectors(user.tenant_id, old["file_id"])
            db.delete_file(user.tenant_id, old["file_id"])

        ct = detect_content_type(path)
        file_id = str(uuid.uuid4())
        file_status_tracker.register(file_id, user.tenant_id, display_name, ct,
                                     session_id=session_id, topic=topic, sha256=sha256)
        enhanced_logger.log_upload(user.tenant_id, session_id, display_name, ct, topic)
        background_tasks.add_task(ingest_file_task, path, file_id, user.tenant_id,
                                  display_name, ct, topic, session_id)
        upload_ids.append(file_id)

    if not upload_ids:
        if first_rejection is not None:
            raise HTTPException(status_code=first_rejection.status_code, detail="; ".join(warnings))
        return {"status": f"All files already exist. {'; '.join(warnings)}", "success": False,
                "session_id": session_id, "warnings": warnings}

    msg = f"Uploaded {len(upload_ids)} files. Processing in background."
    if topic:    msg += f" Topic: {topic}"
    if warnings: msg += f" Warnings: {'; '.join(warnings)}"
    return {"status": msg, "success": True, "session_id": session_id,
            "upload_ids": upload_ids, "warnings": warnings}


@app.get("/upload-status/{upload_id}")
def get_upload_status(upload_id: str, user: CurrentUser = Depends(get_current_user)):
    record = file_status_tracker.get(user.tenant_id, upload_id)
    if not record:
        raise HTTPException(status_code=404, detail="upload_id not found")
    return record


@app.get("/upload-status-session/{session_id}")
def get_session_upload_statuses(session_id: str, user: CurrentUser = Depends(get_current_user)):
    return {"files": file_status_tracker.get_session(user.tenant_id, session_id)}


# ── Source-specific ingestion routes ──────────────────────────────────────────
# /directory/ and /gdrive/ were removed: they read server paths / credential
# files chosen by the client. Uploads, URLs and (admin-only) S3 remain.

@app.post("/website/", response_model=ProcessResponse)
def process_website_endpoint(request: WebsiteRequest, background_tasks: BackgroundTasks,
                             user: CurrentUser = Depends(get_current_user)):
    session_id = request.session_id or str(uuid.uuid4())
    url = request.url.strip()
    try:
        check_url(url)
    except UnsafeURLError as e:
        raise HTTPException(status_code=400, detail=f"URL rejected: {e}")
    file_id = str(uuid.uuid4())
    file_status_tracker.register(file_id, user.tenant_id, url[:200], "text", session_id=session_id)
    background_tasks.add_task(ingest_url_task, url, file_id, user.tenant_id, session_id)
    return {"status": f"Fetching {url} in background.", "success": True,
            "session_id": session_id, "upload_ids": [file_id]}


@app.post("/s3/", response_model=ProcessResponse)
def process_s3_endpoint(request: S3Request, user: CurrentUser = Depends(require_admin)):
    """Admin only: uses the SERVER's AWS credentials, so it must not be open to every user."""
    session_id = request.session_id or str(uuid.uuid4())
    try:
        import boto3
        from langchain_community.document_loaders import S3DirectoryLoader
        boto_session = boto3.Session(aws_access_key_id=AWS_ACCESS_KEY, aws_secret_access_key=AWS_SECRET_KEY)
        loader = S3DirectoryLoader(bucket=request.bucket_name, prefix=request.prefix,
                                   boto3_session=boto_session)
        documents = loader.load()
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"S3 error: {e}")
    file_id = str(uuid.uuid4())
    name = f"s3://{request.bucket_name}/{request.prefix or ''}"
    file_status_tracker.register(file_id, user.tenant_id, name, "text", session_id=session_id)
    try:
        _index_parsed(documents, file_id, user.tenant_id, name, "text", session_id=session_id)
    except Exception as e:
        file_status_tracker.set_stage(file_id, "error", error=str(e)[:500])
        raise HTTPException(status_code=500, detail=f"S3 indexing error: {e}")
    return {"status": f"Indexed {len(documents)} S3 documents.", "success": True,
            "session_id": session_id, "upload_ids": [file_id]}


# ── Query routes ──────────────────────────────────────────────────────────────

def _validate_query(request: HybridQueryRequest):
    if not request.query.strip():
        raise HTTPException(status_code=400, detail="Empty query")
    bad = [ct for ct in request.content_types if ct not in CONTENT_TYPES]
    if bad:
        raise HTTPException(status_code=400, detail=f"Unknown content types: {bad}")


@app.post("/query/", response_model=QueryResponse)
def query_documents(request: HybridQueryRequest, user: CurrentUser = Depends(get_current_user)):
    _validate_query(request)
    try:
        result = hybrid_rag_query(
            query=request.query,
            tenant_id=user.tenant_id,
            session_id=request.session_id,
            model_name=request.model_name,
            domain=request.domain,
            top_k=request.top_k,
            use_reranker=request.use_reranker,
            use_query_rewriter=request.use_query_rewriter,
            content_types=request.content_types,
            enhanced_logger=enhanced_logger,
        )
    except LLMError as e:
        raise HTTPException(status_code=502, detail=f"LLM provider error: {e}")
    return QueryResponse(**result)


@app.post("/query-agent/", response_model=QueryResponse)
def query_agent(request: HybridQueryRequest, user: CurrentUser = Depends(get_current_user)):
    """LangChain ReAct agent endpoint. Tools are bound to the caller's tenant."""
    _validate_query(request)
    try:
        result = run_langchain_agent(
            query=request.query,
            tenant_id=user.tenant_id,
            session_id=request.session_id,
            model_name=request.model_name,
            domain=request.domain,
            top_k=request.top_k,
            use_reranker=request.use_reranker,
            use_query_rewriter=request.use_query_rewriter,
            content_types=request.content_types,
            max_iterations=8,
            enhanced_logger=enhanced_logger,
        )
    except LLMError as e:
        raise HTTPException(status_code=502, detail=f"LLM provider error: {e}")
    return QueryResponse(**result)


# ── Reset / session / file routes ─────────────────────────────────────────────

@app.post("/reset/", response_model=ProcessResponse)
def reset_vector_store(session_id: Optional[str] = Form(None),
                       user: CurrentUser = Depends(get_current_user)):
    """Delete ONLY the caller's chunks and file records."""
    rag_service.delete_tenant_vectors(user.tenant_id)
    removed = db.delete_tenant_files(user.tenant_id)
    enhanced_logger.clear_tenant(user.tenant_id)
    return {"status": f"Your documents were deleted ({removed} file(s)).", "success": True,
            "session_id": session_id or str(uuid.uuid4())}


@app.delete("/files/{file_id}")
def delete_file(file_id: str, user: CurrentUser = Depends(get_current_user)):
    if not db.get_file(user.tenant_id, file_id):
        raise HTTPException(status_code=404, detail="File not found")
    rag_service.delete_file_vectors(user.tenant_id, file_id)
    db.delete_file(user.tenant_id, file_id)
    return {"deleted": file_id}


@app.get("/sessions/{session_id}/logs")
def get_session_logs(session_id: str, user: CurrentUser = Depends(get_current_user)):
    logs = enhanced_logger.get(user.tenant_id, session_id)
    indexed = db.list_files(user.tenant_id, stage="indexed")
    return {
        "session_id":    session_id,
        "uploads":       logs["uploads"],
        "queries":       logs["queries"],
        "active_chains": sorted({f"{f['content_type']}_{f['topic'] or 'general'}" for f in indexed}),
    }


@app.get("/sessions/{session_id}/topics")
def get_session_topics(session_id: str, user: CurrentUser = Depends(get_current_user)):
    files = db.list_files(user.tenant_id, session_id=session_id)
    return {"session_id": session_id, "topics": sorted({f["topic"] or "general" for f in files})}


@app.get("/db-files/")
def get_db_files(user: CurrentUser = Depends(get_current_user)) -> Dict[str, Any]:
    """The caller's indexed files, grouped/sorted by content type."""
    files = [_file_view(f) for f in db.list_files(user.tenant_id, stage="indexed")]
    type_order = {"image": 0, "audio": 1, "video": 2, "text": 3}
    files.sort(key=lambda f: (type_order.get(f["content_type"], 9), f["filename"].lower()))
    return {"files": files, "total": len(files)}


# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host=os.getenv("HOST", "127.0.0.1"), port=int(os.getenv("PORT", "8000")))

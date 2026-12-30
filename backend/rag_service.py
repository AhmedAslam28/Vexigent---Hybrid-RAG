"""
rag_service.py — Embeddings, Qdrant hybrid vector store, chunking, retrieval
                 and the tenant-scoped LangChain agent tools.

Storage model
-------------
ONE Qdrant collection holds every chunk of every tenant and modality. Each
point carries two vectors:
  * "dense" — 384-d MiniLM sentence embedding (cosine)
  * "bm25"  — sparse hashed-term BM25 weights, IDF applied by Qdrant
and a payload with tenant_id, modality, file_id, filename, text and
page / timestamp metadata. EVERY search, scroll and delete is filtered by
tenant_id server-side — there is no unfiltered code path.

Exports
-------
MiniLMEmbeddings          Sentence-transformer text embeddings (all-MiniLM-L6-v2).
get_embedder / set_embedder
get_client / set_client   Qdrant client (server via QDRANT_URL, else embedded).
chunk_documents()         Sentence- and token-aware chunking.
index_documents()         Chunk + embed + upsert into Qdrant for one file.
search()                  dense | bm25 | hybrid (RRF) candidate search.
retrieve()                Full pipeline: rewrite → hybrid → rerank → Documents.
delete_file_vectors()     Remove one file's chunks (tenant-scoped).
delete_tenant_vectors()   Remove all of a tenant's chunks.
build_agent_tools()       Tenant-scoped LangChain @tools for the ReAct agent.
_format_docs_for_prompt() Format retrieved docs into an LLM context string.
"""

import logging
import os
import re
import threading
import uuid
import warnings
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.tools import tool as lc_tool
from qdrant_client import QdrantClient, models

import db
from config import (
    CHUNK_OVERLAP_TOKENS, CHUNK_TOKENS, EMBEDDING_DIM, EMBEDDING_MODEL,
    QDRANT_API_KEY, QDRANT_COLLECTION, QDRANT_PATH, QDRANT_URL,
    REWRITE_MODEL, RERANK_CANDIDATES, RERANKER_MODEL, RRF_K, USE_RERANKER,
)
from hybrid import bm25_doc_vector, bm25_query_vector, rrf_fuse

logger = logging.getLogger(__name__)

DENSE  = "dense"
SPARSE = "bm25"
ALL_MODALITIES = ["text", "image", "audio", "video"]

# Payload keys copied from Document.metadata into Qdrant (primitive values only).
_META_KEYS = (
    "page", "type", "start_ts", "end_ts", "start_sec", "end_sec", "frame_timestamp",
    "frame_time_sec", "duration_sec", "segment_index", "origin", "row",
)


# ─────────────────────────────────────────────────────────────────────────────
# EMBEDDINGS
# ─────────────────────────────────────────────────────────────────────────────

class MiniLMEmbeddings(Embeddings):
    """all-MiniLM-L6-v2 text embeddings (384-d, L2-normalised).

    Every modality is embedded as text: images and video frames are captioned
    by the vision model first, audio is transcribed by Whisper.
    """

    def __init__(self, model_name: str = EMBEDDING_MODEL):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model_name)

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        vecs = self.model.encode(texts, batch_size=32, normalize_embeddings=True,
                                 show_progress_bar=False)
        return [v.tolist() for v in vecs]

    def embed_query(self, text: str) -> List[float]:
        return self.embed_documents([text])[0]


_embedder: Optional[Embeddings] = None
_embedder_lock = threading.Lock()


def get_embedder() -> Embeddings:
    global _embedder
    with _embedder_lock:
        if _embedder is None:
            _embedder = MiniLMEmbeddings()
        return _embedder


def set_embedder(embedder: Optional[Embeddings]):
    """Swap the embedder (tests / eval)."""
    global _embedder
    _embedder = embedder


# ─────────────────────────────────────────────────────────────────────────────
# QDRANT CLIENT + COLLECTION
# ─────────────────────────────────────────────────────────────────────────────

_client: Optional[QdrantClient] = None
_client_lock = threading.Lock()
# Embedded (local) Qdrant is not thread-safe; serialise access to it.
_op_lock = threading.RLock()


def _new_client() -> QdrantClient:
    if QDRANT_URL:
        logger.info("Qdrant: server mode at %s", QDRANT_URL)
        return QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY, timeout=30)
    if QDRANT_PATH == ":memory:":
        logger.info("Qdrant: in-memory mode")
        return QdrantClient(location=":memory:")
    os.makedirs(QDRANT_PATH, exist_ok=True)
    logger.info("Qdrant: embedded mode at %s", QDRANT_PATH)
    return QdrantClient(path=QDRANT_PATH)


def ensure_collection(client: QdrantClient, collection: str = QDRANT_COLLECTION):
    if client.collection_exists(collection):
        return
    client.create_collection(
        collection_name=collection,
        vectors_config={DENSE: models.VectorParams(size=EMBEDDING_DIM, distance=models.Distance.COSINE)},
        sparse_vectors_config={SPARSE: models.SparseVectorParams(modifier=models.Modifier.IDF)},
    )
    # Payload indexes make tenant / file filters cheap on a Qdrant server
    # (embedded mode ignores them, with a warning we silence).
    for key, is_tenant in (("tenant_id", True), ("file_id", False), ("modality", False)):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                client.create_payload_index(
                    collection, key,
                    field_schema=models.KeywordIndexParams(type="keyword", is_tenant=is_tenant),
                )
        except Exception as e:
            logger.debug("Payload index %s not created: %s", key, e)
    logger.info("✅ Created Qdrant collection %s", collection)


def get_client() -> QdrantClient:
    global _client
    with _client_lock:
        if _client is None:
            _client = _new_client()
            ensure_collection(_client)
        return _client


def set_client(client: Optional[QdrantClient]):
    """Swap the Qdrant client (tests / eval). The collection is created if missing."""
    global _client
    with _client_lock:
        _client = client
        if client is not None:
            ensure_collection(client)


def _tenant_filter(tenant_id: str, content_types: Sequence[str] = None,
                   file_id: str = None) -> models.Filter:
    if not tenant_id:
        raise ValueError("tenant_id is required for every vector-store operation")
    must = [models.FieldCondition(key="tenant_id", match=models.MatchValue(value=tenant_id))]
    if content_types:
        must.append(models.FieldCondition(key="modality", match=models.MatchAny(any=list(content_types))))
    if file_id:
        must.append(models.FieldCondition(key="file_id", match=models.MatchValue(value=file_id)))
    return models.Filter(must=must)


# ─────────────────────────────────────────────────────────────────────────────
# TEXT CLEANING + CHUNKING
# ─────────────────────────────────────────────────────────────────────────────

def clean_text(text: str) -> str:
    text = text.replace("This content downloaded from", "")
    text = text.replace("All use subject to https://about.jstor.org/terms", "")
    text = re.sub(
        r'\d+\.\d+\.\d+\.\d+\s+on\s+[A-Za-z]+,\s+\d+\s+[A-Za-z]+\s+\d+\s+\d+:\d+:\d+\s+UTC',
        '', text,
    )
    # Drop control characters only — keep accented / non-Latin text intact.
    text = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]', '', text)
    text = re.sub(r'[ \t\r\f\v]+', ' ', text)
    text = re.sub(r'\n\s*\n+', '\n\n', text)
    return text.strip()


_splitter = None
_splitter_lock = threading.Lock()

_SEPARATORS = ["\n\n", "\n", ". ", "? ", "! ", "; ", ", ", " ", ""]


def get_text_splitter():
    """Sentence-aware splitter measured in MiniLM word-pieces (falls back to chars)."""
    global _splitter
    with _splitter_lock:
        if _splitter is None:
            from langchain_text_splitters import RecursiveCharacterTextSplitter
            try:
                from transformers import AutoTokenizer
                tokenizer = AutoTokenizer.from_pretrained(EMBEDDING_MODEL)
                _splitter = RecursiveCharacterTextSplitter.from_huggingface_tokenizer(
                    tokenizer, chunk_size=CHUNK_TOKENS, chunk_overlap=CHUNK_OVERLAP_TOKENS,
                    separators=_SEPARATORS, keep_separator="end",
                )
            except Exception as e:
                logger.warning("Tokenizer unavailable (%s) — using ~4 chars/token approximation", e)
                _splitter = RecursiveCharacterTextSplitter(
                    chunk_size=CHUNK_TOKENS * 4, chunk_overlap=CHUNK_OVERLAP_TOKENS * 4,
                    separators=_SEPARATORS, keep_separator="end",
                )
        return _splitter


_PRESEGMENTED = {
    "audio_segment", "video_segment", "audio_header", "video_header",
    "video_scene", "video_frame", "audio_error", "video_error",
}


def chunk_documents(documents: List[Document], content_type: str) -> List[Document]:
    """Split documents into retrieval chunks; timestamped/captioned docs stay whole."""
    cleaned = []
    for doc in documents:
        doc.page_content = clean_text(doc.page_content or "")
        if doc.page_content:
            cleaned.append(doc)
    if content_type == "image":
        return cleaned
    keep  = [d for d in cleaned if d.metadata.get("type") in _PRESEGMENTED]
    split = [d for d in cleaned if d.metadata.get("type") not in _PRESEGMENTED]
    if split:
        keep.extend(get_text_splitter().split_documents(split))
    return keep


# ─────────────────────────────────────────────────────────────────────────────
# INDEXING
# ─────────────────────────────────────────────────────────────────────────────

def index_documents(
    documents: List[Document],
    tenant_id: str,
    file_id: str,
    filename: str,
    content_type: str,
    topic: str = None,
    session_id: str = None,
    chunk: bool = True,
) -> int:
    """Chunk, embed (dense + BM25) and upsert one file's documents. Returns chunk count."""
    if not tenant_id:
        raise ValueError("tenant_id is required")
    chunks = chunk_documents(documents, content_type) if chunk else documents
    if not chunks:
        return 0

    texts = [c.page_content for c in chunks]
    dense = get_embedder().embed_documents(texts)

    points = []
    for i, (c, vec) in enumerate(zip(chunks, dense)):
        idx, vals = bm25_doc_vector(c.page_content)
        payload: Dict[str, Any] = {
            "tenant_id":   tenant_id,
            "modality":    content_type,
            "file_id":     file_id,
            "filename":    filename,
            "text":        c.page_content,
            "chunk_index": i,
            "topic":       topic or "general",
            "session_id":  session_id,
        }
        for k in _META_KEYS:
            v = c.metadata.get(k)
            if isinstance(v, (str, int, float, bool)):
                payload[k] = v
        points.append(models.PointStruct(
            id=str(uuid.uuid4()),
            vector={DENSE: vec, SPARSE: models.SparseVector(indices=idx, values=vals)},
            payload=payload,
        ))

    client = get_client()
    with _op_lock:
        for start in range(0, len(points), 256):
            client.upsert(QDRANT_COLLECTION, points=points[start:start + 256], wait=True)
    logger.info("✅ Indexed %d %s chunks for file %s (tenant %s)",
                len(points), content_type, filename, tenant_id[:8])
    return len(points)


def delete_file_vectors(tenant_id: str, file_id: str):
    client = get_client()
    with _op_lock:
        client.delete(QDRANT_COLLECTION, points_selector=models.FilterSelector(
            filter=_tenant_filter(tenant_id, file_id=file_id)), wait=True)


def delete_tenant_vectors(tenant_id: str):
    client = get_client()
    with _op_lock:
        client.delete(QDRANT_COLLECTION, points_selector=models.FilterSelector(
            filter=_tenant_filter(tenant_id)), wait=True)


def count_chunks(tenant_id: str, content_types: Sequence[str] = None) -> int:
    client = get_client()
    with _op_lock:
        return client.count(QDRANT_COLLECTION, count_filter=_tenant_filter(tenant_id, content_types),
                            exact=True).count


def scroll_chunks(tenant_id: str, file_id: str = None, limit: int = 1000) -> List[Dict[str, Any]]:
    """Payloads of a tenant's chunks (optionally one file). Used by tests / debugging."""
    client = get_client()
    with _op_lock:
        points, _ = client.scroll(QDRANT_COLLECTION, scroll_filter=_tenant_filter(tenant_id, file_id=file_id),
                                  limit=limit, with_payload=True, with_vectors=False)
    return [p.payload for p in points]


# ─────────────────────────────────────────────────────────────────────────────
# SEARCH
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class Hit:
    id: str
    payload: Dict[str, Any]
    score: float = 0.0
    sources: Dict[str, int] = field(default_factory=dict)   # retriever → rank


def _query(tenant_id: str, query_vec, using: str, limit: int,
           content_types: Sequence[str] = None) -> List[Hit]:
    client = get_client()
    with _op_lock:
        res = client.query_points(
            QDRANT_COLLECTION, query=query_vec, using=using,
            query_filter=_tenant_filter(tenant_id, content_types),
            limit=limit, with_payload=True,
        )
    return [Hit(id=str(p.id), payload=p.payload or {}, score=p.score) for p in res.points]


def dense_search(tenant_id: str, query: str, limit: int, content_types: Sequence[str] = None) -> List[Hit]:
    return _query(tenant_id, get_embedder().embed_query(query), DENSE, limit, content_types)


def bm25_search(tenant_id: str, query: str, limit: int, content_types: Sequence[str] = None) -> List[Hit]:
    idx, vals = bm25_query_vector(query)
    if not idx:
        return []
    return _query(tenant_id, models.SparseVector(indices=idx, values=vals), SPARSE, limit, content_types)


def search(tenant_id: str, query: str, limit: int = 8, content_types: Sequence[str] = None,
           mode: str = "hybrid", candidates: int = None) -> List[Hit]:
    """
    mode = "dense" | "bm25" | "hybrid".
    Hybrid runs both retrievers for `candidates` results each and fuses them
    with Reciprocal Rank Fusion (k = RRF_K).
    """
    if mode == "dense":
        return dense_search(tenant_id, query, limit, content_types)
    if mode == "bm25":
        return bm25_search(tenant_id, query, limit, content_types)

    n = max(candidates or limit * 3, limit)
    dense_hits = dense_search(tenant_id, query, n, content_types)
    bm25_hits  = bm25_search(tenant_id, query, n, content_types)
    by_id: Dict[str, Hit] = {}
    for name, hits in (("dense", dense_hits), ("bm25", bm25_hits)):
        for rank, h in enumerate(hits, start=1):
            by_id.setdefault(h.id, Hit(id=h.id, payload=h.payload)).sources[name] = rank
    fused = rrf_fuse([[h.id for h in dense_hits], [h.id for h in bm25_hits]], k=RRF_K)
    out = []
    for pid, score in fused[:limit]:
        hit = by_id[pid]
        hit.score = score
        out.append(hit)
    return out


# ─────────────────────────────────────────────────────────────────────────────
# RERANK + QUERY REWRITE
# ─────────────────────────────────────────────────────────────────────────────

_reranker = None
_reranker_lock = threading.Lock()
_reranker_failed = False


def get_reranker():
    global _reranker, _reranker_failed
    with _reranker_lock:
        if _reranker is None and not _reranker_failed:
            try:
                from sentence_transformers import CrossEncoder
                _reranker = CrossEncoder(RERANKER_MODEL)
            except Exception as e:
                _reranker_failed = True
                logger.warning("⚠️ Reranker unavailable (%s) — continuing without it", e)
        return _reranker


def set_reranker(reranker):
    """Swap the cross-encoder (tests / eval). Must expose .predict(pairs)."""
    global _reranker, _reranker_failed
    _reranker, _reranker_failed = reranker, False


def rerank(query: str, hits: List[Hit], top_k: int) -> List[Hit]:
    model = get_reranker()
    if model is None or not hits:
        return hits[:top_k]
    scores = model.predict([(query, h.payload.get("text", "")) for h in hits], show_progress_bar=False)
    ranked = sorted(zip(scores, range(len(hits)), hits), key=lambda x: (-float(x[0]), x[1]))
    out = []
    for s, _, h in ranked[:top_k]:
        h.payload = {**h.payload, "rerank_score": float(s)}
        out.append(h)
    logger.info("🔄 Reranked %d candidates → top %d", len(hits), len(out))
    return out


def _rewrite_query(query: str) -> str:
    from llm_gateway import LLMError, complete
    try:
        rewritten = complete(
            [{"role": "system", "content":
                "Rewrite the user's search query to be more specific and descriptive for "
                "document retrieval. Keep every identifier, code and name exactly as written. "
                "Return only the rewritten query."},
             {"role": "user", "content": query}],
            model=REWRITE_MODEL, max_tokens=100,
        )
        logger.info("🖊️ Query rewritten: %r → %r", query, rewritten)
        return rewritten
    except LLMError as e:
        logger.warning("⚠️ Query rewrite failed, using original query: %s", e)
        return query


# ─────────────────────────────────────────────────────────────────────────────
# RETRIEVAL PIPELINE
# ─────────────────────────────────────────────────────────────────────────────

def _hit_to_doc(h: Hit) -> Document:
    meta = {k: v for k, v in h.payload.items() if k != "text"}
    meta["content_type"] = meta.get("modality", "")
    meta["source"] = meta.get("filename", "")
    meta["score"] = h.score
    meta["retrievers"] = dict(h.sources)
    return Document(page_content=h.payload.get("text", ""), metadata=meta)


def retrieve(
    query: str,
    tenant_id: str,
    content_types: List[str] = None,
    top_k: int = 8,
    use_reranker: Optional[bool] = None,
    use_query_rewriter: bool = False,
    mode: str = "hybrid",
) -> List[Document]:
    """Tenant-scoped retrieval: [rewrite] → hybrid (dense + BM25, RRF) → [cross-encoder rerank]."""
    if not tenant_id:
        raise ValueError("tenant_id is required")
    if use_reranker is None:
        use_reranker = USE_RERANKER
    content_types = content_types or ALL_MODALITIES
    if use_query_rewriter:
        query = _rewrite_query(query)

    limit = max(RERANK_CANDIDATES, top_k) if use_reranker else top_k
    hits = search(tenant_id, query, limit=limit, content_types=content_types, mode=mode)
    if use_reranker:
        hits = rerank(query, hits, top_k)
    return [_hit_to_doc(h) for h in hits[:top_k]]


def _format_docs_for_prompt(docs: List[Document]) -> str:
    """Format retrieved documents into a context string for the LLM."""
    if not docs:
        return "No relevant documents found."
    parts = []
    seen  = set()
    for i, doc in enumerate(docs):
        key = doc.page_content[:80]
        if key in seen:
            continue
        seen.add(key)
        fname = doc.metadata.get("filename") or doc.metadata.get("source", "unknown")
        ct    = doc.metadata.get("content_type", "")
        dtype = doc.metadata.get("type", "")
        label = f"[{ct}] " if ct else ""

        ts_info  = ""
        start_ts = doc.metadata.get("start_ts") or doc.metadata.get("frame_timestamp")
        end_ts   = doc.metadata.get("end_ts")
        page     = doc.metadata.get("page")
        if start_ts and end_ts:
            ts_info = f" | ⏱ {start_ts}–{end_ts}"
        elif start_ts:
            ts_info = f" | ⏱ {start_ts}"
        elif isinstance(page, int):
            ts_info = f" | p.{page + 1}"

        parts.append(
            f"--- Chunk {i+1} | {label}{fname}{ts_info} [{dtype}] ---\n"
            f"{doc.page_content.strip()}"
        )
    return "\n\n".join(parts)


# ─────────────────────────────────────────────────────────────────────────────
# AGENT TOOLS (tenant-scoped LangChain @tools for the ReAct agent)
# ─────────────────────────────────────────────────────────────────────────────

def build_agent_tools(
    tenant_id: str,
    content_types: List[str],
    top_k: int,
    use_reranker: Optional[bool],
    use_query_rewriter: bool,
):
    """Return LangChain tools bound to ONE tenant. The LLM can't choose the tenant."""
    if not tenant_id:
        raise ValueError("tenant_id is required")

    def _search(query: str, cts: List[str]) -> List[Document]:
        return retrieve(query=query, tenant_id=tenant_id, content_types=cts, top_k=top_k,
                        use_reranker=use_reranker, use_query_rewriter=use_query_rewriter)

    @lc_tool
    def search_images(query: str) -> str:
        """
        Search uploaded IMAGE content (photos, screenshots, diagrams).
        Use for: 'what do you see in the image', 'describe the photo',
        'what text is in the screenshot', 'who is in the image'.
        """
        docs = _search(query, ["image"])
        return _format_docs_for_prompt(docs) if docs else "No images found for this user."

    @lc_tool
    def search_audio(query: str) -> str:
        """
        Search uploaded AUDIO content (speech transcripts with timestamps).
        Use for: 'what was said', 'what was mentioned at 30 seconds',
        'first/last sentence', 'pauses in the audio'.
        """
        docs = _search(query, ["audio"])
        return _format_docs_for_prompt(docs) if docs else "No audio files found for this user."

    @lc_tool
    def search_video(query: str) -> str:
        """
        Search uploaded VIDEO content (visual frame descriptions + audio transcript).
        Use for: 'what happens in the video', 'who appears in the video',
        'what was said in the video', 'describe the scene at 1 minute'.
        """
        docs = _search(query, ["video"])
        return _format_docs_for_prompt(docs) if docs else "No video files found for this user."

    @lc_tool
    def search_documents(query: str) -> str:
        """
        Search uploaded TEXT/PDF documents.
        Use for questions about PDFs, Word docs, text files, research papers.
        Also use as a fallback when other search tools return no results.
        """
        docs = _search(query, ["text"]) or _search(query, content_types)
        return _format_docs_for_prompt(docs) if docs else "No documents found for this user."

    @lc_tool
    def count_and_list_files(content_type: str = "") -> str:
        """
        Count and list files indexed for this user by type.
        Use ONLY when the user explicitly asks HOW MANY files are uploaded,
        or what files are available.
        Input: content type (image | audio | video | text | blank for all).
        """
        ct = content_type.lower().strip().strip("'\"")
        types_to_check = [ct] if ct in ALL_MODALITIES else ALL_MODALITIES
        results = []
        for t in types_to_check:
            files = db.list_files(tenant_id, content_type=t, stage="indexed")
            if not files:
                continue
            chunks = sum(f["chunk_count"] for f in files)
            names  = sorted({f["filename"] for f in files})
            results.append(
                f"• {t}: {len(files)} file(s), {chunks} indexed chunk(s)\n"
                f"  Files: {', '.join(names)}"
            )
        if not results:
            return "No files indexed for this user yet."
        return "Files indexed for this user:\n" + "\n".join(results)

    @lc_tool
    def list_indexed_content(dummy_input: str = "") -> str:
        """
        Quick summary of what content TYPES are indexed (not counts).
        Use to understand what kinds of content are available before searching.
        """
        files = db.list_files(tenant_id, stage="indexed")
        if not files:
            return "No documents are currently indexed for this user."
        pairs = sorted({(f["content_type"], f["topic"] or "general") for f in files})
        return "Currently indexed content types:\n" + "\n".join(
            f"• {ct} content (topic: {topic})" for ct, topic in pairs
        )

    return [search_images, search_audio, search_video, search_documents,
            count_and_list_files, list_indexed_content]

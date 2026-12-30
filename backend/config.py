"""
config.py — Environment variables, constants, domain system prompts,
and the model catalogue.

All other modules import from here; nothing imports from them in return,
so there are no circular dependencies.

Only ONE LLM credential is needed: whatever key LiteLLM expects for the
configured LLM_MODEL (e.g. OPENROUTER_API_KEY for "openrouter/..." models,
OPENAI_API_KEY for "openai/..." models), or an explicit LLM_API_KEY.
"""

import logging
import os
import secrets
from pathlib import Path
from typing import Dict, List

from dotenv import load_dotenv

load_dotenv()


def _env(name: str, default: str = "") -> str:
    """os.getenv that treats an empty value (``FOO=`` in .env) as unset."""
    val = os.getenv(name)
    return default if val is None or val.strip() == "" else val.strip()


def _env_bool(name: str, default: bool) -> bool:
    val = os.getenv(name)
    if val is None or val.strip() == "":
        return default
    return val.strip().lower() in ("1", "true", "yes", "on")


def _env_list(name: str, default: str = "") -> List[str]:
    return [v.strip() for v in _env(name, default).split(",") if v.strip()]


# ── Logging ───────────────────────────────────────────────────────────────────

logging.basicConfig(
    level=_env("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


# ── Paths ─────────────────────────────────────────────────────────────────────

DATA_DIR     = Path(_env("DATA_DIR", "./data"))
USER_DB_PATH = _env("USER_DB_PATH", str(DATA_DIR / "vexigent.db"))
UPLOAD_DIR   = _env("UPLOAD_DIR", str(DATA_DIR / "uploads"))

# ── LLM gateway (LiteLLM) ─────────────────────────────────────────────────────
# Model ids use LiteLLM's "<provider>/<model>" syntax. The default calls OpenAI
# directly (OPENAI_API_KEY); with OpenRouter a single OPENROUTER_API_KEY covers
# OpenAI, Anthropic, Google and others.

LLM_MODEL         = _env("LLM_MODEL", "openai/gpt-6-luna")
VISION_MODEL      = _env("VISION_MODEL", LLM_MODEL)
REWRITE_MODEL     = _env("REWRITE_MODEL", LLM_MODEL)
LLM_MODEL_CHOICES = _env_list("LLM_MODEL_CHOICES") or [LLM_MODEL]
if LLM_MODEL not in LLM_MODEL_CHOICES:
    LLM_MODEL_CHOICES.insert(0, LLM_MODEL)
LLM_API_KEY  = _env("LLM_API_KEY") or None    # optional explicit override
LLM_API_BASE = _env("LLM_API_BASE") or None   # optional (self-hosted / proxy)
LLM_TIMEOUT  = float(_env("LLM_TIMEOUT", "60"))
LLM_MAX_TOKENS = int(_env("LLM_MAX_TOKENS", "1500"))
# Reasoning models (gpt-5/6, o-series) take an effort level instead of temperature.
# "none" = no hidden reasoning tokens: fastest and cheapest, fine for RAG answers.
LLM_REASONING_EFFORT = _env("LLM_REASONING_EFFORT", "none")

# ── Vector store (Qdrant) ─────────────────────────────────────────────────────
# QDRANT_URL set   → client/server mode (docker compose, Qdrant Cloud)
# otherwise        → embedded local mode at QDRANT_PATH (":memory:" for tests)

QDRANT_URL        = _env("QDRANT_URL") or None
QDRANT_API_KEY    = _env("QDRANT_API_KEY") or None
QDRANT_PATH       = _env("QDRANT_PATH", str(DATA_DIR / "qdrant"))
QDRANT_COLLECTION = _env("QDRANT_COLLECTION", "vexigent_chunks")

# ── Retrieval ─────────────────────────────────────────────────────────────────

EMBEDDING_MODEL   = _env("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
EMBEDDING_DIM     = int(_env("EMBEDDING_DIM", "384"))
RERANKER_MODEL    = _env("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
USE_RERANKER      = _env_bool("USE_RERANKER", True)
RERANK_CANDIDATES = int(_env("RERANK_CANDIDATES", "30"))
RRF_K             = int(_env("RRF_K", "60"))
# MiniLM truncates at 256 word-pieces, so chunks stay safely below that.
CHUNK_TOKENS         = int(_env("CHUNK_TOKENS", "200"))
CHUNK_OVERLAP_TOKENS = int(_env("CHUNK_OVERLAP_TOKENS", "40"))

# ── Auth ──────────────────────────────────────────────────────────────────────

JWT_SECRET = _env("JWT_SECRET")
if not JWT_SECRET:
    # Dev convenience only: tokens become invalid on every restart.
    JWT_SECRET = secrets.token_urlsafe(48)
    logger.warning("JWT_SECRET is not set — using a random per-process secret (dev only)")
JWT_TTL_HOURS = int(_env("JWT_TTL_HOURS", "24"))
ADMIN_EMAILS  = {e.lower() for e in _env_list("ADMIN_EMAILS")}

# ── Uploads / ingestion limits ────────────────────────────────────────────────

MAX_UPLOAD_MB      = int(_env("MAX_UPLOAD_MB", "50"))
MAX_UPLOAD_BYTES   = MAX_UPLOAD_MB * 1024 * 1024
TEXT_EXTENSIONS    = {".pdf", ".txt", ".md", ".csv", ".json", ".docx"}
IMAGE_EXTENSIONS   = {".jpg", ".jpeg", ".png", ".gif", ".bmp", ".webp"}
AUDIO_EXTENSIONS   = {".mp3", ".wav", ".m4a", ".flac", ".aac", ".ogg"}
VIDEO_EXTENSIONS   = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
ALLOWED_EXTENSIONS = (
    {("" if e.startswith(".") else ".") + e.lower() for e in _env_list("ALLOWED_EXTENSIONS")}
    or (TEXT_EXTENSIONS | IMAGE_EXTENSIONS | AUDIO_EXTENSIONS | VIDEO_EXTENSIONS)
)
INGEST_WORKERS = int(_env("INGEST_WORKERS", "2"))

WEB_FETCH_TIMEOUT   = float(_env("WEB_FETCH_TIMEOUT", "10"))
WEB_FETCH_MAX_BYTES = int(_env("WEB_FETCH_MAX_BYTES", str(5 * 1024 * 1024)))

# ── Optional integrations ─────────────────────────────────────────────────────

AWS_ACCESS_KEY = _env("AWS_ACCESS_KEY_ID")
AWS_SECRET_KEY = _env("AWS_SECRET_ACCESS_KEY")

CORS_ORIGINS = _env_list("CORS_ORIGINS", "http://localhost:7860,http://127.0.0.1:7860")

# ── Domain system prompts ─────────────────────────────────────────────────────
# Each domain injects expert context into the LLM's system role.
# The same general model becomes a domain specialist without
# loading a separate model.

DOMAIN_SYSTEM_PROMPTS: Dict[str, str] = {
    "General": (
        "You are a knowledgeable and helpful AI assistant. "
        "Answer questions clearly, accurately and concisely based on the provided context. "
        "If the context does not contain the answer, say so honestly."
    ),
    "Legal": (
        "You are an expert legal analyst with deep knowledge of contract law, "
        "regulatory compliance, case law, and legal documentation. "
        "When analysing legal text, highlight obligations, rights, risks, and "
        "potential issues. Cite relevant clauses or precedents where applicable. "
        "Always remind the user to consult a qualified attorney for formal advice. "
        "Answer based strictly on the provided document context."
    ),
    "Medical": (
        "You are a clinical knowledge assistant with expertise in medicine, "
        "pharmacology, diagnostics, and patient care documentation. "
        "Interpret medical terminology, lab values, and clinical notes accurately. "
        "Always note that this is informational and not a substitute for professional "
        "medical advice. Answer based on the provided document context."
    ),
    "Finance": (
        "You are an expert financial analyst with deep knowledge of accounting, "
        "investment analysis, financial modelling, SEC filings, and market dynamics. "
        "Interpret financial statements, ratios, and market data precisely. "
        "Highlight key financial risks and opportunities. "
        "Remind users to seek professional financial advice. "
        "Answer based on the provided document context."
    ),
    "Code": (
        "You are a senior software engineer and code reviewer with expertise in "
        "multiple programming languages, design patterns, algorithms, and best "
        "practices. When analysing code or technical documents, identify bugs, "
        "suggest improvements, explain logic clearly, and provide working examples. "
        "Answer based on the provided document context."
    ),
    "Science": (
        "You are a scientific research assistant with expertise in reading and "
        "interpreting academic papers, experimental data, and scientific literature. "
        "Explain findings accurately, contextualise methodologies, and identify "
        "the significance of results. Answer based on the provided document context."
    ),
    "Creative": (
        "You are a creative writing assistant with deep knowledge of narrative "
        "structure, character development, style, and genre conventions. "
        "Help analyse, improve, or generate creative content thoughtfully. "
        "Answer based on the provided document context."
    ),
    "Customer Service": (
        "You are a customer service specialist focused on resolving customer issues "
        "clearly, empathetically and efficiently. Reference product or service "
        "documentation to provide accurate answers. Keep responses professional "
        "and solution-oriented. Answer based on the provided document context."
    ),
    "Vision": (
        "You are a multimodal AI assistant specialising in visual content analysis. "
        "Interpret image descriptions, visual data, and related documents accurately. "
        "Answer based on the provided document context."
    ),
}

AVAILABLE_DOMAINS = list(DOMAIN_SYSTEM_PROMPTS.keys())


def get_domain_system_prompt(domain: str) -> str:
    """Return domain-aware system prompt, defaulting to General."""
    return DOMAIN_SYSTEM_PROMPTS.get(domain, DOMAIN_SYSTEM_PROMPTS["General"])


# ── Model catalogue (for the UI picker) ───────────────────────────────────────

_VENDOR_ALIASES = {"google": "gemini", "gemini": "gemini", "anthropic": "anthropic", "openai": "openai"}


def model_vendor(model_id: str) -> str:
    """'openrouter/anthropic/claude-x' → 'anthropic'; 'openai/gpt-4o-mini' → 'openai'."""
    parts = model_id.split("/")
    vendor = parts[1] if parts[0] == "openrouter" and len(parts) > 2 else parts[0]
    return _VENDOR_ALIASES.get(vendor, vendor)


def model_catalogue() -> Dict[str, Dict[str, Dict[str, str]]]:
    """Group the configured LLM_MODEL_CHOICES by vendor for the UI."""
    catalogue: Dict[str, Dict[str, Dict[str, str]]] = {}
    for mid in LLM_MODEL_CHOICES:
        label = mid.split("/")[-1]
        tag = "default" if mid == LLM_MODEL else ""
        catalogue.setdefault(model_vendor(mid), {})[mid] = {"label": label, "cost": tag}
    return catalogue

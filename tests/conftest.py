"""
Shared test setup. Everything runs offline: in-memory Qdrant, a temp SQLite
DB, no LLM / Twilio network calls (they are mocked per test).
"""

import hashlib
import math
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
_TMP = tempfile.mkdtemp(prefix="vex_tests_")

# Must be set BEFORE any backend module is imported (config reads env at import).
os.environ.update({
    "DATA_DIR": _TMP,
    "USER_DB_PATH": os.path.join(_TMP, "test.db"),
    "UPLOAD_DIR": os.path.join(_TMP, "uploads"),
    "QDRANT_URL": "",
    "QDRANT_PATH": ":memory:",
    "JWT_SECRET": "test-jwt-secret-not-for-production-0123456789",
    "SECRET_KEY": "test-flask-secret",
    "USE_RERANKER": "false",
    "LLM_MODEL": "openai/gpt-4o-mini",
    "LLM_MODEL_CHOICES": "openai/gpt-4o-mini,anthropic/claude-sonnet-4-5",
    "VISION_MODEL": "openai/gpt-4o-mini",
    "LLM_API_KEY": "",
    "ADMIN_EMAILS": "admin@example.com",
    # voice add-on
    "TWILIO_ACCOUNT_SID": "ACtest",
    "TWILIO_AUTH_TOKEN": "twilio-test-token",
    "TWILIO_PHONE_NUMBER": "+15550000000",
    "PUBLIC_URL": "https://voice.example.test",
    "VOICE_ADMIN_TOKEN": "voice-admin-secret",
    "CALL_ALLOWED_PREFIXES": "+1555",
    "CALL_RATE_LIMIT_PER_HOUR": "2",
    "SUPPORT_TENANT_ID": "support",
})
for k in ("OPENAI_API_KEY", "OPENROUTER_API_KEY", "ANTHROPIC_API_KEY", "GEMINI_API_KEY"):
    os.environ.pop(k, None)

sys.path.insert(0, str(ROOT / "backend"))

import pytest  # noqa: E402
from langchain_core.embeddings import Embeddings  # noqa: E402
from qdrant_client import QdrantClient  # noqa: E402


class HashEmbeddings(Embeddings):
    """Fast deterministic bag-of-words embedder (384-d) for tests that don't need semantics."""

    dim = 384

    def _vec(self, text):
        v = [0.0] * self.dim
        for tok in text.lower().split():
            h = int(hashlib.md5(tok.encode()).hexdigest(), 16)
            v[h % self.dim] += 1.0
        n = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / n for x in v]

    def embed_documents(self, texts):
        return [self._vec(t) for t in texts]

    def embed_query(self, text):
        return self._vec(text)


@pytest.fixture(autouse=True)
def fresh_state(monkeypatch, tmp_path):
    """Each test gets an empty Qdrant collection, an empty DB and the fast embedder."""
    import db
    import rag_service

    monkeypatch.setattr(db, "USER_DB_PATH", str(tmp_path / "test.db"))
    db.init_db()
    rag_service.set_client(QdrantClient(location=":memory:"))
    rag_service.set_embedder(HashEmbeddings())
    rag_service.set_reranker(None)
    yield
    rag_service.set_client(None)
    rag_service.set_embedder(None)


@pytest.fixture
def api_client():
    import main
    from fastapi.testclient import TestClient
    with TestClient(main.app) as c:
        yield c


def register(client, name):
    r = client.post("/auth/register", json={
        "username": name, "email": f"{name}@example.com", "password": "correct-horse-1",
    })
    assert r.status_code == 200, r.text
    return {"Authorization": f"Bearer {r.json()['access_token']}"}


@pytest.fixture
def two_users(api_client):
    return register(api_client, "alice"), register(api_client, "bob")

"""
db.py — SQLite metadata store: user accounts and per-tenant file records.

The `files` table is the source of truth for "what has this tenant uploaded"
(listing, counts, upload status). Chunk text and vectors live in Qdrant; this
table replaces the old zero-vector top_k=10000 scan of the vector indexes.
"""

import logging
import os
import sqlite3
import threading
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from config import USER_DB_PATH

logger = logging.getLogger(__name__)

_init_lock = threading.Lock()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def connect() -> sqlite3.Connection:
    conn = sqlite3.connect(USER_DB_PATH, timeout=10)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    with _init_lock:
        parent = os.path.dirname(os.path.abspath(USER_DB_PATH))
        os.makedirs(parent, exist_ok=True)
        with connect() as conn:
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS users (
                    user_id    TEXT PRIMARY KEY,
                    username   TEXT NOT NULL,
                    email      TEXT NOT NULL UNIQUE,
                    password   TEXT NOT NULL,
                    created_at TEXT NOT NULL DEFAULT (datetime('now'))
                );
                CREATE TABLE IF NOT EXISTS files (
                    file_id      TEXT PRIMARY KEY,
                    tenant_id    TEXT NOT NULL,
                    session_id   TEXT,
                    filename     TEXT NOT NULL,
                    content_type TEXT NOT NULL,
                    topic        TEXT,
                    stage        TEXT NOT NULL DEFAULT 'queued',
                    error        TEXT,
                    chunk_count  INTEGER NOT NULL DEFAULT 0,
                    sha256       TEXT,
                    created_at   TEXT NOT NULL,
                    updated_at   TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_files_tenant ON files(tenant_id);
            """)
    logger.info("✅ Metadata DB initialised at %s", USER_DB_PATH)


# ── Users ─────────────────────────────────────────────────────────────────────

def create_user(user_id: str, username: str, email: str, password_hash: str):
    with connect() as conn:
        conn.execute(
            "INSERT INTO users (user_id, username, email, password) VALUES (?,?,?,?)",
            (user_id, username, email, password_hash),
        )


def get_user_by_email(email: str) -> Optional[sqlite3.Row]:
    with connect() as conn:
        return conn.execute("SELECT * FROM users WHERE email=?", (email,)).fetchone()


def get_user(user_id: str) -> Optional[sqlite3.Row]:
    with connect() as conn:
        return conn.execute("SELECT * FROM users WHERE user_id=?", (user_id,)).fetchone()


def update_password(user_id: str, password_hash: str):
    with connect() as conn:
        conn.execute("UPDATE users SET password=? WHERE user_id=?", (password_hash, user_id))


# ── Files ─────────────────────────────────────────────────────────────────────

def add_file(file_id: str, tenant_id: str, filename: str, content_type: str,
             session_id: str = None, topic: str = None, sha256: str = None):
    now = _now()
    with connect() as conn:
        conn.execute(
            "INSERT INTO files (file_id, tenant_id, session_id, filename, content_type, topic,"
            " sha256, stage, created_at, updated_at) VALUES (?,?,?,?,?,?,?,'queued',?,?)",
            (file_id, tenant_id, session_id, filename, content_type, topic, sha256, now, now),
        )


def find_by_hash(tenant_id: str, sha256: str) -> List[Dict[str, Any]]:
    with connect() as conn:
        rows = conn.execute(
            "SELECT * FROM files WHERE tenant_id=? AND sha256=? AND stage != 'error'",
            (tenant_id, sha256),
        ).fetchall()
    return [dict(r) for r in rows]


def update_file(file_id: str, stage: str = None, error: str = None, chunk_count: int = None):
    sets, args = ["updated_at=?"], [_now()]
    if stage is not None:
        sets.append("stage=?"); args.append(stage)
        sets.append("error=?"); args.append(error)
    if chunk_count is not None:
        sets.append("chunk_count=?"); args.append(chunk_count)
    args.append(file_id)
    with connect() as conn:
        conn.execute(f"UPDATE files SET {', '.join(sets)} WHERE file_id=?", args)


def get_file(tenant_id: str, file_id: str) -> Optional[Dict[str, Any]]:
    with connect() as conn:
        row = conn.execute(
            "SELECT * FROM files WHERE tenant_id=? AND file_id=?", (tenant_id, file_id)
        ).fetchone()
    return dict(row) if row else None


def list_files(tenant_id: str, content_type: str = None, session_id: str = None,
               stage: str = None) -> List[Dict[str, Any]]:
    sql, args = "SELECT * FROM files WHERE tenant_id=?", [tenant_id]
    if content_type:
        sql += " AND content_type=?"; args.append(content_type)
    if session_id:
        sql += " AND session_id=?"; args.append(session_id)
    if stage:
        sql += " AND stage=?"; args.append(stage)
    sql += " ORDER BY created_at"
    with connect() as conn:
        return [dict(r) for r in conn.execute(sql, args).fetchall()]


def delete_file(tenant_id: str, file_id: str) -> bool:
    with connect() as conn:
        cur = conn.execute("DELETE FROM files WHERE tenant_id=? AND file_id=?", (tenant_id, file_id))
        return cur.rowcount > 0


def delete_tenant_files(tenant_id: str) -> int:
    with connect() as conn:
        return conn.execute("DELETE FROM files WHERE tenant_id=?", (tenant_id,)).rowcount

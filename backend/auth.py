"""
auth.py — Password hashing, signed access tokens and the FastAPI dependencies
that turn a bearer token into the caller's tenant.

The tenant is NEVER taken from the request body or query string: it is read
from a server-signed JWT, so a client cannot address another user's data.
"""

import hashlib
import hmac
import logging
import re
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Optional, Tuple

import jwt
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from werkzeug.security import check_password_hash, generate_password_hash

import db
from config import ADMIN_EMAILS, JWT_SECRET, JWT_TTL_HOURS

logger = logging.getLogger(__name__)

JWT_ALGORITHM = "HS256"
MIN_PASSWORD_LEN = 8
_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
_LEGACY_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")

_bearer = HTTPBearer(auto_error=False)


@dataclass(frozen=True)
class CurrentUser:
    user_id:   str
    username:  str
    email:     str
    tenant_id: str
    is_admin:  bool = False


def tenant_for(user_id: str) -> str:
    return f"u_{user_id}"


# ── Passwords ─────────────────────────────────────────────────────────────────

def hash_password(password: str) -> str:
    return generate_password_hash(password)   # salted scrypt (werkzeug default)


def verify_password(stored: str, password: str) -> Tuple[bool, bool]:
    """Return (ok, needs_rehash). Accepts legacy unsalted sha256 hashes once."""
    if _LEGACY_SHA256_RE.match(stored or ""):
        legacy = hashlib.sha256(password.encode("utf-8")).hexdigest()
        return hmac.compare_digest(stored, legacy), True
    try:
        return check_password_hash(stored, password), False
    except Exception:
        return False, False


def validate_registration(username: str, email: str, password: str):
    if not username.strip() or not email.strip() or not password:
        raise HTTPException(status_code=400, detail="username, email and password are all required")
    if not _EMAIL_RE.match(email.strip()):
        raise HTTPException(status_code=400, detail="Invalid email address")
    if len(password) < MIN_PASSWORD_LEN:
        raise HTTPException(status_code=400,
                            detail=f"Password must be at least {MIN_PASSWORD_LEN} characters")


def register_user(username: str, email: str, password: str) -> CurrentUser:
    validate_registration(username, email, password)
    user_id = str(uuid.uuid4())
    email = email.strip().lower()
    try:
        db.create_user(user_id, username.strip(), email, hash_password(password))
    except Exception as e:
        if "UNIQUE" in str(e):
            raise HTTPException(status_code=409, detail="Email is already registered")
        raise
    return _to_user(db.get_user(user_id))


def authenticate(email: str, password: str) -> CurrentUser:
    row = db.get_user_by_email(email.strip().lower())
    ok, needs_rehash = verify_password(row["password"], password) if row else (False, False)
    if not ok:
        raise HTTPException(status_code=401, detail="Invalid email or password")
    if needs_rehash:
        db.update_password(row["user_id"], hash_password(password))
        logger.info("🔐 Upgraded legacy password hash for user %s", row["user_id"][:8])
    return _to_user(row)


def _to_user(row) -> CurrentUser:
    return CurrentUser(
        user_id=row["user_id"], username=row["username"], email=row["email"],
        tenant_id=tenant_for(row["user_id"]),
        is_admin=row["email"].lower() in ADMIN_EMAILS,
    )


# ── Tokens ────────────────────────────────────────────────────────────────────

def issue_token(user: CurrentUser, ttl_hours: int = JWT_TTL_HOURS) -> str:
    now = datetime.now(timezone.utc)
    payload = {"sub": user.user_id, "iat": now, "exp": now + timedelta(hours=ttl_hours)}
    return jwt.encode(payload, JWT_SECRET, algorithm=JWT_ALGORITHM)


def decode_token(token: str) -> dict:
    try:
        return jwt.decode(token, JWT_SECRET, algorithms=[JWT_ALGORITHM], options={"require": ["sub", "exp"]})
    except jwt.ExpiredSignatureError:
        raise HTTPException(status_code=401, detail="Token expired",
                            headers={"WWW-Authenticate": "Bearer"})
    except jwt.InvalidTokenError:
        raise HTTPException(status_code=401, detail="Invalid token",
                            headers={"WWW-Authenticate": "Bearer"})


def user_payload(user: CurrentUser, token: Optional[str] = None) -> dict:
    out = {"user_id": user.user_id, "username": user.username, "email": user.email,
           "is_admin": user.is_admin}
    if token:
        out.update({"access_token": token, "token_type": "bearer"})
    return out


# ── FastAPI dependencies ──────────────────────────────────────────────────────

def get_current_user(creds: Optional[HTTPAuthorizationCredentials] = Depends(_bearer)) -> CurrentUser:
    if creds is None or creds.scheme.lower() != "bearer" or not creds.credentials:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Not authenticated",
                            headers={"WWW-Authenticate": "Bearer"})
    claims = decode_token(creds.credentials)
    row = db.get_user(claims["sub"])
    if not row:
        raise HTTPException(status_code=401, detail="User no longer exists")
    return _to_user(row)


def require_admin(user: CurrentUser = Depends(get_current_user)) -> CurrentUser:
    if not user.is_admin:
        raise HTTPException(status_code=403, detail="Admin only")
    return user

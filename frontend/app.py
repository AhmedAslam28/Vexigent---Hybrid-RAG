"""
app.py — Vexigent web UI (Flask)
================================
A thin server-side proxy in front of the FastAPI backend:
  • templates/auth.html, templates/index.html — page markup
  • static/css, static/js, static/img        — styles, client logic, logos
  • The backend issues a signed access token at login/register. It is kept in
    the HttpOnly session cookie and sent as `Authorization: Bearer` on every
    backend call. The browser never sees it and never sends a tenant/namespace.
  • No LLM API keys live here: the backend uses one server-side key.
"""

import logging
import os
import secrets
import uuid

import requests
from dotenv import load_dotenv
from flask import Flask, jsonify, redirect, render_template, request, session, url_for

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

load_dotenv()
API_URL = os.getenv("API_URL", "http://127.0.0.1:8000").strip().rstrip("/")
# Internal URL of the optional voice server (e.g. http://voice:5000 in compose).
VOICE_SERVER_URL  = (os.getenv("VOICE_SERVER_URL") or os.getenv("PUBLIC_URL") or "").strip().rstrip("/")
VOICE_ADMIN_TOKEN = os.getenv("VOICE_ADMIN_TOKEN", "")

app = Flask(__name__)
_secret = os.getenv("SECRET_KEY", "")
if not _secret:
    _secret = secrets.token_urlsafe(48)
    logger.warning("SECRET_KEY is not set — using a random per-process key (sessions reset on restart)")
app.secret_key = _secret
app.config.update(
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE="Lax",
    SESSION_COOKIE_SECURE=os.getenv("SESSION_COOKIE_SECURE", "false").lower() in ("1", "true", "yes"),
    MAX_CONTENT_LENGTH=int(os.getenv("MAX_REQUEST_MB", "200")) * 1024 * 1024,
)


# ─────────────────────────────────────────────────────────────────────────────
# Backend helpers
# ─────────────────────────────────────────────────────────────────────────────

def get_or_create_session():
    if "session_id" not in session:
        session["session_id"] = str(uuid.uuid4())
    return session["session_id"]


def api(endpoint: str) -> str:
    return f"{API_URL}/{endpoint.lstrip('/')}"


class BackendAuthError(Exception):
    pass


def backend(method: str, endpoint: str, **kwargs) -> requests.Response:
    """Call the backend with the user's bearer token. 401 → session cleared."""
    headers = kwargs.pop("headers", {}) or {}
    token = session.get("token")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    kwargs.setdefault("timeout", 30)
    resp = requests.request(method, api(endpoint), headers=headers, **kwargs)
    if resp.status_code == 401 and token:
        session.clear()
        raise BackendAuthError()
    return resp


def _detail(resp: requests.Response, default: str) -> str:
    try:
        body = resp.json()
        detail = body.get("detail") or body.get("error") or default
        return detail if isinstance(detail, str) else str(detail)
    except ValueError:
        return f"{default} ({resp.status_code})"


@app.errorhandler(BackendAuthError)
def _auth_expired(_e):
    return jsonify({"error": "Session expired — please sign in again."}), 401


def login_required(fn):
    from functools import wraps

    @wraps(fn)
    def wrapper(*args, **kwargs):
        if not session.get("token"):
            return jsonify({"error": "Not logged in"}), 401
        return fn(*args, **kwargs)
    return wrapper


def fetch_providers():
    """Fetch the configured model catalogue + domains from the backend."""
    try:
        resp = requests.get(api("models/"), timeout=10)
        if resp.status_code == 200:
            return resp.json()
    except Exception as e:
        logger.error(f"Error fetching providers: {e}")
    return {"providers": {}, "domains": ["General"], "architecture": "hybrid_prompt_rag_tool"}


# ─────────────────────────────────────────────────────────────────────────────
# Flask API proxy routes
# ─────────────────────────────────────────────────────────────────────────────

@app.route("/api/session/new", methods=["POST"])
@login_required
def new_session():
    session["session_id"] = str(uuid.uuid4())
    return jsonify({"session_id": session["session_id"]})


@app.route("/api/models", methods=["GET"])
def get_models():
    return jsonify(fetch_providers())


@app.route("/api/chat", methods=["POST"])
@login_required
def chat():
    data  = request.json or {}
    query = data.get("query", "")
    if not query:
        return jsonify({"error": "No query provided"}), 400

    payload = {
        "session_id":         get_or_create_session(),
        "query":              query,
        "model_name":         data.get("model_name"),
        "domain":             data.get("domain", "General"),
        "top_k":              data.get("top_k", 8),
        "use_reranker":       data.get("use_reranker"),
        "use_query_rewriter": data.get("use_query_rewriter", False),
        "content_types":      data.get("content_types", ["text", "image", "audio", "video"]),
    }
    endpoint = "query-agent/" if data.get("agent_mode") else "query/"
    try:
        resp = backend("POST", endpoint, json=payload, timeout=120)
        if resp.status_code == 200:
            result = resp.json()
            return jsonify({"answer": result.get("answer", "No answer."),
                            "explanation": result.get("explanation", "")})
        return jsonify({"error": _detail(resp, "Query failed")}), resp.status_code
    except BackendAuthError:
        raise
    except Exception as e:
        return jsonify({"error": str(e)}), 502


@app.route("/api/session-info", methods=["GET"])
@login_required
def session_info():
    session_id = get_or_create_session()
    try:
        logs_r   = backend("GET", f"sessions/{session_id}/logs", timeout=10)
        topics_r = backend("GET", f"sessions/{session_id}/topics", timeout=10)
        logs   = logs_r.json()   if logs_r.status_code   == 200 else {}
        topics = topics_r.json() if topics_r.status_code == 200 else {}
        return jsonify({"session_id": session_id, "logs": logs, "topics": topics})
    except BackendAuthError:
        raise
    except Exception as e:
        return jsonify({"error": str(e), "session_id": session_id}), 502


@app.route("/api/upload", methods=["POST"])
@login_required
def upload():
    session_id = get_or_create_session()
    files      = request.files.getlist("files")
    topic      = request.form.get("topic", "")
    overwrite  = request.form.get("overwrite", "false").lower() == "true"
    if not files:
        return jsonify({"status": "No files provided"}), 400
    try:
        # Stream werkzeug's spooled file objects straight through — no f.read().
        files_to_send = [("files", (f.filename, f.stream, f.mimetype)) for f in files]
        data = {"session_id": session_id, "overwrite": str(overwrite).lower()}
        if topic:
            data["topic"] = topic
        resp = backend("POST", "upload/", files=files_to_send, data=data, timeout=300)
        if resp.status_code == 200:
            result = resp.json()
            return jsonify({"status":     result.get("status", "Uploaded"),
                            "success":    result.get("success", True),
                            "session_id": session_id,
                            "upload_ids": result.get("upload_ids", [])})
        return jsonify({"status": _detail(resp, "Upload failed"), "success": False,
                        "upload_ids": []}), resp.status_code
    except BackendAuthError:
        raise
    except Exception as e:
        return jsonify({"status": str(e), "success": False}), 502


@app.route("/api/website", methods=["POST"])
@login_required
def process_website():
    session_id = get_or_create_session()
    url = (request.json or {}).get("url", "")
    if not url:
        return jsonify({"status": "No URL provided"}), 400
    try:
        resp = backend("POST", "website/", json={"url": url, "session_id": session_id}, timeout=30)
        if resp.status_code == 200:
            return jsonify({"status": resp.json().get("status", "Done"), "session_id": session_id,
                            "upload_ids": resp.json().get("upload_ids", [])})
        return jsonify({"status": _detail(resp, "Website error")}), resp.status_code
    except BackendAuthError:
        raise
    except Exception as e:
        return jsonify({"status": str(e)}), 502


@app.route("/api/upload-status/<upload_id>", methods=["GET"])
@login_required
def get_upload_status(upload_id):
    try:
        resp = backend("GET", f"upload-status/{upload_id}", timeout=10)
        return jsonify(resp.json()), resp.status_code
    except BackendAuthError:
        raise
    except Exception as e:
        return jsonify({"error": str(e)}), 502


@app.route("/api/call-support", methods=["POST"])
@login_required
def call_support():
    """
    Proxy route for the support widget's 'Call Me' button.
    Forwards phone_number to the voice server's /make-call with the server-side
    VOICE_ADMIN_TOKEN. Neither the voice URL nor the token reach the browser.
    """
    if not VOICE_SERVER_URL or not VOICE_ADMIN_TOKEN:
        return jsonify({"error": "Support service is not configured. Please contact admin."}), 503

    data         = request.get_json(silent=True) or {}
    phone_number = str(data.get("phone_number", "")).strip()
    if not phone_number:
        return jsonify({"error": "phone_number is required"}), 400

    try:
        resp = requests.post(
            f"{VOICE_SERVER_URL}/make-call",
            json={"phone_number": phone_number},
            headers={"Authorization": f"Bearer {VOICE_ADMIN_TOKEN}"},
            timeout=15,
        )
        return jsonify(resp.json()), resp.status_code
    except Exception as e:
        logger.error(f"[call-support] proxy error: {e}")
        return jsonify({"error": "Support service unreachable. Please try again later."}), 503


@app.route("/api/db-files", methods=["GET"])
@login_required
def get_db_files():
    """The current user's indexed files (sidebar DB panel)."""
    try:
        resp = backend("GET", "db-files/", timeout=15)
        if resp.status_code == 200:
            return jsonify(resp.json())
        return jsonify({"files": [], "error": f"Backend {resp.status_code}"}), 200
    except BackendAuthError:
        raise
    except Exception as e:
        return jsonify({"files": [], "error": str(e)}), 200


@app.route("/api/files/<file_id>", methods=["DELETE"])
@login_required
def delete_file(file_id):
    try:
        resp = backend("DELETE", f"files/{file_id}", timeout=30)
        return jsonify(resp.json()), resp.status_code
    except BackendAuthError:
        raise
    except Exception as e:
        return jsonify({"error": str(e)}), 502


@app.route("/api/reset", methods=["POST"])
@login_required
def reset():
    """Deletes ONLY the current user's documents."""
    session_id = get_or_create_session()
    try:
        resp = backend("POST", "reset/", data={"session_id": session_id}, timeout=60)
        return jsonify(resp.json()), resp.status_code
    except BackendAuthError:
        raise
    except Exception as e:
        return jsonify({"status": str(e)}), 502


# ─────────────────────────────────────────────────────────────────────────────
# AUTH ROUTES — login / register / logout / current user
# ─────────────────────────────────────────────────────────────────────────────

def _start_session(data: dict):
    session.clear()
    session["token"] = data["access_token"]
    session["user"] = {"user_id": data["user_id"], "username": data["username"],
                       "email": data["email"]}
    session["session_id"] = str(uuid.uuid4())


@app.route("/login")
def login_page():
    if session.get("token"):
        return redirect(url_for("index"))
    return render_template("auth.html", mode="login")


@app.route("/register")
def register_page():
    if session.get("token"):
        return redirect(url_for("index"))
    return render_template("auth.html", mode="register")


@app.route("/api/auth/register", methods=["POST"])
def api_register():
    data = request.json or {}
    username = data.get("username", "").strip()
    email    = data.get("email", "").strip().lower()
    password = data.get("password", "")
    if not username or not email or not password:
        return jsonify({"error": "All fields are required"}), 400
    try:
        resp = requests.post(api("auth/register"),
                             json={"username": username, "email": email, "password": password},
                             timeout=10)
        if resp.status_code == 200:
            _start_session(resp.json())
            return jsonify({"ok": True, "user": session["user"]})
        return jsonify({"error": _detail(resp, "Registration failed")}), resp.status_code
    except Exception as e:
        return jsonify({"error": str(e)}), 502


@app.route("/api/auth/login", methods=["POST"])
def api_login():
    data = request.json or {}
    email    = data.get("email", "").strip().lower()
    password = data.get("password", "")
    if not email or not password:
        return jsonify({"error": "Email and password are required"}), 400
    try:
        resp = requests.post(api("auth/login"), json={"email": email, "password": password}, timeout=10)
        if resp.status_code == 200:
            _start_session(resp.json())
            return jsonify({"ok": True, "user": session["user"]})
        return jsonify({"error": _detail(resp, "Login failed")}), resp.status_code
    except Exception as e:
        return jsonify({"error": str(e)}), 502


@app.route("/api/auth/logout", methods=["POST"])
def api_logout():
    session.clear()
    return jsonify({"ok": True})


@app.route("/api/auth/me", methods=["GET"])
@login_required
def api_me():
    """Validates the token with the backend (expired tokens → 401 → login page)."""
    try:
        resp = backend("GET", "auth/me", timeout=10)
        if resp.status_code == 200:
            return jsonify(resp.json())
        return jsonify({"error": _detail(resp, "Auth error")}), resp.status_code
    except BackendAuthError:
        raise
    except Exception:
        return jsonify(session.get("user") or {}), 200


@app.route("/")
def index():
    if not session.get("token"):
        return redirect(url_for("login_page"))
    return render_template("index.html")


if __name__ == "__main__":
    host = os.getenv("FRONTEND_HOST", "127.0.0.1")
    port = int(os.getenv("FRONTEND_PORT", "7860"))
    logger.info(f"🚀 Vexigent UI running at http://{host}:{port} (backend {API_URL})")
    app.run(host=host, port=port, debug=False)

"""Boot smoke tests: FastAPI app, Flask frontend, removed routes."""

import importlib
import sys

from conftest import ROOT


def test_fastapi_boots_and_serves_public_routes(api_client):
    assert api_client.get("/health/").json()["status"] == "healthy"
    models = api_client.get("/models/").json()
    assert models["default_model"] == "openai/gpt-4o-mini"
    assert "openai/gpt-4o-mini" in models["providers"]["openai"]
    assert "anthropic/claude-sonnet-4-5" in models["providers"]["anthropic"]


def test_removed_and_alias_routes_are_gone(api_client):
    paths = set(api_client.get("/openapi.json").json()["paths"])
    for gone in ("/directory/", "/gdrive/", "/query-enhanced/", "/query-topic/", "/test-openai/"):
        assert gone not in paths
    assert {"/query/", "/query-agent/", "/upload/", "/db-files/", "/files/{file_id}"} <= paths


def test_register_login_me_flow(api_client):
    r = api_client.post("/auth/register", json={"username": "c", "email": "c@example.com", "password": "short"})
    assert r.status_code == 400   # password policy
    r = api_client.post("/auth/register", json={"username": "c", "email": "c@example.com", "password": "long-enough-pw"})
    assert r.status_code == 200 and "access_token" in r.json()
    assert api_client.post("/auth/register", json={"username": "c", "email": "c@example.com",
                                                   "password": "long-enough-pw"}).status_code == 409
    assert api_client.post("/auth/login", json={"email": "c@example.com", "password": "wrong-pw-123"}).status_code == 401
    tok = api_client.post("/auth/login", json={"email": "C@example.com", "password": "long-enough-pw"}).json()["access_token"]
    me = api_client.get("/auth/me", headers={"Authorization": f"Bearer {tok}"}).json()
    assert me["email"] == "c@example.com" and "password" not in me


def test_passwords_are_salted_and_legacy_hashes_upgrade(api_client):
    import hashlib
    import db
    api_client.post("/auth/register", json={"username": "d", "email": "d@example.com", "password": "pw-number-one"})
    stored = db.get_user_by_email("d@example.com")["password"]
    assert stored != hashlib.sha256(b"pw-number-one").hexdigest() and stored.startswith(("scrypt:", "pbkdf2:"))
    # simulate an account created by the old code (unsalted sha256)
    db.update_password(db.get_user_by_email("d@example.com")["user_id"], hashlib.sha256(b"old-pw-123").hexdigest())
    assert api_client.post("/auth/login", json={"email": "d@example.com", "password": "old-pw-123"}).status_code == 200
    assert db.get_user_by_email("d@example.com")["password"].startswith(("scrypt:", "pbkdf2:"))


def _frontend():
    sys.path.insert(0, str(ROOT / "frontend"))
    if "app" in sys.modules:
        del sys.modules["app"]
    return importlib.import_module("app")


def test_flask_frontend_imports_and_renders():
    fe = _frontend()
    c = fe.app.test_client()
    r = c.get("/")
    assert r.status_code == 302 and "/login" in r.headers["Location"]
    page = c.get("/login")
    assert page.status_code == 200
    html = page.get_data(as_text=True)
    assert "/static/img/logo-auth.png" in html and "base64," not in html
    assert c.get("/static/img/logo.png").status_code == 200
    assert c.get("/static/js/app.js").status_code == 200
    # API proxies refuse anonymous use
    assert c.post("/api/chat", json={"query": "x"}).status_code == 401
    assert c.post("/api/reset").status_code == 401


def test_frontend_never_stores_api_keys():
    fe = _frontend()
    c = fe.app.test_client()
    assert c.post("/api/save-keys", json={"openai": "sk-x"}).status_code in (404, 405)
    src = (ROOT / "frontend" / "app.py").read_text(encoding="utf-8")
    assert "api_key_" not in src and "hybrid-rag-tool-secret" not in src


def test_index_page_renders_for_logged_in_user():
    fe = _frontend()
    c = fe.app.test_client()
    with c.session_transaction() as s:
        s["token"] = "t"
        s["user"] = {"user_id": "1", "username": "u", "email": "u@example.com"}
    html = c.get("/").get_data(as_text=True)
    assert "/static/js/app.js" in html and "/static/css/app.css" in html
    assert "API Key" not in html and "tab-api-keys" not in html

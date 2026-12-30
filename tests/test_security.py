"""SSRF guard and upload sanitisation."""

import io
import os

import pytest

import main
import security
from security import FetchError, UnsafeURLError, check_url, safe_display_name, safe_fetch

PUBLIC_IP = "93.184.216.34"


@pytest.fixture
def fake_dns(monkeypatch):
    table = {
        "example.com": [PUBLIC_IP],
        "public.test": [PUBLIC_IP],
        "internal.test": ["10.0.0.5"],
        "metadata.test": ["169.254.169.254"],
        "mixed.test": [PUBLIC_IP, "127.0.0.1"],
        "v6local.test": ["::1"],
        "mapped.test": ["::ffff:127.0.0.1"],
        "cgnat.test": ["100.64.1.1"],
    }

    def resolve(host, port):
        if host in table:
            return set(table[host])
        try:
            import ipaddress
            ipaddress.ip_address(host)
            return {host}
        except ValueError:
            import socket
            raise socket.gaierror("unknown host")
    monkeypatch.setattr(security, "resolve_host", resolve)


# ── check_url ─────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("url", [
    "http://127.0.0.1/", "http://localhost.internal.test/", "http://10.1.2.3/admin",
    "http://192.168.1.1/", "http://172.16.0.1/", "http://169.254.169.254/latest/meta-data/",
    "http://internal.test/", "http://metadata.test/", "http://mixed.test/",
    "http://v6local.test/", "http://mapped.test/", "http://cgnat.test/", "http://[::1]/",
    "http://0.0.0.0/",
])
def test_blocks_non_public_destinations(fake_dns, url):
    with pytest.raises(UnsafeURLError):
        check_url(url)


@pytest.mark.parametrize("url", [
    "file:///etc/passwd", "ftp://example.com/x", "gopher://example.com/", "javascript:alert(1)",
    "http://user:pw@example.com/", "http:///nohost", "http://example.com:99999/",
])
def test_blocks_bad_schemes_and_malformed(fake_dns, url):
    with pytest.raises(UnsafeURLError):
        check_url(url)


def test_allows_public_http_and_https(fake_dns):
    assert check_url("https://example.com/page") == "https://example.com/page"
    assert check_url("http://public.test:8080/x")


# ── safe_fetch (redirects, size cap) ──────────────────────────────────────────

class FakeResp:
    def __init__(self, status=200, headers=None, body=b""):
        self.status_code, self.headers, self._body = status, headers or {}, body

    def iter_content(self, n):
        for i in range(0, len(self._body), n):
            yield self._body[i:i + n]

    def close(self):
        pass


class FakeSession:
    def __init__(self, responses):
        self.responses, self.calls = dict(responses), []

    def get(self, url, **kw):
        assert kw["allow_redirects"] is False   # redirects must be manual
        self.calls.append(url)
        return self.responses[url]


def test_redirect_to_private_ip_is_blocked(fake_dns):
    s = FakeSession({"http://example.com/": FakeResp(302, {"Location": "http://169.254.169.254/latest"})})
    with pytest.raises(UnsafeURLError):
        safe_fetch("http://example.com/", timeout=5, max_bytes=1000, session=s)
    assert s.calls == ["http://example.com/"]


def test_follows_safe_redirects_up_to_limit(fake_dns):
    ok = FakeSession({
        "http://example.com/a": FakeResp(301, {"Location": "/b"}),
        "http://example.com/b": FakeResp(200, {"Content-Type": "text/html"}, b"<p>hi</p>"),
    })
    res = safe_fetch("http://example.com/a", timeout=5, max_bytes=1000, session=ok)
    assert res.content == b"<p>hi</p>" and res.url == "http://example.com/b"

    loop = FakeSession({f"http://example.com/{i}": FakeResp(302, {"Location": f"/{i + 1}"}) for i in range(10)})
    with pytest.raises(FetchError, match="Too many redirects"):
        safe_fetch("http://example.com/0", timeout=5, max_bytes=1000, session=loop)
    assert len(loop.calls) == 4   # initial + 3 redirects


def test_response_size_cap(fake_dns):
    big = FakeSession({"http://example.com/": FakeResp(200, {}, b"x" * 5000)})
    with pytest.raises(FetchError, match="larger"):
        safe_fetch("http://example.com/", timeout=5, max_bytes=1000, session=big)
    declared = FakeSession({"http://example.com/": FakeResp(200, {"Content-Length": "999999"}, b"x")})
    with pytest.raises(FetchError, match="larger"):
        safe_fetch("http://example.com/", timeout=5, max_bytes=1000, session=declared)


def test_website_endpoint_rejects_private_url(api_client, two_users, fake_dns):
    alice, _ = two_users
    r = api_client.post("/website/", headers=alice, json={"url": "http://169.254.169.254/latest/meta-data/"})
    assert r.status_code == 400
    r = api_client.post("/website/", headers=alice, json={"url": "file:///etc/passwd"})
    assert r.status_code == 400


# ── Uploads ───────────────────────────────────────────────────────────────────

def test_display_name_strips_paths():
    assert safe_display_name("../../etc/passwd") == "passwd"
    assert safe_display_name("..\\..\\windows\\win.ini") == "win.ini"
    assert safe_display_name("") == "upload"
    assert "/" not in safe_display_name("a/b/<script>.txt")


def test_traversal_filename_is_stored_under_random_name(api_client, two_users, monkeypatch):
    alice, _ = two_users
    seen = {}
    real_task = main.ingest_file_task

    def spy(path, file_id, tenant_id, display_name, *a):
        seen.update(path=path, display_name=display_name)
        real_task(path, file_id, tenant_id, display_name, *a)

    monkeypatch.setattr(main, "ingest_file_task", spy)
    r = api_client.post("/upload/", headers=alice,
                        files=[("files", ("../../../../evil.txt", io.BytesIO(b"hello world"), "text/plain"))])
    assert r.status_code == 200 and r.json()["success"]
    upload_dir = os.path.realpath(main.UPLOAD_DIR)
    assert os.path.dirname(os.path.realpath(seen["path"])) == upload_dir
    assert "evil" not in os.path.basename(seen["path"])          # UUID name on disk
    assert seen["display_name"] == "evil.txt"
    assert not os.path.exists(seen["path"])                       # temp file cleaned up
    files = api_client.get("/db-files/", headers=alice).json()["files"]
    assert files[0]["filename"] == "evil.txt"


@pytest.mark.parametrize("name", ["payload.exe", "script.sh", "noext", "page.html", "x.php"])
def test_bad_extension_rejected(api_client, two_users, name):
    alice, _ = two_users
    r = api_client.post("/upload/", headers=alice, files=[("files", (name, io.BytesIO(b"data"), "application/octet-stream"))])
    assert r.status_code == 415
    assert os.listdir(main.UPLOAD_DIR) == [] if os.path.isdir(main.UPLOAD_DIR) else True


def test_size_limit_enforced(api_client, two_users, monkeypatch):
    alice, _ = two_users
    monkeypatch.setattr(main, "MAX_UPLOAD_BYTES", 1024)
    r = api_client.post("/upload/", headers=alice,
                        files=[("files", ("big.txt", io.BytesIO(b"a" * 5000), "text/plain"))])
    assert r.status_code == 413
    r = api_client.post("/upload/", headers=alice,
                        files=[("files", ("small.txt", io.BytesIO(b"a" * 100), "text/plain"))])
    assert r.status_code == 200


def test_duplicate_upload_detected_per_tenant(api_client, two_users):
    alice, bob = two_users
    f = lambda: [("files", ("same.txt", io.BytesIO(b"identical content here"), "text/plain"))]  # noqa: E731
    assert api_client.post("/upload/", headers=alice, files=f()).json()["success"]
    dup = api_client.post("/upload/", headers=alice, files=f()).json()
    assert dup["success"] is False and "already exists" in dup["status"]
    assert api_client.post("/upload/", headers=bob, files=f()).json()["success"]   # other tenant: fine


def test_removed_dangerous_endpoints(api_client, two_users):
    alice, _ = two_users
    assert api_client.post("/directory/", headers=alice, json={"directory_path": "/etc"}).status_code == 404
    assert api_client.post("/gdrive/", headers=alice, json={}).status_code == 404
    assert api_client.post("/s3/", headers=alice, json={"bucket_name": "b"}).status_code == 403

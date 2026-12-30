"""
security.py — Input hardening for anything that touches the network or disk.

Exports
-------
UnsafeURLError / FetchError
check_url()            Validate scheme + resolve DNS + reject non-public IPs.
safe_fetch()           GET with SSRF guard, manual re-checked redirects,
                       timeout and response-size cap.
safe_display_name()    Original filename reduced to a harmless display string.
save_upload()          Stream an UploadFile to disk under a random name,
                       enforcing the extension allowlist and size limit.
"""

import hashlib
import ipaddress
import logging
import os
import re
import socket
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Tuple
from urllib.parse import urljoin, urlsplit

import requests

logger = logging.getLogger(__name__)

MAX_REDIRECTS = 3
_COPY_CHUNK = 1024 * 1024


class UnsafeURLError(ValueError):
    """URL rejected by the SSRF guard."""


class FetchError(RuntimeError):
    """URL was allowed but fetching it failed (status, size, timeout...)."""


class UploadRejected(ValueError):
    def __init__(self, message: str, status_code: int = 400):
        super().__init__(message)
        self.status_code = status_code


# ─────────────────────────────────────────────────────────────────────────────
# SSRF GUARD
# ─────────────────────────────────────────────────────────────────────────────

def _ip_is_public(ip: ipaddress._BaseAddress) -> bool:
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    return not (
        ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved
        or ip.is_multicast or ip.is_unspecified or not ip.is_global
    )


def resolve_host(host: str, port: int) -> Iterable[str]:
    infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    return {info[4][0] for info in infos}


def check_url(url: str) -> str:
    """Raise UnsafeURLError unless `url` is http(s) and every resolved IP is public."""
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https"):
        raise UnsafeURLError("Only http:// and https:// URLs are allowed")
    host = parts.hostname
    if not host:
        raise UnsafeURLError("URL has no host")
    if parts.username or parts.password:
        raise UnsafeURLError("Credentials in URLs are not allowed")
    try:
        port = parts.port or (443 if parts.scheme == "https" else 80)
    except ValueError:
        raise UnsafeURLError("Invalid port")
    try:
        addrs = resolve_host(host, port)
    except socket.gaierror:
        raise UnsafeURLError(f"Cannot resolve host {host!r}")
    if not addrs:
        raise UnsafeURLError(f"Cannot resolve host {host!r}")
    for addr in addrs:
        ip = ipaddress.ip_address(addr.split("%")[0])
        if not _ip_is_public(ip):
            raise UnsafeURLError(f"Host {host!r} resolves to a non-public address")
    return url


@dataclass
class FetchResult:
    url: str
    content: bytes
    content_type: str


def safe_fetch(url: str, timeout: float, max_bytes: int,
               session: requests.Session = None) -> FetchResult:
    """
    Fetch a public URL. Redirects are followed manually (max 3) and every hop
    is re-validated, so a public URL cannot bounce the server to 169.254.169.254.

    Residual risk: DNS can change between the check and the connect (rebinding).
    Run the backend with egress restrictions in production for defence in depth.
    """
    http = session or requests.Session()
    current = url
    for _hop in range(MAX_REDIRECTS + 1):
        check_url(current)
        try:
            resp = http.get(current, allow_redirects=False, stream=True, timeout=(5, timeout),
                            headers={"User-Agent": "Vexigent-Ingest/1.0"})
        except requests.RequestException as e:
            raise FetchError(f"Request failed: {e}") from e
        try:
            if resp.status_code in (301, 302, 303, 307, 308):
                location = resp.headers.get("Location")
                if not location:
                    raise FetchError("Redirect without Location header")
                current = urljoin(current, location)
                continue
            if resp.status_code != 200:
                raise FetchError(f"HTTP {resp.status_code}")
            declared = resp.headers.get("Content-Length")
            if declared and declared.isdigit() and int(declared) > max_bytes:
                raise FetchError(f"Response larger than {max_bytes} bytes")
            buf = bytearray()
            for chunk in resp.iter_content(64 * 1024):
                buf.extend(chunk)
                if len(buf) > max_bytes:
                    raise FetchError(f"Response larger than {max_bytes} bytes")
            return FetchResult(url=current, content=bytes(buf),
                               content_type=resp.headers.get("Content-Type", ""))
        finally:
            resp.close()
    raise FetchError(f"Too many redirects (max {MAX_REDIRECTS})")


# ─────────────────────────────────────────────────────────────────────────────
# UPLOADS
# ─────────────────────────────────────────────────────────────────────────────

_UNSAFE_CHARS = re.compile(r"[^\w.\- ()\[\]]+", re.UNICODE)


def safe_display_name(filename: str, max_len: int = 120) -> str:
    """Strip any path component and odd characters. Used for display ONLY, never for paths."""
    name = (filename or "").replace("\\", "/").split("/")[-1]
    name = _UNSAFE_CHARS.sub("_", name).strip(" .")
    if len(name) > max_len:
        stem, ext = os.path.splitext(name)
        name = stem[: max_len - len(ext)] + ext
    return name or "upload"


def file_extension(filename: str) -> str:
    return Path(safe_display_name(filename)).suffix.lower()


def save_upload(fileobj, filename: str, dest_dir: str, allowed_extensions: Iterable[str],
                max_bytes: int) -> Tuple[str, str, int]:
    """
    Copy an upload stream to `dest_dir/<uuid><ext>` in 1 MiB chunks.
    Returns (path, sha256_hex, size). Raises UploadRejected.
    """
    ext = file_extension(filename)
    if ext not in set(allowed_extensions):
        raise UploadRejected(f"File type {ext or '(none)'} is not allowed", 415)
    os.makedirs(dest_dir, exist_ok=True)
    path = os.path.join(dest_dir, f"{uuid.uuid4().hex}{ext}")
    digest, size = hashlib.sha256(), 0
    try:
        with open(path, "wb") as out:
            while True:
                chunk = fileobj.read(_COPY_CHUNK)
                if not chunk:
                    break
                size += len(chunk)
                if size > max_bytes:
                    raise UploadRejected(f"File exceeds the {max_bytes // (1024 * 1024)} MB limit", 413)
                digest.update(chunk)
                out.write(chunk)
    except Exception:
        if os.path.exists(path):
            os.remove(path)
        raise
    if size == 0:
        os.remove(path)
        raise UploadRejected("File is empty")
    return path, digest.hexdigest(), size

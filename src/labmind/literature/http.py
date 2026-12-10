"""Minimal HTTP client for the literature APIs: rate limits, retries, size caps.

Only the standard library is used. Requests identify themselves with a
generic User-Agent; nothing about the user or project is sent beyond the
query itself.
"""

from __future__ import annotations

import functools
import http.client
import json
import os
import ssl
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

from labmind import __version__

USER_AGENT = f"labmind/{__version__} (research literature client)"
_LOCK = threading.Lock()
_LAST_CALL: dict[str, float] = {}


class HttpError(RuntimeError):
    def __init__(self, message: str, status: int | None = None):
        super().__init__(message)
        self.status = status


# CA bundles used when Python's own default paths hold no certificates (python.org builds for
# macOS before "Install Certificates.command" has been run, minimal containers).
_SYSTEM_CA_FILES = ("/etc/ssl/cert.pem", "/etc/ssl/certs/ca-certificates.crt", "/etc/pki/tls/certs/ca-bundle.crt")


@functools.lru_cache(maxsize=1)
def ssl_context() -> ssl.SSLContext:
    """Default TLS context, falling back to certifi or the OS bundle if Python has no CA certs."""
    if os.environ.get("SSL_CERT_FILE") or os.environ.get("SSL_CERT_DIR"):
        return ssl.create_default_context()
    paths = ssl.get_default_verify_paths()
    if (paths.cafile and os.path.isfile(paths.cafile)) or (paths.capath and os.path.isdir(paths.capath)
                                                           and any(os.scandir(paths.capath))):
        return ssl.create_default_context()
    try:
        import certifi

        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        pass
    for cafile in _SYSTEM_CA_FILES:
        if os.path.isfile(cafile):
            return ssl.create_default_context(cafile=cafile)
    return ssl.create_default_context()


def _wait_turn(host: str, min_interval: float) -> None:
    if min_interval <= 0:
        return
    with _LOCK:
        last = _LAST_CALL.get(host, 0.0)
        delay = last + min_interval - time.monotonic()
        if delay > 0:
            time.sleep(delay)
        _LAST_CALL[host] = time.monotonic()


def get(url: str, params: dict[str, Any] | None = None, headers: dict[str, str] | None = None,
        timeout: float = 60.0, max_bytes: int | None = None, min_interval: float = 0.0,
        retry_delays: tuple[float, ...] = (5.0, 15.0, 45.0), max_wait: float = 120.0) -> tuple[bytes, dict]:
    """GET ``url``; retries 429/5xx and truncated reads; returns (body, info)."""
    if params:
        url = f"{url}?{urllib.parse.urlencode(params, doseq=True)}"
    host = urllib.parse.urlparse(url).netloc
    req_headers = {"User-Agent": USER_AGENT}
    req_headers.update(headers or {})
    waited = 0.0
    attempt = 0
    while True:
        _wait_turn(host, min_interval)
        req = urllib.request.Request(url, headers=req_headers)
        try:
            with urllib.request.urlopen(req, timeout=timeout, context=ssl_context()) as resp:
                if max_bytes is not None:
                    body = resp.read(max_bytes + 1)
                    if len(body) > max_bytes:
                        raise HttpError(f"response from {host} exceeds {max_bytes} bytes")
                else:
                    body = resp.read()
                info = {"status": resp.status, "url": resp.geturl(), "headers": dict(resp.headers.items())}
                return body, info
        except urllib.error.HTTPError as exc:
            status = exc.code
            retry_after = exc.headers.get("Retry-After") if exc.headers else None
            if status in (429, 500, 502, 503, 504) and attempt < len(retry_delays):
                delay = retry_delays[attempt]
                if retry_after and retry_after.isdigit():
                    delay = max(delay, float(retry_after))
                if waited + delay <= max_wait:
                    time.sleep(delay)
                    waited += delay
                    attempt += 1
                    continue
            raise HttpError(f"HTTP {status} from {host}: {exc.reason}", status) from exc
        except (http.client.IncompleteRead, urllib.error.URLError, TimeoutError, ConnectionError) as exc:
            reason = getattr(exc, "reason", exc)
            if isinstance(reason, ssl.SSLError):  # not transient: do not retry
                raise HttpError(f"TLS error talking to {host}: {reason}. If certificates are missing, set "
                                "SSL_CERT_FILE to a CA bundle or `pip install certifi`") from exc
            if attempt < len(retry_delays) and waited + retry_delays[attempt] <= max_wait:
                time.sleep(retry_delays[attempt])
                waited += retry_delays[attempt]
                attempt += 1
                continue
            raise HttpError(f"request to {host} failed: {exc}") from exc


def get_json(url: str, params: dict[str, Any] | None = None, **kwargs: Any) -> Any:
    body, _ = get(url, params, **kwargs)
    try:
        return json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise HttpError(f"invalid JSON from {url}: {exc}") from exc

"""Resume and HTTP range contracts for RK artifact downloads.

The handlers deliberately advertise the complete response length before
closing a response early.  This exercises the same incomplete-read path that
an interrupted Hugging Face transfer takes, while keeping the tests local.
"""

from __future__ import annotations

import hashlib
import concurrent.futures
import http.server
import threading
from pathlib import Path

import pytest

from server.core import rk_artifacts


class _RangeHandler(http.server.BaseHTTPRequestHandler):
    payload = b""
    fail_prefix: int | None = None
    failures_remaining = 0
    requests: list[tuple[str | None, str, int | None]] = []
    mode = "range"
    status_sequence: list[int] = []
    plain_status = 200
    plain_declared: str | None = None
    plain_body: bytes | None = None

    def do_GET(self):  # noqa: N802
        range_header = self.headers.get("Range")
        start = None
        if range_header:
            assert range_header.startswith("bytes=")
            start = int(range_header.split("=", 1)[1].split("-", 1)[0])
        self.__class__.requests.append((range_header, self.command, start))
        if self.mode == "plain":
            body = self.plain_body or self.payload
            self.send_response(self.plain_status)
            if self.plain_declared is not None:
                self.send_header("Content-Length", self.plain_declared)
            self.end_headers()
            self.wfile.write(body)
            self.wfile.flush()
            return
        if self.status_sequence:
            status = self.status_sequence.pop(0)
            if status != 200:
                self.send_response(status)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
        if self.mode in ("bad-range", "bad-total"):
            response_start = 0 if self.mode == "bad-range" else (start or 0)
            body = self.payload[response_start:]
            self.send_response(206)
            self.send_header("Content-Length", str(len(body)))
            total = len(self.payload) + 1 if self.mode == "bad-total" else len(self.payload)
            self.send_header("Content-Range", f"bytes {response_start}-{len(self.payload)-1}/{total}")
            self.end_headers()
            self.wfile.write(body)
            return
        if self.mode == "ignore-range" or start is None:
            body = self.payload
            status = 200
            content_range = None
            if self.fail_prefix is not None and self.failures_remaining:
                body = self.payload[: self.fail_prefix]
                type(self).failures_remaining -= 1
                self.send_response(status)
                self.send_header("Content-Length", str(len(self.payload)))
                self.end_headers()
                self.wfile.write(body)
                self.wfile.flush()
                self.connection.shutdown(1)
                return
        else:
            assert start <= len(self.payload)
            body = self.payload[start:]
            status = 206
            content_range = f"bytes {start}-{len(self.payload)-1}/{len(self.payload)}"
        self.send_response(status)
        self.send_header("Content-Length", str(len(body)))
        if content_range:
            self.send_header("Content-Range", content_range)
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *_args):
        return


@pytest.fixture()
def range_server():
    _RangeHandler.requests = []
    _RangeHandler.payload = b""
    _RangeHandler.fail_prefix = None
    _RangeHandler.failures_remaining = 0
    _RangeHandler.mode = "range"
    _RangeHandler.status_sequence = []
    _RangeHandler.plain_status = 200
    _RangeHandler.plain_declared = None
    _RangeHandler.plain_body = None
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _RangeHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/artifact", _RangeHandler
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def _part_file(dest: Path, digest: str) -> Path:
    candidates = [p for p in dest.parent.iterdir() if p == dest.with_name(f".{dest.name}.{digest}.part")]
    assert len(candidates) == 1, candidates
    return candidates[0]


def test_interrupted_download_resumes_from_persisted_part(monkeypatch, tmp_path, range_server):
    url, handler = range_server
    payload = b"resume this artifact" * 8192
    handler.payload = payload
    handler.fail_prefix = 12345
    handler.failures_remaining = 1
    handler.status_sequence = [200, 503, 503]
    dest = tmp_path / "model.rknn"
    digest = hashlib.sha256(payload).hexdigest()
    monkeypatch.setattr(rk_artifacts.time, "sleep", lambda _seconds: None)

    with pytest.raises(rk_artifacts.RKArtifactError, match="download failed"):
        rk_artifacts._download(url, dest, expected_sha256=digest, expected_size=len(payload))
    part = _part_file(dest, digest)
    assert part.read_bytes() == payload[:12345]

    handler.fail_prefix = None
    handler.failures_remaining = 0
    rk_artifacts._download(url, dest, expected_sha256=digest, expected_size=len(payload))
    assert dest.read_bytes() == payload
    assert not part.exists()
    assert handler.requests[-1][0] == "bytes=12345-"
    assert handler.failures_remaining == 0


def test_interrupted_download_retries_and_resumes_same_call(monkeypatch, tmp_path, range_server):
    url, handler = range_server
    payload = b"retry and resume" * 4096
    handler.payload = payload
    handler.fail_prefix = 12345
    handler.failures_remaining = 1
    handler.status_sequence = [200]
    dest = tmp_path / "model.rknn"
    digest = hashlib.sha256(payload).hexdigest()
    monkeypatch.setattr(rk_artifacts.time, "sleep", lambda _seconds: None)
    rk_artifacts._download(url, dest, expected_sha256=digest, expected_size=len(payload))
    assert dest.read_bytes() == payload
    assert [request[0] for request in handler.requests] == [None, "bytes=12345-"]


def test_server_ignoring_range_restarts_from_zero(monkeypatch, tmp_path, range_server):
    url, handler = range_server
    payload = b"ignore range" * 4096
    handler.payload = payload
    handler.mode = "ignore-range"
    dest = tmp_path / "model.rknn"
    digest = hashlib.sha256(payload).hexdigest()
    part = tmp_path / f".model.rknn.{digest}.part"
    part.write_bytes(payload[:17])
    monkeypatch.setattr(rk_artifacts.time, "sleep", lambda _seconds: None)
    rk_artifacts._download(url, dest, expected_sha256=digest, expected_size=len(payload))
    assert dest.read_bytes() == payload
    assert not part.exists()
    assert handler.requests == [("bytes=17-", "GET", 17)]


def test_malformed_content_range_keeps_partial(monkeypatch, tmp_path, range_server):
    url, handler = range_server
    payload = b"bad range" * 1024
    handler.payload = payload
    handler.mode = "bad-range"
    dest = tmp_path / "model.rknn"
    digest = hashlib.sha256(payload).hexdigest()
    part = tmp_path / f".model.rknn.{digest}.part"
    part.write_bytes(payload[:29])
    monkeypatch.setattr(rk_artifacts.time, "sleep", lambda _seconds: None)
    with pytest.raises(rk_artifacts.RKArtifactError, match="Content-Range|range"):
        rk_artifacts._download(url, dest, expected_sha256=digest, expected_size=len(payload))
    assert not dest.exists()
    assert part.read_bytes() == payload[:29]


def test_resume_hash_mismatch_does_not_replace_existing_destination(monkeypatch, tmp_path, range_server):
    url, handler = range_server
    payload = b"new payload" * 1024
    handler.payload = payload
    dest = tmp_path / "model.rknn"
    dest.write_bytes(b"old valid model")
    digest = "0" * 64
    part = tmp_path / f".model.rknn.{digest}.part"
    part.write_bytes(payload[:10])
    monkeypatch.setattr(rk_artifacts.time, "sleep", lambda _seconds: None)
    with pytest.raises(rk_artifacts.RKArtifactError, match="sha256"):
        rk_artifacts._download(url, dest, expected_sha256="0" * 64, expected_size=len(payload))
    assert dest.read_bytes() == b"old valid model"
    assert not part.exists()


def test_range_416_resets_partial_and_restarts(monkeypatch, tmp_path, range_server):
    url, handler = range_server
    payload = b"restart after 416" * 2048
    handler.payload = payload
    handler.status_sequence = [416]
    dest = tmp_path / "model.rknn"
    digest = hashlib.sha256(payload).hexdigest()
    part = dest.with_name(f".{dest.name}.{digest}.part")
    part.write_bytes(payload[:17])
    monkeypatch.setattr(rk_artifacts.time, "sleep", lambda _seconds: None)
    rk_artifacts._download(url, dest, expected_sha256=digest, expected_size=len(payload))
    assert dest.read_bytes() == payload
    assert not part.exists()
    assert len(handler.requests) == 2


def test_repeated_range_416_fails_and_removes_partial(monkeypatch, tmp_path, range_server):
    url, handler = range_server
    payload = b"never available" * 1024
    handler.payload = payload
    handler.status_sequence = [416, 416, 416]
    dest = tmp_path / "model.rknn"
    digest = hashlib.sha256(payload).hexdigest()
    part = dest.with_name(f".{dest.name}.{digest}.part")
    part.write_bytes(payload[:17])
    monkeypatch.setattr(rk_artifacts.time, "sleep", lambda _seconds: None)
    with pytest.raises(rk_artifacts.RKArtifactError, match="download failed"):
        rk_artifacts._download(url, dest, expected_sha256=digest, expected_size=len(payload))
    assert not dest.exists()
    assert not part.exists()


def test_404_fails_without_retry(monkeypatch, tmp_path, range_server):
    url, handler = range_server
    payload = b"retry once" * 2048
    handler.payload = payload
    handler.status_sequence = [404]
    dest = tmp_path / "model.rknn"
    digest = hashlib.sha256(payload).hexdigest()
    monkeypatch.setattr(rk_artifacts.time, "sleep", lambda _seconds: None)
    with pytest.raises(rk_artifacts.RKArtifactError, match="404"):
        rk_artifacts._download(url, dest, expected_sha256=digest, expected_size=len(payload))
    assert not dest.exists()
    assert len(handler.requests) == 1
def test_transient_503_retries(monkeypatch, tmp_path, range_server):
    url, handler = range_server
    payload = b"retry server" * 2048
    handler.payload = payload
    handler.status_sequence = [503]
    dest = tmp_path / "model.rknn"
    digest = hashlib.sha256(payload).hexdigest()
    monkeypatch.setattr(rk_artifacts.time, "sleep", lambda _seconds: None)
    rk_artifacts._download(url, dest, expected_sha256=digest, expected_size=len(payload))
    assert dest.read_bytes() == payload


def test_206_with_wrong_total_is_rejected(monkeypatch, tmp_path, range_server):
    url, handler = range_server
    payload = b"wrong total" * 2048
    handler.payload = payload
    handler.mode = "bad-total"
    dest = tmp_path / "model.rknn"
    digest = hashlib.sha256(payload).hexdigest()
    part = dest.with_name(f".{dest.name}.{digest}.part")
    part.write_bytes(payload[:17])
    monkeypatch.setattr(rk_artifacts.time, "sleep", lambda _seconds: None)
    with pytest.raises(rk_artifacts.RKArtifactError, match="Range|range"):
        rk_artifacts._download(url, dest, expected_sha256=digest, expected_size=len(payload))
    assert part.exists()


def test_complete_part_is_promoted_without_network(monkeypatch, tmp_path):
    payload = b"complete persisted part" * 2048
    dest = tmp_path / "model.rknn"
    digest = hashlib.sha256(payload).hexdigest()
    part = dest.with_name(f".{dest.name}.{digest}.part")
    part.write_bytes(payload)
    import urllib.request
    monkeypatch.setattr(urllib.request, "urlopen", lambda *_a, **_k: pytest.fail("network used"))
    rk_artifacts._download("http://offline.invalid/model", dest, expected_sha256=digest, expected_size=len(payload))
    assert dest.read_bytes() == payload
    assert not part.exists()


def test_partial_files_are_isolated_by_digest(monkeypatch, tmp_path, range_server):
    url, handler = range_server
    payload = b"digest isolation" * 2048
    handler.payload = payload
    dest = tmp_path / "model.rknn"
    old_digest = "1" * 64
    old_part = dest.with_name(f".{dest.name}.{old_digest}.part")
    old_part.write_bytes(b"old prefix")
    digest = hashlib.sha256(payload).hexdigest()
    monkeypatch.setattr(rk_artifacts.time, "sleep", lambda _seconds: None)
    rk_artifacts._download(url, dest, expected_sha256=digest, expected_size=len(payload))
    assert dest.read_bytes() == payload
    assert old_part.read_bytes() == b"old prefix"


def test_concurrent_downloads_share_one_final_artifact(monkeypatch, tmp_path, range_server):
    url, handler = range_server
    payload = b"concurrent artifact" * 4096
    handler.payload = payload
    dest = tmp_path / "model.rknn"
    digest = hashlib.sha256(payload).hexdigest()
    monkeypatch.setattr(rk_artifacts.time, "sleep", lambda _seconds: None)
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(lambda _n: rk_artifacts._download(url, dest, expected_sha256=digest, expected_size=len(payload)), range(2)))
    assert dest.read_bytes() == payload
    assert len(handler.requests) == 1


def test_replace_failure_retries_promotion_without_second_http_request(monkeypatch, tmp_path, range_server):
    url, handler = range_server
    payload = b"replace once" * 4096
    handler.payload = payload
    dest = tmp_path / "model.rknn"
    digest = hashlib.sha256(payload).hexdigest()
    original_replace = rk_artifacts.os.replace
    calls = 0

    def fail_once(source, target):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise OSError("simulated promotion failure")
        return original_replace(source, target)

    monkeypatch.setattr(rk_artifacts.os, "replace", fail_once)
    monkeypatch.setattr(rk_artifacts.time, "sleep", lambda _seconds: None)
    rk_artifacts._download(url, dest, expected_sha256=digest, expected_size=len(payload))
    assert dest.read_bytes() == payload
    assert len(handler.requests) == 1
    assert calls >= 2


@pytest.mark.parametrize(
    ("expected_sha256", "expected_size", "should_fail"),
    [
        (None, 99, True),
        ("0" * 64, None, True),
        (None, None, False),
    ],
)
def test_legacy_download_without_complete_contract_uses_no_range_and_preserves_old_file(
    monkeypatch, tmp_path, range_server, expected_sha256, expected_size, should_fail
):
    url, handler = range_server
    payload = b"legacy artifact" * 1024
    handler.payload = payload
    dest = tmp_path / "model.rknn"
    dest.write_bytes(b"old valid model")
    monkeypatch.setattr(rk_artifacts.time, "sleep", lambda _seconds: None)
    call = lambda: rk_artifacts._download(
        url,
        dest,
        expected_sha256=expected_sha256,
        expected_size=expected_size,
    )
    if should_fail:
        with pytest.raises(rk_artifacts.RKArtifactError):
            call()
        assert dest.read_bytes() == b"old valid model"
    else:
        call()
        assert dest.read_bytes() == payload
    assert all(request[0] is None for request in handler.requests)


@pytest.mark.parametrize("old_file", [False, True])
def test_plain_early_eof_never_commits_or_leaves_tmp(tmp_path, range_server, old_file):
    url, handler = range_server
    payload = b"complete payload"
    handler.mode = "plain"
    handler.payload = payload
    handler.plain_body = payload[:5]
    handler.plain_declared = str(len(payload))
    dest = tmp_path / "model.bin"
    if old_file:
        dest.write_bytes(b"old model")
    with pytest.raises(rk_artifacts.RKArtifactError, match="size mismatch"):
        rk_artifacts._download(url, dest)
    if old_file:
        assert dest.read_bytes() == b"old model"
    else:
        assert not dest.exists()
    assert not list(tmp_path.glob(".model.bin.*.tmp"))


def test_plain_206_is_rejected_without_overwriting_existing_file(tmp_path, range_server):
    url, handler = range_server
    handler.mode = "plain"
    handler.plain_status = 206
    handler.plain_body = b"partial"
    handler.plain_declared = "7"
    dest = tmp_path / "model.bin"
    dest.write_bytes(b"old model")
    with pytest.raises(rk_artifacts.RKArtifactError, match="unexpected HTTP status 206"):
        rk_artifacts._download(url, dest)
    assert dest.read_bytes() == b"old model"
    assert not list(tmp_path.glob(".model.bin.*.tmp"))


def test_plain_response_without_content_length_remains_compatible(tmp_path, range_server):
    url, handler = range_server
    handler.mode = "plain"
    handler.plain_body = b"no length"
    handler.plain_declared = None
    dest = tmp_path / "model.bin"
    rk_artifacts._download(url, dest)
    assert dest.read_bytes() == b"no length"


@pytest.mark.parametrize("declared", ["invalid", "-1"])
def test_plain_invalid_content_length_is_rejected(tmp_path, range_server, declared):
    url, handler = range_server
    handler.mode = "plain"
    handler.plain_body = b"body"
    handler.plain_declared = declared
    with pytest.raises(rk_artifacts.RKArtifactError, match="invalid Content-Length"):
        rk_artifacts._download(url, tmp_path / "model.bin")

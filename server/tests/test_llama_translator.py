"""Unit and real-subprocess E2E tests for OVS in-process llama-server translator."""

from __future__ import annotations

import asyncio
import hashlib
import os
from pathlib import Path
import socket
import struct
import sys
import textwrap

from fastapi import FastAPI
from fastapi.testclient import TestClient
import httpx
import pytest

from scripts.patch_stq1_gguf import (
    main as patch_cli_main,
    patch_gguf_file,
)
from server.api import translate as translate_api
from server.core import gguf_stq1
from server.core import llama_translator as lt
from server.main import app


def _pack_gguf_str(s: str) -> bytes:
    raw = s.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _align_up(v: int, alignment: int = 32) -> int:
    return ((v + alignment - 1) // alignment) * alignment


def _make_synthetic_gguf(
    path: Path,
    tensor_specs: list[tuple[int, int, int]],
    *,
    alignment: int = 32,
    tail_pad: bool = True,
) -> Path:
    """Create a valid GGUF v3 file from ``(ggml_type, n_elements, unpadded_byte_size)``."""
    buf = bytearray()
    buf += b"GGUF"
    buf += struct.pack("<I", 3)  # version
    buf += struct.pack("<Q", len(tensor_specs))
    buf += struct.pack("<Q", 2)  # metadata_kv_count

    buf += _pack_gguf_str("general.architecture")
    buf += struct.pack("<I", 8)
    buf += _pack_gguf_str("hy_mt")

    buf += _pack_gguf_str("general.alignment")
    buf += struct.pack("<I", 4)
    buf += struct.pack("<I", alignment)

    rel_offset = 0
    tensor_payload = bytearray()
    for idx, (t_type, n_elems, byte_size) in enumerate(tensor_specs):
        buf += _pack_gguf_str(f"blk.{idx}.weight")
        buf += struct.pack("<I", 1)
        buf += struct.pack("<Q", n_elems)
        buf += struct.pack("<I", t_type)
        buf += struct.pack("<Q", rel_offset)
        padded = _align_up(byte_size, alignment) if (tail_pad or idx < len(tensor_specs) - 1) else byte_size
        tensor_payload += bytes([0xA5]) * byte_size
        tensor_payload += b"\x00" * (padded - byte_size)
        rel_offset += padded

    header_pad = _align_up(len(buf), alignment) - len(buf)
    buf += b"\x00" * header_pad
    buf += tensor_payload
    path.write_bytes(bytes(buf))
    return path


def _free_tcp_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _write_fake_llama_server(script_path: Path, count_file: Path, pid_file: Path | None = None) -> Path:
    """Write a real executable Python HTTP stub mimicking llama-server CLI + API."""
    pid_line = f"Path({str(pid_file)!r}).write_text(str(os.getpid()))" if pid_file else ""
    code = textwrap.dedent(
        f"""\
        #!{sys.executable}
        import argparse
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        import json
        import os
        from pathlib import Path
        import signal
        import time

        parser = argparse.ArgumentParser()
        parser.add_argument("-m", required=True)
        parser.add_argument("--host", default="127.0.0.1")
        parser.add_argument("--port", type=int, required=True)
        parser.add_argument("-t", type=int, default=4)
        parser.add_argument("-c", type=int, default=1024)
        parser.add_argument("-n", type=int, default=160)
        parser.add_argument("--temp", type=float, default=0.0)
        parser.add_argument("-ngl", type=int, default=0)
        parser.add_argument("--jinja", action="store_true")
        args = parser.parse_args()

        assert args.host == "127.0.0.1", f"unexpected host {{args.host}}"
        {pid_line}

        count_path = Path({str(count_file)!r})
        prev = int(count_path.read_text()) if count_path.exists() else 0
        count_path.write_text(str(prev + 1))

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, fmt, *a):
                pass

            def do_GET(self):
                if self.path == "/health":
                    body = json.dumps({{"status": "ok"}}).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                self.send_response(404)
                self.end_headers()

            def do_POST(self):
                if self.path != "/v1/chat/completions":
                    self.send_response(404)
                    self.end_headers()
                    return
                length = int(self.headers.get("Content-Length", "0"))
                req = json.loads(self.rfile.read(length).decode())
                user_text = req["messages"][-1]["content"]
                if user_text == "__SLEEP__":
                    time.sleep(1.5)
                if user_text == "__CRASH__":
                    os._exit(42)
                if req.get("temperature") != 0.0:
                    self.send_response(400)
                    self.end_headers()
                    return
                reply = f"translated:{{user_text}}"
                body = json.dumps({{
                    "choices": [{{"message": {{"role": "assistant", "content": reply}}}}]
                }}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        srv = ThreadingHTTPServer((args.host, args.port), Handler)

        def _handle_term(signum, frame):
            os._exit(0)

        signal.signal(signal.SIGTERM, _handle_term)
        srv.serve_forever()
        """
    )
    script_path.write_text(code, encoding="utf-8")
    script_path.chmod(0o755)
    return script_path


@pytest.fixture(autouse=True)
def _reset_translator_singleton(monkeypatch: pytest.MonkeyPatch):
    """Ensure each test gets a clean translator singleton and clean env."""
    for key in list(os.environ):
        if key.startswith("OVS_TRANSLATOR_"):
            monkeypatch.delenv(key, raising=False)
    lt._default_manager = None
    lt._gguf_scan_cache.clear()
    yield
    mgr = lt._default_manager
    if mgr is not None and mgr.is_running() and mgr._proc is not None:
        try:
            mgr._proc.terminate()
        except ProcessLookupError:
            pass
    lt._default_manager = None
    lt._gguf_scan_cache.clear()


def test_default_disabled_returns_503_and_does_not_break_readyz():
    client = TestClient(app)
    baseline_ready = client.get("/readyz")

    resp = client.post("/translate", json={"text": "你好"})
    assert resp.status_code == 503
    assert "OVS_TRANSLATOR_BACKEND" in resp.json()["detail"]

    health = client.get("/translate/health")
    assert health.status_code == 503

    after_ready = client.get("/readyz")
    assert after_ready.status_code == baseline_ready.status_code


def test_empty_text_and_blank_lang_return_400():
    client = TestClient(app)
    resp = client.post("/translate", json={"text": "   \n\t "})
    assert resp.status_code == 400
    assert "Empty text" in resp.json()["detail"]

    resp_src = client.post("/translate", json={"text": "hello", "src_lang": "  "})
    assert resp_src.status_code == 400
    assert "src_lang" in resp_src.json()["detail"]

    resp_tgt = client.post("/translate", json={"text": "hello", "tgt_lang": ""})
    assert resp_tgt.status_code == 400
    assert "tgt_lang" in resp_tgt.json()["detail"]


def test_api_key_auth_enforced(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("OVS_API_KEYS", "test-secret-key")
    client = TestClient(app)

    unauth = client.post("/translate", json={"text": "hello"})
    assert unauth.status_code == 401

    authed = client.post(
        "/translate",
        json={"text": "hello"},
        headers={"Authorization": "Bearer test-secret-key"},
    )
    # Auth passed; reaches disabled-backend 503 instead of 401.
    assert authed.status_code == 503


def test_missing_httpx_degrades_to_503(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    gguf = _make_synthetic_gguf(tmp_path / "ok.gguf", [(43, 256, 42)])
    stub = tmp_path / "stub"
    stub.write_text("#!/bin/sh\nexit 0\n")
    stub.chmod(0o755)

    monkeypatch.setenv("OVS_TRANSLATOR_BACKEND", "llamacpp")
    monkeypatch.setenv("OVS_TRANSLATOR_MODEL_PATH", str(gguf))
    monkeypatch.setenv("OVS_TRANSLATOR_LLAMA_SERVER_BIN", str(stub))
    monkeypatch.setitem(sys.modules, "httpx", None)

    client = TestClient(app)
    resp = client.post("/translate", json={"text": "hello"})
    assert resp.status_code == 503
    assert "httpx" in resp.json()["detail"]


def test_bad_config_and_port_conflict_fail_closed(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
):
    client = TestClient(app)
    monkeypatch.setenv("OVS_TRANSLATOR_BACKEND", "invalid_backend")
    assert client.post("/translate", json={"text": "hi"}).status_code == 503

    monkeypatch.setenv("OVS_TRANSLATOR_BACKEND", "llamacpp")
    monkeypatch.setenv("OVS_TRANSLATOR_MODEL_PATH", str(tmp_path / "missing.gguf"))
    resp = client.post("/translate", json={"text": "hi"})
    assert resp.status_code == 503
    assert "not found" in resp.json()["detail"]

    gguf = _make_synthetic_gguf(tmp_path / "ok.gguf", [(43, 256, 42)])
    monkeypatch.setenv("OVS_TRANSLATOR_MODEL_PATH", str(gguf))
    monkeypatch.setenv("OVS_TRANSLATOR_LLAMA_SERVER_BIN", str(tmp_path / "no-such-bin"))
    resp = client.post("/translate", json={"text": "hi"})
    assert resp.status_code == 503
    assert "binary not found" in resp.json()["detail"]

    # Port already occupied -> fail-closed 503 without spawning.
    stub = _write_fake_llama_server(tmp_path / "fake-llama", tmp_path / "cnt.txt")
    monkeypatch.setenv("OVS_TRANSLATOR_LLAMA_SERVER_BIN", str(stub))
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as occupied:
        occupied.bind(("127.0.0.1", 0))
        occupied.listen(1)
        busy_port = occupied.getsockname()[1]
        monkeypatch.setenv("OVS_TRANSLATOR_PORT", str(busy_port))
        resp_busy = client.post("/translate", json={"text": "hi"})
        assert resp_busy.status_code == 503
        assert "already in use" in resp_busy.json()["detail"]
        assert not (tmp_path / "cnt.txt").exists()


def test_gguf_stq1_vs_q2_0_and_atomic_patch_script(tmp_path: Path):
    # 1. Legacy STQ1_0 (type=42, 42 B / 256 weights) is rejected read-only.
    legacy = _make_synthetic_gguf(
        tmp_path / "legacy_stq1.gguf",
        [(42, 256, 42), (0, 64, 256), (42, 512, 84)],
    )
    before_sha = hashlib.sha256(legacy.read_bytes()).hexdigest()

    with pytest.raises(lt.TranslatorUnavailableError, match="legacy type=42"):
        lt.validate_gguf_model_readonly(legacy)
    assert hashlib.sha256(legacy.read_bytes()).hexdigest() == before_sha
    assert patch_cli_main(["--check", str(legacy)]) == 1

    # 2. Output copy patches 42 -> 43; refuses overwrite without --force.
    out = tmp_path / "patched.gguf"
    assert patch_cli_main([str(legacy), "-o", str(out)]) == 0
    assert hashlib.sha256(legacy.read_bytes()).hexdigest() == before_sha
    assert patch_cli_main(["--check", str(out)]) == 0
    lt.validate_gguf_model_readonly(out)

    # Refuses overwrite without --force.
    assert patch_cli_main([str(legacy), "-o", str(out)]) == 2
    # Allows overwrite with --force.
    assert patch_cli_main([str(legacy), "-o", str(out), "--force"]) == 0

    # 3. In-place atomic patch leaves no .tmp files and passes verification.
    assert patch_gguf_file(legacy, in_place=True) == 2
    scan = gguf_stq1.scan_gguf_stq1(legacy)
    assert (scan.tensor_count, scan.legacy_stq1_count, scan.type43_count) == (3, 0, 2)
    assert not list(tmp_path.glob(".patch_stq1_*.tmp"))

    # 4. Valid upstream Q2_0 (type=42, 18 B / 64 weights = 72 B / 256 weights) is NOT misidentified!
    q2_0 = _make_synthetic_gguf(
        tmp_path / "valid_q2_0.gguf",
        [(42, 256, 72), (42, 512, 144)],
    )
    lt.validate_gguf_model_readonly(q2_0)
    assert patch_cli_main(["--check", str(q2_0)]) == 0
    q2_out = tmp_path / "q2_out.gguf"
    assert patch_gguf_file(q2_0, q2_out) == 0
    assert not q2_out.exists()  # No write when 0 legacy STQ1_0 tensors

    # 5. Mixed STQ1_0 + Q2_0 type=42 layout is rejected.
    mixed = _make_synthetic_gguf(
        tmp_path / "mixed.gguf",
        [(42, 256, 42), (42, 256, 72)],
    )
    with pytest.raises(lt.TranslatorUnavailableError, match="mixed or ambiguous"):
        lt.validate_gguf_model_readonly(mixed)
    assert patch_cli_main([str(mixed), "-o", str(tmp_path / "mixed_out.gguf")]) == 2

    # 6. Malformed GGUF bounds (e.g. huge array count) fail cleanly without OOM.
    bad_array = bytearray(b"GGUF")
    bad_array += struct.pack("<IQQ", 3, 0, 1)
    bad_array += _pack_gguf_str("huge") + struct.pack("<IIQ", 9, 4, 0xFFFFFFFF)
    bad_path = tmp_path / "bad_array.gguf"
    bad_path.write_bytes(bytes(bad_array))
    with pytest.raises(lt.TranslatorUnavailableError, match="Invalid GGUF"):
        lt.validate_gguf_model_readonly(bad_path)


def test_language_code_mapping_and_prompt():
    assert lt.resolve_language_name("zho_Hans") == "Simplified Chinese"
    assert lt.resolve_language_name("eng_Latn") == "English"
    assert lt.resolve_language_name("zh") == "Chinese"
    assert lt.resolve_language_name("ja") == "Japanese"
    assert lt.resolve_language_name("fr") == "French"
    assert lt.resolve_language_name("deu_Latn") == "German"

    msgs = lt.build_translation_messages("你好", "zho_Hans", "eng_Latn")
    assert msgs[0]["role"] == "system"
    assert "Simplified Chinese" in msgs[0]["content"]
    assert "English" in msgs[0]["content"]
    assert msgs[1] == {"role": "user", "content": "你好"}


def test_cpu_affinity_parse_and_safe_degradation(caplog: pytest.LogCaptureFixture):
    assert lt.parse_cpu_affinity("4-7") == {4, 5, 6, 7}
    assert lt.parse_cpu_affinity("0, 2, 4-5") == {0, 2, 4, 5}

    with pytest.raises(ValueError):
        lt.parse_cpu_affinity("7-4")
    with pytest.raises(ValueError, match="exceeds max span"):
        lt.parse_cpu_affinity("0-999999999")

    # Huge range in resolve_cpu_affinity intersects with allowed without OOM.
    allowed = os.sched_getaffinity(0)
    assert lt.resolve_cpu_affinity("0-999999999") == allowed

    # Impossible CPU numbers degrade gracefully to None with warning.
    with caplog.at_level("WARNING"):
        res = lt.resolve_cpu_affinity("9990-9993")
    assert res is None
    assert "exceed host available CPUs" in caplog.text


def test_e2e_lazy_mutex_timeout_recovery_and_real_shutdown(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
):
    gguf = _make_synthetic_gguf(tmp_path / "hy-mt.gguf", [(43, 256, 42)])
    count_file = tmp_path / "spawn_count.txt"
    pid_file = tmp_path / "stub.pid"
    stub = _write_fake_llama_server(tmp_path / "fake-llama-server", count_file, pid_file)
    port = _free_tcp_port()

    monkeypatch.setenv("OVS_TRANSLATOR_BACKEND", "llamacpp")
    monkeypatch.setenv("OVS_TRANSLATOR_LAZY", "1")
    monkeypatch.setenv("OVS_TRANSLATOR_MODEL_PATH", str(gguf))
    monkeypatch.setenv("OVS_TRANSLATOR_LLAMA_SERVER_BIN", str(stub))
    monkeypatch.setenv("OVS_TRANSLATOR_PORT", str(port))
    monkeypatch.setenv("OVS_TRANSLATOR_TIMEOUT_S", "0.4")
    monkeypatch.setenv("OVS_TRANSLATOR_STARTUP_TIMEOUT_S", "5.0")

    mgr = lt.get_translator_manager()

    async def _scenario():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            await translate_api._on_startup()
            assert not mgr.is_running()
            h_lazy = await client.get("/translate/health")
            assert h_lazy.status_code == 200
            assert h_lazy.json()["running"] is False

            # Concurrent lazy startup spawns the stub exactly once.
            r1, r2, r3 = await asyncio.gather(
                client.post("/translate", json={"text": "你好", "src_lang": "zho_Hans", "tgt_lang": "eng_Latn"}),
                client.post("/translate", json={"text": "谢谢", "src_lang": "zh", "tgt_lang": "en"}),
                client.post("/translate", json={"text": "再见", "src_lang": "zho_Hans", "tgt_lang": "eng_Latn"}),
            )
            assert [r.status_code for r in (r1, r2, r3)] == [200, 200, 200]
            assert [r.json()["translation"] for r in (r1, r2, r3)] == [
                "translated:你好",
                "translated:谢谢",
                "translated:再见",
            ]
            assert int(count_file.read_text()) == 1
            assert mgr.is_running()

            # Upstream timeout -> 504.
            r_to = await client.post("/translate", json={"text": "__SLEEP__"})
            assert r_to.status_code == 504

            # Upstream crash -> 502, and next request recovers by respawning.
            r_crash = await client.post("/translate", json={"text": "__CRASH__"})
            assert r_crash.status_code == 502

            r_rec = await client.post("/translate", json={"text": "recovered"})
            assert r_rec.status_code == 200
            assert r_rec.json()["translation"] == "translated:recovered"
            assert int(count_file.read_text()) == 2
            child_pid = int(pid_file.read_text())

            await translate_api._on_shutdown()
            assert not mgr.is_running()

            # Verify child process is actually gone and port is released.
            with pytest.raises(ProcessLookupError):
                os.kill(child_pid, 0)
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                s.bind(("127.0.0.1", port))

    asyncio.run(_scenario())


def test_real_fastapi_lifespan_eager_prewarm_and_shutdown(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
):
    gguf = _make_synthetic_gguf(tmp_path / "hy-mt.gguf", [(43, 256, 42)])
    count_file = tmp_path / "spawn_count.txt"
    pid_file = tmp_path / "stub.pid"
    stub = _write_fake_llama_server(tmp_path / "fake-llama-server", count_file, pid_file)
    port = _free_tcp_port()

    monkeypatch.setenv("OVS_TRANSLATOR_BACKEND", "llamacpp")
    monkeypatch.setenv("OVS_TRANSLATOR_LAZY", "0")
    monkeypatch.setenv("OVS_TRANSLATOR_MODEL_PATH", str(gguf))
    monkeypatch.setenv("OVS_TRANSLATOR_LLAMA_SERVER_BIN", str(stub))
    monkeypatch.setenv("OVS_TRANSLATOR_PORT", str(port))
    monkeypatch.setenv("OVS_TRANSLATOR_STARTUP_TIMEOUT_S", "5.0")

    mini_app = FastAPI()
    translate_api.register(mini_app)

    mgr = lt.get_translator_manager()
    with TestClient(mini_app) as client:
        assert mgr.is_running()
        assert int(count_file.read_text()) == 1
        child_pid = int(pid_file.read_text())

        h = client.get("/translate/health")
        assert h.status_code == 200
        assert h.json()["mode"] == "eager"
        assert h.json()["running"] is True

    # Real FastAPI lifespan shutdown terminated the child and freed the port.
    assert not mgr.is_running()
    with pytest.raises(ProcessLookupError):
        os.kill(child_pid, 0)
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind(("127.0.0.1", port))

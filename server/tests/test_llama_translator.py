"""Unit and real-subprocess E2E tests for OVS in-process llama-server translator."""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
import hashlib
import os
from pathlib import Path
import socket
import struct
import sys
import textwrap

from fastapi.testclient import TestClient
import httpx
import pytest

from scripts.patch_stq1_gguf import (
    find_legacy_stq1_type_offsets,
    main as patch_cli_main,
    patch_gguf_file,
)
from server.api import translate as translate_api
from server.core import llama_translator as lt
from server.main import app


def _pack_gguf_str(s: str) -> bytes:
    raw = s.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _make_synthetic_gguf(
    path: Path,
    tensor_types: list[int],
    *,
    payload: bytes = b"\xaa\xbb\xcc\xdd" * 8,
) -> Path:
    """Create a minimal valid GGUF v3 file with 1 metadata KV and given tensor types."""
    buf = bytearray()
    buf += b"GGUF"
    buf += struct.pack("<I", 3)  # version
    buf += struct.pack("<Q", len(tensor_types))
    buf += struct.pack("<Q", 1)  # metadata_kv_count

    # 1 metadata KV: general.architecture = "hy_mt" (STRING=8)
    buf += _pack_gguf_str("general.architecture")
    buf += struct.pack("<I", 8)
    buf += _pack_gguf_str("hy_mt")

    offset = 0
    for idx, t_type in enumerate(tensor_types):
        buf += _pack_gguf_str(f"blk.{idx}.weight")
        buf += struct.pack("<I", 2)  # n_dims
        buf += struct.pack("<QQ", 4, 4)  # dims
        buf += struct.pack("<I", t_type)
        buf += struct.pack("<Q", offset)
        offset += 16

    buf += payload
    path.write_bytes(bytes(buf))
    return path


def _free_tcp_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _write_fake_llama_server(script_path: Path, count_file: Path) -> Path:
    """Write a real executable Python HTTP stub mimicking llama-server CLI + API."""
    code = textwrap.dedent(
        f"""\
        #!{sys.executable}
        import argparse
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        import json
        import os
        from pathlib import Path
        import sys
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
    yield
    mgr = lt._default_manager
    if mgr is not None and mgr.is_running() and mgr._proc is not None:
        try:
            mgr._proc.terminate()
        except ProcessLookupError:
            pass
    lt._default_manager = None


def test_default_disabled_returns_503_and_does_not_affect_readyz():
    client = TestClient(app)
    resp = client.post("/translate", json={"text": "你好"})
    assert resp.status_code == 503
    assert "OVS_TRANSLATOR_BACKEND" in resp.json()["detail"]

    health = client.get("/translate/health")
    assert health.status_code == 503

    # /readyz should remain unaffected by translator being disabled.
    ready = client.get("/readyz")
    assert ready.status_code in (200, 503)


def test_empty_text_returns_400():
    client = TestClient(app)
    resp = client.post("/translate", json={"text": "   \n\t "})
    assert resp.status_code == 400
    assert "Empty text" in resp.json()["detail"]


def test_bad_config_fail_closed(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    client = TestClient(app)
    monkeypatch.setenv("OVS_TRANSLATOR_BACKEND", "invalid_backend")
    assert client.post("/translate", json={"text": "hi"}).status_code == 503

    monkeypatch.setenv("OVS_TRANSLATOR_BACKEND", "llamacpp")
    monkeypatch.setenv("OVS_TRANSLATOR_MODEL_PATH", str(tmp_path / "missing.gguf"))
    resp = client.post("/translate", json={"text": "hi"})
    assert resp.status_code == 503
    assert "not found" in resp.json()["detail"]

    gguf = _make_synthetic_gguf(tmp_path / "ok.gguf", [43, 43])
    monkeypatch.setenv("OVS_TRANSLATOR_MODEL_PATH", str(gguf))
    monkeypatch.setenv("OVS_TRANSLATOR_LLAMA_SERVER_BIN", str(tmp_path / "no-such-bin"))
    resp = client.post("/translate", json={"text": "hi"})
    assert resp.status_code == 503
    assert "binary not found" in resp.json()["detail"]


def test_gguf_type42_rejected_readonly_and_patch_script(tmp_path: Path):
    payload = b"WEIGHTS_PAYLOAD_1234567890"
    src = _make_synthetic_gguf(tmp_path / "legacy.gguf", [42, 1, 42], payload=payload)
    before_sha = hashlib.sha256(src.read_bytes()).hexdigest()

    with pytest.raises(lt.TranslatorUnavailableError, match="type=42"):
        lt.validate_gguf_model_readonly(src)

    # Read-only check must never modify the model file.
    assert hashlib.sha256(src.read_bytes()).hexdigest() == before_sha

    # CLI --check returns 1 when legacy type=42 tensors are present.
    assert patch_cli_main(["--check", str(src)]) == 1

    # Output copy patches 42 -> 43 while leaving source untouched.
    out = tmp_path / "patched.gguf"
    assert patch_cli_main([str(src), "-o", str(out)]) == 0
    assert hashlib.sha256(src.read_bytes()).hexdigest() == before_sha
    assert patch_cli_main(["--check", str(out)]) == 0
    lt.validate_gguf_model_readonly(out)

    # In-place patch updates 42 -> 43 and preserves trailing weight payload.
    assert patch_gguf_file(src, in_place=True) == 2
    tensor_count, off_42, cnt_43 = find_legacy_stq1_type_offsets(src)
    assert (tensor_count, off_42, cnt_43) == (3, [], 2)
    assert src.read_bytes().endswith(payload)

    # Negative: non-GGUF file fails cleanly.
    bad = tmp_path / "bad.gguf"
    bad.write_bytes(b"NOPE" + b"\x00" * 32)
    assert patch_cli_main(["--check", str(bad)]) == 2
    with pytest.raises(lt.TranslatorUnavailableError, match="Invalid GGUF"):
        lt.validate_gguf_model_readonly(bad)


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

    # Requesting impossible CPU numbers degrades gracefully to None with warning.
    with caplog.at_level("WARNING"):
        res = lt.resolve_cpu_affinity("9990-9993")
    assert res is None
    assert "exceed host available CPUs" in caplog.text

    # Partial overlap keeps available CPUs.
    allowed = os.sched_getaffinity(0)
    first_cpu = min(allowed)
    res2 = lt.resolve_cpu_affinity(f"{first_cpu},9999")
    assert res2 == {first_cpu}


def test_e2e_lazy_mutex_timeout_recovery_and_shutdown(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
):
    gguf = _make_synthetic_gguf(tmp_path / "hy-mt.gguf", [43, 43])
    count_file = tmp_path / "spawn_count.txt"
    stub = _write_fake_llama_server(tmp_path / "fake-llama-server", count_file)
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
            # Lazy mode: not started yet, but /translate/health reports ready lazy mode.
            assert not mgr.is_running()
            h_lazy = await client.get("/translate/health")
            assert h_lazy.status_code == 200
            assert h_lazy.json()["running"] is False

            # 1. Concurrent lazy startup spawns the stub exactly once.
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

            # 2. Health and standard POST /translate contract.
            h = await client.get("/translate/health")
            assert h.status_code == 200
            assert h.json()["status"] == "ok"
            assert h.json()["running"] is True

            r = await client.post(
                "/translate",
                json={"text": "洗手间在哪", "src_lang": "zho_Hans", "tgt_lang": "eng_Latn"},
            )
            assert r.status_code == 200
            body = r.json()
            assert body["translation"] == "translated:洗手间在哪"
            assert body["src_lang"] == "zho_Hans"
            assert body["tgt_lang"] == "eng_Latn"
            assert body["model"] == "hy-mt"

            # 3. Upstream timeout -> 504.
            r_to = await client.post("/translate", json={"text": "__SLEEP__"})
            assert r_to.status_code == 504

            # 4. Upstream crash -> 502, and next request recovers by respawning.
            r_crash = await client.post("/translate", json={"text": "__CRASH__"})
            assert r_crash.status_code == 502

            r_rec = await client.post("/translate", json={"text": "recovered"})
            assert r_rec.status_code == 200
            assert r_rec.json()["translation"] == "translated:recovered"
            assert int(count_file.read_text()) == 2

            # 5. Shutdown cleanly terminates the child process.
            await translate_api._on_shutdown()
            assert not mgr.is_running()

    asyncio.run(_scenario())


def test_eager_startup_prewarms_and_shuts_down(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
):
    gguf = _make_synthetic_gguf(tmp_path / "hy-mt.gguf", [43])
    count_file = tmp_path / "spawn_count.txt"
    stub = _write_fake_llama_server(tmp_path / "fake-llama-server", count_file)
    port = _free_tcp_port()

    monkeypatch.setenv("OVS_TRANSLATOR_BACKEND", "llamacpp")
    monkeypatch.setenv("OVS_TRANSLATOR_LAZY", "0")
    monkeypatch.setenv("OVS_TRANSLATOR_MODEL_PATH", str(gguf))
    monkeypatch.setenv("OVS_TRANSLATOR_LLAMA_SERVER_BIN", str(stub))
    monkeypatch.setenv("OVS_TRANSLATOR_PORT", str(port))
    monkeypatch.setenv("OVS_TRANSLATOR_STARTUP_TIMEOUT_S", "5.0")

    mgr = lt.get_translator_manager()

    async def _scenario():
        await translate_api._on_startup()
        assert mgr.is_running()
        assert int(count_file.read_text()) == 1
        await translate_api._on_shutdown()
        assert not mgr.is_running()

    asyncio.run(_scenario())

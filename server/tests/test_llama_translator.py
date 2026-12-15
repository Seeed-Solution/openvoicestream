"""Unit and real-subprocess E2E tests for OVS in-process llama-server translator."""

from __future__ import annotations

import asyncio
import errno
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import os
from pathlib import Path
import socket
import subprocess
import sys
import textwrap
import threading
import time

from fastapi import FastAPI
from fastapi.testclient import TestClient
import httpx
import pytest

from server.api import translate as translate_api
from server.core import llama_translator as lt
from server.main import app


def _free_tcp_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _write_dummy_model(path: Path) -> Path:
    path.write_bytes(b"GGUF-DUMMY")
    return path


def _write_fake_llama_server(
    script_path: Path,
    count_file: Path,
    pid_file: Path | None = None,
    *,
    api_key_file: Path | None = None,
    ignore_sigterm: bool = False,
    long_stderr_on_start: bool = False,
    fail_with_stq1_offset: bool = False,
    hang_on_boot_s: float = 0.0,
    keep_stderr_open_child: bool = False,
) -> Path:
    """Write a real executable Python HTTP stub mimicking llama-server CLI + API."""
    pid_line = f"Path({str(pid_file)!r}).write_text(str(os.getpid()))" if pid_file else ""
    key_line = f"Path({str(api_key_file)!r}).write_text(args.api_key)" if api_key_file else ""
    sig_line = (
        "signal.signal(signal.SIGTERM, signal.SIG_IGN)"
        if ignore_sigterm
        else "signal.signal(signal.SIGTERM, lambda *_: os._exit(0))"
    )
    stderr_line = (
        "sys.stderr.write('X' * 70000 + '\\n'); sys.stderr.flush()"
        if long_stderr_on_start
        else ""
    )
    fail_line = (
        "sys.stderr.write(\"gguf_init_from_reader: tensor 'blk.0' has offset 100, expected 200\\n\"); "
        "sys.stderr.flush(); os._exit(1)"
        if fail_with_stq1_offset
        else ""
    )
    boot_sleep = f"time.sleep({hang_on_boot_s})" if hang_on_boot_s > 0 else ""
    # Child sleeper inherits stderr FD if keep_stderr_open_child=True to test hung drain cleanup.
    leak_child = (
        f"p=subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(10)']); "
        f"Path({str(pid_file) + '.child'!r}).write_text(str(p.pid))"
        if keep_stderr_open_child and pid_file
        else (
            "subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(10)'])"
            if keep_stderr_open_child
            else ""
        )
    )
    code = textwrap.dedent(
        f"""\
        #!{sys.executable}
        import argparse
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        import json
        import os
        from pathlib import Path
        import signal
        import subprocess
        import sys
        import time

        parser = argparse.ArgumentParser()
        for f in ("-m", "--host", "--port", "-t", "-c", "-n", "--temp", "-ngl", "--api-key"):
            parser.add_argument(f, default=None)
        parser.add_argument("--jinja", action="store_true")
        args = parser.parse_args()
        args.port = int(args.port)
        assert args.host == "127.0.0.1"
        {pid_line}
        {key_line}
        {sig_line}
        {leak_child}
        {stderr_line}
        {fail_line}
        {boot_sleep}
        count_path = Path({str(count_file)!r})
        count_path.write_text(str((int(count_path.read_text()) if count_path.exists() else 0) + 1))
        expected_auth = f"Bearer {{args.api_key}}"
        class Handler(BaseHTTPRequestHandler):
            def log_message(self, fmt, *a): pass
            def _authorized(self) -> bool:
                if self.headers.get("Authorization") != expected_auth:
                    self.send_response(401); self.end_headers(); return False
                return True
            def _send_json(self, code: int, obj: dict):
                body = json.dumps(obj).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers(); self.wfile.write(body)
            def do_GET(self):
                if self.path == "/v1/models": return self._send_json(200, {{"data": [{{"id": "hy-mt"}}]}})
                if self.path == "/props":
                    if self._authorized(): return self._send_json(200, {{"default_generation_settings": {{}}}})
                    return
                self.send_response(404); self.end_headers()
            def do_POST(self):
                if not self._authorized(): return
                if self.path != "/v1/chat/completions": self.send_response(404); self.end_headers(); return
                req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))).decode())
                user_text = req["messages"][-1]["content"]
                if user_text == "__SLEEP__": time.sleep(1.5)
                if user_text == "__CRASH__": os._exit(42)
                if req.get("temperature") != 0.0: self.send_response(400); self.end_headers(); return
                self._send_json(200, {{"choices": [{{"message": {{"role": "assistant", "content": f"translated:{{user_text}}"}}}}]}})
        ThreadingHTTPServer((args.host, args.port), Handler).serve_forever()
        """
    )
    script_path.write_text(code, encoding="utf-8")
    script_path.chmod(0o755)
    return script_path


@pytest.fixture(autouse=True)
def _reset_translator_singleton(monkeypatch: pytest.MonkeyPatch):
    for key in list(os.environ):
        if key.startswith("OVS_TRANSLATOR_"):
            monkeypatch.delenv(key, raising=False)
    lt._default_manager = None
    yield
    mgr = lt._default_manager
    if mgr is not None and mgr.is_running() and mgr._proc is not None:
        try:
            mgr._proc.kill()
        except ProcessLookupError:
            pass
    lt._default_manager = None


def test_cold_import_and_disabled_translate_without_httpx():
    code = textwrap.dedent(
        """
        import asyncio, sys
        class BlockHttpx:
            def find_spec(self, fullname, path, target=None):
                if fullname == "httpx" or fullname.startswith("httpx."):
                    raise ImportError("blocked httpx")
                return None
        sys.meta_path.insert(0, BlockHttpx())
        import server.core.llama_translator as lt
        import server.api.translate as tr
        import server.api.registry as reg
        assert callable(reg.register_all)
        mgr = lt.get_translator_manager()
        try:
            asyncio.run(mgr.translate("hi"))
        except lt.TranslatorDisabledError:
            pass
        else:
            raise AssertionError("expected TranslatorDisabledError")
        """
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert res.returncode == 0, res.stderr


def test_default_disabled_and_readyz_unaffected():
    client = TestClient(app)
    baseline_ready = client.get("/readyz")

    resp = client.post("/translate", json={"text": "你好"})
    assert resp.status_code == 503
    assert "OVS_TRANSLATOR_BACKEND" in resp.json()["detail"]

    h_dis = client.get("/translate/health")
    assert h_dis.status_code == 503
    assert h_dis.json()["detail"] == "translator_disabled"
    assert client.get("/readyz").status_code == baseline_ready.status_code


def test_empty_text_and_blank_lang_return_400():
    client = TestClient(app)
    assert client.post("/translate", json={"text": "   \n\t "}).status_code == 400
    assert client.post("/translate", json={"text": "hi", "src_lang": "  "}).status_code == 400
    assert client.post("/translate", json={"text": "hi", "tgt_lang": ""}).status_code == 400


def test_api_key_auth_enforced(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("OVS_API_KEYS", "test-secret-key")
    client = TestClient(app)

    assert client.post("/translate", json={"text": "hello"}).status_code == 401
    authed = client.post(
        "/translate",
        json={"text": "hello"},
        headers={"Authorization": "Bearer test-secret-key"},
    )
    assert authed.status_code == 503


def test_missing_httpx_and_exec_oserror_map_to_503(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
):
    model = _write_dummy_model(tmp_path / "hy-mt.gguf")
    stub = tmp_path / "stub"
    stub.write_text("#!/bin/sh\nexit 0\n")
    stub.chmod(0o755)

    monkeypatch.setenv("OVS_TRANSLATOR_BACKEND", "llamacpp")
    monkeypatch.setenv("OVS_TRANSLATOR_MODEL_PATH", str(model))
    monkeypatch.setenv("OVS_TRANSLATOR_LLAMA_SERVER_BIN", str(stub))
    monkeypatch.setitem(sys.modules, "httpx", None)

    client = TestClient(app)
    resp = client.post("/translate", json={"text": "hello"})
    assert resp.status_code == 503
    assert "httpx" in resp.json()["detail"]

    # /translate/health must not leak host model/binary paths or OS errors.
    h_unavail = client.get("/translate/health")
    assert h_unavail.status_code == 503
    assert h_unavail.json()["detail"] == "translator_unavailable"
    assert str(tmp_path) not in h_unavail.text

    monkeypatch.delitem(sys.modules, "httpx", raising=False)
    monkeypatch.setenv("OVS_TRANSLATOR_PORT", str(_free_tcp_port()))

    async def _raise_enoexec(*args, **kwargs):
        raise OSError(errno.ENOEXEC, "Exec format error")

    monkeypatch.setattr(asyncio, "create_subprocess_exec", _raise_enoexec)
    resp_os = client.post("/translate", json={"text": "hello"})
    assert resp_os.status_code == 503
    assert "Failed to launch llama-server" in resp_os.json()["detail"]


def test_rogue_200_server_rejected_without_receiving_text(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
):
    received_posts: list[bytes] = []

    class RogueHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *a):
            pass

        def do_GET(self):
            self.send_response(200)
            self.end_headers()

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            received_posts.append(self.rfile.read(length))
            self.send_response(200)
            self.end_headers()

    rogue = ThreadingHTTPServer(("127.0.0.1", 0), RogueHandler)
    rogue_port = rogue.server_address[1]
    t = threading.Thread(target=rogue.serve_forever, daemon=True)
    t.start()
    try:
        model = _write_dummy_model(tmp_path / "hy-mt.gguf")
        stub = _write_fake_llama_server(tmp_path / "fake-llama", tmp_path / "cnt.txt")
        monkeypatch.setenv("OVS_TRANSLATOR_BACKEND", "llamacpp")
        monkeypatch.setenv("OVS_TRANSLATOR_MODEL_PATH", str(model))
        monkeypatch.setenv("OVS_TRANSLATOR_LLAMA_SERVER_BIN", str(stub))
        monkeypatch.setenv("OVS_TRANSLATOR_PORT", str(rogue_port))

        # 1. Pre-bind check rejects occupied port.
        client = TestClient(app)
        resp = client.post("/translate", json={"text": "SECRET_TEXT"})
        assert resp.status_code == 503
        assert received_posts == []

        # 2. Even if port check is bypassed, /props unauth=200 rejects rogue server.
        monkeypatch.setattr(lt, "_check_loopback_port_bindable", lambda _p: None)
        real_exec = asyncio.create_subprocess_exec

        async def _fake_exec(*_a, **_kw):
            return await real_exec(sys.executable, "-c", "import time; time.sleep(5)")

        monkeypatch.setattr(asyncio, "create_subprocess_exec", _fake_exec)
        resp2 = client.post("/translate", json={"text": "SECRET_TEXT"})
        assert resp2.status_code == 503
        assert "another service" in resp2.json()["detail"]
        assert received_posts == []
    finally:
        rogue.shutdown()
        rogue.server_close()


def test_stq1_hint_on_exit_and_timeout_with_hung_stderr_drain(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
):
    model = _write_dummy_model(tmp_path / "hy-mt.gguf")
    count_file = tmp_path / "cnt.txt"
    bad_stub = _write_fake_llama_server(
        tmp_path / "bad-llama", count_file, fail_with_stq1_offset=True
    )
    monkeypatch.setenv("OVS_TRANSLATOR_BACKEND", "llamacpp")
    monkeypatch.setenv("OVS_TRANSLATOR_MODEL_PATH", str(model))
    monkeypatch.setenv("OVS_TRANSLATOR_LLAMA_SERVER_BIN", str(bad_stub))
    monkeypatch.setenv("OVS_TRANSLATOR_PORT", str(_free_tcp_port()))

    client = TestClient(app)
    resp = client.post("/translate", json={"text": "hi"})
    assert resp.status_code == 503
    assert "STQ1_0" in resp.json()["detail"]
    assert "type=42 and type=43" in resp.json()["detail"]

    # Startup timeout with hung stderr-drain child still returns 503 (never CancelledError).
    timeout_stub = _write_fake_llama_server(
        tmp_path / "timeout-llama",
        count_file,
        hang_on_boot_s=5.0,
        keep_stderr_open_child=True,
    )
    monkeypatch.setenv("OVS_TRANSLATOR_LLAMA_SERVER_BIN", str(timeout_stub))
    monkeypatch.setenv("OVS_TRANSLATOR_PORT", str(_free_tcp_port()))
    monkeypatch.setenv("OVS_TRANSLATOR_STARTUP_TIMEOUT_S", "0.3")
    resp_to = client.post("/translate", json={"text": "hi"})
    assert resp_to.status_code == 503
    assert "failed to become ready" in resp_to.json()["detail"]


def test_language_code_mapping_and_cpu_affinity(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
):
    assert lt.resolve_language_name("zho_Hans") == "Simplified Chinese"
    assert lt.resolve_language_name("eng_Latn") == "English"
    assert lt.resolve_language_name("ja") == "Japanese"
    msgs = lt.build_translation_messages("你好", "zho_Hans", "eng_Latn")
    assert "Simplified Chinese" in msgs[0]["content"]
    assert msgs[1] == {"role": "user", "content": "你好"}

    with pytest.raises(ValueError, match="exceeds max span"):
        lt.parse_cpu_affinity("0-999999999")

    monkeypatch.setattr(os, "sched_getaffinity", lambda _pid: {0, 1, 2, 3}, raising=False)
    assert lt.resolve_cpu_affinity("0-999999999") == {0, 1, 2, 3}
    assert lt.resolve_cpu_affinity("2-3") == {2, 3}
    with caplog.at_level("WARNING"):
        assert lt.resolve_cpu_affinity("8-11") is None
    assert "exceed host available CPUs" in caplog.text

    monkeypatch.delattr(os, "sched_getaffinity", raising=False)
    assert lt.resolve_cpu_affinity("0-1") is None


def test_e2e_long_stderr_api_key_timeout_recovery_and_shutdown(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
):
    model = _write_dummy_model(tmp_path / "hy-mt.gguf")
    count_file = tmp_path / "spawn_count.txt"
    pid_file = tmp_path / "stub.pid"
    api_key_file = tmp_path / "api_key.txt"
    stub = _write_fake_llama_server(
        tmp_path / "fake-llama-server",
        count_file,
        pid_file,
        api_key_file=api_key_file,
        long_stderr_on_start=True,
    )
    port = _free_tcp_port()

    monkeypatch.setenv("OVS_TRANSLATOR_BACKEND", "llamacpp")
    monkeypatch.setenv("OVS_TRANSLATOR_LAZY", "1")
    monkeypatch.setenv("OVS_TRANSLATOR_MODEL_PATH", str(model))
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

            r1, r2, r3 = await asyncio.gather(
                client.post("/translate", json={"text": "你好", "src_lang": "zho_Hans", "tgt_lang": "eng_Latn"}),
                client.post("/translate", json={"text": "谢谢", "src_lang": "zh", "tgt_lang": "en"}),
                client.post("/translate", json={"text": "再见", "src_lang": "zho_Hans", "tgt_lang": "eng_Latn"}),
            )
            assert [r.status_code for r in (r1, r2, r3)] == [200, 200, 200]
            assert r1.json() == {
                "translation": "translated:你好",
                "src_lang": "zho_Hans",
                "tgt_lang": "eng_Latn",
                "model": "hy-mt",
            }
            assert int(count_file.read_text()) == 1
            assert api_key_file.read_text().startswith("ovs-")

            assert (await client.get("/translate/health")).status_code == 200
            assert (await client.post("/translate", json={"text": "__SLEEP__"})).status_code == 504
            assert (await client.post("/translate", json={"text": "__CRASH__"})).status_code == 502

            r_rec = await client.post("/translate", json={"text": "recovered"})
            assert r_rec.status_code == 200
            assert r_rec.json()["translation"] == "translated:recovered"
            assert int(count_file.read_text()) == 2
            child_pid = int(pid_file.read_text())

            await translate_api._on_shutdown()
            assert not mgr.is_running()
            with pytest.raises(ProcessLookupError):
                os.kill(child_pid, 0)
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                s.bind(("127.0.0.1", port))

    asyncio.run(_scenario())


def test_cancelled_shutdown_while_start_holds_lock_cleans_up_and_frees_port(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
):
    model = _write_dummy_model(tmp_path / "hy-mt.gguf")
    count_file = tmp_path / "spawn_count.txt"
    pid_file = tmp_path / "stub.pid"
    stub = _write_fake_llama_server(
        tmp_path / "stub-delayed",
        count_file,
        pid_file,
        ignore_sigterm=True,
        hang_on_boot_s=0.3,
    )
    port = _free_tcp_port()

    monkeypatch.setenv("OVS_TRANSLATOR_BACKEND", "llamacpp")
    monkeypatch.setenv("OVS_TRANSLATOR_LAZY", "0")
    monkeypatch.setenv("OVS_TRANSLATOR_MODEL_PATH", str(model))
    monkeypatch.setenv("OVS_TRANSLATOR_LLAMA_SERVER_BIN", str(stub))
    monkeypatch.setenv("OVS_TRANSLATOR_PORT", str(port))
    monkeypatch.setenv("OVS_TRANSLATOR_STARTUP_TIMEOUT_S", "5.0")

    mgr = lt.get_translator_manager()

    async def _scenario():
        start_task = asyncio.create_task(mgr.ensure_started())
        # Wait until start_task holds the lock and spawned the child.
        for _ in range(50):
            if pid_file.exists():
                break
            await asyncio.sleep(0.02)
        assert pid_file.exists()
        child_pid = int(pid_file.read_text())

        shutdown_task = asyncio.create_task(mgr.shutdown())
        await asyncio.sleep(0.05)
        shutdown_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await shutdown_task

        await start_task
        # Now call shutdown again or verify shielded shutdown killed child and freed port:
        # Wait: shutdown_task waited on lock, then killed child after start_task released lock!
        assert not mgr.is_running()
        assert mgr._client is None
        with pytest.raises(ProcessLookupError):
            os.kill(child_pid, 0)
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            s.bind(("127.0.0.1", port))

    asyncio.run(_scenario())


def test_sigkill_descendant_stderr_bounded_shutdown_slow_props_and_byte_trim(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
):
    # 1. Exact byte-level stderr tail trimming across chunk boundaries.
    mgr_trim = lt.LlamaTranslatorManager()
    mgr_trim._append_stderr_chunk(b"A" * 8000)
    mgr_trim._append_stderr_chunk(b"B" * 300)
    tail = mgr_trim._stderr_tail_text()
    assert len(tail) == lt._STDERR_TAIL_MAX_BYTES
    assert tail.endswith("B" * 300) and tail.startswith("A" * 100)

    # 2. Slow /props response straddling startup_timeout_s is rejected within budget.
    class SlowProps(BaseHTTPRequestHandler):
        def log_message(self, fmt, *a): pass
        def do_GET(self):
            time.sleep(0.35)
            self.send_response(401 if "Authorization" not in self.headers else 200)
            self.end_headers()

    slow = ThreadingHTTPServer(("127.0.0.1", 0), SlowProps)
    threading.Thread(target=slow.serve_forever, daemon=True).start()
    try:
        model = _write_dummy_model(tmp_path / "hy-mt.gguf")
        stub = _write_fake_llama_server(tmp_path / "stub", tmp_path / "c.txt")
        monkeypatch.setenv("OVS_TRANSLATOR_BACKEND", "llamacpp")
        monkeypatch.setenv("OVS_TRANSLATOR_MODEL_PATH", str(model))
        monkeypatch.setenv("OVS_TRANSLATOR_LLAMA_SERVER_BIN", str(stub))
        monkeypatch.setenv("OVS_TRANSLATOR_PORT", str(slow.server_address[1]))
        monkeypatch.setenv("OVS_TRANSLATOR_STARTUP_TIMEOUT_S", "0.25")
        monkeypatch.setattr(lt, "_check_loopback_port_bindable", lambda _p: None)
        real_exec = asyncio.create_subprocess_exec
        async def _sleep_exec(*_a, **_kw):
            return await real_exec(sys.executable, "-c", "import time; time.sleep(5)")
        monkeypatch.setattr(asyncio, "create_subprocess_exec", _sleep_exec)
        t0 = time.monotonic()
        with pytest.raises(lt.TranslatorUnavailableError, match="failed to become ready"):
            asyncio.run(lt.get_translator_manager().ensure_started())
        assert time.monotonic() - t0 < 2.0
    finally:
        slow.shutdown(); slow.server_close()

    # 3. SIGTERM-ignoring child with descendant holding stderr returns bounded & frees port.
    lt._default_manager = None
    monkeypatch.undo()
    pid_file = tmp_path / "sigkill.pid"
    port = _free_tcp_port()
    stub2 = _write_fake_llama_server(
        tmp_path / "stub2", tmp_path / "c2.txt", pid_file,
        ignore_sigterm=True, keep_stderr_open_child=True,
    )
    monkeypatch.setenv("OVS_TRANSLATOR_BACKEND", "llamacpp")
    monkeypatch.setenv("OVS_TRANSLATOR_MODEL_PATH", str(model))
    monkeypatch.setenv("OVS_TRANSLATOR_LLAMA_SERVER_BIN", str(stub2))
    monkeypatch.setenv("OVS_TRANSLATOR_PORT", str(port))
    monkeypatch.setenv("OVS_TRANSLATOR_STARTUP_TIMEOUT_S", "5.0")

    async def _run_descendant_shutdown():
        mgr = lt.get_translator_manager()
        await mgr.ensure_started()
        child_pid = int(pid_file.read_text())
        desc_pid = int(Path(str(pid_file) + ".child").read_text())
        try:
            t_sd = time.monotonic()
            await mgr.shutdown()
            assert time.monotonic() - t_sd < 9.0
            with pytest.raises(ProcessLookupError):
                os.kill(child_pid, 0)
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                s.bind(("127.0.0.1", port))
        finally:
            try:
                os.kill(desc_pid, 9)
            except ProcessLookupError:
                pass

    asyncio.run(_run_descendant_shutdown())


def test_real_fastapi_lifespan_eager_prewarm_and_shutdown(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
):
    model = _write_dummy_model(tmp_path / "hy-mt.gguf")
    count_file = tmp_path / "spawn_count.txt"
    pid_file = tmp_path / "stub.pid"
    stub = _write_fake_llama_server(tmp_path / "fake-llama-server", count_file, pid_file)
    port = _free_tcp_port()

    monkeypatch.setenv("OVS_TRANSLATOR_BACKEND", "llamacpp")
    monkeypatch.setenv("OVS_TRANSLATOR_LAZY", "0")
    monkeypatch.setenv("OVS_TRANSLATOR_MODEL_PATH", str(model))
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

    assert not mgr.is_running()
    with pytest.raises(ProcessLookupError):
        os.kill(child_pid, 0)

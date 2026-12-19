"""Failure-safe tests for the RK manifest downloader."""

import hashlib
import http.client
import io

import pytest

from server.core import rk_artifacts


class _Response:
    def __init__(self, payload: bytes, *, status: int = 200, headers: dict[str, str] | None = None):
        self._stream = io.BytesIO(payload)
        self.status = status
        self.headers = headers or {}

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self._stream.close()

    def read(self, *args):
        return self._stream.read(*args)

    def getheader(self, name, default=None):
        return self.headers.get(name, default)

    def __iter__(self):
        return iter(self._stream)


class _TruncatedResponse(_Response):
    def read(self, *args):
        raise http.client.IncompleteRead(b"partial")


def _spec(payload: bytes = b"model"):
    digest = hashlib.sha256(payload).hexdigest()
    return {
        "soc": "rk3576",
        "runtime_contract": {"env": {"ASR_BACKEND": "qwen3_asr_rk"}},
        "files": [{
            "path": "opt/tts/models/supertonic3/model.rknn",
            "source_path": "rk3576/opt/tts/models/supertonic3/model.rknn",
            "size_bytes": len(payload),
            "sha256": digest,
        }],
    }


def _env(monkeypatch, tmp_path, spec):
    for key in (
        "HF_ENDPOINT", "RK_ARTIFACT_SET", "RK_ARTIFACT_REPO_ID",
        "RK_ARTIFACT_REVISION", "TTS_SUPERTONIC_MODEL_DIR",
    ):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("RK_ARTIFACT_AUTO_DOWNLOAD", "1")
    monkeypatch.setenv("RK_ARTIFACT_ROOT", str(tmp_path))
    monkeypatch.setenv("RK_PLATFORM", "rk3576")
    monkeypatch.setenv("ASR_BACKEND", "qwen3_asr_rk")
    monkeypatch.setattr(rk_artifacts, "_load_manifest", lambda: {
        "hf_repo_id": "owner/repo", "revision": "r1",
        "artifact_sets": {"set": spec}, "default_set": "set",
    })


def test_download_verifies_size_and_sha_before_atomic_replace(monkeypatch, tmp_path):
    payload = b"valid model bytes"
    spec = _spec(payload)
    _env(monkeypatch, tmp_path, spec)
    calls = []
    monkeypatch.setattr(
        rk_artifacts.urllib.request, "urlopen",
        lambda request, timeout: calls.append((request.full_url, timeout)) or _Response(payload),
    )

    rk_artifacts.ensure_rk_artifacts()

    dest = tmp_path / spec["files"][0]["path"]
    assert dest.read_bytes() == payload
    assert calls[0][0].startswith("https://huggingface.co/owner/repo/resolve/r1/")
    assert not list(dest.parent.glob(f".{dest.name}.*.tmp"))


@pytest.mark.parametrize("downloaded", [b"truncated", b"bad-hash"])
def test_bad_download_keeps_existing_file_and_cleans_temp(monkeypatch, tmp_path, downloaded):
    payload = b"expected"
    spec = _spec(payload)
    _env(monkeypatch, tmp_path, spec)
    dest = tmp_path / spec["files"][0]["path"]
    dest.parent.mkdir(parents=True)
    dest.write_bytes(b"old good file")
    monkeypatch.setattr(
        rk_artifacts.urllib.request, "urlopen", lambda request, timeout: _Response(downloaded)
    )

    with pytest.raises(rk_artifacts.RKArtifactError, match="size mismatch|sha256 mismatch"):
        rk_artifacts.ensure_rk_artifacts()
    assert dest.read_bytes() == b"old good file"
    assert not list(dest.parent.glob(f".{dest.name}.*.tmp"))


def test_network_truncation_is_rk_error_and_keeps_existing_file(monkeypatch, tmp_path):
    payload = b"expected"
    spec = _spec(payload)
    _env(monkeypatch, tmp_path, spec)
    dest = tmp_path / spec["files"][0]["path"]
    dest.parent.mkdir(parents=True)
    dest.write_bytes(b"old good file")
    monkeypatch.setattr(
        rk_artifacts.urllib.request, "urlopen", lambda request, timeout: _TruncatedResponse(b"")
    )

    with pytest.raises(rk_artifacts.RKArtifactError, match="download failed"):
        rk_artifacts.ensure_rk_artifacts()
    assert dest.read_bytes() == b"old good file"
    assert not list(dest.parent.glob(f".{dest.name}.*.tmp"))


def test_platform_mismatch_and_contract_fail_before_download(monkeypatch, tmp_path):
    spec = _spec()
    _env(monkeypatch, tmp_path, spec)
    monkeypatch.setenv("RK_PLATFORM", "rk3588")
    called = False

    def fail_urlopen(*args, **kwargs):
        nonlocal called
        called = True
        raise AssertionError("download must not start")

    monkeypatch.setattr(rk_artifacts.urllib.request, "urlopen", fail_urlopen)
    with pytest.raises(rk_artifacts.RKArtifactError, match="targets 'rk3576'"):
        rk_artifacts.ensure_rk_artifacts()
    assert not called


def test_runtime_contract_mismatch_fails_before_download(monkeypatch, tmp_path):
    spec = _spec()
    _env(monkeypatch, tmp_path, spec)
    monkeypatch.setenv("ASR_BACKEND", "other_backend")
    called = False

    def fail_urlopen(*args, **kwargs):
        nonlocal called
        called = True
        raise AssertionError("download must not start")

    monkeypatch.setattr(rk_artifacts.urllib.request, "urlopen", fail_urlopen)
    with pytest.raises(rk_artifacts.RKArtifactError, match="runtime contract mismatch"):
        rk_artifacts.ensure_rk_artifacts()
    assert not called


def test_matching_cached_file_skips_download(monkeypatch, tmp_path):
    payload = b"already cached"
    spec = _spec(payload)
    _env(monkeypatch, tmp_path, spec)
    dest = tmp_path / spec["files"][0]["path"]
    dest.parent.mkdir(parents=True)
    dest.write_bytes(payload)

    def fail_urlopen(*args, **kwargs):
        raise AssertionError("cached artifact must not be downloaded")

    monkeypatch.setattr(rk_artifacts.urllib.request, "urlopen", fail_urlopen)
    rk_artifacts.ensure_rk_artifacts()
    assert dest.read_bytes() == payload


def test_custom_tts_root_replaces_only_canonical_supertonic_prefix(monkeypatch, tmp_path):
    payload = b"custom root model"
    spec = _spec(payload)
    _env(monkeypatch, tmp_path, spec)
    monkeypatch.setenv("TTS_SUPERTONIC_MODEL_DIR", "/custom/supertonic3-rk3588")
    monkeypatch.setattr(
        rk_artifacts.urllib.request, "urlopen", lambda request, timeout: _Response(payload)
    )

    rk_artifacts.ensure_rk_artifacts()

    assert (tmp_path / "custom/supertonic3-rk3588/model.rknn").read_bytes() == payload
    assert not (tmp_path / "custom/supertonic3-rk3588/opt/tts/models/supertonic3").exists()


def test_custom_tts_root_maps_rk3588_prefix_without_double_prefix(monkeypatch, tmp_path):
    payload = b"rk3588 model"
    spec = _spec(payload)
    spec["files"][0]["path"] = "opt/tts/models/supertonic3-rk3588/model.rknn"
    spec["files"][0]["source_path"] = "rk3588/opt/tts/models/supertonic3-rk3588/model.rknn"
    _env(monkeypatch, tmp_path, spec)
    monkeypatch.setenv("TTS_SUPERTONIC_MODEL_DIR", "/custom/supertonic3-rk3588")
    monkeypatch.setattr(
        rk_artifacts.urllib.request, "urlopen", lambda request, timeout: _Response(payload)
    )

    rk_artifacts.ensure_rk_artifacts()

    assert (tmp_path / "custom/supertonic3-rk3588/model.rknn").read_bytes() == payload
    assert not (tmp_path / "custom/supertonic3-rk3588/opt").exists()


@pytest.mark.parametrize(
    ("manifest_path", "custom_root"),
    [("opt/tts/models/supertonic3/../escape/model.rknn", None),
     ("opt/tts/models/supertonic3/model.rknn", "/custom/../escape"),
     ("opt/tts/models/supertonic3/model.rknn", "///"),
     ("opt/tts/models/supertonic3/model.rknn", "/.")],
)
def test_parent_path_components_are_rejected(monkeypatch, tmp_path, manifest_path, custom_root):
    spec = _spec()
    spec["files"][0]["path"] = manifest_path
    _env(monkeypatch, tmp_path, spec)
    if custom_root is not None:
        monkeypatch.setenv("TTS_SUPERTONIC_MODEL_DIR", custom_root)

    with pytest.raises(rk_artifacts.RKArtifactError, match="must not contain '..'|must name a directory"):
        rk_artifacts.ensure_rk_artifacts()


def test_source_path_parent_component_is_rejected(monkeypatch, tmp_path):
    spec = _spec()
    spec["files"][0]["source_path"] = "rk3576/../escape/model.rknn"
    _env(monkeypatch, tmp_path, spec)

    with pytest.raises(rk_artifacts.RKArtifactError, match="must not contain '..'"):
        rk_artifacts.ensure_rk_artifacts()


def test_empty_endpoint_uses_default(monkeypatch, tmp_path):
    payload = b"model"
    spec = _spec(payload)
    _env(monkeypatch, tmp_path, spec)
    monkeypatch.setenv("HF_ENDPOINT", "")
    seen = []
    monkeypatch.setattr(
        rk_artifacts.urllib.request, "urlopen",
        lambda request, timeout: seen.append(request.full_url) or _Response(payload),
    )
    rk_artifacts.ensure_rk_artifacts()
    assert seen[0].startswith("https://huggingface.co/")

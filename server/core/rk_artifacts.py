"""Optional Rockchip model artifact downloader.

RK userspace runtime libraries are baked into the image. Model artifacts
(.rknn/.rkllm/tokenizer/config/lexicon) are larger and SoC/profile-specific,
so they are described by an external manifest when automatic download is used.
"""

from __future__ import annotations

import hashlib
import http.client
import json
import logging
import os
import re
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

logger = logging.getLogger(__name__)

DEFAULT_ENDPOINT = "https://huggingface.co"
DEFAULT_REVISION = "main"
_UA = "openvoicestream-rk/1.0"
_SUPERTONIC_PATH_PREFIXES = (
    "opt/tts/models/supertonic3/",
    "opt/tts/models/supertonic3-rk3588/",
)


class RKArtifactError(RuntimeError):
    """Raised when RK artifacts cannot be downloaded or verified."""


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _endpoint() -> str:
    """Return a usable HF endpoint, treating an empty compose value as unset."""
    value = os.environ.get("HF_ENDPOINT", "").strip()
    return (value or DEFAULT_ENDPOINT).rstrip("/")


def _download(
    url: str,
    dest: Path,
    *,
    expected_sha256: str | None = None,
    expected_size: int | None = None,
) -> None:
    digest = (expected_sha256 or "").strip().lower()
    resumable = bool(
        expected_size is not None
        and int(expected_size) > 0
        and re.fullmatch(r"[0-9a-f]{64}", digest)
    )
    if resumable:
        _download_resumable(url, dest, digest, int(expected_size))
        return
    req = urllib.request.Request(url, headers={"User-Agent": _UA})
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{dest.name}.", suffix=".tmp", dir=dest.parent
    )
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as out:
            with urllib.request.urlopen(req, timeout=120) as resp:
                status = resp.status
                if status != 200:
                    raise RKArtifactError(f"unexpected HTTP status {status}")
                content_length = resp.headers.get("Content-Length")
                declared_size = None
                if content_length is not None:
                    if not re.fullmatch(r"[0-9]+", content_length):
                        raise RKArtifactError("invalid Content-Length")
                    declared_size = int(content_length)
                received = 0
                while True:
                    chunk = resp.read(1 << 20)
                    if not chunk:
                        break
                    out.write(chunk)
                    received += len(chunk)
                if declared_size is not None and received != declared_size:
                    raise RKArtifactError(
                        f"size mismatch for {dest}: got {received}, expected {declared_size}"
                    )
            out.flush()
            os.fsync(out.fileno())
        if expected_size is not None and received != int(expected_size):
            raise RKArtifactError(
                f"size mismatch for {dest}: got {received}, expected {expected_size}"
            )
        if expected_sha256:
            got = _sha256(tmp)
            if got != expected_sha256:
                raise RKArtifactError(
                    f"sha256 mismatch for {dest}: got {got}, expected {expected_sha256}"
                )
        os.replace(tmp, dest)
    except (urllib.error.URLError, http.client.HTTPException, OSError, EOFError, RKArtifactError) as exc:
        raise RKArtifactError(f"download failed: {url}: {exc}") from exc
    finally:
        tmp.unlink(missing_ok=True)


def _download_resumable(url: str, dest: Path, digest: str, size: int) -> None:
    """Download a sized, hashed artifact while retaining an interrupted prefix."""
    import fcntl

    def fetch(offset: int, part: Path) -> int:
        headers = {"User-Agent": _UA}
        if offset:
            headers["Range"] = f"bytes={offset}-"
        req = urllib.request.Request(url, headers=headers)
        try:
            response = urllib.request.urlopen(req, timeout=120)
        except urllib.error.HTTPError as exc:
            exc.close()
            raise
        with response:
            status = response.status
            if offset and status == 206:
                expected_range = f"bytes {offset}-{size - 1}/{size}"
                if response.headers.get("Content-Range") != expected_range:
                    raise RKArtifactError("invalid HTTP range response")
                content_length = response.headers.get("Content-Length")
                if content_length is not None and content_length != str(size - offset):
                    raise RKArtifactError("invalid HTTP range response")
                mode = "ab"
            elif status == 200:
                offset = 0
                mode = "wb"
            else:
                raise RKArtifactError(f"unexpected HTTP status {status}")
            received = offset
            with part.open(mode) as out:
                while True:
                    chunk = response.read(1 << 20)
                    if not chunk:
                        break
                    if received + len(chunk) > size:
                        part.unlink(missing_ok=True)
                        raise RKArtifactError(
                            f"size mismatch for {dest}: response exceeds expected size"
                        )
                    out.write(chunk)
                    received += len(chunk)
                out.flush()
                os.fsync(out.fileno())
        return received

    try:
        dest.parent.mkdir(parents=True, exist_ok=True)
        stem = f".{dest.name}.{digest}"
        part = dest.with_name(stem + ".part")
        lock = dest.with_name(f".{dest.name}.lock")
        with lock.open("a+") as lock_file:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
            if dest.is_file() and dest.stat().st_size == size and _sha256(dest) == digest:
                return
            if part.exists() and (not part.is_file() or part.stat().st_size > size):
                part.unlink(missing_ok=True)
            for attempt in range(3):
                try:
                    offset = part.stat().st_size if part.exists() else 0
                    if offset == size:
                        if _sha256(part) == digest:
                            os.replace(part, dest)
                            return
                        part.unlink(missing_ok=True)
                        offset = 0
                    received = fetch(offset, part)
                    if received != size:
                        raise RKArtifactError(f"download ended at {received}, expected {size}")
                    if _sha256(part) != digest:
                        part.unlink(missing_ok=True)
                        raise RKArtifactError(f"sha256 mismatch for {dest}")
                    os.replace(part, dest)
                    return
                except urllib.error.HTTPError as exc:
                    if exc.code == 416:
                        part.unlink(missing_ok=True)
                    elif exc.code not in (429, 500, 502, 503, 504):
                        raise RKArtifactError(f"download failed: {url}: {exc}") from exc
                    if attempt == 2:
                        raise RKArtifactError(f"download failed: {url}: {exc}") from exc
                    time.sleep(0.25 * (attempt + 1))
                except (urllib.error.URLError, http.client.HTTPException, OSError, EOFError,
                        RKArtifactError) as exc:
                    if attempt == 2:
                        raise RKArtifactError(f"download failed: {url}: {exc}") from exc
                    time.sleep(0.25 * (attempt + 1))
    except RKArtifactError:
        raise
    except (OSError, EOFError) as exc:
        raise RKArtifactError(f"download failed: {url}: {exc}") from exc


def _load_manifest() -> dict | None:
    manifest_path = os.environ.get("RK_ARTIFACT_MANIFEST", "").strip()
    repo_id = os.environ.get("RK_ARTIFACT_REPO_ID", "").strip()
    if manifest_path:
        path = Path(manifest_path)
        if not path.exists():
            raise RKArtifactError(f"RK_ARTIFACT_MANIFEST not found: {path}")
        return json.loads(path.read_text())
    if repo_id:
        endpoint = _endpoint()
        revision = os.environ.get("RK_ARTIFACT_REVISION", DEFAULT_REVISION)
        url = f"{endpoint}/{repo_id}/resolve/{revision}/rk_manifest.json"
        req = urllib.request.Request(url, headers={"User-Agent": _UA})
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, OSError, json.JSONDecodeError) as exc:
            raise RKArtifactError(f"failed to fetch RK manifest: {url}: {exc}") from exc
    return None


def _contract_strict() -> bool:
    return os.environ.get("RK_ARTIFACT_CONTRACT_STRICT", "1").lower() not in (
        "0",
        "false",
        "no",
    )


def _validate_runtime_contract(spec: dict) -> None:
    """Validate runtime env against the selected RK artifact set contract.

    RKNN artifacts are static-shape model binaries. A wrong runtime shape env
    can still produce audio bytes, but the audio may fail closed-loop ASR.
    Keep the expected env next to the artifact set so profiles and compose
    files cannot silently drift away from the validated model contract.
    """
    contract = spec.get("runtime_contract") or {}
    expected_env = contract.get("env") or {}
    errors: list[str] = []
    for key, expected in expected_env.items():
        got = os.environ.get(key)
        expected_s = str(expected)
        if got != expected_s:
            errors.append(f"{key}: got {got!r}, expected {expected_s!r}")

    if not errors:
        return

    message = (
        "RK artifact runtime contract mismatch for selected artifact set. "
        "Use the profile/compose env that was validated with these artifacts, "
        "or publish a new artifact set with matching runtime_contract. "
        "Details: "
        + "; ".join(errors)
    )
    if _contract_strict():
        raise RKArtifactError(message)
    logger.warning("%s", message)


def _validate_platform(spec: dict) -> None:
    expected = str(spec.get("soc") or "").strip().lower().replace("-", "_")
    actual = os.environ.get("RK_PLATFORM", "").strip().lower().replace("-", "_")
    if expected and actual and expected != actual:
        raise RKArtifactError(
            f"RK artifact set targets {expected!r}, but RK_PLATFORM is {actual!r}"
        )


def _reject_parent_components(path: str, label: str) -> None:
    if ".." in path.replace("\\", "/").split("/"):
        raise RKArtifactError(f"{label} must not contain '..' path components: {path!r}")


def _destination_rel(path: str) -> str:
    """Map only canonical Supertonic paths when a custom TTS root is set."""
    _reject_parent_components(path, "manifest path")
    rel = path.lstrip("/")
    custom_root = os.environ.get("TTS_SUPERTONIC_MODEL_DIR", "").strip()
    if custom_root:
        custom_root = custom_root.rstrip("/")
        for prefix in _SUPERTONIC_PATH_PREFIXES:
            if rel.startswith(prefix):
                _reject_parent_components(custom_root, "TTS_SUPERTONIC_MODEL_DIR")
                custom_rel = custom_root.lstrip("/")
                if custom_rel in ("", "."):
                    raise RKArtifactError(
                        "TTS_SUPERTONIC_MODEL_DIR must name a directory under RK_ARTIFACT_ROOT"
                    )
                return f"{custom_rel}/{rel[len(prefix):]}"
    return rel


def ensure_rk_artifacts() -> None:
    """Download RK artifacts if an RK manifest/repo is configured.

    No-op by default so existing host-mounted deployments continue to work.
    Set RK_ARTIFACT_MANIFEST or RK_ARTIFACT_REPO_ID to enable.
    """
    if os.environ.get("RK_ARTIFACT_AUTO_DOWNLOAD", "1").lower() in ("0", "false", "no"):
        logger.info("RK artifact auto-download disabled.")
        return

    manifest = _load_manifest()
    if not manifest:
        logger.info("No RK artifact manifest configured; using mounted/model-volume artifacts.")
        return

    set_name = os.environ.get("RK_ARTIFACT_SET") or manifest.get("default_set")
    sets = manifest.get("artifact_sets") or {}
    spec = sets.get(set_name)
    if not set_name or not spec:
        raise RKArtifactError(
            f"RK artifact set {set_name!r} not found; available={sorted(sets)}"
        )

    _validate_platform(spec)
    _validate_runtime_contract(spec)
    root = Path(os.environ.get("RK_ARTIFACT_ROOT") or spec.get("root") or "/")
    repo_id = os.environ.get("RK_ARTIFACT_REPO_ID") or manifest.get("hf_repo_id")
    endpoint = _endpoint()
    revision = os.environ.get("RK_ARTIFACT_REVISION") or manifest.get("revision") or DEFAULT_REVISION
    if not repo_id:
        raise RKArtifactError("RK artifact manifest must declare hf_repo_id or set RK_ARTIFACT_REPO_ID")

    logger.info("Ensuring RK artifact set %s under %s", set_name, root)
    for item in spec.get("files") or []:
        rel = _destination_rel(item["path"])
        source_rel = item.get("source_path", item["path"])
        _reject_parent_components(source_rel, "manifest source_path")
        source_rel = source_rel.lstrip("/")
        dest = root / rel
        expected_sha = item.get("sha256")
        if dest.exists() and (not expected_sha or _sha256(dest) == expected_sha):
            logger.info("RK artifact OK: %s", dest)
            continue
        url = f"{endpoint}/{repo_id}/resolve/{revision}/{source_rel}"
        logger.info("Downloading RK artifact %s -> %s", source_rel, rel)
        _download(
            url,
            dest,
            expected_sha256=expected_sha,
            expected_size=item.get("size_bytes"),
        )


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    try:
        ensure_rk_artifacts()
    except RKArtifactError as exc:
        logger.error("%s", exc)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

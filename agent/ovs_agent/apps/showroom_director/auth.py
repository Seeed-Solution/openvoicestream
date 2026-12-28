"""Persistent first-run password authentication & HMAC session cookies for :18000.

Security properties:
- Uses Python standard library ``hashlib.scrypt`` (16-byte random salt, 32-byte key).
- Signs ``ovs_session`` cookies with an independent 32-byte ``cookie_secret``
  using HMAC-SHA256 (``HttpOnly; SameSite=Strict``).
- Atomic ``0600`` + ``fsync`` persistence at ``/var/lib/ovs-agent/auth.json``
  (configurable via ``OVS_AUTH_STATE_PATH`` or ``metadata.showroom.auth_state_path``).
- Automatic ``(ino, mtime_ns)`` hot-reload so CLI ``reset`` / ``set-password``
  takes effect immediately without restarting the container and instantly
  invalidates prior session cookies.
- 100% backward compatible with ``OVS_CONTROL_API_KEY`` (Bearer / X-OVS-Control-Token
  / X-API-Key headers or token login).
"""
from __future__ import annotations

import hashlib
import hmac
import json
import logging
import os
import secrets
import time
from collections import OrderedDict, deque
from dataclasses import dataclass
from pathlib import Path
import threading
from typing import Any, Callable
from urllib.parse import urlsplit

from .arm_client import _atomic_write_json_0600
from .config import DEFAULT_AUTH_STATE_PATH, parse_control_api_keys

logger = logging.getLogger(__name__)

SESSION_COOKIE_NAME = "ovs_session"
SESSION_TTL_S = 7 * 24 * 3600
PASSWORD_MIN_LEN = 8
PASSWORD_MAX_LEN = 128
SCRYPT_N = 16384
SCRYPT_R = 8
SCRYPT_P = 1
SCRYPT_DKLEN = 32
RATE_LIMIT_MAX_FAILURES = 10
RATE_LIMIT_WINDOW_S = 60.0
RATE_LIMIT_MAX_TRACKED_IPS = 1024


@dataclass(frozen=True)
class AuthRecord:
    salt_hex: str
    hash_hex: str
    cookie_secret_hex: str
    scrypt_n: int = SCRYPT_N
    scrypt_r: int = SCRYPT_R
    scrypt_p: int = SCRYPT_P
    updated_at: float = 0.0


def validate_password_strength(password: Any) -> str:
    if not isinstance(password, str):
        raise ValueError("password must be a string")
    if len(password) < PASSWORD_MIN_LEN or len(password) > PASSWORD_MAX_LEN:
        raise ValueError(
            f"password length must be between {PASSWORD_MIN_LEN} and {PASSWORD_MAX_LEN} characters"
        )
    if not password.strip():
        raise ValueError("password must not be whitespace-only")
    return password


def hash_password(
    password: str,
    *,
    salt: bytes | None = None,
    n: int = SCRYPT_N,
    r: int = SCRYPT_R,
    p: int = SCRYPT_P,
) -> tuple[bytes, bytes]:
    raw_salt = salt if salt is not None else secrets.token_bytes(16)
    digest = hashlib.scrypt(
        password.encode("utf-8"),
        salt=raw_salt,
        n=n,
        r=r,
        p=p,
        maxmem=64 * 1024 * 1024,
        dklen=SCRYPT_DKLEN,
    )
    return raw_salt, digest


def is_same_origin_request(request: Any) -> bool:
    """Verify Origin (or Referer when Origin absent on HTTP) matches request Host."""
    req_host = (request.headers.get("Host") or "").strip().lower()
    if not req_host:
        return False
    origin = (request.headers.get("Origin") or "").strip()
    if origin:
        if origin.lower() == "null":
            return False
        origin_host = urlsplit(origin).netloc.strip().lower()
        return bool(origin_host) and origin_host == req_host
    referer = (request.headers.get("Referer") or "").strip()
    if referer:
        referer_host = urlsplit(referer).netloc.strip().lower()
        return bool(referer_host) and referer_host == req_host
    return False


def _is_websocket_upgrade(request: Any) -> bool:
    upgrade = (request.headers.get("Upgrade") or "").strip().lower()
    return upgrade == "websocket" or request.path == "/ws"


def _client_ip(request: Any) -> str:
    return str(getattr(request, "remote", None) or "unknown")


class ShowroomAuthManager:
    """Manages persisted admin password, session cookies, and login rate limiting."""

    def __init__(
        self,
        state_path: str | Path | None = None,
        *,
        env_keys_provider: Callable[[], list[str]] | None = None,
        session_ttl_s: int = SESSION_TTL_S,
        rate_limit_max: int = RATE_LIMIT_MAX_FAILURES,
        rate_limit_window_s: float = RATE_LIMIT_WINDOW_S,
        max_tracked_ips: int = RATE_LIMIT_MAX_TRACKED_IPS,
    ) -> None:
        resolved = (
            Path(state_path)
            if state_path is not None
            else Path((os.environ.get("OVS_AUTH_STATE_PATH") or "").strip() or DEFAULT_AUTH_STATE_PATH)
        )
        self.state_path = resolved
        self._env_keys_provider = env_keys_provider or self._default_env_keys
        self._session_ttl_s = max(60, int(session_ttl_s))
        self._rate_limit_max = max(1, int(rate_limit_max))
        self._rate_limit_window_s = max(1.0, float(rate_limit_window_s))
        self._max_tracked_ips = max(1, int(max_tracked_ips))

        self._state_lock = threading.Lock()
        self._cached_stat: tuple[int, int] | None = None
        self._record: AuthRecord | None = None
        self._ephemeral_token_secret: bytes = secrets.token_bytes(32)
        self._failures_by_ip: OrderedDict[str, deque[float]] = OrderedDict()

    @staticmethod
    def _default_env_keys() -> list[str]:
        raw = os.environ.get("OVS_CONTROL_API_KEY")
        if raw is None or not raw.strip():
            return []
        return parse_control_api_keys(raw)

    @staticmethod
    def is_token_only_mode() -> bool:
        raw = (os.environ.get("OVS_AUTH_TOKEN_ONLY") or "").strip().lower()
        return raw in ("1", "true", "yes", "on")

    def _reload_if_changed(self) -> AuthRecord | None:
        with self._state_lock:
            try:
                st = self.state_path.stat()
            except FileNotFoundError:
                self._cached_stat = None
                self._record = None
                return None
            except OSError:
                logger.warning("unable to stat auth state file: %s", self.state_path, exc_info=True)
                return self._record

            sig = (st.st_ino, st.st_mtime_ns)
            if sig == self._cached_stat:
                return self._record

            try:
                if st.st_size > 64 * 1024:
                    raise ValueError("auth state file exceeds 64 KiB")
                raw = json.loads(self.state_path.read_text(encoding="utf-8"))
                if not isinstance(raw, dict):
                    raise ValueError("auth state root must be an object")
                salt_hex = str(raw.get("salt_hex") or "")
                hash_hex = str(raw.get("hash_hex") or "")
                cookie_secret_hex = str(raw.get("cookie_secret_hex") or "")
                if (
                    len(bytes.fromhex(salt_hex)) < 16
                    or len(bytes.fromhex(hash_hex)) < 16
                    or len(bytes.fromhex(cookie_secret_hex)) < 32
                ):
                    raise ValueError("auth state fields have insufficient entropy")
                rec = AuthRecord(
                    salt_hex=salt_hex,
                    hash_hex=hash_hex,
                    cookie_secret_hex=cookie_secret_hex,
                    scrypt_n=int(raw.get("scrypt_n", SCRYPT_N)),
                    scrypt_r=int(raw.get("scrypt_r", SCRYPT_R)),
                    scrypt_p=int(raw.get("scrypt_p", SCRYPT_P)),
                    updated_at=float(raw.get("updated_at", 0.0)),
                )
                self._record = rec
                self._cached_stat = sig
                return rec
            except Exception:
                logger.warning("ignoring invalid auth state file: %s", self.state_path, exc_info=True)
                self._record = None
                self._cached_stat = sig
                return None

    def has_password(self) -> bool:
        return self._reload_if_changed() is not None

    def env_keys(self) -> list[str]:
        return list(self._env_keys_provider() or [])

    def get_record_summary(self) -> dict[str, Any]:
        rec = self._reload_if_changed()
        return {
            "state_path": str(self.state_path),
            "password_configured": rec is not None,
            "updated_at": rec.updated_at if rec is not None else None,
        }

    def set_password(self, password: str) -> AuthRecord:
        clean = validate_password_strength(password)
        salt, digest = hash_password(clean)
        cookie_secret = secrets.token_bytes(32)
        now = time.time()
        payload = {
            "version": 1,
            "kdf": "scrypt",
            "scrypt_n": SCRYPT_N,
            "scrypt_r": SCRYPT_R,
            "scrypt_p": SCRYPT_P,
            "salt_hex": salt.hex(),
            "hash_hex": digest.hex(),
            "cookie_secret_hex": cookie_secret.hex(),
            "updated_at": now,
        }
        _atomic_write_json_0600(self.state_path, payload)
        # Force reload from disk so _cached_stat matches the freshly replaced inode.
        with self._state_lock:
            self._cached_stat = None
        rec = self._reload_if_changed()
        assert rec is not None
        return rec

    def reset(self) -> bool:
        """Delete persisted auth file so the server returns to first-run setup mode."""
        with self._state_lock:
            existed = False
            try:
                self.state_path.unlink()
                existed = True
            except FileNotFoundError:
                existed = False
            self._cached_stat = None
            self._record = None
            return existed

    def verify_password(self, password: str) -> bool:
        if not isinstance(password, str) or not password:
            return False
        rec = self._reload_if_changed()
        if rec is None:
            return False
        try:
            salt = bytes.fromhex(rec.salt_hex)
            expected = bytes.fromhex(rec.hash_hex)
            _, actual = hash_password(
                password,
                salt=salt,
                n=rec.scrypt_n,
                r=rec.scrypt_r,
                p=rec.scrypt_p,
            )
            return hmac.compare_digest(actual, expected)
        except Exception:
            return False

    def verify_env_token(self, token: str) -> bool:
        if not isinstance(token, str) or not token.strip():
            return False
        keys = self.env_keys()
        if not keys:
            return False
        cand_b = token.strip().encode("utf-8", errors="replace")
        matched = False
        for key in keys:
            if hmac.compare_digest(cand_b, key.encode("utf-8", errors="replace")):
                matched = True
        return matched

    # ── session cookies ─────────────────────────────────────────────

    def _token_cookie_secret(self, keys: list[str]) -> bytes:
        h = hashlib.sha256()
        h.update(self._ephemeral_token_secret)
        for k in keys:
            h.update(b"\x00")
            h.update(k.encode("utf-8", errors="replace"))
        return h.digest()

    def issue_session_cookie(self, *, kind: str = "p") -> str:
        """Sign a new session cookie value (`p` = password, `t` = env token)."""
        exp = int(time.time()) + self._session_ttl_s
        nonce = secrets.token_hex(16)
        if kind == "p":
            rec = self._reload_if_changed()
            if rec is None:
                raise RuntimeError("cannot issue password session cookie without configured password")
            secret = bytes.fromhex(rec.cookie_secret_hex)
        elif kind == "t":
            keys = self.env_keys()
            if not keys:
                raise RuntimeError("cannot issue token session cookie without OVS_CONTROL_API_KEY")
            secret = self._token_cookie_secret(keys)
        else:
            raise ValueError(f"unknown session cookie kind: {kind!r}")
        payload = f"{kind}.{exp}.{nonce}"
        sig = hmac.new(secret, payload.encode("ascii"), hashlib.sha256).hexdigest()
        return f"{payload}.{sig}"

    def verify_session_cookie(self, cookie_value: str | None) -> bool:
        if not cookie_value or not isinstance(cookie_value, str):
            return False
        parts = cookie_value.split(".")
        if len(parts) != 4:
            return False
        kind, exp_raw, nonce, sig = parts
        if kind not in ("p", "t") or not nonce or len(sig) != 64:
            return False
        try:
            exp = int(exp_raw)
        except ValueError:
            return False
        if exp <= int(time.time()):
            return False
        if kind == "p":
            rec = self._reload_if_changed()
            if rec is None:
                return False
            secret = bytes.fromhex(rec.cookie_secret_hex)
        else:
            keys = self.env_keys()
            if not keys:
                return False
            secret = self._token_cookie_secret(keys)
        payload = f"{kind}.{exp}.{nonce}"
        expected = hmac.new(secret, payload.encode("ascii"), hashlib.sha256).hexdigest()
        return hmac.compare_digest(sig, expected)

    def set_cookie_on_response(self, response: Any, request: Any, cookie_value: str) -> None:
        response.set_cookie(
            SESSION_COOKIE_NAME,
            cookie_value,
            max_age=self._session_ttl_s,
            path="/",
            httponly=True,
            samesite="Strict",
            secure=(getattr(request, "scheme", "http") == "https"),
        )

    def clear_cookie_on_response(self, response: Any) -> None:
        response.del_cookie(SESSION_COOKIE_NAME, path="/")

    # ── request authentication ──────────────────────────────────────

    def check_cookie_auth(self, request: Any, *, enforce_origin: bool = True) -> bool:
        """Validate ovs_session cookie (+ same-origin check on unsafe methods and /ws)."""
        cookie_val = request.cookies.get(SESSION_COOKIE_NAME)
        if not self.verify_session_cookie(cookie_val):
            return False
        if enforce_origin and (
            request.method in ("POST", "PUT", "PATCH", "DELETE")
            or _is_websocket_upgrade(request)
        ):
            if not is_same_origin_request(request):
                return False
        return True

    def check_header_token_auth(self, request: Any) -> bool:
        """Validate Bearer / X-OVS-Control-Token / X-API-Key against OVS_CONTROL_API_KEY."""
        keys = self.env_keys()
        if not keys:
            return False
        candidates: list[str] = []
        auth_header = request.headers.get("Authorization")
        if auth_header:
            parts = auth_header.split(None, 1)
            if len(parts) == 2 and parts[0].lower() == "bearer" and parts[1].strip():
                candidates.append(parts[1].strip())
        for hdr_name in ("X-OVS-Control-Token", "X-API-Key"):
            val = request.headers.get(hdr_name)
            if val and val.strip():
                candidates.append(val.strip())
        for cand in candidates:
            if self.verify_env_token(cand):
                return True
        return False

    def is_request_authenticated(self, request: Any, *, enforce_origin: bool = True) -> bool:
        if self.check_header_token_auth(request):
            return True
        return self.check_cookie_auth(request, enforce_origin=enforce_origin)

    def status_payload(self, request: Any) -> dict[str, Any]:
        password_configured = self.has_password()
        env_active = bool(self.env_keys())
        if password_configured:
            auth_mode = "password"
            setup_required = False
        elif env_active:
            auth_mode = "token"
            setup_required = False
        else:
            auth_mode = "setup_required"
            setup_required = True
        authenticated = self.is_request_authenticated(request, enforce_origin=False)
        return {
            "auth_mode": auth_mode,
            "authenticated": authenticated,
            "setup_required": setup_required,
            "password_configured": password_configured,
            "env_api_key_active": env_active,
        }

    # ── lightweight per-IP login rate limit (bounded LRU) ──────────

    def _prune_ip(self, ip: str, now: float, *, create: bool) -> deque[float] | None:
        q = self._failures_by_ip.get(ip)
        if q is None:
            if not create:
                return None
            while len(self._failures_by_ip) >= self._max_tracked_ips:
                self._failures_by_ip.popitem(last=False)
            q = deque()
            self._failures_by_ip[ip] = q
        else:
            self._failures_by_ip.move_to_end(ip)
        cutoff = now - self._rate_limit_window_s
        while q and q[0] <= cutoff:
            q.popleft()
        if not create and not q:
            self._failures_by_ip.pop(ip, None)
            return None
        return q

    def check_rate_limit(self, request: Any) -> tuple[bool, int]:
        ip = _client_ip(request)
        now = time.monotonic()
        q = self._prune_ip(ip, now, create=False)
        if q is not None and len(q) >= self._rate_limit_max:
            retry_after = max(1, int(self._rate_limit_window_s - (now - q[0])))
            return False, retry_after
        return True, 0

    def record_login_failure(self, request: Any) -> None:
        ip = _client_ip(request)
        now = time.monotonic()
        q = self._prune_ip(ip, now, create=True)
        assert q is not None
        q.append(now)

    def clear_login_failures(self, request: Any) -> None:
        ip = _client_ip(request)
        self._failures_by_ip.pop(ip, None)


__all__ = [
    "AuthRecord",
    "PASSWORD_MAX_LEN",
    "PASSWORD_MIN_LEN",
    "SESSION_COOKIE_NAME",
    "ShowroomAuthManager",
    "hash_password",
    "is_same_origin_request",
    "validate_password_strength",
]

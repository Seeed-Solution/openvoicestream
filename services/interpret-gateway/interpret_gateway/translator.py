"""Async HTTP client for the NLLB-200 translator service contract."""
from __future__ import annotations

import logging
from typing import Any

import httpx

logger = logging.getLogger(__name__)


class TranslatorError(RuntimeError):
    """Raised when the remote translator fails, returns non-200, or times out."""


class HttpTranslatorClient:
    """Client for ``POST /translate`` and ``GET /health`` on the translator service."""

    def __init__(self, base_url: str, timeout_s: float = 3.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout_s = timeout_s
        self._client = httpx.AsyncClient(
            base_url=self.base_url,
            timeout=httpx.Timeout(timeout_s),
        )

    async def translate(self, text: str, src_lang: str, tgt_lang: str) -> str:
        """POST ``{"text", "src_lang", "tgt_lang"}`` to ``/translate``."""
        if not text.strip():
            return ""
        try:
            resp = await self._client.post(
                "/translate",
                json={
                    "text": text,
                    "src_lang": src_lang,
                    "tgt_lang": tgt_lang,
                },
            )
        except httpx.TimeoutException as exc:
            logger.warning("Translator timeout after %.2fs", self.timeout_s)
            raise TranslatorError(f"Translator timeout after {self.timeout_s}s") from exc
        except httpx.HTTPError as exc:
            logger.warning("Translator HTTP error: %s", exc)
            raise TranslatorError(f"Translator unavailable: {exc}") from exc

        if resp.status_code != 200:
            body = resp.text[:200]
            logger.warning("Translator returned HTTP %d: %s", resp.status_code, body)
            raise TranslatorError(f"Translator HTTP {resp.status_code}: {body}")

        try:
            data: dict[str, Any] = resp.json()
            translation = data["translation"]
        except (ValueError, KeyError, TypeError) as exc:
            raise TranslatorError(f"Invalid translator payload: {exc}") from exc

        if not isinstance(translation, str):
            raise TranslatorError("Invalid translator payload: translation is not a string")
        return translation

    async def check_health(self, timeout_s: float = 2.0) -> tuple[bool, str | None]:
        """Probe ``GET /health``. Returns ``(is_ok, device_or_none)``."""
        try:
            resp = await self._client.get("/health", timeout=timeout_s)
        except httpx.HTTPError:
            return False, None
        if resp.status_code != 200:
            return False, None
        device: str | None = None
        try:
            payload = resp.json()
            if isinstance(payload, dict) and isinstance(payload.get("device"), str):
                device = payload["device"]
        except ValueError:
            pass
        return True, device

    async def aclose(self) -> None:
        await self._client.aclose()

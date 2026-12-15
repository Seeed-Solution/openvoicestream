"""FastAPI translation routes (``POST /translate``, ``GET /translate/health``).

Keeps the HTTP wire contract compatible with ``services/translator/server.py``
and ``services/interpret-gateway/interpret_gateway/translator.py``, while
delegating process management and inference to
:mod:`server.core.llama_translator`.
"""

from __future__ import annotations

import logging

from fastapi import APIRouter, Depends, FastAPI, HTTPException, Request
from pydantic import BaseModel

from server.core.llama_translator import (
    TranslatorDisabledError,
    TranslatorTimeoutError,
    TranslatorUnavailableError,
    TranslatorUpstreamError,
    get_translator_manager,
)

logger = logging.getLogger(__name__)

router = APIRouter()


class TranslateRequest(BaseModel):
    """Request payload for ``POST /translate``."""

    text: str
    src_lang: str = "zho_Hans"
    tgt_lang: str = "eng_Latn"


class TranslateResponse(BaseModel):
    """Response payload for ``POST /translate``."""

    translation: str
    src_lang: str
    tgt_lang: str
    model: str


def _require_api_key(request: Request) -> None:
    """Reuse the exact authentication dependency used by native OVS routes."""
    from server import main

    return main._require_api_key(request)


@router.post("/translate", response_model=TranslateResponse)
async def translate(
    req: TranslateRequest,
    _: None = Depends(_require_api_key),
) -> TranslateResponse:
    """Translate ``req.text`` from ``req.src_lang`` to ``req.tgt_lang``."""
    text = req.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Empty text")
    src_lang = req.src_lang.strip()
    tgt_lang = req.tgt_lang.strip()
    if not src_lang or not tgt_lang:
        raise HTTPException(status_code=400, detail="Empty src_lang or tgt_lang")

    manager = get_translator_manager()
    try:
        translated, model_name = await manager.translate(
            text=text,
            src_lang=src_lang,
            tgt_lang=tgt_lang,
        )
    except (TranslatorDisabledError, TranslatorUnavailableError) as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except TranslatorTimeoutError as exc:
        raise HTTPException(status_code=504, detail=str(exc)) from exc
    except TranslatorUpstreamError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    return TranslateResponse(
        translation=translated,
        src_lang=src_lang,
        tgt_lang=tgt_lang,
        model=model_name,
    )


@router.get("/translate/health")
async def translate_health() -> dict[str, object]:
    """Health check for the optional in-process translation backend."""
    manager = get_translator_manager()
    try:
        return await manager.health()
    except TranslatorDisabledError as exc:
        logger.warning("translate_health: %s", exc)
        raise HTTPException(status_code=503, detail="translator_disabled") from exc
    except TranslatorUnavailableError as exc:
        logger.warning("translate_health: %s", exc)
        raise HTTPException(status_code=503, detail="translator_unavailable") from exc
    except TranslatorUpstreamError as exc:
        logger.warning("translate_health: %s", exc)
        raise HTTPException(status_code=502, detail="translator_upstream_error") from exc


async def _on_startup() -> None:
    manager = get_translator_manager()
    cfg = manager.current_config()
    if not cfg.enabled:
        return
    if cfg.lazy:
        logger.info("Translator backend enabled in lazy mode (backend=%s)", cfg.backend)
        return
    logger.info("Pre-warming translator backend (OVS_TRANSLATOR_LAZY=0)")
    await manager.ensure_started()


async def _on_shutdown() -> None:
    manager = get_translator_manager()
    try:
        await manager.shutdown()
    except Exception:
        logger.debug("translator shutdown raised", exc_info=True)


def register(app: FastAPI) -> None:
    """Install translation routes and lifecycle hooks onto ``app``."""
    if not any(getattr(route, "path", None) == "/translate" for route in app.routes):
        app.include_router(router)
        app.router.add_event_handler("startup", _on_startup)
        app.router.add_event_handler("shutdown", _on_shutdown)

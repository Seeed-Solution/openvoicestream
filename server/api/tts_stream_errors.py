"""Map errors raised before the first streaming audio frame."""
import logging

from fastapi.responses import JSONResponse

from server.core.tts_backend import TTSInputError

logger = logging.getLogger(__name__)


def stream_error_response(exc: BaseException, saturation: tuple[bool, int | None]):
    """Map a pre-header TTS streaming failure to an honest HTTP response."""
    if isinstance(exc, TTSInputError):
        return JSONResponse({"error": str(exc)}, status_code=400)
    saturated, max_slots = saturation
    if saturated:
        return JSONResponse(
            {
                "error": "tts_backend_busy",
                "detail": str(exc),
                "max_slots": max_slots,
            },
            status_code=429,
            headers={"Retry-After": "1"},
        )
    logger.exception("tts/stream failed before first PCM chunk", exc_info=exc)
    return JSONResponse(
        {"error": "tts_stream_start_failed", "detail": str(exc)},
        status_code=503,
        headers={"Retry-After": "1"},
    )

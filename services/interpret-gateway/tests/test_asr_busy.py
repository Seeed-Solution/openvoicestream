import httpx

from gateway import _is_sessions_full


def _resp(status: int, body) -> httpx.Response:
    return httpx.Response(status, json=body)


def test_sessions_full_is_busy() -> None:
    assert _is_sessions_full(_resp(503, {"status": "not_ready", "reasons": ["sessions_full"]}))


def test_other_not_ready_is_not_busy() -> None:
    assert not _is_sessions_full(_resp(503, {"status": "not_ready", "reasons": ["model_loading"]}))
    assert not _is_sessions_full(httpx.Response(503, text="oops"))
    assert not _is_sessions_full(_resp(503, ["x"]))

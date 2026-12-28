"""Shared env-var coercion helpers (truthy / int / float).

Single source for the boolean / int / float environment parsing that several
opt-in capability modules (``diarization``, ``speaker_embedding``,
``punctuation``) previously each copied verbatim. Behavior is byte-identical to
those copies:

  * ``truthy`` matches the ``1/true/yes/on`` set (case- and space-insensitive),
  * ``env_int`` / ``env_float`` return ``default`` on a missing or unparseable
    value (never raise).

``env`` defaults to ``os.environ`` but is injectable for tests.
"""

from __future__ import annotations

import os
from typing import Mapping, Optional

_TRUTHY = ("1", "true", "yes", "on")
_FALSY = ("0", "false", "no", "off")


def truthy(value, *, default: bool = False) -> bool:
    """Parse an env-flag boolean, returning ``default`` when unset or unrecognised.

    Matches ``1/true/yes/on`` as True and ``0/false/no/off`` as False
    (case/space-insensitive), and tolerates a single matched outer quote pair
    (``"1"`` / ``'true'``) from Docker ``--env-file`` injection. Any other
    unrecognised string returns ``default``.
    """
    if value is None:
        return default
    v = str(value).strip()
    if len(v) >= 2 and v[0] == v[-1] and v[0] in ('"', "'"):
        v = v[1:-1].strip()
    if not v:
        return default
    low = v.lower()
    if low in _TRUTHY:
        return True
    if low in _FALSY:
        return False
    return default


def env_int(key: str, default, env: Optional[Mapping[str, str]] = None):
    """``int`` from ``env[key]``, or ``default`` if missing/unparseable."""
    src = env if env is not None else os.environ
    try:
        return int(src.get(key, default))
    except (TypeError, ValueError):
        return default


def env_float(key: str, default, env: Optional[Mapping[str, str]] = None):
    """``float`` from ``env[key]``, or ``default`` if missing/unparseable."""
    src = env if env is not None else os.environ
    try:
        return float(src.get(key, default))
    except (TypeError, ValueError):
        return default

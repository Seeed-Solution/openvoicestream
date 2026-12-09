"""ALSA device discovery, subprocess capture via ``arecord``, mic profiles, resampling, and RMS metering.

Resampling follows the stdlib linear-resampling approach from ``tools/stream_wav.py``
(without ``numpy``). Built-in XVF3800 channel-select + makeup-gain profiles follow
``agent/ovs_agent/audio/profiles.py`` without importing the ``ovs_agent`` package.
"""
from __future__ import annotations

import array
import asyncio
import contextlib
import logging
import math
import re
import sys
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger(__name__)

TARGET_SAMPLE_RATE = 16000
DEFAULT_FRAME_MS = 100
PREFERRED_RATES = (16000, 48000, 44100, 32000, 24000, 8000)
FALLBACK_FORMATS: tuple[tuple[int, int], ...] = (
    (16000, 1),
    (16000, 2),
    (48000, 2),
    (48000, 1),
    (44100, 2),
    (44100, 1),
)

# Example line:
# card 0: rockchipes8311 [rockchip-es8311], device 0: dailink-multicodecs ES8311 HiFi-0 [dailink-multicodecs ES8311 HiFi-0]
_ARECORD_CARD_RE = re.compile(
    r"^card\s+(?P<card>\d+):\s+(?P<card_part>.+?),\s+device\s+(?P<device>\d+):\s+(?P<dev_part>.+?)\s*$"
)
_BRACKET_NAME_RE = re.compile(r"\[([^\]]+)\]")
_RANGE_RE = re.compile(r"\[\s*(\d+)\s+(\d+)\s*\]")
_HW_PCM_CARD_RE = re.compile(r"Hardware PCM card \d+ '([^']+)'")

# Adapted from agent/ovs_agent/audio/profiles.py:
#   6ch firmware (USB 2886:001e): ch0 + 12.0x gain
#   2ch firmware (USB 2886:001a): ch0 + 2.0x gain
#   unknown device              : ch0 + 1.0x gain (never average XVF3800 channels; ch1+ carries AEC ref)
_XVF3800_6CH_RE = re.compile(r"(?i)C16K6Ch|Flex XVF3800|XVF3800")
_XVF3800_2CH_RE = re.compile(r"(?i)4-Mic Array|XVF3800")


class AudioDeviceLost(RuntimeError):
    """Raised when ALSA capture cannot open, exits unexpectedly, or stalls."""


class AudioConfigError(ValueError):
    """Raised on non-recoverable capture configuration errors (e.g. out-of-range channel)."""


_WARNED_MISSING_BINS: set[str] = set()


def compile_device_regex(name_regex: str | None) -> re.Pattern[str] | None:
    """Compile a device-matching regex once, returning None if empty or invalid."""
    if not name_regex:
        return None
    try:
        return re.compile(name_regex, re.IGNORECASE)
    except re.error as exc:
        logger.error("Invalid AUTO_DEVICE_MATCH regex %r: %s", name_regex, exc)
        return None


def match_audio_device(
    devices: list[dict[str, Any]],
    *,
    device_name: str | None = None,
    name_regex: str | re.Pattern[str] | None = None,
) -> dict[str, Any] | None:
    """Resolve a physical capture device from ``list_audio_devices()`` by card name or regex.

    USB re-plugging can change the ALSA card index (``hw:N,0``), so matching uses the
    card description/name rather than the numeric index. Exact ``device_name`` match
    is preferred; ``name_regex`` (case-insensitive) is used as fallback or for autostart.
    """
    physical = [
        d for d in devices
        if isinstance(d.get("id"), str) and d["id"] != "default" and isinstance(d.get("name"), str)
    ]
    if device_name:
        target = device_name.strip()
        target_low = target.lower()
        target_card = target.split(":", 1)[0].strip().lower()
        for dev in physical:
            if dev["name"] == target:
                return dev
        for dev in physical:
            dev_low = dev["name"].lower()
            dev_card = dev["name"].split(":", 1)[0].strip().lower()
            if dev_low == target_low or dev_card == target_low or dev_card == target_card:
                return dev
    if name_regex is not None:
        pattern = name_regex if isinstance(name_regex, re.Pattern) else compile_device_regex(name_regex)
        if pattern is None:
            return None
        for dev in physical:
            if pattern.search(dev["name"]):
                return dev
    return None


@dataclass(frozen=True)
class AudioDevice:
    id: str
    name: str
    channels: int | None = None
    default: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "channels": self.channels,
            "default": self.default,
        }


@dataclass(frozen=True)
class MicProfile:
    name: str
    channel: int
    gain: float


def resolve_mic_profile(
    device_name: str,
    channels: int,
    *,
    channel_override: int | None = None,
    gain_override: float | None = None,
) -> MicProfile:
    """Resolve channel index and linear makeup gain for an opened capture device.

    Follows ``agent/ovs_agent/audio/profiles.py`` and ``docs/specs/simul-caption-overlay.md``:
    - XVF3800 6ch firmware: ch0, gain 12.0
    - XVF3800 2ch firmware ("4-Mic Array" / "XVF3800"): ch0, gain 2.0
    - Unknown device: ch0, gain 1.0
    Explicit ``channel_override`` / ``gain_override`` from ``/v1/device-session/start``
    take precedence.
    """
    ch_count = max(1, int(channels))
    name = device_name or ""

    if ch_count == 6 and _XVF3800_6CH_RE.search(name):
        prof_name, default_ch, default_gain = "xvf3800-flex-6ch", 0, 12.0
    elif ch_count == 2 and _XVF3800_2CH_RE.search(name):
        prof_name, default_ch, default_gain = "xvf3800-4mic-2ch", 0, 2.0
    else:
        prof_name, default_ch, default_gain = "fallback", 0, 1.0

    if channel_override is not None:
        selected_ch = int(channel_override)
        if not (0 <= selected_ch < ch_count):
            raise AudioConfigError(
                f"Requested channel {selected_ch} out of range for {ch_count}-channel device {name or '(unknown)'!r}"
            )
    else:
        selected_ch = default_ch if 0 <= default_ch < ch_count else 0

    selected_gain = default_gain if gain_override is None else float(gain_override)
    if not math.isfinite(selected_gain) or selected_gain <= 0.0:
        selected_gain = default_gain

    return MicProfile(name=prof_name, channel=selected_ch, gain=selected_gain)


def _extract_display_name(part: str) -> str:
    match = _BRACKET_NAME_RE.search(part)
    if match:
        return match.group(1).strip()
    return part.strip()


def parse_arecord_list(output: str, *, include_default: bool = True) -> list[dict[str, Any]]:
    """Parse ``arecord -l`` stdout into the ``/v1/audio/devices`` list schema."""
    devices: list[AudioDevice] = []
    if include_default:
        devices.append(
            AudioDevice(
                id="default",
                name="System Default",
                channels=None,
                default=True,
            )
        )

    seen_ids: set[str] = {d.id for d in devices}
    for raw_line in output.splitlines():
        line = raw_line.strip()
        match = _ARECORD_CARD_RE.match(line)
        if not match:
            continue
        card_idx = match.group("card")
        dev_idx = match.group("device")
        dev_id = f"hw:{card_idx},{dev_idx}"
        if dev_id in seen_ids:
            continue
        seen_ids.add(dev_id)

        card_name = _extract_display_name(match.group("card_part"))
        dev_name = _extract_display_name(match.group("dev_part"))
        if dev_name and dev_name != card_name:
            display_name = f"{card_name}: {dev_name}"
        else:
            display_name = card_name or dev_name or dev_id

        devices.append(
            AudioDevice(
                id=dev_id,
                name=display_name,
                channels=None,
                default=False,
            )
        )

    return [d.to_dict() for d in devices]


def parse_hw_params_with_card(output: str) -> tuple[list[int], list[int], int | None, str | None]:
    """Parse ``CHANNELS``, ``RATE``, max hardware channels, and resolved card name
    from ``arecord -v --dump-hw-params`` stderr output.
    """
    rates: list[int] = []
    channels: list[int] = []
    max_channels: int | None = None
    card_name: str | None = None

    card_match = _HW_PCM_CARD_RE.search(output)
    if card_match:
        card_name = card_match.group(1).strip()

    for raw_line in output.splitlines():
        line = raw_line.strip()
        if line.startswith("CHANNELS:"):
            val = line.split(":", 1)[1].strip()
            rng = _RANGE_RE.search(val)
            if rng:
                lo, hi = int(rng.group(1)), int(rng.group(2))
                max_channels = max(max_channels or 0, hi)
                raw_ch = list(range(max(1, lo), min(hi, 16) + 1))
            else:
                raw_ch = [int(x) for x in re.findall(r"\d+", val) if int(x) >= 1]
                if raw_ch:
                    max_channels = max(max_channels or 0, max(raw_ch))
            for preferred in (1, 2):
                if preferred in raw_ch and preferred not in channels:
                    channels.append(preferred)
            for ch in sorted(set(raw_ch)):
                if ch not in channels:
                    channels.append(ch)
        elif line.startswith("RATE:"):
            val = line.split(":", 1)[1].strip()
            rng = _RANGE_RE.search(val)
            if rng:
                lo, hi = int(rng.group(1)), int(rng.group(2))
                for preferred in PREFERRED_RATES:
                    if lo <= preferred <= hi and preferred not in rates:
                        rates.append(preferred)
                if not rates and lo > 0:
                    rates.append(lo)
            else:
                raw_rates = [int(x) for x in re.findall(r"\d+", val) if int(x) > 0]
                for preferred in PREFERRED_RATES:
                    if preferred in raw_rates and preferred not in rates:
                        rates.append(preferred)
                for r in raw_rates:
                    if r not in rates:
                        rates.append(r)

    return rates, channels, max_channels, card_name


def parse_hw_params(output: str) -> tuple[list[int], list[int]]:
    """Parse ``CHANNELS`` and ``RATE`` lines from ``arecord --dump-hw-params`` output.

    Returns ``(ordered_rates, ordered_channels)``.
    """
    rates, channels, _, _ = parse_hw_params_with_card(output)
    return rates, channels


def build_format_candidates(
    probed_rates: list[int],
    probed_channels: list[int],
) -> list[tuple[int, int]]:
    """Build ordered, deduplicated ``(rate, channels)`` capture candidates."""
    candidates: list[tuple[int, int]] = []
    seen: set[tuple[int, int]] = set()

    if probed_rates and probed_channels:
        for ch in probed_channels[:3]:
            for rate in probed_rates[:4]:
                pair = (rate, ch)
                if pair not in seen:
                    seen.add(pair)
                    candidates.append(pair)

    for pair in FALLBACK_FORMATS:
        if pair not in seen:
            seen.add(pair)
            candidates.append(pair)
    return candidates


def downmix_and_resample_s16le(
    raw: bytes,
    src_rate: int,
    channels: int,
    dst_rate: int = TARGET_SAMPLE_RATE,
    *,
    channel: int | None = 0,
    gain: float = 1.0,
) -> bytes:
    """Extract channel (or average if ``channel is None``), apply gain + int16 clipping,
    and linearly resample S16_LE PCM to mono ``dst_rate``.

    Default ``channel=0`` avoids averaging AEC reference channels on multi-channel
    arrays such as reSpeaker XVF3800. Adapted from ``tools/stream_wav.py`` (no numpy).
    """
    if not raw:
        return b""
    if channels < 1 or src_rate <= 0 or dst_rate <= 0:
        raise ValueError(
            f"Invalid PCM parameters: src_rate={src_rate}, channels={channels}, dst_rate={dst_rate}"
        )
    if not math.isfinite(gain) or gain <= 0.0:
        raise ValueError(f"Invalid gain={gain!r}; expected finite positive number")

    frame_bytes = channels * 2
    usable = len(raw) - (len(raw) % frame_bytes)
    if usable <= 0:
        return b""
    if usable != len(raw):
        raw = raw[:usable]

    if channels == 1 and src_rate == dst_rate and gain == 1.0:
        return raw

    samples = array.array("h")
    samples.frombytes(raw)
    if sys.byteorder != "little":
        samples.byteswap()

    if channels == 1:
        mono: list[float] = [float(s) for s in samples]
    elif channel is not None:
        ch_idx = channel if 0 <= channel < channels else 0
        mono = [float(samples[i]) for i in range(ch_idx, len(samples), channels)]
    elif channels == 2:
        mono = [(samples[i] + samples[i + 1]) * 0.5 for i in range(0, len(samples), 2)]
    else:
        inv_ch = 1.0 / channels
        mono = [
            sum(samples[i : i + channels]) * inv_ch
            for i in range(0, len(samples), channels)
        ]

    # Apply makeup gain with int16 clipping protection BEFORE resampling.
    if gain != 1.0:
        scaled: list[float] = []
        for s in mono:
            v = s * gain
            if v > 32767.0:
                v = 32767.0
            elif v < -32768.0:
                v = -32768.0
            scaled.append(v)
        mono = scaled

    if src_rate != dst_rate:
        n_in = len(mono)
        n_out = max(1, int(round(n_in * dst_rate / src_rate)))
        if n_in == 1:
            resampled = [mono[0]] * n_out
        else:
            ratio = (n_in - 1) / max(1, n_out - 1) if n_out > 1 else 0.0
            resampled = []
            for i in range(n_out):
                pos = i * ratio
                idx = int(pos)
                frac = pos - idx
                if idx + 1 < n_in:
                    val = mono[idx] * (1.0 - frac) + mono[idx + 1] * frac
                else:
                    val = mono[-1]
                resampled.append(val)
    else:
        resampled = mono

    out = array.array("h")
    for val in resampled:
        iv = int(round(val))
        if iv > 32767:
            iv = 32767
        elif iv < -32768:
            iv = -32768
        out.append(iv)
    if sys.byteorder != "little":
        out.byteswap()
    return out.tobytes()


def pcm16_sum_squares(pcm16_mono: bytes) -> tuple[float, int]:
    """Return ``(sum_of_squares, sample_count)`` for little-endian S16 mono PCM."""
    usable = len(pcm16_mono) - (len(pcm16_mono) % 2)
    if usable <= 0:
        return 0.0, 0
    arr = array.array("h")
    arr.frombytes(pcm16_mono[:usable])
    if sys.byteorder != "little":
        arr.byteswap()
    total = 0.0
    for s in arr:
        total += s * s
    return total, len(arr)


def rms_dbfs_from_sum_squares(
    sum_sq: float,
    count: int,
    floor_db: float = -96.0,
) -> float:
    """Convert accumulated squared int16 samples into finite dBFS (1 decimal place)."""
    if count <= 0 or sum_sq <= 0.0:
        return floor_db
    rms = math.sqrt(sum_sq / count) / 32768.0
    if rms <= 0.0:
        return floor_db
    db = 20.0 * math.log10(rms)
    return round(max(floor_db, min(0.0, db)), 1)


def compute_rms_dbfs(pcm16_mono: bytes, floor_db: float = -96.0) -> float:
    """Compute RMS level in dBFS for a little-endian S16 mono PCM buffer."""
    sum_sq, count = pcm16_sum_squares(pcm16_mono)
    return rms_dbfs_from_sum_squares(sum_sq, count, floor_db=floor_db)


def _close_proc_transports(proc: asyncio.subprocess.Process) -> None:
    """Close subprocess pipe transports so buffered FDs are released immediately."""
    for stream in (proc.stdin, proc.stdout, proc.stderr):
        if stream is None:
            continue
        transport = getattr(stream, "_transport", None)
        if transport is not None:
            with contextlib.suppress(Exception):
                transport.close()
    proc_transport = getattr(proc, "_transport", None)
    if proc_transport is not None:
        with contextlib.suppress(Exception):
            proc_transport.close()


async def _terminate_proc(proc: asyncio.subprocess.Process) -> None:
    """Terminate and reap a subprocess and close pipe transports, resilient against cancellation."""
    try:
        if proc.returncode is None:
            with contextlib.suppress(ProcessLookupError):
                proc.terminate()
            try:
                await asyncio.shield(asyncio.wait_for(proc.wait(), timeout=1.0))
            except (asyncio.TimeoutError, asyncio.CancelledError):
                with contextlib.suppress(ProcessLookupError):
                    proc.kill()
                with contextlib.suppress(Exception, asyncio.CancelledError):
                    await asyncio.shield(asyncio.wait_for(proc.wait(), timeout=1.0))
    finally:
        _close_proc_transports(proc)


async def probe_device_hw_params(
    device: str,
    *,
    arecord_bin: str = "arecord",
    timeout_s: float = 2.0,
) -> tuple[list[int], list[int], int | None, str | None]:
    """Run ``arecord -v --dump-hw-params`` briefly to discover native rates, channels, and resolved card name."""
    try:
        proc = await asyncio.create_subprocess_exec(
            arecord_bin,
            "-v",
            "-D",
            device,
            "--dump-hw-params",
            "-f",
            "S16_LE",
            "-s",
            "1",
            "-t",
            "raw",
            "/dev/null",
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.PIPE,
        )
    except FileNotFoundError:
        return [], [], None, None

    try:
        _, stderr_b = await asyncio.wait_for(proc.communicate(), timeout=timeout_s)
    except asyncio.TimeoutError:
        await _terminate_proc(proc)
        return [], [], None, None
    except BaseException:
        await _terminate_proc(proc)
        raise
    else:
        _close_proc_transports(proc)

    return parse_hw_params_with_card(stderr_b.decode("utf-8", errors="replace"))


async def list_audio_devices(
    *,
    arecord_bin: str = "arecord",
    timeout_s: float = 3.0,
    probe_channels: bool = True,
    busy_devices: set[str] | None = None,
) -> list[dict[str, Any]]:
    """List ALSA capture devices by running ``arecord -l`` (+ ``default``).

    Populates ``channels`` from ``arecord -v --dump-hw-params`` when ``probe_channels``
    is enabled (skipping devices in ``busy_devices`` to avoid EBUSY disruption).
    """
    try:
        proc = await asyncio.create_subprocess_exec(
            arecord_bin,
            "-l",
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
    except FileNotFoundError:
        if arecord_bin not in _WARNED_MISSING_BINS:
            _WARNED_MISSING_BINS.add(arecord_bin)
            logger.warning("%s not found; returning default capture entry only", arecord_bin)
        return parse_arecord_list("", include_default=True)

    try:
        stdout_b, _ = await asyncio.wait_for(proc.communicate(), timeout=timeout_s)
    except asyncio.TimeoutError:
        await _terminate_proc(proc)
        return parse_arecord_list("", include_default=True)
    except BaseException:
        await _terminate_proc(proc)
        raise
    else:
        _close_proc_transports(proc)

    text = stdout_b.decode("utf-8", errors="replace")
    devices = parse_arecord_list(text, include_default=True)

    if probe_channels:
        skip = busy_devices or set()
        for dev in devices:
            dev_id = dev.get("id")
            if not isinstance(dev_id, str) or dev_id == "default" or dev_id in skip:
                continue
            _, _, max_ch, _ = await probe_device_hw_params(
                dev_id,
                arecord_bin=arecord_bin,
                timeout_s=1.0,
            )
            if max_ch is not None:
                dev["channels"] = max_ch

    return devices


async def alsa_audio_source(
    device: str | None = None,
    *,
    channel: int | None = None,
    gain: float | None = None,
    expected_name: str | None = None,
    expected_regex: str | re.Pattern[str] | None = None,
    on_opened: Callable[[str, str], None] | None = None,
    frame_ms: int = DEFAULT_FRAME_MS,
    read_timeout_s: float = 3.0,
    startup_timeout_s: float = 2.0,
    arecord_bin: str = "arecord",
) -> AsyncIterator[bytes]:
    """Capture ALSA audio via ``arecord`` and yield 16 kHz mono PCM16 frames (``frame_ms``).

    Resolves mic profile (channel select + gain) against the opened device's ALSA
    name and native channel count, with optional ``channel`` / ``gain`` overrides.
    Raises :class:`AudioDeviceLost` if no candidate format opens, if ``arecord``
    exits unexpectedly (e.g. USB mic unplugged), or if reads stall beyond
    ``read_timeout_s``.
    """
    requested = (device or "").strip()
    if requested.startswith("-") or "\x00" in requested:
        raise AudioDeviceLost(f"Invalid ALSA device name: {requested!r}")

    listed = await list_audio_devices(arecord_bin=arecord_bin, probe_channels=False)
    device_names: dict[str, str] = {
        str(entry["id"]): str(entry.get("name") or "")
        for entry in listed
        if isinstance(entry.get("id"), str)
    }

    device_candidates: list[str]
    if requested:
        device_candidates = [requested]
    else:
        device_candidates = ["default"]
        for entry in listed:
            dev_id = entry.get("id")
            if isinstance(dev_id, str) and dev_id != "default":
                device_candidates.append(dev_id)

    out_frame_bytes = max(2, int(TARGET_SAMPLE_RATE * frame_ms / 1000) * 2)

    proc: asyncio.subprocess.Process | None = None
    active_dev: str = device_candidates[0]
    active_card_name: str | None = None
    active_rate: int = TARGET_SAMPLE_RATE
    active_ch: int = 1
    first_chunk: bytes = b""
    last_err: str = "unknown error"

    try:
        compiled_expected_re = (
            expected_regex
            if isinstance(expected_regex, re.Pattern)
            else compile_device_regex(expected_regex)
        )
        for dev in device_candidates:
            probed_rates, probed_ch, _, probed_card = await probe_device_hw_params(
                dev,
                arecord_bin=arecord_bin,
            )
            cand_name = probed_card or device_names.get(dev, "")
            # Enforce physical card identity when reopening by card name/regex so an ALSA
            # card-index reassignment race cannot silently capture a different microphone.
            if expected_name or compiled_expected_re is not None:
                name_ok = False
                if expected_name and cand_name:
                    name_ok = (
                        cand_name.lower() == expected_name.lower()
                        or expected_name.lower() in cand_name.lower()
                        or cand_name.lower() in expected_name.lower()
                    )
                if not name_ok and compiled_expected_re is not None and cand_name:
                    name_ok = bool(compiled_expected_re.search(cand_name))
                if not name_ok:
                    last_err = (
                        f"device {dev} resolved to {cand_name!r}, which does not match "
                        f"expected card {expected_name or expected_regex!r}"
                    )
                    continue

            candidates = build_format_candidates(probed_rates, probed_ch)

            for rate, ch in candidates:
                cmd = [
                    arecord_bin,
                    "-D",
                    dev,
                    "-f",
                    "S16_LE",
                    "-r",
                    str(rate),
                    "-c",
                    str(ch),
                    "-t",
                    "raw",
                    "-q",
                    "--fatal-errors",
                ]
                try:
                    cand_proc = await asyncio.create_subprocess_exec(
                        *cmd,
                        stdout=asyncio.subprocess.PIPE,
                        stderr=asyncio.subprocess.PIPE,
                    )
                except FileNotFoundError as exc:
                    raise AudioDeviceLost(f"ALSA capture binary not found: {arecord_bin}") from exc

                assert cand_proc.stdout is not None
                raw_chunk_bytes = max(ch * 2, int(rate * frame_ms / 1000) * ch * 2)
                try:
                    chunk = await asyncio.wait_for(
                        cand_proc.stdout.read(raw_chunk_bytes),
                        timeout=startup_timeout_s,
                    )
                except asyncio.TimeoutError:
                    await _terminate_proc(cand_proc)
                    last_err = f"timeout starting capture on {dev} ({rate}Hz/{ch}ch)"
                    continue
                except BaseException:
                    await _terminate_proc(cand_proc)
                    raise

                if chunk:
                    proc = cand_proc
                    active_dev = dev
                    active_card_name = probed_card
                    active_rate = rate
                    active_ch = ch
                    first_chunk = chunk
                    break

                # EOF immediately -> capture failed to open with this (rate, ch).
                stderr_text = ""
                try:
                    if cand_proc.stderr is not None:
                        with contextlib.suppress(Exception):
                            stderr_b = await asyncio.wait_for(cand_proc.stderr.read(), timeout=0.5)
                            stderr_text = stderr_b.decode("utf-8", errors="replace").strip()
                finally:
                    await _terminate_proc(cand_proc)
                last_err = stderr_text or f"arecord exited with rc={cand_proc.returncode}"

            if proc is not None:
                break

        if proc is None:
            raise AudioDeviceLost(
                f"Unable to open ALSA capture device ({requested or 'default'}): {last_err}"
            )

        # Use canonical enumeration name when active_dev is in arecord -l, else the
        # ALSA-resolved hardware card name from `-v --dump-hw-params`.
        dev_name = device_names.get(active_dev, "") or (active_card_name or "")
        if on_opened is not None:
            with contextlib.suppress(Exception):
                on_opened(active_dev, dev_name)

        profile = resolve_mic_profile(
            dev_name,
            active_ch,
            channel_override=channel,
            gain_override=gain,
        )
        logger.info(
            "ALSA capture opened: device=%s (%r) rate=%d ch=%d profile=%s select_ch=%d gain=%.2f",
            active_dev,
            dev_name,
            active_rate,
            active_ch,
            profile.name,
            profile.channel,
            profile.gain,
        )

        assert proc.stdout is not None
        raw_chunk_bytes = max(active_ch * 2, int(active_rate * frame_ms / 1000) * active_ch * 2)
        raw_buf = bytearray(first_chunk)
        out_buf = bytearray()

        while True:
            while len(raw_buf) >= raw_chunk_bytes:
                slice_raw = bytes(raw_buf[:raw_chunk_bytes])
                del raw_buf[:raw_chunk_bytes]
                converted = downmix_and_resample_s16le(
                    slice_raw,
                    src_rate=active_rate,
                    channels=active_ch,
                    dst_rate=TARGET_SAMPLE_RATE,
                    channel=profile.channel,
                    gain=profile.gain,
                )
                out_buf.extend(converted)
                while len(out_buf) >= out_frame_bytes:
                    frame = bytes(out_buf[:out_frame_bytes])
                    del out_buf[:out_frame_bytes]
                    yield frame

            try:
                more = await asyncio.wait_for(
                    proc.stdout.read(raw_chunk_bytes),
                    timeout=read_timeout_s,
                )
            except asyncio.TimeoutError as exc:
                raise AudioDeviceLost(
                    f"ALSA capture stalled on {active_dev} for {read_timeout_s:.1f}s"
                ) from exc

            if not more:
                stderr_text = ""
                if proc.stderr is not None:
                    with contextlib.suppress(Exception):
                        stderr_b = await asyncio.wait_for(proc.stderr.read(), timeout=0.5)
                        stderr_text = stderr_b.decode("utf-8", errors="replace").strip()
                with contextlib.suppress(Exception):
                    await asyncio.wait_for(proc.wait(), timeout=0.5)
                detail = stderr_text or f"arecord exited with rc={proc.returncode}"
                raise AudioDeviceLost(f"ALSA capture device lost ({active_dev}): {detail}")

            raw_buf.extend(more)
    finally:
        if proc is not None:
            await _terminate_proc(proc)

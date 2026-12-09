#!/usr/bin/env python3
"""Stream a WAV file (resampled to 16 kHz mono PCM16) to interpret-gateway in real time.

Prints each received JSON event with wall-clock offset from stream start and
summarizes first source latency, first caption latency, and per-seg final latency.
"""
from __future__ import annotations

import argparse
import array
import asyncio
import json
import struct
import sys
import time
import wave
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import websockets
from websockets.exceptions import ConnectionClosed

TARGET_SAMPLE_RATE = 16000


def _decode_pcm_to_mono_floats(
    raw: bytes,
    sampwidth: int,
    nchannels: int,
) -> list[float]:
    """Decode PCM WAV bytes (8/16/24/32-bit) into mono floats in [-1.0, 1.0]."""
    if sampwidth == 1:
        # 8-bit WAV PCM is unsigned [0..255]
        samples = [(b - 128) / 128.0 for b in raw]
    elif sampwidth == 2:
        arr = array.array("h")
        arr.frombytes(raw)
        if sys.byteorder != "little":
            arr.byteswap()
        samples = [s / 32768.0 for s in arr]
    elif sampwidth == 3:
        samples = []
        for i in range(0, len(raw) - 2, 3):
            b0, b1, b2 = raw[i], raw[i + 1], raw[i + 2]
            val = b0 | (b1 << 8) | (b2 << 16)
            if val & 0x800000:
                val -= 0x1000000
            samples.append(val / 8388608.0)
    elif sampwidth == 4:
        arr_i = array.array("i")
        arr_i.frombytes(raw)
        if sys.byteorder != "little":
            arr_i.byteswap()
        samples = [s / 2147483648.0 for s in arr_i]
    else:
        raise ValueError(f"Unsupported WAV sample width: {sampwidth} bytes")

    if nchannels == 1:
        return samples

    frame_count = len(samples) // nchannels
    mono: list[float] = []
    inv_ch = 1.0 / nchannels
    for idx in range(frame_count):
        base = idx * nchannels
        mono.append(sum(samples[base : base + nchannels]) * inv_ch)
    return mono


def _resample_linear(samples: list[float], src_rate: int, dst_rate: int) -> list[float]:
    """Linearly resample mono float audio from ``src_rate`` to ``dst_rate``."""
    if src_rate == dst_rate or not samples:
        return samples
    n_in = len(samples)
    n_out = max(1, int(round(n_in * dst_rate / src_rate)))
    if n_in == 1:
        return [samples[0]] * n_out

    ratio = (n_in - 1) / max(1, n_out - 1) if n_out > 1 else 0.0
    out: list[float] = []
    for i in range(n_out):
        pos = i * ratio
        idx = int(pos)
        frac = pos - idx
        if idx + 1 < n_in:
            val = samples[idx] * (1.0 - frac) + samples[idx + 1] * frac
        else:
            val = samples[-1]
        out.append(val)
    return out


def load_wav_16k_mono_pcm16(path: Path) -> bytes:
    """Read a WAV file and convert it to 16 kHz, mono, 16-bit signed LE PCM bytes."""
    with wave.open(str(path), "rb") as wf:
        nchannels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        framerate = wf.getframerate()
        nframes = wf.getnframes()
        raw = wf.readframes(nframes)

    if nchannels == 1 and sampwidth == 2 and framerate == TARGET_SAMPLE_RATE:
        return raw

    mono = _decode_pcm_to_mono_floats(raw, sampwidth=sampwidth, nchannels=nchannels)
    resampled = _resample_linear(mono, src_rate=framerate, dst_rate=TARGET_SAMPLE_RATE)

    pcm16 = bytearray(len(resampled) * 2)
    for idx, sample in enumerate(resampled):
        clamped = max(-1.0, min(1.0, sample))
        val = int(round(clamped * 32767.0))
        struct.pack_into("<h", pcm16, idx * 2, val)
    return bytes(pcm16)


def build_gateway_url(url: str, src: str, tgt: str) -> str:
    parts = urlsplit(url)
    path = parts.path if parts.path and parts.path != "/" else "/v1/interpret"
    params = dict(parse_qsl(parts.query, keep_blank_values=True))
    params.setdefault("src", src)
    params.setdefault("tgt", tgt)
    return urlunsplit((parts.scheme, parts.netloc, path, urlencode(params), parts.fragment))


@dataclass
class StreamSummary:
    first_source_ms: float | None = None
    first_caption_ms: float | None = None
    seg_source_final_ms: dict[int, float] = field(default_factory=dict)
    seg_caption_final_ms: dict[int, float] = field(default_factory=dict)
    seg_gateway_latency_ms: dict[int, int] = field(default_factory=dict)
    events: list[tuple[float, dict]] = field(default_factory=list)


async def stream_wav(
    wav_path: Path,
    gateway_url: str,
    src: str = "auto",
    tgt: str = "en",
    chunk_ms: int = 100,
    realtime: bool = True,
    print_events: bool = True,
) -> StreamSummary:
    pcm = load_wav_16k_mono_pcm16(wav_path)
    bytes_per_chunk = max(2, int(TARGET_SAMPLE_RATE * 2 * chunk_ms / 1000))
    # Align to 2-byte PCM16 sample boundary
    bytes_per_chunk -= bytes_per_chunk % 2
    chunk_s = chunk_ms / 1000.0
    ws_url = build_gateway_url(gateway_url, src=src, tgt=tgt)

    summary = StreamSummary()
    t_start = time.monotonic()

    async with websockets.connect(ws_url, max_size=None) as ws:
        # Wait for ready (or immediate error) before starting audio clock.
        first_raw = await ws.recv()
        if isinstance(first_raw, str):
            first_ev = json.loads(first_raw)
            offset_s = time.monotonic() - t_start
            summary.events.append((offset_s, first_ev))
            if print_events:
                print(f"[+{offset_s:7.3f}s] {json.dumps(first_ev, ensure_ascii=False)}")
            if first_ev.get("type") == "error":
                return summary

        t_stream_start = time.monotonic()

        async def _sender() -> None:
            total = len(pcm)
            chunk_idx = 0
            for offset in range(0, total, bytes_per_chunk):
                frame = pcm[offset : offset + bytes_per_chunk]
                if realtime and chunk_idx > 0:
                    target_t = t_stream_start + chunk_idx * chunk_s
                    sleep_s = target_t - time.monotonic()
                    if sleep_s > 0:
                        await asyncio.sleep(sleep_s)
                await ws.send(frame)
                chunk_idx += 1
            if realtime and chunk_idx > 0:
                target_t = t_stream_start + chunk_idx * chunk_s
                sleep_s = target_t - time.monotonic()
                if sleep_s > 0:
                    await asyncio.sleep(sleep_s)
            await ws.send(json.dumps({"type": "stop"}))

        async def _receiver() -> None:
            try:
                async for raw in ws:
                    if not isinstance(raw, str):
                        continue
                    now_s = time.monotonic() - t_stream_start
                    now_ms = now_s * 1000.0
                    ev = json.loads(raw)
                    summary.events.append((now_s, ev))
                    if print_events:
                        print(f"[+{now_s:7.3f}s] {json.dumps(ev, ensure_ascii=False)}")

                    ev_type = ev.get("type")
                    seg = ev.get("seg")
                    if ev_type == "source":
                        if summary.first_source_ms is None:
                            summary.first_source_ms = now_ms
                        if ev.get("is_final") and isinstance(seg, int):
                            summary.seg_source_final_ms[seg] = now_ms
                    elif ev_type == "caption":
                        if summary.first_caption_ms is None:
                            summary.first_caption_ms = now_ms
                        if ev.get("is_final") and isinstance(seg, int):
                            summary.seg_caption_final_ms[seg] = now_ms
                            if isinstance(ev.get("latency_ms"), int):
                                summary.seg_gateway_latency_ms[seg] = ev["latency_ms"]
            except ConnectionClosed:
                pass

        await asyncio.gather(_sender(), _receiver())

    return summary


def format_summary(summary: StreamSummary) -> str:
    lines = ["", "=== Interpret Stream Summary ==="]
    lines.append(
        f"First source latency : {summary.first_source_ms:.1f} ms"
        if summary.first_source_ms is not None
        else "First source latency : N/A"
    )
    lines.append(
        f"First caption latency: {summary.first_caption_ms:.1f} ms"
        if summary.first_caption_ms is not None
        else "First caption latency: N/A"
    )
    segs = sorted(set(summary.seg_source_final_ms) | set(summary.seg_caption_final_ms))
    if not segs:
        lines.append("Per-seg final latency: (no final segments)")
    else:
        lines.append("Per-seg final latency:")
        for seg in segs:
            src_ms = summary.seg_source_final_ms.get(seg)
            cap_ms = summary.seg_caption_final_ms.get(seg)
            gw_ms = summary.seg_gateway_latency_ms.get(seg)
            delta = (
                f"{cap_ms - src_ms:.1f} ms"
                if src_ms is not None and cap_ms is not None
                else "N/A"
            )
            src_str = f"{src_ms:.1f} ms" if src_ms is not None else "N/A"
            cap_str = f"{cap_ms:.1f} ms" if cap_ms is not None else "N/A"
            gw_str = f"{gw_ms} ms" if gw_ms is not None else "N/A"
            lines.append(
                f"  seg {seg}: source_final={src_str}, caption_final={cap_str}, "
                f"src->cap={delta}, gateway_latency_ms={gw_str}"
            )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Stream a WAV file to interpret-gateway in real time and measure latencies."
    )
    parser.add_argument("wav", type=Path, help="Path to input WAV file")
    parser.add_argument(
        "--url",
        default="ws://127.0.0.1:8630/v1/interpret",
        help="Gateway WebSocket URL (default: ws://127.0.0.1:8630/v1/interpret)",
    )
    parser.add_argument("--src", default="auto", choices=["auto", "zh", "en"])
    parser.add_argument("--tgt", default="en", choices=["zh", "en"])
    parser.add_argument("--chunk-ms", type=int, default=100, help="Audio frame duration in ms")
    parser.add_argument(
        "--no-realtime",
        action="store_true",
        help="Send chunks immediately without real-time pacing",
    )
    args = parser.parse_args()

    summary = asyncio.run(
        stream_wav(
            wav_path=args.wav,
            gateway_url=args.url,
            src=args.src,
            tgt=args.tgt,
            chunk_ms=args.chunk_ms,
            realtime=not args.no_realtime,
            print_events=True,
        )
    )
    print(format_summary(summary))


if __name__ == "__main__":
    main()

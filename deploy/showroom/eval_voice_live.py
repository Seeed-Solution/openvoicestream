#!/usr/bin/env python3
"""Black-box L2/L3 live voice acceptance evaluator (control plane + golden WAV ASR/TTS)."""
from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
import time
import urllib.request
import wave
from pathlib import Path
from typing import Any

import numpy as np
import websockets

_FRAME_BYTES_16K = 512 * 2  # 32ms @ 16kHz
_SESSION_GAP_S = 0.25


def _http_get(url: str, timeout_s: float = 5.0) -> tuple[int, str]:
    with urllib.request.urlopen(url, timeout=timeout_s) as resp:  # noqa: S310
        return int(resp.status), resp.read().decode("utf-8", errors="replace")


def _check_director(director_url: str, *, expect_doa: bool) -> list[dict[str, Any]]:
    base = director_url.rstrip("/")
    results: list[dict[str, Any]] = []

    def _rec(name: str, ok: bool, detail: str) -> None:
        results.append({"check": name, "passed": ok, "detail": detail})

    try:
        st, body = _http_get(f"{base}/api/console/capabilities")
        caps = json.loads(body) if st == 200 else {}
        if st != 200 or not isinstance(caps, dict):
            _rec("director.capabilities", False, f"HTTP {st}")
        else:
            errs: list[str] = []
            for key in ("asr_language", "effective_asr_language"):
                if caps.get(key) not in ("auto", "en", "zh"):
                    errs.append(f"invalid {key}={caps.get(key)!r}")
            ww = caps.get("wakeword") or {}
            if ww.get("running") is not True:
                errs.append(f"wakeword.running={ww.get('running')!r}")
            audio = caps.get("audio") or {}
            if not isinstance(audio.get("input"), dict):
                errs.append("missing audio.input")
            vol = (audio.get("output") or {}).get("volume")
            if not isinstance(vol, (int, float)) or not (0 <= vol <= 100):
                errs.append(f"invalid audio.output.volume={vol!r}")
            summary = f"asr={caps.get('asr_language')} eff={caps.get('effective_asr_language')} vol={vol}"
            _rec("director.capabilities", not errs, "; ".join(errs) if errs else summary)
            if expect_doa:
                doa = caps.get("doa_lock") or {}
                age = doa.get("sample_age_s")
                doa_ok = doa.get("available") is True and isinstance(age, (int, float)) and age < 2.0
                _rec("director.doa_lock", doa_ok, f"available={doa.get('available')} sample_age_s={age}")
    except Exception as exc:
        _rec("director.capabilities", False, str(exc))
        if expect_doa:
            _rec("director.doa_lock", False, f"skipped due to capabilities error: {exc}")

    try:
        st, html = _http_get(f"{base}/")
        missing = [tok for tok in ("wakeTagBox", "asrConflict") if tok not in html]
        _rec("director.index_html", st == 200 and not missing, f"HTTP {st}" + (f" missing={missing}" if missing else " ok"))
    except Exception as exc:
        _rec("director.index_html", False, str(exc))

    try:
        st, js = _http_get(f"{base}/static/console/console.js")
        _rec("director.console_js", st == 200 and len(js) > 0, f"HTTP {st} bytes={len(js)}")
    except Exception as exc:
        _rec("director.console_js", False, str(exc))

    return results


def _load_wav_16k_pcm(wav_path: Path, start_s: float, end_s: float) -> bytes:
    with wave.open(str(wav_path), "rb") as wf:
        sr, ch, sw = wf.getframerate(), wf.getnchannels(), wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())
    if sw == 2:
        data = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sw == 4:
        data = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"unsupported WAV sample width: {sw} bytes")
    if ch > 1:
        data = data.reshape(-1, ch).mean(axis=1)
    if start_s > 0.0 or end_s > 0.0:
        i0 = max(0, int(round(start_s * sr)))
        i1 = int(round(end_s * sr)) if end_s > 0.0 else len(data)
        data = data[i0:max(i0, i1)]
    if sr != 16000 and len(data) > 0:
        new_len = max(1, int(round(len(data) * 16000.0 / sr)))
        data = np.interp(
            np.linspace(0.0, 1.0, num=new_len, endpoint=False),
            np.linspace(0.0, 1.0, num=len(data), endpoint=False),
            data,
        ).astype(np.float32)
    return np.clip(data * 32767.0, -32768, 32767).astype(np.int16).tobytes()


def parse_clip_spec(spec: str) -> dict[str, Any]:
    parts = spec.split(":", 5)
    if len(parts) != 6:
        raise ValueError(f"invalid --clip {spec!r}; expected 'label:start:end:lang:expect_regex:forbid_regex'")
    label, start_s, end_s, lang, expect_re, forbid_re = parts
    return {
        "label": label,
        "start_s": float(start_s or 0.0),
        "end_s": float(end_s or 0.0),
        "lang": lang.strip() or "auto",
        "expect_regex": expect_re,
        "forbid_regex": forbid_re,
    }


def _ws_config(asr_lang: str, tts_lang: str = "auto") -> str:
    return json.dumps({
        "type": "config",
        "asr_language": asr_lang,
        "tts_language": tts_lang,
        "sample_rate": 16000,
        "vad": "none",
        "multi_utterance": True,
    })


async def _eval_asr_clip(
    speech_url: str,
    pcm: bytes,
    clip: dict[str, Any],
    *,
    max_asr_ms: float,
    timeout_s: float,
) -> dict[str, Any]:
    text, latency_ms, errs = "", 0.0, []
    try:
        async with websockets.connect(speech_url, open_timeout=5.0) as ws:
            await ws.send(_ws_config(clip["lang"]))
            for off in range(0, len(pcm), _FRAME_BYTES_16K):
                await ws.send(pcm[off : off + _FRAME_BYTES_16K])
            t0 = time.monotonic()
            await ws.send(json.dumps({"type": "asr_eos"}))
            deadline = t0 + timeout_s
            while time.monotonic() < deadline:
                raw = await asyncio.wait_for(ws.recv(), timeout=max(0.05, deadline - time.monotonic()))
                if not isinstance(raw, str):
                    continue
                msg = json.loads(raw)
                mtype = msg.get("type")
                if mtype in ("asr_final", "conversation.item.input_audio_transcription.completed"):
                    text = str(msg.get("text" if mtype == "asr_final" else "transcript") or "")
                    latency_ms = (time.monotonic() - t0) * 1000.0
                    break
            else:
                errs.append(f"timeout waiting for asr_final ({timeout_s:.1f}s)")
    except Exception as exc:
        errs.append(str(exc))

    if not errs:
        if clip["expect_regex"] and not re.search(clip["expect_regex"], text, re.IGNORECASE):
            errs.append(f"expect /{clip['expect_regex']}/ did not match {text!r}")
        if clip["forbid_regex"] and re.search(clip["forbid_regex"], text):
            errs.append(f"forbid /{clip['forbid_regex']}/ matched {text!r}")
        if latency_ms > max_asr_ms:
            errs.append(f"latency {latency_ms:.0f}ms > {max_asr_ms:.0f}ms")

    return {
        "check": f"asr.{clip['label']}",
        "passed": not errs,
        "text": text,
        "latency_ms": round(latency_ms, 1),
        "detail": "; ".join(errs) if errs else f"text={text!r}",
    }


async def _eval_tts(speech_url: str, lang: str, sample_text: str, timeout_s: float) -> dict[str, Any]:
    pcm_bytes, errs = 0, []
    try:
        async with websockets.connect(speech_url, open_timeout=5.0) as ws:
            await ws.send(_ws_config(lang, lang))
            await ws.send(json.dumps({"type": "text", "text": sample_text, "conversation": "none"}))
            await ws.send(json.dumps({"type": "tts_flush"}))
            deadline = time.monotonic() + timeout_s
            while time.monotonic() < deadline:
                raw = await asyncio.wait_for(ws.recv(), timeout=max(0.05, deadline - time.monotonic()))
                if isinstance(raw, (bytes, bytearray)):
                    pcm_bytes += len(raw)
                elif isinstance(raw, str) and json.loads(raw).get("type") in ("tts_done", "response.output_audio.done", "response.done"):
                    break
    except Exception as exc:
        errs.append(str(exc))
    if not errs and pcm_bytes <= 1000:
        errs.append(f"insufficient TTS PCM bytes: {pcm_bytes}")
    return {"check": f"tts.{lang}", "passed": not errs, "pcm_bytes": pcm_bytes, "detail": "; ".join(errs) if errs else f"bytes={pcm_bytes}"}


async def run_eval(args: argparse.Namespace) -> tuple[int, dict[str, Any]]:
    checks: list[dict[str, Any]] = []
    if args.director_url:
        checks.extend(_check_director(args.director_url, expect_doa=bool(args.expect_doa)))
    if args.speech_url and args.clip:
        if not args.wav:
            raise ValueError("--wav is required when --clip is provided")
        wav_path = Path(args.wav)
        for idx, raw_spec in enumerate(args.clip):
            clip = parse_clip_spec(raw_spec)
            pcm = _load_wav_16k_pcm(wav_path, clip["start_s"], clip["end_s"])
            checks.append(await _eval_asr_clip(args.speech_url, pcm, clip, max_asr_ms=args.max_asr_ms, timeout_s=args.asr_timeout_s))
            if idx + 1 < len(args.clip) or args.check_tts:
                await asyncio.sleep(_SESSION_GAP_S)
    if args.speech_url and args.check_tts:
        for idx, (lang, text) in enumerate((("en", "Hello, ready to begin."), ("zh", "你好，已准备就绪。"))):
            checks.append(await _eval_tts(args.speech_url, lang, text, args.asr_timeout_s))
            if idx == 0:
                await asyncio.sleep(_SESSION_GAP_S)
    passed = bool(checks) and all(c["passed"] for c in checks)
    return (0 if passed else 1), {"ok": passed, "total": len(checks), "passed": sum(1 for c in checks if c["passed"]), "checks": checks}


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Black-box L2/L3 live voice acceptance evaluator.")
    p.add_argument("--director-url", default="", help="Director base URL, e.g. http://127.0.0.1:18000")
    p.add_argument("--expect-doa", action="store_true", help="Assert doa_lock.available and sample_age_s < 2.0")
    p.add_argument("--speech-url", default="", help="Speech WS URL, e.g. ws://127.0.0.1:8621/v2v/stream")
    p.add_argument("--wav", default="", help="Golden WAV file path for --clip evaluations")
    p.add_argument("--clip", action="append", default=[], help="label:start:end:lang:expect_regex:forbid_regex")
    p.add_argument("--max-asr-ms", type=float, default=1500.0, help="Max allowed ASR latency in ms")
    p.add_argument("--asr-timeout-s", type=float, default=5.0, help="Per-session timeout in seconds")
    p.add_argument("--check-tts", action="store_true", help="Verify en and zh TTS return > 1000 bytes of PCM")
    p.add_argument("--json-out", default="", help="Optional path to write JSON report")
    return p


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if not args.director_url and not (args.speech_url and (args.clip or args.check_tts)):
        print("ERROR: specify --director-url and/or --speech-url with --clip/--check-tts", file=sys.stderr)
        return 2
    code, report = asyncio.run(run_eval(args))
    print(f"{'CHECK':<28} {'STATUS':<6} {'LAT(ms)':<8} DETAIL\n" + "-" * 80)
    for c in report["checks"]:
        lat = f"{c['latency_ms']:.1f}" if "latency_ms" in c else "-"
        print(f"{c['check']:<28} {'PASS' if c['passed'] else 'FAIL':<6} {lat:<8} {c['detail']}")
    print(f"\nSummary: {report['passed']}/{report['total']} passed -> exit {code}")
    if args.json_out:
        out = Path(args.json_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return code


if __name__ == "__main__":
    raise SystemExit(main())

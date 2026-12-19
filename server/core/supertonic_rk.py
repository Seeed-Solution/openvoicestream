"""Production Supertonic 3 RKNN runtime.

The runtime deliberately contains no imports from the bench harness.  Model
directories contain data and RKNN files only.  Text tokenization is kept at
the service boundary, while this class owns static-shape padding, duration
bucket selection, denoising and waveform validation.
"""
from __future__ import annotations

from concurrent.futures import CancelledError, ThreadPoolExecutor
from pathlib import Path
from threading import Event
from contextlib import ExitStack
import json

import numpy as np


class CapacityError(ValueError):
    """The duration or token count cannot fit the selected static bucket."""


class _Style:
    def __init__(self, path: Path) -> None:
        obj = json.loads(path.read_text(encoding="utf-8"))
        ttl = obj["style_ttl"]
        dp = obj["style_dp"]
        self.ttl = np.asarray(ttl["data"], dtype=np.float32).reshape(ttl["dims"][1:])[None, ...]
        self.dp = np.asarray(dp["data"], dtype=np.float32).reshape(dp["dims"][1:])[None, ...]


class _Runner:
    def __init__(self, path: Path, core: int) -> None:
        from rknnlite.api import RKNNLite
        self.obj = RKNNLite(verbose=False)
        try:
            for name, call in (("load", lambda: self.obj.load_rknn(str(path))),
                               ("init", lambda: self.obj.init_runtime(core_mask=core))):
                ret = call()
                if ret != 0:
                    raise RuntimeError(f"RKNN {name} failed for {path}: {ret}")
        except BaseException:
            self.obj.release()
            raise

    def infer(self, inputs: list[np.ndarray]) -> np.ndarray:
        return np.asarray(self.obj.inference(inputs=inputs)[0], dtype=np.float32)

    def close(self) -> None:
        self.obj.release()


class _Vector:
    def __init__(self, path: Path, constants: Path, core0: int, core1: int, shape: int) -> None:
        from rknnlite.api import RKNNLite
        with np.load(constants, allow_pickle=False) as data:
            self.t, self.v, self.ck, self.uk = (np.asarray(data[k], dtype=np.float32)
                                                 for k in ("text_emb", "style_ttl", "ck", "uk"))
        self.models = []
        self.pool = None
        try:
            self.models.append(_Runner(path, core0))
            self.models.append(_Runner(path, core1))
            self.pool = ThreadPoolExecutor(max_workers=1)
        except BaseException:
            self.close()
            raise
        self.shape = shape

    def _branch(self, index: int, inputs: list[np.ndarray]) -> np.ndarray:
        result = self.models[index].infer(inputs)
        expected = (1, 144, self.shape)
        if result.shape != expected or not np.isfinite(result).all():
            raise RuntimeError("invalid Supertonic denoiser output")
        return result

    def infer(self, inputs: list[np.ndarray], cancel: Event | None) -> np.ndarray:
        if cancel and cancel.is_set():
            raise CancelledError()
        x, text, style, mask, text_mask, step, total = inputs
        future = self.pool.submit(self._branch, 1,
                                  [x, self.t, self.v, mask, text_mask, step, total, self.uk])
        try:
            cond = self._branch(0, [x, text, style, mask, text_mask, step, total, self.ck])
            uncond = future.result()
        except BaseException:
            from concurrent.futures import wait
            wait([future])
            raise
        if cancel and cancel.is_set():
            raise CancelledError()
        return (x + (4.0 * cond - 3.0 * uncond) * np.float32(1 / 6)) * mask

    def close(self) -> None:
        if self.pool is not None:
            self.pool.shutdown(wait=True, cancel_futures=True)
        with ExitStack() as cleanup:
            for model in self.models:
                cleanup.callback(model.close)


class _Bucket:
    def __init__(self, root: Path, length: int) -> None:
        from rknnlite.api import RKNNLite
        self.length = length
        self.duration = self.text = self.vocoder = self.vector = None
        try:
            shape = root / f"t{length}_l{length}"
            core = RKNNLite.NPU_CORE_0_1 if length == 128 else RKNNLite.NPU_CORE_0
            self.duration = _Runner(shape / f"duration_predictor_t{length}_l{length}.rknn", core)
            self.text = _Runner(shape / f"text_encoder_t{length}_l{length}.rknn", core)
            self.vocoder = _Runner(shape / f"vocoder_t{length}_l{length}.rknn", core)
            vector = root / ("large.rknn" if length == 128 else "cfg.rknn")
            const = root / ("large.npz" if length == 128 else "uncond.npz")
            self.vector = _Vector(vector, const, RKNNLite.NPU_CORE_0, RKNNLite.NPU_CORE_1, length)
        except BaseException:
            self.close()
            raise

    def close(self) -> None:
        with ExitStack() as cleanup:
            for obj in (self.duration, self.text, self.vocoder, self.vector):
                if obj is not None:
                    cleanup.callback(obj.close)


class Runtime:
    sample_rate = 44100
    supported_voices = frozenset(("F1", "M3"))

    def __init__(self, root: Path) -> None:
        self.root = Path(root).resolve()
        cfg_path = self.root / "onnx" / "tts.json"
        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            configured_rate = int(cfg["ae"]["sample_rate"])
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise RuntimeError(f"invalid Supertonic configuration: {cfg_path}") from exc
        if configured_rate != self.sample_rate:
            raise RuntimeError(f"unsupported Supertonic sample rate: {configured_rate}")
        self._buckets: dict[int, _Bucket] = {}
        self._styles: dict[str, _Style] = {}
        try:
            for length in (64, 128):
                self._buckets[length] = _Bucket(self.root, length)
            for voice in self.supported_voices:
                self._styles[voice] = _Style(self.root / "voice_styles" / f"{voice}.json")
        except BaseException:
            self.close()
            raise

    def render(self, ids: np.ndarray, voice: str, speed: float = 1.05,
               cancel_event: Event | None = None) -> np.ndarray:
        if voice not in self._styles:
            raise ValueError(f"unsupported Supertonic voice: {voice}")
        if not np.isfinite(speed) or speed <= 0:
            raise ValueError("speed must be positive and finite")
        values = np.asarray(ids, dtype=np.int64)
        if values.ndim != 1 or not values.size or np.any(values < 0):
            raise ValueError("token ids must be a non-empty non-negative vector")
        if values.size > 128:
            raise CapacityError(f"text requires {values.size} tokens")
        for length in (64, 128):
            if values.size > length:
                continue
            try:
                return self._render_bucket(values, self._buckets[length], self._styles[voice], speed, cancel_event)
            except CapacityError:
                if length == 128:
                    raise
        raise CapacityError("text exceeds 128-frame bucket")

    def _render_bucket(self, values: np.ndarray, bucket: _Bucket, style: _Style,
                       speed: float, cancel: Event | None) -> np.ndarray:
        if cancel and cancel.is_set():
            raise CancelledError()
        ids = np.zeros((1, bucket.length), dtype=np.int64)
        ids[0, :values.size] = values
        text_mask = np.zeros((1, 1, bucket.length), dtype=np.float32)
        text_mask[:, :, :values.size] = 1.0
        duration = bucket.duration.infer([ids, style.dp, text_mask]) / float(speed)
        if not np.isfinite(duration).all() or duration.size != 1:
            raise RuntimeError("invalid Supertonic duration output")
        duration = np.maximum(duration, 0.05).astype(np.float32, copy=False)
        samples = int((duration * self.sample_rate).reshape(-1)[0])
        latent = (samples + 3072 - 1) // 3072
        if latent >= bucket.length:
            raise CapacityError(f"text requires {latent} frames in {bucket.length} bucket")
        text_emb = bucket.text.infer([ids, style.ttl, text_mask])
        mask = np.zeros((1, 1, bucket.length), dtype=np.float32)
        mask[:, :, :latent] = 1.0
        x = np.random.default_rng(123).standard_normal((1, 144, 128), dtype=np.float32)[:, :, :bucket.length] * mask
        for step in range(6):
            x = bucket.vector.infer([x, text_emb, style.ttl, mask, text_mask,
                                     np.array([step], dtype=np.float32), np.array([6], dtype=np.float32)], cancel)
        wav = bucket.vocoder.infer([x]).reshape(-1)[:samples]
        if wav.size != samples or not np.isfinite(wav).all():
            raise RuntimeError("invalid Supertonic waveform")
        peak = float(np.max(np.abs(wav)))
        if not 0.001 < peak < 1.0:
            raise RuntimeError(f"invalid Supertonic waveform peak={peak}")
        return wav.astype(np.float32, copy=False)

    def close(self) -> None:
        with ExitStack() as cleanup:
            for bucket in self._buckets.values():
                cleanup.callback(bucket.close)
            self._buckets.clear()
            self._styles.clear()

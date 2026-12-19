from __future__ import annotations

import threading
import json
import sys
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np

from server.core.supertonic_rk import CapacityError, Runtime


class FakeRKNN:
    NPU_CORE_0 = 1
    NPU_CORE_1 = 2
    NPU_CORE_0_1 = 3
    instances = []
    fail_load = False
    fail_init = False
    branch_error = False
    branch_done = None
    vector_count = 0

    def __init__(self, verbose=False):
        self.steps = []
        self.path = ""
        self.released = False
        self.branch_index = -1
        self.__class__.instances.append(self)

    def load_rknn(self, path):
        self.path = path
        if path.endswith(("cfg.rknn", "large.rknn")):
            self.branch_index = self.__class__.vector_count
            self.__class__.vector_count += 1
        return 1 if self.fail_load else 0

    def init_runtime(self, core_mask=0):
        return 1 if self.fail_init else 0

    def inference(self, inputs):
        if "duration" in self.path:
            return [np.array([[0.05]], dtype=np.float32)]
        if "text_encoder" in self.path:
            return [np.zeros((1, 4, 4), dtype=np.float32)]
        if "vocoder" in self.path:
            return [np.full((1, 2205), 0.1, dtype=np.float32)]
        if len(inputs) == 8:
            self.steps.append((inputs[5].item(), inputs[6].item()))
            if self.branch_error and self.branch_index == 0:
                raise RuntimeError("branch failure")
            if self.branch_error and self.branch_index == 1:
                time.sleep(0.02)
            if self.branch_done is not None:
                self.branch_done.set()
        length = int(inputs[0].shape[-1])
        return [np.zeros((1, 144, length), dtype=np.float32)]

    def release(self):
        self.released = True


def _restore(old):
    for name, module in zip(("rknnlite", "rknnlite.api"), old):
        if module is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = module


def _fake_environment(root):
    api = type("api", (), {"RKNNLite": FakeRKNN})
    module = type("rknnlite", (), {})
    module.api = api
    old = sys.modules.get("rknnlite"), sys.modules.get("rknnlite.api")
    sys.modules["rknnlite"] = module
    sys.modules["rknnlite.api"] = api
    (root / "onnx").mkdir()
    (root / "onnx" / "tts.json").write_text(json.dumps({"ae": {"sample_rate": 44100}}))
    for voice in ("F1", "M3"):
        style = {"style_ttl": {"dims": [1, 4, 4], "data": [0.0] * 16},
                 "style_dp": {"dims": [1, 4, 4], "data": [0.0] * 16}}
        (root / "voice_styles").mkdir(exist_ok=True)
        (root / "voice_styles" / f"{voice}.json").write_text(json.dumps(style))
    for length in (64, 128):
        shape = root / f"t{length}_l{length}"
        shape.mkdir()
        for name in ("duration_predictor", "text_encoder", "vocoder"):
            (shape / f"{name}_t{length}_l{length}.rknn").touch()
    for name in ("cfg.rknn", "large.rknn"):
        (root / name).touch()
    values = {k: np.zeros((1, 4, 4), dtype=np.float32) for k in ("text_emb", "style_ttl", "ck", "uk")}
    np.savez(root / "uncond.npz", **values)
    np.savez(root / "large.npz", **values)
    return old


class RealRuntimeContractTest(unittest.TestCase):
    def setUp(self):
        FakeRKNN.instances.clear()
        FakeRKNN.vector_count = 0
        FakeRKNN.fail_load = FakeRKNN.fail_init = False
        FakeRKNN.branch_error = False

    def test_construct_and_render_both_buckets_and_six_steps(self):
        with tempfile.TemporaryDirectory() as d:
            old = _fake_environment(Path(d))
            try:
                runtime = Runtime(Path(d))
                audio = runtime.render(np.arange(4), "M3")
                self.assertEqual((audio.dtype, audio.shape), (np.float32, (2205,)))
                self.assertEqual(len(FakeRKNN.instances), 10)
                runtime.render(np.arange(128), "F1")
                branches = [x for x in FakeRKNN.instances if x.branch_index >= 0]
                self.assertEqual([x.steps for x in branches], [[(i, 6) for i in range(6)]] * 4)
                with self.assertRaises(CapacityError):
                    runtime.render(np.arange(129), "F1")
                runtime.close()
                self.assertTrue(all(x.released for x in FakeRKNN.instances))
            finally:
                _restore(old)

    def test_load_and_init_failures_release(self):
        for attribute in ("fail_load", "fail_init"):
            with tempfile.TemporaryDirectory() as d:
                old = _fake_environment(Path(d))
                setattr(FakeRKNN, attribute, True)
                try:
                    with self.assertRaises(RuntimeError):
                        Runtime(Path(d))
                    self.assertTrue(all(x.released for x in FakeRKNN.instances))
                finally:
                    setattr(FakeRKNN, attribute, False)
                    _restore(old)

    def test_branch_error_waits_for_other_branch(self):
        with tempfile.TemporaryDirectory() as d:
            old = _fake_environment(Path(d))
            done = threading.Event()
            FakeRKNN.branch_error = True
            FakeRKNN.branch_done = done
            try:
                runtime = Runtime(Path(d))
                with self.assertRaises(RuntimeError):
                    runtime.render(np.arange(4), "F1")
                self.assertTrue(done.is_set())
                runtime.close()
            finally:
                FakeRKNN.branch_done = None
                _restore(old)


if __name__ == "__main__":
    unittest.main()


def test_predicted_frames_keep_one_masked_frame(monkeypatch, tmp_path):
    old = _fake_environment(tmp_path)
    FakeRKNN.branch_error = False
    try:
        runtime = Runtime(tmp_path)
        for frames in (63, 64, 127, 128):
            samples = frames * 3072 - 100
            seen = []
            for n, bucket in runtime._buckets.items():
                def duration(inputs, n=n):
                    seen.append(n)
                    return np.array([samples / 44100], dtype=np.float32)
                monkeypatch.setattr(bucket.duration, "infer", duration)
                monkeypatch.setattr(bucket.vocoder, "infer", lambda inputs: np.full(128 * 3072, .2))
            if frames == 128:
                with unittest.TestCase().assertRaises(CapacityError):
                    runtime.render(np.arange(64), "F1", 1.0)
            else:
                assert abs(len(runtime.render(np.arange(64), "F1", 1.0)) - samples) <= 1
            assert seen == ([64] if frames == 63 else [64, 128])
        runtime.close()
    finally:
        _restore(old)

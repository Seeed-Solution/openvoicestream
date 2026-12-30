"""Tests for the /proc/asound/cards-based audio device resolver.

The resolver reads ALSA-native card identity (immune to PortAudio dropping a
busy/late USB device) and hands sounddevice a stable NAME SUBSTRING (e.g.
``XVF3800``) rather than a pinned index. So ``resolve_*`` returns either an int
index (explicit/numeric input) or a name-token string.
"""
from __future__ import annotations

import logging
from types import SimpleNamespace

import pytest

from ovs_agent import audio_io as audio_io_module
from ovs_agent.audio import devices, profiles
from ovs_agent.audio_io import AudioIO

# A realistic Jetson Orin NX card list: reSpeaker (real) + HDA/APE (phantom).
_CARDS_WITH_RESPEAKER = [
    (0, "C16K6Ch", "USB-Audio - reSpeaker Flex XVF3800 C16K6Ch"),
    (1, "HDA", "tegra-hda - NVIDIA Jetson Orin NX HDA"),
    (2, "APE", "tegra-ape - NVIDIA Jetson Orin NX APE"),
]
_CARDS_NO_RESPEAKER = [
    (1, "HDA", "tegra-hda - NVIDIA Jetson Orin NX HDA"),
    (2, "APE", "tegra-ape - NVIDIA Jetson Orin NX APE"),
    (3, "Generic", "USB-Audio - Some Generic USB Mic"),
]


def test_explicit_int_index_passthrough():
    assert devices.resolve_input_index(24) == 24


def test_numeric_string_resolves_to_index():
    assert devices.resolve_input_index("24") == 24


def test_explicit_name_substring_passthrough():
    # A non-"auto", non-numeric value is handed straight to sounddevice.
    assert devices.resolve_input_index("reSpeaker") == "reSpeaker"


def test_linux_topology_signature_changes_without_proc_asound(monkeypatch):
    """Docker exposes sysfs/dev hot-plug state without a procfs bind mount."""
    monkeypatch.setattr(devices.os.path, "exists", lambda _path: False)
    state = {
        "/sys/class/sound": (("card0", "../../devices/fallback"),),
        "/dev/snd/by-id": (),
    }
    monkeypatch.setattr(
        devices,
        "_directory_link_signature",
        lambda path: state[path],
    )
    before = devices.linux_audio_topology_signature()

    state["/sys/class/sound"] += (("card3", "../../devices/xvf3800"),)
    state["/dev/snd/by-id"] = (
        ("usb-Seeed_Studio_reSpeaker_XVF3800-00", "../controlC3"),
    )
    after = devices.linux_audio_topology_signature()

    assert before != after
    assert before[0] == after[0] == ()


def test_auto_finds_respeaker_and_returns_stable_token(monkeypatch):
    monkeypatch.setattr(devices, "_read_sound_cards", lambda: _CARDS_WITH_RESPEAKER)
    monkeypatch.setattr(devices.time, "sleep", lambda _s: None)
    # Both directions resolve to the stable USB product token, not a card index.
    assert devices.resolve_input_index("auto") == "XVF3800"
    assert devices.resolve_output_index("auto") == "XVF3800"


def test_auto_never_falls_back_to_a_phantom_card(monkeypatch):
    # No reSpeaker present: must pick the real Generic card, never HDA/APE.
    monkeypatch.setenv("MIC_RESOLVE_TIMEOUT_S", "1")
    monkeypatch.setattr(devices, "_read_sound_cards", lambda: _CARDS_NO_RESPEAKER)
    monkeypatch.setattr(devices.time, "sleep", lambda _s: None)
    resolved = devices.resolve_input_index("auto")
    assert "HDA" not in str(resolved)
    assert "APE" not in str(resolved)
    assert "Generic" in str(resolved)


class _WordSplittingFakeSD:
    """Mock sounddevice whose string lookup mirrors real sounddevice word-splitting."""

    def __init__(self, device_list: list[dict]):
        self._devices = device_list
        self.default = SimpleNamespace(device=(0, 0))
        self.input_opens: list[int | str | None] = []
        self.output_opens: list[int | str | None] = []

    def query_devices(self, device=None, kind=None):
        if device is None:
            if kind == "input":
                return self._devices[self.default.device[0]]
            if kind == "output":
                return self._devices[self.default.device[1]]
            return list(self._devices)
        if isinstance(device, int):
            return self._devices[device]
        if isinstance(device, str):
            ch_key = (
                "max_input_channels"
                if kind == "input"
                else "max_output_channels"
                if kind == "output"
                else None
            )
            words = device.lower().split()
            matches = []
            for d in self._devices:
                if ch_key and int(d.get(ch_key, 0) or 0) <= 0:
                    continue
                name_l = str(d.get("name", "")).lower()
                if all(w in name_l for w in words):
                    matches.append(d)
            if len(matches) == 1:
                return matches[0]
            if len(matches) > 1:
                raise ValueError(
                    f"Multiple {kind or ''} devices found for {device!r}".replace("  ", " ")
                )
            raise ValueError(f"No {kind or ''} device matching {device!r}".replace("  ", " "))
        raise TypeError(f"unexpected device selector: {device!r}")

    def check_input_settings(self, *, device=None, samplerate=None, channels=None, dtype=None):
        self.query_devices(device, kind="input")

    def RawInputStream(self, **kwargs):
        dev = kwargs["device"]
        # Validate via query_devices just like real PortAudio/sounddevice does.
        self.query_devices(dev, kind="input")
        self.input_opens.append(dev)
        return SimpleNamespace(device=dev, start=lambda: None, stop=lambda: None, close=lambda: None)

    def RawOutputStream(self, **kwargs):
        dev = kwargs["device"]
        self.query_devices(dev, kind="output")
        self.output_opens.append(dev)
        return SimpleNamespace(device=dev, start=lambda: None, stop=lambda: None, close=lambda: None)

    def _terminate(self):
        return None

    def _initialize(self):
        return None


def _reachy_mini_device_list() -> list[dict]:
    """PortAudio list observed on real J4012 + USB Reachy Mini Lite."""
    devs: list[dict] = [
        {
            "index": 0,
            "name": "Reachy Mini Camera: USB Audio (hw:0,0)",
            "max_input_channels": 2,
            "max_output_channels": 0,
            "default_samplerate": 16000.0,
        }
    ]
    for idx in range(1, 25):
        devs.append(
            {
                "index": idx,
                "name": f"NVIDIA Jetson Orin NX APE: -(hw:1,{idx})",
                "max_input_channels": 0,
                "max_output_channels": 0,
                "default_samplerate": 48000.0,
            }
        )
    devs.append(
        {
            "index": 25,
            "name": "Reachy Mini Audio: USB Audio (hw:3,0)",
            "max_input_channels": 2,
            "max_output_channels": 2,
            "default_samplerate": 48000.0,
        }
    )
    return devs


def test_resolve_portaudio_device_reachy_mini_audio_unambiguous_input_and_output():
    fake_sd = _WordSplittingFakeSD(_reachy_mini_device_list())

    # Confirm raw sounddevice word-splitting collides on input.
    with pytest.raises(ValueError, match="Multiple input devices found"):
        fake_sd.query_devices("Reachy Mini Audio", kind="input")

    assert (
        devices.resolve_portaudio_device(
            "Reachy Mini Audio", kind="input", sd_module=fake_sd
        )
        == 25
    )
    assert (
        devices.resolve_portaudio_device(
            "Reachy Mini Audio", kind="output", sd_module=fake_sd
        )
        == 25
    )


def test_resolve_portaudio_device_prefers_exact_match_over_longer_substring():
    fake_sd = _WordSplittingFakeSD(
        [
            {
                "index": 0,
                "name": "Reachy Mini Audio Pro",
                "max_input_channels": 2,
                "max_output_channels": 2,
                "default_samplerate": 48000.0,
            },
            {
                "index": 1,
                "name": "Reachy Mini Audio",
                "max_input_channels": 2,
                "max_output_channels": 2,
                "default_samplerate": 48000.0,
            },
        ]
    )
    assert (
        devices.resolve_portaudio_device(
            "reachy mini audio", kind="input", sd_module=fake_sd
        )
        == 1
    )


def test_profiles_and_audio_io_open_reachy_mini_audio_without_collision(
    monkeypatch, caplog
):
    fake_sd = _WordSplittingFakeSD(_reachy_mini_device_list())
    monkeypatch.setattr(profiles, "sd", fake_sd, raising=False)
    monkeypatch.setattr(profiles, "_load_yaml_profiles", lambda _d: None)
    monkeypatch.setattr(audio_io_module, "sd", fake_sd)

    with caplog.at_level(logging.WARNING, logger="ovs_agent.audio.profiles"):
        prof = profiles.resolve_mic_profile("Reachy Mini Audio")

    assert prof.name == "fallback"
    assert prof.mic_channels == 2
    assert not any("could not query device" in r.message for r in caplog.records)

    audio = AudioIO(
        input_device="Reachy Mini Audio",
        output_device="Reachy Mini Audio",
        mic_channels_cfg="auto",
        mic_channel_select_cfg="auto",
    )
    audio._input_callback = lambda *args: None
    audio._input_capture_active = True
    audio._open_input_stream()
    audio._ensure_output()

    assert fake_sd.input_opens == [25]
    assert fake_sd.output_opens == [25]
    assert audio._mic_channels == 2
    assert audio.output_sr == 48000


def test_auto_mode_with_reachy_camera_and_audio_resolves_to_audio_card(monkeypatch):
    fake_sd = _WordSplittingFakeSD(_reachy_mini_device_list())
    monkeypatch.setattr(profiles, "sd", fake_sd, raising=False)
    monkeypatch.setattr(profiles, "_load_yaml_profiles", lambda _d: None)
    monkeypatch.setattr(audio_io_module, "sd", fake_sd)
    monkeypatch.setattr(devices.time, "sleep", lambda _s: None)
    monkeypatch.setattr(
        devices,
        "_read_sound_cards",
        lambda: [
            (0, "Camera", "USB-Audio - Reachy Mini Camera"),
            (3, "Audio", "USB-Audio - Reachy Mini Audio"),
        ],
    )
    monkeypatch.setattr(
        devices,
        "_read_pcm_caps",
        lambda: {0: {"input"}, 3: {"input", "output"}},
    )

    audio = AudioIO(
        input_device="auto",
        output_device="auto",
        mic_channels_cfg="auto",
        mic_channel_select_cfg="auto",
    )
    audio._input_callback = lambda *args: None
    audio._input_capture_active = True
    audio._open_input_stream()
    audio._ensure_output()

    assert fake_sd.input_opens == [25]
    assert fake_sd.output_opens == [25]


def test_resolve_portaudio_device_preserves_error_on_true_ambiguity(monkeypatch):
    ambiguous = _WordSplittingFakeSD(
        [
            {
                "index": 0,
                "name": "Reachy Mini Audio: USB Audio (hw:0,0)",
                "max_input_channels": 2,
                "max_output_channels": 2,
                "default_samplerate": 48000.0,
            },
            {
                "index": 1,
                "name": "Reachy Mini Audio: USB Audio (hw:3,0)",
                "max_input_channels": 2,
                "max_output_channels": 2,
                "default_samplerate": 48000.0,
            },
        ]
    )
    # Must NOT silently pick index 0 or 1 when two devices contain the contiguous substring.
    assert (
        devices.resolve_portaudio_device(
            "Reachy Mini Audio", kind="input", sd_module=ambiguous
        )
        == "Reachy Mini Audio"
    )

    monkeypatch.setattr(profiles, "sd", ambiguous, raising=False)
    with pytest.raises(ValueError, match="Multiple input devices found"):
        profiles._device_signature("Reachy Mini Audio")

    monkeypatch.setattr(audio_io_module, "sd", ambiguous)
    audio = AudioIO(input_device="Reachy Mini Audio", mic_channels_cfg=2)
    audio._input_callback = lambda *args: None
    audio._input_capture_active = True
    with pytest.raises(ValueError, match="Multiple input devices found"):
        audio._open_input_stream()


@pytest.mark.asyncio
async def test_hotplug_retry_resolves_reachy_mini_audio_once_enumerated(monkeypatch):
    import asyncio

    # Initially USB Reachy Mini Lite is unplugged (neither Camera nor Audio is present).
    unplugged = [d for d in _reachy_mini_device_list() if d["index"] not in (0, 25)]
    fake_sd = _WordSplittingFakeSD(unplugged)
    monkeypatch.setattr(profiles, "sd", fake_sd, raising=False)
    monkeypatch.setattr(profiles, "_load_yaml_profiles", lambda _d: None)
    monkeypatch.setattr(audio_io_module, "sd", fake_sd)

    audio = AudioIO(
        input_device="Reachy Mini Audio",
        output_device="Reachy Mini Audio",
        mic_channels_cfg="auto",
        mic_channel_select_cfg="auto",
    )
    audio._input_callback = lambda *args: None
    audio._input_capture_active = True
    audio._input_reconnect_min_s = 0.001
    audio._input_reconnect_max_s = 0.01
    audio._input_reconnect_backoff_s = 0.001

    with pytest.raises(ValueError, match="No input device matching"):
        audio._open_input_stream()
    assert audio._input_stream is None

    # USB Reachy Mini Audio enumerates alongside Reachy Mini Camera.
    fake_sd._devices = _reachy_mini_device_list()
    task = asyncio.create_task(audio._watch_devices())
    try:
        for _ in range(50):
            if audio._input_stream is not None:
                break
            await asyncio.sleep(0.002)
        assert audio._input_stream is not None
        assert fake_sd.input_opens == [25]
        assert audio._mic_channels == 2
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)

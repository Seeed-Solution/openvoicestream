"""Guard the explicit RK3576/RK3588 multilingual language routes."""

from pathlib import Path

import pytest

from tools.resolve_profile import EXIT_UNSUPPORTED, ResolveError, resolve


ROOT = Path(__file__).resolve().parents[2]
SELECTED = "en es ru tr de id it sv pl pt cs el fr nl fi ro hu ja ko ar vi".split()
SELECTED_OTHER = set(SELECTED) - {"en"}
REJECTED = "hi da yue th ms tl fa mk".split()


@pytest.mark.parametrize("device,quant", [("rk3576", "w4a16_g128"), ("rk3588", "w8a8")])
@pytest.mark.parametrize("language", SELECTED)
def test_selected_languages_resolve_to_supertonic(device, quant, language):
    env, cell, warnings = resolve(language, device)
    assert cell["ovs_profile"] == f"{device}-supertonic3"
    assert cell["status"] == "measured"
    assert cell["asr"]["backend"] == "rk.asr"
    assert cell["asr"]["quant"] == quant
    assert cell["tts"]["backend"] == "rk.supertonic3"
    assert cell["tts"]["quant"] == "FP16 RKNN, 6 steps, 64/128 buckets"
    assert env["OVS_PROFILE"] == cell["ovs_profile"]
    assert env["ASR_LANGUAGE"] == language
    assert env["TTS_LANGUAGE"] == language
    assert not warnings


@pytest.mark.parametrize("device", ["rk3576", "rk3588"])
@pytest.mark.parametrize("language", REJECTED)
def test_unselected_languages_keep_main_route(device, language):
    if device == "rk3576":
        with pytest.raises(ResolveError) as error:
            resolve(language, device)
        assert error.value.code == EXIT_UNSUPPORTED
    else:
        env, cell, _ = resolve(language, device)
        assert cell["status"] == "untested"
        assert cell["ovs_profile"] == "rk3588-kokoro-rknn"


@pytest.mark.parametrize("language,normalized", [("JA_jp", "ja"), ("ko-KR", "ko"), ("ES-es", "es")])
def test_language_aliases_use_the_exact_route(language, normalized):
    env, cell, _ = resolve(language, "rk3576")
    assert cell["language"] == normalized
    assert env["OVS_LANGUAGE"] == normalized
    assert env["TTS_LANGUAGE"] == normalized


def test_matrix_has_no_duplicate_rk_language_cells():
    import yaml

    matrix = yaml.safe_load((ROOT / "configs/matrix/language_device.yaml").read_text())
    assert set(matrix["languages"]) == set(SELECTED + REJECTED + ["zh"])
    for device in ("rk3576", "rk3588"):
        cells = [cell for cell in matrix["cells"] if cell.get("device") == device and cell.get("language")]
        languages = [cell["language"] for cell in cells]
        assert len(languages) == len(set(languages))
        assert set(languages) == set(SELECTED_OTHER)


@pytest.mark.parametrize("device", ["rk3576", "rk3588"])
@pytest.mark.parametrize("language", ["en", "en-US", "EN_gb"])
def test_english_routes_to_supertonic(device, language):
    env, cell, warnings = resolve(language, device)
    assert cell["ovs_profile"] == f"{device}-supertonic3"
    assert cell["status"] == "measured"
    assert env["ASR_LANGUAGE"] == "en"
    assert env["TTS_LANGUAGE"] == "en"
    assert not warnings


def test_existing_rk3576_zh_route_is_unchanged():
    _, cell, _ = resolve("zh", "rk3576")
    assert cell["ovs_profile"] == "rk3576-piper"
    assert cell["status"] == "measured"


def test_existing_rk3588_zh_route_is_unchanged():
    _, cell, _ = resolve("zh", "rk3588")
    assert cell["ovs_profile"] == "rk3588-default"
    assert cell["status"] == "measured"

import importlib.util
from pathlib import Path

from server.core.v2v import LowLatencyTTSBuffer, SentenceBuffer


def test_low_latency_tts_buffer_emits_cjk_clause_before_full_sentence():
    buf = LowLatencyTTSBuffer(language="zh", min_chars=8, target_chars=12, max_chars=16)

    assert list(buf.add("从前有个小狐狸，")) == ["从前有个小狐狸，"]
    assert list(buf.add("它特别喜欢冒险。")) == ["它特别喜欢冒险。"]
    assert buf.is_empty()


def test_low_latency_tts_buffer_emits_bounded_cjk_run_without_punctuation():
    buf = LowLatencyTTSBuffer(language="zh", target_chars=10, max_chars=14)

    chunks = list(buf.add("这是一个没有标点但应该尽快开口的中文回复"))

    assert chunks == ["这是一个没有标点但应该尽快开口"]
    assert list(buf.flush()) == ["的中文回复"]


def test_low_latency_tts_buffer_first_clause_rules_and_reset(monkeypatch):
    # Soft comma >=6 splits first clause; chunk 2 restores steady 15/24/40.
    buf = LowLatencyTTSBuffer(language="zh")
    out = [c for ch in "从前有个小狐狸，它特别喜欢，收集各种小玩意儿。" for c in buf.add(ch)]
    assert out == ["从前有个小狐狸，", "它特别喜欢，收集各种小玩意儿。"] and not list(buf.flush())

    # No-punct waits past 15 chars (no mid-word cut), cuts at 22nd char.
    buf2 = LowLatencyTTSBuffer(language="zh")
    text_21 = "今天北京的天气非常晴朗适合去公园散步晒太阳"
    assert [c for ch in text_21 for c in buf2.add(ch)] == []
    assert list(buf2.add("呀")) == [text_21 + "呀"] and not list(buf2.flush())

    # Short early comma (<6) waits for >=6 or 22; flush/reset re-arms first clause.
    buf3 = LowLatencyTTSBuffer(language="zh")
    assert list(buf3.add("好的，")) == [] and list(buf3.add("我现在立刻去帮你检查一下")) == []
    assert list(buf3.add("客厅里的设备，")) == ["好的，我现在立刻去帮你检查一下客厅里的设备，"]
    assert list(buf3.flush()) == []
    assert list(buf3.add("明天也会晴朗，")) == ["明天也会晴朗，"]
    assert list(buf3.add("准备去")) == []
    buf3.reset()
    assert buf3.is_empty() and list(buf3.add("好的没问题，")) == ["好的没问题，"]

    # Env switch + overrides.
    monkeypatch.setenv("OVS_TTS_LOW_LATENCY_FIRST_CLAUSE", "0")
    buf_off = LowLatencyTTSBuffer(language="zh")
    t = "从前有个小狐狸，它特别喜欢收集各种小玩意儿。"
    assert [c for ch in t for c in buf_off.add(ch)] == [t]
    monkeypatch.setenv("OVS_TTS_LOW_LATENCY_FIRST_CLAUSE", "1")
    monkeypatch.setenv("OVS_TTS_LOW_LATENCY_CJK_FIRST_MIN_CHARS", "9")
    monkeypatch.setenv("OVS_TTS_LOW_LATENCY_CJK_FIRST_TARGET_CHARS", "24")
    monkeypatch.setenv("OVS_TTS_LOW_LATENCY_CJK_FIRST_MAX_CHARS", "24")
    buf_c = LowLatencyTTSBuffer(language="zh")
    assert list(buf_c.add("从前有个小狐狸，")) == []
    assert list(buf_c.add("它很可爱，")) == ["从前有个小狐狸，它很可爱，"]


def test_low_latency_tts_buffer_keeps_short_soft_break_until_useful():
    buf = LowLatencyTTSBuffer(language="zh", min_chars=8, target_chars=12, max_chars=16)

    assert list(buf.add("你好，")) == []
    assert list(buf.add("我现在可以")) == []
    assert list(buf.add("继续处理")) == ["你好，我现在可以继续处理"]
    assert list(buf.flush()) == []


def test_low_latency_tts_buffer_does_not_flush_on_short_early_comma():
    buf = LowLatencyTTSBuffer(language="zh", min_chars=15, target_chars=24, max_chars=40)

    assert list(buf.add("从前有个小狐狸，")) == []
    assert list(buf.add("它特别")) == []
    assert list(buf.add("喜欢收集")) == []
    assert list(buf.add("各种小玩意儿。")) == ["从前有个小狐狸，它特别喜欢收集各种小玩意儿。"]


def test_low_latency_tts_buffer_flushes_remainder():
    buf = LowLatencyTTSBuffer(language="zh")

    assert list(buf.add("再给我讲个")) == []
    assert list(buf.flush()) == ["再给我讲个"]
    assert buf.is_empty()


def test_low_latency_tts_buffer_drops_punctuation_only_tail_after_length_cut():
    buf = LowLatencyTTSBuffer(language="zh", min_chars=4, target_chars=6, max_chars=6)

    assert list(buf.add("这是六个汉字")) == ["这是六个汉字"]
    assert list(buf.add("。")) == []
    assert list(buf.flush()) == []
    assert buf.is_empty()


def test_low_latency_tts_buffer_keeps_short_speakable_final_with_punctuation():
    buf = LowLatencyTTSBuffer(language="zh")

    assert list(buf.add("好。")) == ["好。"]
    assert list(buf.flush()) == []


def test_sentence_buffer_still_waits_for_pysbd_or_flush():
    buf = SentenceBuffer(language="zh")

    assert list(buf.add("从前有个小狐狸，")) == []
    assert list(buf.flush()) == ["从前有个小狐狸，"]


def test_sentence_buffer_reset_discards_buffered_text():
    buf = SentenceBuffer(language="zh")

    assert list(buf.add("未说完的半句话")) == []
    buf.reset()
    assert buf.is_empty()
    assert list(buf.flush()) == []


def test_sentence_buffer_drops_punctuation_only_flush():
    buf = SentenceBuffer(language="zh")

    assert list(buf.add("。")) == []
    assert list(buf.flush()) == []


def test_wyoming_and_v2v_buffers_pure_punct_and_max_chars_bounds():
    import sys

    clause_path = Path(__file__).resolve().parents[2] / "services" / "wyoming-adapter" / "wyoming_slv" / "clause.py"
    spec = importlib.util.spec_from_file_location("wyoming_clause_test", clause_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.modules.pop(spec.name, None)

    for cls in (LowLatencyTTSBuffer, mod.ClauseBuffer):
        # First-clause + steady-state parity
        b = cls(language="zh")
        out = [c for ch in "从前有个小狐狸，它特别喜欢，收集各种小玩意儿。" for c in b.add(ch)]
        assert out == ["从前有个小狐狸，", "它特别喜欢，收集各种小玩意儿。"] and not list(b.flush())
        assert list(b.add("。")) == [] and list(b.flush()) == []
        # Pure punctuation must not emit or consume first-clause slot
        b2 = cls(language="zh")
        assert list(b2.add("，，，，，，")) == []
        assert list(b2.add("今天天气不错，")) == ["今天天气不错，"] and not list(b2.flush())
        # Leading stray punctuation must not delay short clauses or distort first-clause split
        b_lead = cls(language="zh")
        assert list(b_lead.add("。你好，世界")) == [] and list(b_lead.flush()) == ["你好，世界"]
        b_lead2 = cls(language="zh")
        assert list(b_lead2.add("。今天天气不错，")) == ["今天天气不错，"] and not list(b_lead2.flush())
        # Single batch with distant soft/hard punct must strictly obey max_chars
        for long_txt in (
            "这是一段超过二十二个字并且中间完全没有任何标点直到最后才有逗号的文本，",
            "这是一段超过二十二个字并且中间完全没有任何标点直到最后才有句号的文本。",
        ):
            b3 = cls(language="zh")
            chunks = list(b3.add(long_txt)) + list(b3.flush())
            assert len(chunks[0]) <= 22 and "".join(chunks) == long_txt

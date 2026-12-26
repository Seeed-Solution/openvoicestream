"""Deterministic routing tests for showroom_director (B01–B05).

Table-driven coverage: >= 15 realistic showroom utterances per category,
including wake words, punctuation, traditional chars, and filler words.
"""
from __future__ import annotations

import pytest

from ovs_agent.apps.showroom_director.config import ActionConfig
from ovs_agent.apps.showroom_director.router import RouteKind, ShowroomRouter


def _make_router() -> ShowroomRouter:
    actions = {
        "dance": ActionConfig(key="dance", phrases=("跳个舞", "跳舞"), start="好，看我跳。"),
        "lift": ActionConfig(key="lift", phrases=("举起来", "抬起来"), start="好，我举起来。"),
    }
    return ShowroomRouter(
        actions=actions,
        stop_phrases=("别跳了", "不要动了"),
        wake_phrases=("你好小智",),
    )


# ── B01: 正例命令 (>= 15 句) ─────────────────────────────────────────────

B01_POSITIVE_COMMANDS = [
    ("跳个舞", "dance"),
    ("跳舞", "dance"),
    ("跳舞！", "dance"),
    ("跳个舞吧", "dance"),
    ("小智，跳个舞", "dance"),
    ("你好小智，跳个舞！", "dance"),
    ("你好小智 跳舞", "dance"),
    ("来，给我们跳个舞吧！", "dance"),
    ("请表演跳舞", "dance"),
    ("帮我跳个舞", "dance"),
    ("快跳个舞呀", "dance"),
    ("举起来", "lift"),
    ("抬起来！", "lift"),
    ("小智举起来", "lift"),
    ("你好小智，把机械臂举起来", "lift"),
    ("帮我抬起来吧", "lift"),
    ("请举起来一下", "lift"),
    ("給我們跳個舞！", "dance"),  # 繁体 + 标点
    ("小智小智，抬起来呀", "lift"),
]


@pytest.mark.parametrize("text,expected_action", B01_POSITIVE_COMMANDS)
def test_B01_positive_commands(text: str, expected_action: str) -> None:
    """B01: 命令正例（含唤醒词、标点、语气词、繁体）均命中唯一动作。"""
    router = _make_router()
    decision = router.route(text)
    assert decision.kind == RouteKind.ACTION, f"{text!r} -> {decision}"
    assert decision.action_key == expected_action


# ── B02: 否定、疑问、转述、假设、闲聊反例 (>= 15 句，实为 35+ 句) ──────────

B02_NEGATIVE_AND_NON_COMMAND_CASES = [
    # 否定类
    "不要跳舞",
    "别跳舞",
    "先别跳舞",
    "千万别举起来",
    "我没让你跳舞",
    "不是要你举起来",
    "不用跳舞",
    "现在不要抬起来",
    "不想看跳舞",
    "不准举起来",
    "小智，不要跳舞！",
    "你好小智，别抬起来",
    "暂时不要跳个舞",
    "算了，不用举起来",
    # 疑问/能力询问类
    "你会跳舞吗",
    "你会跳舞吗？",
    "小智，你会不会跳舞？",
    "机械臂会跳舞吗？",
    "它能举起来多重？",
    "举起来有多高啊？",
    "跳舞要多久？",
    "跳个舞安全吗？",
    "跳舞是怎么实现的？",
    "为什么会跳舞？",
    "为啥要抬起来？",
    "你除了跳舞还会什么？",
    "你喜欢跳舞吗？",
    "它能跳舞吗？",
    "机械臂可以举起来吗？",
    "这个举起来会不会掉？",
    # 转述/引用类
    "他说跳个舞",
    "她说举起来",
    "刚才有人说跳舞",
    "我朋友说你会跳舞",
    "说明书上写着可以跳舞",
    "牌子上写着跳个舞",
    "刚才主持人说举起来",
    "导游说你会跳个舞",
    "孩子问你会不会跳舞",
    "别人叫你抬起来",
    "有人让我说跳个舞",
    # 假设/条件/回顾/评论类
    "如果我让你跳舞会怎样",
    "要是说举起来它会动吗",
    "等会儿再跳舞吧",
    "下次再跳个舞",
    "刚才你跳舞真好看",
    "我觉得它挺会跳舞的",
    "原来你还能跳个舞啊",
    "介绍一下跳舞这个功能",
]


@pytest.mark.parametrize("text", B02_NEGATIVE_AND_NON_COMMAND_CASES)
def test_B02_negation_question_reported_never_triggers(text: str) -> None:
    """B02: 否定、疑问、转述、假设等真实展厅反例必须被拦截，不得产出 ACTION。"""
    router = _make_router()
    decision = router.route(text)
    assert decision.kind in (RouteKind.BLOCKED, RouteKind.CHAT), f"{text!r} -> {decision}"
    assert decision.kind != RouteKind.ACTION


# ── B03: 停止句 (>= 15 句，含「小智停下」「别跳了」) ───────────────────────

B03_STOP_UTTERANCES = [
    "停",
    "停下",
    "停下来！",
    "小智停下",
    "你好小智，停下！",
    "你好小智停下来",
    "小智，快停下吧",
    "别跳了",
    "别跳了！",
    "小智，别跳了呀",
    "不要动了",
    "你好小智，不要动了！",
    "快停下来",
    "赶紧停",
    "马上停止",
    "请停止演示",
    "帮我把机械臂停一下",
    "好了，不用跳了",
    "哎呀，别再动了！",
    "停下停下",
    "stop",
    "小智 stop now",
]


@pytest.mark.parametrize("text", B03_STOP_UTTERANCES)
def test_B03_stop_phrases(text: str) -> None:
    """B03: 停止句（含唤醒词、标点、语气词）全部命中 STOP。"""
    router = _make_router()
    decision = router.route(text)
    assert decision.kind == RouteKind.STOP, f"{text!r} -> {decision}"


@pytest.mark.parametrize(
    "text",
    [
        "不要停",
        "别停啊",
        "停车场在哪",
        "刚才他说停下",
        "怎么让它停下来",
        "这个动作停顿几秒",
    ],
)
def test_B03_anti_stop_and_meta_not_stop(text: str) -> None:
    """B03 补充: 反停止或转述/疑问不误判为 STOP。"""
    router = _make_router()
    decision = router.route(text)
    assert decision.kind != RouteKind.STOP, f"{text!r} -> {decision}"


# ── B04: 礼貌请求算命令 (>= 15 句) ───────────────────────────────────────

B04_POLITE_REQUESTS = [
    ("能不能跳个舞", "dance"),
    ("能不能跳个舞？", "dance"),
    ("能不能跳个舞啊", "dance"),
    ("可以跳个舞吗", "dance"),
    ("可以跳个舞吗？", "dance"),
    ("你可以跳个舞吗？", "dance"),
    ("你能不能帮我跳个舞", "dance"),
    ("能帮我跳个舞吗？", "dance"),
    ("可以给我跳个舞吗", "dance"),
    ("小智，可以跳个舞吗？", "dance"),
    ("你好小智，能不能举起来呀？", "lift"),
    ("可以举起来吗？", "lift"),
    ("能不能把机械臂举起来", "lift"),
    ("可以让机械臂抬起来吗？", "lift"),
    ("麻烦帮我举起来好吗？", "lift"),
    ("跳个舞好不好？", "dance"),
    ("举起来行吗？", "lift"),
    ("跳个舞可以吗", "dance"),
    ("请问可以表演跳舞吗？", "dance"),
    ("方便抬起来一下吗？", "lift"),
]


@pytest.mark.parametrize("text,expected_action", B04_POLITE_REQUESTS)
def test_B04_polite_requests_trigger(text: str, expected_action: str) -> None:
    """B04: 礼貌请求算命令，路由到对应动作。"""
    router = _make_router()
    decision = router.route(text)
    assert decision.kind == RouteKind.ACTION, f"{text!r} -> {decision}"
    assert decision.action_key == expected_action


# ── B05: 多动作歧义不触发 (>= 15 句) ─────────────────────────────────────

B05_AMBIGUOUS_MULTI_ACTION = [
    "跳个舞再举起来",
    "先跳舞然后举起来",
    "跳舞和举起来",
    "举起来并跳个舞",
    "小智，跳个舞顺便抬起来",
    "你好小智，跳舞然后举起来！",
    "给我跳个舞或者举起来",
    "跳个舞还是举起来",
    "帮我跳舞再抬起来吧",
    "先举起来再跳个舞",
    "能不能跳个舞再举起来？",
    "可以跳舞又抬起来吗？",
    "把机械臂举起来并且跳舞",
    "跳个舞、举起来",
    "抬起来然后跳舞吧",
    "一起跳舞和抬起来",
]


@pytest.mark.parametrize("text", B05_AMBIGUOUS_MULTI_ACTION)
def test_B05_multi_action_ambiguous_never_triggers(text: str) -> None:
    """B05: 同时命中多个动作时判为 AMBIGUOUS，不触发物理动作。"""
    router = _make_router()
    decision = router.route(text)
    assert decision.kind == RouteKind.AMBIGUOUS, f"{text!r} -> {decision}"
    assert set(decision.action_keys) == {"dance", "lift"}


def test_B01_bare_wake_word_returns_empty() -> None:
    """纯唤醒词不触发任何动作或对话。"""
    router = _make_router()
    for text in ("你好小智", "你好小智！", "小智", "   "):
        decision = router.route(text)
        assert decision.kind == RouteKind.EMPTY, f"{text!r} -> {decision}"

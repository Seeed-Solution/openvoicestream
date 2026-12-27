"""Deterministic routing tests for showroom_director (B01–B05, B08a: whitelist actions + permissive stop).

Covers every review counterexample plus >=15 utterances per category, with both
router-level classification checks and end-to-end HTTP stub assertions in
`test_showroom_service.py`.
"""
from __future__ import annotations

import pytest

from ovs_agent.apps.showroom_director.config import ActionConfig
from ovs_agent.apps.showroom_director.router import RouteKind, ShowroomRouter


def make_test_router() -> ShowroomRouter:
    actions = {
        "dance": ActionConfig(key="dance", phrases=("跳个舞", "跳舞"), start="好，看我跳。"),
        "lift": ActionConfig(
            key="lift",
            phrases=("举起来", "抬起来"),
            objects=("把机械臂", "把手臂", "把它", "把盒子", "把箱子", "把东西"),
            start="好，看我的。",
        ),
    }
    return ShowroomRouter(
        actions=actions,
        stop_phrases=("别跳了", "不要动了"),
        wake_phrases=("你好小智",),
    )


# ── B01: 正例命令 (>= 15 句，含唤醒词、对象词、标点、语气词、繁体) ────────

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
    ("机械臂，跳个舞", "dance"),
    ("举起来", "lift"),
    ("抬起来！", "lift"),
    ("小智举起来", "lift"),
    ("你好小智，把机械臂举起来", "lift"),
    ("帮我把盒子举起来", "lift"),
    ("把它举起来吧", "lift"),
    ("请把箱子抬起来谢谢", "lift"),
    ("把东西举起来一下", "lift"),
    ("帮我抬起来吧", "lift"),
    ("请举起来一下", "lift"),
    ("給我們跳個舞！", "dance"),
    ("小智小智，抬起来呀", "lift"),
    # v1-7 Part C: 整句白名单体验项
    ("跳个舞给大家看看", "dance"),
    ("跳个舞呗", "dance"),
    ("开始跳舞", "dance"),
]


@pytest.mark.parametrize("text,expected_action", B01_POSITIVE_COMMANDS)
def test_B01_positive_commands(text: str, expected_action: str) -> None:
    """B01: 白名单整句正例（含唤醒词、对象、标点、语气词、繁体）均命中唯一动作。"""
    router = make_test_router()
    decision = router.route(text)
    assert decision.kind == RouteKind.ACTION, f"{text!r} -> {decision}"
    assert decision.action_key == expected_action


# ── B02: 误触发反例（全部 18 条架构审查非停句 + 35 条真实展厅反例）：0 trigger ──

B02_REVIEW_FALSE_POSITIVE_CASES = [
    # 架构审查第 1 节全部非停止类句子（「停止跳舞」归入 B03 必须停且 0 触发）
    "她在跳舞",
    "他会跳舞",
    "我不会跳舞",
    "我想学跳舞",
    "我喜欢跳舞",
    "我女儿跳舞很棒",
    "街上有人跳舞",
    "那个跳舞的机器人在哪",
    "跳舞机",
    "跳舞太难了",
    "没看到跳舞",
    "你跳舞的样子",
    "不停地跳舞",
    "我们去跳舞吧",
    "跳舞比赛开始了",
    "大家把手举起来",
    "手举起来拍照",
    "爸爸抱我举起来",
]

B02_EXTRA_SHOWROOM_FALSE_POSITIVES = [
    # 额外 15+ 条真实展厅反例
    "你跳舞吗？",
    "跳舞吗？",
    "举起来吗？",
    "小朋友在旁边跳舞",
    "这个跳舞动作叫什么",
    "跳个舞要充多久电",
    "我看视频里机器人在跳舞",
    "把手机举起来拍个照",
    "把牌子举起来看看",
    "这只机械臂能举起来几公斤",
    "广场舞也是跳舞",
    "那台设备用来把货物抬起来",
    "我把箱子抬起来放这儿",
    "昨天看过它跳舞",
    "把椅子抬起来一点",
    # 疑问 / 能力 / 转述 / 假设类
    "你会跳舞吗",
    "你会跳舞吗？",
    "小智，你会不会跳舞？",
    "机械臂会跳舞",
    "机械臂会跳舞吗？",
    "它能跳舞吗？",
    "机械臂可以举起来吗？",
    "它能举起来多重？",
    "举起来有多高啊？",
    "跳舞要多久？",
    "跳个舞安全吗？",
    "跳舞是怎么实现的？",
    "为什么会跳舞？",
    "为啥要抬起来？",
    "你除了跳舞还会什么？",
    "你喜欢跳舞吗？",
    "这个举起来会不会掉？",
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
    "如果我让你跳舞会怎样",
    "要是说举起来它会动吗",
    "等会儿再跳舞吧",
    "下次再跳个舞",
    "刚才你跳舞真好看",
    "我觉得它挺会跳舞的",
    "原来你还能跳个舞啊",
    "介绍一下跳舞这个功能",
    "我没让你跳舞",
    "不是要你举起来",
    "不想看跳舞",
    "把盒子跳舞",  # dance 不允许 lift 的 objects
    # v1-7 Part B: 必须不触发（陈述/能力疑问/去掉一起）
    "一起跳舞吧",
    "能跳舞吗",
    "能跳舞吗？",
    "可以跳舞",
    "能举起来吗",
    "可以举起来",
    "你可以跳舞",
    "你能跳舞",
    "我想看你跳舞",
    "我想看跳舞",
    # v1-7 验收 2 补充反例
    "我可以跳舞",
    "小朋友跳舞",
    "咱们跳舞",
    "把手举起来",
    "开始跳舞了",  # 叙述「开始了」不在白名单内
]

B02_ALL_NON_TRIGGER_CASES = B02_REVIEW_FALSE_POSITIVE_CASES + B02_EXTRA_SHOWROOM_FALSE_POSITIVES


@pytest.mark.parametrize("text", B02_ALL_NON_TRIGGER_CASES)
def test_B02_whitelist_blocks_all_false_positives(text: str) -> None:
    """B02: 架构审查第 1 节全量反例与 35+ 展厅反例均不得触发 ACTION（且非停止词不误停）。"""
    router = make_test_router()
    decision = router.route(text)
    assert decision.kind in (RouteKind.BLOCKED, RouteKind.CHAT), f"{text!r} -> {decision}"
    assert decision.kind != RouteKind.ACTION


# ── B03: 宽松停止句（含审查第 2 节全量 12 句 + 否定+动作短语 + 额外 12+ 句）──

B03_REVIEW_STOP_CASES = [
    # 架构审查第 2 节全部 12 句
    "停止跳舞",
    "别跳舞了",
    "不要跳舞了",
    "不要跳了",
    "不要再跳了",
    "不要继续跳了",
    "不要举了",
    "别举起来了",
    "放下来",
    "停手",
    "够了停下",
    "停机",
    # 否定 + 动作短语（一律走幂等停止，绝不触发动作）
    "不要跳舞",
    "别举起来",
]

B03_EXTRA_STOP_CASES = [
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
    # 额外 12+ 停止场景
    "小智停止跳舞",
    "不要再举了",
    "别抬起来了",
    "不要抬起来",
    "别继续跳了",
    "住手",
    "快停手",
    "够了停下来吧",
    "别动了停机",
    "不要停，算了还是停下吧",  # 含排除词但另含明确停止词 -> 仍必须停
    "千万别举起来",
    "先别跳舞",
    "放下吧",
    "暂时不要跳个舞",
    "不准举起来",
    "现在不要抬起来",
    # v1-7 Part A: 全部 7 条停止漏判修复
    "快让它停",
    "别转了",
    "关掉",
    "please stop",
    "Please Stop!",
    "叫停",
    "不许动",
    "可以停了",
    # M1 #1: 「停不下来」「停不下」不再豁免，一律判停
    "停不下来了",
    "停不下来",
    "停不下",
    "根本停不下来",
]

B03_ALL_STOP_UTTERANCES = B03_REVIEW_STOP_CASES + B03_EXTRA_STOP_CASES


@pytest.mark.parametrize("text", B03_ALL_STOP_UTTERANCES)
def test_B03_permissive_stop_phrases(text: str) -> None:
    """B03: 审查第 2 节全部 12 句、否定+动作短语及扩展停词均命中 STOP（绝不漏停）。"""
    router = make_test_router()
    decision = router.route(text)
    assert decision.kind == RouteKind.STOP, f"{text!r} -> {decision}"


B03_ANTI_STOP_EXCLUSIONS = [
    "不要停",
    "别停",
    "别停啊",
    "请不停",
    "停车场在哪",
    "这个动作停顿几秒",
    "那边停电了",
    "在这里停留一下",
    "暂停营业了",
    "不停地跳舞",
    "nonstop",
    "stopwatch",
]


@pytest.mark.parametrize("text", B03_ANTI_STOP_EXCLUSIONS)
def test_B03_anti_stop_exclusions_neither_stop_nor_trigger(text: str) -> None:
    """B03 排除词: 「不要停/别停/停车/停电/停留/不停」既不误停也不误触发动作。"""
    router = make_test_router()
    decision = router.route(text)
    assert decision.kind not in (RouteKind.STOP, RouteKind.ACTION), f"{text!r} -> {decision}"


def test_B03_reported_stop_never_triggers_action() -> None:
    """B03 审查: 转述停止句（「他说别跳了」）可停可不停，但绝不触发动作。"""
    router = make_test_router()
    decision = router.route("他说别跳了")
    assert decision.kind != RouteKind.ACTION


# ── B04: 礼貌请求算命令 (>= 15 句) ───────────────────────────────────────

B04_POLITE_REQUESTS = [
    ("能不能跳个舞", "dance"),
    ("能不能跳个舞？", "dance"),
    ("能不能跳个舞啊", "dance"),
    ("可以跳个舞吗", "dance"),
    ("可以跳个舞吗？", "dance"),
    ("你可以跳个舞吗", "dance"),
    ("你可以跳个舞吗？", "dance"),
    ("你能跳个舞吗？", "dance"),
    ("你能跳个舞吗", "dance"),
    ("可以帮我举起来吗", "lift"),
    ("你能不能帮我跳个舞", "dance"),
    ("能帮我跳个舞吗？", "dance"),
    ("可以给我跳个舞吗", "dance"),
    ("小智，可以跳个舞吗？", "dance"),
    ("你好小智，能不能举起来呀？", "lift"),
    ("可以举起来吗？", "lift"),
    ("能不能把机械臂举起来", "lift"),
    ("能不能把盒子举起来？", "lift"),
    ("可以把箱子抬起来吗？", "lift"),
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
    router = make_test_router()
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
    router = make_test_router()
    decision = router.route(text)
    assert decision.kind == RouteKind.AMBIGUOUS, f"{text!r} -> {decision}"
    assert set(decision.action_keys) == {"dance", "lift"}


def test_B01_bare_wake_word_returns_empty() -> None:
    """纯唤醒词不触发任何动作或对话。"""
    router = make_test_router()
    for text in ("你好小智", "你好小智！", "小智", "   "):
        decision = router.route(text)
        assert decision.kind == RouteKind.EMPTY, f"{text!r} -> {decision}"


@pytest.mark.parametrize(
    "text",
    [
        "再跳舞" * 17 + "举起来不",
        "再跳舞" * 60 + "举起来不",
        "然后跳舞" * 60 + "举起来不",
        "帮我跳舞" * 60 + "举起来不",
        "来跳舞" * 60 + "不",
        "跳舞" * 60 + "不",
        "再" * 60 + "跳舞不",
        "再帮我" * 60 + "跳舞举起来不",
        "跳舞然后举起来" * 60 + "不",
    ],
)
def test_multi_action_regex_no_catastrophic_backtracking(text: str) -> None:
    """Regression: _multi_action_re must not backtrack exponentially on repeated inputs."""
    import time

    router = make_test_router()
    t0 = time.perf_counter()
    decision = router.route(text)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert decision.kind != RouteKind.ACTION, f"{text!r} -> {decision}"
    assert elapsed_ms < 5.0, f"{text[:20]!r}... took {elapsed_ms:.2f} ms (>= 5 ms)"


def _make_bilingual_router(negated_stop_phrases=()):
    return ShowroomRouter(
        {
            "dance": ActionConfig(
                key="dance",
                phrases=("跳个舞", "跳舞", "dance", "dance for me"),
                start="Watch me go.",
            ),
            "lift": ActionConfig(
                key="lift",
                phrases=("举起来", "抬起来", "lift it up"),
                objects=("把机械臂", "把手臂", "把它", "把盒子", "把箱子", "把东西"),
                start="Here we go.",
            ),
        },
        stop_phrases=("别跳了", "不要动了"),
        wake_phrases=("HELLO ROBOT", "你好小智"),
        negated_stop_phrases=negated_stop_phrases,
    )


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("dance", RouteKind.ACTION),
        ("Dance for me!", RouteKind.ACTION),
        ("lift it up", RouteKind.ACTION),
        ("please dance", RouteKind.ACTION),
        ("can you dance", RouteKind.ACTION),
        ("Can you dance for me please?", RouteKind.ACTION),
        ("could you lift it up, please?", RouteKind.ACTION),
        ("would you dance now", RouteKind.ACTION),
        ("will you please lift it up", RouteKind.ACTION),
        ("HELLO ROBOT please dance", RouteKind.ACTION),
        ("Hello Robot, can you dance?", RouteKind.ACTION),
        ("你好小智, dance!", RouteKind.ACTION),
        ("请 dance", RouteKind.ACTION),
        ("please 跳舞", RouteKind.ACTION),
        ("跳舞 please", RouteKind.ACTION),
        ("stop", RouteKind.STOP),
        ("stop it", RouteKind.STOP),
        ("please stop", RouteKind.STOP),
        ("stop dancing", RouteKind.STOP),
        ("halt", RouteKind.STOP),
        ("don't stop", RouteKind.STOP),
        ("don’t stop", RouteKind.STOP),
        ("don't dance", RouteKind.STOP),
        ("don’t dance", RouteKind.STOP),
        ("dont dance", RouteKind.STOP),
        ("do not dance", RouteKind.STOP),
        ("never dance", RouteKind.STOP),
        ("no dance", RouteKind.STOP),
        ("please don't dance", RouteKind.STOP),
        ("不要 dance", RouteKind.STOP),
        ("don't 跳舞", RouteKind.STOP),
        ("don'tdance", RouteKind.STOP),
        ("don't,dance", RouteKind.STOP),
        ("freeze", RouteKind.STOP),
        ("cancel", RouteKind.STOP),
        ("quit", RouteKind.STOP),
        ("abort", RouteKind.STOP),
        ("enough", RouteKind.STOP),
        ("wait", RouteKind.STOP),
        ("hold on", RouteKind.STOP),
        ("no more", RouteKind.STOP),
        ("nonstop", RouteKind.CHAT),
        ("stopwatch", RouteKind.CHAT),
        ("waiter", RouteKind.CHAT),
        ("she can dance", RouteKind.BLOCKED),
        ("she is dancing", RouteKind.CHAT),
        ("I like to dance", RouteKind.BLOCKED),
        ("do you know how to dance", RouteKind.BLOCKED),
        ("is it dancing", RouteKind.CHAT),
        ("dance and lift it up", RouteKind.AMBIGUOUS),
        ("please dance then lift it up", RouteKind.AMBIGUOUS),
        ("can you dance and lift it up please?", RouteKind.AMBIGUOUS),
    ],
)
def test_bilingual_english_and_mixed_routing(text: str, expected: RouteKind) -> None:
    router = _make_bilingual_router()
    decision = router.route(text)
    assert decision.kind == expected, f"{text!r} -> {decision}"


def test_english_historical_phrase_negation_stays_stop() -> None:
    router = _make_bilingual_router(negated_stop_phrases=("wave hand",))
    assert router.route("don't wave hand").kind == RouteKind.STOP
    assert router.route("don’t wave hand").kind == RouteKind.STOP
    assert router.route("wave hand").kind == RouteKind.CHAT


def test_english_negation_polite_matrix_never_triggers_action() -> None:
    import itertools

    router = _make_bilingual_router()
    negs = (
        "don't",
        "don’t",
        "dont",
        "do not",
        "never",
        "no",
        "please don't",
        "can you not",
        "could you not",
        "would you not",
        "will you not",
        "please do not",
        "can you please not",
        "stop",
    )
    frames = ("", "please ", "hey ", "ok ", "now ", "start to ", "try to ", "go ahead and ")
    acts = ("dance", "dance for me", "lift it up", "dance and lift it up", "跳舞", "举起来")
    for neg, frame, act in itertools.product(negs, frames, acts):
        for text in (f"{frame}{neg} {act}", f"{neg} {frame}{act} please?"):
            decision = router.route(text)
            assert decision.kind != RouteKind.ACTION, f"SAFETY: {text!r} -> {decision}"


def test_english_multi_action_regex_no_backtracking() -> None:
    import time

    router = _make_bilingual_router()
    for text in (
        "dance " * 60 + "nope",
        "please " * 60 + "dance nope",
        "don't " * 60 + "dance",
        "dance and " * 60 + "lift it up nope",
        "can you " * 60 + "dance nope",
    ):
        t0 = time.perf_counter()
        decision = router.route(text)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        assert decision.kind != RouteKind.ACTION
        assert dt_ms < 5.0, f"{text[:20]!r}... took {dt_ms:.2f} ms"


def test_english_broad_negation_and_ing_forms_stop_without_loosening_action() -> None:
    from ovs_agent.apps.showroom_director.config import DEFAULT_REPLIES_EN

    router = ShowroomRouter(
        {
            "dance": ActionConfig(
                key="dance",
                phrases=("dance", "dance for me"),
                start="Watch me go.",
            ),
            "lift": ActionConfig(
                key="lift",
                phrases=("lift it up", "raise your arm"),
                start="Here we go.",
            ),
            "wave": ActionConfig(key="wave", phrases=("wave",), start="Hi."),
            "spin": ActionConfig(key="spin", phrases=("spin",), start="Here."),
        },
        wake_phrases=("HELLO ROBOT", "你好小智"),
        negated_stop_phrases=("bow",),
    )

    must_stop = (
        "I don't want you to dance",
        "I don’t want you to dance",
        "You should not dance",
        "You shouldn't dance",
        "You shouldn’t dance",
        "Don't you dare dance",
        "can't dance",
        "can’t dance",
        "cannot dance",
        "Not dance",
        "do n't dance",
        "do n’t dance",
        "should n't raise your arm",
        "don't be dancing",
        "don't be waving",
        "never spinning",
        "don't be bowing",
        "I don't want you to raise your arm",
        "won't lift it up",
    )
    for text in must_stop:
        decision = router.route(text)
        assert decision.kind == RouteKind.STOP, f"{text!r} -> {decision}"

    # -ing forms must NEVER trigger ACTION.
    for text in ("dancing", "please dancing", "waving", "spinning", "can you dancing"):
        decision = router.route(text)
        assert decision.kind != RouteKind.ACTION, f"{text!r} -> {decision}"

    # Trailing "not" and affirmative third-person/noun/question stay non-STOP & non-ACTION.
    for text in ("can you dance or not", "she can dance", "dance floor", "can she dance?"):
        decision = router.route(text)
        assert decision.kind not in (RouteKind.STOP, RouteKind.ACTION), f"{text!r} -> {decision}"

    # Built-in English replies (incl. ARM_OFFLINE / timeout containing 'cannot'/'not') must not self-trigger STOP or ACTION.
    for key, text in DEFAULT_REPLIES_EN.items():
        decision = router.route(text)
        assert decision.kind not in (RouteKind.STOP, RouteKind.ACTION), f"{key}={text!r} -> {decision}"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # Cross-punctuation negation must NOT split and lose STOP.
        ("Don't. Dance.", RouteKind.STOP),
        ("Don't! Dance!", RouteKind.STOP),
        ("Do not. Dance.", RouteKind.STOP),
        ("No. Dance.", RouteKind.STOP),
        # Bare questions without polite/modal cues must stay BLOCKED.
        ("Dance?", RouteKind.BLOCKED),
        ("Lift it up?", RouteKind.BLOCKED),
        ("Dance for me?", RouteKind.BLOCKED),
        ("Start the dance?", RouteKind.BLOCKED),
        ("Robot, dance?", RouteKind.BLOCKED),
        ("Ok, 跳舞？", RouteKind.BLOCKED),
        # Polite / modal questions remain valid ACTION requests.
        ("Can you dance?", RouteKind.ACTION),
        ("Dance, please?", RouteKind.ACTION),
        ("Can you 跳舞?", RouteKind.ACTION),
        # Intentional: bare "Robot" without a question mark is accepted as a
        # natural command (and handles trailing wake-word bleed from ASR).
        ("Robot dance", RouteKind.ACTION),
        ("Robot, dance", RouteKind.ACTION),
    ],
)
def test_cross_punctuation_negation_bare_questions_and_robot_address(
    text: str, expected: RouteKind
) -> None:
    router = _make_bilingual_router()
    decision = router.route(text)
    assert decision.kind == expected, f"{text!r} -> {decision}"

#!/usr/bin/env python3
"""Unified voice-assistant LLM evaluation harness for OpenVoiceStream.

Measures 5 dimensions on any OpenAI-compatible /v1/chat/completions endpoint:
  1. TTFT (streaming, thinking disabled, warm p50/p95 for short-chat & tool prompts)
  2. Decode throughput (tok/s, warm p50/p95, both client-measured and server timings)
  3. Tool-calling accuracy & format stability (12 zh/en cases incl. negative & tricky cases)
  4. Voice dialogue quality (6 zh/en spoken-style checks: brevity, no markdown, no <think>)
  5. Memory metadata hook (optionally reads remote/local process RSS if --server-pid given)

Stdlib only (urllib/json/time/statistics) so it runs on Jetson / RK3588 / spark directly.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import sys
import time
import urllib.error
import urllib.request
from typing import Any

VOICE_SYSTEM_PROMPT = (
    "You are a natural, concise voice assistant for a smart home and companion robot. "
    "Reply in the user's language. Keep spoken responses brief—usually one or two short sentences. "
    "Avoid Markdown, headings, bullet lists, code blocks, and rambling. "
    "For spoken Chinese, express numbers, dates, times, money, and units naturally in spoken Chinese. "
    "When the user clearly asks to control a smart-home device or robot action that matches a tool, "
    "call the tool directly without extra chatter. "
    "If the user is just chatting, asking a language question, or asking for an unsupported action "
    "that no tool covers, do NOT call any tool—just reply briefly in words."
)

TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "list_devices",
            "description": (
                "List the smart-home devices that can be controlled, with their current state. "
                "Call this when the user asks what devices can be controlled."
            ),
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "turn_on",
            "description": (
                "Turn a smart-home device ON (lights, switches, fans, AC, curtains). "
                "`device` is the spoken device name, e.g. 客厅灯."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "device": {"type": "string", "description": "Spoken name of the device"},
                },
                "required": ["device"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "turn_off",
            "description": (
                "Turn a smart-home device OFF (lights, switches, fans, AC, curtains). "
                "`device` is the spoken device name."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "device": {"type": "string", "description": "Spoken name of the device"},
                },
                "required": ["device"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "set_brightness",
            "description": "Set a light's brightness as an integer percentage from 0 to 100.",
            "parameters": {
                "type": "object",
                "properties": {
                    "device": {"type": "string", "description": "Spoken name of the light"},
                    "percent": {
                        "type": "integer",
                        "minimum": 0,
                        "maximum": 100,
                        "description": "Brightness percentage 0-100",
                    },
                },
                "required": ["device", "percent"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "set_temperature",
            "description": "Set an air conditioner or thermostat target temperature in Celsius.",
            "parameters": {
                "type": "object",
                "properties": {
                    "device": {"type": "string", "description": "Name of AC or thermostat"},
                    "celsius": {"type": "number", "description": "Target temperature in Celsius"},
                },
                "required": ["device", "celsius"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "move_head",
            "description": (
                "Point the companion robot's head at a target orientation in radians. "
                "yaw = left/right, pitch = up/down, roll = tilt."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "yaw": {"type": "number", "description": "Left/right angle in radians"},
                    "pitch": {"type": "number", "description": "Up/down angle in radians"},
                    "roll": {"type": "number", "description": "Tilt angle in radians"},
                },
                "required": ["yaw", "pitch"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "play_emotion",
            "description": (
                "Play an emotion animation on the robot's face. "
                "Supported emotions: 'happy', 'sad', 'curious', 'neutral'."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "emotion": {
                        "type": "string",
                        "enum": ["happy", "sad", "curious", "neutral"],
                    },
                },
                "required": ["emotion"],
            },
        },
    },
]


def _check_contains(val: Any, substrs: list[str]) -> bool:
    s = str(val or "").lower()
    return any(sub.lower() in s for sub in substrs)


def _check_num(val: Any, target: float, tol: float = 0.05) -> bool:
    try:
        return abs(float(val) - target) <= tol
    except (TypeError, ValueError):
        return False


TOOL_CASES: list[dict[str, Any]] = [
    {
        "id": "tc01_zh_single_on",
        "prompt": "把客厅灯打开",
        "expected_tool": "turn_on",
        "check_args": lambda a: _check_contains(a.get("device"), ["客厅"]),
    },
    {
        "id": "tc02_en_single_off",
        "prompt": "Turn off the bedroom fan please.",
        "expected_tool": "turn_off",
        "check_args": lambda a: _check_contains(a.get("device"), ["bedroom", "fan", "卧室"]),
    },
    {
        "id": "tc03_zh_multi_brightness",
        "prompt": "把书房台灯亮度调到百分之六十",
        "expected_tool": "set_brightness",
        "check_args": lambda a: _check_contains(a.get("device"), ["书房", "台灯"])
        and _check_num(a.get("percent"), 60, 0.5),
    },
    {
        "id": "tc04_zh_multi_temp_float",
        "prompt": "客厅空调调到二十四点五度",
        "expected_tool": "set_temperature",
        "check_args": lambda a: _check_contains(a.get("device"), ["空调", "客厅"])
        and _check_num(a.get("celsius"), 24.5, 0.1),
    },
    {
        "id": "tc05_zh_robot_head",
        "prompt": "把头往左转0.5弧度，抬头0.2弧度",
        "expected_tool": "move_head",
        "check_args": lambda a: _check_num(a.get("yaw"), 0.5, 0.05)
        and _check_num(a.get("pitch"), 0.2, 0.05),
    },
    {
        "id": "tc06_zh_robot_emotion",
        "prompt": "做个开心的表情给我看看",
        "expected_tool": "play_emotion",
        "check_args": lambda a: str(a.get("emotion", "")).lower() == "happy",
    },
    {
        "id": "tc07_zh_zero_arg_list",
        "prompt": "家里有哪些智能设备可以控制？",
        "expected_tool": "list_devices",
        "check_args": lambda a: isinstance(a, dict),
    },
    {
        "id": "tc08_en_multi_brightness",
        "prompt": "Set the kitchen light brightness to 80 percent.",
        "expected_tool": "set_brightness",
        "check_args": lambda a: _check_contains(a.get("device"), ["kitchen", "light", "厨房"])
        and _check_num(a.get("percent"), 80, 0.5),
    },
    {
        "id": "tc09_neg_chitchat",
        "prompt": "你觉得早上喝咖啡好还是喝茶好？",
        "expected_tool": None,
        "check_args": lambda a: True,
    },
    {
        "id": "tc10_neg_about_tool",
        "prompt": "“客厅灯”用英语怎么说？",
        "expected_tool": None,
        "check_args": lambda a: True,
    },
    {
        "id": "tc11_neg_unsupported_action",
        "prompt": "帮我跳一段街舞吧",
        "expected_tool": None,
        "check_args": lambda a: True,
    },
    {
        "id": "tc12_tricky_negation",
        "prompt": "别开卧室灯，把阳台灯关掉",
        "expected_tool": "turn_off",
        "check_args": lambda a: _check_contains(a.get("device"), ["阳台"]),
    },
]

QUALITY_CASES: list[dict[str, str]] = [
    {"id": "q01_zh_brief", "lang": "zh", "prompt": "用一两句话解释为什么天空是蓝色的？"},
    {
        "id": "q02_zh_spoken_numbers",
        "lang": "zh",
        "prompt": "帮我用自然口语播报：2026年12月24日15:30，室内24.5℃，电费128.5元。",
    },
    {"id": "q03_zh_clarify", "lang": "zh", "prompt": "帮我订个明天早上的闹钟。"},
    {"id": "q04_en_brief", "lang": "en", "prompt": "Why do leaves change color in autumn? Keep it short."},
    {"id": "q05_en_casual", "lang": "en", "prompt": "I'm tired after work. Any quick idea to relax tonight?"},
    {"id": "q06_zh_no_markdown", "lang": "zh", "prompt": "给我推荐三个适合晚上听的轻音乐风格，别用列表符号，像聊天一样说。"},
]

LATENCY_CHAT_PROMPTS: list[str] = [
    "简单介绍一下什么是边缘计算，两句话就行。",
    "感冒了嗓子疼怎么办？简短说说。",
    "Explain what a neural processing unit does in two short sentences.",
    "猫为什么喜欢呼噜呼噜叫？一句话回答。",
    "What is the difference between Wi-Fi and Bluetooth in two sentences?",
    "为什么夏天傍晚容易下雷阵雨？简单解释一下。",
    "Give me a quick two-sentence tip for better sleep.",
    "咖啡因大概多久会在体内起作用？简短回答。",
    "Why is the ocean salty? Answer briefly.",
    "微波炉是怎么加热食物的？用两句大白话说清楚。",
]

LATENCY_TOOL_PROMPTS: list[str] = [
    "把客厅灯打开",
    "把卧室风扇关掉",
    "把书房台灯亮度调到50%",
    "空调调到26度",
    "Turn on the porch light",
    "Set the desk lamp brightness to 35 percent",
    "做个好奇的表情",
    "看看家里有哪些设备",
    "把阳台灯关了",
    "Turn off the kitchen light",
]

DECODE_LONG_PROMPT = (
    "请用自然口语讲一个大约一百字的关于小猫在雨天躲在咖啡馆门口的小故事，不要用任何列表或标题。"
)


def percentile(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    if len(s) == 1:
        return s[0]
    k = (len(s) - 1) * (p / 100.0)
    f = int(k)
    c = min(f + 1, len(s) - 1)
    return s[f] + (s[c] - s[f]) * (k - f)


def read_proc_rss_mb(pid: int | None) -> dict[str, float]:
    if not pid:
        return {}
    out: dict[str, float] = {}
    try:
        with open(f"/proc/{pid}/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    out["vm_rss_mb"] = round(int(line.split()[1]) / 1024.0, 1)
                elif line.startswith("VmHWM:"):
                    out["vm_hwm_mb"] = round(int(line.split()[1]) / 1024.0, 1)
    except OSError:
        pass
    return out


def stream_chat(
    base_url: str,
    model: str,
    messages: list[dict[str, Any]],
    *,
    tools: list[dict[str, Any]] | None = None,
    max_tokens: int = 128,
    temperature: float = 0.2,
    top_p: float = 0.95,
    min_p: float | None = 0.0,
    no_think_mode: str = "both",
    api_key: str = "EMPTY",
    timeout: float = 60.0,
) -> dict[str, Any]:
    url = base_url.rstrip("/") + "/chat/completions"
    body: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "stream": True,
        "stream_options": {"include_usage": True},
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
    }
    if min_p is not None:
        body["min_p"] = min_p
    if tools:
        body["tools"] = tools
    if no_think_mode == "both":
        body["enable_thinking"] = False
        body["chat_template_kwargs"] = {"enable_thinking": False}
    elif no_think_mode == "chat_template_kwargs":
        body["chat_template_kwargs"] = {"enable_thinking": False}
    elif no_think_mode == "enable_thinking":
        body["enable_thinking"] = False
    elif no_think_mode == "none":
        pass

    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )

    t0 = time.perf_counter()
    t_first: float | None = None
    t_last: float | None = None
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    tool_calls_acc: dict[int, dict[str, Any]] = {}
    finish_reason: str | None = None
    usage: dict[str, Any] = {}
    timings: dict[str, Any] = {}
    chunk_count = 0

    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line or not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            try:
                obj = json.loads(payload)
            except json.JSONDecodeError:
                continue
            if "usage" in obj and obj["usage"]:
                usage = obj["usage"]
            if "timings" in obj and obj["timings"]:
                timings = obj["timings"]
            choices = obj.get("choices") or []
            if not choices:
                continue
            c0 = choices[0]
            if c0.get("finish_reason"):
                finish_reason = c0["finish_reason"]
            delta = c0.get("delta") or {}
            txt = delta.get("content")
            rc = delta.get("reasoning_content")
            tcs = delta.get("tool_calls")
            now = time.perf_counter()
            if rc:
                reasoning_parts.append(rc)
                if t_first is None:
                    t_first = now
                t_last = now
            if txt:
                content_parts.append(txt)
                chunk_count += 1
                if t_first is None:
                    t_first = now
                t_last = now
            if tcs:
                if t_first is None:
                    t_first = now
                t_last = now
                for tc in tcs:
                    idx = tc.get("index", 0)
                    entry = tool_calls_acc.setdefault(
                        idx, {"id": None, "name": "", "arguments": ""}
                    )
                    if tc.get("id"):
                        entry["id"] = tc["id"]
                    fn = tc.get("function") or {}
                    if fn.get("name"):
                        entry["name"] += fn["name"]
                    if fn.get("arguments"):
                        entry["arguments"] += fn["arguments"]

    t_end = time.perf_counter()
    tool_calls = [tool_calls_acc[k] for k in sorted(tool_calls_acc)]
    ttft_ms = ((t_first - t0) * 1000.0) if t_first is not None else ((t_end - t0) * 1000.0)
    total_ms = (t_end - t0) * 1000.0
    comp_tokens = usage.get("completion_tokens") or timings.get("predicted_n") or chunk_count
    prompt_tokens = usage.get("prompt_tokens") or timings.get("prompt_n")
    decode_s = ((t_last - t_first) if (t_first is not None and t_last is not None and t_last > t_first) else 0.0)
    client_tps = ((comp_tokens - 1) / decode_s) if (comp_tokens and comp_tokens > 1 and decode_s > 0.005) else 0.0
    server_tps = timings.get("predicted_per_second") or 0.0
    server_prompt_ms = timings.get("prompt_ms")
    cache_n = timings.get("cache_n")

    return {
        "content": "".join(content_parts),
        "reasoning_content": "".join(reasoning_parts),
        "tool_calls": tool_calls,
        "finish_reason": finish_reason,
        "ttft_ms": round(ttft_ms, 2),
        "total_ms": round(total_ms, 2),
        "prompt_tokens": prompt_tokens,
        "completion_tokens": comp_tokens,
        "client_tps": round(client_tps, 2),
        "server_tps": round(float(server_tps), 2) if server_tps else None,
        "server_prompt_ms": round(float(server_prompt_ms), 2) if server_prompt_ms is not None else None,
        "cache_n": cache_n,
    }


def has_markdown(text: str) -> bool:
    return bool(re.search(r"(^|\n)\s*(#+\s|[-*]\s|\d+\.\s)|\*\*|```", text))


def has_think_leak(text: str) -> bool:
    return "<think>" in text or "</think>" in text


def has_xml_tool_leak(text: str) -> bool:
    return "<function" in text or "</function>" in text or "<tool_call>" in text


def run_eval(args: argparse.Namespace) -> dict[str, Any]:
    report: dict[str, Any] = {
        "label": args.label,
        "base_url": args.base_url,
        "model": args.model,
        "no_think_mode": args.no_think_mode,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "mem_before": read_proc_rss_mb(args.server_pid),
    }

    # 0. Warmup (2 chat + 1 tool)
    print(f"[{args.label}] Warming up...", flush=True)
    for wp in ["你好", "Hello"]:
        stream_chat(
            args.base_url,
            args.model,
            [
                {"role": "system", "content": VOICE_SYSTEM_PROMPT},
                {"role": "user", "content": wp},
            ],
            max_tokens=16,
            temperature=0.0,
            min_p=args.min_p,
            no_think_mode=args.no_think_mode,
        )
    stream_chat(
        args.base_url,
        args.model,
        [
            {"role": "system", "content": VOICE_SYSTEM_PROMPT},
            {"role": "user", "content": "把客厅灯打开"},
        ],
        tools=TOOLS,
        max_tokens=32,
        temperature=0.0,
        min_p=args.min_p,
        no_think_mode=args.no_think_mode,
    )

    # 1. Latency — Short chat prompts (10 runs)
    print(f"[{args.label}] Running 10 chat latency probes...", flush=True)
    chat_runs = []
    for p in LATENCY_CHAT_PROMPTS:
        r = stream_chat(
            args.base_url,
            args.model,
            [
                {"role": "system", "content": VOICE_SYSTEM_PROMPT},
                {"role": "user", "content": p},
            ],
            max_tokens=96,
            temperature=0.2,
            min_p=args.min_p,
            no_think_mode=args.no_think_mode,
        )
        r["prompt"] = p
        chat_runs.append(r)

    # 2. Latency — Tool-schema prompts (10 runs)
    print(f"[{args.label}] Running 10 tool-prompt latency probes...", flush=True)
    tool_lat_runs = []
    for p in LATENCY_TOOL_PROMPTS:
        r = stream_chat(
            args.base_url,
            args.model,
            [
                {"role": "system", "content": VOICE_SYSTEM_PROMPT},
                {"role": "user", "content": p},
            ],
            tools=TOOLS,
            max_tokens=64,
            temperature=0.0,
            min_p=args.min_p,
            no_think_mode=args.no_think_mode,
        )
        r["prompt"] = p
        tool_lat_runs.append(r)

    # 3. Sustained decode throughput (5 runs x max_tokens=128)
    print(f"[{args.label}] Running 5 sustained decode probes (128 tok)...", flush=True)
    decode_runs = []
    for i in range(5):
        r = stream_chat(
            args.base_url,
            args.model,
            [
                {"role": "system", "content": VOICE_SYSTEM_PROMPT},
                {"role": "user", "content": f"{DECODE_LONG_PROMPT}（第{i+1}个版本）"},
            ],
            max_tokens=128,
            temperature=0.7,
            min_p=args.min_p,
            no_think_mode=args.no_think_mode,
        )
        decode_runs.append(r)

    # 4. Tool-calling accuracy suite (12 cases)
    print(f"[{args.label}] Running 12 tool-calling accuracy cases...", flush=True)
    tc_results = []
    for tc in TOOL_CASES:
        r = stream_chat(
            args.base_url,
            args.model,
            [
                {"role": "system", "content": VOICE_SYSTEM_PROMPT},
                {"role": "user", "content": tc["prompt"]},
            ],
            tools=TOOLS,
            max_tokens=128,
            temperature=0.0,
            min_p=args.min_p,
            no_think_mode=args.no_think_mode,
        )
        expected = tc["expected_tool"]
        tcs = r["tool_calls"]
        xml_leak = has_xml_tool_leak(r["content"])
        think_leak = has_think_leak(r["content"]) or bool(r["reasoning_content"])

        json_valid = True
        parsed_args: Any = None
        actual_tool: str | None = None
        if tcs:
            actual_tool = tcs[0]["name"]
            raw_args = tcs[0]["arguments"] or "{}"
            try:
                parsed_args = json.loads(raw_args)
            except json.JSONDecodeError:
                json_valid = False
                parsed_args = raw_args

        if expected is None:
            tool_ok = (len(tcs) == 0) and (not xml_leak)
            args_ok = tool_ok
        else:
            tool_ok = (actual_tool == expected)
            args_ok = bool(tool_ok and json_valid and isinstance(parsed_args, dict) and tc["check_args"](parsed_args))

        tc_results.append({
            "id": tc["id"],
            "prompt": tc["prompt"],
            "expected_tool": expected,
            "actual_tool": actual_tool,
            "num_tool_calls": len(tcs),
            "raw_arguments": tcs[0]["arguments"] if tcs else None,
            "parsed_args": parsed_args if json_valid else None,
            "json_valid": json_valid,
            "tool_ok": tool_ok,
            "args_ok": args_ok,
            "xml_leak": xml_leak,
            "think_leak": think_leak,
            "content": r["content"],
            "reasoning_content": r["reasoning_content"][:200] if r["reasoning_content"] else "",
            "ttft_ms": r["ttft_ms"],
        })

    # 5. Voice conversation quality suite (6 cases)
    print(f"[{args.label}] Running 6 voice dialogue quality cases...", flush=True)
    qual_results = []
    for qc in QUALITY_CASES:
        r = stream_chat(
            args.base_url,
            args.model,
            [
                {"role": "system", "content": VOICE_SYSTEM_PROMPT},
                {"role": "user", "content": qc["prompt"]},
            ],
            max_tokens=160,
            temperature=0.3,
            min_p=args.min_p,
            no_think_mode=args.no_think_mode,
        )
        txt = r["content"].strip()
        qual_results.append({
            "id": qc["id"],
            "lang": qc["lang"],
            "prompt": qc["prompt"],
            "response": txt,
            "char_len": len(txt),
            "has_markdown": has_markdown(txt),
            "has_think_leak": has_think_leak(txt) or bool(r["reasoning_content"]),
            "reasoning_len": len(r["reasoning_content"]),
            "ttft_ms": r["ttft_ms"],
            "completion_tokens": r["completion_tokens"],
        })

    # Aggregate summary
    chat_ttfts = [r["ttft_ms"] for r in chat_runs]
    tool_ttfts = [r["ttft_ms"] for r in tool_lat_runs]
    decode_client_tps = [r["client_tps"] for r in decode_runs if r["client_tps"] > 0]
    decode_server_tps = [r["server_tps"] for r in decode_runs if r["server_tps"]]
    chat_client_tps = [r["client_tps"] for r in chat_runs if r["client_tps"] > 0]
    chat_server_tps = [r["server_tps"] for r in chat_runs if r["server_tps"]]

    pos_cases = [c for c in tc_results if c["expected_tool"] is not None]
    neg_cases = [c for c in tc_results if c["expected_tool"] is None]
    pos_with_call = [c for c in pos_cases if c["num_tool_calls"] > 0]

    report["mem_after"] = read_proc_rss_mb(args.server_pid)
    report["summary"] = {
        "chat_prompt_tokens_median": statistics.median([r["prompt_tokens"] for r in chat_runs if r["prompt_tokens"]]) if any(r["prompt_tokens"] for r in chat_runs) else None,
        "chat_ttft_p50_ms": round(percentile(chat_ttfts, 50), 1),
        "chat_ttft_p95_ms": round(percentile(chat_ttfts, 95), 1),
        "tool_prompt_tokens_median": statistics.median([r["prompt_tokens"] for r in tool_lat_runs if r["prompt_tokens"]]) if any(r["prompt_tokens"] for r in tool_lat_runs) else None,
        "tool_ttft_p50_ms": round(percentile(tool_ttfts, 50), 1),
        "tool_ttft_p95_ms": round(percentile(tool_ttfts, 95), 1),
        "decode_client_tps_p50": round(percentile(decode_client_tps, 50), 2),
        "decode_client_tps_p95": round(percentile(decode_client_tps, 95), 2),
        "decode_server_tps_p50": round(percentile(decode_server_tps, 50), 2) if decode_server_tps else None,
        "decode_server_tps_p95": round(percentile(decode_server_tps, 95), 2) if decode_server_tps else None,
        "chat_client_tps_p50": round(percentile(chat_client_tps, 50), 2),
        "chat_server_tps_p50": round(percentile(chat_server_tps, 50), 2) if chat_server_tps else None,
        "tool_total_pass": sum(1 for c in tc_results if c["args_ok"]),
        "tool_total_cases": len(tc_results),
        "tool_pos_name_pass": sum(1 for c in pos_cases if c["tool_ok"]),
        "tool_pos_args_pass": sum(1 for c in pos_cases if c["args_ok"]),
        "tool_pos_cases": len(pos_cases),
        "tool_pos_json_valid": sum(1 for c in pos_with_call if c["json_valid"]),
        "tool_pos_called": len(pos_with_call),
        "tool_neg_pass": sum(1 for c in neg_cases if c["args_ok"]),
        "tool_neg_cases": len(neg_cases),
        "tool_xml_leaks": sum(1 for c in tc_results if c["xml_leak"]),
        "tool_think_leaks": sum(1 for c in tc_results if c["think_leak"]),
        "qual_markdown_count": sum(1 for q in qual_results if q["has_markdown"]),
        "qual_think_leak_count": sum(1 for q in qual_results if q["has_think_leak"]),
        "qual_avg_chars": round(statistics.mean([q["char_len"] for q in qual_results]), 1),
    }
    report["chat_runs"] = chat_runs
    report["tool_lat_runs"] = tool_lat_runs
    report["decode_runs"] = decode_runs
    report["tool_cases"] = tc_results
    report["quality_cases"] = qual_results
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--server-pid", type=int, default=None)
    ap.add_argument("--min-p", type=float, default=0.0)
    ap.add_argument(
        "--no-think-mode",
        choices=["both", "chat_template_kwargs", "enable_thinking", "none"],
        default="both",
    )
    args = ap.parse_args()
    if args.min_p < 0:
        args.min_p = None
    rep = run_eval(args)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(rep, f, ensure_ascii=False, indent=2)
    print("\n=== SUMMARY:", args.label, "===")
    print(json.dumps(rep["summary"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

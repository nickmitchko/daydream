"""Model-agnostic feature extraction & effort-action definitions for Daydream."""

from __future__ import annotations

import hashlib
import math
import re
from typing import Any

ACTION_NAMES: tuple[str, ...] = ("nothink", "low", "medium", "xhigh")
ACTION_TO_ID: dict[str, int] = {name: i for i, name in enumerate(ACTION_NAMES)}
NUM_ACTIONS: int = len(ACTION_NAMES)

EFFORT_TO_TEMPLATE_KWARGS: dict[str, dict[str, Any]] = {
    "nothink": {"enable_thinking": False},
    "low": {"enable_thinking": True, "reasoning_effort": "low"},
    "medium": {"enable_thinking": True, "reasoning_effort": "medium"},
    "xhigh": {"enable_thinking": True, "reasoning_effort": "xhigh"},
}

TOOL_FAMILIES: tuple[str, ...] = ("None", "Read", "Edit", "Bash", "Write", "Other")
TOOL_TO_ID: dict[str, int] = {name: i for i, name in enumerate(TOOL_FAMILIES)}
NUM_TOOL_FAMILIES: int = len(TOOL_FAMILIES)

_RE_CODE_FENCE = re.compile(r"```")
_RE_FILE_PATH = re.compile(
    r"(?:^|[\s'\"`(])(?:/[\w.\-]+)+/[\w.\-]+|\b[\w\-]+\.(?:py|ts|tsx|js|jsx|rs|go|cpp|c|h|yaml|yml|json|md|sh|sql|toml|scad)\b"
)
_RE_ERROR = re.compile(
    r"\b(?:error|traceback|exception|failed|failure|assert|panic|segfault|undefined|not found|exit code [1-9]|errno|warning)\b",
    re.IGNORECASE,
)
_RE_HARD_REASON = re.compile(
    r"\b(?:prove|proof|theorem|algorithm|optimize|architecture|refactor|design|implement|debug|diagnose|root cause|compare|trade[- ]?off|why does|step[- ]by[- ]step|math|integral|equation|complex|security|vulnerability|race condition|deadlock|memory leak)\b",
    re.IGNORECASE,
)
_RE_SIMPLE_CMD = re.compile(
    r"^\s*(?:read|open|show|cat|ls|list|check|run|grep|find|search|view|inspect|print|edit|fix typo|rename)\b",
    re.IGNORECASE,
)
_RE_TOOL_CALL_MARKER = re.compile(r"\[tool call:\s*([A-Za-z0-9_.\-]+)\]")
_RE_QUESTION_MARK = re.compile(r"\?")
_RE_NUMBERS = re.compile(r"\b\d+(?:\.\d+)?\b")
_RE_WORD_SPLIT = re.compile(r"[A-Za-z_][A-Za-z0-9_.\-/]{1,40}|\d+|[^\s\w]")

NUM_STRUCTURAL_FEATURES = 24


def canonical_tool_family(tool_name: str | None) -> str:
    if not tool_name:
        return "None"
    t = str(tool_name).strip()
    if t in TOOL_TO_ID:
        return t
    tl = t.lower()
    if tl in ("read", "glob", "grep", "ls", "view", "read_file"):
        return "Read"
    if tl in ("edit", "multiedit", "patch", "apply_patch", "notebookedit"):
        return "Edit"
    if tl in ("bash", "shell", "exec", "run", "terminal", "command"):
        return "Bash"
    if tl in ("write", "create", "write_file"):
        return "Write"
    return "Other"


def flatten_content(content: Any) -> tuple[str, bool]:
    """Flatten OpenAI message content (str or multimodal list) into (text, has_image)."""
    if content is None:
        return "", False
    if isinstance(content, str):
        return content, False
    if isinstance(content, list):
        parts: list[str] = []
        has_img = False
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                if item.get("type", "") in ("image_url", "image", "input_image"):
                    has_img = True
                txt = item.get("text")
                if isinstance(txt, str):
                    parts.append(txt)
        return "\n".join(parts), has_img
    return str(content), False


def _is_tool_result_msg(msg: dict[str, Any], text: str) -> bool:
    role = msg.get("role", "")
    if role == "tool":
        return True
    return role == "user" and text.lstrip().startswith("[tool result]")


def _extract_prev_tool_call(msg: dict[str, Any], text: str) -> str | None:
    tcs = msg.get("tool_calls")
    if isinstance(tcs, list) and tcs:
        fn = tcs[-1].get("function") or {}
        if fn.get("name"):
            return str(fn["name"])
    m = _RE_TOOL_CALL_MARKER.search(text)
    return m.group(1) if m else None


def _log1p_norm(val: float, scale: float) -> float:
    return math.log1p(max(0.0, float(val))) / math.log1p(scale)


def extract_structural_features(
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
) -> list[float]:
    """Return a fixed-length 24-dim float vector describing turn structure & context."""
    n_msgs = len(messages)
    total_chars = 0
    n_tool_calls_hist = 0
    n_tool_results_hist = 0
    n_asst_msgs = 0
    has_image = False
    has_system = False
    last_tool_name: str | None = None
    consecutive_tool_turns = 0

    flattened: list[tuple[str, str, bool]] = []
    for m in messages:
        role = str(m.get("role", ""))
        txt, img = flatten_content(m.get("content"))
        has_image = has_image or img
        total_chars += len(txt)
        if role == "system":
            has_system = True
        elif role == "assistant":
            n_asst_msgs += 1
        is_tr = _is_tool_result_msg(m, txt)
        if is_tr:
            n_tool_results_hist += 1
        tc_name = _extract_prev_tool_call(m, txt) if role == "assistant" else None
        if tc_name:
            n_tool_calls_hist += 1
            last_tool_name = tc_name
        flattened.append((role, txt, is_tr))

    for role, txt, is_tr in reversed(flattened):
        if role == "system":
            continue
        if is_tr or (role == "assistant" and _RE_TOOL_CALL_MARKER.search(txt)):
            consecutive_tool_turns += 1
        else:
            break

    last_role, last_text, last_is_tr = flattened[-1] if flattened else ("", "", False)
    prev_text = flattened[-2][1] if len(flattened) >= 2 else ""

    last_human_text = ""
    for role, txt, is_tr in reversed(flattened):
        if role == "user" and not is_tr:
            last_human_text = txt
            break

    last_tail = last_text[-4000:]
    human_tail = last_human_text[-2000:]

    has_tools_schema = 1.0 if (tools and len(tools) > 0) else 0.0
    n_tools_schema = len(tools) if tools else 0

    last_err = 1.0 if _RE_ERROR.search(last_tail) else 0.0
    last_empty_or_short = 1.0 if len(last_text.strip()) < 160 else 0.0
    last_code_fence = min(3.0, len(_RE_CODE_FENCE.findall(last_tail)) / 2.0) / 3.0
    last_file_paths = min(5.0, float(len(_RE_FILE_PATH.findall(last_tail)))) / 5.0
    human_hard_hits = min(4.0, float(len(_RE_HARD_REASON.findall(human_tail)))) / 4.0
    human_simple_cmd = 1.0 if _RE_SIMPLE_CMD.search(human_tail) else 0.0
    human_qmarks = min(3.0, float(len(_RE_QUESTION_MARK.findall(human_tail)))) / 3.0
    human_numbers = min(8.0, float(len(_RE_NUMBERS.findall(human_tail)))) / 8.0

    last_fam = canonical_tool_family(last_tool_name)
    prev_was_read = 1.0 if last_fam == "Read" else 0.0
    prev_was_edit = 1.0 if last_fam == "Edit" else 0.0
    prev_was_bash = 1.0 if last_fam == "Bash" else 0.0
    prev_was_write = 1.0 if last_fam == "Write" else 0.0

    feats = [
        _log1p_norm(n_msgs, 100.0),
        _log1p_norm(total_chars, 100000.0),
        _log1p_norm(len(last_text), 10000.0),
        _log1p_norm(len(last_human_text), 4000.0),
        _log1p_norm(len(prev_text), 4000.0),
        1.0 if last_is_tr else 0.0,
        _log1p_norm(n_tool_calls_hist, 50.0),
        _log1p_norm(n_tool_results_hist, 50.0),
        _log1p_norm(consecutive_tool_turns, 20.0),
        n_tool_calls_hist / max(1.0, float(n_asst_msgs)),
        has_tools_schema,
        _log1p_norm(n_tools_schema, 32.0),
        1.0 if has_image else 0.0,
        1.0 if has_system else 0.0,
        last_err,
        last_empty_or_short,
        last_code_fence,
        last_file_paths,
        human_hard_hits,
        human_simple_cmd,
        human_qmarks,
        human_numbers,
        prev_was_read + 0.5 * prev_was_bash,
        prev_was_edit + prev_was_write,
    ]
    assert len(feats) == NUM_STRUCTURAL_FEATURES
    return feats


def render_tail_text(
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
    max_chars: int = 2400,
) -> str:
    """Compact deterministic summary of the active conversation tail for fast neural encoding."""
    parts: list[str] = []
    if tools:
        names = []
        for t in tools[:16]:
            fn = t.get("function") if isinstance(t, dict) else None
            if isinstance(fn, dict) and fn.get("name"):
                names.append(str(fn["name"]))
            elif isinstance(t, dict) and t.get("name"):
                names.append(str(t["name"]))
        if names:
            parts.append("TOOLS: " + ",".join(names))

    last_human_idx = -1
    last_human_txt = ""
    for i in range(len(messages) - 1, -1, -1):
        m = messages[i]
        if m.get("role") == "user":
            txt, _ = flatten_content(m.get("content"))
            if not _is_tool_result_msg(m, txt):
                last_human_idx = i
                last_human_txt = txt
                break

    tail_start = max(0, len(messages) - 3)
    if 0 <= last_human_idx < tail_start:
        parts.append("GOAL: " + last_human_txt[:600])

    per_msg_budget = max(
        250, (max_chars - sum(len(p) for p in parts)) // max(1, len(messages) - tail_start)
    )
    for m in messages[tail_start:]:
        role = str(m.get("role", "user")).upper()
        txt, has_img = flatten_content(m.get("content"))
        tc = _extract_prev_tool_call(m, txt)
        prefix = role
        if tc:
            prefix += f"[TC:{tc}]"
        if has_img:
            prefix += "[IMG]"
        if len(txt) > per_msg_budget:
            h = per_msg_budget // 2
            t = per_msg_budget - h
            txt = txt[:h] + " ... " + txt[-t:]
        parts.append(f"{prefix}: {txt}")

    return "\n".join(parts)[:max_chars]


def hash_tokenize(text: str, vocab_buckets: int = 16384, max_len: int = 256) -> list[int]:
    """Deterministic subword hash tokenizer (~0.1ms/req, zero external tokenizer dependency)."""
    raw_tokens = _RE_WORD_SPLIT.findall(text.lower())
    if not raw_tokens:
        return [0]
    mod = vocab_buckets - 1
    if len(raw_tokens) > max_len:
        head_keep = max_len // 4
        tail_keep = max_len - head_keep
        raw_tokens = raw_tokens[:head_keep] + raw_tokens[-tail_keep:]

    ids: list[int] = []
    for tok in raw_tokens:
        h = int.from_bytes(hashlib.blake2b(tok.encode("utf-8"), digest_size=4).digest(), "little")
        ids.append(1 + (h % mod))
    return ids[:max_len]


def extract_features(
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
    vocab_buckets: int = 16384,
    max_len: int = 256,
) -> tuple[list[int], list[float], str]:
    tail = render_tail_text(messages, tools=tools)
    tok_ids = hash_tokenize(tail, vocab_buckets=vocab_buckets, max_len=max_len)
    struct = extract_structural_features(messages, tools=tools)
    return tok_ids, struct, tail

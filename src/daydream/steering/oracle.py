"""Counterfactual oracle client, scorers, and Pareto effort selector."""

from __future__ import annotations

import concurrent.futures
import json
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from .features import ACTION_NAMES, EFFORT_TO_TEMPLATE_KWARGS, canonical_tool_family

STANDARD_AGENT_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "Read",
            "description": "Read a file from the local filesystem.",
            "parameters": {
                "type": "object",
                "properties": {
                    "file_path": {"type": "string"},
                    "offset": {"type": "integer"},
                    "limit": {"type": "integer"},
                },
                "required": ["file_path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "Edit",
            "description": "Replace an exact string in an existing file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "file_path": {"type": "string"},
                    "old_string": {"type": "string"},
                    "new_string": {"type": "string"},
                    "replace_all": {"type": "boolean"},
                },
                "required": ["file_path", "old_string", "new_string"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "Write",
            "description": "Write or overwrite a file on disk.",
            "parameters": {
                "type": "object",
                "properties": {
                    "file_path": {"type": "string"},
                    "content": {"type": "string"},
                },
                "required": ["file_path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "Bash",
            "description": "Execute a shell command.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string"},
                    "description": {"type": "string"},
                },
                "required": ["command"],
            },
        },
    },
]

_RE_LAST_NUM = re.compile(r"-?\d+(?:,\d{3})*(?:\.\d+)?")
_RE_FINAL_TAG = re.compile(r"(?:FINAL|ANSWER)\s*[:=]\s*([^\n]+)", re.IGNORECASE)
_RE_TEXT_TOOL_CALL = re.compile(r"\[tool call:\s*([A-Za-z0-9_.\-]+)\]\s*(\{.*)", re.DOTALL)


def _norm_str(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower()).strip(".,;:*`'\" ")


def _extract_final_answer(text: str) -> str:
    m = _RE_FINAL_TAG.search(text)
    if m:
        return _norm_str(m.group(1))
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    return _norm_str(lines[-1]) if lines else ""


def score_tool_response(
    resp: dict[str, Any],
    expected_has_tool: bool,
    expected_tool_name: str | None,
    expected_tool_args: dict[str, Any] | None = None,
) -> tuple[float, dict[str, Any]]:
    tool_calls = resp.get("tool_calls") or []
    content = (resp.get("content") or "").strip()
    has_tc = len(tool_calls) > 0
    if not expected_has_tool:
        if not has_tc and len(content) >= 8:
            return 1.0, {"matched": True, "pred_has_tool": False}
        if not has_tc:
            return 0.5, {"matched": False, "reason": "empty_content", "pred_has_tool": False}
        return 0.0, {"matched": False, "reason": "false_positive_tool_call", "pred_has_tool": True}

    if not has_tc:
        return 0.0, {"matched": False, "reason": "missed_tool_call", "pred_has_tool": False}

    fn = tool_calls[0].get("function") or {}
    pred_name = str(fn.get("name") or "")
    raw_args = fn.get("arguments") or "{}"
    try:
        parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
        valid_json = isinstance(parsed_args, dict)
    except Exception:
        parsed_args = {}
        valid_json = False

    if not valid_json:
        return 0.0, {"matched": False, "reason": "invalid_json_args", "pred_tool": pred_name}

    exp_fam = canonical_tool_family(expected_tool_name)
    pred_fam = canonical_tool_family(pred_name)
    if pred_name == expected_tool_name:
        score = 0.85
        if isinstance(expected_tool_args, dict):
            if "file_path" in expected_tool_args and "file_path" in parsed_args:
                if Path(str(expected_tool_args["file_path"])).name == Path(str(parsed_args["file_path"])).name:
                    score = 1.0
            elif "command" in expected_tool_args and "command" in parsed_args:
                exp_tok0 = str(expected_tool_args["command"]).strip().split()[:1]
                pred_tok0 = str(parsed_args["command"]).strip().split()[:1]
                score = 1.0 if (exp_tok0 and exp_tok0 == pred_tok0) else 0.90
            else:
                score = 1.0
        else:
            score = 1.0
        return score, {"matched": True, "pred_tool": pred_name, "valid_json": True}
    if pred_fam == exp_fam:
        return 0.75, {"matched": True, "pred_tool": pred_name, "family_match": True}
    return 0.5, {"matched": False, "pred_tool": pred_name, "expected_tool": expected_tool_name}


def score_verifiable_answer(
    resp: dict[str, Any],
    expected_answer: str,
    match_mode: str = "exact_or_num",
) -> tuple[float, dict[str, Any]]:
    content = (resp.get("content") or "").strip()
    if not content:
        return 0.0, {"matched": False, "reason": "empty"}
    exp_norm = _norm_str(expected_answer)
    pred_final = _extract_final_answer(content)

    if exp_norm == pred_final or re.search(rf"(?<!\w){re.escape(exp_norm)}(?!\w)", pred_final):
        return 1.0, {"matched": True, "pred_final": pred_final}

    if match_mode == "exact_or_num":
        exp_nums = _RE_LAST_NUM.findall(exp_norm)
        pred_nums = _RE_LAST_NUM.findall(content)
        if exp_nums and pred_nums and exp_nums[-1].replace(",", "") == pred_nums[-1].replace(",", ""):
            return 1.0, {"matched": True, "pred_num": pred_nums[-1]}
    return 0.0, {"matched": False, "pred_final": pred_final[:120], "expected": exp_norm}


def select_pareto_effort(
    arm_results: dict[str, dict[str, Any]],
    quality_tolerance: float = 0.05,
) -> tuple[str, bool]:
    """Select the lowest completion-token-cost arm achieving near-best verified quality."""
    valid_arms = [a for a in ACTION_NAMES if a in arm_results and not arm_results[a].get("error")]
    if not valid_arms:
        return "medium", True

    has_toks = all(
        "completion_tokens" in arm_results[a] and int(arm_results[a]["completion_tokens"]) > 0
        for a in valid_arms
    )

    def _cost(a: str) -> float:
        if has_toks:
            return float(arm_results[a]["completion_tokens"]) + 8.0 * ACTION_NAMES.index(a)
        return float(arm_results[a].get("wall_s", 1e9)) + 0.05 * ACTION_NAMES.index(a)

    best_score = max(float(arm_results[a]["score"]) for a in valid_arms)
    passing = [a for a in valid_arms if float(arm_results[a]["score"]) >= best_score - quality_tolerance]
    if best_score <= 0.0:
        return "xhigh", True

    nothink_score = float(arm_results.get("nothink", {}).get("score", 0.0))
    nt_cost = _cost("nothink") if "nothink" in valid_arms else 1e9
    min_th_cost = min((_cost(a) for a in ("low", "medium", "xhigh") if a in passing), default=1e9)
    nothink_is_risky = (
        (nothink_score + quality_tolerance) < best_score
        or nothink_score < 0.75
        or (nt_cost > min_th_cost * 1.15 and min_th_cost < 1e8)
    )
    best_arm = min(passing, key=lambda a: (_cost(a), ACTION_NAMES.index(a)))
    return best_arm, nothink_is_risky


def convert_text_tool_history_to_openai(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    call_idx = 0
    pending_call_id: str | None = None
    for m in messages:
        role = m.get("role", "user")
        content = m.get("content")
        if not isinstance(content, str):
            out.append(m)
            pending_call_id = None
            continue

        if role == "assistant":
            match = _RE_TEXT_TOOL_CALL.search(content)
            if match:
                pre = content[: match.start()].strip()
                tname = match.group(1)
                raw_json = match.group(2).strip()
                try:
                    parsed, _ = json.JSONDecoder().raw_decode(raw_json)
                    args_str = json.dumps(parsed) if isinstance(parsed, dict) else "{}"
                except Exception:
                    args_str = "{}"
                call_idx += 1
                cid = f"call_hist_{call_idx}"
                pending_call_id = cid
                out.append(
                    {
                        "role": "assistant",
                        "content": pre or None,
                        "tool_calls": [
                            {
                                "id": cid,
                                "type": "function",
                                "function": {"name": tname, "arguments": args_str},
                            }
                        ],
                    }
                )
                continue
            pending_call_id = None
            out.append({"role": "assistant", "content": content})
        elif role == "user" and content.lstrip().startswith("[tool result]"):
            body = content.lstrip()[len("[tool result]") :].lstrip("\n ")
            if pending_call_id is not None:
                out.append({"role": "tool", "tool_call_id": pending_call_id, "content": body})
                pending_call_id = None
            else:
                out.append({"role": "user", "content": body})
        else:
            pending_call_id = None
            out.append({"role": role, "content": content})

    if not any(m.get("role") == "user" for m in out):
        out.insert(0, {"role": "user", "content": "Continue the current task based on the tool history below."})
    return out


@dataclass
class LLMClient:
    """Thin OpenAI-compatible client targeting any local vLLM / SGLang server."""

    base_url: str = "http://localhost:8000/v1"
    model: str = "default"
    timeout_s: float = 120.0
    api_key: str | None = None

    def query(
        self,
        messages: list[dict[str, Any]],
        effort: str | None = None,
        tools: list[dict[str, Any]] | None = None,
        max_tokens: int = 1024,
        temperature: float = 0.0,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if effort is not None and effort in EFFORT_TO_TEMPLATE_KWARGS:
            payload["chat_template_kwargs"] = dict(EFFORT_TO_TEMPLATE_KWARGS[effort])
        if tools:
            payload["tools"] = tools

        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        t0 = time.perf_counter()
        try:
            with httpx.Client(timeout=self.timeout_s) as client:
                r = client.post(
                    f"{self.base_url.rstrip('/')}/chat/completions", json=payload, headers=headers
                )
                r.raise_for_status()
                data = r.json()
            dt = time.perf_counter() - t0
            choice = data["choices"][0]
            msg = choice["message"]
            usage = data.get("usage") or {}
            reasoning = msg.get("reasoning") or msg.get("reasoning_content") or ""
            return {
                "effort": effort or "default",
                "wall_s": dt,
                "content": msg.get("content") or "",
                "reasoning": reasoning,
                "reasoning_chars": len(reasoning),
                "tool_calls": msg.get("tool_calls") or [],
                "prompt_tokens": int(usage.get("prompt_tokens") or 0),
                "completion_tokens": int(usage.get("completion_tokens") or 0),
                "finish_reason": choice.get("finish_reason"),
                "error": None,
            }
        except Exception as exc:
            return {
                "effort": effort or "default",
                "wall_s": time.perf_counter() - t0,
                "content": "",
                "reasoning": "",
                "reasoning_chars": 0,
                "tool_calls": [],
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "finish_reason": "error",
                "error": f"{type(exc).__name__}: {exc}",
            }


def clip_messages_for_oracle(
    messages: list[dict[str, Any]],
    max_total_chars: int = 12000,
) -> list[dict[str, Any]]:
    if not messages:
        return []
    total = sum(len(str(m.get("content", ""))) for m in messages)
    if total <= max_total_chars:
        return messages
    kept: list[dict[str, Any]] = []
    budget = max_total_chars
    for m in reversed(messages):
        c = str(m.get("content", ""))
        if len(c) > budget and kept:
            break
        if len(c) > budget:
            c = c[-budget:]
        kept.append({"role": m.get("role", "user"), "content": c})
        budget -= len(c)
        if budget <= 0:
            break
    kept.reverse()
    return kept


def run_counterfactual_sweep(
    examples: list[dict[str, Any]],
    client: LLMClient,
    arms: tuple[str, ...] = ("nothink", "low", "medium", "xhigh"),
    max_workers: int = 4,
    out_jsonl: Path | None = None,
    resume: bool = True,
) -> list[dict[str, Any]]:
    existing: dict[str, dict[str, Any]] = {}
    if resume and out_jsonl is not None and out_jsonl.exists():
        with out_jsonl.open() as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                if not any(v.get("error") for v in (row.get("arms") or {}).values()):
                    existing[row["id"]] = row
        out_jsonl.parent.mkdir(parents=True, exist_ok=True)
        with out_jsonl.open("w") as f:
            for row in existing.values():
                f.write(json.dumps(row) + "\n")

    todo = [ex for ex in examples if ex["id"] not in existing]
    results: list[dict[str, Any]] = list(existing.values())

    def _eval_one(ex: dict[str, Any]) -> dict[str, Any]:
        msgs = clip_messages_for_oracle(ex["messages"], max_total_chars=ex.get("max_chars", 6000))
        tools = ex.get("tools")
        api_msgs = convert_text_tool_history_to_openai(msgs) if tools else msgs
        max_tokens = int(ex.get("max_tokens", 1024))
        arm_out: dict[str, dict[str, Any]] = {}
        for arm in arms:
            resp = client.query(api_msgs, effort=arm, tools=tools, max_tokens=max_tokens)
            if ex["task_type"] == "tool":
                sc, detail = score_tool_response(
                    resp,
                    expected_has_tool=bool(ex["has_tool_call"]),
                    expected_tool_name=ex.get("expected_tool_name"),
                    expected_tool_args=ex.get("expected_tool_args"),
                )
            else:
                sc, detail = score_verifiable_answer(
                    resp,
                    expected_answer=str(ex["expected_answer"]),
                    match_mode=ex.get("match_mode", "exact_or_num"),
                )
            resp["score"] = sc
            resp["score_detail"] = detail
            resp_compact = {k: v for k, v in resp.items() if k != "reasoning"}
            resp_compact["content"] = resp_compact["content"][:400]
            arm_out[arm] = resp_compact

        best_effort, nothink_risky = select_pareto_effort(arm_out)
        return {
            "id": ex["id"],
            "split": ex.get("split", "train"),
            "domain": ex.get("domain", ex["task_type"]),
            "task_type": ex["task_type"],
            "messages": msgs,
            "has_tools_schema": bool(tools),
            "has_tool_call": bool(ex.get("has_tool_call", False)),
            "expected_tool_name": ex.get("expected_tool_name"),
            "expected_answer": ex.get("expected_answer"),
            "arms": arm_out,
            "oracle_effort": best_effort,
            "nothink_risky": nothink_risky,
        }

    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = [pool.submit(_eval_one, ex) for ex in todo]
        for fut in concurrent.futures.as_completed(futs):
            row = fut.result()
            results.append(row)
            if out_jsonl is not None:
                out_jsonl.parent.mkdir(parents=True, exist_ok=True)
                with out_jsonl.open("a") as f:
                    f.write(json.dumps(row) + "\n")

    order = {ex["id"]: i for i, ex in enumerate(examples)}
    results.sort(key=lambda r: order.get(r["id"], 10**9))
    return results

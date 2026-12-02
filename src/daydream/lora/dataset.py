"""Verifier-gated SFT dataset builder for Loop 3 LoRA adaptation.

Anti-collapse rule: only externally verified or counterfactual-oracle winning
episodes (score >= min_score, non-degenerate, deduplicated) are admitted.
Unverified model self-outputs are never included.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


def _conversation_fingerprint(messages: list[dict[str, Any]], assistant_content: str) -> str:
    h = hashlib.blake2b(digest_size=12)
    for m in messages[-4:]:
        h.update(str(m.get("role", "")).encode("utf-8"))
        h.update(str(m.get("content", ""))[-400:].encode("utf-8"))
    h.update(assistant_content[:400].encode("utf-8"))
    return h.hexdigest()


def _is_clean_completion(content: str, tool_calls: list[dict[str, Any]] | None) -> bool:
    if tool_calls:
        return True
    txt = content.strip()
    if len(txt) < 4:
        return False
    # Reject obvious repetition collapse (very low type-token ratio on long outputs)
    words = txt.lower().split()
    if len(words) >= 60:
        ttr = len(set(words)) / len(words)
        if ttr <= 0.15:
            return False
    return True


def extract_verified_lora_pairs(
    dream_rows: list[dict[str, Any]],
    feedback_rows: list[dict[str, Any]] | None = None,
    min_score: float = 0.90,
    max_completion_tokens: int = 2048,
) -> list[dict[str, Any]]:
    """Extract strictly verified chat-SFT training pairs from dreams and external feedback."""
    pairs: list[dict[str, Any]] = []
    seen: set[str] = set()

    for row in dream_rows:
        arms = row.get("arms") or {}
        oracle_effort = row.get("oracle_effort")
        candidates = []
        if oracle_effort and oracle_effort in arms:
            candidates.append((oracle_effort, arms[oracle_effort]))
        for arm_name, arm_info in arms.items():
            if arm_name != oracle_effort:
                candidates.append((arm_name, arm_info))

        chosen: tuple[str, dict[str, Any]] | None = None
        for arm_name, info in candidates:
            if not isinstance(info, dict) or info.get("error"):
                continue
            sc = float(info.get("score", 0.0))
            ct = int(info.get("completion_tokens", 0))
            content = str(info.get("content") or "")
            tool_calls = info.get("tool_calls") or []
            if sc >= min_score and ct <= max_completion_tokens and _is_clean_completion(content, tool_calls):
                chosen = (arm_name, info)
                break

        if chosen is None:
            continue
        arm_name, info = chosen
        msgs = list(row.get("messages") or [])
        if not msgs:
            continue
        asst_msg: dict[str, Any] = {"role": "assistant", "content": info.get("content") or ""}
        if info.get("tool_calls"):
            asst_msg["tool_calls"] = info["tool_calls"]

        fp = _conversation_fingerprint(msgs, str(asst_msg["content"]))
        if fp in seen:
            continue
        seen.add(fp)
        pairs.append(
            {
                "id": f"dream:{row.get('id', fp)}:{arm_name}",
                "source": "counterfactual_dream",
                "domain": row.get("domain", row.get("task_type", "general")),
                "effort": arm_name,
                "score": float(info["score"]),
                "messages": msgs + [asst_msg],
            }
        )

    for fb in feedback_rows or []:
        if not fb.get("verified") or float(fb.get("score", 0.0)) < min_score:
            continue
        msgs = list(fb.get("messages") or [])
        response = fb.get("assistant_message")
        if not msgs or not isinstance(response, dict):
            continue
        content = str(response.get("content") or "")
        tool_calls = response.get("tool_calls") or []
        if not _is_clean_completion(content, tool_calls):
            continue
        fp = _conversation_fingerprint(msgs, content)
        if fp in seen:
            continue
        seen.add(fp)
        pairs.append(
            {
                "id": f"feedback:{fb.get('request_id', fp)}",
                "source": "external_verifier",
                "domain": fb.get("domain", "live"),
                "effort": fb.get("effort", "unknown"),
                "score": float(fb["score"]),
                "messages": msgs + [response],
            }
        )

    return pairs


def build_verified_sft_dataset(
    dream_jsonl: str | Path | None,
    out_jsonl: str | Path,
    feedback_jsonl: str | Path | None = None,
    min_score: float = 0.90,
) -> dict[str, Any]:
    """Compile verified LoRA SFT dataset JSONL and return summary statistics."""
    dreams: list[dict[str, Any]] = []
    if dream_jsonl is not None and Path(dream_jsonl).exists():
        with Path(dream_jsonl).open() as f:
            for line in f:
                if line.strip():
                    dreams.append(json.loads(line))

    feedback: list[dict[str, Any]] = []
    if feedback_jsonl is not None and Path(feedback_jsonl).exists():
        with Path(feedback_jsonl).open() as f:
            for line in f:
                if line.strip():
                    feedback.append(json.loads(line))

    pairs = extract_verified_lora_pairs(dreams, feedback_rows=feedback, min_score=min_score)
    out_path = Path(out_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".jsonl.tmp")
    with tmp.open("w") as f:
        for row in pairs:
            f.write(json.dumps(row) + "\n")
    tmp.replace(out_path)

    by_source: dict[str, int] = {}
    for p in pairs:
        s = str(p["source"])
        by_source[s] = by_source.get(s, 0) + 1

    return {
        "out_path": str(out_path),
        "n_pairs": len(pairs),
        "by_source": by_source,
        "min_score": min_score,
    }

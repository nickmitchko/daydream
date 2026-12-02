"""Verifier-gated SFT dataset builder for Loop 3 LoRA adaptation (Daydream v0.2).

Research grounding (Awesome-RSI 2026):
  - Anti-collapse filtering: only externally verified or counterfactual-oracle winning
    episodes (`score >= min_score`, non-degenerate TTR, deduplicated) are admitted.
  - Skill-to-LoRA Context Distillation (`SkillDuet`, `arXiv:2611.12109`): strips injected
    `[Daydream Verified Memory ...]` blocks from the training prompt while keeping the
    skill-guided verified assistant response as the target — internalizing proven Loop-2
    skills directly into Loop-3 weights with zero inference-time prompt token overhead.
  - Anchor Replay Buffer (`ReSAIL`, `arXiv:2609.39306`): mixes a deterministic fraction of
    immutable base/anchor verified examples into every SFT export so iterative self-distillation
    never collapses base capabilities.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

_MEMORY_BLOCK_RE = re.compile(
    r"\n*\s*\[Daydream Verified Memory[^\]]*\](?:\n-\s.*)*",
    re.MULTILINE,
)


def strip_daydream_memory_block(messages: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], bool]:
    """Remove `[Daydream Verified Memory ...]` from system messages for SkillDuet context distillation."""
    stripped_any = False
    cleaned: list[dict[str, Any]] = []
    for m in messages:
        m_copy = dict(m)
        if m_copy.get("role") == "system":
            content = m_copy.get("content")
            if isinstance(content, str) and "[Daydream Verified Memory" in content:
                new_c = _MEMORY_BLOCK_RE.sub("", content).strip()
                stripped_any = True
                if not new_c:
                    continue
                m_copy["content"] = new_c
            elif isinstance(content, list):
                new_parts = []
                for blk in content:
                    if isinstance(blk, dict) and "[Daydream Verified Memory" in str(blk.get("text", "")):
                        stripped_any = True
                        txt = _MEMORY_BLOCK_RE.sub("", str(blk.get("text", ""))).strip()
                        if txt:
                            new_parts.append({**blk, "text": txt})
                    else:
                        new_parts.append(blk)
                if not new_parts:
                    continue
                m_copy["content"] = new_parts
        cleaned.append(m_copy)
    return cleaned, stripped_any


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
    anchor_rows: list[dict[str, Any]] | None = None,
    min_score: float = 0.90,
    max_completion_tokens: int = 2048,
    anchor_ratio: float = 0.25,
    context_distill_skills: bool = True,
) -> list[dict[str, Any]]:
    """Extract strictly verified chat-SFT pairs with SkillDuet context distillation & ReSAIL replay."""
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
        raw_msgs = list(row.get("messages") or [])
        if not raw_msgs:
            continue
        msgs, stripped = strip_daydream_memory_block(raw_msgs) if context_distill_skills else (raw_msgs, False)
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
                "source": "skill_context_distill" if stripped else "counterfactual_dream",
                "domain": row.get("domain", row.get("task_type", "general")),
                "effort": arm_name,
                "score": float(info["score"]),
                "context_distilled": stripped,
                "messages": msgs + [asst_msg],
            }
        )

    for fb in feedback_rows or []:
        if not fb.get("verified") or float(fb.get("score", 0.0)) < min_score:
            continue
        raw_msgs = list(fb.get("messages") or [])
        response = fb.get("assistant_message")
        if not raw_msgs or not isinstance(response, dict):
            continue
        content = str(response.get("content") or "")
        tool_calls = response.get("tool_calls") or []
        if not _is_clean_completion(content, tool_calls):
            continue
        msgs, stripped = strip_daydream_memory_block(raw_msgs) if context_distill_skills else (raw_msgs, False)
        if not msgs:
            continue
        fp = _conversation_fingerprint(msgs, content)
        if fp in seen:
            continue
        seen.add(fp)
        has_skills = bool(fb.get("skill_ids")) or stripped
        pairs.append(
            {
                "id": f"feedback:{fb.get('request_id', fp)}",
                "source": "skill_context_distill" if has_skills else "external_verifier",
                "domain": fb.get("domain", "live"),
                "effort": fb.get("effort", "unknown"),
                "score": float(fb["score"]),
                "context_distilled": has_skills,
                "skill_ids": list(fb.get("skill_ids") or []),
                "messages": msgs + [response],
            }
        )

    # ReSAIL anti-collapse anchor replay buffer: guarantee a minimum floor of immutable anchor pairs
    if anchor_rows and anchor_ratio > 0.0 and pairs:
        target_anchors = max(1, int(round(len(pairs) * anchor_ratio / max(1e-6, 1.0 - anchor_ratio))))
        added_anchors = 0
        for a in anchor_rows:
            if added_anchors >= target_anchors:
                break
            msgs = list(a.get("messages") or [])
            if len(msgs) < 2 or msgs[-1].get("role") != "assistant":
                continue
            asst_content = str(msgs[-1].get("content") or "")
            if not _is_clean_completion(asst_content, msgs[-1].get("tool_calls")):
                continue
            fp = _conversation_fingerprint(msgs[:-1], asst_content)
            if fp in seen:
                continue
            seen.add(fp)
            pairs.append(
                {
                    "id": f"anchor:{a.get('id', fp)}",
                    "source": "anchor_replay",
                    "domain": a.get("domain", "anchor"),
                    "effort": a.get("effort", "anchor"),
                    "score": float(a.get("score", 1.0)),
                    "context_distilled": False,
                    "messages": msgs,
                }
            )
            added_anchors += 1

    return pairs


def _load_jsonl_safe(path: str | Path | None) -> list[dict[str, Any]]:
    if path is None or not Path(path).exists():
        return []
    rows: list[dict[str, Any]] = []
    with Path(path).open() as f:
        for line in f:
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except Exception:
                    continue
    return rows


def build_verified_sft_dataset(
    dream_jsonl: str | Path | None,
    out_jsonl: str | Path,
    feedback_jsonl: str | Path | None = None,
    anchor_jsonl: str | Path | None = None,
    min_score: float = 0.90,
    anchor_ratio: float = 0.25,
    context_distill_skills: bool = True,
) -> dict[str, Any]:
    """Compile verified LoRA SFT dataset JSONL with SkillDuet & ReSAIL replay and return stats."""
    dreams = _load_jsonl_safe(dream_jsonl)
    feedback = _load_jsonl_safe(feedback_jsonl)
    anchors = _load_jsonl_safe(anchor_jsonl)

    pairs = extract_verified_lora_pairs(
        dreams,
        feedback_rows=feedback,
        anchor_rows=anchors,
        min_score=min_score,
        anchor_ratio=anchor_ratio,
        context_distill_skills=context_distill_skills,
    )
    out_path = Path(out_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".jsonl.tmp")
    with tmp.open("w") as f:
        for row in pairs:
            f.write(json.dumps(row) + "\n")
    tmp.replace(out_path)

    by_source: dict[str, int] = {}
    n_distilled = 0
    for p in pairs:
        s = str(p["source"])
        by_source[s] = by_source.get(s, 0) + 1
        if p.get("context_distilled"):
            n_distilled += 1

    return {
        "out_path": str(out_path),
        "n_pairs": len(pairs),
        "n_context_distilled": n_distilled,
        "by_source": by_source,
        "min_score": min_score,
        "anchor_ratio": anchor_ratio,
    }

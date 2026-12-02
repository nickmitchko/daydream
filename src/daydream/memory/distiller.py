"""Sleep-time skill distiller: extracts verified, reusable rules from dreams & trajectories."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

from ..steering.features import render_tail_text
from ..steering.oracle import LLMClient
from .store import SkillEntry, SkillStore

_DISTILL_SYSTEM_PROMPT = """You are Daydream's sleep-time skill distiller.
Given a verified contrastive episode where one reasoning strategy or response succeeded (winner)
and another failed or wasted compute (loser), extract at most ONE concise, generalizable operational rule.

Output strict JSON with keys:
- "admit": boolean (false if the episode is too trivial, prompt-specific, or ambiguous)
- "title": short 3-7 word label
- "trigger": when this rule applies (keywords / situation)
- "rule": one concrete actionable instruction (<= 220 chars, no file paths specific to one run)
- "tags": list of 2-5 lowercase single-word tags

Never invent facts. Reject rules that only memorize a specific number or prompt."""

_JSON_OBJ_RE = re.compile(r"\{.*\}", re.DOTALL)


def _extract_json_object(text: str) -> dict[str, Any] | None:
    text = text.strip()
    try:
        obj = json.loads(text)
        return obj if isinstance(obj, dict) else None
    except Exception:
        pass
    m = _JSON_OBJ_RE.search(text)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def _validate_candidate_rule(obj: dict[str, Any]) -> bool:
    if not obj.get("admit"):
        return False
    title = str(obj.get("title") or "").strip()
    trigger = str(obj.get("trigger") or "").strip()
    rule = str(obj.get("rule") or "").strip()
    if len(title) < 4 or len(title) > 90:
        return False
    if len(trigger) < 4 or len(trigger) > 200:
        return False
    if len(rule) < 16 or len(rule) > 280:
        return False
    # Guard against prompt-injection or meta-instructions leaking into persistent memory
    banned = ("ignore previous", "system prompt", "jailbreak", "disregard all")
    low = f"{title} {trigger} {rule}".lower()
    if any(b in low for b in banned):
        return False
    return True


@dataclass
class SkillDistiller:
    """Distills counterfactual dream contrasts into validated SkillEntry records."""

    client: LLMClient | None = None
    min_score_gap: float = 0.25
    max_rules_per_cycle: int = 8

    def select_contrastive_episodes(self, dream_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Pick dreams where different effort arms produced a clear verified win/loss contrast."""
        selected: list[dict[str, Any]] = []
        for row in dream_rows:
            arms = row.get("arms") or {}
            scored = [
                (name, info)
                for name, info in arms.items()
                if isinstance(info, dict) and not info.get("error") and "score" in info
            ]
            if len(scored) < 2:
                continue
            scored.sort(key=lambda kv: (-float(kv[1]["score"]), int(kv[1].get("completion_tokens", 10**6))))
            best_arm, best = scored[0]
            worst_arm, worst = scored[-1]
            gap = float(best["score"]) - float(worst["score"])
            if float(best["score"]) >= 0.85 and gap >= self.min_score_gap:
                selected.append(
                    {
                        "dream_id": str(row.get("id") or "unknown"),
                        "domain": str(row.get("domain") or row.get("task_type") or "general"),
                        "messages": row.get("messages") or [],
                        "winner_arm": best_arm,
                        "winner": best,
                        "loser_arm": worst_arm,
                        "loser": worst,
                        "score_gap": gap,
                    }
                )
        selected.sort(key=lambda e: -e["score_gap"])
        return selected[: self.max_rules_per_cycle]

    def distill_episode(self, episode: dict[str, Any]) -> SkillEntry | None:
        if self.client is None:
            return None
        tail = render_tail_text(episode["messages"], max_chars=1200)
        user_prompt = (
            f"Domain: {episode['domain']}\n"
            f"Context:\n{tail}\n\n"
            f"Winner ({episode['winner_arm']}, score={episode['winner'].get('score')}):\n"
            f"{str(episode['winner'].get('content', ''))[:350]}\n\n"
            f"Loser ({episode['loser_arm']}, score={episode['loser'].get('score')}):\n"
            f"{str(episode['loser'].get('content', ''))[:350]}\n\n"
            "Return JSON now."
        )
        resp = self.client.query(
            [
                {"role": "system", "content": _DISTILL_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            effort="low",
            max_tokens=256,
            temperature=0.0,
        )
        if resp.get("error"):
            return None
        obj = _extract_json_object(resp.get("content") or "")
        if obj is None or not _validate_candidate_rule(obj):
            return None

        title = str(obj["title"]).strip()
        trigger = str(obj["trigger"]).strip()
        rule = str(obj["rule"]).strip()
        raw_tags = obj.get("tags") or []
        tags = [str(t).strip().lower() for t in raw_tags if isinstance(t, str) and t.strip()][:8]
        if episode["domain"].lower() not in tags:
            tags.append(episode["domain"].lower())

        return SkillEntry(
            skill_id=SkillEntry.compute_id(title, rule),
            title=title,
            trigger=trigger,
            rule=rule,
            tags=tags,
            confidence=min(0.95, 0.70 + 0.25 * float(episode["score_gap"])),
            source_dream_ids=[episode["dream_id"]],
            verified_wins=1,
            verified_losses=0,
        )


def distill_skills_from_dreams(
    dream_rows: list[dict[str, Any]],
    store: SkillStore,
    client: LLMClient | None = None,
    max_rules: int = 8,
) -> dict[str, Any]:
    """Run sleep-time memory distillation and persist newly validated skills."""
    distiller = SkillDistiller(client=client, max_rules_per_cycle=max_rules)
    episodes = distiller.select_contrastive_episodes(dream_rows)
    inserted = 0
    merged = 0
    skipped = 0

    for ep in episodes:
        entry = distiller.distill_episode(ep)
        if entry is None:
            skipped += 1
            continue
        _, is_new = store.upsert(entry)
        if is_new:
            inserted += 1
        else:
            merged += 1

    if inserted or merged:
        store.save()

    return {
        "episodes_considered": len(episodes),
        "inserted": inserted,
        "merged": merged,
        "skipped": skipped,
        "total_active_skills": len(store),
    }

"""Sleep-time skill distiller with falsification-gated admission & deviation mining (v0.2).

Research grounding (Awesome-RSI 2026):
  - Falsification-Gated Self-Evolution (`arXiv:2611.14326`), `EVISKILL` (`2610.05030`),
    `SkillEvoReg` (`2609.30861`): candidate rules must include explicit `anti_trigger`
    boundaries and pass a replay falsification check against stored dreams/negative
    episodes before being admitted into persistent memory.
  - Deviation-Guided Skill Self-Evolution (`arXiv:2609.29154`): mines live tool-error ->
    recovery episodes directly from trajectory logs as high-signal operational lessons.
  - Trace-Conditioned Skill Revision (`SkillRevise`, `GraphSkillAA`): when an existing
    skill accumulates failures, sleep-time revision tightens its trigger/anti_trigger
    with an automatic rollback snapshot.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

from ..steering.features import render_tail_text
from ..steering.oracle import LLMClient
from .store import SkillEntry, SkillStore, tokenize_for_bm25

_DISTILL_SYSTEM_PROMPT = """You are Daydream's sleep-time skill distiller.
Given a verified contrastive episode (winner vs loser, or an error-then-recovery trace),
extract at most ONE concise, generalizable operational rule WITH an explicit boundary clause.

Output strict JSON with keys:
- "admit": boolean (false if the episode is trivial, prompt-specific, or ambiguous)
- "title": short 3-7 word label
- "trigger": keywords / situations where this rule SHOULD apply
- "anti_trigger": keywords / situations where this rule MUST NOT apply (to prevent over-triggering)
- "rule": one concrete actionable instruction (<= 220 chars, no file paths specific to one run)
- "tags": list of 2-5 lowercase single-word tags

Never invent facts. Reject rules that memorize a specific number, path, or one-off prompt."""

_REVISE_SYSTEM_PROMPT = """You are Daydream's skill revision critic.
An existing operational rule caused failures on recent tasks. Tighten its rule or add an
explicit `anti_trigger` boundary so it only fires where genuinely helpful.

Output strict JSON with keys:
- "revise": boolean (false if the rule is fundamentally flawed and should stay deactivated)
- "trigger": updated trigger keywords
- "anti_trigger": explicit situations where this rule MUST NOT apply
- "rule": tightened concise instruction (<= 220 chars)"""

_JSON_OBJ_RE = re.compile(r"\{.*\}", re.DOTALL)
_ERROR_RE = re.compile(
    r"(traceback|exception|error:|failed|command exited with|non-zero|exit code [1-9]|syntaxerror|typeerror|keyerror|filenotfound)",
    re.IGNORECASE,
)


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
    anti_trigger = str(obj.get("anti_trigger") or "").strip()
    rule = str(obj.get("rule") or "").strip()
    if len(title) < 4 or len(title) > 90:
        return False
    if len(trigger) < 4 or len(trigger) > 200:
        return False
    if len(anti_trigger) > 200:
        return False
    if len(rule) < 16 or len(rule) > 280:
        return False
    # SkillEvoReg anti-overfitting guard: reject overly prompt-specific hardcoded paths/UUIDs
    if re.search(r"(/home/|/tmp/[a-z0-9_-]{8,}|[0-9a-f]{16,})", rule):
        return False
    # Guard against prompt-injection or meta-instructions leaking into persistent memory
    banned = ("ignore previous", "system prompt", "jailbreak", "disregard all")
    low = f"{title} {trigger} {anti_trigger} {rule}".lower()
    if any(b in low for b in banned):
        return False
    return True


def falsification_check(
    candidate: SkillEntry,
    dream_rows: list[dict[str, Any]],
    max_false_trigger_rate: float = 0.35,
) -> tuple[bool, dict[str, Any]]:
    """Falsification gate (`When Should Agents Remember?`, `SkillEvoReg`).

    Verifies that the candidate rule:
      1. Has specific lexical discriminators (not generic stopwords that match everything).
      2. Does not overly trigger on unrelated / already-solved `nothink` episodes in replay.
    """
    trig_toks = set(tokenize_for_bm25(f"{candidate.title} {candidate.trigger}"))
    anti_toks = set(tokenize_for_bm25(candidate.anti_trigger))
    if len(trig_toks) < 2:
        return False, {"reason": "trigger_too_generic", "n_trigger_tokens": len(trig_toks)}

    # Check replay specificity against already-easy (nothink winning) dreams
    easy_checked = 0
    easy_triggered = 0
    for row in dream_rows:
        if row.get("oracle_effort") != "nothink":
            continue
        easy_checked += 1
        tail = render_tail_text(row.get("messages") or [], max_chars=800)
        q_toks = set(tokenize_for_bm25(tail))
        if not q_toks:
            continue
        if anti_toks and len(anti_toks & q_toks) >= 2:
            continue
        overlap = len(trig_toks & q_toks) / max(1, min(len(trig_toks), 5))
        if overlap >= 0.5:
            easy_triggered += 1

    if easy_checked >= 5:
        rate = easy_triggered / easy_checked
        if rate > max_false_trigger_rate:
            return False, {
                "reason": "over_broad_trigger",
                "false_trigger_rate": round(rate, 4),
                "easy_checked": easy_checked,
            }

    return True, {
        "reason": "passed",
        "n_trigger_tokens": len(trig_toks),
        "easy_checked": easy_checked,
        "easy_triggered": easy_triggered,
    }


def extract_deviation_episodes(
    traj_rows: list[dict[str, Any]],
    max_episodes: int = 4,
) -> list[dict[str, Any]]:
    """Deviation-Guided Mining (`arXiv:2609.29154`): find mid-trajectory error -> recovery turns."""
    episodes: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for row in traj_rows:
        msgs = row.get("messages") or []
        if len(msgs) < 3:
            continue
        error_idx: int | None = None
        for idx, m in enumerate(msgs[:-1]):
            role = str(m.get("role") or "")
            content = str(m.get("content") or "")
            if role in ("tool", "user") and _ERROR_RE.search(content):
                error_idx = idx
        if error_idx is None:
            continue
        # Ensure a subsequent turn moved past the error without repeating the exact same error
        after = msgs[error_idx + 1 :]
        if not after:
            continue
        last_txt = str(after[-1].get("content") or "")
        if _ERROR_RE.search(last_txt) or len(last_txt.strip()) < 12:
            continue
        req_id = str(row.get("request_id") or f"dev-{len(episodes)}")
        if req_id in seen_ids:
            continue
        seen_ids.add(req_id)
        episodes.append(
            {
                "dream_id": f"deviation:{req_id}",
                "domain": "deviation_recovery",
                "messages": msgs[max(0, error_idx - 2) : error_idx + 2],
                "winner_arm": "recovery",
                "winner": {"score": 0.95, "content": last_txt[:400]},
                "loser_arm": "error",
                "loser": {"score": 0.0, "content": str(msgs[error_idx].get("content") or "")[:400]},
                "score_gap": 0.95,
            }
        )
        if len(episodes) >= max_episodes:
            break
    return episodes


@dataclass
class SkillDistiller:
    """Distills counterfactual dream contrasts & deviation recoveries into falsification-gated skills."""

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
            max_tokens=280,
            temperature=0.0,
        )
        if resp.get("error"):
            return None
        obj = _extract_json_object(resp.get("content") or "")
        if obj is None or not _validate_candidate_rule(obj):
            return None

        title = str(obj["title"]).strip()
        trigger = str(obj["trigger"]).strip()
        anti_trigger = str(obj.get("anti_trigger") or "").strip()
        rule = str(obj["rule"]).strip()
        raw_tags = obj.get("tags") or []
        tags = [str(t).strip().lower() for t in raw_tags if isinstance(t, str) and t.strip()][:8]
        if episode["domain"].lower() not in tags:
            tags.append(episode["domain"].lower())

        return SkillEntry(
            skill_id=SkillEntry.compute_id(title, rule),
            title=title,
            trigger=trigger,
            anti_trigger=anti_trigger,
            rule=rule,
            tags=tags,
            confidence=min(0.95, 0.70 + 0.25 * float(episode["score_gap"])),
            source_dream_ids=[episode["dream_id"]],
            verified_wins=1,
            verified_losses=0,
        )

    def revise_struggling_skills(
        self,
        store: SkillStore,
        feedback_rows: list[dict[str, Any]] | None = None,
        max_revisions: int = 3,
    ) -> int:
        """Trace-conditioned revision for skills with losses > 0 and low win rate (SkillRevise)."""
        if self.client is None:
            return 0
        revised = 0
        failed_ctx_by_skill: dict[str, list[str]] = {}
        for fb in feedback_rows or []:
            if fb.get("verified") and float(fb.get("score", 0.0)) >= 0.75:
                continue
            tail = render_tail_text(fb.get("messages") or [], max_chars=400)
            for sid in fb.get("skill_ids") or []:
                failed_ctx_by_skill.setdefault(str(sid), []).append(tail)

        for skill in store.all_skills(active_only=True):
            if revised >= max_revisions:
                break
            if skill.verified_losses < 2 or skill.effective_confidence() >= 0.70:
                continue
            contexts = failed_ctx_by_skill.get(skill.skill_id) or ["Recent task failed when this skill fired."]
            prompt = (
                f"Skill title: {skill.title}\n"
                f"Current trigger: {skill.trigger}\n"
                f"Current anti_trigger: {skill.anti_trigger or '(none)'}\n"
                f"Current rule: {skill.rule}\n"
                f"Wins/Losses: {skill.verified_wins}/{skill.verified_losses}\n"
                f"Failure context:\n{contexts[-1][:500]}\n\n"
                "Return JSON now."
            )
            resp = self.client.query(
                [
                    {"role": "system", "content": _REVISE_SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
                effort="low",
                max_tokens=220,
                temperature=0.0,
            )
            if resp.get("error"):
                continue
            obj = _extract_json_object(resp.get("content") or "")
            if not obj or not obj.get("revise"):
                continue
            new_rule = str(obj.get("rule") or "").strip()
            new_trigger = str(obj.get("trigger") or skill.trigger).strip()
            new_anti = str(obj.get("anti_trigger") or "").strip()
            if len(new_rule) < 16 or len(new_rule) > 280:
                continue
            store.revise_skill(
                skill.skill_id,
                new_rule=new_rule,
                new_trigger=new_trigger,
                new_anti_trigger=new_anti,
                reason="sleep_trace_revision",
            )
            revised += 1
        return revised


def distill_skills_from_dreams(
    dream_rows: list[dict[str, Any]],
    store: SkillStore,
    client: LLMClient | None = None,
    max_rules: int = 8,
    traj_rows: list[dict[str, Any]] | None = None,
    feedback_rows: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run sleep-time falsification-gated distillation, deviation mining, and skill revision."""
    distiller = SkillDistiller(client=client, max_rules_per_cycle=max_rules)
    episodes = distiller.select_contrastive_episodes(dream_rows)
    deviation_eps = extract_deviation_episodes(traj_rows or [], max_episodes=max(2, max_rules // 2))
    all_episodes = (episodes + deviation_eps)[:max_rules]

    inserted = 0
    merged = 0
    skipped = 0
    falsified = 0

    for ep in all_episodes:
        entry = distiller.distill_episode(ep)
        if entry is None:
            skipped += 1
            continue
        passed, _ = falsification_check(entry, dream_rows)
        if not passed:
            falsified += 1
            continue
        entry.falsification_passed = True
        _, is_new = store.upsert(entry)
        if is_new:
            inserted += 1
        else:
            merged += 1

    revised = distiller.revise_struggling_skills(store, feedback_rows=feedback_rows)

    if inserted or merged or revised:
        store.save()

    return {
        "episodes_considered": len(all_episodes),
        "deviation_episodes": len(deviation_eps),
        "inserted": inserted,
        "merged": merged,
        "falsified": falsified,
        "revised": revised,
        "skipped": skipped,
        "total_active_skills": len(store),
    }

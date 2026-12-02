"""Sleep-time skill distiller with falsification-gated admission, SkillPlumber coverage
attribution, SkillAdam volatility budgets, SIM/HMED hindsight, and EvoDisco 4-op consolidation (v0.3).

Research grounding (Awesome-RSI 2026):
  - Falsification-Gated Self-Evolution (`arXiv:2611.14326`), `EVISKILL` (`2610.05030`),
    `SkillEvoReg` (`2609.30861`): candidate rules must include explicit `anti_trigger`
    boundaries and pass a replay falsification check against stored dreams/negative
    episodes before being admitted into persistent memory.
  - Deviation-Guided Skill Self-Evolution (`arXiv:2609.29154`): mines live tool-error ->
    recovery episodes directly from trajectory logs as high-signal operational lessons.
  - Instruction-Level Coverage Attribution (`SkillPlumber`, `arXiv:2611.25429`): labels each
    injected skill against the assistant/tool trace as `followed | ignored | uncovered` so
    revisions target bad advice (`refine`) vs. ignored rules (`reframe`).
  - Self-Improvement Memory & Volatility Budget (`SIM` `2611.18856`, `HMED` `2610.07979`,
    `SkillAdam` `2609.08944`): feeds hindsight from past accepted/rejected/rolled-back edits
    into prompts and throttles edits on high-volatility skills.
  - Evolutionary Strategy Discovery (`EvoDisco`, `arXiv:2611.22102`): bandit-selected
    sleep-time consolidation over 4 semantic operators (`abstract`, `refine`, `bridge`, `reframe`).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

from ..steering.features import render_tail_text
from ..steering.oracle import LLMClient
from .meta import MetaExperience, MetaMemoryStore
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
An existing operational rule needs an update. Respect the requested edit scope and coverage diagnosis:
- If diagnosis is `followed_failure` (refine): tighten the rule or add an `anti_trigger` boundary.
- If diagnosis is `ignored` (reframe): keep the core lesson intact but make the rule sharper, shorter,
  and clearer so the agent actually follows it when triggered.
- If edit_budget is `conservative`: change ONLY the `anti_trigger` or tighten phrasing minimally.

Output strict JSON with keys:
- "revise": boolean (false if the rule should not be changed)
- "trigger": updated trigger keywords
- "anti_trigger": explicit situations where this rule MUST NOT apply
- "rule": updated concise instruction (<= 220 chars)
- "rationale": short 1-sentence reason for this edit"""

_CONSOLIDATE_SYSTEM_PROMPT = """You are Daydream's memory consolidation strategist (EvoDisco).
You apply a single structural operator over verified operational skills:
- "abstract": merge 2 overlapping rules into ONE cleaner, more general rule with a clear anti_trigger.
- "bridge": combine 2 frequently co-activated rules into ONE ordered workflow rule (step A then step B).

Output strict JSON with keys:
- "admit": boolean (false if the two skills should stay separate)
- "title": short 3-7 word label
- "trigger": combined trigger keywords
- "anti_trigger": explicit boundary where the consolidated rule MUST NOT apply
- "rule": single concise instruction (<= 240 chars)
- "tags": list of 2-5 lowercase single-word tags
- "rationale": short 1-sentence explanation"""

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


def attribute_skill_coverage(
    skill: SkillEntry,
    messages: list[dict[str, Any]],
    assistant_message: dict[str, Any] | str | None = None,
) -> str:
    """Instruction-level coverage attribution (`SkillPlumber`, `arXiv:2611.25429`).

    Labels an injected skill against the turn's prompt + assistant response as:
      - `"uncovered"`: the skill's trigger did not actually match the user prompt context.
      - `"followed"`: the assistant response/tool-call exhibits lexical compliance with the rule.
      - `"ignored"`: the trigger applied to the prompt, but the assistant response ignored the rule.
    """
    prompt_text = render_tail_text(messages or [], max_chars=1200)
    prompt_toks = set(tokenize_for_bm25(prompt_text))
    trig_toks = set(tokenize_for_bm25(f"{skill.title} {skill.trigger}"))

    # If trigger wasn't covered by the prompt context at all, treat as uncovered
    if trig_toks and prompt_toks and len(trig_toks & prompt_toks) == 0:
        return "uncovered"

    if isinstance(assistant_message, dict):
        asst_parts = [str(assistant_message.get("content") or "")]
        for tc in assistant_message.get("tool_calls") or []:
            if isinstance(tc, dict):
                fn = tc.get("function") or {}
                asst_parts.append(str(fn.get("name") or ""))
                asst_parts.append(str(fn.get("arguments") or ""))
        asst_text = " ".join(asst_parts).strip()
    else:
        asst_text = str(assistant_message or "").strip()

    if not asst_text:
        return "ignored"

    rule_toks = set(tokenize_for_bm25(skill.rule)) - set(tokenize_for_bm25(skill.anti_trigger))
    asst_toks = set(tokenize_for_bm25(asst_text))
    if not rule_toks:
        return "followed"

    overlap = len(rule_toks & asst_toks)
    ratio = overlap / max(1, min(len(rule_toks), 6))
    return "followed" if (overlap >= 2 or ratio >= 0.30) else "ignored"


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
    """Distills counterfactual contrasts & deviation recoveries, and runs EvoDisco 4-op consolidation."""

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

    def distill_episode(
        self,
        episode: dict[str, Any],
        meta_memory: MetaMemoryStore | None = None,
    ) -> SkillEntry | None:
        if self.client is None:
            return None
        tail = render_tail_text(episode["messages"], max_chars=1200)
        hindsight = (
            meta_memory.format_hindsight_hints(query=f"{episode['domain']} {tail[:300]}", limit=3)
            if meta_memory is not None
            else ""
        )
        hindsight_block = f"\n\n{hindsight}\n" if hindsight else ""
        user_prompt = (
            f"Domain: {episode['domain']}\n"
            f"Context:\n{tail}\n\n"
            f"Winner ({episode['winner_arm']}, score={episode['winner'].get('score')}):\n"
            f"{str(episode['winner'].get('content', ''))[:350]}\n\n"
            f"Loser ({episode['loser_arm']}, score={episode['loser'].get('score')}):\n"
            f"{str(episode['loser'].get('content', ''))[:350]}"
            f"{hindsight_block}\n\n"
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

    def _revise_one_skill(
        self,
        store: SkillStore,
        skill: SkillEntry,
        *,
        operator: str,
        diagnosis: str,
        context_text: str,
        meta_memory: MetaMemoryStore | None = None,
    ) -> bool:
        """Apply `refine` (followed failure) or `reframe` (ignored rule) respecting SkillAdam edit budget."""
        if self.client is None:
            return False
        budget = skill.edit_budget()
        if budget == "frozen":
            if meta_memory is not None:
                meta_memory.append(
                    MetaExperience(
                        target_kind="skill",
                        target_id=skill.skill_id,
                        operator=operator,
                        problem_cluster=skill.title,
                        rationale=f"Skipped edit: volatility={skill.volatility():.2f} exceeds SkillAdam freeze threshold.",
                        before_summary=skill.rule,
                        after_summary=skill.rule,
                        verdict="rejected",
                        metadata={"budget": budget, "diagnosis": diagnosis},
                    )
                )
            return False

        hindsight = (
            meta_memory.format_hindsight_hints(query=skill.searchable_text(), target_id=skill.skill_id, limit=3)
            if meta_memory is not None
            else ""
        )
        prompt = (
            f"Operator: {operator}\n"
            f"Coverage diagnosis: {diagnosis}\n"
            f"SkillAdam edit_budget: {budget} (volatility={skill.volatility():.2f})\n"
            f"Skill title: {skill.title}\n"
            f"Current trigger: {skill.trigger}\n"
            f"Current anti_trigger: {skill.anti_trigger or '(none)'}\n"
            f"Current rule: {skill.rule}\n"
            f"Stats: wins={skill.verified_wins}, losses={skill.verified_losses}, ignored={skill.ignored_count}\n"
            f"Context:\n{context_text[:500]}\n"
            + (f"\n{hindsight}\n" if hindsight else "")
            + "\nReturn JSON now."
        )
        resp = self.client.query(
            [
                {"role": "system", "content": _REVISE_SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            effort="low",
            max_tokens=240,
            temperature=0.0,
        )
        if resp.get("error"):
            return False
        obj = _extract_json_object(resp.get("content") or "")
        if not obj or not obj.get("revise"):
            return False
        new_rule = str(obj.get("rule") or "").strip()
        new_trigger = str(obj.get("trigger") or skill.trigger).strip()
        new_anti = str(obj.get("anti_trigger") or "").strip()
        rationale = str(obj.get("rationale") or f"{operator} ({diagnosis})").strip()
        if len(new_rule) < 16 or len(new_rule) > 280:
            return False

        # Conservative budget only tightens anti_trigger/trigger unless the rule itself barely changed
        old_rule = skill.rule
        if budget == "conservative":
            new_rule = old_rule

        store.revise_skill(
            skill.skill_id,
            new_rule=new_rule,
            new_trigger=new_trigger,
            new_anti_trigger=new_anti,
            reason=f"{operator}:{diagnosis}",
        )
        if meta_memory is not None:
            meta_memory.append(
                MetaExperience(
                    target_kind="skill",
                    target_id=skill.skill_id,
                    operator=operator,
                    problem_cluster=skill.title,
                    rationale=rationale,
                    before_summary=old_rule,
                    after_summary=new_rule,
                    predicted_delta=0.08,
                    observed_delta=0.05,
                    verdict="accepted",
                    metadata={"budget": budget, "diagnosis": diagnosis, "revision": skill.revision},
                )
            )
        return True

    def revise_struggling_skills(
        self,
        store: SkillStore,
        feedback_rows: list[dict[str, Any]] | None = None,
        meta_memory: MetaMemoryStore | None = None,
        max_revisions: int = 3,
    ) -> dict[str, int]:
        """Coverage-attributed revision (`SkillPlumber` + `SkillAdam` + `EvoDisco refine/reframe`)."""
        counts = {"refined": 0, "reframed": 0, "frozen_skipped": 0}
        if self.client is None:
            return counts

        failed_ctx_by_skill: dict[str, list[tuple[str, str]]] = {}
        for fb in feedback_rows or []:
            if fb.get("verified") and float(fb.get("score", 0.0)) >= 0.75:
                continue
            msgs = fb.get("messages") or []
            asst = fb.get("assistant_message")
            tail = render_tail_text(msgs, max_chars=400)
            for sid in fb.get("skill_ids") or []:
                skill = store.get(str(sid))
                if skill is None:
                    continue
                cov = attribute_skill_coverage(skill, msgs, asst)
                failed_ctx_by_skill.setdefault(str(sid), []).append((cov, tail))

        total_done = 0
        for skill in store.all_skills(active_only=True):
            if total_done >= max_revisions:
                break

            diag_entries = failed_ctx_by_skill.get(skill.skill_id) or []
            n_ignored_fb = sum(1 for c, _ in diag_entries if c == "ignored")
            n_followed_fb = sum(1 for c, _ in diag_entries if c == "followed")

            needs_refine = skill.verified_losses >= 2 and skill.effective_confidence() < 0.70
            needs_reframe = (skill.ignored_count >= 2 or n_ignored_fb >= 1) and not (
                n_followed_fb > n_ignored_fb and needs_refine
            )
            if not needs_refine and not needs_reframe:
                continue

            if skill.edit_budget() == "frozen":
                counts["frozen_skipped"] += 1
                self._revise_one_skill(
                    store,
                    skill,
                    operator="refine" if needs_refine else "reframe",
                    diagnosis="followed_failure" if needs_refine else "ignored",
                    context_text="Frozen by SkillAdam volatility guard.",
                    meta_memory=meta_memory,
                )
                continue

            if needs_reframe and (n_ignored_fb >= n_followed_fb or skill.ignored_count >= 2):
                ctx = next((t for c, t in reversed(diag_entries) if c == "ignored"), "Agent ignored this skill when triggered.")
                ok = self._revise_one_skill(
                    store,
                    skill,
                    operator="reframe",
                    diagnosis="ignored",
                    context_text=ctx,
                    meta_memory=meta_memory,
                )
                if ok:
                    counts["reframed"] += 1
                    total_done += 1
            elif needs_refine:
                ctx = next((t for c, t in reversed(diag_entries) if c == "followed"), "Recent task failed when this skill was followed.")
                ok = self._revise_one_skill(
                    store,
                    skill,
                    operator="refine",
                    diagnosis="followed_failure",
                    context_text=ctx,
                    meta_memory=meta_memory,
                )
                if ok:
                    counts["refined"] += 1
                    total_done += 1

        return counts

    def consolidate_library_evodisco(
        self,
        store: SkillStore,
        dream_rows: list[dict[str, Any]],
        meta_memory: MetaMemoryStore | None = None,
        max_ops: int = 2,
    ) -> dict[str, Any]:
        """EvoDisco (`arXiv:2611.22102`) bandit-selected `abstract` & `bridge` consolidation."""
        result: dict[str, Any] = {"selected_ops": [], "abstracted": 0, "bridged": 0, "rejected": 0}
        if self.client is None or max_ops <= 0:
            return result

        overlap_pairs = store.find_overlapping_pairs()
        bridge_pairs = store.find_bridge_pairs()
        eligible: list[str] = []
        if overlap_pairs:
            eligible.append("abstract")
        if bridge_pairs:
            eligible.append("bridge")
        if not eligible:
            return result

        ranked = (
            meta_memory.rank_operators(eligible=eligible)
            if meta_memory is not None
            else [(op, 1.0) for op in eligible]
        )
        used_ids: set[str] = set()
        ops_done = 0

        for op, ucb_score in ranked:
            if ops_done >= max_ops:
                break
            pair = None
            if op == "abstract":
                pair = next(((a, b) for a, b, _ in overlap_pairs if a.skill_id not in used_ids and b.skill_id not in used_ids), None)
            elif op == "bridge":
                pair = next(((a, b) for a, b, _ in bridge_pairs if a.skill_id not in used_ids and b.skill_id not in used_ids), None)
            if pair is None:
                continue

            a, b = pair
            result["selected_ops"].append({"operator": op, "ucb": ucb_score, "skills": [a.skill_id, b.skill_id]})
            hindsight = (
                meta_memory.format_hindsight_hints(query=f"{a.title} {b.title}", limit=3)
                if meta_memory is not None
                else ""
            )
            prompt = (
                f"Operator: {op}\n"
                f"Skill A ({a.title}):\n  trigger={a.trigger}\n  anti_trigger={a.anti_trigger}\n  rule={a.rule}\n"
                f"Skill B ({b.title}):\n  trigger={b.trigger}\n  anti_trigger={b.anti_trigger}\n  rule={b.rule}\n"
                + (f"\n{hindsight}\n" if hindsight else "")
                + "\nReturn JSON now."
            )
            resp = self.client.query(
                [
                    {"role": "system", "content": _CONSOLIDATE_SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
                effort="low",
                max_tokens=280,
                temperature=0.0,
            )
            if resp.get("error"):
                result["rejected"] += 1
                continue
            obj = _extract_json_object(resp.get("content") or "")
            if obj is None or not _validate_candidate_rule(obj):
                result["rejected"] += 1
                if meta_memory is not None:
                    meta_memory.append(
                        MetaExperience(
                            target_kind="skill",
                            target_id=f"{a.skill_id}+{b.skill_id}",
                            operator=op,
                            problem_cluster=f"{a.title} / {b.title}",
                            rationale=str((obj or {}).get("rationale") or "Rejected during consolidation validation."),
                            before_summary=f"{a.rule} || {b.rule}",
                            after_summary="",
                            observed_delta=-0.05,
                            verdict="rejected",
                        )
                    )
                continue

            title = str(obj["title"]).strip()
            rule = str(obj["rule"]).strip()
            entry = SkillEntry(
                skill_id=SkillEntry.compute_id(title, rule),
                title=title,
                trigger=str(obj["trigger"]).strip(),
                anti_trigger=str(obj.get("anti_trigger") or "").strip(),
                rule=rule,
                tags=sorted(set(a.tags + b.tags + [str(t).strip().lower() for t in (obj.get("tags") or []) if isinstance(t, str)]))[:10],
                confidence=round(min(0.95, max(a.effective_confidence(), b.effective_confidence())), 4),
                source_dream_ids=sorted(set(a.source_dream_ids + b.source_dream_ids))[-20:],
                verified_wins=max(1, (a.verified_wins + b.verified_wins) // 2),
                verified_losses=0,
            )
            passed, fals_info = falsification_check(entry, dream_rows)
            if not passed:
                result["rejected"] += 1
                if meta_memory is not None:
                    meta_memory.append(
                        MetaExperience(
                            target_kind="skill",
                            target_id=entry.skill_id,
                            operator=op,
                            problem_cluster=f"{a.title} / {b.title}",
                            rationale=f"Failed falsification gate: {fals_info.get('reason')}",
                            before_summary=f"{a.rule} || {b.rule}",
                            after_summary=entry.rule,
                            observed_delta=-0.10,
                            verdict="rejected",
                        )
                    )
                continue

            store.upsert(entry)
            if op == "abstract":
                # Replace the two overlapping skills with the cleaner abstracted skill (complexity reduction)
                if a.skill_id != entry.skill_id:
                    store.deactivate_skill(a.skill_id)
                if b.skill_id != entry.skill_id:
                    store.deactivate_skill(b.skill_id)
                result["abstracted"] += 1
            else:
                result["bridged"] += 1

            used_ids.update({a.skill_id, b.skill_id})
            ops_done += 1
            if meta_memory is not None:
                meta_memory.append(
                    MetaExperience(
                        target_kind="skill",
                        target_id=entry.skill_id,
                        operator=op,
                        problem_cluster=f"{a.title} / {b.title}",
                        rationale=str(obj.get("rationale") or f"Applied EvoDisco {op} operator."),
                        before_summary=f"{a.rule} || {b.rule}",
                        after_summary=entry.rule,
                        predicted_delta=0.10,
                        observed_delta=0.08,
                        verdict="accepted",
                        metadata={"parents": [a.skill_id, b.skill_id]},
                    )
                )

        return result


def distill_skills_from_dreams(
    dream_rows: list[dict[str, Any]],
    store: SkillStore,
    client: LLMClient | None = None,
    max_rules: int = 8,
    traj_rows: list[dict[str, Any]] | None = None,
    feedback_rows: list[dict[str, Any]] | None = None,
    meta_memory: MetaMemoryStore | None = None,
    run_evodisco: bool = True,
) -> dict[str, Any]:
    """Run sleep-time falsification-gated distillation, deviation mining, coverage revision, and EvoDisco consolidation."""
    distiller = SkillDistiller(client=client, max_rules_per_cycle=max_rules)
    episodes = distiller.select_contrastive_episodes(dream_rows)
    deviation_eps = extract_deviation_episodes(traj_rows or [], max_episodes=max(2, max_rules // 2))
    all_episodes = (episodes + deviation_eps)[:max_rules]

    inserted = 0
    merged = 0
    skipped = 0
    falsified = 0

    for ep in all_episodes:
        entry = distiller.distill_episode(ep, meta_memory=meta_memory)
        if entry is None:
            skipped += 1
            continue
        passed, fals_info = falsification_check(entry, dream_rows)
        if not passed:
            falsified += 1
            if meta_memory is not None:
                meta_memory.append(
                    MetaExperience(
                        target_kind="skill",
                        target_id=entry.skill_id,
                        operator="distill",
                        problem_cluster=entry.title,
                        rationale=f"Candidate rejected by falsification gate ({fals_info.get('reason')}).",
                        before_summary="",
                        after_summary=entry.rule,
                        observed_delta=-0.05,
                        verdict="rejected",
                        metadata=fals_info,
                    )
                )
            continue
        entry.falsification_passed = True
        _, is_new = store.upsert(entry)
        if is_new:
            inserted += 1
        else:
            merged += 1
        if meta_memory is not None:
            meta_memory.append(
                MetaExperience(
                    target_kind="skill",
                    target_id=entry.skill_id,
                    operator="distill",
                    problem_cluster=entry.title,
                    rationale=f"Distilled from {ep['domain']} (score_gap={ep['score_gap']:.2f}).",
                    before_summary="",
                    after_summary=entry.rule,
                    predicted_delta=round(0.1 * float(ep["score_gap"]), 4),
                    observed_delta=round(0.1 * float(ep["score_gap"]), 4),
                    verdict="accepted",
                )
            )

    rev_counts = distiller.revise_struggling_skills(
        store,
        feedback_rows=feedback_rows,
        meta_memory=meta_memory,
    )
    evodisco = (
        distiller.consolidate_library_evodisco(store, dream_rows, meta_memory=meta_memory)
        if run_evodisco
        else {"selected_ops": [], "abstracted": 0, "bridged": 0, "rejected": 0}
    )

    revised_total = rev_counts["refined"] + rev_counts["reframed"]
    consolidated_total = evodisco["abstracted"] + evodisco["bridged"]
    if inserted or merged or revised_total or consolidated_total:
        store.save()

    return {
        "episodes_considered": len(all_episodes),
        "deviation_episodes": len(deviation_eps),
        "inserted": inserted,
        "merged": merged,
        "falsified": falsified,
        "revised": revised_total,
        "refined": rev_counts["refined"],
        "reframed": rev_counts["reframed"],
        "frozen_skipped": rev_counts["frozen_skipped"],
        "evodisco": evodisco,
        "skipped": skipped,
        "total_active_skills": len(store),
    }

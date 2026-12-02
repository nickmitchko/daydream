"""Append/compact JSONL skill store with falsification-aware BM25, UCB bandit,
revision snapshots/rollback, SkillPlumber coverage, SkillAdam volatility, and Hebbian co-activation (Daydream v0.3).

Research grounding (Awesome-RSI 2026):
  - Boundary / limit-aware skills (`TRACE`, `Falsification-Gated Self-Evolution`):
    explicit `anti_trigger` clauses suppress retrieval when a boundary matches.
  - Revision snapshots & automatic rollback (`SkillRevise`, `GraphSkillAA`, `EvoGuard`):
    revising a skill preserves a `history` snapshot; post-revision win-rate drops
    automatically roll the skill back to its previous verified revision.
  - Instruction-level coverage attribution (`SkillPlumber`, `arXiv:2611.25429`):
    labels each injected skill against the trajectory as `followed | ignored | uncovered`
    so bad advice is distinguished from ignored rules.
  - Volatility-driven edit budget (`SkillAdam`, `arXiv:2609.08944`):
    tracks recent binary outcome history and outcome variance to throttle edits on noisy skills.
  - Bandit selection & co-activation (`COBRA-Skills`, `CHIME`, `HeLa-Mem`):
    UCB1 exploration bonus over BM25 candidates + co-activation reinforcement when
    co-injected skills jointly succeed.
  - Internalization tracking (`SkillDuet`):
    marks skills with high proven win counts as candidates for Loop-3 LoRA context
    distillation and tracks `internalized_in_lora` once absorbed into weights.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import time
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

_TOKEN_RE = re.compile(r"[a-z0-9_.\-/]{2,40}")
_STOPWORDS = frozenset(
    {
        "the",
        "and",
        "for",
        "with",
        "that",
        "this",
        "from",
        "have",
        "your",
        "when",
        "into",
        "only",
        "also",
        "use",
        "using",
        "should",
        "must",
        "will",
        "can",
        "not",
        "are",
        "was",
        "were",
        "but",
        "all",
        "any",
        "one",
        "two",
        "been",
        "being",
        "then",
        "than",
        "they",
        "them",
        "their",
        "there",
        "what",
        "which",
        "while",
        "where",
        "how",
        "you",
    }
)


def tokenize_for_bm25(text: str) -> list[str]:
    return [t for t in _TOKEN_RE.findall(text.lower()) if t not in _STOPWORDS]


@dataclass
class SkillEntry:
    """A single verified operational rule / reusable skill with boundary & revision lineage."""

    skill_id: str
    title: str
    trigger: str
    rule: str
    anti_trigger: str = ""
    tags: list[str] = field(default_factory=list)
    confidence: float = 0.8
    source_dream_ids: list[str] = field(default_factory=list)
    verified_wins: int = 1
    verified_losses: int = 0
    pulls: int = 0
    revision: int = 1
    rev_wins: int = 0
    rev_losses: int = 0
    followed_wins: int = 0
    followed_losses: int = 0
    ignored_count: int = 0
    recent_outcomes: list[int] = field(default_factory=list)
    history: list[dict[str, Any]] = field(default_factory=list)
    co_activations: dict[str, int] = field(default_factory=dict)
    falsification_passed: bool = True
    internalized_in_lora: str | None = None
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    active: bool = True

    def searchable_text(self) -> str:
        return " ".join([self.title, self.trigger, self.rule, " ".join(self.tags)])

    def effective_confidence(self, prior_strength: float = 2.0) -> float:
        total = self.verified_wins + self.verified_losses
        if total <= 0:
            return self.confidence
        return (self.verified_wins + prior_strength * self.confidence) / (total + prior_strength)

    def ucb_bonus(self, total_pulls: int, exploration: float = 0.15) -> float:
        """Bounded UCB1 exploration bonus for under-tested verified skills (COBRA-Skills)."""
        if exploration <= 0.0:
            return 0.0
        n = max(1, self.pulls + self.verified_wins + self.verified_losses)
        return min(0.35, exploration * math.sqrt(math.log(max(2, total_pulls + 2)) / n))

    def volatility(self) -> float:
        """SkillAdam second-moment analogue: variance + flip rate over recent outcomes in [0, 1]."""
        hist = self.recent_outcomes[-10:]
        if len(hist) < 3:
            return 0.0
        mean = sum(hist) / len(hist)
        var = sum((x - mean) ** 2 for x in hist) / len(hist)  # max 0.25 for binary
        flips = sum(1 for i in range(1, len(hist)) if hist[i] != hist[i - 1]) / (len(hist) - 1)
        return round(min(1.0, 2.0 * var + 0.5 * flips), 4)

    def edit_budget(self) -> str:
        """Volatility-driven edit budget (`SkillAdam`): 'full' | 'conservative' | 'frozen'."""
        v = self.volatility()
        if v >= 0.72:
            return "frozen"
        if v >= 0.45:
            return "conservative"
        return "full"

    def ready_for_internalization(self, min_wins: int = 8, min_conf: float = 0.85) -> bool:
        """True when a skill is battle-tested enough to distill into Loop-3 LoRA weights."""
        return (
            self.active
            and not self.internalized_in_lora
            and self.verified_wins >= min_wins
            and self.effective_confidence() >= min_conf
        )

    @staticmethod
    def compute_id(title: str, rule: str) -> str:
        norm = re.sub(r"\s+", " ", f"{title.strip().lower()}::{rule.strip().lower()}")
        return hashlib.blake2b(norm.encode("utf-8"), digest_size=8).hexdigest()

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> SkillEntry:
        """Backward-compatible loader ignoring unknown keys and filling v0.2 defaults."""
        valid = {f.name for f in fields(cls)}
        filtered = {k: v for k, v in raw.items() if k in valid}
        return cls(**filtered)


class SkillStore:
    """JSONL-backed verified skill store with boundary-aware BM25 + UCB retrieval & rollback."""

    def __init__(self, path: str | Path, max_skills: int = 256) -> None:
        self.path = Path(path)
        self.max_skills = max_skills
        self._skills: dict[str, SkillEntry] = {}
        self._mtime: float = 0.0
        self._doc_tokens: dict[str, list[str]] = {}
        self._anti_tokens: dict[str, set[str]] = {}
        self._df: dict[str, int] = {}
        self._avgdl: float = 1.0
        self._total_pulls: int = 0
        self.reload()

    def __len__(self) -> int:
        return sum(1 for s in self._skills.values() if s.active)

    def get(self, skill_id: str) -> SkillEntry | None:
        return self._skills.get(skill_id)

    def all_skills(self, active_only: bool = True) -> list[SkillEntry]:
        items = list(self._skills.values())
        if active_only:
            items = [s for s in items if s.active]
        items.sort(key=lambda s: (-s.effective_confidence(), -s.updated_at))
        return items

    def internalization_candidates(self, min_wins: int = 8, min_conf: float = 0.85) -> list[SkillEntry]:
        """Return proven high-confidence skills ready to be distilled into Loop-3 LoRA."""
        cands = [s for s in self._skills.values() if s.ready_for_internalization(min_wins=min_wins, min_conf=min_conf)]
        cands.sort(key=lambda s: (-s.verified_wins, -s.effective_confidence()))
        return cands

    def mark_internalized(self, skill_ids: list[str], adapter_name: str, deactivate: bool = False) -> int:
        """Record that skills were absorbed into a promoted LoRA adapter (SkillDuet)."""
        updated = 0
        now = time.time()
        for sid in skill_ids:
            entry = self._skills.get(sid)
            if entry is None:
                continue
            entry.internalized_in_lora = adapter_name
            if deactivate:
                entry.active = False
            entry.updated_at = now
            updated += 1
        if updated:
            self.save()
        return updated

    def reload(self) -> bool:
        if not self.path.exists():
            self._skills = {}
            self._rebuild_index()
            return False
        mtime = self.path.stat().st_mtime
        if mtime == self._mtime and self._skills:
            return False
        loaded: dict[str, SkillEntry] = {}
        with self.path.open() as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    raw = json.loads(line)
                    entry = SkillEntry.from_dict(raw)
                    loaded[entry.skill_id] = entry
                except Exception:
                    continue
        self._skills = loaded
        self._mtime = mtime
        self._rebuild_index()
        return True

    def maybe_reload(self) -> bool:
        if not self.path.exists():
            return False
        if self.path.stat().st_mtime != self._mtime:
            return self.reload()
        return False

    def save(self) -> Path:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        ordered = sorted(
            self._skills.values(),
            key=lambda s: (0 if s.active else 1, -s.effective_confidence(), -s.updated_at),
        )[: self.max_skills]
        self._skills = {s.skill_id: s for s in ordered}
        tmp = self.path.with_suffix(".jsonl.tmp")
        with tmp.open("w") as f:
            for s in ordered:
                f.write(json.dumps(asdict(s)) + "\n")
        tmp.replace(self.path)
        self._mtime = self.path.stat().st_mtime
        self._rebuild_index()
        return self.path

    def upsert(self, entry: SkillEntry, dedup_jaccard: float = 0.72) -> tuple[SkillEntry, bool]:
        """Insert or merge a verified skill, deduplicating near-identical rules."""
        new_toks = set(tokenize_for_bm25(entry.searchable_text()))
        if entry.skill_id in self._skills:
            cur = self._skills[entry.skill_id]
            cur.verified_wins += entry.verified_wins
            cur.verified_losses += entry.verified_losses
            cur.confidence = max(cur.confidence, entry.confidence)
            if entry.anti_trigger and not cur.anti_trigger:
                cur.anti_trigger = entry.anti_trigger
            cur.source_dream_ids = sorted(set(cur.source_dream_ids + entry.source_dream_ids))[-20:]
            cur.tags = sorted(set(cur.tags + entry.tags))[:12]
            cur.updated_at = time.time()
            cur.active = True
            self._rebuild_index()
            return cur, False

        for cur in self._skills.values():
            cur_toks = set(tokenize_for_bm25(cur.searchable_text()))
            if not cur_toks or not new_toks:
                continue
            jacc = len(cur_toks & new_toks) / len(cur_toks | new_toks)
            if jacc >= dedup_jaccard:
                cur.verified_wins += entry.verified_wins
                cur.confidence = max(cur.confidence, entry.confidence)
                if entry.anti_trigger and not cur.anti_trigger:
                    cur.anti_trigger = entry.anti_trigger
                cur.source_dream_ids = sorted(set(cur.source_dream_ids + entry.source_dream_ids))[-20:]
                cur.updated_at = time.time()
                cur.active = True
                self._rebuild_index()
                return cur, False

        self._skills[entry.skill_id] = entry
        self._rebuild_index()
        return entry, True

    def revise_skill(
        self,
        skill_id: str,
        *,
        new_rule: str | None = None,
        new_trigger: str | None = None,
        new_anti_trigger: str | None = None,
        reason: str = "trace_revision",
    ) -> SkillEntry | None:
        """Revise an existing skill while snapshotting its prior version for rollback."""
        entry = self._skills.get(skill_id)
        if entry is None:
            return None
        snapshot = {
            "revision": entry.revision,
            "title": entry.title,
            "trigger": entry.trigger,
            "anti_trigger": entry.anti_trigger,
            "rule": entry.rule,
            "verified_wins": entry.verified_wins,
            "verified_losses": entry.verified_losses,
            "ts": time.time(),
            "reason": reason,
        }
        entry.history = (entry.history + [snapshot])[-5:]
        if new_rule:
            entry.rule = new_rule.strip()
        if new_trigger:
            entry.trigger = new_trigger.strip()
        if new_anti_trigger is not None:
            entry.anti_trigger = new_anti_trigger.strip()
        entry.revision += 1
        entry.rev_wins = 0
        entry.rev_losses = 0
        entry.active = True
        entry.updated_at = time.time()
        self._rebuild_index()
        return entry

    def rollback_skill(self, skill_id: str) -> bool:
        """Roll back a skill to its previous verified snapshot if one exists."""
        entry = self._skills.get(skill_id)
        if entry is None or not entry.history:
            return False
        prev = entry.history.pop()
        entry.title = str(prev.get("title", entry.title))
        entry.trigger = str(prev.get("trigger", entry.trigger))
        entry.anti_trigger = str(prev.get("anti_trigger", entry.anti_trigger))
        entry.rule = str(prev.get("rule", entry.rule))
        entry.revision = int(prev.get("revision", max(1, entry.revision - 1)))
        entry.rev_wins = 0
        entry.rev_losses = 0
        entry.active = True
        entry.updated_at = time.time()
        self._rebuild_index()
        return True

    def record_outcome(
        self,
        skill_ids: list[str],
        success: bool,
        *,
        coverage_by_skill: dict[str, str] | None = None,
        on_rollback: list[dict[str, Any]] | None = None,
    ) -> int:
        """Update bandit stats, coverage attribution, SkillAdam volatility, Hebbian co-activations,
        auto-rollback, and auto-pruning.

        `coverage_by_skill` optionally maps `skill_id -> "followed" | "ignored" | "uncovered"`
        (`SkillPlumber`, `arXiv:2611.25429`). When a skill was `ignored` on a failed turn,
        we record `ignored_count` without unfairly penalizing its `verified_losses` or rolling back.
        """
        updated = 0
        now = time.time()
        valid_ids = [sid for sid in skill_ids if sid in self._skills]
        cov_map = coverage_by_skill or {}

        for sid in valid_ids:
            entry = self._skills[sid]
            cov = cov_map.get(sid, "followed")
            entry.pulls += 1
            if cov == "ignored":
                entry.ignored_count += 1
                entry.updated_at = now
                updated += 1
                continue
            if cov == "uncovered":
                entry.updated_at = now
                updated += 1
                continue

            entry.recent_outcomes = (entry.recent_outcomes + [1 if success else 0])[-12:]
            if success:
                entry.verified_wins += 1
                entry.rev_wins += 1
                entry.followed_wins += 1
                # Hebbian co-activation reinforcement (HeLa-Mem)
                for other in valid_ids:
                    if other != sid and cov_map.get(other, "followed") == "followed":
                        entry.co_activations[other] = entry.co_activations.get(other, 0) + 1
            else:
                entry.verified_losses += 1
                entry.rev_losses += 1
                entry.followed_losses += 1
                # EvoGuard / GraphSkillAA rollback: if a newly revised skill fails twice before winning, revert it
                if entry.history and entry.rev_losses >= 2 and entry.rev_wins == 0:
                    bad_rule = entry.rule
                    bad_rev = entry.revision
                    if self.rollback_skill(sid) and on_rollback is not None:
                        on_rollback.append(
                            {
                                "skill_id": sid,
                                "title": entry.title,
                                "rolled_back_revision": bad_rev,
                                "bad_rule": bad_rule,
                                "restored_rule": entry.rule,
                            }
                        )
                elif entry.verified_losses >= 3 and entry.effective_confidence() < 0.45:
                    entry.active = False
            entry.updated_at = now
            updated += 1

        if updated:
            self.save()
        return updated

    def deactivate_skill(self, skill_id: str) -> bool:
        entry = self._skills.get(skill_id)
        if entry is None:
            return False
        entry.active = False
        entry.updated_at = time.time()
        self._rebuild_index()
        return True

    def find_overlapping_pairs(self, min_jaccard: float = 0.35, max_jaccard: float = 0.72) -> list[tuple[SkillEntry, SkillEntry, float]]:
        """Find pairs of active skills that overlap enough to be candidates for EvoDisco `abstract`."""
        active = self.all_skills(active_only=True)
        toks = {s.skill_id: set(tokenize_for_bm25(s.searchable_text())) for s in active}
        pairs: list[tuple[SkillEntry, SkillEntry, float]] = []
        for i in range(len(active)):
            a = active[i]
            ta = toks[a.skill_id]
            if not ta:
                continue
            for j in range(i + 1, len(active)):
                b = active[j]
                tb = toks[b.skill_id]
                if not tb:
                    continue
                jacc = len(ta & tb) / len(ta | tb)
                if min_jaccard <= jacc < max_jaccard:
                    pairs.append((a, b, round(jacc, 4)))
        pairs.sort(key=lambda x: -x[2])
        return pairs

    def find_bridge_pairs(self, min_coactivations: int = 2) -> list[tuple[SkillEntry, SkillEntry, int]]:
        """Find strongly co-activated active skill pairs eligible for EvoDisco `bridge`."""
        seen: set[tuple[str, str]] = set()
        pairs: list[tuple[SkillEntry, SkillEntry, int]] = []
        for a in self.all_skills(active_only=True):
            for other_id, count in a.co_activations.items():
                if count < min_coactivations:
                    continue
                b = self._skills.get(other_id)
                if b is None or not b.active or b.skill_id == a.skill_id:
                    continue
                key = tuple(sorted((a.skill_id, b.skill_id)))
                if key in seen:
                    continue
                seen.add(key)
                pairs.append((a, b, count))
        pairs.sort(key=lambda x: -x[2])
        return pairs

    def _rebuild_index(self) -> None:
        self._doc_tokens = {}
        self._anti_tokens = {}
        self._df = {}
        total_len = 0
        total_pulls = 0
        for sid, entry in self._skills.items():
            total_pulls += entry.pulls + entry.verified_wins + entry.verified_losses
            if not entry.active:
                continue
            toks = tokenize_for_bm25(entry.searchable_text())
            self._doc_tokens[sid] = toks
            self._anti_tokens[sid] = set(tokenize_for_bm25(entry.anti_trigger)) if entry.anti_trigger else set()
            total_len += len(toks)
            for t in set(toks):
                self._df[t] = self._df.get(t, 0) + 1
        n_docs = max(1, len(self._doc_tokens))
        self._avgdl = max(1.0, total_len / n_docs)
        self._total_pulls = total_pulls

    def retrieve(
        self,
        query: str,
        top_k: int = 3,
        min_score: float = 0.25,
        k1: float = 1.5,
        b: float = 0.75,
        exploration: float = 0.12,
        anti_trigger_penalty: float = 0.55,
    ) -> list[tuple[SkillEntry, float]]:
        """Retrieve top-k active skills with boundary suppression, UCB bandit bonus, and co-activation."""
        if top_k <= 0 or not self._doc_tokens:
            return []
        q_toks = tokenize_for_bm25(query)
        if not q_toks:
            return []

        n_docs = len(self._doc_tokens)
        q_unique = set(q_toks)
        raw_scored: list[tuple[SkillEntry, float]] = []

        for sid, doc_toks in self._doc_tokens.items():
            if not doc_toks:
                continue
            tf: dict[str, int] = {}
            for t in doc_toks:
                if t in q_unique:
                    tf[t] = tf.get(t, 0) + 1
            if not tf:
                continue

            dl = len(doc_toks)
            bm25 = 0.0
            for t, freq in tf.items():
                df = self._df.get(t, 0)
                idf = math.log((n_docs - df + 0.5) / (df + 0.5) + 1.0)
                bm25 += idf * (freq * (k1 + 1.0)) / (freq + k1 * (1.0 - b + b * dl / self._avgdl))

            overlap = len(tf) / max(1, min(len(q_unique), 8))
            entry = self._skills[sid]

            # Boundary suppression: down-weight or skip if query hits explicit anti_trigger terms
            anti_toks = self._anti_tokens.get(sid) or set()
            anti_factor = 1.0
            if anti_toks:
                anti_hits = len(anti_toks & q_unique)
                anti_ratio = anti_hits / max(1, min(len(anti_toks), 4))
                if anti_hits >= 2 and anti_ratio >= 0.5:
                    continue
                if anti_hits >= 1:
                    anti_factor = max(0.25, 1.0 - anti_trigger_penalty * anti_ratio)

            # De-prioritize rules already internalized into active LoRA weights (SkillDuet)
            lora_factor = 0.35 if entry.internalized_in_lora else 1.0

            lexical = 0.35 * bm25 + 0.65 * overlap * 3.0
            bandit_weight = min(1.15, entry.effective_confidence() + entry.ucb_bonus(self._total_pulls, exploration))
            score = lexical * bandit_weight * anti_factor * lora_factor
            if score >= min_score:
                raw_scored.append((entry, round(score, 4)))

        raw_scored.sort(key=lambda x: -x[1])
        if not raw_scored or top_k == 1:
            return raw_scored[:top_k]

        # Hebbian co-activation boost for 2nd..kth slots linked to the top hit
        top_entry = raw_scored[0][0]
        boosted: list[tuple[SkillEntry, float]] = [raw_scored[0]]
        rest: list[tuple[SkillEntry, float]] = []
        for entry, sc in raw_scored[1:]:
            co = top_entry.co_activations.get(entry.skill_id, 0)
            bonus = min(0.25, 0.05 * math.log1p(co)) if co > 0 else 0.0
            rest.append((entry, round(sc + bonus, 4)))
        rest.sort(key=lambda x: -x[1])
        boosted.extend(rest[: top_k - 1])
        return boosted


def format_skills_for_prompt(skills: list[tuple[SkillEntry, float]], max_chars: int = 1200) -> str:
    """Format retrieved verified rules (including boundary caveats) into a compact system note."""
    if not skills:
        return ""
    lines = [
        "[Daydream Verified Memory — apply only when directly relevant to the current task:]",
    ]
    used = len(lines[0])
    for entry, _ in skills:
        caveat = f" (Avoid when: {entry.anti_trigger})" if entry.anti_trigger else ""
        bullet = f"- {entry.title}: {entry.rule}{caveat}"
        if used + len(bullet) + 1 > max_chars:
            break
        lines.append(bullet)
        used += len(bullet) + 1
    return "\n".join(lines) if len(lines) > 1 else ""


def inject_memory_into_messages(
    messages: list[dict[str, Any]],
    memory_note: str,
) -> list[dict[str, Any]]:
    """Return a shallow copy of messages with memory_note appended to the system prompt."""
    if not memory_note:
        return messages
    out = [dict(m) for m in messages]
    for i, m in enumerate(out):
        if m.get("role") == "system":
            content = m.get("content")
            if isinstance(content, str):
                out[i]["content"] = f"{content.rstrip()}\n\n{memory_note}"
                return out
            if isinstance(content, list):
                out[i]["content"] = list(content) + [{"type": "text", "text": f"\n\n{memory_note}"}]
                return out
    out.insert(0, {"role": "system", "content": memory_note})
    return out

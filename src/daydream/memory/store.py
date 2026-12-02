"""Append/compact JSONL skill store with lightweight BM25 lexical retrieval."""

from __future__ import annotations

import hashlib
import json
import math
import re
import time
from dataclasses import asdict, dataclass, field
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
    """A single verified operational rule / reusable skill."""

    skill_id: str
    title: str
    trigger: str
    rule: str
    tags: list[str] = field(default_factory=list)
    confidence: float = 0.8
    source_dream_ids: list[str] = field(default_factory=list)
    verified_wins: int = 1
    verified_losses: int = 0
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

    @staticmethod
    def compute_id(title: str, rule: str) -> str:
        norm = re.sub(r"\s+", " ", f"{title.strip().lower()}::{rule.strip().lower()}")
        return hashlib.blake2b(norm.encode("utf-8"), digest_size=8).hexdigest()


class SkillStore:
    """JSONL-backed verified skill store with fast in-memory BM25 retrieval."""

    def __init__(self, path: str | Path, max_skills: int = 256) -> None:
        self.path = Path(path)
        self.max_skills = max_skills
        self._skills: dict[str, SkillEntry] = {}
        self._mtime: float = 0.0
        self._doc_tokens: dict[str, list[str]] = {}
        self._df: dict[str, int] = {}
        self._avgdl: float = 1.0
        self.reload()

    def __len__(self) -> int:
        return sum(1 for s in self._skills.values() if s.active)

    def all_skills(self, active_only: bool = True) -> list[SkillEntry]:
        items = list(self._skills.values())
        if active_only:
            items = [s for s in items if s.active]
        items.sort(key=lambda s: (-s.effective_confidence(), -s.updated_at))
        return items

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
                    entry = SkillEntry(**raw)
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
        # Prune lowest-confidence inactive/excess entries if over capacity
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
                cur.source_dream_ids = sorted(set(cur.source_dream_ids + entry.source_dream_ids))[-20:]
                cur.updated_at = time.time()
                cur.active = True
                self._rebuild_index()
                return cur, False

        self._skills[entry.skill_id] = entry
        self._rebuild_index()
        return entry, True

    def record_outcome(self, skill_ids: list[str], success: bool) -> int:
        updated = 0
        now = time.time()
        for sid in skill_ids:
            entry = self._skills.get(sid)
            if entry is None:
                continue
            if success:
                entry.verified_wins += 1
            else:
                entry.verified_losses += 1
                if entry.verified_losses >= 3 and entry.effective_confidence() < 0.45:
                    entry.active = False
            entry.updated_at = now
            updated += 1
        if updated:
            self.save()
        return updated

    def _rebuild_index(self) -> None:
        self._doc_tokens = {}
        self._df = {}
        total_len = 0
        for sid, entry in self._skills.items():
            if not entry.active:
                continue
            toks = tokenize_for_bm25(entry.searchable_text())
            self._doc_tokens[sid] = toks
            total_len += len(toks)
            for t in set(toks):
                self._df[t] = self._df.get(t, 0) + 1
        n_docs = max(1, len(self._doc_tokens))
        self._avgdl = max(1.0, total_len / n_docs)

    def retrieve(
        self,
        query: str,
        top_k: int = 3,
        min_score: float = 0.25,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> list[tuple[SkillEntry, float]]:
        """Retrieve top-k active skills using length-normalized BM25 weighted by confidence."""
        if top_k <= 0 or not self._doc_tokens:
            return []
        q_toks = tokenize_for_bm25(query)
        if not q_toks:
            return []

        n_docs = len(self._doc_tokens)
        q_unique = set(q_toks)
        scored: list[tuple[SkillEntry, float]] = []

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

            # Normalize by query overlap density so thresholds stay stable as the store grows
            overlap = len(tf) / max(1, min(len(q_unique), 8))
            entry = self._skills[sid]
            score = (0.35 * bm25 + 0.65 * overlap * 3.0) * entry.effective_confidence()
            if score >= min_score:
                scored.append((entry, round(score, 4)))

        scored.sort(key=lambda x: -x[1])
        return scored[:top_k]


def format_skills_for_prompt(skills: list[tuple[SkillEntry, float]], max_chars: int = 1200) -> str:
    """Format retrieved verified rules into a compact, non-intrusive system note."""
    if not skills:
        return ""
    lines = [
        "[Daydream Verified Memory — apply only when directly relevant to the current task:]",
    ]
    used = len(lines[0])
    for entry, _ in skills:
        bullet = f"- {entry.title}: {entry.rule}"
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

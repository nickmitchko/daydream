"""Self-Improvement Memory (SIM), Hindsight Meta-Experience, & Plasticity Telemetry (Daydream v0.3).

Research grounding (Awesome-RSI 2026):
  - Self-Improvement Memory (`arXiv:2611.18856`) + Hindsight Meta-Experience Distillation
    (`HMED`, `arXiv:2610.07979`): persists *why* past skill/policy edits succeeded or failed
    (problem cluster, operator, rationale, predicted vs. observed delta, verdict) so future
    sleep cycles avoid repeating failed mutations and reuse high-signal edit patterns.
  - SkillAdam (`arXiv:2609.08944`): tracks per-skill outcome volatility (second-moment
    analogue) to compute an adaptive edit budget (`edit_budget`), preventing oscillation on
    noisy skills.
  - EvoDisco (`arXiv:2611.22102`): bandit selection over 4 semantic memory operators
    (`abstract`, `refine`, `bridge`, `reframe`) scored on post-edit utility regularized by
    library size complexity.
  - Agent Plasticity (`arXiv:2610.08902`): tracks how efficiently sleep consolidation
    converts dream tokens / experience into held-out performance & skill-confidence gains.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .store import tokenize_for_bm25

MEMORY_OPERATORS: tuple[str, ...] = ("abstract", "refine", "bridge", "reframe")


@dataclass
class MetaExperience:
    """Structured hindsight record of a single self-improvement edit attempt (SIM / HMED)."""

    ts: float = field(default_factory=time.time)
    target_kind: str = "skill"  # "skill" | "steering" | "lora"
    target_id: str = ""
    operator: str = "refine"  # abstract | refine | bridge | reframe | distill | retrain
    problem_cluster: str = ""
    rationale: str = ""
    before_summary: str = ""
    after_summary: str = ""
    predicted_delta: float = 0.0
    observed_delta: float = 0.0
    verdict: str = "pending"  # "accepted" | "rejected" | "rolled_back" | "pending"
    metadata: dict[str, Any] = field(default_factory=dict)


class MetaMemoryStore:
    """Append-only JSONL Self-Improvement Memory (SIM) + EvoDisco operator bandit."""

    def __init__(self, path: str | Path, max_records: int = 512) -> None:
        self.path = Path(path)
        self.max_records = max_records
        self._records: list[MetaExperience] = []
        self.reload()

    def __len__(self) -> int:
        return len(self._records)

    def reload(self) -> None:
        self._records = []
        if not self.path.exists():
            return
        with self.path.open() as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    raw = json.loads(line)
                    self._records.append(MetaExperience(**raw))
                except Exception:
                    continue
        if len(self._records) > self.max_records:
            self._records = self._records[-self.max_records :]

    def append(self, exp: MetaExperience) -> MetaExperience:
        self._records.append(exp)
        if len(self._records) > self.max_records:
            self._records = self._records[-self.max_records :]
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a") as f:
            f.write(json.dumps(asdict(exp)) + "\n")
        return exp

    def all_records(self) -> list[MetaExperience]:
        return list(self._records)

    def recent_for_context(
        self,
        query: str = "",
        target_id: str | None = None,
        limit: int = 4,
    ) -> list[MetaExperience]:
        """Retrieve the most relevant past edit outcomes (especially rejections/rollbacks) for prompt conditioning."""
        if not self._records:
            return []
        q_toks = set(tokenize_for_bm25(query))
        scored: list[tuple[float, MetaExperience]] = []
        for idx, rec in enumerate(self._records):
            score = 0.0
            if target_id and rec.target_id == target_id:
                score += 3.0
            if q_toks:
                rec_toks = set(tokenize_for_bm25(f"{rec.problem_cluster} {rec.rationale} {rec.before_summary}"))
                overlap = len(q_toks & rec_toks)
                if overlap:
                    score += overlap / max(1, min(len(q_toks), 6))
            # Slightly prefer failures/rollbacks so the optimizer remembers pitfalls
            if rec.verdict in ("rejected", "rolled_back"):
                score += 0.35
            # Recency tiebreaker
            score += 0.1 * (idx / max(1, len(self._records)))
            if score > 0.1 or not query:
                scored.append((score, rec))
        scored.sort(key=lambda kv: -kv[0])
        return [r for _, r in scored[:limit]]

    def format_hindsight_hints(
        self,
        query: str = "",
        target_id: str | None = None,
        limit: int = 4,
    ) -> str:
        """Render concise SIM hindsight notes to inject into distiller/reviser prompts."""
        recs = self.recent_for_context(query=query, target_id=target_id, limit=limit)
        if not recs:
            return ""
        lines = ["Prior self-improvement hindsight (avoid repeating rejected/rolled-back edits):"]
        for r in recs:
            lines.append(
                f"- [{r.verdict.upper()} | op={r.operator} | delta={r.observed_delta:+.3f}] "
                f"{r.problem_cluster}: {r.rationale[:140]}"
            )
        return "\n".join(lines)

    def operator_stats(self) -> dict[str, dict[str, Any]]:
        """Aggregate per-operator bandit statistics for EvoDisco strategy selection."""
        stats: dict[str, dict[str, Any]] = {
            op: {"pulls": 0, "accepted": 0, "rejected": 0, "mean_delta": 0.0}
            for op in MEMORY_OPERATORS
        }
        delta_sums: dict[str, float] = {op: 0.0 for op in MEMORY_OPERATORS}
        for rec in self._records:
            if rec.operator not in stats:
                continue
            s = stats[rec.operator]
            s["pulls"] += 1
            if rec.verdict == "accepted":
                s["accepted"] += 1
            elif rec.verdict in ("rejected", "rolled_back"):
                s["rejected"] += 1
            delta_sums[rec.operator] += float(rec.observed_delta)
        for op, s in stats.items():
            if s["pulls"] > 0:
                s["mean_delta"] = round(delta_sums[op] / s["pulls"], 4)
        return stats

    def rank_operators(
        self,
        *,
        eligible: list[str] | None = None,
        exploration: float = 0.25,
    ) -> list[tuple[str, float]]:
        """Rank EvoDisco memory operators using UCB1 over historical utility delta."""
        ops = [op for op in (eligible or list(MEMORY_OPERATORS)) if op in MEMORY_OPERATORS]
        if not ops:
            return []
        stats = self.operator_stats()
        total_pulls = sum(int(stats[op]["pulls"]) for op in ops)
        ranked: list[tuple[str, float]] = []
        for op in ops:
            s = stats[op]
            pulls = int(s["pulls"])
            if pulls == 0:
                # Optimistic exploration for untested operators
                ucb = 1.0 + exploration
            else:
                accept_rate = s["accepted"] / pulls
                mean_reward = 0.6 * accept_rate + 0.4 * max(-0.5, min(0.5, float(s["mean_delta"])))
                ucb = mean_reward + exploration * math.sqrt(math.log(max(2, total_pulls + 2)) / pulls)
            ranked.append((op, round(ucb, 4)))
        ranked.sort(key=lambda kv: -kv[1])
        return ranked


def compute_plasticity_metrics(
    history: list[dict[str, Any]],
    *,
    dream_tokens: int,
    heldout_score: float | None,
    active_skills: int,
    mean_skill_confidence: float,
    accepted_edits: int,
    rejected_edits: int,
) -> dict[str, Any]:
    """Compute Agent Plasticity (`arXiv:2610.08902`) telemetry across sleep cycles.

    Plasticity measures how efficiently experience (dream tokens spent) converts into
    held-out performance & skill-confidence gains rather than churning without progress.
    """
    prev = history[-1] if history else None
    prev_score = prev.get("heldout_score") if isinstance(prev, dict) else None
    prev_conf = float(prev.get("mean_skill_confidence", 0.0)) if isinstance(prev, dict) else 0.0

    delta_score = (
        round(float(heldout_score) - float(prev_score), 5)
        if heldout_score is not None and prev_score is not None
        else 0.0
    )
    delta_conf = round(mean_skill_confidence - prev_conf, 5) if prev is not None else 0.0
    tokens_k = max(0.1, dream_tokens / 1000.0)
    # Composite gain: heldout accuracy delta when steering ran, else skill-confidence gain
    primary_gain = delta_score if (heldout_score is not None and prev_score is not None) else delta_conf
    plasticity_per_1k_tokens = round(primary_gain / tokens_k, 5)

    total_edits = accepted_edits + rejected_edits
    edit_acceptance_rate = round(accepted_edits / total_edits, 4) if total_edits > 0 else 1.0

    # Rolling 5-cycle plasticity trend to surface saturation early
    recent_p = [
        float(h.get("plasticity_per_1k_tokens", 0.0))
        for h in history[-4:]
        if isinstance(h, dict) and "plasticity_per_1k_tokens" in h
    ] + [plasticity_per_1k_tokens]
    rolling_plasticity = round(sum(recent_p) / len(recent_p), 5)

    return {
        "ts": time.time(),
        "cycle": len(history) + 1,
        "dream_tokens": int(dream_tokens),
        "heldout_score": round(float(heldout_score), 4) if heldout_score is not None else None,
        "delta_heldout_score": delta_score,
        "active_skills": int(active_skills),
        "mean_skill_confidence": round(float(mean_skill_confidence), 4),
        "delta_skill_confidence": delta_conf,
        "accepted_edits": int(accepted_edits),
        "rejected_edits": int(rejected_edits),
        "edit_acceptance_rate": edit_acceptance_rate,
        "plasticity_per_1k_tokens": plasticity_per_1k_tokens,
        "rolling_plasticity_5": rolling_plasticity,
    }

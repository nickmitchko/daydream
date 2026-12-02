"""Unified three-timescale sleep consolidation cycle.

Each sleep cycle executes:
  1. Counterfactual Dreaming: samples high-uncertainty live trajectories and runs
     multi-effort counterfactual rollouts against the upstream LLM.
  2. Loop 1 (Steering Policy): retrains the GPU neural effort/tool/risk policy on
     base + accumulated dream data, calibrates thresholds, and promotes atomically
     only if the strict held-out Pareto gate passes.
  3. Loop 2 (Verified Memory): distills generalizable operational rules from high-contrast
     dreams and admits validated skills into the BM25 skill store.
  4. Loop 3 (Verifier-Gated LoRA): compiles strictly verified winning pairs into a
     deduplicated SFT JSONL dataset ready for gated LoRA training & hot-swap.
"""

from __future__ import annotations

import json
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from ..config import DaydreamPaths, resolve_device
from ..lora.adapter import run_nightly_lora_cycle
from ..lora.dataset import build_verified_sft_dataset
from ..memory.distiller import distill_skills_from_dreams
from ..memory.meta import MetaExperience, MetaMemoryStore, compute_plasticity_metrics
from ..memory.store import SkillStore
from ..steering.features import ACTION_NAMES
from ..steering.model import SteeringConfig, load_policy, save_policy
from ..steering.oracle import LLMClient, select_pareto_effort
from ..steering.trainer import (
    calibrate_risk_thresholds,
    check_promotion_gate,
    evaluate_policy_on_oracle,
    load_oracle_examples,
    load_supervised_examples,
    train_steering_policy,
)


@dataclass
class SleepConfig:
    upstream_url: str = "http://localhost:8000/v1"
    model_name: str = "default"
    api_key: str | None = None
    device: str = "auto"
    base_oracle_jsonl: Path | None = None
    tool_corpus_jsonl: Path | None = None
    reasoning_corpus_jsonl: Path | None = None
    max_dreams: int = 16
    min_new_dreams_for_retrain: int = 8
    epochs: int = 16
    batch_size: int = 64
    lr: float = 2e-3
    seed: int = 42
    distill_memory: bool = True
    max_memory_rules: int = 8
    compile_lora_dataset: bool = True
    lora_min_score: float = 0.90
    lora_anchor_ratio: float = 0.25
    lora_context_distill_skills: bool = True
    lora_base_model: str | None = None
    lora_auto_train: bool = False
    dry_run: bool = False


class SleepConsolidator:
    """Orchestrates a single sleep consolidation cycle across Loops 1, 2, and 3."""

    def __init__(self, paths: DaydreamPaths, cfg: SleepConfig) -> None:
        self.paths = paths
        self.cfg = cfg
        self.device = resolve_device(cfg.device)
        self.client = LLMClient(
            base_url=cfg.upstream_url,
            model=cfg.model_name,
            api_key=cfg.api_key,
        )

    def _load_jsonl(self, path: Path | None) -> list[dict[str, Any]]:
        if path is None or not path.exists():
            return []
        rows: list[dict[str, Any]] = []
        with path.open() as f:
            for line in f:
                if line.strip():
                    try:
                        rows.append(json.loads(line))
                    except Exception:
                        continue
        return rows

    def _select_live_dream_candidates(self) -> list[dict[str, Any]]:
        traj_rows = self._load_jsonl(self.paths.traj_log)
        existing_dreams = self._load_jsonl(self.paths.dreams_jsonl)
        dreamed_ids = {str(r.get("id")) for r in existing_dreams}

        candidates = [
            r
            for r in traj_rows
            if r.get("dream_candidate")
            and r.get("messages")
            and f"live:{r.get('request_id')}" not in dreamed_ids
        ]
        candidates.sort(key=lambda r: -float(r.get("entropy", 0.0)))
        return candidates[: self.cfg.max_dreams]

    def _run_live_dreams(self, candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Counterfactually evaluate high-uncertainty live trajectories across effort arms."""
        if not candidates or self.cfg.dry_run:
            return []

        assert self.paths.dreams_jsonl is not None
        self.paths.dreams_jsonl.parent.mkdir(parents=True, exist_ok=True)
        new_dreams: list[dict[str, Any]] = []

        for traj in candidates:
            req_id = str(traj.get("request_id") or int(time.time() * 1000))
            msgs = traj["messages"]
            tools = traj.get("tools")
            arm_out: dict[str, dict[str, Any]] = {}

            # Run xhigh as self-consistency anchor, then compare cheaper arms against it
            for arm in ACTION_NAMES:
                resp = self.client.query(msgs, effort=arm, tools=tools, max_tokens=1024, temperature=0.0)
                arm_out[arm] = resp

            ref = arm_out.get("xhigh") or {}
            ref_has_tc = bool(ref.get("tool_calls"))
            ref_tool = (
                (ref["tool_calls"][0].get("function") or {}).get("name")
                if ref_has_tc
                else None
            )
            ref_content = (ref.get("content") or "").strip()

            for arm, resp in arm_out.items():
                if resp.get("error"):
                    resp["score"] = 0.0
                    continue
                if arm == "xhigh":
                    resp["score"] = 1.0 if (ref_has_tc or len(ref_content) >= 8) else 0.0
                elif ref_has_tc:
                    tcs = resp.get("tool_calls") or []
                    pred_tool = (tcs[0].get("function") or {}).get("name") if tcs else None
                    resp["score"] = 1.0 if (pred_tool == ref_tool and pred_tool) else 0.0
                else:
                    # Conservative agreement proxy when no external verifier is attached yet
                    c = (resp.get("content") or "").strip()
                    if not c or resp.get("tool_calls"):
                        resp["score"] = 0.0
                    else:
                        ref_words = set(ref_content.lower().split())
                        cand_words = set(c.lower().split())
                        overlap = len(ref_words & cand_words) / max(1, min(len(ref_words), len(cand_words)))
                        resp["score"] = 1.0 if overlap >= 0.55 else round(overlap, 3)

                resp.pop("reasoning", None)
                resp["content"] = (resp.get("content") or "")[:600]

            best_effort, nothink_risky = select_pareto_effort(arm_out)
            row = {
                "id": f"live:{req_id}",
                "split": "train",
                "domain": "live_tool" if tools else "live_chat",
                "task_type": "tool" if tools else "chat",
                "messages": msgs,
                "has_tools_schema": bool(tools),
                "has_tool_call": ref_has_tc,
                "expected_tool_name": ref_tool,
                "arms": arm_out,
                "oracle_effort": best_effort,
                "nothink_risky": nothink_risky,
                "ts": time.time(),
            }
            new_dreams.append(row)
            with self.paths.dreams_jsonl.open("a") as f:
                f.write(json.dumps(row) + "\n")

        return new_dreams

    def _consolidate_steering(self, new_dreams_count: int) -> dict[str, Any]:
        assert self.paths.policy_ckpt is not None
        assert self.paths.dreams_jsonl is not None

        oracle_examples = []
        oracle_raw = []
        if self.cfg.base_oracle_jsonl and Path(self.cfg.base_oracle_jsonl).exists():
            ex, raw = load_oracle_examples(self.cfg.base_oracle_jsonl)
            oracle_examples.extend(ex)
            oracle_raw.extend(raw)

        if self.paths.dreams_jsonl.exists():
            ex_d, raw_d = load_oracle_examples(self.paths.dreams_jsonl)
            oracle_examples.extend(ex_d)
            oracle_raw.extend(raw_d)

        if not oracle_raw:
            return {"status": "skipped", "reason": "no_oracle_or_dream_rows"}

        if (
            self.paths.policy_ckpt.exists()
            and new_dreams_count < self.cfg.min_new_dreams_for_retrain
            and not self.cfg.dry_run
        ):
            return {
                "status": "skipped",
                "reason": f"new_dreams={new_dreams_count} < min_new_dreams={self.cfg.min_new_dreams_for_retrain}",
                "total_oracle_rows": len(oracle_raw),
            }

        rng = random.Random(self.cfg.seed)
        train_ex = [ex for ex, raw in zip(oracle_examples, oracle_raw, strict=False) if raw.get("split") != "val"]
        val_raw = [raw for raw in oracle_raw if raw.get("split") == "val"]
        if not val_raw:
            idxs = list(range(len(oracle_raw)))
            rng.shuffle(idxs)
            cut = max(1, int(0.2 * len(idxs)))
            val_set = set(idxs[:cut])
            val_raw = [oracle_raw[i] for i in val_set]
            train_ex = [oracle_examples[i] for i in range(len(oracle_examples)) if i not in val_set]

        cal_cut = max(1, len(val_raw) // 2)
        cal_rows = val_raw[:cal_cut]
        eval_rows = val_raw[cal_cut:] or val_raw

        sup = load_supervised_examples(
            tool_jsonl=self.cfg.tool_corpus_jsonl,
            reasoning_jsonl=self.cfg.reasoning_corpus_jsonl,
        )
        rng.shuffle(sup)
        tool_val_cut = min(200, len(sup) // 5)
        tool_val = sup[:tool_val_cut]
        tool_train = sup[tool_val_cut:]

        incumbent_eval = None
        next_gen = 1
        if self.paths.policy_ckpt.exists():
            inc_model, _ = load_policy(self.paths.policy_ckpt, device=self.device)
            incumbent_eval = evaluate_policy_on_oracle(inc_model, eval_rows, device=self.device)
            next_gen = inc_model.cfg.generation + 1

        if self.cfg.dry_run:
            return {
                "status": "dry_run",
                "device": self.device,
                "n_train": len(train_ex) + len(tool_train),
                "n_eval": len(eval_rows),
                "incumbent_eval": incumbent_eval,
            }

        cfg = SteeringConfig(generation=next_gen)
        cand_model, train_info = train_steering_policy(
            train_examples=train_ex + tool_train,
            oracle_val_rows=cal_rows,
            tool_val_examples=tool_val,
            cfg=cfg,
            epochs=self.cfg.epochs,
            batch_size=self.cfg.batch_size,
            lr=self.cfg.lr,
            seed=self.cfg.seed,
            device=self.device,
        )
        calibrate_risk_thresholds(cand_model, cal_rows, device=self.device)
        cand_eval = evaluate_policy_on_oracle(cand_model, eval_rows, device=self.device)
        promoted, reasons = check_promotion_gate(
            cand_eval,
            incumbent_eval,
            candidate_tool_eval=train_info.get("tool_val") or None,
        )

        if promoted or not self.paths.policy_ckpt.exists():
            save_policy(
                cand_model,
                self.paths.policy_ckpt,
                metrics={"eval": cand_eval, "train": train_info},
            )
            status = "promoted"
        else:
            status = "rejected"

        return {
            "status": status,
            "generation": next_gen,
            "device": self.device,
            "reasons": reasons,
            "candidate_eval": cand_eval,
            "incumbent_eval": incumbent_eval,
        }

    def run_cycle(self) -> dict[str, Any]:
        t0 = time.perf_counter()
        candidates = self._select_live_dream_candidates()
        new_dreams = self._run_live_dreams(candidates)

        steering_report = self._consolidate_steering(len(new_dreams))

        meta_memory: MetaMemoryStore | None = (
            MetaMemoryStore(self.paths.meta_memory) if self.paths.meta_memory is not None else None
        )
        if meta_memory is not None and steering_report.get("status") in ("promoted", "rejected"):
            cand_acc = float((steering_report.get("candidate_eval") or {}).get("accuracy", 0.0))
            inc_acc = float((steering_report.get("incumbent_eval") or {}).get("accuracy", cand_acc))
            meta_memory.append(
                MetaExperience(
                    target_kind="steering",
                    target_id=f"gen-{steering_report.get('generation')}",
                    operator="retrain",
                    problem_cluster="steering_policy_consolidation",
                    rationale="; ".join(steering_report.get("reasons") or ["passed promotion gate"]),
                    before_summary=f"incumbent_acc={inc_acc:.4f}",
                    after_summary=f"candidate_acc={cand_acc:.4f}",
                    predicted_delta=0.01,
                    observed_delta=round(cand_acc - inc_acc, 4),
                    verdict="accepted" if steering_report["status"] == "promoted" else "rejected",
                )
            )

        all_dreams = self._load_jsonl(self.paths.dreams_jsonl)
        if self.cfg.base_oracle_jsonl and Path(self.cfg.base_oracle_jsonl).exists():
            all_dreams = self._load_jsonl(self.cfg.base_oracle_jsonl) + all_dreams

        memory_report: dict[str, Any] = {"status": "disabled"}
        store: SkillStore | None = None
        if self.cfg.distill_memory and self.paths.memory_store is not None:
            store = SkillStore(self.paths.memory_store)
            if self.cfg.dry_run:
                memory_report = {
                    "status": "dry_run",
                    "existing_skills": len(store),
                    "available_dreams": len(all_dreams),
                    "internalization_candidates": len(store.internalization_candidates()),
                    "meta_memory_records": len(meta_memory) if meta_memory is not None else 0,
                }
            else:
                traj_rows = self._load_jsonl(self.paths.traj_log)
                fb_rows = self._load_jsonl(self.paths.feedback_jsonl)
                memory_report = distill_skills_from_dreams(
                    all_dreams,
                    store=store,
                    client=self.client,
                    max_rules=self.cfg.max_memory_rules,
                    traj_rows=traj_rows,
                    feedback_rows=fb_rows,
                    meta_memory=meta_memory,
                )
                memory_report["internalization_candidates"] = len(store.internalization_candidates())
                memory_report["meta_memory_records"] = len(meta_memory) if meta_memory is not None else 0
                if meta_memory is not None:
                    memory_report["operator_stats"] = meta_memory.operator_stats()

        lora_report: dict[str, Any] = {"status": "disabled"}
        if self.cfg.compile_lora_dataset and self.paths.lora_dataset is not None:
            lora_report = build_verified_sft_dataset(
                dream_jsonl=self.paths.dreams_jsonl,
                out_jsonl=self.paths.lora_dataset,
                feedback_jsonl=self.paths.feedback_jsonl,
                anchor_jsonl=self.paths.lora_anchor,
                min_score=self.cfg.lora_min_score,
                anchor_ratio=self.cfg.lora_anchor_ratio,
                context_distill_skills=self.cfg.lora_context_distill_skills,
            )

        lora_train_report: dict[str, Any] = {"status": "disabled"}
        if (
            self.cfg.lora_auto_train
            and self.cfg.lora_base_model
            and self.paths.lora_dataset is not None
            and self.paths.lora_dir is not None
        ):
            lora_train_report = run_nightly_lora_cycle(
                base_model=self.cfg.lora_base_model,
                dataset_jsonl=self.paths.lora_dataset,
                lora_root=self.paths.lora_dir,
                upstream_url=self.cfg.upstream_url,
                dry_run=self.cfg.dry_run,
            )

        # Agent Plasticity telemetry (`arXiv:2610.08902`)
        dream_tokens = 0
        for d in new_dreams:
            for arm_info in (d.get("arms") or {}).values():
                if isinstance(arm_info, dict):
                    dream_tokens += int(arm_info.get("completion_tokens", 0) or 0)
        active_skills_list = store.all_skills(active_only=True) if store is not None else []
        mean_skill_conf = (
            sum(s.effective_confidence() for s in active_skills_list) / len(active_skills_list)
            if active_skills_list
            else 0.0
        )
        heldout_score = None
        if isinstance(steering_report.get("candidate_eval"), dict) and "accuracy" in steering_report["candidate_eval"]:
            heldout_score = float(steering_report["candidate_eval"]["accuracy"])
        elif isinstance(steering_report.get("incumbent_eval"), dict) and "accuracy" in steering_report["incumbent_eval"]:
            heldout_score = float(steering_report["incumbent_eval"]["accuracy"])

        evodisco_rep = memory_report.get("evodisco") if isinstance(memory_report.get("evodisco"), dict) else {}
        accepted_edits = (
            int(memory_report.get("inserted", 0) or 0)
            + int(memory_report.get("revised", 0) or 0)
            + int(evodisco_rep.get("abstracted", 0) or 0)
            + int(evodisco_rep.get("bridged", 0) or 0)
            + (1 if steering_report.get("status") == "promoted" else 0)
        )
        rejected_edits = (
            int(memory_report.get("falsified", 0) or 0)
            + int(memory_report.get("frozen_skipped", 0) or 0)
            + int(evodisco_rep.get("rejected", 0) or 0)
            + (1 if steering_report.get("status") == "rejected" else 0)
        )

        plasticity_history = self._load_jsonl(self.paths.plasticity_log)
        plasticity = compute_plasticity_metrics(
            plasticity_history,
            dream_tokens=dream_tokens,
            heldout_score=heldout_score,
            active_skills=len(active_skills_list),
            mean_skill_confidence=mean_skill_conf,
            accepted_edits=accepted_edits,
            rejected_edits=rejected_edits,
        )
        if not self.cfg.dry_run and self.paths.plasticity_log is not None:
            self.paths.plasticity_log.parent.mkdir(parents=True, exist_ok=True)
            with self.paths.plasticity_log.open("a") as f:
                f.write(json.dumps(plasticity) + "\n")

        report = {
            "ts": time.time(),
            "elapsed_s": round(time.perf_counter() - t0, 3),
            "device": self.device,
            "config": {k: str(v) if isinstance(v, Path) else v for k, v in asdict(self.cfg).items()},
            "dreaming": {
                "candidates_found": len(candidates),
                "new_dreams_recorded": len(new_dreams),
                "dream_tokens": dream_tokens,
            },
            "steering": steering_report,
            "memory": memory_report,
            "lora_dataset": lora_report,
            "lora_training": lora_train_report,
            "plasticity": plasticity,
        }

        report_path = self.paths.state_dir / "sleep_last_report.json"
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, indent=2) + "\n")
        return report

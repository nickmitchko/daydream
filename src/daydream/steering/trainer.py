"""Multi-task training, risk-threshold calibration, and strict promotion gating."""

from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .features import (
    ACTION_NAMES,
    ACTION_TO_ID,
    TOOL_TO_ID,
    canonical_tool_family,
    extract_features,
)
from .model import SteeringConfig, SteeringPolicy
from .oracle import STANDARD_AGENT_TOOLS


@dataclass
class TrainingExample:
    token_ids: list[int]
    struct: list[float]
    effort_id: int
    effort_weight: float
    has_tool: float
    tool_family_id: int
    risk_label: float
    risk_weight: float
    source: str


def load_supervised_examples(
    tool_jsonl: str | Path | None = None,
    reasoning_jsonl: str | Path | None = None,
    vocab_buckets: int = 16384,
    max_len: int = 256,
    max_tool_rows: int | None = None,
) -> list[TrainingExample]:
    rows: list[TrainingExample] = []

    if tool_jsonl is not None and Path(tool_jsonl).exists():
        with Path(tool_jsonl).open() as f:
            for i, line in enumerate(f):
                if max_tool_rows is not None and i >= max_tool_rows:
                    break
                if not line.strip():
                    continue
                r = json.loads(line)
                msgs = r["messages"]
                has_tool = bool(r.get("has_tool_call"))
                t = r.get("tool")
                tname = t[0] if (has_tool and isinstance(t, list) and t) else None
                fam_id = TOOL_TO_ID[canonical_tool_family(tname)]
                tok_ids, struct, _ = extract_features(
                    msgs, tools=STANDARD_AGENT_TOOLS, vocab_buckets=vocab_buckets, max_len=max_len
                )
                last_is_tr = struct[5] > 0.5
                last_err = struct[14] > 0.5
                if has_tool and last_is_tr and not last_err and tname in ("Read", "Bash"):
                    effort_id, risk_label = ACTION_TO_ID["nothink"], 0.0
                elif has_tool:
                    effort_id, risk_label = ACTION_TO_ID["low"], 0.35
                else:
                    effort_id = ACTION_TO_ID["medium"] if struct[18] > 0.0 else ACTION_TO_ID["low"]
                    risk_label = 0.55 if struct[18] > 0.0 else 0.25

                rows.append(
                    TrainingExample(
                        token_ids=tok_ids,
                        struct=struct,
                        effort_id=effort_id,
                        effort_weight=0.15,
                        has_tool=1.0 if has_tool else 0.0,
                        tool_family_id=fam_id,
                        risk_label=risk_label,
                        risk_weight=0.15,
                        source="tool_corpus",
                    )
                )

    if reasoning_jsonl is not None and Path(reasoning_jsonl).exists():
        with Path(reasoning_jsonl).open() as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                q = str(r.get("question") or "")
                if not q:
                    continue
                rtoks = int(r.get("reasoning_tokens") or 0)
                msgs = [{"role": "user", "content": q}]
                tok_ids, struct, _ = extract_features(
                    msgs, tools=None, vocab_buckets=vocab_buckets, max_len=max_len
                )
                if rtoks < 180:
                    eff, risk = ACTION_TO_ID["low"], 0.45
                elif rtoks < 700:
                    eff, risk = ACTION_TO_ID["medium"], 0.80
                else:
                    eff, risk = ACTION_TO_ID["xhigh"], 0.95
                rows.append(
                    TrainingExample(
                        token_ids=tok_ids,
                        struct=struct,
                        effort_id=eff,
                        effort_weight=0.45,
                        has_tool=0.0,
                        tool_family_id=TOOL_TO_ID["None"],
                        risk_label=risk,
                        risk_weight=0.45,
                        source="reasoning_corpus",
                    )
                )
    return rows


def load_oracle_examples(
    oracle_jsonl: str | Path,
    vocab_buckets: int = 16384,
    max_len: int = 256,
    effort_weight: float = 3.0,
    risk_weight: float = 3.0,
) -> tuple[list[TrainingExample], list[dict[str, Any]]]:
    examples: list[TrainingExample] = []
    raw_rows: list[dict[str, Any]] = []
    with Path(oracle_jsonl).open() as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            raw_rows.append(r)
            tools = STANDARD_AGENT_TOOLS if r.get("has_tools_schema") else None
            tok_ids, struct, _ = extract_features(
                r["messages"], tools=tools, vocab_buckets=vocab_buckets, max_len=max_len
            )
            examples.append(
                TrainingExample(
                    token_ids=tok_ids,
                    struct=struct,
                    effort_id=ACTION_TO_ID[r["oracle_effort"]],
                    effort_weight=effort_weight,
                    has_tool=1.0 if r.get("has_tool_call") else 0.0,
                    tool_family_id=TOOL_TO_ID[canonical_tool_family(r.get("expected_tool_name"))],
                    risk_label=1.0 if r.get("nothink_risky") else 0.0,
                    risk_weight=risk_weight,
                    source=f"oracle:{r.get('domain', 'live')}",
                )
            )
    return examples, raw_rows


def _collate(batch: list[TrainingExample], max_len: int, device: torch.device) -> dict[str, torch.Tensor]:
    bsz = len(batch)
    seq_len = min(max_len, max(len(x.token_ids) for x in batch))
    tok = torch.zeros((bsz, seq_len), dtype=torch.long)
    for i, x in enumerate(batch):
        ids = x.token_ids[:seq_len]
        tok[i, : len(ids)] = torch.tensor(ids, dtype=torch.long)
    return {
        "token_ids": tok.to(device),
        "struct": torch.tensor([x.struct for x in batch], dtype=torch.float32, device=device),
        "effort_id": torch.tensor([x.effort_id for x in batch], dtype=torch.long, device=device),
        "effort_w": torch.tensor([x.effort_weight for x in batch], dtype=torch.float32, device=device),
        "has_tool": torch.tensor([x.has_tool for x in batch], dtype=torch.float32, device=device),
        "tool_fam": torch.tensor([x.tool_family_id for x in batch], dtype=torch.long, device=device),
        "risk": torch.tensor([x.risk_label for x in batch], dtype=torch.float32, device=device),
        "risk_w": torch.tensor([x.risk_weight for x in batch], dtype=torch.float32, device=device),
    }


def _compute_auroc(labels: list[float], scores: list[float]) -> float:
    pairs = sorted(zip(scores, labels, strict=False), key=lambda x: -x[0])
    n_pos = sum(1 for _, y in pairs if y >= 0.5)
    n_neg = len(pairs) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5
    tp = fp = prev_tp = prev_fp = 0
    auc = 0.0
    for _, y in pairs:
        if y >= 0.5:
            tp += 1
        else:
            fp += 1
            auc += (fp - prev_fp) * (tp + prev_tp) / 2.0
            prev_tp, prev_fp = tp, fp
    return auc / (n_pos * n_neg)


@torch.no_grad()
def evaluate_policy_on_oracle(
    model: SteeringPolicy,
    oracle_rows: list[dict[str, Any]],
    device: str | torch.device = "cpu",
) -> dict[str, Any]:
    model.eval()
    dev = torch.device(device)
    model.to(dev)

    routed_scores: list[float] = []
    routed_walls: list[float] = []
    routed_comp_toks: list[int] = []
    action_counts: dict[str, int] = {a: 0 for a in ACTION_NAMES}
    by_domain: dict[str, dict[str, Any]] = {}
    risk_labels: list[float] = []
    risk_preds: list[float] = []
    tool_labels: list[float] = []
    tool_preds: list[float] = []

    arm_totals: dict[str, dict[str, float]] = {
        a: {"score_sum": 0.0, "wall_sum": 0.0, "comp_sum": 0.0, "n": 0.0} for a in ACTION_NAMES
    }
    oracle_score_sum = oracle_wall_sum = oracle_comp_sum = 0.0

    for row in oracle_rows:
        tools = STANDARD_AGENT_TOOLS if row.get("has_tools_schema") else None
        dec = model.decide(row["messages"], tools=tools, device=dev)
        chosen = dec["action"]
        action_counts[chosen] += 1

        arms = row["arms"]
        arm_res = arms[chosen]
        sc = float(arm_res["score"])
        wl = float(arm_res["wall_s"])
        ct = int(arm_res.get("completion_tokens", 0))
        routed_scores.append(sc)
        routed_walls.append(wl)
        routed_comp_toks.append(ct)

        risk_labels.append(1.0 if row.get("nothink_risky") else 0.0)
        risk_preds.append(dec["p_risk"])
        tool_labels.append(1.0 if row.get("has_tool_call") else 0.0)
        tool_preds.append(dec["p_tool"])

        dom = str(row.get("domain", "unknown"))
        d = by_domain.setdefault(
            dom,
            {
                "n": 0,
                "routed_score": 0.0,
                "routed_wall": 0.0,
                "xhigh_score": 0.0,
                "xhigh_wall": 0.0,
                "actions": {a: 0 for a in ACTION_NAMES},
            },
        )
        d["n"] += 1
        d["routed_score"] += sc
        d["routed_wall"] += wl
        d["xhigh_score"] += float(arms["xhigh"]["score"])
        d["xhigh_wall"] += float(arms["xhigh"]["wall_s"])
        d["actions"][chosen] += 1

        for a in ACTION_NAMES:
            if a in arms:
                arm_totals[a]["score_sum"] += float(arms[a]["score"])
                arm_totals[a]["wall_sum"] += float(arms[a]["wall_s"])
                arm_totals[a]["comp_sum"] += float(arms[a].get("completion_tokens", 0))
                arm_totals[a]["n"] += 1.0

        oe = row["oracle_effort"]
        oracle_score_sum += float(arms[oe]["score"])
        oracle_wall_sum += float(arms[oe]["wall_s"])
        oracle_comp_sum += float(arms[oe].get("completion_tokens", 0))

    n = max(1, len(oracle_rows))
    baselines = {
        a: {
            "accuracy": arm_totals[a]["score_sum"] / max(1.0, arm_totals[a]["n"]),
            "mean_wall_s": arm_totals[a]["wall_sum"] / max(1.0, arm_totals[a]["n"]),
            "mean_comp_tokens": arm_totals[a]["comp_sum"] / max(1.0, arm_totals[a]["n"]),
        }
        for a in ACTION_NAMES
    }
    routed_acc = sum(routed_scores) / n
    routed_wall = sum(routed_walls) / n
    routed_comp = sum(routed_comp_toks) / n
    xhigh_wall = baselines["xhigh"]["mean_wall_s"]
    xhigh_acc = baselines["xhigh"]["accuracy"]
    xhigh_comp = baselines["xhigh"]["mean_comp_tokens"]

    return {
        "n": len(oracle_rows),
        "routed": {
            "accuracy": routed_acc,
            "mean_wall_s": routed_wall,
            "mean_comp_tokens": routed_comp,
            "wall_savings_vs_xhigh": (xhigh_wall - routed_wall) / max(1e-6, xhigh_wall),
            "token_savings_vs_xhigh": (xhigh_comp - routed_comp) / max(1e-6, xhigh_comp),
            "acc_delta_vs_xhigh": routed_acc - xhigh_acc,
            "action_counts": action_counts,
        },
        "oracle_upper_bound": {
            "accuracy": oracle_score_sum / n,
            "mean_wall_s": oracle_wall_sum / n,
            "mean_comp_tokens": oracle_comp_sum / n,
            "wall_savings_vs_xhigh": (xhigh_wall - oracle_wall_sum / n) / max(1e-6, xhigh_wall),
            "token_savings_vs_xhigh": (xhigh_comp - oracle_comp_sum / n) / max(1e-6, xhigh_comp),
        },
        "baselines": baselines,
        "risk_auroc": _compute_auroc(risk_labels, risk_preds),
        "tool_auroc": _compute_auroc(tool_labels, tool_preds),
        "by_domain": {
            dom: {
                "n": v["n"],
                "routed_acc": v["routed_score"] / v["n"],
                "xhigh_acc": v["xhigh_score"] / v["n"],
                "routed_wall_s": v["routed_wall"] / v["n"],
                "xhigh_wall_s": v["xhigh_wall"] / v["n"],
                "actions": v["actions"],
            }
            for dom, v in by_domain.items()
        },
    }


@torch.no_grad()
def evaluate_tool_corpus(
    model: SteeringPolicy,
    examples: list[TrainingExample],
    device: str | torch.device = "cpu",
    batch_size: int = 128,
) -> dict[str, float]:
    model.eval()
    dev = torch.device(device)
    model.to(dev)
    labels: list[float] = []
    probs: list[float] = []
    fam_correct = fam_total = 0
    for i in range(0, len(examples), batch_size):
        batch = _collate(examples[i : i + batch_size], model.cfg.max_len, dev)
        out = model(batch["token_ids"], batch["struct"])
        probs.extend(torch.sigmoid(out["tool_logit"]).cpu().tolist())
        labels.extend(batch["has_tool"].cpu().tolist())
        pred_f = out["tool_family_logits"].argmax(dim=-1).cpu().tolist()
        true_f = batch["tool_fam"].cpu().tolist()
        for pf, tf in zip(pred_f, true_f, strict=False):
            fam_total += 1
            if pf == tf:
                fam_correct += 1

    thr = model.cfg.tool_threshold
    tp = sum(1 for p, y in zip(probs, labels, strict=False) if p >= thr and y >= 0.5)
    fp = sum(1 for p, y in zip(probs, labels, strict=False) if p >= thr and y < 0.5)
    fn = sum(1 for p, y in zip(probs, labels, strict=False) if p < thr and y >= 0.5)
    tn = sum(1 for p, y in zip(probs, labels, strict=False) if p < thr and y < 0.5)
    recall = tp / max(1, tp + fn)
    fpr = fp / max(1, fp + tn)
    prec = tp / max(1, tp + fp)
    return {
        "n": len(labels),
        "auroc": _compute_auroc(labels, probs),
        "accuracy": (tp + tn) / max(1, len(labels)),
        "recall": recall,
        "precision": prec,
        "fpr": fpr,
        "f1": 2 * prec * recall / max(1e-9, prec + recall),
        "tool_family_acc": fam_correct / max(1, fam_total),
    }


def calibrate_risk_thresholds(
    model: SteeringPolicy,
    cal_oracle_rows: list[dict[str, Any]],
    max_acc_drop_vs_xhigh: float = 0.02,
    device: str | torch.device = "cpu",
) -> dict[str, Any]:
    best_cfg = (model.cfg.nothink_max_risk, model.cfg.nothink_min_prob, model.cfg.low_max_risk)
    best_score = -1e9
    best_eval: dict[str, Any] | None = None

    for nr in (0.15, 0.25, 0.35, 0.45, 0.55):
        for np_ in (0.35, 0.45, 0.55, 0.65):
            for lr in (0.45, 0.60, 0.75, 0.85):
                model.cfg.nothink_max_risk = nr
                model.cfg.nothink_min_prob = np_
                model.cfg.low_max_risk = lr
                ev = evaluate_policy_on_oracle(model, cal_oracle_rows, device=device)
                acc_delta = ev["routed"]["acc_delta_vs_xhigh"]
                tok_savings = ev["routed"]["token_savings_vs_xhigh"]
                feasible = acc_delta >= -max_acc_drop_vs_xhigh
                obj = (10.0 if feasible else 0.0) + tok_savings + 2.5 * acc_delta
                if obj > best_score:
                    best_score = obj
                    best_cfg = (nr, np_, lr)
                    best_eval = ev

    model.cfg.nothink_max_risk, model.cfg.nothink_min_prob, model.cfg.low_max_risk = best_cfg
    assert best_eval is not None
    return best_eval


def train_steering_policy(
    train_examples: list[TrainingExample],
    oracle_val_rows: list[dict[str, Any]],
    tool_val_examples: list[TrainingExample],
    cfg: SteeringConfig | None = None,
    epochs: int = 18,
    batch_size: int = 64,
    lr: float = 2e-3,
    weight_decay: float = 1e-2,
    seed: int = 42,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
    oracle_oversample: int = 6,
) -> tuple[SteeringPolicy, dict[str, Any]]:
    rng = random.Random(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    dev = torch.device(device)
    model = SteeringPolicy(cfg or SteeringConfig()).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    oracle_ex = [x for x in train_examples if x.source.startswith("oracle:")]
    other_ex = [x for x in train_examples if not x.source.startswith("oracle:")]

    epoch_data_len = len(other_ex) + len(oracle_ex) * oracle_oversample
    steps_per_epoch = max(1, math.ceil(epoch_data_len / batch_size))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * steps_per_epoch, eta_min=lr * 0.05)

    counts = [1.0, 1.0, 1.0, 1.0]
    for x in oracle_ex:
        if 0 <= x.effort_id < 4:
            counts[x.effort_id] += 1.0
    total_c = sum(counts)
    effort_class_w = torch.tensor([min(3.0, total_c / (4.0 * c)) for c in counts], dtype=torch.float32, device=dev)

    best_state: dict[str, torch.Tensor] | None = None
    best_val_metric = -1e9
    history: list[dict[str, Any]] = []

    for ep in range(1, epochs + 1):
        model.train()
        pool = list(other_ex) + oracle_ex * oracle_oversample
        rng.shuffle(pool)
        loss_sum = 0.0
        n_batches = 0

        for i in range(0, len(pool), batch_size):
            batch = _collate(pool[i : i + batch_size], model.cfg.max_len, dev)
            out = model(batch["token_ids"], batch["struct"])

            eff_mask = batch["effort_id"] >= 0
            if eff_mask.any():
                ce = F.cross_entropy(
                    out["effort_logits"][eff_mask],
                    batch["effort_id"][eff_mask],
                    weight=effort_class_w,
                    reduction="none",
                    label_smoothing=0.03,
                )
                w = batch["effort_w"][eff_mask]
                loss_eff = (ce * w).sum() / w.sum().clamp_min(1e-6)
            else:
                loss_eff = torch.tensor(0.0, device=dev)

            t_mask = batch["has_tool"] >= 0.0
            loss_tool = (
                F.binary_cross_entropy_with_logits(out["tool_logit"][t_mask], batch["has_tool"][t_mask])
                if t_mask.any()
                else torch.tensor(0.0, device=dev)
            )
            f_mask = batch["tool_fam"] >= 0
            loss_fam = (
                F.cross_entropy(out["tool_family_logits"][f_mask], batch["tool_fam"][f_mask])
                if f_mask.any()
                else torch.tensor(0.0, device=dev)
            )
            r_mask = batch["risk"] >= 0.0
            if r_mask.any():
                rbce = F.binary_cross_entropy_with_logits(
                    out["risk_logit"][r_mask], batch["risk"][r_mask], reduction="none"
                )
                rw = batch["risk_w"][r_mask]
                loss_risk = (rbce * rw).sum() / rw.sum().clamp_min(1e-6)
            else:
                loss_risk = torch.tensor(0.0, device=dev)

            loss = 1.4 * loss_eff + 1.0 * loss_tool + 0.6 * loss_fam + 1.2 * loss_risk
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            loss_sum += float(loss.item())
            n_batches += 1

        ev_tool = evaluate_tool_corpus(model, tool_val_examples, device=dev) if tool_val_examples else {"auroc": 0.5, "f1": 0.0}
        ev_ora = evaluate_policy_on_oracle(model, oracle_val_rows, device=dev) if oracle_val_rows else {}
        val_metric = (
            ev_tool["auroc"]
            + (ev_ora.get("risk_auroc", 0.5) if ev_ora else 0.0)
            + (2.0 * ev_ora["routed"]["accuracy"] + ev_ora["routed"]["token_savings_vs_xhigh"] if ev_ora else 0.0)
        )
        history.append(
            {
                "epoch": ep,
                "train_loss": loss_sum / max(1, n_batches),
                "tool_val_auroc": ev_tool["auroc"],
                "oracle_acc": ev_ora["routed"]["accuracy"] if ev_ora else None,
                "risk_auroc": ev_ora.get("risk_auroc") if ev_ora else None,
            }
        )
        if val_metric > best_val_metric:
            best_val_metric = val_metric
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    model.to(dev)

    if tool_val_examples:
        model.eval()
        tool_probs: list[float] = []
        tool_y: list[float] = []
        with torch.no_grad():
            for i in range(0, len(tool_val_examples), 128):
                b = _collate(tool_val_examples[i : i + 128], model.cfg.max_len, dev)
                out = model(b["token_ids"], b["struct"])
                tool_probs.extend(torch.sigmoid(out["tool_logit"]).cpu().tolist())
                tool_y.extend(b["has_tool"].cpu().tolist())
        best_thr, best_rec = 0.5, -1.0
        for thr_i in range(20, 95, 2):
            thr = thr_i / 100.0
            tp = sum(1 for p, y in zip(tool_probs, tool_y, strict=False) if p >= thr and y >= 0.5)
            fp = sum(1 for p, y in zip(tool_probs, tool_y, strict=False) if p >= thr and y < 0.5)
            fn = sum(1 for p, y in zip(tool_probs, tool_y, strict=False) if p < thr and y >= 0.5)
            tn = sum(1 for p, y in zip(tool_probs, tool_y, strict=False) if p < thr and y < 0.5)
            fpr = fp / max(1, fp + tn)
            rec = tp / max(1, tp + fn)
            if fpr <= 0.05 and rec > best_rec:
                best_rec, best_thr = rec, thr
        model.cfg.tool_threshold = best_thr

    final_tool = evaluate_tool_corpus(model, tool_val_examples, device=dev) if tool_val_examples else {}
    return model, {
        "n_train_total": len(train_examples),
        "n_train_oracle": len(oracle_ex),
        "n_params": sum(p.numel() for p in model.parameters()),
        "tool_val": final_tool,
        "history": history,
    }


def check_promotion_gate(
    candidate_eval: dict[str, Any],
    incumbent_eval: dict[str, Any] | None,
    max_acc_drop_vs_xhigh: float = 0.02,
    min_token_savings_vs_xhigh: float = 0.08,
    min_utility_gain_vs_xhigh: float = 0.05,
    min_tool_auroc: float = 0.90,
    candidate_tool_eval: dict[str, float] | None = None,
) -> tuple[bool, list[str]]:
    reasons: list[str] = []
    acc_delta = candidate_eval["routed"]["acc_delta_vs_xhigh"]
    savings = candidate_eval["routed"].get(
        "token_savings_vs_xhigh",
        candidate_eval["routed"].get("wall_savings_vs_xhigh", 0.0),
    )
    pareto_gain = 2.0 * acc_delta + 0.5 * savings

    if acc_delta < -max_acc_drop_vs_xhigh:
        reasons.append(f"acc_delta_vs_xhigh={acc_delta:+.3f} < -{max_acc_drop_vs_xhigh:.3f}")
    if savings < min_token_savings_vs_xhigh and not (
        acc_delta >= 0.03 and pareto_gain >= min_utility_gain_vs_xhigh
    ):
        reasons.append(
            f"token_savings_vs_xhigh={savings:+.3f} < {min_token_savings_vs_xhigh:.3f} "
            f"(acc_delta={acc_delta:+.3f}, pareto_gain={pareto_gain:+.3f})"
        )
    if candidate_tool_eval is not None and candidate_tool_eval.get("auroc", 0.0) < min_tool_auroc:
        reasons.append(f"tool_auroc={candidate_tool_eval['auroc']:.3f} < {min_tool_auroc:.3f}")

    if incumbent_eval is not None:
        inc_acc = incumbent_eval["routed"]["accuracy"]
        inc_sav = incumbent_eval["routed"].get(
            "token_savings_vs_xhigh",
            incumbent_eval["routed"].get("wall_savings_vs_xhigh", 0.0),
        )
        cand_acc = candidate_eval["routed"]["accuracy"]
        if cand_acc < inc_acc - 0.005:
            reasons.append(f"regressed vs incumbent accuracy ({cand_acc:.3f} < {inc_acc:.3f})")
        cand_util = 2.0 * cand_acc + 0.5 * savings
        inc_util = 2.0 * inc_acc + 0.5 * inc_sav
        if cand_util <= inc_util + 0.002:
            reasons.append(f"no utility gain vs incumbent ({cand_util:.4f} <= {inc_util:.4f})")

    return len(reasons) == 0, reasons

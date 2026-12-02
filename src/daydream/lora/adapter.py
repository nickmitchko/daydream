"""Verifier-gated LoRA promotion gate, optional PEFT trainer, and vLLM hot-swap client."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx


@dataclass(frozen=True)
class LoRAGateConfig:
    min_dataset_pairs: int = 128
    min_target_gain: float = 0.02
    max_regression: float = 0.005


@dataclass
class LoRACandidateReport:
    adapter_name: str
    adapter_path: str
    n_train_pairs: int
    base_accuracy: float
    lora_accuracy: float
    heldout_regression: float
    promoted: bool
    reasons: list[str]


def check_lora_promotion_gate(
    n_train_pairs: int,
    base_accuracy: float,
    lora_accuracy: float,
    heldout_regression: float = 0.0,
    gate: LoRAGateConfig | None = None,
) -> tuple[bool, list[str]]:
    """Strict gate preventing LoRA self-distillation collapse or regression."""
    cfg = gate or LoRAGateConfig()
    reasons: list[str] = []
    if n_train_pairs < cfg.min_dataset_pairs:
        reasons.append(f"insufficient verified pairs ({n_train_pairs} < {cfg.min_dataset_pairs})")
    gain = lora_accuracy - base_accuracy
    if gain < cfg.min_target_gain:
        reasons.append(f"target gain too small ({gain:+.4f} < +{cfg.min_target_gain:.4f})")
    if heldout_regression > cfg.max_regression:
        reasons.append(
            f"held-out regression exceeds ceiling ({heldout_regression:.4f} > {cfg.max_regression:.4f})"
        )
    return len(reasons) == 0, reasons


@dataclass
class VLLMLoRAManager:
    """Client for vLLM's runtime LoRA management API (requires VLLM_ALLOW_RUNTIME_LORA_UPDATING=True)."""

    base_url: str = "http://localhost:8000/v1"
    api_key: str | None = None
    timeout_s: float = 60.0

    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}

    def load_adapter(self, lora_name: str, lora_path: str | Path) -> dict[str, Any]:
        payload = {"lora_name": lora_name, "lora_path": str(lora_path)}
        with httpx.Client(timeout=self.timeout_s) as client:
            r = client.post(
                f"{self.base_url.rstrip('/')}/load_lora_adapter",
                json=payload,
                headers=self._headers(),
            )
            r.raise_for_status()
            return r.json() if r.content else {"status": "loaded", **payload}

    def unload_adapter(self, lora_name: str) -> dict[str, Any]:
        payload = {"lora_name": lora_name}
        with httpx.Client(timeout=self.timeout_s) as client:
            r = client.post(
                f"{self.base_url.rstrip('/')}/unload_lora_adapter",
                json=payload,
                headers=self._headers(),
            )
            r.raise_for_status()
            return r.json() if r.content else {"status": "unloaded", **payload}


def train_lora_adapter(
    base_model: str,
    dataset_jsonl: str | Path,
    output_dir: str | Path,
    rank: int = 16,
    alpha: int = 32,
    epochs: int = 2,
    lr: float = 1e-4,
    target_modules: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj"),
    dry_run: bool = False,
) -> dict[str, Any]:
    """Optional PEFT LoRA trainer (requires `pip install daydream-rsi[lora]`)."""
    ds_path = Path(dataset_jsonl)
    out_dir = Path(output_dir)
    if not ds_path.exists():
        raise FileNotFoundError(f"Verified SFT dataset not found: {ds_path}")

    rows = [json.loads(line) for line in ds_path.open() if line.strip()]
    plan = {
        "base_model": base_model,
        "dataset_jsonl": str(ds_path),
        "n_pairs": len(rows),
        "output_dir": str(out_dir),
        "rank": rank,
        "alpha": alpha,
        "epochs": epochs,
        "lr": lr,
        "target_modules": list(target_modules),
        "dry_run": dry_run,
    }
    if dry_run:
        return plan

    try:
        import torch
        from peft import LoraConfig, get_peft_model
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError(
            "PEFT/Transformers not installed. Install with `pip install daydream-rsi[lora]`."
        ) from exc

    tok = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    lora_cfg = LoraConfig(
        r=rank,
        lora_alpha=alpha,
        target_modules=list(target_modules),
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)

    model.train()
    losses: list[float] = []
    for _ in range(epochs):
        for row in rows:
            text = tok.apply_chat_template(row["messages"], tokenize=False, add_generation_prompt=False)
            enc = tok(text, return_tensors="pt", truncation=True, max_length=2048).to(model.device)
            out = model(**enc, labels=enc["input_ids"])
            opt.zero_grad(set_to_none=True)
            out.loss.backward()
            opt.step()
            losses.append(float(out.loss.item()))

    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_dir)
    plan["final_loss"] = losses[-1] if losses else None
    plan["steps"] = len(losses)
    return plan

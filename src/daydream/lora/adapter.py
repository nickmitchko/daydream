"""Verifier-gated LoRA promotion gate, compatibility preflight, PEFT trainer, and vLLM hot-swap client."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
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


def probe_model_lora_trainability(base_model: str | Path) -> dict[str, Any]:
    """Preflight check whether a local checkpoint or HF repo can be LoRA-trained via Transformers/PEFT.

    Distinguishes between:
      - Standard HF models (trainable directly via `peft` / QLoRA).
      - Quantized/custom vLLM-only checkpoints (e.g., `qwen4_exp` `modelopt_mixed` MXFP8+NVFP4
        without HF `AutoModel` registration), returning actionable diagnostics instead of crashing.
    """
    p = Path(base_model)
    info: dict[str, Any] = {
        "base_model": str(base_model),
        "is_local_dir": p.is_dir(),
        "model_type": None,
        "architectures": [],
        "quant_algo": None,
        "hf_transformers_supported": False,
        "peft_installed": False,
        "trainable": False,
        "reasons": [],
    }

    if p.is_dir():
        cfg_path = p / "config.json"
        if cfg_path.exists():
            try:
                cfg = json.loads(cfg_path.read_text())
                info["model_type"] = cfg.get("model_type")
                info["architectures"] = list(cfg.get("architectures") or [])
                qcfg = cfg.get("quantization_config") or {}
                info["quant_algo"] = qcfg.get("quant_algo") or qcfg.get("quant_method")
            except Exception as exc:
                info["reasons"].append(f"failed to parse config.json: {exc}")
        hf_q = p / "hf_quant_config.json"
        if hf_q.exists():
            try:
                qjson = json.loads(hf_q.read_text())
                algo = (qjson.get("quantization") or {}).get("quant_algo")
                if algo:
                    info["quant_algo"] = algo
            except Exception:
                pass

    try:
        import peft  # noqa: F401

        info["peft_installed"] = True
    except ImportError:
        info["reasons"].append("peft not installed (`pip install daydream-rsi[lora]`)")

    try:
        from transformers import AutoConfig

        AutoConfig.from_pretrained(str(base_model), trust_remote_code=True)
        info["hf_transformers_supported"] = True
    except ImportError:
        info["reasons"].append("transformers not installed (`pip install daydream-rsi[lora]`)")
    except Exception as exc:
        info["reasons"].append(f"transformers cannot load model_type={info['model_type']}: {exc}")

    if str(info.get("quant_algo") or "").upper() in ("MIXED_PRECISION", "NVFP4", "MXFP8"):
        info["reasons"].append(
            f"checkpoint uses inference-only ModelOpt quantization ({info['quant_algo']}); "
            "requires BF16/FP8 base weights or a dequantizing trainer"
        )

    info["trainable"] = bool(
        info["peft_installed"]
        and info["hf_transformers_supported"]
        and not any("ModelOpt quantization" in r for r in info["reasons"])
    )
    return info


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


def _mask_assistant_labels(
    tok: Any,
    messages: list[dict[str, Any]],
    max_length: int,
) -> tuple[Any, Any]:
    """Compute assistant-only cross-entropy labels (masking prompt/system tokens with -100)."""
    full_text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    prompt_msgs = messages[:-1] if len(messages) >= 2 and messages[-1].get("role") == "assistant" else []
    prompt_text = (
        tok.apply_chat_template(prompt_msgs, tokenize=False, add_generation_prompt=True)
        if prompt_msgs
        else ""
    )
    full_ids = tok(full_text, return_tensors="pt", truncation=True, max_length=max_length)["input_ids"]
    prompt_len = (
        tok(prompt_text, return_tensors="pt", truncation=True, max_length=max_length)["input_ids"].shape[1]
        if prompt_text
        else 0
    )
    labels = full_ids.clone()
    if 0 < prompt_len < labels.shape[1]:
        labels[:, :prompt_len] = -100
    return full_ids, labels


def train_lora_adapter(
    base_model: str,
    dataset_jsonl: str | Path,
    output_dir: str | Path,
    rank: int = 16,
    alpha: int = 32,
    epochs: int = 2,
    lr: float = 1e-4,
    grad_accum_steps: int = 4,
    max_length: int = 2048,
    load_in_4bit: bool = False,
    target_modules: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj"),
    dry_run: bool = False,
) -> dict[str, Any]:
    """Assistant-masked PEFT/QLoRA trainer with preflight trainability check."""
    ds_path = Path(dataset_jsonl)
    out_dir = Path(output_dir)
    if not ds_path.exists():
        raise FileNotFoundError(f"Verified SFT dataset not found: {ds_path}")

    rows = [json.loads(line) for line in ds_path.open() if line.strip()]
    preflight = probe_model_lora_trainability(base_model)
    plan: dict[str, Any] = {
        "base_model": base_model,
        "dataset_jsonl": str(ds_path),
        "n_pairs": len(rows),
        "output_dir": str(out_dir),
        "rank": rank,
        "alpha": alpha,
        "epochs": epochs,
        "lr": lr,
        "grad_accum_steps": grad_accum_steps,
        "max_length": max_length,
        "load_in_4bit": load_in_4bit,
        "target_modules": list(target_modules),
        "preflight": preflight,
        "dry_run": dry_run,
    }
    if dry_run:
        return plan

    if not preflight["trainable"]:
        raise RuntimeError(
            "Base model failed LoRA trainability preflight: " + "; ".join(preflight["reasons"])
        )

    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    load_kwargs: dict[str, Any] = {
        "torch_dtype": torch.bfloat16,
        "device_map": "auto",
        "trust_remote_code": True,
    }
    if load_in_4bit:
        from transformers import BitsAndBytesConfig

        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        )

    model = AutoModelForCausalLM.from_pretrained(base_model, **load_kwargs)
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()

    lora_cfg = LoraConfig(
        r=rank,
        lora_alpha=alpha,
        target_modules=list(target_modules),
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)

    model.train()
    losses: list[float] = []
    opt.zero_grad(set_to_none=True)
    step = 0
    for _ in range(epochs):
        for row in rows:
            input_ids, labels = _mask_assistant_labels(tok, row["messages"], max_length=max_length)
            input_ids = input_ids.to(model.device)
            labels = labels.to(model.device)
            out = model(input_ids=input_ids, labels=labels)
            loss = out.loss / max(1, grad_accum_steps)
            loss.backward()
            step += 1
            losses.append(float(out.loss.item()))
            if step % grad_accum_steps == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
    if step % grad_accum_steps != 0:
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_dir)
    plan["final_loss"] = losses[-1] if losses else None
    plan["mean_loss"] = round(sum(losses) / len(losses), 4) if losses else None
    plan["steps"] = len(losses)
    plan["trained_at"] = time.time()
    (out_dir / "daydream_lora_meta.json").write_text(json.dumps(plan, indent=2) + "\n")
    return plan


def run_nightly_lora_cycle(
    *,
    base_model: str,
    dataset_jsonl: str | Path,
    lora_root: str | Path,
    upstream_url: str | None = None,
    adapter_name: str = "daydream-nightly",
    gate: LoRAGateConfig | None = None,
    rank: int = 16,
    alpha: int = 32,
    epochs: int = 2,
    lr: float = 1e-4,
    load_in_4bit: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    """End-to-end nightly Loop-3 orchestrator: preflight -> gate check -> train -> optional hot-swap."""
    cfg = gate or LoRAGateConfig()
    ds_path = Path(dataset_jsonl)
    n_pairs = sum(1 for ln in ds_path.open() if ln.strip()) if ds_path.exists() else 0
    preflight = probe_model_lora_trainability(base_model)

    summary: dict[str, Any] = {
        "ts": time.time(),
        "adapter_name": adapter_name,
        "dataset_jsonl": str(ds_path),
        "n_pairs": n_pairs,
        "min_dataset_pairs": cfg.min_dataset_pairs,
        "preflight": preflight,
        "status": "skipped",
    }

    if n_pairs < cfg.min_dataset_pairs:
        summary["reason"] = f"insufficient verified pairs ({n_pairs} < {cfg.min_dataset_pairs})"
        return summary

    if not preflight["trainable"]:
        summary["reason"] = "base model not directly LoRA-trainable: " + "; ".join(preflight["reasons"])
        return summary

    stamp = time.strftime("%Y%m%d-%H%M%S", time.gmtime())
    out_dir = Path(lora_root) / f"{adapter_name}-{stamp}"
    train_res = train_lora_adapter(
        base_model=base_model,
        dataset_jsonl=ds_path,
        output_dir=out_dir,
        rank=rank,
        alpha=alpha,
        epochs=epochs,
        lr=lr,
        load_in_4bit=load_in_4bit,
        dry_run=dry_run,
    )
    summary["train"] = train_res
    summary["adapter_path"] = str(out_dir)
    summary["status"] = "dry_run" if dry_run else "trained_pending_eval"

    if upstream_url and not dry_run:
        summary["hot_swap_ready"] = True
        summary["gate_config"] = asdict(cfg)
    return summary

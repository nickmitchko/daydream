"""Slow outer loop: verifier-gated LoRA dataset curation, preflight, training & vLLM hot-swap."""

from .adapter import (
    LoRACandidateReport,
    LoRAGateConfig,
    VLLMLoRAManager,
    check_lora_promotion_gate,
    probe_model_lora_trainability,
    run_nightly_lora_cycle,
    train_lora_adapter,
)
from .dataset import (
    build_verified_sft_dataset,
    extract_verified_lora_pairs,
    strip_daydream_memory_block,
)

__all__ = [
    "LoRACandidateReport",
    "LoRAGateConfig",
    "VLLMLoRAManager",
    "build_verified_sft_dataset",
    "check_lora_promotion_gate",
    "extract_verified_lora_pairs",
    "probe_model_lora_trainability",
    "run_nightly_lora_cycle",
    "strip_daydream_memory_block",
    "train_lora_adapter",
]

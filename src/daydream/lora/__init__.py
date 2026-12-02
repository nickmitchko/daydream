"""Slow outer loop: verifier-gated LoRA dataset curation & vLLM hot-swap management."""

from .adapter import (
    LoRACandidateReport,
    LoRAGateConfig,
    VLLMLoRAManager,
    check_lora_promotion_gate,
    train_lora_adapter,
)
from .dataset import build_verified_sft_dataset, extract_verified_lora_pairs

__all__ = [
    "LoRACandidateReport",
    "LoRAGateConfig",
    "VLLMLoRAManager",
    "build_verified_sft_dataset",
    "check_lora_promotion_gate",
    "extract_verified_lora_pairs",
    "train_lora_adapter",
]

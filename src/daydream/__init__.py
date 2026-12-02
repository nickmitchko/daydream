"""Daydream — Three-timescale Recursive Self-Improvement (RSI) for local LLMs.

Loops:
  1. Fast inner loop  (`daydream.steering` + `daydream.proxy`):
     Sub-5ms GPU neural policy choosing per-turn reasoning effort and tool intent.
  2. Medium loop      (`daydream.memory` + `daydream.sleep`):
     Sleep-time verified skill/rule distillation from observed successes & failures,
     retrieved and injected cleanly at inference time with zero base-model coupling.
  3. Slow outer loop  (`daydream.lora`):
     Verifier-gated LoRA dataset export, adapter training harness, and hot-reload
     protocol for vLLM (`SupportsLoRA` backends).
"""

__all__ = ["__version__"]
__version__ = "0.2.0"

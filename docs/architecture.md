# Daydream Architecture

## Design Goals

1. **Model-agnostic**: Works with any OpenAI- or Anthropic-compatible LLM server (vLLM, SGLang, llama.cpp, etc.) without touching model internals or forks.
2. **Safe against self-distillation collapse**: Never trains weights on unverified self-generated traces. Every loop has an independent promotion gate.
3. **Zero-downtime evolution**: The serving proxy watches checkpoint and skill-store mtimes and hot-reloads new generations atomically.
4. **GPU-friendly footprint**: The steering network is ~2.79M parameters (~11 MB weights, <1 GiB CUDA context) and runs in <5 ms per request, allowing co-location on shared inference GPUs.

## Loop 1: Fast Neural Steering (`daydream.steering`)

- **Input**: Last conversation turns + tool schema summary -> deterministic 24-dim structural feature vector + blake2b subword hash token IDs (`vocab_buckets=16384`, `max_len=256`).
- **Model**: Embedding -> 1x1 projection -> residual multi-scale GLU 1D convolutions (k=3, 5, 7) -> attention + max pooling fused with a 2-layer structural MLP -> 4 heads:
  - `effort_logits` (`nothink`, `low`, `medium`, `xhigh`)
  - `tool_logit` (binary tool-call probability)
  - `tool_family_logits` (`None`, `Read`, `Edit`, `Bash`, `Write`, `Other`)
  - `risk_logit` (probability that skipping thinking degrades accuracy)
- **Risk-aware decoding**: `nothink` is only emitted when both `p_risk <= nothink_max_risk` and `p(nothink) >= nothink_min_prob` (and guarded on multimodal turns). High-entropy or borderline-risk turns are tagged `dream_candidate=True` for sleep consolidation.
- **Promotion gate (`check_promotion_gate`)**: Candidate checkpoints must satisfy accuracy preservation vs. `xhigh`, Pareto token/utility savings, tool AUROC floor, and non-regression + utility improvement over the incumbent before replacing `policy_latest.pt` via atomic rename.

## Loop 2: Verified Skill Memory (`daydream.memory`)

- **Distillation**: During `daydream sleep`, contrastive dreams where a higher-scoring arm beat a lower-scoring arm by `>= min_score_gap` are distilled into structured JSON rules (`title`, `trigger`, `rule`, `tags`).
- **Admission guards**: Length bounds, strict JSON parsing, prompt-injection phrase filtering, and Jaccard deduplication (`>= 0.72` merges into the existing entry rather than duplicating).
- **Retrieval**: Length-normalized BM25 weighted by each skill's Wilson-smoothed verified win rate. Top-k hits above `memory_min_score` are appended as a compact system note.
- **Self-pruning**: External outcomes posted to `POST /daydream/feedback` update `verified_wins` / `verified_losses`; skills with repeated failures (`losses >= 3` and effective confidence `< 0.45`) deactivate automatically.

## Loop 3: Verifier-Gated LoRA (`daydream.lora`)

- **Dataset curation (`build_verified_sft_dataset`)**: Extracts deduplicated chat-SFT examples exclusively from:
  1. Counterfactual dreams with `score >= 0.90`, and
  2. External verifier records (`verified=True`, `score >= 0.90`) from `/daydream/feedback`.
  Low type-token-ratio repetition-collapsed outputs (`TTR <= 0.15` on long completions) are rejected automatically.
- **Promotion gate (`check_lora_promotion_gate`)**: Requires minimum verified pair count (`>= 128`), minimum target accuracy gain (`+2.0%`), and held-out regression ceiling (`<= 0.5%`).
- **vLLM hot-swap (`VLLMLoRAManager`)**: Wraps `/v1/load_lora_adapter` and `/v1/unload_lora_adapter` for zero-downtime adapter activation when vLLM is launched with `--enable-lora` and `VLLM_ALLOW_RUNTIME_LORA_UPDATING=True`.

## State Directory Layout

```text
${DAYDREAM_STATE_DIR}/
├── policies/
│   ├── policy_latest.pt
│   └── policy_latest.json
├── trajectories/
│   ├── live_trajectories.jsonl
│   └── feedback.jsonl
├── dreams/
│   └── sleep_dreams.jsonl
├── memory/
│   └── skills.jsonl
├── lora/
│   ├── verified_sft.jsonl
│   └── adapters/
└── sleep_last_report.json
```

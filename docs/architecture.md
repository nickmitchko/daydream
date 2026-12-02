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

- **Distillation + Deviation Mining**: During `daydream sleep`, contrastive dreams (score gap `>= min_score_gap`) and live tool-error → recovery turns (`extract_deviation_episodes`) are distilled into structured JSON rules with explicit `anti_trigger` boundary clauses (`title`, `trigger`, `anti_trigger`, `rule`, `tags`).
- **Falsification-Gated Admission**: Candidate rules must pass length bounds, injection/path-overfitting filters, and `falsification_check()` (rejects generic/over-broad triggers that falsely fire on easy `nothink` replay dreams) before upserting with Jaccard deduplication (`>= 0.72`).
- **Instruction-Level Coverage Attribution (`SkillPlumber`, `arXiv:2611.25429`)**: `/daydream/feedback` and sleep revision classify each injected skill against the turn trace as `followed`, `ignored`, or `uncovered`. Ignored rules are reframed for clarity instead of penalized as wrong advice; `followed` failures are refined or bounded with an `anti_trigger`.
- **Self-Improvement Memory (`SIM` / `HMED`) & Volatility Edit Budget (`SkillAdam`)**: Every accepted, rejected, or rolled-back mutation is recorded in `memory/meta_memory.jsonl` and injected as hindsight into future distillation/revision prompts so sleep never repeats failed edits. Per-skill outcome variance (`volatility()`) throttles noisy skills (`full` → `conservative` → `frozen`).
- **EvoDisco 4-Operator Consolidation (`arXiv:2611.22102`)**: A UCB1 operator bandit selects among `abstract` (merge overlapping skills), `bridge` (chain co-activated skills), `refine` (tighten failing skills), and `reframe` (clarify ignored skills).
- **Retrieval (BM25 + UCB1 + Hebbian Co-activation)**: Length-normalized BM25 combined with Bayesian confidence + bounded UCB1 exploration bonus (`ucb_bonus`), suppressed when `anti_trigger` terms match, de-prioritized once internalized in LoRA weights, and boosted by Hebbian co-activation counts from joint verified wins.
- **Automatic Rollback**: Revising a skill snapshots prior versions in `history`. If a newly revised skill fails twice before winning, `record_outcome()` automatically rolls it back and logs the rollback to `meta_memory.jsonl`.

## Agent Plasticity Telemetry (`arXiv:2610.08902`)

- Each sleep cycle appends held-out score delta, skill confidence delta, dream tokens spent, edit acceptance rate, and `plasticity_per_1k_tokens` (+ 5-cycle rolling trend) to `sleep_plasticity.jsonl`, exposed live on `GET /daydream/stats` and `GET /health`.

## Loop 3: Verifier-Gated LoRA (`daydream.lora`)

- **Dataset curation (`build_verified_sft_dataset`)**: Extracts deduplicated chat-SFT examples exclusively from counterfactual dreams (`score >= 0.90`) and external verifier records (`verified=True`, `score >= 0.90`), rejecting low-TTR collapse (`TTR <= 0.15`).
  - **SkillDuet Context Distillation**: Automatically strips `[Daydream Verified Memory ...]` blocks from training prompts while retaining skill-guided verified assistant responses as targets, baking proven Loop-2 skills into weights with zero runtime prompt-token overhead.
  - **ReSAIL Anchor Replay Buffer**: Mixes immutable verified anchor examples (`anchor_replay.jsonl`, default `anchor_ratio=0.25`) to prevent iterative self-distillation collapse.
- **Trainability Preflight & Assistant-Masked Trainer (`probe_model_lora_trainability`, `train_lora_adapter`)**: Preflights HF `AutoConfig` / PEFT / ModelOpt quantization compatibility before training (cleanly skipping inference-only NVFP4/MXFP8 checkpoints), masks prompt tokens with `-100` so gradients only train assistant tokens, and supports 4-bit QLoRA + gradient checkpointing.
- **Promotion gate (`check_lora_promotion_gate`) & vLLM hot-swap (`VLLMLoRAManager`)**: Requires `>= 128` verified pairs, `+2.0%` target gain, and `<= 0.5%` held-out regression before hot-loading via `/v1/load_lora_adapter`.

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

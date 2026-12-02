# Daydream

**Daydream** (`daydream-rsi`) is a model-agnostic, three-timescale **Recursive Self-Improvement (RSI)** sidecar stack for self-hosted LLMs (vLLM, SGLang, or any OpenAI/Anthropic-compatible inference server).

Instead of training fragile weight updates on unverified self-outputs, Daydream separates adaptation across **three timescales**, each protected by strict verification gates:

```text
                       ┌─────────────────────────────────────────────┐
  OpenAI / Anthropic   │             Daydream RSI Proxy              │   Upstream vLLM / SGLang
   Clients / Agents ──▶│  1. Fast Loop:  GPU Steering Policy (<5ms)  │──▶ (Base Model + Hot LoRA)
                       │  2. Med Loop:   BM25 Verified Skill Memory  │
                       │  3. Slow Loop:  Active LoRA + Verifier API  │
                       └──────────────────────┬──────────────────────┘
                                              │ trajectories + /daydream/feedback
                                              ▼
                       ┌─────────────────────────────────────────────┐
                       │         Sleep Consolidation Cycle           │
                       │  • Counterfactual multi-effort dreaming     │
                       │  • Pareto-gated Steering Policy promotion   │
                       │  • Contrastive Verified Skill distillation  │
                       │  • Anti-collapse Verified LoRA SFT export   │
                       └─────────────────────────────────────────────┘
```

## The Three-Timescale Architecture

| Timescale | Loop | Mechanism | Guardrail |
|---|---|---|---|
| **Fast (per-turn / hours)** | `daydream.steering` | Compact GPU neural policy (~2.79M params, blake2b hash embeddings + multi-scale GLU Conv1D + 24 structural features) predicts per-turn reasoning effort (`nothink` / `low` / `medium` / `xhigh`), tool-call intent, and risk score. | Strict held-out Pareto promotion gate + risk-threshold calibration; zero base-model weight edits. |
| **Medium (daily / sleep)** | `daydream.memory` | Falsification-gated skill distillation (contrastive dreams + deviation mining), **SkillPlumber** instruction-level coverage attribution (`followed` / `ignored` / `uncovered`), **SIM/HMED** hindsight meta-memory, **SkillAdam** volatility edit budgets, **EvoDisco** 4-op consolidation (`abstract` / `refine` / `bridge` / `reframe`), and BM25 + UCB1 + Hebbian retrieval. | Replay falsification gate, injection/overfitting filters, volatility freeze, automatic rollback logged to meta-memory, and deactivation on repeated losses. Portable across base-model upgrades. |
| **Slow (nightly / milestone)** | `daydream.lora` | Curates strictly verified winning pairs (`score >= 0.90`, TTR collapse-filtered) with **SkillDuet** context distillation (strips injected skills from prompts so LoRA internalizes them with zero token overhead) and **ReSAIL** anchor replay buffer; includes trainability preflight (`daydream lora probe`), assistant-masked PEFT/QLoRA training, and vLLM hot-swapping. | Trainability preflight, minimum dataset size, minimum target accuracy gain, held-out regression ceiling, and immutable anchor replay floor. |

## Quick Start

```bash
pip install -e ".[dev]"

# 1. Start the Daydream proxy in front of your vLLM / SGLang server
daydream serve \
  --upstream http://localhost:8000 \
  --port 8105 \
  --state-dir ./state \
  --device auto

# 2. Check live health, device, active policy generation, and skill count
curl -s http://localhost:8105/health | jq .

# 3. Run a sleep consolidation cycle (can be scheduled via cron or k8s CronJob)
daydream sleep \
  --upstream http://localhost:8000/v1 \
  --model your-model-name \
  --state-dir ./state \
  --device auto
```

## HTTP Endpoints & Headers

- **Proxied APIs**: `/v1/chat/completions`, `/chat/completions`, `/v1/messages`, `/messages` (streaming & non-streaming), plus transparent passthrough for all other paths.
- **Health, plasticity & telemetry**: `GET /health`, `GET /daydream/health`, and `GET /daydream/stats` (exposes GPU decide latency, operator bandit stats, and `Agent Plasticity` metrics).
- **Verified memory inspection**: `GET /daydream/memory`.
- **External verifier feedback**: `POST /daydream/feedback` — feed test-runner / linter / user verification outcomes so Loop 2 updates skill confidence and Loop 3 collects verified SFT pairs.
- **Per-request overrides**:
  - `x-daydream-effort: nothink|low|medium|xhigh` — override neural effort steering for a single request.
  - `x-daydream-memory: off` — disable skill-memory injection for a single request.
  - `x-daydream-lora: <adapter-name>` — route a single request to a loaded vLLM LoRA adapter.

## Docker & Kubernetes

- Build the GPU-enabled container image:
  ```bash
  docker build -f docker/Dockerfile -t daydream-rsi:latest .
  ```
- See [`deploy/k8s/daydream.yaml`](deploy/k8s/daydream.yaml) for a reference Kubernetes `Service`, `Deployment`, and 6-hour sleep `CronJob` manifest.
- See [`docs/architecture.md`](docs/architecture.md) for full design details, promotion gates, and security notes.

## Development

```bash
pytest -v
ruff check src tests
```

## License

Apache License 2.0 — see [`LICENSE`](LICENSE).

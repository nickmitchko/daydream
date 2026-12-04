"""Self-contained zero-GPU interactive demo (`daydream demo`).

Runs an in-process mock OpenAI-compatible upstream server and a live Daydream RSI proxy,
demonstrating all three timescales in ~3 seconds with zero external APIs or GPUs:
  1. Fast loop:   Per-request neural effort steering (<5ms) + BM25 verified skill injection
  2. Medium loop: External verifier feedback -> SkillPlumber coverage + skill confidence update
  3. Slow loop:   Sleep consolidation cycle -> SkillDuet context-distilled LoRA SFT export
"""

from __future__ import annotations

import json
import socket
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

import httpx
import uvicorn
from fastapi import FastAPI, Request

from .config import DaydreamPaths, RuntimeConfig, resolve_device
from .memory.store import SkillEntry, SkillStore
from .proxy.app import create_app
from .sleep.consolidator import SleepConfig, SleepConsolidator
from .steering.model import SteeringConfig, SteeringPolicy, save_policy


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _make_demo_upstream() -> tuple[FastAPI, list[dict[str, Any]]]:
    captured: list[dict[str, Any]] = []
    up = FastAPI()

    @up.post("/v1/chat/completions")
    async def chat(req: Request) -> dict[str, Any]:
        body = await req.json()
        captured.append(body)
        msgs = body.get("messages") or []
        sys_txt = " ".join(str(m.get("content", "")) for m in msgs if m.get("role") == "system")
        user_txt = " ".join(str(m.get("content", "")) for m in msgs if m.get("role") == "user")
        skill_used = "[Daydream Verified Memory" in sys_txt

        if "git" in user_txt.lower():
            reply = (
                "Running `git status` and `git diff --staged` first so no untracked "
                "build artifacts slip into the commit."
                if skill_used
                else "Running `git add -A && git commit`."
            )
        else:
            reply = "Acknowledged — completed request cleanly."

        return {
            "id": f"chatcmpl-demo-{len(captured)}",
            "object": "chat.completion",
            "model": body.get("model", "demo-local-llm"),
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": reply},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 42, "completion_tokens": 24, "total_tokens": 66},
        }

    return up, captured


def _start_server_thread(app: FastAPI, port: int) -> tuple[uvicorn.Server, threading.Thread]:
    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.time() + 10.0
    while not server.started and time.time() < deadline:
        time.sleep(0.02)
    return server, thread


def run_demo(*, state_dir: Path | None = None, device: str = "auto", as_json: bool = False) -> dict[str, Any]:
    """Run an end-to-end Daydream walkthrough without needing a GPU or upstream LLM."""
    tmp_ctx = tempfile.TemporaryDirectory(prefix="daydream-demo-") if state_dir is None else None
    try:
        root = Path(tmp_ctx.name) if tmp_ctx is not None else Path(state_dir)  # type: ignore[arg-type]
        resolved_device = resolve_device(device)
        paths = DaydreamPaths(state_dir=root / "state")
        assert paths.policy_ckpt is not None
        assert paths.memory_store is not None

        # Seed compact neural steering policy (Loop 1) and one verified skill (Loop 2)
        policy_cfg = SteeringConfig(
            vocab_buckets=512,
            max_len=64,
            embed_dim=32,
            conv_channels=32,
            hidden_dim=64,
            generation=1,
        )
        save_policy(SteeringPolicy(policy_cfg), paths.policy_ckpt)

        skill = SkillEntry(
            skill_id=SkillEntry.compute_id(
                "Inspect git status before committing",
                "Run git status and git diff --staged before committing so untracked artifacts are excluded.",
            ),
            title="Inspect git status before committing",
            trigger="git commit stage diff status repository",
            anti_trigger="read-only git log",
            rule="Run git status and git diff --staged before committing so untracked artifacts are excluded.",
            tags=["git", "hygiene"],
            confidence=0.92,
        )
        store = SkillStore(paths.memory_store)
        store.upsert(skill)
        store.save()

        up_port = _pick_free_port()
        proxy_port = _pick_free_port()
        upstream_app, captured = _make_demo_upstream()
        proxy_app = create_app(
            RuntimeConfig(
                upstream_url=f"http://127.0.0.1:{up_port}",
                device=resolved_device,
                paths=paths,
            )
        )

        up_srv, up_t = _start_server_thread(upstream_app, up_port)
        px_srv, px_t = _start_server_thread(proxy_app, proxy_port)

        try:
            base = f"http://127.0.0.1:{proxy_port}"
            with httpx.Client(base_url=base, timeout=15.0) as client:
                health_before = client.get("/health").json()

                # Turn 1: Simple lookup (fast loop steers effort, no skill match)
                r1 = client.post(
                    "/v1/chat/completions",
                    json={
                        "model": "demo-local-llm",
                        "messages": [{"role": "user", "content": "What port does HTTPS use by default?"}],
                    },
                )
                r1.raise_for_status()
                r1_skills = [s for s in (r1.headers.get("x-daydream-skills") or "").split(",") if s]

                # Turn 2: Git commit task (Loop 1 steers effort + Loop 2 injects verified skill)
                user_prompt = "Stage and commit the repository changes cleanly using git."
                r2 = client.post(
                    "/v1/chat/completions",
                    json={
                        "model": "demo-local-llm",
                        "messages": [{"role": "user", "content": user_prompt}],
                    },
                )
                r2.raise_for_status()
                asst_msg = r2.json()["choices"][0]["message"]
                req_id = r2.headers.get("x-daydream-request-id", "demo-req-2")
                matched_skills = [s for s in (r2.headers.get("x-daydream-skills") or "").split(",") if s]

                # Verifier feedback (tests/linter passed -> Loop 2 coverage + Loop 3 verified pair)
                fb = client.post(
                    "/daydream/feedback",
                    json={
                        "request_id": req_id,
                        "verified": True,
                        "score": 1.0,
                        "domain": "git",
                        "messages": [{"role": "user", "content": user_prompt}],
                        "assistant_message": asst_msg,
                        "skill_ids": matched_skills,
                    },
                ).json()

                stats_after = client.get("/daydream/stats").json()

            # Sleep consolidation (Loop 3 compiles SkillDuet context-distilled LoRA SFT dataset)
            sleep_report = SleepConsolidator(
                paths,
                SleepConfig(
                    upstream_url=f"http://127.0.0.1:{up_port}/v1",
                    model_name="demo-local-llm",
                    device=resolved_device,
                    dry_run=True,
                ),
            ).run_cycle()

            sft_rows = []
            if paths.lora_dataset is not None and paths.lora_dataset.exists():
                sft_rows = [
                    json.loads(line)
                    for line in paths.lora_dataset.read_text().splitlines()
                    if line.strip()
                ]

            summary: dict[str, Any] = {
                "device": resolved_device,
                "health_initial": {
                    "policy_loaded": health_before["policy_loaded"],
                    "policy_generation": health_before["policy_generation"],
                    "memory_active_skills": health_before["memory_active_skills"],
                },
                "turn_1_simple": {
                    "action": r1.headers.get("x-daydream-action"),
                    "risk": r1.headers.get("x-daydream-risk"),
                    "decide_ms": r1.headers.get("x-daydream-decide-ms"),
                    "skills_injected": r1_skills,
                },
                "turn_2_skill_matched": {
                    "action": r2.headers.get("x-daydream-action"),
                    "risk": r2.headers.get("x-daydream-risk"),
                    "decide_ms": r2.headers.get("x-daydream-decide-ms"),
                    "skills_injected": matched_skills,
                    "upstream_saw_memory_block": any(
                        "[Daydream Verified Memory" in str(m.get("content", ""))
                        for m in (captured[-1].get("messages") or [])
                    ),
                    "assistant_reply": asst_msg.get("content"),
                },
                "feedback": {
                    "skills_updated": fb["skills_updated"],
                    "skill_coverage": fb["skill_coverage"],
                },
                "stats": {
                    "requests_total": stats_after["stats"]["requests_total"],
                    "memory_hits": stats_after["stats"]["memory_hits"],
                    "mean_decide_ms": stats_after["stats"]["mean_decide_ms"],
                    "feedback_verified": stats_after["stats"]["feedback_verified"],
                },
                "sleep_consolidation": {
                    "lora_sft_pairs": sleep_report["lora_dataset"]["n_pairs"],
                    "context_distilled": bool(sft_rows and sft_rows[0].get("context_distilled")),
                    "skill_block_stripped_from_sft": bool(
                        sft_rows
                        and not any(
                            "[Daydream Verified Memory" in str(m.get("content", ""))
                            for m in sft_rows[0].get("messages", [])
                        )
                    ),
                },
            }

            if as_json:
                print(json.dumps(summary, indent=2))
            else:
                _print_demo_walkthrough(summary)
            return summary
        finally:
            px_srv.should_exit = True
            up_srv.should_exit = True
            px_t.join(timeout=3.0)
            up_t.join(timeout=3.0)
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


def _print_demo_walkthrough(s: dict[str, Any]) -> None:
    print("Daydream RSI — Self-Contained Walkthrough (no GPU or external LLM required)")
    print("=" * 75)
    h = s["health_initial"]
    print(
        f"[1/4] Proxy ready on {s['device'].upper()} | "
        f"steering policy gen={h['policy_generation']} | "
        f"verified skills={h['memory_active_skills']}"
    )
    t1 = s["turn_1_simple"]
    print(
        f"[2/4] Loop 1 (Fast Steering):  simple query  -> effort={t1['action']} "
        f"risk={t1['risk']} decide={t1['decide_ms']}ms"
    )
    t2 = s["turn_2_skill_matched"]
    print(
        f"      Loop 2 (Skill Memory):   git task      -> effort={t2['action']} "
        f"decide={t2['decide_ms']}ms skills={t2['skills_injected']}"
    )
    print(f"      Injected skill guided reply: \"{t2['assistant_reply']}\"")
    fb = s["feedback"]
    print(
        f"[3/4] External Verifier (/daydream/feedback): "
        f"skills_updated={fb['skills_updated']} coverage={fb['skill_coverage']}"
    )
    sl = s["sleep_consolidation"]
    print(
        f"[4/4] Sleep Consolidation (Loop 3): "
        f"compiled {sl['lora_sft_pairs']} verified LoRA SFT pair(s) | "
        f"SkillDuet context_distilled={sl['context_distilled']} "
        f"(memory prompt stripped={sl['skill_block_stripped_from_sft']})"
    )
    st = s["stats"]
    print("-" * 75)
    print(
        f"Stats: requests={st['requests_total']} memory_hits={st['memory_hits']} "
        f"verified_feedback={st['feedback_verified']} mean_decide={st['mean_decide_ms']}ms"
    )

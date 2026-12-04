"""End-to-end tests for the Daydream proxy and unified sleep consolidator."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request
from fastapi.testclient import TestClient

from daydream.config import DaydreamPaths, RuntimeConfig
from daydream.memory.store import SkillEntry, SkillStore
from daydream.proxy.app import create_app
from daydream.sleep.consolidator import SleepConfig, SleepConsolidator
from daydream.steering.model import SteeringConfig, SteeringPolicy, save_policy


def _make_mock_upstream() -> tuple[FastAPI, list[dict[str, Any]]]:
    seen: list[dict[str, Any]] = []
    up = FastAPI()

    @up.post("/v1/chat/completions")
    async def chat(req: Request):
        body = await req.json()
        seen.append({"endpoint": "openai", "body": body})
        return {
            "id": "chatcmpl-test",
            "choices": [{"message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 4},
        }

    @up.post("/v1/messages")
    async def messages(req: Request):
        body = await req.json()
        seen.append({"endpoint": "anthropic", "body": body})
        return {
            "id": "msg_test",
            "type": "message",
            "role": "assistant",
            "content": [{"type": "text", "text": "ok"}],
        }

    return up, seen


def test_proxy_health_memory_feedback_and_sleep_dry_run(tmp_path: Path) -> None:
    paths = DaydreamPaths(state_dir=tmp_path / "state")
    assert paths.policy_ckpt is not None
    assert paths.memory_store is not None

    cfg = SteeringConfig(vocab_buckets=512, max_len=64, embed_dim=32, conv_channels=32, hidden_dim=64, generation=1)
    save_policy(SteeringPolicy(cfg), paths.policy_ckpt)

    store = SkillStore(paths.memory_store)
    store.upsert(
        SkillEntry(
            skill_id=SkillEntry.compute_id("Check git status first", "Always inspect git status before commit."),
            title="Check git status first",
            trigger="git commit status diff",
            rule="Run git status before staging files so untracked artifacts are not committed.",
            tags=["git"],
            confidence=0.95,
        )
    )
    store.save()

    app = create_app(RuntimeConfig(upstream_url="http://127.0.0.1:9999", device="cpu", paths=paths))
    with TestClient(app) as client:
        h = client.get("/health")
        assert h.status_code == 200
        data = h.json()
        assert data["policy_loaded"] is True
        assert data["policy_generation"] == 1
        assert data["memory_active_skills"] == 1

        m = client.get("/daydream/memory")
        assert m.status_code == 200
        assert m.json()["count"] == 1

        fb = client.post(
            "/daydream/feedback",
            json={
                "request_id": "req-1",
                "verified": True,
                "score": 1.0,
                "messages": [{"role": "user", "content": "Check git status before committing files"}],
                "assistant_message": {"role": "assistant", "content": "Running git status before staging files now."},
                "skill_ids": [store.all_skills()[0].skill_id],
            },
        )
        assert fb.status_code == 200
        assert fb.json()["skills_updated"] == 1
        assert fb.json()["skill_coverage"][store.all_skills()[0].skill_id] == "followed"

        st = client.get("/daydream/stats")
        assert st.status_code == 200
        assert st.json()["version"] == "0.3.0"
        assert "operator_stats" in st.json()

    # Unified sleep consolidator compiles the verified LoRA dataset from feedback in dry-run mode
    sleep_cfg = SleepConfig(upstream_url="http://127.0.0.1:9999/v1", device="cpu", dry_run=True)
    report = SleepConsolidator(paths, sleep_cfg).run_cycle()
    assert report["lora_dataset"]["n_pairs"] == 1
    assert "plasticity" in report
    assert paths.lora_dataset is not None and paths.lora_dataset.exists()
    rows = [json.loads(ln) for ln in paths.lora_dataset.read_text().splitlines() if ln.strip()]
    assert rows[0]["source"] == "skill_context_distill"
    assert rows[0]["context_distilled"] is True


def test_self_contained_demo(tmp_path: Path) -> None:
    from daydream.demo import run_demo

    summary = run_demo(state_dir=tmp_path / "demo", device="cpu", as_json=False)
    assert summary["health_initial"]["policy_loaded"] is True
    assert summary["turn_1_simple"]["skills_injected"] == []
    assert summary["turn_2_skill_matched"]["upstream_saw_memory_block"] is True
    assert summary["stats"]["memory_hits"] == 1
    assert summary["feedback"]["skills_updated"] == 1
    assert summary["sleep_consolidation"]["lora_sft_pairs"] == 1
    assert summary["sleep_consolidation"]["context_distilled"] is True
    assert summary["sleep_consolidation"]["skill_block_stripped_from_sft"] is True


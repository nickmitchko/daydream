"""Tests for Loop 2 (verified skill memory) and Loop 3 (verifier-gated LoRA)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from daydream.lora.adapter import LoRAGateConfig, check_lora_promotion_gate
from daydream.lora.dataset import build_verified_sft_dataset, extract_verified_lora_pairs
from daydream.memory.distiller import distill_skills_from_dreams
from daydream.memory.store import (
    SkillEntry,
    SkillStore,
    format_skills_for_prompt,
    inject_memory_into_messages,
)


class _StubClient:
    def query(self, messages: list[dict[str, Any]], **kwargs: Any) -> dict[str, Any]:
        return {
            "content": json.dumps(
                {
                    "admit": True,
                    "title": "Verify pytest target before editing",
                    "trigger": "python test failure pytest edit",
                    "rule": "Run the failing pytest node first to confirm the traceback before patching code.",
                    "tags": ["python", "pytest", "debugging"],
                }
            ),
            "error": None,
        }


def test_skill_store_upsert_bm25_and_outcome_pruning(tmp_path: Path) -> None:
    store_path = tmp_path / "skills.jsonl"
    store = SkillStore(store_path)

    e1 = SkillEntry(
        skill_id=SkillEntry.compute_id("Check vLLM health before load", "Poll /health before loading adapters."),
        title="Check vLLM health before load",
        trigger="vllm lora adapter load",
        rule="Poll the vLLM /health endpoint until 200 OK before calling /v1/load_lora_adapter.",
        tags=["vllm", "lora"],
        confidence=0.9,
    )
    e2 = SkillEntry(
        skill_id=SkillEntry.compute_id("Use strict JSON for tool calls", "Emit valid JSON objects."),
        title="Use strict JSON for tool calls",
        trigger="json tool call syntax error",
        rule="Always validate tool call arguments as strict double-quoted JSON objects.",
        tags=["tools", "json"],
        confidence=0.85,
    )

    _, is_new1 = store.upsert(e1)
    _, is_new2 = store.upsert(e2)
    assert is_new1 and is_new2
    store.save()

    reloaded = SkillStore(store_path)
    hits = reloaded.retrieve("how do I load a vllm lora adapter safely?", top_k=2, min_score=0.1)
    assert hits and hits[0][0].skill_id == e1.skill_id

    note = format_skills_for_prompt(hits[:1])
    msgs = inject_memory_into_messages([{"role": "user", "content": "load adapter"}], note)
    assert msgs[0]["role"] == "system"
    assert "Poll the vLLM /health" in msgs[0]["content"]

    # Repeated failures deactivate a bad skill automatically
    for _ in range(5):
        reloaded.record_outcome([e2.skill_id], success=False)
    active_ids = {s.skill_id for s in reloaded.all_skills(active_only=True)}
    assert e2.skill_id not in active_ids


def test_skill_distiller_from_contrastive_dreams(tmp_path: Path) -> None:
    store = SkillStore(tmp_path / "skills.jsonl")
    dreams = [
        {
            "id": "d1",
            "domain": "python",
            "messages": [{"role": "user", "content": "Fix failing pytest test in parser.py"}],
            "arms": {
                "nothink": {"score": 0.0, "completion_tokens": 40, "content": "Wrong guess"},
                "medium": {"score": 1.0, "completion_tokens": 120, "content": "Ran pytest, fixed bug"},
            },
        }
    ]
    report = distill_skills_from_dreams(dreams, store=store, client=_StubClient())  # type: ignore[arg-type]
    assert report["inserted"] == 1
    assert len(store) == 1


def test_lora_verified_dataset_filters_unverified_and_collapse(tmp_path: Path) -> None:
    dreams = [
        {
            "id": "good1",
            "domain": "math",
            "oracle_effort": "low",
            "messages": [{"role": "user", "content": "What is 17 * 23?"}],
            "arms": {
                "low": {"score": 1.0, "completion_tokens": 25, "content": "17 * 23 = 391."},
            },
        },
        {
            "id": "collapsed",
            "domain": "math",
            "oracle_effort": "low",
            "messages": [{"role": "user", "content": "Looping prompt"}],
            "arms": {
                "low": {"score": 1.0, "completion_tokens": 200, "content": "yes " * 100},
            },
        },
    ]
    feedback = [
        {
            "request_id": "fb1",
            "verified": True,
            "score": 1.0,
            "messages": [{"role": "user", "content": "Write hello"}],
            "assistant_message": {"role": "assistant", "content": "Hello world!"},
        },
        {
            "request_id": "fb_unverified",
            "verified": False,
            "score": 1.0,
            "messages": [{"role": "user", "content": "Unverified"}],
            "assistant_message": {"role": "assistant", "content": "Should be rejected"},
        },
    ]
    pairs = extract_verified_lora_pairs(dreams, feedback_rows=feedback, min_score=0.9)
    ids = {p["id"] for p in pairs}
    assert "dream:good1:low" in ids
    assert "feedback:fb1" in ids
    assert len(pairs) == 2

    dpath = tmp_path / "dreams.jsonl"
    dpath.write_text("\n".join(json.dumps(r) for r in dreams) + "\n")
    fpath = tmp_path / "fb.jsonl"
    fpath.write_text("\n".join(json.dumps(r) for r in feedback) + "\n")
    out_path = tmp_path / "sft.jsonl"
    stats = build_verified_sft_dataset(dpath, out_path, feedback_jsonl=fpath)
    assert stats["n_pairs"] == 2
    assert out_path.exists()

    ok, _ = check_lora_promotion_gate(200, 0.80, 0.84, 0.001, LoRAGateConfig(min_dataset_pairs=128))
    assert ok
    bad, reasons = check_lora_promotion_gate(20, 0.80, 0.81, 0.02, LoRAGateConfig(min_dataset_pairs=128))
    assert not bad and len(reasons) == 3

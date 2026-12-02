"""Tests for Loop 2 (falsification/revision/bandit memory) and Loop 3 (SkillDuet/ReSAIL LoRA)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from daydream.lora.adapter import (
    LoRAGateConfig,
    check_lora_promotion_gate,
    probe_model_lora_trainability,
    run_nightly_lora_cycle,
)
from daydream.lora.dataset import (
    build_verified_sft_dataset,
    extract_verified_lora_pairs,
    strip_daydream_memory_block,
)
from daydream.memory.distiller import (
    SkillDistiller,
    attribute_skill_coverage,
    distill_skills_from_dreams,
    extract_deviation_episodes,
    falsification_check,
)
from daydream.memory.meta import MetaExperience, MetaMemoryStore, compute_plasticity_metrics
from daydream.memory.store import (
    SkillEntry,
    SkillStore,
    format_skills_for_prompt,
    inject_memory_into_messages,
)


class _StubClient:
    def query(self, messages: list[dict[str, Any]], **kwargs: Any) -> dict[str, Any]:
        sys_msg = str(messages[0].get("content") or "")
        user_msg = str(messages[1].get("content") or "") if len(messages) > 1 else ""
        if "consolidation strategist" in sys_msg.lower():
            is_bridge = "operator: bridge" in user_msg.lower()
            return {
                "content": json.dumps(
                    {
                        "admit": True,
                        "title": "Check health then load LoRA" if is_bridge else "Verify pytest cleanly first",
                        "trigger": "vllm health lora adapter load" if is_bridge else "pytest python unit test failure",
                        "anti_trigger": "offline training merge" if is_bridge else "markdown readme docs",
                        "rule": (
                            "Poll vLLM /health until 200 OK, then submit /v1/load_lora_adapter with strict JSON payload."
                            if is_bridge
                            else "Run the targeted pytest node before editing Python code to isolate the real traceback."
                        ),
                        "tags": ["vllm", "lora"] if is_bridge else ["python", "pytest"],
                        "rationale": "Consolidated skills cleanly.",
                    }
                ),
                "error": None,
            }
        if "revision critic" in sys_msg.lower():
            return {
                "content": json.dumps(
                    {
                        "revise": True,
                        "trigger": "python pytest traceback failure",
                        "anti_trigger": "documentation markdown readme typo",
                        "rule": "Run only the specific failing pytest node before editing Python source files.",
                        "rationale": "Tightened trigger and anti_trigger boundary.",
                    }
                ),
                "error": None,
            }
        return {
            "content": json.dumps(
                {
                    "admit": True,
                    "title": "Verify pytest target before editing",
                    "trigger": "python test failure pytest edit",
                    "anti_trigger": "documentation markdown readme",
                    "rule": "Run the failing pytest node first to confirm the traceback before patching code.",
                    "tags": ["python", "pytest", "debugging"],
                }
            ),
            "error": None,
        }


def test_skill_store_bm25_anti_trigger_revision_rollback_and_coactivation(tmp_path: Path) -> None:
    store_path = tmp_path / "skills.jsonl"
    store = SkillStore(store_path)

    e1 = SkillEntry(
        skill_id=SkillEntry.compute_id("Check vLLM health before load", "Poll /health before loading adapters."),
        title="Check vLLM health before load",
        trigger="vllm lora adapter load",
        anti_trigger="offline training checkpoint merge",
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

    # Anti-trigger boundary suppresses retrieval when boundary terms match strongly
    blocked = reloaded.retrieve("offline training checkpoint merge vllm lora", top_k=2, min_score=0.1)
    assert all(s.skill_id != e1.skill_id for s, _ in blocked)

    note = format_skills_for_prompt(hits[:1])
    assert "Avoid when: offline training checkpoint merge" in note
    msgs = inject_memory_into_messages([{"role": "user", "content": "load adapter"}], note)
    assert msgs[0]["role"] == "system"
    assert "Poll the vLLM /health" in msgs[0]["content"]

    # Hebbian co-activation records joint wins
    reloaded.record_outcome([e1.skill_id, e2.skill_id], success=True)
    assert reloaded.get(e1.skill_id).co_activations[e2.skill_id] == 1  # type: ignore[union-attr]

    # Revision + automatic rollback after 2 immediate post-revision failures
    orig_rule = reloaded.get(e1.skill_id).rule  # type: ignore[union-attr]
    reloaded.revise_skill(e1.skill_id, new_rule="Bad experimental revision that breaks loading.")
    assert reloaded.get(e1.skill_id).revision == 2  # type: ignore[union-attr]
    reloaded.record_outcome([e1.skill_id], success=False)
    reloaded.record_outcome([e1.skill_id], success=False)
    rolled = reloaded.get(e1.skill_id)
    assert rolled is not None and rolled.revision == 1 and rolled.rule == orig_rule

    # Repeated failures deactivate a bad un-revised skill automatically
    for _ in range(6):
        reloaded.record_outcome([e2.skill_id], success=False)
    active_ids = {s.skill_id for s in reloaded.all_skills(active_only=True)}
    assert e2.skill_id not in active_ids


def test_falsification_gate_deviation_mining_and_revision(tmp_path: Path) -> None:
    store = SkillStore(tmp_path / "skills.jsonl")
    dreams = [
        {
            "id": "d1",
            "domain": "python",
            "oracle_effort": "medium",
            "messages": [{"role": "user", "content": "Fix failing pytest test in parser.py"}],
            "arms": {
                "nothink": {"score": 0.0, "completion_tokens": 40, "content": "Wrong guess"},
                "medium": {"score": 1.0, "completion_tokens": 120, "content": "Ran pytest, fixed bug"},
            },
        }
    ]
    trajs = [
        {
            "request_id": "t1",
            "messages": [
                {"role": "user", "content": "Run unit tests"},
                {"role": "tool", "content": "Traceback: KeyError: 'config'"},
                {"role": "assistant", "content": "Fixed missing key guard and re-ran tests cleanly."},
            ],
        }
    ]
    devs = extract_deviation_episodes(trajs)
    assert len(devs) == 1 and devs[0]["domain"] == "deviation_recovery"

    report = distill_skills_from_dreams(
        dreams,
        store=store,
        client=_StubClient(),  # type: ignore[arg-type]
        traj_rows=trajs,
    )
    assert report["inserted"] >= 1
    assert report["deviation_episodes"] == 1
    assert len(store) == 1

    # Over-broad candidate fails falsification check against easy nothink dreams
    broad = SkillEntry(
        skill_id="broad1",
        title="Code task",
        trigger="python function code",
        rule="Always think deeply about every python function code question.",
    )
    easy_dreams = [
        {"oracle_effort": "nothink", "messages": [{"role": "user", "content": f"write python function code {i}"}]}
        for i in range(6)
    ]
    passed, info = falsification_check(broad, easy_dreams, max_false_trigger_rate=0.35)
    assert not passed and info["reason"] == "over_broad_trigger"


def test_lora_skillduet_context_distillation_resail_anchor_and_preflight(tmp_path: Path) -> None:
    # Context distillation strips [Daydream Verified Memory] from training prompts
    mem_msgs = [
        {
            "role": "system",
            "content": "You are helpful.\n\n[Daydream Verified Memory — apply only when directly relevant:]\n- Rule: Be exact.",
        },
        {"role": "user", "content": "What is 17 * 23?"},
    ]
    cleaned, stripped = strip_daydream_memory_block(mem_msgs)
    assert stripped is True
    assert "[Daydream Verified Memory" not in cleaned[0]["content"]
    assert "You are helpful." in cleaned[0]["content"]

    dreams = [
        {
            "id": "good1",
            "domain": "math",
            "oracle_effort": "low",
            "messages": mem_msgs,
            "arms": {"low": {"score": 1.0, "completion_tokens": 25, "content": "17 * 23 = 391."}},
        },
        {
            "id": "collapsed",
            "domain": "math",
            "oracle_effort": "low",
            "messages": [{"role": "user", "content": "Looping prompt"}],
            "arms": {"low": {"score": 1.0, "completion_tokens": 200, "content": "yes " * 100}},
        },
    ]
    feedback = [
        {
            "request_id": "fb1",
            "verified": True,
            "score": 1.0,
            "skill_ids": ["s1"],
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
    anchors = [
        {
            "id": "a1",
            "domain": "anchor",
            "messages": [
                {"role": "user", "content": "Anchor question 1"},
                {"role": "assistant", "content": "Verified anchor answer 1."},
            ],
        }
    ]
    pairs = extract_verified_lora_pairs(
        dreams,
        feedback_rows=feedback,
        anchor_rows=anchors,
        min_score=0.9,
        anchor_ratio=0.34,
    )
    sources = {p["source"] for p in pairs}
    assert "skill_context_distill" in sources
    assert "anchor_replay" in sources
    assert all("[Daydream Verified Memory" not in str(p["messages"]) for p in pairs)

    dpath = tmp_path / "dreams.jsonl"
    dpath.write_text("\n".join(json.dumps(r) for r in dreams) + "\n")
    fpath = tmp_path / "fb.jsonl"
    fpath.write_text("\n".join(json.dumps(r) for r in feedback) + "\n")
    apath = tmp_path / "anchor.jsonl"
    apath.write_text("\n".join(json.dumps(r) for r in anchors) + "\n")
    out_path = tmp_path / "sft.jsonl"
    stats = build_verified_sft_dataset(dpath, out_path, feedback_jsonl=fpath, anchor_jsonl=apath)
    assert stats["n_pairs"] == 3
    assert stats["n_context_distilled"] == 2

    # Preflight correctly detects ModelOpt MIXED_PRECISION quantized checkpoints as non-HF-trainable
    fake_model = tmp_path / "fake_qwen4_nvfp4"
    fake_model.mkdir()
    (fake_model / "config.json").write_text(
        json.dumps({"model_type": "qwen4_exp", "architectures": ["Qwen4ExpForConditionalGeneration"]})
    )
    (fake_model / "hf_quant_config.json").write_text(
        json.dumps({"quantization": {"quant_algo": "MIXED_PRECISION"}})
    )
    probe = probe_model_lora_trainability(fake_model)
    assert probe["trainable"] is False
    assert probe["quant_algo"] == "MIXED_PRECISION"

    nightly = run_nightly_lora_cycle(
        base_model=str(fake_model),
        dataset_jsonl=out_path,
        lora_root=tmp_path / "adapters",
        gate=LoRAGateConfig(min_dataset_pairs=1),
        dry_run=True,
    )
    assert nightly["status"] == "skipped"

    ok, _ = check_lora_promotion_gate(200, 0.80, 0.84, 0.001, LoRAGateConfig(min_dataset_pairs=128))
    assert ok
    bad, reasons = check_lora_promotion_gate(20, 0.80, 0.81, 0.02, LoRAGateConfig(min_dataset_pairs=128))
    assert not bad and len(reasons) == 3


def test_v03_coverage_sim_volatility_evodisco_and_plasticity(tmp_path: Path) -> None:
    store = SkillStore(tmp_path / "skills.jsonl")
    meta = MetaMemoryStore(tmp_path / "meta_memory.jsonl")

    s_a = SkillEntry(
        skill_id="sk_a",
        title="Run pytest node first",
        trigger="pytest python test failure",
        rule="Run pytest on the failing test node to capture the traceback before editing.",
        tags=["python", "pytest"],
        verified_wins=3,
    )
    s_b = SkillEntry(
        skill_id="sk_b",
        title="Inspect pytest traceback first",
        trigger="pytest python unit test traceback",
        rule="Inspect the failing pytest test traceback before editing Python source code.",
        tags=["python", "pytest"],
        verified_wins=2,
    )
    store.upsert(s_a, dedup_jaccard=0.99)
    store.upsert(s_b, dedup_jaccard=0.99)

    # 1. SkillPlumber coverage attribution: followed vs ignored vs uncovered
    msgs = [{"role": "user", "content": "Fix failing pytest python test in parser.py"}]
    assert attribute_skill_coverage(s_a, msgs, {"content": "Running pytest on the failing node to inspect the traceback."}) == "followed"
    assert attribute_skill_coverage(s_a, msgs, {"content": "Looks fine, merging PR now."}) == "ignored"
    assert attribute_skill_coverage(s_a, [{"role": "user", "content": "Bake chocolate cake"}], {"content": "Preheat oven."}) == "uncovered"

    # Ignored outcome increments ignored_count without punishing verified_losses
    losses_before = s_a.verified_losses
    store.record_outcome(["sk_a"], success=False, coverage_by_skill={"sk_a": "ignored"})
    assert store.get("sk_a").ignored_count == 1  # type: ignore[union-attr]
    assert store.get("sk_a").verified_losses == losses_before  # type: ignore[union-attr]

    # 2. SkillAdam volatility & edit_budget freeze on oscillating skill
    osc = SkillEntry(
        skill_id="sk_osc",
        title="Oscillating rule",
        trigger="deploy kubernetes yaml",
        rule="Validate kubernetes manifests with kubectl dry-run before applying.",
        verified_wins=2,
        verified_losses=3,
        recent_outcomes=[1, 0, 1, 0, 1, 0, 1, 0],
    )
    assert osc.volatility() >= 0.72
    assert osc.edit_budget() == "frozen"
    store.upsert(osc)

    distiller = SkillDistiller(client=_StubClient())  # type: ignore[arg-type]
    rev_counts = distiller.revise_struggling_skills(store, feedback_rows=[], meta_memory=meta)
    assert rev_counts["frozen_skipped"] == 1
    assert len(meta) >= 1 and meta.all_records()[-1].verdict == "rejected"

    # 3. SIM hindsight formatting & EvoDisco operator bandit + abstract/bridge consolidation
    hints = meta.format_hindsight_hints(query="deploy kubernetes yaml")
    assert "REJECTED" in hints
    store.record_outcome(["sk_a", "sk_b"], success=True)
    store.record_outcome(["sk_a", "sk_b"], success=True)
    evo = distiller.consolidate_library_evodisco(store, dream_rows=[], meta_memory=meta, max_ops=2)
    assert evo["abstracted"] + evo["bridged"] >= 1
    assert meta.operator_stats()["abstract"]["pulls"] + meta.operator_stats()["bridge"]["pulls"] >= 1

    # 4. Agent Plasticity telemetry across cycles
    meta.append(MetaExperience(target_kind="skill", target_id="sk_a", operator="refine", problem_cluster="pytest", rationale="ok", verdict="accepted", observed_delta=0.1))
    p1 = compute_plasticity_metrics([], dream_tokens=2000, heldout_score=0.82, active_skills=2, mean_skill_confidence=0.80, accepted_edits=2, rejected_edits=0)
    p2 = compute_plasticity_metrics([p1], dream_tokens=2000, heldout_score=0.86, active_skills=3, mean_skill_confidence=0.84, accepted_edits=3, rejected_edits=1)
    assert p2["cycle"] == 2
    assert p2["delta_heldout_score"] == 0.04
    assert p2["plasticity_per_1k_tokens"] == 0.02
    assert p2["edit_acceptance_rate"] == 0.75


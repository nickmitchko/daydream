"""Tests for Loop 1: steering features, model, oracle scoring, training & gating."""

from __future__ import annotations

from pathlib import Path

import torch

from daydream.steering.features import (
    NUM_STRUCTURAL_FEATURES,
    canonical_tool_family,
    extract_features,
    hash_tokenize,
)
from daydream.steering.model import SteeringConfig, SteeringPolicy, load_policy, save_policy
from daydream.steering.oracle import (
    STANDARD_AGENT_TOOLS,
    convert_text_tool_history_to_openai,
    score_tool_response,
    score_verifiable_answer,
    select_pareto_effort,
)
from daydream.steering.trainer import check_promotion_gate


def test_feature_extraction_and_hash_determinism() -> None:
    msgs = [
        {"role": "system", "content": "You are a coding assistant."},
        {"role": "user", "content": "Read /app/src/main.py and fix the Traceback error on line 42?"},
    ]
    ids1, struct1, tail1 = extract_features(msgs, tools=STANDARD_AGENT_TOOLS)
    ids2, struct2, tail2 = extract_features(msgs, tools=STANDARD_AGENT_TOOLS)
    assert ids1 == ids2
    assert struct1 == struct2
    assert tail1 == tail2
    assert len(struct1) == NUM_STRUCTURAL_FEATURES
    assert struct1[10] == 1.0  # has_tools_schema
    assert struct1[14] == 1.0  # error marker
    assert canonical_tool_family("grep") == "Read"
    assert canonical_tool_family("apply_patch") == "Edit"
    assert hash_tokenize("") == [0]


def test_policy_forward_save_load_roundtrip(tmp_path: Path) -> None:
    cfg = SteeringConfig(vocab_buckets=512, max_len=64, embed_dim=32, conv_channels=32, hidden_dim=64, generation=3)
    model = SteeringPolicy(cfg)
    dec = model.decide([{"role": "user", "content": "Prove Fermat's theorem step by step."}], device="cpu")
    assert dec["action"] in ("nothink", "low", "medium", "xhigh")
    assert 0.0 <= dec["p_risk"] <= 1.0
    assert 0.0 <= dec["p_tool"] <= 1.0
    assert dec["generation"] == 3

    ckpt = tmp_path / "policy.pt"
    save_policy(model, ckpt, metrics={"acc": 0.91})
    loaded, metrics = load_policy(ckpt, device="cpu")
    assert metrics["acc"] == 0.91
    assert loaded.cfg.generation == 3

    # Legacy FlowSteer checkpoint compatibility (unknown config keys ignored)
    raw = torch.load(ckpt, map_location="cpu", weights_only=False)
    raw["config"]["legacy_unknown_field"] = 123
    legacy_ckpt = tmp_path / "legacy.pt"
    torch.save(raw, legacy_ckpt)
    loaded_legacy, _ = load_policy(legacy_ckpt, device="cpu")
    assert loaded_legacy.cfg.generation == 3


def test_oracle_scorers_and_pareto_selection() -> None:
    sc, _ = score_verifiable_answer({"content": "Therefore FINAL: 42"}, "42")
    assert sc == 1.0

    sc_tool, _ = score_tool_response(
        {"tool_calls": [{"function": {"name": "Read", "arguments": '{"file_path": "/a/b.py"}'}}]},
        expected_has_tool=True,
        expected_tool_name="Read",
        expected_tool_args={"file_path": "/x/b.py"},
    )
    assert sc_tool == 1.0

    arms = {
        "nothink": {"score": 1.0, "completion_tokens": 20, "wall_s": 0.2},
        "low": {"score": 1.0, "completion_tokens": 80, "wall_s": 0.5},
        "medium": {"score": 1.0, "completion_tokens": 180, "wall_s": 1.0},
        "xhigh": {"score": 1.0, "completion_tokens": 400, "wall_s": 2.0},
    }
    best, risky = select_pareto_effort(arms)
    assert best == "nothink"
    assert risky is False

    arms_hard = {
        "nothink": {"score": 0.0, "completion_tokens": 20, "wall_s": 0.2},
        "low": {"score": 0.0, "completion_tokens": 80, "wall_s": 0.5},
        "medium": {"score": 1.0, "completion_tokens": 180, "wall_s": 1.0},
        "xhigh": {"score": 1.0, "completion_tokens": 400, "wall_s": 2.0},
    }
    best2, risky2 = select_pareto_effort(arms_hard)
    assert best2 == "medium"
    assert risky2 is True

    converted = convert_text_tool_history_to_openai(
        [
            {"role": "assistant", "content": '[tool call: Read] {"file_path": "a.py"}'},
            {"role": "user", "content": "[tool result]\nprint(1)"},
        ]
    )
    assert converted[0]["role"] == "user"
    assert converted[1]["tool_calls"][0]["function"]["name"] == "Read"
    assert converted[2]["role"] == "tool"


def test_promotion_gate_strictness() -> None:
    cand = {"routed": {"accuracy": 0.90, "acc_delta_vs_xhigh": 0.01, "token_savings_vs_xhigh": 0.25}}
    inc = {"routed": {"accuracy": 0.88, "acc_delta_vs_xhigh": -0.01, "token_savings_vs_xhigh": 0.15}}
    ok, reasons = check_promotion_gate(cand, inc, candidate_tool_eval={"auroc": 0.95})
    assert ok and reasons == []

    bad = {"routed": {"accuracy": 0.80, "acc_delta_vs_xhigh": -0.09, "token_savings_vs_xhigh": 0.40}}
    ok2, reasons2 = check_promotion_gate(bad, inc)
    assert not ok2 and len(reasons2) >= 1

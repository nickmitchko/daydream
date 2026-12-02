"""Compact GPU-accelerated multi-head steering policy (~2.79M params)."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .features import (
    ACTION_NAMES,
    EFFORT_TO_TEMPLATE_KWARGS,
    NUM_ACTIONS,
    NUM_STRUCTURAL_FEATURES,
    NUM_TOOL_FAMILIES,
    TOOL_FAMILIES,
    extract_features,
)


@dataclass
class SteeringConfig:
    vocab_buckets: int = 16384
    max_len: int = 256
    embed_dim: int = 128
    conv_channels: int = 128
    hidden_dim: int = 256
    num_structural: int = NUM_STRUCTURAL_FEATURES
    num_actions: int = NUM_ACTIONS
    num_tool_families: int = NUM_TOOL_FAMILIES
    dropout: float = 0.15
    nothink_max_risk: float = 0.25
    nothink_min_prob: float = 0.55
    low_max_risk: float = 0.55
    tool_threshold: float = 0.50
    dream_uncertainty_entropy: float = 0.75
    version: str = "daydream-steer-v1"
    generation: int = 0


class _ConvBlock(nn.Module):
    def __init__(self, channels: int, kernel_size: int, dropout: float) -> None:
        super().__init__()
        self.conv = nn.Conv1d(channels, channels * 2, kernel_size, padding=kernel_size // 2)
        self.norm = nn.GroupNorm(8, channels)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.glu(self.conv(x), dim=1)
        h = self.drop(self.norm(h))
        return x + h


class SteeringPolicy(nn.Module):
    def __init__(self, cfg: SteeringConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or SteeringConfig()
        c = self.cfg

        self.emb = nn.Embedding(c.vocab_buckets, c.embed_dim, padding_idx=0)
        self.emb_drop = nn.Dropout(c.dropout)

        self.proj_in = nn.Conv1d(c.embed_dim, c.conv_channels, kernel_size=1)
        self.conv3 = _ConvBlock(c.conv_channels, 3, c.dropout)
        self.conv5 = _ConvBlock(c.conv_channels, 5, c.dropout)
        self.conv7 = _ConvBlock(c.conv_channels, 7, c.dropout)
        self.attn_pool = nn.Linear(c.conv_channels, 1)

        self.struct_net = nn.Sequential(
            nn.LayerNorm(c.num_structural),
            nn.Linear(c.num_structural, c.conv_channels),
            nn.SiLU(),
            nn.Dropout(c.dropout),
            nn.Linear(c.conv_channels, c.conv_channels),
            nn.SiLU(),
        )

        fused_in = c.conv_channels * 3
        self.trunk = nn.Sequential(
            nn.LayerNorm(fused_in),
            nn.Linear(fused_in, c.hidden_dim),
            nn.SiLU(),
            nn.Dropout(c.dropout),
            nn.Linear(c.hidden_dim, c.hidden_dim),
            nn.SiLU(),
            nn.Dropout(c.dropout),
        )

        self.effort_head = nn.Linear(c.hidden_dim, c.num_actions)
        self.tool_head = nn.Linear(c.hidden_dim, 1)
        self.tool_family_head = nn.Linear(c.hidden_dim, c.num_tool_families)
        self.risk_head = nn.Linear(c.hidden_dim, 1)

    def forward(
        self,
        token_ids: torch.Tensor,
        struct_feats: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        mask = token_ids != 0
        x = self.emb_drop(self.emb(token_ids)).transpose(1, 2)
        h = self.conv7(self.conv5(self.conv3(self.proj_in(x))))

        ht = h.transpose(1, 2)
        attn_scores = self.attn_pool(ht).squeeze(-1).masked_fill(~mask, -1e4)
        attn_w = torch.softmax(attn_scores, dim=-1).unsqueeze(-1)
        pooled_attn = (ht * attn_w).sum(dim=1)

        masked_h = ht.masked_fill(~mask.unsqueeze(-1), -1e4)
        pooled_max = masked_h.max(dim=1).values
        any_valid = mask.any(dim=1, keepdim=True)
        pooled_max = torch.where(any_valid, pooled_max, torch.zeros_like(pooled_max))

        s = self.struct_net(struct_feats)
        z = self.trunk(torch.cat([pooled_attn, pooled_max, s], dim=-1))

        return {
            "effort_logits": self.effort_head(z),
            "tool_logit": self.tool_head(z).squeeze(-1),
            "tool_family_logits": self.tool_family_head(z),
            "risk_logit": self.risk_head(z).squeeze(-1),
        }

    @torch.no_grad()
    def decide(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        device: str | torch.device | None = None,
    ) -> dict[str, Any]:
        self.eval()
        dev = device or next(self.parameters()).device
        tok_ids, struct, _ = extract_features(
            messages,
            tools=tools,
            vocab_buckets=self.cfg.vocab_buckets,
            max_len=self.cfg.max_len,
        )
        t_tok = torch.tensor([tok_ids], dtype=torch.long, device=dev)
        t_str = torch.tensor([struct], dtype=torch.float32, device=dev)

        out = self.forward(t_tok, t_str)
        probs = torch.softmax(out["effort_logits"][0], dim=-1)
        effort_probs = {ACTION_NAMES[i]: float(probs[i].item()) for i in range(NUM_ACTIONS)}
        p_tool = float(torch.sigmoid(out["tool_logit"][0]).item())
        p_risk = float(torch.sigmoid(out["risk_logit"][0]).item())
        fam_idx = int(torch.softmax(out["tool_family_logits"][0], dim=-1).argmax().item())
        entropy = float(-(probs * torch.log(probs.clamp_min(1e-8))).sum().item())

        raw_action = ACTION_NAMES[int(probs.argmax().item())]
        if p_risk <= self.cfg.nothink_max_risk and effort_probs["nothink"] >= self.cfg.nothink_min_prob:
            action = "nothink"
        elif raw_action == "nothink":
            action = "low" if p_risk <= self.cfg.low_max_risk else "medium"
        elif raw_action == "low" and p_risk > self.cfg.low_max_risk:
            action = "medium" if effort_probs["medium"] >= effort_probs["xhigh"] else "xhigh"
        else:
            action = raw_action

        if struct[12] > 0.5 and action == "nothink" and p_risk > 0.15:
            action = "low"

        dream_candidate = bool(
            entropy >= self.cfg.dream_uncertainty_entropy or (0.20 <= p_risk <= 0.65)
        )

        return {
            "action": action,
            "raw_action": raw_action,
            "chat_template_kwargs": dict(EFFORT_TO_TEMPLATE_KWARGS[action]),
            "effort_probs": effort_probs,
            "p_tool": p_tool,
            "pred_tool_call": p_tool >= self.cfg.tool_threshold,
            "pred_tool_family": TOOL_FAMILIES[fam_idx],
            "p_risk": p_risk,
            "entropy": entropy,
            "dream_candidate": dream_candidate,
            "version": self.cfg.version,
            "generation": self.cfg.generation,
        }


def save_policy(
    model: SteeringPolicy,
    path: str | Path,
    metrics: dict[str, Any] | None = None,
) -> Path:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "config": asdict(model.cfg),
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "metrics": metrics or {},
    }
    tmp_path = out_path.with_suffix(".pt.tmp")
    torch.save(payload, tmp_path)
    tmp_path.replace(out_path)
    meta_path = out_path.with_suffix(".json")
    meta_path.write_text(
        json.dumps({"config": payload["config"], "metrics": payload["metrics"]}, indent=2) + "\n"
    )
    return out_path


def load_policy(
    path: str | Path,
    device: str | torch.device = "cpu",
) -> tuple[SteeringPolicy, dict[str, Any]]:
    """Load either a Daydream checkpoint or a legacy FlowSteer-RSI checkpoint seamlessly."""
    payload = torch.load(Path(path), map_location=device, weights_only=False)
    valid_keys = {f.name for f in fields(SteeringConfig)}
    raw_cfg = {k: v for k, v in payload["config"].items() if k in valid_keys}
    cfg = SteeringConfig(**raw_cfg)
    model = SteeringPolicy(cfg).to(device)
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model, payload.get("metrics", {})

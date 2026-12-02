"""Centralized environment-driven runtime configuration for Daydream."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import torch


def resolve_device(requested: str | None = None) -> str:
    req = (requested or os.environ.get("DAYDREAM_DEVICE", "auto")).strip().lower()
    if req in ("", "auto"):
        return "cuda" if torch.cuda.is_available() else "cpu"
    if req.startswith("cuda") and not torch.cuda.is_available():
        return "cpu"
    return req


@dataclass
class DaydreamPaths:
    state_dir: Path = field(default_factory=lambda: Path(os.environ.get("DAYDREAM_STATE_DIR", "state")))
    policy_ckpt: Path | None = None
    traj_log: Path | None = None
    dreams_jsonl: Path | None = None
    feedback_jsonl: Path | None = None
    memory_store: Path | None = None
    meta_memory: Path | None = None
    plasticity_log: Path | None = None
    lora_dataset: Path | None = None
    lora_anchor: Path | None = None
    lora_dir: Path | None = None

    def __post_init__(self) -> None:
        self.state_dir = Path(self.state_dir)
        self.policy_ckpt = Path(
            self.policy_ckpt
            or os.environ.get("DAYDREAM_POLICY_CKPT")
            or (self.state_dir / "policies" / "policy_latest.pt")
        )
        self.traj_log = Path(
            self.traj_log
            or os.environ.get("DAYDREAM_TRAJ_LOG")
            or (self.state_dir / "trajectories" / "live_trajectories.jsonl")
        )
        self.dreams_jsonl = Path(
            self.dreams_jsonl
            or os.environ.get("DAYDREAM_DREAMS_JSONL")
            or (self.state_dir / "dreams" / "sleep_dreams.jsonl")
        )
        self.feedback_jsonl = Path(
            self.feedback_jsonl
            or os.environ.get("DAYDREAM_FEEDBACK_JSONL")
            or (self.state_dir / "trajectories" / "feedback.jsonl")
        )
        self.memory_store = Path(
            self.memory_store
            or os.environ.get("DAYDREAM_MEMORY_STORE")
            or (self.state_dir / "memory" / "skills.jsonl")
        )
        self.meta_memory = Path(
            self.meta_memory
            or os.environ.get("DAYDREAM_META_MEMORY")
            or (self.state_dir / "memory" / "meta_memory.jsonl")
        )
        self.plasticity_log = Path(
            self.plasticity_log
            or os.environ.get("DAYDREAM_PLASTICITY_LOG")
            or (self.state_dir / "sleep_plasticity.jsonl")
        )
        self.lora_dataset = Path(
            self.lora_dataset
            or os.environ.get("DAYDREAM_LORA_DATASET")
            or (self.state_dir / "lora" / "verified_sft.jsonl")
        )
        self.lora_anchor = Path(
            self.lora_anchor
            or os.environ.get("DAYDREAM_LORA_ANCHOR")
            or (self.state_dir / "lora" / "anchor_replay.jsonl")
        )
        self.lora_dir = Path(
            self.lora_dir
            or os.environ.get("DAYDREAM_LORA_DIR")
            or (self.state_dir / "lora" / "adapters")
        )


@dataclass
class RuntimeConfig:
    upstream_url: str = field(
        default_factory=lambda: os.environ.get("DAYDREAM_UPSTREAM_URL", "http://localhost:8000").rstrip("/")
    )
    model_name: str = field(
        default_factory=lambda: os.environ.get("DAYDREAM_MODEL", "default")
    )
    mode: str = field(
        default_factory=lambda: os.environ.get("DAYDREAM_MODE", "active").lower()
    )
    device: str = field(default_factory=lambda: resolve_device(None))
    memory_enabled: bool = field(
        default_factory=lambda: os.environ.get("DAYDREAM_MEMORY_ENABLED", "true").lower() in ("1", "true", "yes")
    )
    memory_top_k: int = field(
        default_factory=lambda: int(os.environ.get("DAYDREAM_MEMORY_TOP_K", "3"))
    )
    memory_min_score: float = field(
        default_factory=lambda: float(os.environ.get("DAYDREAM_MEMORY_MIN_SCORE", "0.22"))
    )
    active_lora_name: str | None = field(
        default_factory=lambda: os.environ.get("DAYDREAM_ACTIVE_LORA") or None
    )
    paths: DaydreamPaths = field(default_factory=DaydreamPaths)

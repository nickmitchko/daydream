"""Command-line interface for Daydream RSI (`daydream serve`, `daydream sleep`, `daydream lora`, ...)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import uvicorn

from .config import DaydreamPaths, RuntimeConfig, resolve_device
from .lora.adapter import VLLMLoRAManager, train_lora_adapter
from .lora.dataset import build_verified_sft_dataset
from .memory.store import SkillStore
from .proxy.app import create_app
from .sleep.consolidator import SleepConfig, SleepConsolidator


def _cmd_serve(args: argparse.Namespace) -> int:
    cfg = RuntimeConfig(
        upstream_url=args.upstream,
        mode=args.mode,
        device=resolve_device(args.device),
        memory_enabled=not args.disable_memory,
        memory_top_k=args.memory_top_k,
        active_lora_name=args.active_lora or None,
        paths=DaydreamPaths(
            state_dir=Path(args.state_dir),
            policy_ckpt=Path(args.policy_ckpt) if args.policy_ckpt else None,
            traj_log=Path(args.traj_log) if args.traj_log else None,
            memory_store=Path(args.memory_store) if args.memory_store else None,
        ),
    )
    app = create_app(cfg)
    uvicorn.run(app, host=args.host, port=args.port, log_level=args.log_level)
    return 0


def _cmd_sleep(args: argparse.Namespace) -> int:
    paths = DaydreamPaths(
        state_dir=Path(args.state_dir),
        policy_ckpt=Path(args.policy_ckpt) if args.policy_ckpt else None,
        traj_log=Path(args.traj_log) if args.traj_log else None,
        dreams_jsonl=Path(args.dreams_jsonl) if args.dreams_jsonl else None,
        memory_store=Path(args.memory_store) if args.memory_store else None,
        lora_dataset=Path(args.lora_dataset) if args.lora_dataset else None,
    )
    cfg = SleepConfig(
        upstream_url=args.upstream,
        model_name=args.model,
        device=resolve_device(args.device),
        base_oracle_jsonl=Path(args.base_oracle) if args.base_oracle else None,
        tool_corpus_jsonl=Path(args.tool_corpus) if args.tool_corpus else None,
        reasoning_corpus_jsonl=Path(args.reasoning_corpus) if args.reasoning_corpus else None,
        max_dreams=args.max_dreams,
        min_new_dreams_for_retrain=args.min_new_dreams,
        epochs=args.epochs,
        distill_memory=not args.no_memory_distill,
        compile_lora_dataset=not args.no_lora_dataset,
        dry_run=args.dry_run,
    )
    report = SleepConsolidator(paths, cfg).run_cycle()
    print(json.dumps(report, indent=2))
    return 0


def _cmd_memory(args: argparse.Namespace) -> int:
    paths = DaydreamPaths(
        state_dir=Path(args.state_dir),
        memory_store=Path(args.memory_store) if args.memory_store else None,
    )
    assert paths.memory_store is not None
    store = SkillStore(paths.memory_store)
    if args.query:
        hits = store.retrieve(args.query, top_k=args.top_k, min_score=0.0)
        out: list[dict[str, Any]] = [
            {"score": score, "skill_id": s.skill_id, "title": s.title, "rule": s.rule, "tags": s.tags}
            for s, score in hits
        ]
        print(json.dumps(out, indent=2))
    else:
        skills = store.all_skills(active_only=not args.all)
        print(
            json.dumps(
                [
                    {
                        "skill_id": s.skill_id,
                        "active": s.active,
                        "confidence": round(s.effective_confidence(), 4),
                        "title": s.title,
                        "rule": s.rule,
                    }
                    for s in skills
                ],
                indent=2,
            )
        )
    return 0


def _cmd_lora(args: argparse.Namespace) -> int:
    paths = DaydreamPaths(state_dir=Path(args.state_dir))
    if args.lora_cmd == "build-dataset":
        res = build_verified_sft_dataset(
            dream_jsonl=args.dreams_jsonl or paths.dreams_jsonl,
            out_jsonl=args.out or paths.lora_dataset,
            feedback_jsonl=args.feedback_jsonl or paths.feedback_jsonl,
            min_score=args.min_score,
        )
        print(json.dumps(res, indent=2))
        return 0
    if args.lora_cmd == "train":
        res = train_lora_adapter(
            base_model=args.base_model,
            dataset_jsonl=args.dataset or paths.lora_dataset,
            output_dir=args.output_dir,
            rank=args.rank,
            alpha=args.alpha,
            epochs=args.epochs,
            lr=args.lr,
            dry_run=args.dry_run,
        )
        print(json.dumps(res, indent=2))
        return 0
    if args.lora_cmd == "load":
        mgr = VLLMLoRAManager(base_url=args.upstream)
        print(json.dumps(mgr.load_adapter(args.name, args.path), indent=2))
        return 0
    if args.lora_cmd == "unload":
        mgr = VLLMLoRAManager(base_url=args.upstream)
        print(json.dumps(mgr.unload_adapter(args.name), indent=2))
        return 0
    return 1


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="daydream", description="Daydream three-timescale RSI stack for LLMs.")
    sub = p.add_subparsers(dest="cmd", required=True)

    sp_serve = sub.add_parser("serve", help="Run the Daydream RSI reverse proxy.")
    sp_serve.add_argument("--host", default="0.0.0.0")
    sp_serve.add_argument("--port", type=int, default=8105)
    sp_serve.add_argument("--upstream", default="http://localhost:8000")
    sp_serve.add_argument("--state-dir", default="state")
    sp_serve.add_argument("--policy-ckpt", default=None)
    sp_serve.add_argument("--traj-log", default=None)
    sp_serve.add_argument("--memory-store", default=None)
    sp_serve.add_argument("--mode", choices=("active", "shadow"), default="active")
    sp_serve.add_argument("--device", default="auto")
    sp_serve.add_argument("--disable-memory", action="store_true")
    sp_serve.add_argument("--memory-top-k", type=int, default=3)
    sp_serve.add_argument("--active-lora", default="")
    sp_serve.add_argument("--log-level", default="info")
    sp_serve.set_defaults(func=_cmd_serve)

    sp_sleep = sub.add_parser("sleep", help="Run a unified sleep consolidation cycle (Loops 1, 2, 3).")
    sp_sleep.add_argument("--upstream", default="http://localhost:8000/v1")
    sp_sleep.add_argument("--model", default="default")
    sp_sleep.add_argument("--state-dir", default="state")
    sp_sleep.add_argument("--policy-ckpt", default=None)
    sp_sleep.add_argument("--traj-log", default=None)
    sp_sleep.add_argument("--dreams-jsonl", default=None)
    sp_sleep.add_argument("--memory-store", default=None)
    sp_sleep.add_argument("--lora-dataset", default=None)
    sp_sleep.add_argument("--base-oracle", default=None)
    sp_sleep.add_argument("--tool-corpus", default=None)
    sp_sleep.add_argument("--reasoning-corpus", default=None)
    sp_sleep.add_argument("--max-dreams", type=int, default=16)
    sp_sleep.add_argument("--min-new-dreams", type=int, default=8)
    sp_sleep.add_argument("--epochs", type=int, default=16)
    sp_sleep.add_argument("--device", default="auto")
    sp_sleep.add_argument("--no-memory-distill", action="store_true")
    sp_sleep.add_argument("--no-lora-dataset", action="store_true")
    sp_sleep.add_argument("--dry-run", action="store_true")
    sp_sleep.set_defaults(func=_cmd_sleep)

    sp_mem = sub.add_parser("memory", help="Inspect or query the verified skill memory store.")
    sp_mem.add_argument("--state-dir", default="state")
    sp_mem.add_argument("--memory-store", default=None)
    sp_mem.add_argument("--query", default="")
    sp_mem.add_argument("--top-k", type=int, default=5)
    sp_mem.add_argument("--all", action="store_true")
    sp_mem.set_defaults(func=_cmd_memory)

    sp_lora = sub.add_parser("lora", help="Manage verifier-gated LoRA datasets, training, and vLLM hot-swaps.")
    sp_lora.add_argument("--state-dir", default="state")
    lora_sub = sp_lora.add_subparsers(dest="lora_cmd", required=True)

    sp_lb = lora_sub.add_parser("build-dataset", help="Compile verified SFT JSONL from dreams + feedback.")
    sp_lb.add_argument("--dreams-jsonl", default=None)
    sp_lb.add_argument("--feedback-jsonl", default=None)
    sp_lb.add_argument("--out", default=None)
    sp_lb.add_argument("--min-score", type=float, default=0.90)

    sp_lt = lora_sub.add_parser("train", help="Train a LoRA adapter on the verified dataset.")
    sp_lt.add_argument("--base-model", required=True)
    sp_lt.add_argument("--dataset", default=None)
    sp_lt.add_argument("--output-dir", required=True)
    sp_lt.add_argument("--rank", type=int, default=16)
    sp_lt.add_argument("--alpha", type=int, default=32)
    sp_lt.add_argument("--epochs", type=int, default=2)
    sp_lt.add_argument("--lr", type=float, default=1e-4)
    sp_lt.add_argument("--dry-run", action="store_true")

    sp_ll = lora_sub.add_parser("load", help="Hot-load a promoted LoRA adapter into vLLM.")
    sp_ll.add_argument("--upstream", default="http://localhost:8000/v1")
    sp_ll.add_argument("--name", required=True)
    sp_ll.add_argument("--path", required=True)

    sp_lu = lora_sub.add_parser("unload", help="Unload a LoRA adapter from vLLM.")
    sp_lu.add_argument("--upstream", default="http://localhost:8000/v1")
    sp_lu.add_argument("--name", required=True)

    sp_lora.set_defaults(func=_cmd_lora)
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())

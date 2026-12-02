"""Daydream RSI reverse proxy for vLLM / SGLang / OpenAI-compatible servers.

Integrates:
  - Loop 1 (Steering): Sub-5ms GPU neural policy setting per-turn effort (`chat_template_kwargs`)
  - Loop 2 (Memory):   BM25 verified skill retrieval injected cleanly into the system prompt
  - Loop 3 (LoRA):     Optional active LoRA adapter routing + `/daydream/feedback` external
                       verifier ingestion for verified SFT dataset curation
  - Zero-downtime hot-reload of both the steering policy checkpoint and skill store
"""

from __future__ import annotations

import json
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import httpx
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import JSONResponse, StreamingResponse

from ..config import DaydreamPaths, RuntimeConfig, resolve_device
from ..memory.distiller import attribute_skill_coverage
from ..memory.meta import MetaExperience, MetaMemoryStore
from ..memory.store import SkillStore, format_skills_for_prompt, inject_memory_into_messages
from ..steering.features import ACTION_NAMES, EFFORT_TO_TEMPLATE_KWARGS, render_tail_text
from ..steering.model import SteeringPolicy, load_policy


def _anthropic_to_openai_messages(body: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]] | None]:
    msgs: list[dict[str, Any]] = []
    sys_content = body.get("system")
    if isinstance(sys_content, str) and sys_content:
        msgs.append({"role": "system", "content": sys_content})
    elif isinstance(sys_content, list):
        txt = "\n".join(b.get("text", "") for b in sys_content if isinstance(b, dict) and b.get("type") == "text")
        if txt:
            msgs.append({"role": "system", "content": txt})

    for m in body.get("messages") or []:
        role = m.get("role", "user")
        content = m.get("content")
        if isinstance(content, list):
            parts: list[str] = []
            for blk in content:
                if not isinstance(blk, dict):
                    continue
                btype = blk.get("type")
                if btype == "text":
                    parts.append(str(blk.get("text", "")))
                elif btype == "tool_use":
                    parts.append(f"[tool call: {blk.get('name')}] {json.dumps(blk.get('input') or {})}")
                elif btype == "tool_result":
                    c = blk.get("content", "")
                    if isinstance(c, list):
                        c = "\n".join(str(x.get("text", "")) for x in c if isinstance(x, dict))
                    parts.append(f"[tool result]\n{c}")
            msgs.append({"role": role, "content": "\n".join(parts)})
        else:
            msgs.append({"role": role, "content": content})

    tools_raw = body.get("tools")
    tools: list[dict[str, Any]] | None = None
    if isinstance(tools_raw, list) and tools_raw:
        tools = [
            {"type": "function", "function": {"name": t.get("name", ""), "description": t.get("description", "")}}
            for t in tools_raw
            if isinstance(t, dict)
        ]
    return msgs, tools


def _inject_memory_anthropic(body: dict[str, Any], memory_note: str) -> None:
    if not memory_note:
        return
    sys_val = body.get("system")
    if isinstance(sys_val, str) and sys_val:
        body["system"] = f"{sys_val.rstrip()}\n\n{memory_note}"
    elif isinstance(sys_val, list):
        body["system"] = list(sys_val) + [{"type": "text", "text": f"\n\n{memory_note}"}]
    else:
        body["system"] = memory_note


class _ProxyState:
    def __init__(self, cfg: RuntimeConfig) -> None:
        self.cfg = cfg
        self.device = resolve_device(cfg.device)
        self.model: SteeringPolicy | None = None
        self.metrics: dict[str, Any] = {}
        self.ckpt_mtime: float = 0.0
        assert cfg.paths.memory_store is not None
        self.memory = SkillStore(cfg.paths.memory_store)
        assert cfg.paths.meta_memory is not None
        self.meta_memory = MetaMemoryStore(cfg.paths.meta_memory)
        self.stats: dict[str, Any] = {
            "requests_total": 0,
            "by_action": {a: 0 for a in ACTION_NAMES},
            "dream_candidates": 0,
            "memory_hits": 0,
            "feedback_total": 0,
            "feedback_verified": 0,
            "policy_reloads": 0,
            "memory_reloads": 0,
            "decide_ms_sum": 0.0,
            "memory_ms_sum": 0.0,
        }
        self._load_policy_if_changed(force=True)

    def _load_policy_if_changed(self, force: bool = False) -> None:
        ckpt = self.cfg.paths.policy_ckpt
        if ckpt is None or not ckpt.exists():
            return
        mtime = ckpt.stat().st_mtime
        if force or mtime != self.ckpt_mtime:
            self.model, self.metrics = load_policy(ckpt, device=self.device)
            self.ckpt_mtime = mtime
            self.stats["policy_reloads"] += 1

    def hot_reload(self) -> None:
        self._load_policy_if_changed(force=False)
        if self.memory.maybe_reload():
            self.stats["memory_reloads"] += 1

    def log_trajectory(self, record: dict[str, Any]) -> None:
        traj_path = self.cfg.paths.traj_log
        if traj_path is None:
            return
        traj_path.parent.mkdir(parents=True, exist_ok=True)
        with traj_path.open("a") as f:
            f.write(json.dumps(record) + "\n")

    def log_feedback(self, record: dict[str, Any]) -> None:
        fb_path = self.cfg.paths.feedback_jsonl
        if fb_path is None:
            return
        fb_path.parent.mkdir(parents=True, exist_ok=True)
        with fb_path.open("a") as f:
            f.write(json.dumps(record) + "\n")


def create_app(
    config: RuntimeConfig | None = None,
    *,
    upstream_url: str | None = None,
    policy_ckpt: str | Path | None = None,
    traj_log: str | Path | None = None,
    memory_store: str | Path | None = None,
    mode: str | None = None,
    device: str | None = None,
    memory_enabled: bool | None = None,
    active_lora_name: str | None = None,
) -> FastAPI:
    """Build the FastAPI application for Daydream."""
    cfg = config or RuntimeConfig()
    if upstream_url is not None:
        cfg.upstream_url = upstream_url.rstrip("/")
    if mode is not None:
        cfg.mode = mode.lower()
    if device is not None:
        cfg.device = resolve_device(device)
    if memory_enabled is not None:
        cfg.memory_enabled = memory_enabled
    if active_lora_name is not None:
        cfg.active_lora_name = active_lora_name

    if any(p is not None for p in (policy_ckpt, traj_log, memory_store)):
        cfg.paths = DaydreamPaths(
            state_dir=cfg.paths.state_dir,
            policy_ckpt=Path(policy_ckpt) if policy_ckpt else cfg.paths.policy_ckpt,
            traj_log=Path(traj_log) if traj_log else cfg.paths.traj_log,
            dreams_jsonl=cfg.paths.dreams_jsonl,
            feedback_jsonl=cfg.paths.feedback_jsonl,
            memory_store=Path(memory_store) if memory_store else cfg.paths.memory_store,
            meta_memory=cfg.paths.meta_memory,
            plasticity_log=cfg.paths.plasticity_log,
            lora_dataset=cfg.paths.lora_dataset,
            lora_anchor=cfg.paths.lora_anchor,
            lora_dir=cfg.paths.lora_dir,
        )

    state = _ProxyState(cfg)
    http_client: httpx.AsyncClient | None = None

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        nonlocal http_client
        http_client = httpx.AsyncClient(
            base_url=cfg.upstream_url,
            timeout=httpx.Timeout(connect=10.0, read=600.0, write=60.0, pool=10.0),
            limits=httpx.Limits(max_connections=128, max_keepalive_connections=32),
        )
        try:
            yield
        finally:
            if http_client is not None:
                await http_client.aclose()

    app = FastAPI(title="Daydream RSI Proxy", version="0.3.0", lifespan=lifespan)

    def _read_latest_plasticity() -> dict[str, Any] | None:
        plog = cfg.paths.plasticity_log
        if plog is None or not plog.exists():
            return None
        last: dict[str, Any] | None = None
        for line in plog.read_text().splitlines():
            if line.strip():
                try:
                    last = json.loads(line)
                except Exception:
                    continue
        return last

    @app.get("/health")
    @app.get("/daydream/health")
    @app.get("/daydream/stats")
    async def health() -> dict[str, Any]:
        state.hot_reload()
        state.meta_memory.reload()
        n_req = max(1, state.stats["requests_total"])
        return {
            "status": "ok",
            "version": "0.3.0",
            "mode": cfg.mode,
            "device": state.device,
            "upstream_url": cfg.upstream_url,
            "policy_loaded": state.model is not None,
            "policy_generation": state.model.cfg.generation if state.model else None,
            "policy_version": state.model.cfg.version if state.model else None,
            "memory_enabled": cfg.memory_enabled,
            "memory_active_skills": len(state.memory),
            "meta_memory_records": len(state.meta_memory),
            "operator_stats": state.meta_memory.operator_stats(),
            "plasticity": _read_latest_plasticity(),
            "active_lora_name": cfg.active_lora_name,
            "stats": {
                **state.stats,
                "mean_decide_ms": round(state.stats["decide_ms_sum"] / n_req, 3),
                "mean_memory_ms": round(state.stats["memory_ms_sum"] / n_req, 3),
            },
        }

    @app.get("/daydream/memory")
    async def list_memory() -> dict[str, Any]:
        state.hot_reload()
        state.meta_memory.reload()
        skills = state.memory.all_skills(active_only=True)
        return {
            "count": len(skills),
            "internalization_candidates": len(state.memory.internalization_candidates()),
            "meta_memory_records": len(state.meta_memory),
            "operator_stats": state.meta_memory.operator_stats(),
            "skills": [
                {
                    "skill_id": s.skill_id,
                    "title": s.title,
                    "trigger": s.trigger,
                    "anti_trigger": s.anti_trigger,
                    "rule": s.rule,
                    "tags": s.tags,
                    "revision": s.revision,
                    "confidence": round(s.effective_confidence(), 4),
                    "volatility": s.volatility(),
                    "edit_budget": s.edit_budget(),
                    "verified_wins": s.verified_wins,
                    "verified_losses": s.verified_losses,
                    "ignored_count": s.ignored_count,
                    "internalized_in_lora": s.internalized_in_lora,
                }
                for s in skills
            ],
        }

    @app.post("/daydream/feedback")
    async def submit_feedback(request: Request) -> dict[str, Any]:
        """Ingest external verifier outcomes (tests/linters/user thumbs-up) for Loops 2 & 3."""
        try:
            payload = await request.json()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"invalid JSON: {exc}") from exc

        verified = bool(payload.get("verified", False))
        score = float(payload.get("score", 1.0 if verified else 0.0))
        skill_ids = [str(s) for s in (payload.get("skill_ids") or [])]
        msgs = payload.get("messages") or []
        asst_msg = payload.get("assistant_message")

        # SkillPlumber instruction-level coverage attribution when trajectory context is supplied
        coverage_by_skill: dict[str, str] = {}
        explicit_cov = payload.get("skill_coverage") or {}
        for sid in skill_ids:
            if sid in explicit_cov:
                coverage_by_skill[sid] = str(explicit_cov[sid])
            elif msgs and asst_msg is not None:
                entry = state.memory.get(sid)
                if entry is not None:
                    coverage_by_skill[sid] = attribute_skill_coverage(entry, msgs, asst_msg)

        record = {
            "ts": time.time(),
            "request_id": str(payload.get("request_id") or uuid.uuid4().hex[:12]),
            "verified": verified,
            "score": score,
            "domain": str(payload.get("domain") or "live"),
            "effort": str(payload.get("effort") or "unknown"),
            "messages": msgs,
            "assistant_message": asst_msg,
            "skill_ids": skill_ids,
            "skill_coverage": coverage_by_skill,
            "metadata": payload.get("metadata") or {},
        }
        state.log_feedback(record)
        state.stats["feedback_total"] += 1
        if verified:
            state.stats["feedback_verified"] += 1

        skills_updated = 0
        rollbacks: list[dict[str, Any]] = []
        if skill_ids:
            skills_updated = state.memory.record_outcome(
                skill_ids,
                success=verified and score >= 0.75,
                coverage_by_skill=coverage_by_skill or None,
                on_rollback=rollbacks,
            )
            for rb in rollbacks:
                state.meta_memory.append(
                    MetaExperience(
                        target_kind="skill",
                        target_id=rb["skill_id"],
                        operator="refine",
                        problem_cluster=rb["title"],
                        rationale=f"Auto-rolled back rev {rb['rolled_back_revision']} after immediate post-revision failures.",
                        before_summary=rb["bad_rule"],
                        after_summary=rb["restored_rule"],
                        observed_delta=-0.15,
                        verdict="rolled_back",
                    )
                )

        return {
            "status": "recorded",
            "request_id": record["request_id"],
            "skills_updated": skills_updated,
            "skill_coverage": coverage_by_skill,
            "rollbacks": len(rollbacks),
        }

    def _apply_daydream(
        body: dict[str, Any],
        request: Request,
        is_anthropic: bool,
    ) -> tuple[dict[str, Any] | None, list[str], dict[str, str]]:
        state.hot_reload()
        extra_headers: dict[str, str] = {}
        req_id = uuid.uuid4().hex[:12]
        extra_headers["x-daydream-request-id"] = req_id

        if is_anthropic:
            messages, tools = _anthropic_to_openai_messages(body)
        else:
            messages = body.get("messages") or []
            tools = body.get("tools")

        # Loop 1: Neural Steering Policy
        decision: dict[str, Any] | None = None
        override = (request.headers.get("x-daydream-effort") or request.headers.get("x-flowsteer-effort") or "").strip().lower()
        t0 = time.perf_counter()
        if state.model is not None:
            decision = state.model.decide(messages, tools=tools, device=state.device)
        decide_ms = (time.perf_counter() - t0) * 1000.0

        state.stats["requests_total"] += 1
        state.stats["decide_ms_sum"] += decide_ms

        applied_action = None
        if override in EFFORT_TO_TEMPLATE_KWARGS:
            applied_action = override
            body["chat_template_kwargs"] = {
                **(body.get("chat_template_kwargs") or {}),
                **EFFORT_TO_TEMPLATE_KWARGS[override],
            }
        elif decision is not None:
            state.stats["by_action"][decision["action"]] += 1
            if decision["dream_candidate"]:
                state.stats["dream_candidates"] += 1
            if cfg.mode == "active" and "chat_template_kwargs" not in body:
                body["chat_template_kwargs"] = dict(decision["chat_template_kwargs"])
                applied_action = decision["action"]

        # Loop 2: Verified Memory Retrieval
        matched_skill_ids: list[str] = []
        mem_header = (request.headers.get("x-daydream-memory") or "").strip().lower()
        use_mem = cfg.memory_enabled and mem_header not in ("0", "off", "false")
        if use_mem and len(state.memory) > 0 and messages:
            tm0 = time.perf_counter()
            query_text = render_tail_text(messages, tools=tools, max_chars=1200)
            hits = state.memory.retrieve(
                query_text,
                top_k=cfg.memory_top_k,
                min_score=cfg.memory_min_score,
            )
            state.stats["memory_ms_sum"] += (time.perf_counter() - tm0) * 1000.0
            if hits:
                matched_skill_ids = [s.skill_id for s, _ in hits]
                state.stats["memory_hits"] += 1
                note = format_skills_for_prompt(hits)
                if cfg.mode == "active":
                    if is_anthropic:
                        _inject_memory_anthropic(body, note)
                    else:
                        body["messages"] = inject_memory_into_messages(body.get("messages") or [], note)

        # Loop 3: Active LoRA adapter routing (opt-in via config or header)
        lora_override = (request.headers.get("x-daydream-lora") or cfg.active_lora_name or "").strip()
        if lora_override and cfg.mode == "active":
            body["model"] = lora_override
            extra_headers["x-daydream-lora"] = lora_override

        if decision is not None:
            extra_headers["x-daydream-mode"] = cfg.mode
            extra_headers["x-daydream-action"] = applied_action or decision["action"]
            extra_headers["x-daydream-risk"] = f"{decision['p_risk']:.3f}"
            extra_headers["x-daydream-tool-prob"] = f"{decision['p_tool']:.3f}"
            extra_headers["x-daydream-decide-ms"] = f"{decide_ms:.2f}"
        if matched_skill_ids:
            extra_headers["x-daydream-skills"] = ",".join(matched_skill_ids)

        # Log trajectory for sleep-time counterfactual dreaming
        clipped_msgs = []
        for m in messages[-6:]:
            c = m.get("content")
            if isinstance(c, str) and len(c) > 2000:
                c = c[:1000] + "\n...[clipped]...\n" + c[-1000:]
            clipped_msgs.append({"role": m.get("role"), "content": c})

        state.log_trajectory(
            {
                "ts": time.time(),
                "request_id": req_id,
                "endpoint": "anthropic" if is_anthropic else "openai",
                "mode": cfg.mode,
                "applied_action": applied_action,
                "decision_action": decision["action"] if decision else None,
                "p_risk": decision["p_risk"] if decision else None,
                "p_tool": decision["p_tool"] if decision else None,
                "entropy": decision["entropy"] if decision else None,
                "dream_candidate": decision["dream_candidate"] if decision else False,
                "matched_skill_ids": matched_skill_ids,
                "has_tools": bool(tools),
                "messages": clipped_msgs,
            }
        )

        return decision, matched_skill_ids, extra_headers

    async def _forward(request: Request, path: str, body_bytes: bytes | None, extra_headers: dict[str, str], is_stream: bool):
        assert http_client is not None
        fwd_headers = {
            k: v
            for k, v in request.headers.items()
            if k.lower() not in ("host", "content-length", "transfer-encoding")
        }
        url = f"{path}?{request.url.query}" if request.url.query else path

        if is_stream:
            req = http_client.build_request(request.method, url, headers=fwd_headers, content=body_bytes)
            upstream_resp = await http_client.send(req, stream=True)
            resp_headers = {
                k: v
                for k, v in upstream_resp.headers.items()
                if k.lower() not in ("content-length", "transfer-encoding", "content-encoding")
            }
            resp_headers.update(extra_headers)

            async def _iter_chunks():
                try:
                    async for chunk in upstream_resp.aiter_raw():
                        yield chunk
                finally:
                    await upstream_resp.aclose()

            return StreamingResponse(
                _iter_chunks(),
                status_code=upstream_resp.status_code,
                headers=resp_headers,
                media_type=upstream_resp.headers.get("content-type"),
            )

        upstream_resp = await http_client.request(request.method, url, headers=fwd_headers, content=body_bytes)
        resp_headers = {
            k: v
            for k, v in upstream_resp.headers.items()
            if k.lower() not in ("content-length", "transfer-encoding", "content-encoding")
        }
        resp_headers.update(extra_headers)
        return Response(
            content=upstream_resp.content,
            status_code=upstream_resp.status_code,
            headers=resp_headers,
            media_type=upstream_resp.headers.get("content-type"),
        )

    @app.api_route("/{full_path:path}", methods=["GET", "POST", "PUT", "DELETE", "OPTIONS", "PATCH"])
    async def proxy_all(full_path: str, request: Request):
        norm_path = "/" + full_path.lstrip("/")
        raw_body = await request.body()
        is_chat = request.method == "POST" and norm_path in (
            "/v1/chat/completions",
            "/chat/completions",
            "/v1/messages",
            "/messages",
        )
        if not is_chat:
            return await _forward(request, norm_path, raw_body if raw_body else None, {}, False)

        try:
            body = json.loads(raw_body)
        except Exception:
            return JSONResponse({"error": "invalid JSON body"}, status_code=400)

        is_anthropic = norm_path.endswith("/messages")
        _, _, extra_headers = _apply_daydream(body, request, is_anthropic=is_anthropic)
        is_stream = bool(body.get("stream", False))
        return await _forward(request, norm_path, json.dumps(body).encode("utf-8"), extra_headers, is_stream)

    return app

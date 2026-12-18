#!/usr/bin/env python3
"""Production Bare-Metal Metal 4.1 HTTP Server for thinking-machines/Inkling-2-Small (Single-Mac, DSpark Block-8)."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import ctypes
import json
import os
import queue
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from transformers import AutoTokenizer

TOK_USER = 200000
TOK_MODEL = 200001
TOK_SYSTEM = 200002
TOK_CONTENT_TEXT = 200004
TOK_EOS = 200006
TOK_CONTENT_THINK = 200008
TOK_END_MESSAGE = 200010
STOP_IDS = {TOK_EOS}


class Inkling2MetalLib:
    def __init__(self, dylib_path: str, model_dir: str, metallib_path: str,
                 enable_dspark: bool = True, draft_k: int = 7, use_q4_head: bool = True):
        self.lib = ctypes.CDLL(dylib_path)

        self.lib.ink2_create.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int]
        self.lib.ink2_create.restype = ctypes.c_void_p

        self.lib.ink2_destroy.argtypes = [ctypes.c_void_p]
        self.lib.ink2_destroy.restype = None

        self.lib.ink2_set_dspark.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
        self.lib.ink2_set_dspark.restype = None

        self.lib.ink2_reset_slot.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        self.lib.ink2_reset_slot.restype = None

        self.lib.ink2_copy_slot.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32]
        self.lib.ink2_copy_slot.restype = None

        self.lib.ink2_slot_pos.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        self.lib.ink2_slot_pos.restype = ctypes.c_uint32

        self.lib.ink2_prefill.argtypes = [
            ctypes.c_void_p, ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint32), ctypes.c_uint32,
            ctypes.c_float, ctypes.c_float, ctypes.c_int, ctypes.c_int,
        ]
        self.lib.ink2_prefill.restype = ctypes.c_uint32

        self.lib.ink2_decode_ar.argtypes = [
            ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_float, ctypes.c_float, ctypes.c_int, ctypes.c_int,
        ]
        self.lib.ink2_decode_ar.restype = ctypes.c_uint32

        self.lib.ink2_decode_batch.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_uint32, ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_uint32),
        ]
        self.lib.ink2_decode_batch.restype = None

        self.lib.ink2_decode_dspark.argtypes = [
            ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_float, ctypes.c_float, ctypes.c_int, ctypes.POINTER(ctypes.c_uint32),
        ]
        self.lib.ink2_decode_dspark.restype = ctypes.c_uint32

        self.lib.ink2_decode_dspark_batch.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_uint32, ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32),
        ]
        self.lib.ink2_decode_dspark_batch.restype = None

        self.lib.ink2_get_stats.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_double)]
        self.lib.ink2_get_stats.restype = None

        self.handle = self.lib.ink2_create(
            model_dir.encode("utf-8"),
            metallib_path.encode("utf-8"),
            1 if enable_dspark else 0,
        )
        if not self.handle:
            raise RuntimeError("ink2_create failed")
        self.lib.ink2_set_dspark(self.handle, draft_k, 1 if use_q4_head else 0)

    def stats(self) -> Dict[str, Any]:
        arr = (ctypes.c_double * 6)()
        if self.handle:
            self.lib.ink2_get_stats(self.handle, arr)
        prop = arr[5]
        acc = arr[4]
        return {
            "total_ms": round(arr[0], 2),
            "bank0_ms": round(arr[1], 2),
            "bank1_ms": round(arr[2], 2),
            "dspark_prop_ms": round(arr[3], 2),
            "draft_accepted": int(acc),
            "draft_proposed": int(prop),
            "accept_pct": round(100.0 * acc / prop, 2) if prop > 0 else 0.0,
        }

    def close(self):
        if self.handle:
            self.lib.ink2_destroy(self.handle)
            self.handle = None


@dataclass
class ActiveReq:
    req_id: str
    prompt_ids: List[int]
    max_tokens: int
    temperature: float
    top_p: float
    top_k: int
    loop: asyncio.AbstractEventLoop
    out_q: asyncio.Queue
    slot: int = -1
    last_tok: int = 0
    cached_tokens: int = 0
    gen_count: int = 0
    finished: bool = False
    finish_reason: str = "length"
    dspark_ready: bool = True


class Scheduler:
    MAX_ACTIVE = 4

    def __init__(self, engine: Inkling2MetalLib, enable_dspark: bool = True):
        self.engine = engine
        self.enable_dspark = enable_dspark
        self.pending: queue.Queue[ActiveReq] = queue.Queue()
        self.stop_event = threading.Event()
        # Prefix cache stored in slot 3 when <= 3 concurrent requests; invalidated if slot 3 needed by c4
        self.prefix_slot: int = 3
        self.prefix_tokens: List[int] = []
        self.worker = threading.Thread(target=self._run_loop, daemon=True)
        self.worker.start()

    def submit(self, req: ActiveReq):
        self.pending.put(req)

    def stop(self):
        self.stop_event.set()
        self.worker.join(timeout=10.0)

    def _emit_token(self, req: ActiveReq, tok_id: int) -> bool:
        if tok_id in STOP_IDS:
            req.finished = True
            req.finish_reason = "stop"
            return True
        req.gen_count += 1
        req.last_tok = tok_id
        req.loop.call_soon_threadsafe(req.out_q.put_nowait, ("tok", tok_id))
        if req.gen_count >= req.max_tokens:
            req.finished = True
            req.finish_reason = "length"
            return True
        return False

    def _finish_req(self, req: ActiveReq, active: Dict[int, ActiveReq]):
        if req.slot >= 0:
            active.pop(req.slot, None)
            req.slot = -1
        usage = {
            "prompt_tokens": len(req.prompt_ids),
            "completion_tokens": req.gen_count,
            "total_tokens": len(req.prompt_ids) + req.gen_count,
            "prompt_tokens_details": {"cached_tokens": req.cached_tokens},
        }
        req.loop.call_soon_threadsafe(req.out_q.put_nowait, ("done", (req.finish_reason, usage)))

    def _admit_pending(self, active: Dict[int, ActiveReq]):
        while len(active) < self.MAX_ACTIVE:
            try:
                req = self.pending.get_nowait()
            except queue.Empty:
                break
            # Prefer slots 0..2 first so prefix_slot (3) stays preserved unless c4!
            free_slot = next((s for s in (0, 1, 2, 3) if s not in active), -1)
            if free_slot < 0:
                self.pending.put(req)
                break
            if free_slot == self.prefix_slot:
                self.prefix_tokens = []
            req.slot = free_slot

            # Check prefix cache hit (exact full prefix match of cached prompt!)
            pids = req.prompt_ids
            cached = 0
            if (
                self.prefix_tokens
                and free_slot != self.prefix_slot
                and len(pids) > len(self.prefix_tokens)
                and pids[: len(self.prefix_tokens)] == self.prefix_tokens
            ):
                cached = len(self.prefix_tokens)
                self.engine.lib.ink2_copy_slot(self.engine.handle, self.prefix_slot, free_slot, cached)
                rem = pids[cached:]
            else:
                self.engine.lib.ink2_reset_slot(self.engine.handle, free_slot)
                rem = pids

            req.cached_tokens = cached
            obs = 1 if self.enable_dspark else 0

            # If saving prefix cache for long prompts (>= 512 tokens) and slot 3 is free, prefill prefix chunk first!
            if (
                cached == 0
                and len(pids) >= 512
                and free_slot != self.prefix_slot
                and self.prefix_slot not in active
            ):
                # Save len(pids)-32 tokens (skip_unembed via top_k=-2 + ~1ms GPU active-window copy!)
                # Hits BOTH exact-repeat AND tail-question/multi-turn warm queries with minimal warm TTFT!
                # Also avoid crossing a MAX_M=4096 chunk boundary by <=256 tokens (saves an entire 366 GB weight pass!).
                save_len = len(pids) - 32
                rem_mod = save_len % 4096
                if save_len > 4096 and 0 < rem_mod <= 256:
                    save_len -= rem_mod
                if save_len >= 256:
                    arr_pre = (ctypes.c_uint32 * save_len)(*pids[:save_len])
                    self.engine.lib.ink2_prefill(
                        self.engine.handle, free_slot, arr_pre, save_len,
                        ctypes.c_float(0.0), ctypes.c_float(1.0), ctypes.c_int(-2), ctypes.c_int(obs),
                    )
                    self.engine.lib.ink2_copy_slot(self.engine.handle, free_slot, self.prefix_slot, save_len)
                    self.prefix_tokens = list(pids[:save_len])
                    rem = pids[save_len:]

            arr_rem = (ctypes.c_uint32 * len(rem))(*rem)
            first_tok = int(self.engine.lib.ink2_prefill(
                self.engine.handle, free_slot, arr_rem, len(rem),
                ctypes.c_float(req.temperature), ctypes.c_float(req.top_p),
                ctypes.c_int(req.top_k), ctypes.c_int(obs),
            ))
            active[free_slot] = req
            if self._emit_token(req, first_tok):
                self._finish_req(req, active)

    def _run_loop(self):
        active: Dict[int, ActiveReq] = {}
        emitted_buf = (ctypes.c_uint32 * 8)()
        while not self.stop_event.is_set():
            self._admit_pending(active)
            if not active:
                time.sleep(0.001)
                continue

            if len(active) == 1:
                req = next(iter(active.values()))
                if self.enable_dspark and req.dspark_ready:
                    n = int(self.engine.lib.ink2_decode_dspark(
                        self.engine.handle, req.slot, req.last_tok,
                        ctypes.c_float(req.temperature), ctypes.c_float(req.top_p),
                        ctypes.c_int(req.top_k), emitted_buf,
                    ))
                    for i in range(n):
                        if self._emit_token(req, int(emitted_buf[i])):
                            self._finish_req(req, active)
                            break
                else:
                    nt = int(self.engine.lib.ink2_decode_ar(
                        self.engine.handle, req.slot, req.last_tok,
                        ctypes.c_float(req.temperature), ctypes.c_float(req.top_p),
                        ctypes.c_int(req.top_k), 0,
                    ))
                    if self._emit_token(req, nt):
                        self._finish_req(req, active)
            else:
                # Batched concurrent decode across active slots (Full Lossless Batched DSpark + Multi-Stream Bayes-R*!)
                slist = sorted(active.keys())
                n = len(slist)
                c_slots = (ctypes.c_uint32 * n)(*slist)
                c_toks = (ctypes.c_uint32 * n)(*(active[s].last_tok for s in slist))
                c_temps = (ctypes.c_float * n)(*(active[s].temperature for s in slist))
                c_topp = (ctypes.c_float * n)(*(active[s].top_p for s in slist))
                c_topk = (ctypes.c_int * n)(*(active[s].top_k for s in slist))
                if self.enable_dspark and all(active[s].dspark_ready for s in slist):
                    c_out_flat = (ctypes.c_uint32 * (n * 8))()
                    c_counts = (ctypes.c_uint32 * n)()
                    self.engine.lib.ink2_decode_dspark_batch(
                        self.engine.handle, c_slots, c_toks, n, c_temps, c_topp, c_topk, c_out_flat, c_counts
                    )
                    for i, s in enumerate(slist):
                        req = active[s]
                        cnt = int(c_counts[i])
                        for j in range(cnt):
                            if self._emit_token(req, int(c_out_flat[i * 8 + j])):
                                self._finish_req(req, active)
                                break
                else:
                    for s in slist:
                        active[s].dspark_ready = False
                    c_out = (ctypes.c_uint32 * n)()
                    self.engine.lib.ink2_decode_batch(
                        self.engine.handle, c_slots, c_toks, n, c_temps, c_topp, c_topk, c_out
                    )
                    for i, s in enumerate(slist):
                        req = active[s]
                        if self._emit_token(req, int(c_out[i])):
                            self._finish_req(req, active)


class Inkling2TokenParser:
    """O(1)-amortized exact token-ID state machine separating thinking vs text content for Inkling-2."""
    def __init__(self, tokenizer):
        self.tok = tokenizer
        self.mode: str = "idle"  # idle | thinking | text
        self.think_buf: List[int] = []
        self.text_buf: List[int] = []
        self.prev_think: str = ""
        self.prev_text: str = ""

    def _emit_incremental(self, buf: List[int], tid: int) -> str:
        buf.append(tid)
        s = self.tok.decode(buf, skip_special_tokens=True)
        if "\ufffd" in s and len(buf) < 6:
            return ""
        buf.clear()
        return s

    def feed(self, tid: int) -> Tuple[str, str]:
        if tid == TOK_MODEL:
            return "", ""
        if tid == TOK_CONTENT_THINK:
            self.mode = "thinking"
            return "", ""
        if tid == TOK_CONTENT_TEXT:
            self.mode = "text"
            return "", ""
        if tid == TOK_END_MESSAGE:
            self.mode = "idle"
            return "", ""
        if tid >= 200000:
            return "", ""

        if self.mode == "thinking":
            delta = self._emit_incremental(self.think_buf, tid)
            if delta:
                self.prev_think += delta
            return delta, ""
        else:
            if self.mode == "idle":
                self.mode = "text"
            delta = self._emit_incremental(self.text_buf, tid)
            if delta:
                self.prev_text += delta
            return "", delta


def create_app(model_dir: str, metallib_path: str, dylib_path: str, model_id: str,
               enable_dspark: bool, draft_k: int, use_q4_head: bool) -> FastAPI:
    tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    engine = Inkling2MetalLib(dylib_path, model_dir, metallib_path, enable_dspark, draft_k, use_q4_head)
    scheduler = Scheduler(engine, enable_dspark=enable_dspark)

    @contextlib.asynccontextmanager
    async def lifespan(_app: FastAPI):
        yield
        scheduler.stop()
        engine.close()

    app = FastAPI(title="Inkling-2-Small Metal 4.1 Server", lifespan=lifespan)

    def render_prompt(messages: List[Dict[str, Any]], reasoning_effort: Any = None,
                      tools: Any = None) -> List[int]:
        kwargs: Dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
        if reasoning_effort is not None:
            kwargs["reasoning_effort"] = reasoning_effort
        if tools:
            kwargs["tools"] = tools
        prompt_str = tokenizer.apply_chat_template(messages, **kwargs)
        return tokenizer.encode(prompt_str, add_special_tokens=False)

    @app.get("/health")
    async def health():
        return {"status": "ok", "model": model_id, "dspark": enable_dspark, "stats": engine.stats()}

    @app.get("/v1/models")
    async def models():
        return {
            "object": "list",
            "data": [{"id": model_id, "object": "model", "owned_by": "inkling2-small-metal"}],
        }

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request):
        body = await request.json()
        messages = body.get("messages", [])
        if not messages:
            raise HTTPException(400, "messages required")
        ctk = body.get("chat_template_kwargs") or {}
        eff = body.get("reasoning_effort", ctk.get("reasoning_effort", "high"))
        if body.get("enable_thinking") is False or ctk.get("enable_thinking") is False:
            eff = "none"
        prompt_ids = render_prompt(messages, reasoning_effort=eff, tools=body.get("tools"))

        max_tokens = int(body.get("max_tokens") or body.get("max_completion_tokens") or 1024)
        temp = float(body.get("temperature", 0.0))
        top_p = float(body.get("top_p", 1.0))
        top_k = int(body.get("top_k", 0))
        stream = bool(body.get("stream", False))
        include_usage = bool((body.get("stream_options") or {}).get("include_usage", False))

        req_id = f"chatcmpl-{uuid.uuid4().hex[:16]}"
        loop = asyncio.get_running_loop()
        out_q: asyncio.Queue = asyncio.Queue()
        req = ActiveReq(req_id, prompt_ids, max_tokens, temp, top_p, top_k, loop, out_q)
        scheduler.submit(req)

        if not stream:
            parser = Inkling2TokenParser(tokenizer)
            finish_reason = "stop"
            usage: Dict[str, Any] = {}
            while True:
                kind, payload = await out_q.get()
                if kind == "tok":
                    parser.feed(payload)
                elif kind == "done":
                    finish_reason, usage = payload
                    break
            msg: Dict[str, Any] = {"role": "assistant", "content": parser.prev_text}
            if parser.prev_think:
                msg["reasoning_content"] = parser.prev_think
            return JSONResponse({
                "id": req_id,
                "object": "chat.completion",
                "created": int(time.time()),
                "model": body.get("model", model_id),
                "choices": [{"index": 0, "message": msg, "finish_reason": finish_reason}],
                "usage": usage,
            })

        async def sse_gen():
            parser = Inkling2TokenParser(tokenizer)
            created = int(time.time())
            mname = body.get("model", model_id)
            while True:
                kind, payload = await out_q.get()
                if kind == "tok":
                    dt, dc = parser.feed(payload)
                    delta: Dict[str, Any] = {}
                    if dt:
                        delta["reasoning_content"] = dt
                    if dc:
                        delta["content"] = dc
                    if delta:
                        chunk = {
                            "id": req_id, "object": "chat.completion.chunk",
                            "created": created, "model": mname,
                            "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
                        }
                        yield f"data: {json.dumps(chunk)}\n\n"
                elif kind == "done":
                    finish_reason, usage = payload
                    chunk = {
                        "id": req_id, "object": "chat.completion.chunk",
                        "created": created, "model": mname,
                        "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
                    }
                    if include_usage:
                        chunk["usage"] = usage
                    yield f"data: {json.dumps(chunk)}\n\n"
                    yield "data: [DONE]\n\n"
                    break

        return StreamingResponse(sse_gen(), media_type="text/event-stream")

    @app.post("/v1/messages")
    async def anthropic_messages(request: Request):
        body = await request.json()
        sys_prompt = body.get("system")
        msgs: List[Dict[str, Any]] = []
        if isinstance(sys_prompt, str) and sys_prompt:
            msgs.append({"role": "system", "content": sys_prompt})
        elif isinstance(sys_prompt, list):
            stxt = "".join(p.get("text", "") for p in sys_prompt if isinstance(p, dict))
            if stxt:
                msgs.append({"role": "system", "content": stxt})
        for m in body.get("messages", []):
            c = m.get("content", "")
            if isinstance(c, list):
                c = "".join(p.get("text", "") for p in c if isinstance(p, dict) and p.get("type") == "text")
            msgs.append({"role": m.get("role", "user"), "content": c})

        thinking = body.get("thinking")
        eff = "high" if (isinstance(thinking, dict) and thinking.get("type") == "enabled") else "none"
        prompt_ids = render_prompt(msgs, reasoning_effort=eff)
        max_tokens = int(body.get("max_tokens", 1024))
        temp = float(body.get("temperature", 0.0))
        top_p = float(body.get("top_p", 1.0))
        top_k = int(body.get("top_k", 0))
        stream = bool(body.get("stream", False))
        mname = body.get("model", model_id)

        req_id = f"msg_{uuid.uuid4().hex[:16]}"
        loop = asyncio.get_running_loop()
        out_q: asyncio.Queue = asyncio.Queue()
        req = ActiveReq(req_id, prompt_ids, max_tokens, temp, top_p, top_k, loop, out_q)
        scheduler.submit(req)

        if not stream:
            parser = Inkling2TokenParser(tokenizer)
            finish_reason = "end_turn"
            usage: Dict[str, Any] = {}
            while True:
                kind, payload = await out_q.get()
                if kind == "tok":
                    parser.feed(payload)
                elif kind == "done":
                    fr, usage = payload
                    finish_reason = "max_tokens" if fr == "length" else "end_turn"
                    break

            content_blocks = []
            if parser.prev_think:
                content_blocks.append({"type": "thinking", "thinking": parser.prev_think})
            content_blocks.append({"type": "text", "text": parser.prev_text})
            return JSONResponse({
                "id": req_id,
                "type": "message",
                "role": "assistant",
                "model": mname,
                "content": content_blocks,
                "stop_reason": finish_reason,
                "usage": {
                    "input_tokens": usage.get("prompt_tokens", len(prompt_ids)),
                    "output_tokens": usage.get("completion_tokens", 0),
                    "cache_read_input_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0),
                },
            })

        async def anthropic_sse():
            parser = Inkling2TokenParser(tokenizer)
            cur_block: Optional[str] = None
            blk_idx = -1
            start_evt = {
                "type": "message_start",
                "message": {
                    "id": req_id, "type": "message", "role": "assistant", "model": mname,
                    "content": [], "stop_reason": None, "stop_sequence": None,
                    "usage": {"input_tokens": len(prompt_ids), "output_tokens": 0},
                },
            }
            yield f"event: message_start\ndata: {json.dumps(start_evt)}\n\n"
            while True:
                kind, payload = await out_q.get()
                if kind == "tok":
                    dt, dc = parser.feed(payload)
                    if dt:
                        if cur_block != "thinking":
                            if cur_block is not None:
                                yield f"event: content_block_stop\ndata: {json.dumps({'type': 'content_block_stop', 'index': blk_idx})}\n\n"
                            blk_idx += 1
                            cur_block = "thinking"
                            yield f"event: content_block_start\ndata: {json.dumps({'type': 'content_block_start', 'index': blk_idx, 'content_block': {'type': 'thinking', 'thinking': ''}})}\n\n"
                        yield f"event: content_block_delta\ndata: {json.dumps({'type': 'content_block_delta', 'index': blk_idx, 'delta': {'type': 'thinking_delta', 'thinking': dt}})}\n\n"
                    if dc:
                        if cur_block != "text":
                            if cur_block is not None:
                                yield f"event: content_block_stop\ndata: {json.dumps({'type': 'content_block_stop', 'index': blk_idx})}\n\n"
                            blk_idx += 1
                            cur_block = "text"
                            yield f"event: content_block_start\ndata: {json.dumps({'type': 'content_block_start', 'index': blk_idx, 'content_block': {'type': 'text', 'text': ''}})}\n\n"
                        yield f"event: content_block_delta\ndata: {json.dumps({'type': 'content_block_delta', 'index': blk_idx, 'delta': {'type': 'text_delta', 'text': dc}})}\n\n"
                elif kind == "done":
                    fr, usage = payload
                    if cur_block is not None:
                        yield f"event: content_block_stop\ndata: {json.dumps({'type': 'content_block_stop', 'index': blk_idx})}\n\n"
                    stop_r = "max_tokens" if fr == "length" else "end_turn"
                    md = {
                        "type": "message_delta",
                        "delta": {"stop_reason": stop_r, "stop_sequence": None},
                        "usage": {"output_tokens": usage.get("completion_tokens", 0)},
                    }
                    yield f"event: message_delta\ndata: {json.dumps(md)}\n\n"
                    yield f"event: message_stop\ndata: {json.dumps({'type': 'message_stop'})}\n\n"
                    break

        return StreamingResponse(anthropic_sse(), media_type="text/event-stream")

    return app


def main():
    p = argparse.ArgumentParser(description="inkling2-small-metal bare-metal Metal 4.1 server")
    default_model = os.environ.get("MODEL_DIR") or os.environ.get("INK2_MODEL_DIR") or os.path.expanduser("~/models/thinkingmachines/Inkling-2-Small")
    p.add_argument("--host", default=os.environ.get("HOST", os.environ.get("INK2_HOST", "0.0.0.0")))
    p.add_argument("--port", type=int, default=int(os.environ.get("PORT", os.environ.get("INK2_PORT", "8116"))))
    p.add_argument("--model", "--model-dir", dest="model_dir", default=default_model, help="Path to Inkling-2-Small model directory")
    p.add_argument("--metallib", default=str(Path(__file__).parent / "build/inkling2_small.metallib"))
    p.add_argument("--dylib", default=str(Path(__file__).parent / "build/libinkling2_small_metal.dylib"))
    p.add_argument("--model-id", default=os.environ.get("MODEL_ID", os.environ.get("INK2_MODEL_ID", "Inkling-2-Small")))
    p.add_argument("--no-dspark", action="store_true", help="Disable DSpark speculative decoding (pure AR)")
    p.add_argument("--draft-k", type=int, default=int(os.environ.get("DRAFT_K", os.environ.get("INK2_DRAFT_K", "7"))), help="DSpark max draft depth K")
    p.add_argument("--bf16-head", action="store_true", help="Use BF16 draft head instead of Q4_0 draft head")
    p.add_argument("--max-tree-br", type=int, default=None, help="Override INK_MAX_TREE_BR speculative tree branching factor (0..4)")
    p.add_argument("--max-tree-b", type=int, default=None, help="Override INK_MAX_TREE_B max tree verify nodes (8..16)")
    p.add_argument("--c4-max-m", type=int, default=None, help="Override INK_C4_MAX_M concurrent verify batch cap (8..32)")
    p.add_argument("--tree-penalty-ms", type=float, default=None, help="Override INK_TREE_PENALTY_MS MoE extra-expert penalty (ms)")
    a = p.parse_args()

    if a.max_tree_br is not None:
        os.environ["INK_MAX_TREE_BR"] = str(a.max_tree_br)
    if a.max_tree_b is not None:
        os.environ["INK_MAX_TREE_B"] = str(a.max_tree_b)
    if a.c4_max_m is not None:
        os.environ["INK_C4_MAX_M"] = str(a.c4_max_m)
    if a.tree_penalty_ms is not None:
        os.environ["INK_TREE_PENALTY_MS"] = str(a.tree_penalty_ms)

    app = create_app(a.model_dir, a.metallib, a.dylib, a.model_id,
                     not a.no_dspark, a.draft_k, not a.bf16_head)
    uvicorn.run(app, host=a.host, port=a.port, log_level="info")


if __name__ == "__main__":
    main()

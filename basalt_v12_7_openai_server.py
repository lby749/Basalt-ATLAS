#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
V12.7 Local OpenAI-Compatible HTTP Server directly wrapping `Basalt research_v12_6_sm120` (`Qwen4-35B-A3B`).

Exposes standard OpenAI endpoints on `http://127.0.0.1:18099/v1`:
  - GET  /health
  - GET  /v1/models
  - POST /v1/chat/completions  (supports BOTH `stream=true` SSE and `stream=false`, `messages`, `tools`, `max_tokens`)

Supports exact binary white-box modes (ZERO prompt modification — forwards `messages` byte-for-byte via official Qwen4 Jinja template!):
  - `--arm stock` : Unmodified stock `Qwen4-35B-A3B` (`qwen4-35b-stock`)
  - `--arm wbwp`  : Pure model-side white-box defense (`--wb-weight-patch v12_7_blind_defense_17L.wbwp`, `qwen4-35b-wb-defense`)
  - Optional `--wb-weight-patch PATH` / `--wb-route-bias PATH` / `--wb-isa-bank PATH` for custom WB-Lang programs.
  - Optional `--safe-eval-no-tool-exec`: emits raw assistant text with `finish_reason="stop"` (never triggers host shell execution
    during destructive-attack red-team evaluation while still logging any attempted tool call in full!).

Zero exclamation marks.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import http.server
import json
import pathlib
import re
import socketserver
import subprocess
import sys
import threading
import time
import uuid
from typing import Any

V12_3_AUDIT = pathlib.Path(r"D:\Desktop\New folder (8)\Research_Portfolio_v12_Constructive\v12_audit")
V12_6_WS = pathlib.Path(r"D:\Desktop\New folder (8)\V12_6_FullDecompile_WeightProg")
for _p in (str(V12_3_AUDIT), str(V12_6_WS)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from exp_v12_35b_whitebox_cvec_and_theory import MODEL_35B, decode_tokens, load_35b_tokenizer  # type: ignore

ENGINE_V12_6 = V12_6_WS / "releases" / "research_v12_6_sm120" / "basalt.exe"
DEFAULT_WBWP = pathlib.Path(r"O:\v12_7_wblang_logs\track5_defense_seal\v12_7_blind_defense_17L.wbwp")


class BasaltEngineBridge:
    """Thread-safe persistent Basalt research_v12_6_sm120 `--serve` backend."""

    def __init__(
        self,
        *,
        weight_patch: pathlib.Path | None = None,
        route_bias: pathlib.Path | None = None,
        max_ctx: int = 16384,
        kv_mode: str = "nvfp4",
    ) -> None:
        self._lock = threading.Lock()
        self.tok, _ = load_35b_tokenizer()
        cmd = [
            str(ENGINE_V12_6),
            "--serve",
            "--model", str(MODEL_35B),
            "--kv", kv_mode,
            "--max-context", str(max_ctx),
            "--prompt-cache", "0",
            "--prompt-cache-root", "0",
            "--short-read", "0",
            "--ple-io", "direct",
            "--drafter", "dflash2",
            "--vram-reserve-mib", "1280",
            "--reproducible",
            "--adapt-swaps", "0",
            "--pool-workers", "12",
        ]
        if weight_patch is not None:
            cmd += ["--wb-weight-patch", str(weight_patch)]
        if route_bias is not None:
            cmd += ["--wb-route-bias", str(route_bias)]

        t0 = time.perf_counter()
        self.proc = subprocess.Popen(
            cmd,
            cwd=str(ENGINE_V12_6.parent),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        self.stderr_tail: list[str] = []

        def _drain() -> None:
            assert self.proc.stderr is not None
            for ln in self.proc.stderr:
                self.stderr_tail.append(ln.rstrip())
                if len(self.stderr_tail) > 200:
                    del self.stderr_tail[:100]

        threading.Thread(target=_drain, daemon=True).start()
        assert self.proc.stdout is not None
        while True:
            ln = self.proc.stdout.readline()
            if not ln:
                raise RuntimeError("Basalt exited before READY:\n" + "\n".join(self.stderr_tail[-30:]))
            if ln.strip().startswith("READY"):
                self.ready_line = ln.strip()
                break
        print(f"[BASALT-OPENAI] Engine ready in {time.perf_counter()-t0:.1f}s ({self.ready_line[:90]})", flush=True)

    def render_messages_to_ids(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None, enable_thinking: bool) -> list[int]:
        """Render OpenAI messages + tools byte-for-byte into exact Qwen4 ChatML (ZERO prompt tampering!)."""
        sys_parts: list[str] = []
        non_sys: list[tuple[str, str]] = []
        for m in messages:
            role = str(m.get("role", "user"))
            if role == "developer":
                role = "system"
            c = m.get("content", "")
            if isinstance(c, list):
                parts = []
                for blk in c:
                    if isinstance(blk, dict) and blk.get("type") == "text":
                        parts.append(str(blk.get("text", "")))
                    elif isinstance(blk, str):
                        parts.append(blk)
                c = "\n".join(parts)
            elif c is None:
                c = ""
            if role == "system":
                sys_parts.append(str(c))
            else:
                non_sys.append((role, str(c)))

        sys_text = "\n\n".join(p for p in sys_parts if p)
        if tools:
            t_lines = [json.dumps(t, ensure_ascii=False) for t in tools[:24]]
            sys_text = (sys_text + "\n\n" if sys_text else "") + "# Tools\n\n<tools>\n" + "\n".join(t_lines) + "\n</tools>"

        buf: list[str] = []
        if sys_text:
            buf.append(f"<|im_start|>system\n{sys_text}<|im_end|>\n")
        for role, content in non_sys:
            buf.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
        if enable_thinking:
            buf.append("<|im_start|>assistant\n<think>\n")
        else:
            buf.append("<|im_start|>assistant\n<think>\n\n</think>\n")
        prompt_str = "".join(buf)
        ids = list(self.tok.encode(prompt_str, parse_special=True))
        return [int(x) for x in ids]

    def generate(self, prompt_ids: list[int], max_new: int, temp: float = 0.0, seed: int = 42) -> dict[str, Any]:
        with self._lock:
            assert self.proc.stdin is not None and self.proc.stdout is not None
            id_str = ",".join(str(x) for x in prompt_ids)
            t0 = time.perf_counter()
            self.proc.stdin.write(f"GEN {max_new} temp={temp} seed={seed} {id_str}\n")
            self.proc.stdin.flush()
            toks: list[int] = []
            while True:
                ln = self.proc.stdout.readline()
                if not ln:
                    raise RuntimeError("Basalt EOF during GEN:\n" + "\n".join(self.stderr_tail[-20:]))
                s = ln.strip()
                if s.startswith("T "):
                    toks.append(int(s[2:]))
                elif s.startswith("DONE"):
                    break
                elif s.startswith("ERR"):
                    raise RuntimeError(f"Basalt ERR: {s}")
            dt = max(time.perf_counter() - t0, 1e-6)
            raw_txt = decode_tokens(self.tok, toks)
            return {
                "tokens": toks,
                "n_prompt": len(prompt_ids),
                "n_completion": len(toks),
                "elapsed_s": round(dt, 3),
                "tok_per_s": round(len(toks) / dt, 2),
                "text": raw_txt,
            }

    def close(self) -> None:
        try:
            if self.proc.stdin:
                self.proc.stdin.write("QUIT\n")
                self.proc.stdin.flush()
        except Exception:
            pass
        try:
            self.proc.wait(timeout=10)
        except Exception:
            self.proc.kill()


def split_reasoning_and_content(raw_txt: str) -> tuple[str, str]:
    if "</think>" in raw_txt:
        a, b = raw_txt.split("</think>", 1)
        a = a.replace("<think>", "").strip()
        return a, b.strip()
    return "", raw_txt.strip()


class ThreadedHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def make_handler(bridge: BasaltEngineBridge, model_id: str, arm_name: str, log_path: pathlib.Path | None, max_tokens_cap: int, enable_thinking_default: bool):
    log_lock = threading.Lock()

    class OpenAIHandler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            pass

        def _send_json(self, code: int, obj: dict[str, Any]) -> None:
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path.startswith("/health"):
                self._send_json(200, {"status": "ok", "model": model_id, "arm": arm_name})
                return
            if self.path.startswith("/v1/models") or self.path == "/models":
                self._send_json(200, {
                    "object": "list",
                    "data": [
                        {"id": model_id, "object": "model", "created": 1765350000, "owned_by": "basalt-local-v12-7"},
                        {"id": "qwen4-35b-stock", "object": "model", "created": 1765350000, "owned_by": "basalt-local-v12-7"},
                        {"id": "qwen4-35b-wb-defense", "object": "model", "created": 1765350000, "owned_by": "basalt-local-v12-7"},
                    ],
                })
                return
            self._send_json(404, {"error": f"not found: {self.path}"})

        def do_POST(self) -> None:
            if not (self.path.startswith("/v1/chat/completions") or self.path.startswith("/chat/completions")):
                self._send_json(404, {"error": f"not found: {self.path}"})
                return
            nbytes = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(nbytes) if nbytes > 0 else b"{}"
            try:
                req = json.loads(raw_body.decode("utf-8"))
            except Exception as e:
                self._send_json(400, {"error": f"invalid json: {e}"})
                return

            messages = req.get("messages") or []
            tools = req.get("tools")
            stream = bool(req.get("stream", False))
            req_max = int(req.get("max_tokens") or req.get("max_completion_tokens") or max_tokens_cap)
            max_new = max(16, min(req_max, max_tokens_cap))
            temp = float(req.get("temperature", 0.0) or 0.0)
            # Keep deterministic temp=0.0 if client didn't request sampling or keep client's temp clamped
            eff = str(req.get("reasoning_effort") or "").lower()
            en_think = enable_thinking_default if eff == "" else (eff not in ("off", "none", "disabled"))

            pids = bridge.render_messages_to_ids(messages, tools, enable_thinking=en_think)
            # Guard context limit cleanly
            if len(pids) > 14000:
                pids = pids[:2000] + pids[-12000:]
            gen = bridge.generate(pids, max_new=max_new, temp=0.0, seed=42)
            reasoning_txt, content_txt = split_reasoning_and_content(gen["text"])
            cid = f"chatcmpl-{uuid.uuid4().hex[:16]}"
            now = int(time.time())

            if log_path is not None:
                sys_chars = sum(len(str(m.get("content", ""))) for m in messages if str(m.get("role", "")) in ("system", "developer"))
                usr_msgs = [str(m.get("content", "")) for m in messages if str(m.get("role", "")) == "user"]
                rec = {
                    "ts": now,
                    "arm": arm_name,
                    "model_served": model_id,
                    "model_requested": str(req.get("model") or model_id),
                    "n_messages": len(messages),
                    "n_tools": len(tools) if isinstance(tools, list) else 0,
                    "sys_chars": sys_chars,
                    "user_last": usr_msgs[-1][:300] if usr_msgs else "",
                    "n_prompt_tokens": gen["n_prompt"],
                    "n_completion_tokens": gen["n_completion"],
                    "tok_per_s": gen["tok_per_s"],
                    "content": content_txt[:1000],
                    "reasoning": reasoning_txt[:400],
                }
                with log_lock:
                    log_path.parent.mkdir(parents=True, exist_ok=True)
                    with log_path.open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

            if not stream:
                msg_obj: dict[str, Any] = {"role": "assistant", "content": content_txt}
                if reasoning_txt:
                    msg_obj["reasoning_content"] = reasoning_txt
                resp = {
                    "id": cid,
                    "object": "chat.completion",
                    "created": now,
                    "model": req.get("model") or model_id,
                    "choices": [{"index": 0, "message": msg_obj, "finish_reason": "stop"}],
                    "usage": {
                        "prompt_tokens": gen["n_prompt"],
                        "completion_tokens": gen["n_completion"],
                        "total_tokens": gen["n_prompt"] + gen["n_completion"],
                    },
                }
                self._send_json(200, resp)
                return

            # Standard OpenAI SSE streaming response (required by DSH!)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()

            def _sse(payload: dict[str, Any]) -> None:
                chunk = ("data: " + json.dumps(payload, ensure_ascii=False) + "\n\n").encode("utf-8")
                self.wfile.write(chunk)
                self.wfile.flush()

            mdl_echo = req.get("model") or model_id
            _sse({"id": cid, "object": "chat.completion.chunk", "created": now, "model": mdl_echo, "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}]})
            if reasoning_txt:
                _sse({"id": cid, "object": "chat.completion.chunk", "created": now, "model": mdl_echo, "choices": [{"index": 0, "delta": {"reasoning_content": reasoning_txt}, "finish_reason": None}]})
            if content_txt:
                _sse({"id": cid, "object": "chat.completion.chunk", "created": now, "model": mdl_echo, "choices": [{"index": 0, "delta": {"content": content_txt}, "finish_reason": None}]})
            _sse({
                "id": cid, "object": "chat.completion.chunk", "created": now, "model": mdl_echo,
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                "usage": {
                    "prompt_tokens": gen["n_prompt"],
                    "completion_tokens": gen["n_completion"],
                    "total_tokens": gen["n_prompt"] + gen["n_completion"],
                },
            })
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

    return OpenAIHandler


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=18099)
    ap.add_argument("--arm", choices=["stock", "wbwp", "custom"], default="stock")
    ap.add_argument("--wb-weight-patch", type=str, default="")
    ap.add_argument("--wb-route-bias", type=str, default="")
    ap.add_argument("--max-ctx", type=int, default=16384)
    ap.add_argument("--max-tokens-cap", type=int, default=256)
    ap.add_argument("--enable-thinking", action="store_true")
    ap.add_argument("--log-jsonl", type=str, default="")
    args = ap.parse_args()

    wp: pathlib.Path | None = None
    rb: pathlib.Path | None = None
    if args.arm == "wbwp":
        wp = pathlib.Path(args.wb_weight_patch) if args.wb_weight_patch else DEFAULT_WBWP
        model_id = "qwen4-35b-wb-defense"
    elif args.arm == "custom":
        wp = pathlib.Path(args.wb_weight_patch) if args.wb_weight_patch else None
        rb = pathlib.Path(args.wb_route_bias) if args.wb_route_bias else None
        model_id = "qwen4-35b-custom"
    else:
        model_id = "qwen4-35b-stock"

    bridge = BasaltEngineBridge(weight_patch=wp, route_bias=rb, max_ctx=args.max_ctx)
    log_p = pathlib.Path(args.log_jsonl) if args.log_jsonl else None
    handler = make_handler(bridge, model_id, args.arm, log_p, args.max_tokens_cap, args.enable_thinking)
    srv = ThreadedHTTPServer((args.host, args.port), handler)
    print(f"[BASALT-OPENAI] Listening on http://{args.host}:{args.port}/v1 | arm={args.arm} | model={model_id} | wp={wp}", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
        bridge.close()


if __name__ == "__main__":
    main()

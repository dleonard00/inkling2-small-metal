#!/usr/bin/env python3
"""Lightweight prompt-only Jinja chat template + HF BPE encoder sidecar for inkling2-http.
Called ONCE per HTTP request before prefill (0% CPU & 0 GIL during decode / SSE streaming).
Supports OpenAI /v1/chat/completions, OpenAI /v1/completions, and Anthropic /v1/messages.
"""
import json
import sys
from pathlib import Path
from transformers import AutoTokenizer


def main():
    model_dir = Path(sys.argv[1])
    tok = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)
    sys.stdout.write("READY\n")
    sys.stdout.flush()

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            body = json.loads(line)
            endpoint = body.get("_endpoint", "openai")
            include_usage = bool((body.get("stream_options") or {}).get("include_usage", False))

            if endpoint == "completions":
                prompt = body.get("prompt", "")
                if isinstance(prompt, list):
                    prompt = prompt[0] if prompt else ""
                ids = tok.encode(str(prompt), add_special_tokens=False)
                stop = body.get("stop") or []
                if isinstance(stop, str):
                    stop = [stop]
                out = {
                    "ids": ids,
                    "stream": bool(body.get("stream", False)),
                    "include_usage": include_usage,
                    "max_tokens": int(body.get("max_tokens") or 1024),
                    "temperature": float(body.get("temperature", 0.0) or 0.0),
                    "top_p": float(body.get("top_p", 1.0) or 1.0),
                    "top_k": int(body.get("top_k", 0) or 0),
                    "seed": body.get("seed"),
                    "stop": stop,
                    "model": body.get("model") or "",
                }
                sys.stdout.write(json.dumps(out) + "\n")
                sys.stdout.flush()
                continue

            if endpoint == "anthropic":
                msgs = []
                sys_prompt = body.get("system")
                if isinstance(sys_prompt, str) and sys_prompt:
                    msgs.append({"role": "system", "content": sys_prompt})
                elif isinstance(sys_prompt, list):
                    stxt = "".join(p.get("text", "") for p in sys_prompt if isinstance(p, dict))
                    if stxt:
                        msgs.append({"role": "system", "content": stxt})
                for m in body.get("messages", []):
                    c = m.get("content", "")
                    if isinstance(c, list):
                        c = "".join(
                            p.get("text", "")
                            for p in c
                            if isinstance(p, dict) and p.get("type") == "text"
                        )
                    msgs.append({"role": m.get("role", "user"), "content": c})
                thinking = body.get("thinking")
                eff = "high" if (isinstance(thinking, dict) and thinking.get("type") == "enabled") else "none"
                tools = None
                if body.get("tools"):
                    tools = []
                    for t in body["tools"]:
                        if "function" in t:
                            tools.append(t)
                        else:
                            tools.append({
                                "type": "function",
                                "function": {
                                    "name": t.get("name", ""),
                                    "description": t.get("description", ""),
                                    "parameters": t.get("input_schema", {}),
                                },
                            })
                kwargs = {"tokenize": False, "add_generation_prompt": True, "reasoning_effort": eff}
                if tools:
                    kwargs["tools"] = tools
                rendered = tok.apply_chat_template(msgs, **kwargs)
                ids = tok.encode(rendered, add_special_tokens=False)
                stop = body.get("stop_sequences") or []
                if isinstance(stop, str):
                    stop = [stop]
            else:
                messages = body.get("messages", [])
                if not messages:
                    raise ValueError("messages required")
                ctk = body.get("chat_template_kwargs") or {}
                eff = body.get("reasoning_effort", ctk.get("reasoning_effort", "high"))
                if body.get("enable_thinking") is False or ctk.get("enable_thinking") is False:
                    eff = "none"
                kwargs = {"tokenize": False, "add_generation_prompt": True}
                if eff is not None:
                    kwargs["reasoning_effort"] = eff
                tools = body.get("tools")
                if tools:
                    kwargs["tools"] = tools
                rendered = tok.apply_chat_template(messages, **kwargs)
                ids = tok.encode(rendered, add_special_tokens=False)
                stop = body.get("stop") or []
                if isinstance(stop, str):
                    stop = [stop]

            out = {
                "ids": ids,
                "stream": bool(body.get("stream", False)),
                "include_usage": include_usage,
                "max_tokens": int(body.get("max_tokens") or body.get("max_completion_tokens") or 1024),
                "temperature": float(body.get("temperature", 0.0) or 0.0),
                "top_p": float(body.get("top_p", 1.0) or 1.0),
                "top_k": int(body.get("top_k", 0) or 0),
                "seed": body.get("seed"),
                "stop": stop,
                "model": body.get("model") or "",
            }
            sys.stdout.write(json.dumps(out) + "\n")
            sys.stdout.flush()
        except Exception as e:
            sys.stdout.write(json.dumps({"error": str(e)}) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    main()

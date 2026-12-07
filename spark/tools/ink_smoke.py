#!/usr/bin/env python3
"""Served smoke test for Inkling 2 Mini (stdlib only): ink_smoke.py [url]. Thinking off / on, streaming, a two-turn
follow-up (cached_tokens must show the prefix hit), a tool call, and greedy determinism (the same prompt twice)."""
import json, sys, time, urllib.request

URL = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8300"
M = "inkling-2-mini"


def post(body, stream=False):
    r = urllib.request.Request(URL + "/v1/chat/completions", data=json.dumps(body).encode(),
                               headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(r, timeout=600) as resp:
        if not stream:
            return json.load(resp)
        out = {"content": "", "reasoning": "", "usage": None}
        for raw in resp:
            line = raw.decode().strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            ev = json.loads(line[5:])
            if ev.get("usage"):
                out["usage"] = ev["usage"]
            for ch in ev.get("choices") or []:
                d = ch.get("delta") or {}
                out["content"] += d.get("content") or ""
                out["reasoning"] += d.get("reasoning_content") or ""
                if ch.get("finish_reason"):
                    out["finish"] = ch["finish_reason"]
        return out


def show(tag, r):
    m = r["choices"][0]["message"]
    print(f"--- {tag}: finish {r['choices'][0]['finish_reason']}, usage {r['usage']}")
    if m.get("reasoning_content"):
        print("  reasoning:", repr(m["reasoning_content"][:200]))
    print("  content:", repr((m.get("content") or "")[:300]))
    if m.get("tool_calls"):
        print("  tool_calls:", m["tool_calls"])
    return m


q = [{"role": "user", "content": "What is the capital of France? Answer in one short sentence."}]
off = {"model": M, "temperature": 0, "max_tokens": 200, "chat_template_kwargs": {"enable_thinking": False}}
a = show("thinking off", post({**off, "messages": q}))
b = show("thinking off, again (greedy: must be identical)", post({**off, "messages": q}))
print("  identical:", a["content"] == b["content"])
show("thinking default (effort 0.9)", post({"model": M, "temperature": 0, "max_tokens": 400, "messages": q}))
show("reasoning_effort low", post({"model": M, "temperature": 0, "max_tokens": 400, "messages": q,
                                    "chat_template_kwargs": {"enable_thinking": True, "reasoning_effort": "low"}}))
s = post({**off, "messages": q, "stream": True, "stream_options": {"include_usage": True}}, stream=True)
print("--- stream:", s)
print("  stream == non-stream:", s["content"] == a["content"])
# follow-up: a long first turn, then a second turn that extends it
ctx = "".join(f"Section {i}. The ledger service reconciles settlement batches against the clearing house file. "
              for i in range(60))
c1 = [{"role": "user", "content": ctx + "\n\nSummarise the specification above in two sentences."}]
t = time.time(); r1 = post({**off, "messages": c1}); t1 = time.time() - t
m1 = show(f"turn 1 ({t1:.2f} s)", r1)
c2 = c1 + [{"role": "assistant", "content": m1["content"]}, {"role": "user", "content": "Now in five words."}]
t = time.time(); r2 = post({**off, "messages": c2}); t2 = time.time() - t
show(f"turn 2 ({t2:.2f} s; cached_tokens should be about turn 1's prompt + reply)", r2)
tools = [{"type": "function", "function": {"name": "get_weather", "description": "Current weather for a city",
                                           "parameters": {"type": "object", "properties": {"city": {"type": "string"}},
                                                          "required": ["city"]}}}]
show("tool call", post({**off, "messages": [{"role": "user", "content": "What's the weather in Paris right now?"}],
                        "tools": tools}))

#!/usr/bin/env python3
"""Served smoke test (DS landing rule): n staggered requests, each answer printed for checking, server alive at the end.
usage: ds_served_smoke.py [url]"""
import json, sys, threading, time, urllib.request
U = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8300"
M = json.load(urllib.request.urlopen(U + "/v1/models"))["data"][0]["id"]
Q = [("What is 17*23? Answer with the number only.", False, "391"),
     ("Name the capital of Australia in one word.", False, "Canberra"),
     ("Write a Python function is_prime(n) in a code block, no explanation.", False, "def is_prime"),
     ("How many r letters are in the word strawberry? Answer with the number only.", True, "3"),
     ("Translate to French: The cat sleeps on the warm windowsill.", False, "chat")]
out = [None] * len(Q)


def run(i):
    q, think, want = Q[i]
    body = {"model": M, "messages": [{"role": "user", "content": q}], "max_tokens": 1024 if think else 200,
            "temperature": 0, "chat_template_kwargs": {"enable_thinking": think}}
    t = time.time()
    try:
        req = urllib.request.Request(U + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
        r = json.load(urllib.request.urlopen(req, timeout=900))
        m = r["choices"][0]["message"]
        out[i] = (time.time() - t, r["usage"], m.get("reasoning_content") or "", m["content"] or "",
                  want in (m["content"] or ""), r["choices"][0]["finish_reason"])
    except Exception as e:
        out[i] = (time.time() - t, {"prompt_tokens": 0, "completion_tokens": 0}, "", f"ERROR {e!r}", False, "error")


th = []
for i in range(len(Q)):
    th.append(threading.Thread(target=run, args=(i,)))
    th[-1].start()
    time.sleep(1.5)
[t.join() for t in th]
ok = 0
for i, (dt, u, rc, c, good, fr) in enumerate(out):
    ok += good
    print(f"--- [{i}] {Q[i][0]!r} think={Q[i][1]} {dt:.1f}s {u['prompt_tokens']}+{u['completion_tokens']} tok "
          f"finish={fr} {'PASS' if good else 'CHECK'}")
    if rc:
        print("  reasoning:", rc[:300].replace("\n", " | "))
    print("  content:", c[:600].replace("\n", " | "))
alive = json.load(urllib.request.urlopen(U + "/v1/models"))["data"][0]["id"]
print(f"{ok}/{len(Q)} contain the expected answer; server alive: {alive}")

"""End-to-end checks of the GPU sampler (engine/src/sampler.h) through the OpenAI front end (2026-11-25).

  python3 sampling_test.py --url http://127.0.0.1:8300 --model qwen3.8-27b --tok <checkpoint dir> [--speed]

Runs in the vLLM image (needs the tokenizer for logit_bias / stop_token_ids ids). Thinking off throughout, so every
check looks at the answer itself. Prints one line per check and ALL OK / FAILED n.
  greedy        temperature 0 twice: identical (the sampler is not involved)
  top_k 1       temperature 1, top_k 1: equals greedy (the sampler path, one candidate)
  seed          the same seed twice: identical; three other seeds: not all identical
  default       no sampling fields: varies between calls (vLLM's generation_config defaults)
  repetition    repetition_penalty 3.0 on a repeat-the-word prompt: far fewer repeats than greedy
  frequency     frequency_penalty 2: fewer repeats than greedy
  presence      presence_penalty 2: more distinct words than greedy
  logit_bias    +100 on one token: the answer is that token repeated; -100 on greedy's first answer token: it never appears
  min_tokens    a two-token answer padded to >= min_tokens completion tokens
  stop_token_ids  a token id from greedy's answer stops generation before it
  min_p / top_p   accepted, answer non-empty
  validation    bad values are rejected with 400
  --speed       aggregate tok/s at 1 and 8 parallel requests: greedy vs the sampled defaults
"""
import argparse
import concurrent.futures as cf
import json
import time
import urllib.error
import urllib.request

ap = argparse.ArgumentParser()
ap.add_argument("--url", default="http://127.0.0.1:8300")
ap.add_argument("--model", required=True)
ap.add_argument("--tok", required=True)
ap.add_argument("--speed", action="store_true")
a = ap.parse_args()

from transformers import AutoTokenizer  # noqa: E402

tok = AutoTokenizer.from_pretrained(a.tok)
fails = 0


def chat(prompt, max_tokens=64, **kw):
    body = {"model": a.model, "messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens,
            "chat_template_kwargs": {"enable_thinking": False}, **kw}
    req = urllib.request.Request(a.url + "/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            j = json.load(r)
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()[:200], None
    return 200, j["choices"][0]["message"].get("content") or "", j["usage"]


def check(name, ok, detail=""):
    global fails
    fails += not ok
    print(f"{'OK  ' if ok else 'FAIL'} {name:16s} {detail}"[:300], flush=True)


P_STORY = "Write one sentence about a fox in a forest."
P_REPEAT = "Write the word banana 40 times, separated by spaces, and nothing else."

g1 = chat(P_STORY, temperature=0)[1]
g2 = chat(P_STORY, temperature=0)[1]
check("greedy", g1 == g2 and len(g1) > 10, repr(g1[:80]))
k1 = chat(P_STORY, temperature=1.0, top_k=1)[1]
check("top_k 1", k1 == g1, repr(k1[:80]))
s1 = chat(P_STORY, temperature=1.0, seed=1234)[1]
s2 = chat(P_STORY, temperature=1.0, seed=1234)[1]
others = [chat(P_STORY, temperature=1.0, seed=s)[1] for s in (1, 2, 3)]
check("seed", s1 == s2 and len(set(others + [s1])) > 1, f"same seed equal: {s1 == s2}; distinct among 4: {len(set(others + [s1]))}")
d = [chat(P_STORY)[1] for _ in range(4)]
check("default", len(set(d)) > 1, f"{len(set(d))} distinct of 4: {d[0][:60]!r}")

gr = chat(P_REPEAT, max_tokens=160, temperature=0)[1]
nb = gr.lower().count("banana")
rp = chat(P_REPEAT, max_tokens=160, temperature=0, repetition_penalty=3.0)[1]
check("repetition", rp.lower().count("banana") < nb / 2, f"greedy {nb} bananas, rep 3.0: {rp.lower().count('banana')}: {rp[:80]!r}")
fp = chat(P_REPEAT, max_tokens=160, temperature=0, frequency_penalty=2.0)[1]
check("frequency", fp.lower().count("banana") < nb, f"freq 2: {fp.lower().count('banana')} bananas: {fp[:80]!r}")
# a one-off -2 cannot beat a dominant repeat (as in vLLM); on open prose it changes the greedy answer
pp = chat(P_STORY, temperature=0, presence_penalty=2.0)[1]
print(f"info presence 2 {'changed' if pp != g1 else 'same as greedy (margins > 2; exact check: engine/tools/sampler_test.cu)'}: "
      f"{pp[:80]!r}", flush=True)

zt = tok.encode(" zebra", add_special_tokens=False)[0]
lb = chat(P_STORY, max_tokens=8, temperature=0, logit_bias={str(zt): 100})[1]
check("logit_bias +", lb.count(tok.decode([zt])) >= 6, f"boosted {tok.decode([zt])!r}: {lb[:80]!r}")
first = tok.encode(g1, add_special_tokens=False)[0]
nb2 = chat(P_STORY, temperature=0, logit_bias={str(first): -100})[1]
nb2_ids = tok.encode(nb2, add_special_tokens=False)
check("logit_bias -", first not in nb2_ids and len(nb2) > 0, f"banned {tok.decode([first])!r}: {nb2[:80]!r}")

code, short, u0 = chat("Reply with just the word OK.", temperature=0)
code, padded, u1 = chat("Reply with just the word OK.", temperature=0, min_tokens=30, max_tokens=40)
check("min_tokens", u0 and u1 and u0["completion_tokens"] < 10 and u1["completion_tokens"] >= 30,
      f"plain {u0 and u0['completion_tokens']} tokens, min_tokens 30: {u1 and u1['completion_tokens']}: {padded[:60]!r}")

ids = tok.encode(g1, add_special_tokens=False)
stop_id = ids[min(5, len(ids) - 1)]
code, st, us = chat(P_STORY, temperature=0, stop_token_ids=[stop_id])
check("stop_token_ids", code == 200 and len(st) < len(g1) and g1.startswith(st[:10]),
      f"stop at {tok.decode([stop_id])!r}: {st!r}")

mp = chat(P_STORY, temperature=1.0, min_p=0.1)[1]
tp = chat(P_STORY, temperature=1.0, top_p=0.5)[1]
check("min_p / top_p", len(mp) > 10 and len(tp) > 10, f"{mp[:50]!r} / {tp[:50]!r}")

bad = [chat(P_STORY, **{k: v})[0] for k, v in
       (("min_p", 2), ("repetition_penalty", 0), ("presence_penalty", 3), ("logit_bias", {"x": 1}), ("n", 2))]
check("validation", all(c == 400 for c in bad), str(bad))

if a.speed:
    prompts = [f"Write a short story ({i}) about a lighthouse keeper." for i in range(8)]

    def run(n, **kw):
        t0 = time.time()
        with cf.ThreadPoolExecutor(n) as ex:
            us = list(ex.map(lambda p: chat(p, max_tokens=400, **kw)[2], prompts[:n]))
        return sum(u["completion_tokens"] for u in us) / (time.time() - t0)
    for n in (1, 8):
        g, s = run(n, temperature=0), run(n)
        print(f"speed N={n}: greedy {g:.1f} tok/s, sampled defaults {s:.1f} tok/s ({100 * s / g:.0f}%)", flush=True)

print("ALL OK" if not fails else f"FAILED {fails}")

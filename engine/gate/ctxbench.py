"""ctxbench.py: engine-agnostic served prefill + decode at a given context (OpenAI chat API, streaming), 21 Nov 2026.
Shared copy in engine/gate/ since 22 Nov (refactor C2 served tooling; from results/studio-bench-2026-11-21/scripts):
every row now carries an answer/text check (IDEAS #37, as the 27B lane's ss.py), so no served run is speed-only.

  python3 -I ctxbench.py --url http://127.0.0.1:PORT --model ID --label TAG --out rows.jsonl \
      --ctx 2,4,16,64,128 [--n 1] [--max-tokens 256] [--reps 2] [--task prose|count] [--prime]

Every prompt = a unique nonce line (label, rep, stream, time: no prefix-cache hit across runs) + seeded filler words
sized to CTX x 1024 tokens with the server's own tokenizer (calibrated once per server from usage.prompt_tokens) + a
task line. Identical text (bar the nonce) for every engine. Greedy, thinking off, ignore_eos, stream with usage.

- B=1 row: prefill tok/s = prompt_tokens / time to first content token (includes one decode step), decode tok/s =
  (completion_tokens - 1) / (last - first content chunk). A chunk may carry several tokens (drafts): usage counts them.
- N>1 with --prime: every stream's prompt is sent once with max_tokens 1 (all at once), then the same prompts again at
  once: the second pass resumes from the prompt cache, so all N decode together. Aggregate = tokens that arrive while
  all N decode / that window (NaN if they never overlap). cached_tokens is recorded where the server reports it.
- Errors (HTTP, timeouts, short replies) are recorded as rows with "error" and never dropped from a summary.
- Text checks (22 Nov): every stream records `degen` (unique word 4-grams < 0.3, or fewer than one word per 16 tokens)
  and its full `text`. --salt S makes the nonce sha256(S|ctx|rep|stream), so two servers (drafts off / on, two
  builds, two engines) get byte-identical prompts; --ref ROWS:LABEL then compares each stream's text with that label's
  stream of the same ctx / rep / stream index (`ref_match`, `ref_prefix` = common prefix in characters). Exit status 1
  if any stream errored, came back short, is degenerate, or differs from --ref.
"""
import argparse, hashlib, json, random, sys, threading, time, urllib.request

W = ("alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima mike november oscar papa quebec romeo "
     "sierra tango uniform victor whiskey xray yankee zulu river stone cloud lamp harbor window copper meadow").split()
TASKS = {
    "prose": "Ignore the words above. Write a long, detailed story about a lighthouse keeper who finds a stranded ship "
             "during a winter storm. Keep writing until you are stopped.",
    "count": "Ignore the words above. Count from 1 to 4000, one number per line, nothing else.",
    "code": "Ignore the words above. Write a long, complete Python module: an LRU cache class with TTL support, a "
            "JSON-lines logger, a small CLI with argparse, docstrings everywhere and pytest unit tests for each part. "
            "Output only code. Keep writing until you are stopped.",
}
ap = argparse.ArgumentParser()
ap.add_argument("--url", required=True); ap.add_argument("--model", required=True)
ap.add_argument("--label", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--ctx", default="2,16,64,128"); ap.add_argument("--n", type=int, default=1)
ap.add_argument("--max-tokens", type=int, default=256); ap.add_argument("--reps", type=int, default=2)
ap.add_argument("--task", default="prose"); ap.add_argument("--prime", action="store_true")
ap.add_argument("--timeout", type=float, default=7200); ap.add_argument("--tpw", type=float, default=0)
ap.add_argument("--extra", default="", help="JSON merged into every request body")
ap.add_argument("--salt", default="", help="deterministic nonces: sha256(salt|ctx|rep|stream), identical prompts across servers")
ap.add_argument("--ref", default="", help="ROWS.jsonl:LABEL: compare every stream's text with that label's rows")
a = ap.parse_args()
EXTRA = json.loads(a.extra) if a.extra else {}

def body(prompt, max_tokens, stream=True):
    b = {"model": a.model, "messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens,
         "temperature": 0, "stream": stream, "ignore_eos": True,
         "chat_template_kwargs": {"enable_thinking": False}}
    if stream:
        b["stream_options"] = {"include_usage": True}
    b.update(EXTRA)
    return b

def post(b):
    req = urllib.request.Request(a.url + "/v1/chat/completions", json.dumps(b).encode(), {"Content-Type": "application/json"})
    return urllib.request.urlopen(req, timeout=a.timeout)

def filler(seed, nwords):
    r = random.Random(seed)
    return " ".join(r.choice(W) for _ in range(nwords))

def make_prompt(nonce, seed, ntok, tpw):
    return "run %s\n" % nonce + filler(seed, max(1, int((ntok - 60) / tpw))) + "\n" + TASKS[a.task]

def degen(s, ct):
    w = s.split()
    if ct >= 64 and len(w) < ct / 16:
        return True
    g = [tuple(w[i:i + 4]) for i in range(max(0, len(w) - 3))]
    return len(g) >= 32 and len(set(g)) / len(g) < 0.3

REF = {}
if a.ref:
    rf, rl = a.ref.rsplit(":", 1)
    for line in open(rf):
        r = json.loads(line)
        if r.get("label") == rl:
            for si, st in enumerate(r["streams"]):
                if st.get("text") is not None:
                    REF[(r["ctx_k"], r["rep"], si)] = st["text"]
    if not REF:
        sys.exit("ctxbench: --ref %s has no rows with text for label %s" % (rf, rl))
FAIL = []

def calibrate():
    if a.tpw:
        return a.tpw
    n = 6000
    with post(body("calib %f\n" % time.time() + filler(1, n) + "\n" + TASKS[a.task], 1, stream=False)) as f:
        u = json.load(f).get("usage") or {}
    return (u.get("prompt_tokens") or 1.4 * n) / n

def stream_one(prompt, max_tokens, res, i):
    t0 = time.time(); ts = []; usage = None; err = None; text = []
    try:
        with post(body(prompt, max_tokens)) as f:
            for line in f:
                line = line.decode().strip()
                if not line.startswith("data:") or line == "data: [DONE]":
                    continue
                d = json.loads(line[5:])
                ch = d.get("choices") or []
                if ch and (ch[0].get("delta") or {}).get("content"):
                    ts.append(time.time()); text.append(ch[0]["delta"]["content"])
                if d.get("usage"):
                    usage = d["usage"]
    except Exception as e:  # recorded, never dropped
        err = repr(e)[:300]
    full = "".join(text)
    res[i] = {"t0": t0, "ts": ts, "usage": usage, "err": err, "head": full[:160], "text": full,
              "sha": hashlib.sha256(full.encode()).hexdigest()[:16], "tend": full[-80:]}

def run(prompts, max_tokens):
    res = [None] * len(prompts)
    th = [threading.Thread(target=stream_one, args=(p, max_tokens, res, i)) for i, p in enumerate(prompts)]
    [t.start() for t in th]; [t.join() for t in th]
    return res

tpw = calibrate()
print("tokens per filler word: %.4f" % tpw, flush=True)
# warm-up: one short request (kernels, first allocation) not timed
run([make_prompt("warm-%s-%f" % (a.label, time.time()), 3, 512, tpw)], 16)
for ck in [float(x) for x in a.ctx.split(",")]:
    ntok = int(ck * 1024)
    for rep in range(1, a.reps + 1):
        nonce = (lambda s: hashlib.sha256(("%s|%g|%d|%d" % (a.salt, ck, rep, s)).encode()).hexdigest()[:32]) if a.salt \
            else (lambda s: "%s-%gk-r%d-s%d-%f" % (a.label, ck, rep, s, time.time()))
        prompts = [make_prompt(nonce(s), 1000 + s, ntok, tpw) for s in range(a.n)]
        prime = None
        if a.prime:
            tp = time.time(); pr = run(prompts, 1); prime = {"s": time.time() - tp, "err": [r["err"] for r in pr]}
        t_start = time.time(); res = run(prompts, a.max_tokens)
        rows = []
        for r in res:
            u = r["usage"] or {}
            c = u.get("completion_tokens", len(r["ts"]))
            ptd = u.get("prompt_tokens_details") or {}
            rows.append({"prompt_tokens": u.get("prompt_tokens"), "completion_tokens": c,
                         "cached_tokens": ptd.get("cached_tokens"),
                         "ttft_s": (r["ts"][0] - r["t0"]) if r["ts"] else None,
                         "decode_tok_s": (c - 1) / (r["ts"][-1] - r["ts"][0]) if len(r["ts"]) > 1 else None,
                         "chunks": len(r["ts"]), "err": r["err"], "head": r["head"], "sha": r["sha"],
                         "tail": r["tend"], "text": r["text"], "degen": degen(r["text"], c)})
            si = len(rows) - 1
            if (ck, rep, si) in REF:
                rt, tx = REF[(ck, rep, si)], r["text"]; m = 0
                while m < min(len(rt), len(tx)) and rt[m] == tx[m]:
                    m += 1
                rows[-1].update(ref_match=rt == tx, ref_prefix=m, ref_len=len(rt))
            elif a.ref:
                rows[-1].update(ref_match=None)
        ok = [r for r in res if r["ts"] and not r["err"]]
        agg = float("nan"); win = 0.0
        if len(ok) == len(res) and len(res) > 1:
            lo, hi = max(r["ts"][0] for r in res), min(r["ts"][-1] for r in res)
            if hi > lo:
                tok_in = sum(rw["completion_tokens"] * sum(1 for t in r["ts"] if lo <= t <= hi) / max(1, len(r["ts"]))
                             for r, rw in zip(res, rows))
                agg, win = tok_in / (hi - lo), hi - lo
        bad = [i for i, rw in enumerate(rows) if rw["err"] or (rw["completion_tokens"] or 0) < a.max_tokens]
        rec = {"label": a.label, "ctx_k": ck, "n": a.n, "rep": rep, "task": a.task, "max_tokens": a.max_tokens,
               "tpw": tpw, "prime": prime, "wall_s": time.time() - t_start, "streams": rows,
               "aggregate_tok_s": agg, "window_s": win, "short_or_error": bad, "salt": a.salt or None,
               "degenerate": [i for i, rw in enumerate(rows) if rw["degen"]],
               "ref_differs": [i for i, rw in enumerate(rows) if a.ref and rw.get("ref_match") is not True],
               "time": time.strftime("%F %T")}
        if bad or rec["degenerate"] or rec["ref_differs"]:
            FAIL.append((ck, rep))
        open(a.out, "a").write(json.dumps(rec) + "\n")
        s0 = rows[0]
        pf = (s0["prompt_tokens"] / s0["ttft_s"]) if s0["prompt_tokens"] and s0["ttft_s"] else float("nan")
        dec = [rw["decode_tok_s"] for rw in rows if rw["decode_tok_s"]]
        chk = "degenerate %s" % rec["degenerate"]
        if a.ref:
            chk += ", ref %s" % ("MATCH" if all(rw.get("ref_match") for rw in rows) else
                                 [("s%d differs at char %d/%d" % (i, rw["ref_prefix"], rw["ref_len"])) if rw.get("ref_match") is False
                                  else ("s%d no ref" % i) for i, rw in enumerate(rows) if not rw.get("ref_match")])
        print("%s %gk x%d rep %d: prompt %s tok, ttft %s s (%.1f tok/s), decode per stream %s, aggregate %.1f over %.1f s, "
              "cached %s, short/error %s, %s" % (a.label, ck, a.n, rep, s0["prompt_tokens"],
              None if s0["ttft_s"] is None else round(s0["ttft_s"], 2), pf,
              [round(x, 1) for x in dec], agg, win, [rw["cached_tokens"] for rw in rows], bad, chk), flush=True)
if FAIL:
    print("ctxbench: CHECK FAILED at (ctx_k, rep) %s (short/error, degenerate or differs from --ref)" % FAIL, flush=True)
    sys.exit(1)
print("ctxbench: checks ok (no short/error, no degenerate stream%s)" % (", every stream matches --ref" if a.ref else ""), flush=True)

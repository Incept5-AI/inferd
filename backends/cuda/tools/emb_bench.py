"""Concurrency bench for an OpenAI /v1/embeddings server (2026-11-26). Stdlib only.

  python3 emb_bench.py --url http://127.0.0.1:8400 --model <name> [--n 1,4,16] [--secs 15] [--shape query|doc|batch]

shape query: one ~30-token text per request (a search query); doc: one ~350-token text; batch: 16 docs per request;
c100: 100 chunks of ~350 tokens per request (a user embedding a document's chunks); mixed: client 0 sends queries,
the other N-1 send c100 jobs (query latency under bulk load, reported separately).
Each of N clients sends requests back to back for --secs; prints requests/s, texts/s, tokens/s (server's prompt_tokens)
and latency p50 / p95. First a check: the same text alone and inside a concurrent batch gives the same vector (cos).
"""
import argparse
import concurrent.futures as cf
import json
import math
import random
import time
import urllib.request

ap = argparse.ArgumentParser()
ap.add_argument("--url", default="http://127.0.0.1:8400")
ap.add_argument("--model", required=True)
ap.add_argument("--n", default="1,4,16")
ap.add_argument("--secs", type=float, default=15)
ap.add_argument("--shape", default="query,doc,batch")
a = ap.parse_args()
W = ("protein cell gene study patients results method model data analysis effect level increase treatment response "
     "risk clinical expression function role network signal pathway disease growth control sample group").split()


def text(n, r):
    return " ".join(r.choice(W) for _ in range(n))


def post(inputs):
    body = {"model": a.model, "input": inputs}
    req = urllib.request.Request(a.url + "/v1/embeddings", json.dumps(body).encode(), {"Content-Type": "application/json"})
    t = time.time()
    with urllib.request.urlopen(req, timeout=600) as f:
        j = json.load(f)
    return time.time() - t, j


def cos(x, y):
    return sum(p * q for p, q in zip(x, y)) / math.sqrt(sum(p * p for p in x) * sum(q * q for q in y))


r0 = random.Random(1)
probe = text(40, r0)
_, alone = post([probe])
with cf.ThreadPoolExecutor(8) as ex:  # the same text while 7 other clients' requests share the batch
    fs = [ex.submit(post, [text(300, random.Random(i))] * 4) for i in range(7)] + [ex.submit(post, [text(10, r0), probe])]
    mixed = fs[-1].result()[1]
c = cos(alone["data"][0]["embedding"], mixed["data"][1]["embedding"])
print(f"check: same text alone vs in a shared batch: cos {c:.6f} {'OK' if c > 0.999 else 'FAIL'}; dim {len(alone['data'][0]['embedding'])}",
      flush=True)

for shape in a.shape.split(","):
    for n in [int(x) for x in a.n.split(",")]:
        def client(k):
            r = random.Random(1000 * n + k)
            lat, texts, toks = [], 0, 0
            t_end = time.time() + a.secs
            sh = shape if shape != "mixed" else ("query" if k == 0 else "c100")
            while time.time() < t_end:
                inp = ([text(22, r)] if sh == "query" else [text(260, r)] if sh == "doc" else
                       [text(260, r) for _ in range(100 if sh == "c100" else 16)])
                dt, j = post(inp)
                lat.append(dt)
                texts += len(inp)
                toks += j["usage"]["prompt_tokens"]
            return lat, texts, toks
        t0 = time.time()
        with cf.ThreadPoolExecutor(n) as ex:
            res = list(ex.map(client, range(n)))
        el = time.time() - t0
        if shape == "mixed":
            ql, bl = sorted(res[0][0]), sorted(x for r in res[1:] for x in r[0])
            pq = lambda L, q: L[min(len(L) - 1, int(q * len(L)))] * 1000 if L else float("nan")
            btok = sum(r[2] for r in res[1:])
            print(f"mixed N={n:2d}: queries {len(ql)} p50 {pq(ql, 0.5):.0f} ms p95 {pq(ql, 0.95):.0f} ms max {pq(ql, 1.0):.0f} ms | "
                  f"{n - 1} bulk clients {btok / el:.0f} tok/s, job p50 {pq(bl, 0.5):.0f} ms", flush=True)
            continue
        lat = sorted(x for r in res for x in r[0])
        texts, toks = sum(r[1] for r in res), sum(r[2] for r in res)
        p = lambda q: lat[min(len(lat) - 1, int(q * len(lat)))] * 1000
        print(f"{shape:5s} N={n:2d}: {len(lat) / el:7.1f} req/s {texts / el:8.1f} texts/s {toks / el:9.0f} tok/s   "
              f"latency p50 {p(0.5):6.0f} ms  p95 {p(0.95):6.0f} ms", flush=True)

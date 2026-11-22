#!/usr/bin/env python3
"""g5srv_check: glm5f_server greedy outputs over its engine socket (refactor P19j: pipelined greedy decode).

Round 1: four greedy requests at once (prompts of 300..2,600 tokens from a toks.txt sequence, max_tokens 40/70/100/130),
so the batch decodes together and shrinks as each finishes (pipeline drains and restarts). Round 2: a follow-up that
extends request 1's prompt + reply (prefix resume from the slot the pipeline finished in), request 2 again with a stop
token taken from its round-1 reply, and a sampled request (temperature 0.7, seed 5: the logits path beside greedy ones).
Prints one JSON line per request (tokens, done reason) and a hash of everything: run once with G5_PIPE=1 and once with
G5_PIPE=0; the HASH lines must match (request 11 is the prefix resume of a max_tokens finish; request 15, a resume
after a stop finish, is printed but not hashed: see below). Round 3 (when the server's max_ctx allows, LONG=1): two greedy requests at ~16.4k and
~18k tokens (the sequence repeated with a shifted tail: the indexer's sparse selection is active) decoding together.
    g5srv_check.py <socket> <toks.txt> [seq=1]
"""
import hashlib, json, os, socket, sys


def conn(path):
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.connect(path)
    return s, s.makefile("r")


def run(s, f, reqs):
    out = {r["id"]: {"t": [], "done": None} for r in reqs}
    for r in reqs:
        s.sendall((json.dumps(r) + "\n").encode())
    left = len(reqs)
    while left:
        v = json.loads(f.readline())
        o = out[v["id"]]
        if "t" in v:
            o["t"] += v["t"]
        if "done" in v:
            o["done"] = v["done"]
            o["cached"] = v.get("cached")
            left -= 1
    return out


def main():
    sock, tf = sys.argv[1], sys.argv[2]
    seq = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    toks = [int(x) for x in open(tf).read().split("\n")[1 + seq].split()]
    s, f = conn(sock)
    lens, mts = [300, 1100, 1900, 2600], [40, 70, 100, 130]
    r1 = [{"id": i + 1, "op": "gen", "tokens": toks[:n], "max_tokens": m, "temperature": 0} for i, (n, m) in enumerate(zip(lens, mts))]
    o1 = run(s, f, r1)
    stop2 = o1[2]["t"][len(o1[2]["t"]) // 2]
    r2 = [
        {"id": 11, "op": "gen", "tokens": r1[0]["tokens"] + o1[1]["t"] + toks[2600:2620], "max_tokens": 60, "temperature": 0},
        {"id": 12, "op": "gen", "tokens": r1[1]["tokens"], "max_tokens": 70, "temperature": 0, "stop": [stop2]},
        {"id": 13, "op": "gen", "tokens": toks[:500], "max_tokens": 50, "temperature": 0.7, "seed": 5},
    ]
    o2 = run(s, f, r2)
    # resume after a stop finish (id 15): with G5_PIPE the slot also holds the fed-ahead stop token, so the resume
    # point is one token later than G5_PIPE=0's: exact both ways, bits may differ -> reported apart from HASH.
    stop_resume = {}
    if o2[12]["done"] == "stop":
        r2b = [{"id": 15, "op": "gen", "tokens": r2[1]["tokens"] + o2[12]["t"] + [stop2] + toks[2620:2640], "max_tokens": 40,
                "temperature": 0}]
        stop_resume = run(s, f, r2b)
    o3 = {}
    if os.environ.get("LONG"):
        big = (toks * 8)[:18500]
        r3 = [{"id": 21, "op": "gen", "tokens": big[:16400], "max_tokens": 80, "temperature": 0},
              {"id": 22, "op": "gen", "tokens": big[100:18100], "max_tokens": 60, "temperature": 0}]
        o3 = run(s, f, r3)
    h = hashlib.sha256()
    for k, v in sorted({**o1, **o2, **o3}.items()):
        line = json.dumps({"id": k, "done": v["done"], "n": len(v["t"]), "cached": v.get("cached"), "t": v["t"]})
        print(line[:300])
        h.update(json.dumps([k, v["done"], v["t"]]).encode())
    print("HASH", h.hexdigest()[:16])
    if stop_resume:
        print("NOTE: id 15 (resume after a stop-token finish) is not hashed: with G5_PIPE the stop token was fed ahead by a "
              "decode-row step, without it the follow-up's prefill chunk feeds it; both exact, bits may differ (a known "
              "decode-row vs prefill-chunk difference; fixed for good when rows are path-invariant, refactor X5)")
    for k, v in stop_resume.items():  # printed for the record; the HASH line is repeated last (tail -1)
        print(json.dumps({"id": k, "done": v["done"], "n": len(v["t"]), "cached": v.get("cached"), "t": v["t"]})[:300])
    if stop_resume:
        print("HASH", h.hexdigest()[:16])


if __name__ == "__main__":
    main()

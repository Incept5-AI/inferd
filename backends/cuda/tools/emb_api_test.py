"""API checks for an OpenAI /v1/embeddings server (inferd emb_inferd + embed_serve.py), stdlib only. 2026-11-26.
  python3 emb_api_test.py --url http://127.0.0.1:8400 --model <name>
Prints one line per check and ALL OK / FAILED n."""
import argparse, base64, json, math, struct, urllib.error, urllib.request
ap = argparse.ArgumentParser(); ap.add_argument("--url", required=True); ap.add_argument("--model", required=True)
a = ap.parse_args()
fails = 0


def post(path, body):
    req = urllib.request.Request(a.url + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=600) as f:
            return 200, json.load(f)
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"{}")


def check(name, ok, info=""):
    global fails
    fails += not ok
    print(f"{'OK  ' if ok else 'FAIL'} {name:28s} {info}"[:200], flush=True)


def emb(**kw):
    return post("/v1/embeddings", {"model": a.model, **kw})


norm = lambda v: math.sqrt(sum(x * x for x in v))
dot = lambda x, y: sum(p * q for p, q in zip(x, y))
m = json.load(urllib.request.urlopen(a.url + "/v1/models"))["data"][0]
D, L = m["embedding_dim"], m["max_model_len"]
check("models", D > 0 and L > 0, f"dim {D}, max_model_len {L}")
c, r = emb(input="The quick brown fox")
v = r["data"][0]["embedding"]
check("string input", c == 200 and len(v) == D and abs(norm(v) - 1) < 1e-3, f"dim {len(v)} |v| {norm(v):.4f} usage {r.get('usage')}")
c, r2 = emb(input=["The quick brown fox", "A slow green turtle"])
check("array input, order", c == 200 and len(r2["data"]) == 2 and r2["data"][1]["index"] == 1 and dot(r2["data"][0]["embedding"], v) > 0.9999)
c, t = post("/tokenize", {"prompt": "The quick brown fox"})
c2, r3 = emb(input=t["tokens"])
check("token-id input = text", c2 == 200 and dot(r3["data"][0]["embedding"], v) > 0.9999, f"{t['count']} tokens")
for d in (32, 256, 1024):
    c, r4 = emb(input="The quick brown fox", dimensions=d)
    w = r4["data"][0]["embedding"] if c == 200 else []
    pre = v[:d]
    ok = c == 200 and len(w) == d and abs(norm(w) - 1) < 1e-3 and dot(w, [x / norm(pre) for x in pre]) > 0.9999
    check(f"dimensions={d} (Matryoshka)", ok)
c, r5 = emb(input="The quick brown fox", encoding_format="base64")
b = base64.b64decode(r5["data"][0]["embedding"]) if c == 200 else b""
fv = struct.unpack(f"<{len(b) // 4}f", b)
check("encoding_format=base64", c == 200 and len(fv) == D and dot(fv, v) > 0.9999)
long_text = "word " * (L + 100)
c, r6 = emb(input=long_text)
check("over max_model_len -> 400", c == 400, r6.get("error", {}).get("message", ""))
c, r7 = emb(input=long_text, truncate_prompt_tokens=-1)
check("truncate_prompt_tokens=-1", c == 200 and r7["usage"]["prompt_tokens"] == L, f"usage {r7.get('usage')}")
c, r8 = emb(input="word " * 600, truncate_prompt_tokens=100)
check("truncate_prompt_tokens=100", c == 200 and r8["usage"]["prompt_tokens"] == 100)
for name, body in (("empty string", {"input": ""}), ("empty list", {"input": []}), ("dimensions=0", {"input": "x", "dimensions": 0}),
                   ("bad encoding_format", {"input": "x", "encoding_format": "f16"}), ("normalize=false", {"input": "x", "normalize": False}),
                   ("bad token id", {"input": [10 ** 9]})):
    c, r9 = emb(**body)
    check(f"{name} -> 400", c == 400, r9.get("error", {}).get("message", ""))
print("ALL OK" if not fails else f"FAILED {fails}")

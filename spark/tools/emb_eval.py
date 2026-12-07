"""Embedding-model checks for inferd's emb_check / emb_inferd (2026-11-26). Runs in the vLLM image (transformers, torch).

  python3 emb_eval.py prep  --model <dir> --work <dir> [--smoke] [--max-len 8192]  tokenise the test sets -> <work>/*.txt
                                         (--smoke: SciFact 100 queries + ~700 docs <= 512 tokens, 400 STS pairs, no NFCorpus;
                                          scores only comparable with other smoke runs)
  python3 emb_eval.py ref   --model <dir> --work <dir> --tag ref              transformers bf16 reference -> <tag>_*.f32
  python3 emb_eval.py score --work <dir> --tags ref,bf16,q8,q4 [--dims 1024,256]

Test sets (MTEB copies on the HF hub): SciFact and NFCorpus retrieval (nDCG@10, test split; queries get the Qwen3
instruction prompt "Instruct: <task>\\nQuery:", documents none, as in Qwen's own MTEB runs) and STS-B test (Spearman of
cosine vs the gold score, both sides prompted). Fidelity: cosine of each embedding with the reference's (tag `ref`).
Embedding files: raw fp32 [n][hidden], L2-normalised, one per id file, in id-file order.
"""
import argparse
import glob
import gzip
import json
import math
import os
import sys

import numpy as np

TASKS = {
    "scifact": "Given a scientific claim, retrieve documents that support or refute the claim",
    "nfc": "Given a question, retrieve relevant documents that best answer the question",
    "sts": "Retrieve semantically similar text.",
}
SETS = ["scifact_q", "scifact_d", "nfc_q", "nfc_d", "sts_a", "sts_b"]


def snap(repo, kind="datasets"):
    p = glob.glob(os.path.expanduser(f"~/.cache/huggingface/hub/{kind}--{repo.replace('/', '--')}/snapshots/*"))
    if not p:
        sys.exit(f"not in the HF cache: {repo}")
    return p[0]


def jl(path):
    op = gzip.open if path.endswith(".gz") else open
    with op(path, "rt") as f:
        return [json.loads(l) for l in f if l.strip()]


def find(root, *names):
    for n in names:
        m = glob.glob(os.path.join(root, "**", n), recursive=True)
        if m:
            return sorted(m)[0]
    sys.exit(f"none of {names} under {root}")


def beir(repo):
    root = snap(repo)
    corpus = jl(find(root, "corpus.jsonl", "corpus.jsonl.gz"))
    queries = jl(find(root, "queries.jsonl", "queries.jsonl.gz"))
    qrels = {}
    with open(find(root, "test.tsv")) as f:
        for i, line in enumerate(f):
            p = line.rstrip("\n").split("\t")
            if i == 0 and not p[-1].lstrip("-").isdigit():
                continue
            qrels.setdefault(p[0], {})[p[1]] = int(p[2])
    qs = [q for q in queries if q["_id"] in qrels]
    return corpus, qs, qrels


def sts():
    root = snap("mteb/stsbenchmark-sts")
    rows = jl(find(root, "test.jsonl.gz", "test.jsonl"))
    return [r["sentence1"] for r in rows], [r["sentence2"] for r in rows], [float(r["score"]) for r in rows]


def prep(a):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model)
    os.makedirs(a.work, exist_ok=True)
    meta = {}

    def write(name, texts):
        ids = tok(texts, truncation=True, max_length=512 if a.smoke and name.endswith("_d") else a.max_len)["input_ids"]
        with open(f"{a.work}/{name}.txt", "w") as f:
            for x in ids:
                f.write(" ".join(map(str, x)) + "\n")
        n = sum(map(len, ids))
        print(f"{name}: {len(ids)} texts, {n} tokens (mean {n / len(ids):.0f}, max {max(map(len, ids))})", flush=True)

    rng = np.random.default_rng(0)
    for key, repo in (("scifact", "mteb/scifact"),) + (() if a.smoke else (("nfc", "mteb/nfcorpus"),)):
        corpus, qs, qrels = beir(repo)
        if a.smoke:  # 100 queries; their relevant documents + 600 random distractors (scores are relative only)
            qs = qs[:100]
            need = {d for q in qs for d in qrels[q["_id"]]}
            rest = [i for i, d in enumerate(corpus) if d["_id"] not in need]
            keep = set(rng.choice(rest, size=min(600, len(rest)), replace=False).tolist())
            corpus = [d for i, d in enumerate(corpus) if d["_id"] in need or i in keep]
        write(f"{key}_q", [f"Instruct: {TASKS[key]}\nQuery:{q['text']}" for q in qs])
        write(f"{key}_d", [((d.get("title") or "") + " " + d["text"]).strip() for d in corpus])
        meta[key] = {"q": [q["_id"] for q in qs], "d": [d["_id"] for d in corpus], "qrels": qrels}
    s1, s2, sc = sts()
    if a.smoke:
        s1, s2, sc = s1[:400], s2[:400], sc[:400]
    pre = f"Instruct: {TASKS['sts']}\nQuery:"
    write("sts_a", [pre + s for s in s1])
    write("sts_b", [pre + s for s in s2])
    meta["sts"] = sc
    json.dump(meta, open(f"{a.work}/meta.json", "w"))


def read_ids(path):
    return [list(map(int, l.split())) for l in open(path) if l.strip()]


def ref(a):
    import torch
    import torch.nn.functional as F
    from transformers import AutoModel
    model = AutoModel.from_pretrained(a.model, torch_dtype=torch.bfloat16, attn_implementation="sdpa").cuda().eval()
    for name in [n for n in SETS if os.path.exists(f"{a.work}/{n}.txt")]:
        seqs = read_ids(f"{a.work}/{name}.txt")
        order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
        out = np.zeros((len(seqs), model.config.hidden_size), np.float32)
        i = 0
        while i < len(order):
            L = len(seqs[order[i]])
            bs = max(1, min(64, a.batch_tokens // max(L, 1)))
            idx = order[i:i + bs]
            ml = max(len(seqs[j]) for j in idx)
            ids = torch.zeros((len(idx), ml), dtype=torch.long)
            mask = torch.zeros((len(idx), ml), dtype=torch.long)
            for r, j in enumerate(idx):  # left padding: the last position is every sequence's last token
                ids[r, ml - len(seqs[j]):] = torch.tensor(seqs[j])
                mask[r, ml - len(seqs[j]):] = 1
            with torch.inference_mode():
                h = model(input_ids=ids.cuda(), attention_mask=mask.cuda()).last_hidden_state[:, -1]
                e = F.normalize(h.float(), p=2, dim=-1).cpu().numpy()
            out[idx] = e
            i += bs
        out.tofile(f"{a.work}/{a.tag}_{name}.f32")
        print(f"ref {name}: {len(seqs)}", flush=True)


def load(work, tag, name, dim):
    p = f"{work}/{tag}_{name}.f32"
    if not os.path.exists(p):
        return None
    n = sum(1 for l in open(f"{work}/{name}.txt") if l.strip())
    e = np.fromfile(p, np.float32).reshape(n, -1)
    if dim and dim < e.shape[1]:  # Matryoshka: first dim dims, renormalised
        e = e[:, :dim] / np.linalg.norm(e[:, :dim], axis=1, keepdims=True)
    return e


def ndcg10(q, d, qids, dids, qrels):
    s = q @ d.T
    tot = 0.0
    for i, qid in enumerate(qids):
        top = np.argsort(-s[i])[:10]
        rel = qrels.get(qid, {})
        dcg = sum(rel.get(dids[j], 0) / math.log2(r + 2) for r, j in enumerate(top))
        ideal = sorted(rel.values(), reverse=True)[:10]
        idcg = sum(g / math.log2(r + 2) for r, g in enumerate(ideal))
        tot += dcg / idcg if idcg > 0 else 0.0
    return 100 * tot / len(qids)


def spearman(x, y):
    rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y))
    return 100 * np.corrcoef(rx, ry)[0, 1]


def score(a):
    meta = json.load(open(f"{a.work}/meta.json"))
    dims = [int(x) for x in a.dims.split(",")] if a.dims else [0]
    print(f"{'tag':10s} {'dim':>5s} {'SciFact':>8s} {'NFCorpus':>9s} {'STS-B':>7s} {'cos vs ref mean / min':>24s}")
    for tag in a.tags.split(","):
        for dim in dims:
            sets = [n for n in SETS if os.path.exists(f"{a.work}/{n}.txt")]
            e = {n: load(a.work, tag, n, dim) for n in sets}
            if any(v is None for v in e.values()):
                print(f"{tag:10s} missing files")
                continue
            sf = ndcg10(e["scifact_q"], e["scifact_d"], meta["scifact"]["q"], meta["scifact"]["d"], meta["scifact"]["qrels"])
            nf = ndcg10(e["nfc_q"], e["nfc_d"], meta["nfc"]["q"], meta["nfc"]["d"], meta["nfc"]["qrels"]) if "nfc" in meta else float("nan")
            st = spearman(np.sum(e["sts_a"] * e["sts_b"], 1), np.array(meta["sts"]))
            fid = ""
            if tag != "ref":
                r = {n: load(a.work, "ref", n, dim) for n in sets}
                if all(v is not None for v in r.values()):
                    c = np.concatenate([np.sum(e[n] * r[n], 1) for n in sets])
                    fid = f"{c.mean():.5f} / {c.min():.4f}"
            print(f"{tag:10s} {dim or e['sts_a'].shape[1]:5d} {sf:8.2f} {nf:9.2f} {st:7.2f} {fid:>24s}", flush=True)


ap = argparse.ArgumentParser()
ap.add_argument("cmd", choices=["prep", "ref", "score"])
ap.add_argument("--model")
ap.add_argument("--work", required=True)
ap.add_argument("--tag", default="ref")
ap.add_argument("--tags", default="ref")
ap.add_argument("--dims", default="")
ap.add_argument("--max-len", type=int, default=8192)
ap.add_argument("--smoke", action="store_true", help="prep: the small set (SciFact 100 queries, ~700 docs <= 512 tokens, 400 STS pairs; no NFCorpus)")
ap.add_argument("--batch-tokens", type=int, default=32768)
a = ap.parse_args()
{"prep": prep, "ref": ref, "score": score}[a.cmd](a)

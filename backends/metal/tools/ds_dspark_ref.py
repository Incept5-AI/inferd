#!/usr/bin/env python3
"""ds_dspark_ref.py: replay a DS_DSPARK_DUMP file through oMLX's DSpark (the reference) and compare drafts.

22 Nov 2026 (p20-ds). Our DSpark accepted ~1.6 tokens a round on served prose where TensorFold, with the same mtp
weights, reports more. This tool answers whether our drafter computes what the checkpoint's DSpark computes.

It loads only the embedding, the head and the mtp.0-2 stages of the checkpoint through oMLX's own loader (a pipeline
stage that holds none of the target layers), so it needs ~10 GB, not the whole model. For every ingest record it
appends the same target taps to oMLX's DSpark context, and for every draft record it runs oMLX's proposal_forward at
the same anchor and position. The true continuation is rebuilt from the dump (the anchor of every round is the
target's own token at that position), so both drafters' block acceptance can be scored against it.

Run (it loads weights: one model-loading process per machine):
  ~/.venvs/omlx082/bin/python -I ds_dspark_ref.py MODEL_DIR DUMP [--rows N] [--out OUT.json]
"""
import argparse
import json
import struct
import sys

import numpy as np


def bf16_to_f32(u16):
    return (u16.astype(np.uint32) << 16).view(np.float32)


def read_records(path):
    with open(path, "rb") as f:
        while True:
            b = f.read(4)
            if len(b) < 4:
                return
            tag = struct.unpack("<i", b)[0]
            if tag == ord("I"):
                p0, n, H = struct.unpack("<3i", f.read(12))
                taps = np.frombuffer(f.read(2 * n * 3 * H), np.uint16).reshape(n, 3 * H)
                yield ("I", p0, n, taps)
            elif tag == ord("D"):
                anchor, P, W, V, H = struct.unpack("<5i", f.read(20))
                drafts = np.frombuffer(f.read(4 * W), np.int32).copy()
                cand = np.frombuffer(f.read(4 * W * 64), np.int32).reshape(W, 64)
                cv = np.frombuffer(f.read(4 * W * 64), np.float32).reshape(W, 64)
                xn = np.frombuffer(f.read(2 * W * H), np.uint16).reshape(W, H)
                yield ("D", anchor, P, W, V, drafts, cand, cv, xn)
            else:
                raise ValueError(f"bad record tag {tag}")


def prefix(drafts, truth):
    a = 0
    for d, t in zip(drafts, truth):
        if t is None or d != t:
            break
        a += 1
    return a


def cos(a, b):
    a = a.astype(np.float64).ravel()
    b = b.astype(np.float64).ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("dump")
    ap.add_argument("--rows", type=int, default=0, help="stop after this many draft records (0: all)")
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    recs = list(read_records(a.dump))
    # truth: the anchor of each draft record is the target's token at its position
    truth = {}  # per sequence run: position -> token (a run restarts when the position goes back)
    ds = [r for r in recs if r[0] == "D"]
    run, runs = 0, []
    for j, r in enumerate(ds):
        if j and r[2] <= ds[j - 1][2]:
            run += 1
        runs.append(run)
        truth[(run, r[2])] = r[1]
        if j + 1 < len(ds) and ds[j + 1][2] > r[2]:  # the next round's anchor follows this round's accepted drafts
            for i in range(ds[j + 1][2] - r[2] - 1):
                truth[(run, r[2] + 1 + i)] = int(r[5][i])

    import mlx.core as mx
    from omlx.patches.deepseek_v41 import apply_patch

    apply_patch()
    from omlx.patches.deepseek_v41 import loading
    from omlx.patches.deepseek_v41.dspark import proposal_forward

    def no_layers(lm):  # a pipeline stage that holds no target layer (only embed, head, norm, mtp are read)
        lm.layers = [None] * len(lm.layers)
        lm.start_idx = lm.end_idx = 0

    model, _ = loading.load(a.model, stage=no_layers, mtp_head=True)
    lm = model.language_model
    final = lm.mtp[-1]
    mh = np.array(final.markov_head.head.weight.astype(mx.float32))  # [V, R]
    me = np.array(final.markov_head.embed.weight.astype(mx.float32))  # [V, R]

    cache = None
    stats = {"rounds": 0, "ours_acc": [], "ref_acc": [], "ref64_acc": [], "same_drafts": 0, "row_top1_same": [0] * 8,
             "row_cos_xn": [[] for _ in range(8)], "row_cos_cand": [[] for _ in range(8)], "first_diff_row": []}
    rows_out = []
    dj = -1
    for r in recs:
        if r[0] == "I":
            _, p0, n, taps = r
            if cache is None or cache[0].offset != p0:
                cache = lm.make_dspark_cache()
            x = mx.array(bf16_to_f32(taps)).astype(mx.bfloat16)[None]
            lm.dspark_append_context(x, cache, start_offset=p0)
            continue
        _, anchor, P, W, V, drafts, cand, cv, xn = r
        dj += 1
        if cache is None or cache[0].offset != P:
            print(f"skip draft at P={P}: reference context at {None if cache is None else cache[0].offset}", file=sys.stderr)
            continue
        logits, h = proposal_forward(lm, mx.array([[anchor]], mx.int32), cache, W)
        xr = final.norm(h)
        mx.eval(logits, xr)
        lg = np.array(logits[0].astype(mx.float32))[:, :V]  # our head scores the first V ids (DS_DSPARK_VOCAB)
        xr = np.array(xr[0].astype(mx.float32))
        # reference drafts: oMLX's rule (Markov bias over the whole vocabulary) and TF's (over the top 64)
        ref, ref64, prev, prev64 = [], [], anchor, anchor
        for i in range(W):
            z = lg[i] + mh[:V] @ me[prev]
            ref.append(int(np.argmax(z)))
            prev = ref[-1]
            top = np.argsort(-lg[i], kind="stable")[:64]
            z64 = lg[i][top] + mh[top] @ me[prev64]
            best = top[np.lexsort((top, -z64))[0]]
            ref64.append(int(best))
            prev64 = ref64[-1]
        tr = [truth.get((runs[dj], P + 1 + i)) for i in range(W)]
        oa, ra, r64 = prefix(drafts, tr), prefix(ref, tr), prefix(ref64, tr)
        stats["rounds"] += 1
        stats["ours_acc"].append(oa)
        stats["ref_acc"].append(ra)
        stats["ref64_acc"].append(r64)
        stats["same_drafts"] += int(list(drafts) == ref64)
        stats["same_full"] = stats.get("same_full", 0) + int(list(drafts) == ref)
        fd = next((i for i in range(W) if drafts[i] != ref64[i]), W)
        stats["first_diff_row"].append(fd)
        for i in range(W):
            ours_top = int(cand[i][np.argmax(cv[i])])
            stats["row_top1_same"][i] += int(ours_top == int(np.argmax(lg[i])))
            stats["row_cos_xn"][i].append(cos(bf16_to_f32(xn[i]), xr[i]))
            ok = cand[i] >= 0
            stats["row_cos_cand"][i].append(cos(cv[i][ok], lg[i][cand[i][ok]]))
        rows_out.append({"P": P, "anchor": anchor, "ours": [int(d) for d in drafts], "ref": ref, "ref64": ref64,
                         "truth": tr, "ours_acc": oa, "ref_acc": ra})
        if a.rows and stats["rounds"] >= a.rows:
            break

    n = max(stats["rounds"], 1)
    W = 5
    def hist(v):
        return [sum(1 for x in v if x == k) for k in range(W + 1)]
    summary = {
        "rounds": stats["rounds"],
        "ours: drafts accepted of 5 (mean, histogram 0..5)": [float(np.mean(stats["ours_acc"])), hist(stats["ours_acc"])],
        "ref top-64 Markov (TF rule)": [float(np.mean(stats["ref64_acc"])), hist(stats["ref64_acc"])],
        "ref full-vocab Markov (oMLX rule)": [float(np.mean(stats["ref_acc"])), hist(stats["ref_acc"])],
        "rounds with identical 5 drafts (ours vs ref top-64)": stats["same_drafts"],
        "rounds with identical 5 drafts (ours vs ref full vocabulary)": stats.get("same_full", 0),
        "first differing row histogram": hist(stats["first_diff_row"]),
        "per row: raw top-1 equal": [stats["row_top1_same"][i] / n for i in range(W)],
        "per row: head-input cos (median, min)": [[float(np.median(c)), float(np.min(c))] for c in stats["row_cos_xn"][:W]],
        "per row: candidate-logit cos (median, min)": [[float(np.median(c)), float(np.min(c))] for c in stats["row_cos_cand"][:W]],
    }
    print(json.dumps(summary, indent=1))
    if a.out:
        json.dump({"summary": summary, "rounds": rows_out}, open(a.out, "w"))


if __name__ == "__main__":
    main()

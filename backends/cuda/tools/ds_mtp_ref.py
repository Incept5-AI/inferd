#!/usr/bin/env python3
"""DSpark drafter reference: recompute the engine's draft passes from the same inputs.

Reads the records ds_mtp_check writes with DS_MTP_DUMP=<file> (one per draft pass of one sequence, rank 0):
  int32 'D', anchor, P, W, D, Vl, nctx; int32 ctx positions [nctx]; bf16 taps [nctx][3][D] (the mean of the 4 streams
  entering target layers 37 / 38 / 39 at those positions, as the engine ingested them); f32 streams after each stage
  [3][W][4][D]; bf16 head input [W][D]; f32 logits [W][Vl] (rank 0's vocabulary half); int32 drafts [W].
and recomputes, in torch with every EXL3 weight dequantized (tools/ds_ref.py: exllamav3's reconstruct or its torch port),
bf16 activations rounded where ds_ref.py rounds them:
  ingest   main_x = rms(main_proj(taps), main_norm); key_s = rope(rms(wkv_s(main_x), kv_norm_s), pos) (theta 10k)
  block    [anchor, noise x (W-1)] at P .. P+W-1 in all 4 streams; 3 stages: mHC, window attention over the context keys
           and all W block keys (no causal mask in the block), sink; MoE 128 experts top-3 + shared expert
  head     rms(collapse(h, last FFN pre), mtp.2.norm) @ head; drafts: argmax(logit + markov.head . markov.embed[prev])
Reports per stage the stream cosine, the head input and logits (rank 0's half) cosine / max diff / top-1, and the drafts
(reference vs engine, and the reference's drafts from the engine's own head input, which isolates the Markov pick).

  docker run --rm --gpus all --ipc=host -v ~/.cache/huggingface:/hf:ro -v $PWD:/w \\
    --entrypoint python3 vllm/vllm-openai:v0.32.0 /w/tools/ds_mtp_ref.py --dump /w/tmp/mtp_dump.bin --records 4
"""
import argparse
import glob
import json
import os
import struct
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ds_ref as R  # noqa: E402
from ds_ref import BF, DEV, F32  # noqa: E402


def bf16_from_bits(a):
    return torch.from_numpy(np.ascontiguousarray(a).view(np.int16).copy()).view(torch.bfloat16)


def read_records(path, n):
    recs = []
    with open(path, "rb") as f:
        while len(recs) < n:
            hd = f.read(28)
            if len(hd) < 28:
                break
            tag, anchor, P, W, D, Vl, nc = struct.unpack("<7i", hd)
            assert tag == ord("D"), tag
            cpos = np.frombuffer(f.read(4 * nc), np.int32)
            taps = np.frombuffer(f.read(2 * nc * 3 * D), np.uint16).reshape(nc, 3 * D)
            streams = np.frombuffer(f.read(4 * 3 * W * 4 * D), np.float32).reshape(3, W, 4, D)
            xn = np.frombuffer(f.read(2 * W * D), np.uint16).reshape(W, D)
            lg = np.frombuffer(f.read(4 * W * Vl), np.float32).reshape(W, Vl)
            dr = np.frombuffer(f.read(4 * W), np.int32)
            recs.append(dict(anchor=anchor, P=P, W=W, Vl=Vl, cpos=cpos, taps=taps, streams=streams, xn=xn, lg=lg,
                             drafts=dr))
    return recs


def cos(a, b):
    a, b = a.float().flatten(), b.float().flatten()
    return (a @ b / (a.norm() * b.norm() + 1e-30)).item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None)
    ap.add_argument("--dump", required=True)
    ap.add_argument("--records", type=int, default=4)
    a = ap.parse_args()
    model = a.model or glob.glob("/hf/hub/models--Mia-AiLab--DeepSeek-V4.1-Flash-1017-EXL3-EAQ-v1-2.9-bpw/snapshots/*")[0]
    cfg = json.load(open(f"{model}/config.json"))["text_config"]
    ck = R.Ck(model)
    eps, hc_eps, iters, limit = cfg["rms_norm_eps"], cfg["hc_eps"], cfg["hc_sinkhorn_iters"], cfg["swiglu_limit"]
    H, HD, G = cfg["num_attention_heads"], cfg["head_dim"], cfg["o_groups"]
    K = cfg["dspark_num_experts_per_tok"]
    noise = cfg["dspark_noise_token_id"]
    rscale = cfg["routed_scaling_factor"]
    inv_main = R.inv_freq(cfg, False)
    recs = read_records(a.dump, a.records)
    print(f"{len(recs)} records from {a.dump}")
    stages = [R.Layer(ck, cfg, s, prefix="mtp") for s in range(3)]
    Wmain = R.exl3_weight(ck, "mtp.0.main_proj")
    main_norm = ck.get("mtp.0.main_norm.weight").to(DEV)
    norm2 = ck.get("mtp.2.norm.weight").to(DEV)
    Whead = R.exl3_weight(ck, "head")
    mhead = ck.get("mtp.2.markov_head.head.weight").to(DEV).to(F32)
    membed = ck.get("mtp.2.markov_head.embed.weight").to(DEV).to(F32)
    emb = ck.get("embed.weight")
    expert_cache = {}

    def expert(si, e):
        if (si, e) not in expert_cache:
            expert_cache[(si, e)] = stages[si].expert(e)
        return expert_cache[(si, e)]

    def markov(lg, anchor):
        prev, out = anchor, []
        for i in range(lg.shape[0]):
            d = int(torch.argmax(lg[i] + mhead @ membed[prev]).item())  # first max: ties to the lower id
            out.append(d)
            prev = d
        return out

    tot = dict(match=0, n=0, match_x=0)
    for ri, r in enumerate(recs):
        W, P, Vl = r["W"], r["P"], r["Vl"]
        nc = len(r["cpos"])
        if nc and list(r["cpos"]) != list(range(P - nc, P)):
            print(f"record {ri}: context positions are not P-{nc} .. P-1: {r['cpos'][:4]}..")
        taps = bf16_from_bits(r["taps"]).to(DEV)
        main_x = R.rms(R.lin(taps, Wmain), main_norm, eps)
        cs_ctx = R.cos_sin(inv_main, r["cpos"])
        pos_b = np.arange(P, P + W)
        cs_b = R.cos_sin(inv_main, pos_b)
        toks = [r["anchor"]] + [noise] * (W - 1)
        h = emb[torch.tensor(toks)].to(DEV).to(BF)[:, None, :].expand(W, 4, -1).contiguous()
        pre_mix = torch.zeros(W, 4, device=DEV)
        pre_mix[:, 0] = 1
        line = [f"record {ri}: anchor {r['anchor']} at {P}, {nc} context keys;"]
        for si, L in enumerate(stages):
            ctx_k = R.rope(R.rms(R.lin(main_x, L.wkv), L.kv_norm, eps), cs_ctx) if nc else None
            res = h
            a_pre, a_post, a_comb = R.hc_mix(h, *L.hc["attn"], iters, hc_eps, eps)
            x = R.rms(R.hc_pre(h, pre_mix), L.attn_norm, eps)
            qr = R.rms(R.lin(x, L.wq_a), L.q_norm, eps)
            q = R.rope(R.lin(qr, L.wq_b).view(W, H, HD), cs_b)
            kvb = R.rope(R.rms(R.lin(x, L.wkv), L.kv_norm, eps), cs_b)
            keys = (torch.cat([ctx_k, kvb], 0) if nc else kvb).to(F32)
            sc = torch.einsum("thd,kd->thk", q.to(F32) * HD ** -0.5, keys)
            allsc = torch.cat([sc, L.sink[None, :, None].expand(W, H, 1)], -1)
            p = torch.softmax(allsc, -1)
            o = torch.einsum("thk,kd->thd", p[..., :-1], keys).to(BF)
            o = R.rope(o, cs_b, inverse=True)
            og = o.view(W, G, (H // G) * HD)
            oa = torch.cat([R.lin(og[:, gi], L.wo_a[gi]) for gi in range(G)], -1)
            att = R.lin(oa, L.wo_b)
            h = R.hc_expand(att, res, a_post, a_comb)
            res = h
            f_pre, f_post, f_comb = R.hc_mix(h, *L.hc["ffn"], iters, hc_eps, eps)
            x = R.rms(R.hc_pre(h, a_pre), L.ffn_norm, eps)
            s = torch.sqrt(torch.nn.functional.softplus(x.to(F32) @ L.gate_w.T))
            inds = torch.topk(s + L.gate_b, K, dim=-1).indices
            wts = torch.gather(s, 1, inds)
            wts = wts / (wts.sum(-1, keepdim=True) + 1e-20) * rscale
            y = torch.zeros(W, x.shape[-1], dtype=F32, device=DEV)
            for e in torch.unique(inds).tolist():
                rows, slot = (inds == e).nonzero(as_tuple=True)
                w1, w3, w2 = expert(si, e)
                xe = x[rows]
                act = (R.swiglu(R.lin(xe, w1), R.lin(xe, w3), limit) * wts[rows, slot][:, None]).to(BF)
                y.index_add_(0, rows, R.lin(act, w2).to(F32))
            w1, w3, w2 = L.shared
            y = (y + R.lin(R.swiglu(R.lin(x, w1), R.lin(x, w3), limit).to(BF), w2).to(F32)).to(BF)
            h = R.hc_expand(y, res, f_post, f_comb)
            pre_mix = f_pre
            eng = torch.from_numpy(r["streams"][si]).to(DEV)
            line.append(f"stage {si} cos {cos(h, eng):.6f}")
        xh = R.rms(R.hc_pre(h, pre_mix), norm2, eps)
        xe = bf16_from_bits(r["xn"]).to(DEV)
        lg = xh.to(F32) @ Whead
        lge = torch.from_numpy(r["lg"]).to(DEV)
        lgr = lg[:, :Vl]
        line.append(f"head-in cos {cos(xh, xe):.6f}; logits[:{Vl}] cos {cos(lgr, lge):.6f} max|d| "
                    f"{(lgr - lge).abs().max().item():.4f}, top-1 {(lgr.argmax(-1) == lge.argmax(-1)).sum().item()}/{W}")
        ref_d = markov(lg, r["anchor"])
        ref_dx = markov(xe.to(F32) @ Whead, r["anchor"])
        eng_d = list(map(int, r["drafts"]))
        m = sum(int(a == b) for a, b in zip(ref_d, eng_d))
        mx = sum(int(a == b) for a, b in zip(ref_dx, eng_d))
        tot["match"] += m
        tot["match_x"] += mx
        tot["n"] += W
        line.append(f"drafts engine {eng_d} ref {ref_d} ({m}/{W}); ref from the engine's head input {ref_dx} ({mx}/{W})")
        print(" ".join(line), flush=True)
    print(f"drafts equal: {tot['match']}/{tot['n']} (from the engine's head input: {tot['match_x']}/{tot['n']})")


if __name__ == "__main__":
    main()

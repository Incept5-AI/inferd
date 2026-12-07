#!/usr/bin/env python3
"""Reference MTP drafts for Qwen3.8-Flash-Next (draft-agreement study, 2026-11-28). Runs in the vLLM image.

A bf16 PyTorch implementation of the checkpoint's MTP head, built from the stock transformers qwen4_exp modules
(Qwen4ExpTextGatedResidual hyper-connections, Qwen4ExpTextAttention weights + its QSA indexer rule, the sparse MoE block)
and wired like vLLM's Qwen4ExpMultiTokenPredictor (ref/vllm_qwen4_exp/mtp.py):
  in   = fc_hidden(pre_fc_norm_hidden(h_multi)) per stream + fc_embedding(pre_fc_norm_embedding(embed(token))) on every
         stream (vLLM: a pending block output with no injection is combined with unit weight into each stream)
  out  = decoder layer (attention with QSA selection, MoE) -> multi stream; logits = lm_head(hyper_connection_mixer(out))
  step j > 1 takes step j-1's multi-stream output as h_multi. Weights: MTP dense / shared expert / fc / norms as stored
  (bf16), MTP experts NVFP4 (W4A16 in the checkpoint) dequantized to bf16, lm_head bf16. No activation quantization.

Contexts: the text (prompt + an engine reply) and, for every draft cycle of an engine `fn_check spec` run (SPEC_DEBUG
lines, fixed depth), the chain is replayed from the same start with the TRUE next tokens as inputs (what the drafter
sees whenever its earlier drafts were accepted). KV / indexer keys for positions before the chain come from depth-1 rows
(target hidden at q, token q+1), as the engine's appends write them; chain rows occupy the following positions.

Per hidden source (--hid name=file; engine FN_HDUMP files hold all sequences concatenated, fnref --hout files one per
sequence: give name=prefix_%d.bin) it reports per depth: conditional acceptance of the reference drafts vs the text, the
same for the engine's drafts, and draft-vs-draft agreement where both chains had identical inputs; plus the reference
acceptance with the draft argmax restricted to ids < 98304 and to a --vmap list.
usage: mtpref.py --seqs seq.txt --lens seq.len --err engine.err --hid exact=h_exact.bin [--hid ...] [--depth 15]
"""
import argparse, json, math, os, sys, time
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fnref  # Store, deq_mx, load_experts, snap_dir

ap = argparse.ArgumentParser()
ap.add_argument("--seqs", required=True)
ap.add_argument("--lens", required=True, help="per sequence: prompt_len reply_len")
ap.add_argument("--err", required=True, help="fn_check spec stderr with SPEC_DEBUG lines (SPEC_EACH order)")
ap.add_argument("--hid", action="append", required=True, help="name=file (concatenated) or name=prefix_%%d.bin")
ap.add_argument("--depth", type=int, default=15)
ap.add_argument("--vmap", action="append", default=[], help="draft vocabulary id list(s); the first is reported as refmap")
ap.add_argument("--out", required=True, help="json results")
ap.add_argument("--maxcyc", type=int, default=0)
a = ap.parse_args()
torch.set_grad_enabled(False)
from transformers.models.qwen4_exp import modeling_qwen4_exp as M
from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpTextConfig

d = fnref.snap_dir()
st = fnref.Store(d)
tc = json.load(open(os.path.join(d, "config.json")))["text_config"]
cfg = Qwen4ExpTextConfig(**tc)
cfg._attn_implementation = "eager"
H, HC = cfg.hidden_size, cfg.hc_count
HCW = H * HC
dev = "cuda"
P = "model.language_model."
Q = "mtp."


def lin(name):
    m = nn.Linear(1, 1, bias=False)
    m.weight = nn.Parameter(fnref.deq_mx(st, name), requires_grad=False)
    return m


def norm(name, dim, group=None):
    n = M.Qwen4ExpTextRMSNorm(dim, group_size=group, eps=cfg.rms_norm_eps).to(dev)
    n.weight = nn.Parameter(st.get(name + ".weight").to(torch.bfloat16), requires_grad=False)
    return n


def hc_mod(pre, combine):
    with torch.device("meta"):
        m = M.Qwen4ExpTextGatedResidual(cfg, use_combine=combine)
    sd = {k: st.get(pre + k) for k, _ in m.named_parameters()}
    m.load_state_dict(sd, assign=True)
    return m


embed = st.get(P + "embed_tokens.weight")
lm_head = st.get("lm_head.weight")
fc_emb, fc_hid = lin(Q + "fc_embedding"), lin(Q + "fc_hidden")
pre_e, pre_h = norm(Q + "pre_fc_norm_embedding", H), norm(Q + "pre_fc_norm_hidden", HCW)
L0 = Q + "layers.0."
ahc, mhc, mixer = hc_mod(L0 + "attn_hyper_connection.", True), hc_mod(L0 + "mlp_hyper_connection.", True), hc_mod(Q + "hyper_connection_mixer.", False)
att_idx = next(i for i, t in enumerate(cfg.layer_types) if t != "linear_attention")
with torch.device("meta"):
    att = M.Qwen4ExpTextAttention(cfg, att_idx)
    moe = M.Qwen4ExpTextSparseMoeBlock(cfg)
att.load_state_dict({k: (fnref.deq_mx(st, L0 + "self_attn." + k[:-7]) if k.endswith("proj.weight") else st.get(L0 + "self_attn." + k))
                     for k, _ in att.named_parameters()}, assign=True)
sd = {}
for k, _ in moe.named_parameters():
    if k.startswith("experts."):
        continue
    sd[k] = fnref.deq_mx(st, L0 + "mlp." + k[:-7]) if k.endswith("proj.weight") or k == "gate.weight" else st.get(L0 + "mlp." + k)
E_, I_ = cfg.num_experts, cfg.moe_intermediate_size  # MTP experts are W4A16 NVFP4: no input scales, plain e4m3 block scales
gu = torch.empty(E_, 2 * I_, H, dtype=torch.bfloat16, device=dev)
dn = torch.empty(E_, H, I_, dtype=torch.bfloat16, device=dev)
for e in range(E_):
    ep = f"{L0}mlp.experts.{e}."
    gu[e, :I_] = fnref.deq_expert(st, ep + "gate_proj", I_, H).to(torch.bfloat16)
    gu[e, I_:] = fnref.deq_expert(st, ep + "up_proj", I_, H).to(torch.bfloat16)
    dn[e] = fnref.deq_expert(st, ep + "down_proj", H, I_).to(torch.bfloat16)
sd["experts.gate_up_proj"], sd["experts.down_proj"] = gu, dn
moe.load_state_dict(sd, assign=True)
for m in (att, moe):
    m.to(torch.bfloat16)
rot = M.Qwen4ExpTextRotaryEmbedding(cfg).to(dev)
ix = att.indexer
NIH, NKV, DI = ix.index_n_heads, ix.index_kv_heads, ix.index_head_dim
TOPB, RATIO = ix.block_topk, ix.compress_ratio
HD, NH, NKVH = att.head_dim, cfg.num_attention_heads, cfg.num_key_value_heads
print(f"MTP reference loaded from {d}: attention layer type of index {att_idx}, indexer {NIH}x{DI} top {TOPB} blocks of {RATIO}", flush=True)


def cos_sin(pos):  # pos: 1-D long tensor -> cos, sin [n, rot]
    p = pos.view(1, 1, -1).expand(3, 1, -1)
    c, s = rot(embed[:1], p)
    return c[0], s[0]


def mtp_in(hmulti, toks):
    e = fc_emb(pre_e(embed[toks]))  # [R, H]
    h = fc_hid(pre_h(hmulti).view(-1, HC, H))  # [R, HC, H]
    return (h + e[:, None, :]).flatten(-2)


def kv_rows(X, pos):
    """attention-side tensors of rows X [R, HCW] at positions pos: mixed input, injection weights, roped K, V, raw indexer
    keys, roped indexer queries, roped attention queries + gate"""
    mixed, hyper, injw = ahc(X)
    R = X.shape[0]
    c, s = cos_sin(pos)
    q, gate = torch.chunk(att.q_proj(mixed).view(R, -1, HD * 2), 2, dim=-1)
    gate = gate.reshape(R, -1)
    q = att.q_norm(q)  # [R, NH, HD]
    k = att.k_norm(att.k_proj(mixed).view(R, -1, HD))
    v = att.v_proj(mixed).view(R, -1, HD)
    q, k = M.apply_rotary_pos_emb(q, k, c, s, unsqueeze_dim=1)
    qk = ix.index_qk_proj(mixed)
    iq, rk = torch.split(qk, [NIH * DI, NKV * DI], dim=-1)
    iq = M.apply_rotary_pos_emb(ix.q_layernorm(iq.view(R, NIH, DI)), cos=c, sin=s, unsqueeze_dim=1)
    return dict(mixed=mixed, hyper=hyper, injw=injw, q=q, gate=gate, k=k, v=v, rk=rk.view(R, DI), iq=iq)


def blocks_from(rk, starts_pos):  # rk [nb*4, DI] raw keys of complete blocks in order -> roped normalized block keys
    pooled = rk.view(-1, RATIO, DI).float().mean(1).to(rk.dtype)
    pooled = ix.k_layernorm(pooled)
    c, s = cos_sin(starts_pos)
    return M.apply_rotary_pos_emb(pooled.unsqueeze(1), cos=c, sin=s, unsqueeze_dim=1).squeeze(1)


def attend(qrow, iq, keysK, keysV, blk, tail_idx_fn):
    """one query: qrow [NH, HD]; iq [NIH, DI]; keysK/V [n, NKVH, HD] in position order; blk [nb, DI] block keys of the first
    nb*4 keys; tail = remaining keys. Returns [NH*HD] attention output (pre gate)."""
    n = keysK.shape[0]
    nb = blk.shape[0]
    if nb > TOPB:
        sc = torch.relu(iq.float() @ blk.float().T).sum(0) / math.sqrt(DI)
        sel = sc.topk(TOPB).indices
        tok = (sel[:, None] * RATIO + torch.arange(RATIO, device=dev)[None]).flatten()
        tok = torch.cat([tok, torch.arange(nb * RATIO, n, device=dev)])
    else:
        tok = torch.arange(n, device=dev)
    K, V = keysK[tok], keysV[tok]  # [m, NKVH, HD]
    g = NH // NKVH
    Kr = K.repeat_interleave(g, dim=1).transpose(0, 1)  # [NH, m, HD]
    Vr = V.repeat_interleave(g, dim=1).transpose(0, 1)
    w = torch.matmul(qrow.unsqueeze(1), Kr.transpose(1, 2)) * att.scaling  # [NH, 1, m] bf16
    w = F.softmax(w, dim=-1, dtype=torch.float32).to(qrow.dtype)
    return torch.matmul(w, Vr).reshape(-1)  # [NH*HD]


def finish(t, attn_out):
    """rest of the layer for rows with attention outputs attn_out [R, NH*HD]: gate, o_proj, injection, MLP -> multi out, logits"""
    a_ = att.o_proj(attn_out * torch.sigmoid(t["gate"]))
    X = t["hyper"] + (a_.unsqueeze(-2) * t["injw"].unsqueeze(-1)).flatten(-2)
    mx, hyper2, injw2 = mhc(X)
    o = moe(mx.unsqueeze(0))[0]
    X = hyper2 + (o.unsqueeze(-2) * injw2.unsqueeze(-1)).flatten(-2)
    lg = F.linear(mixer(X), lm_head).float()
    return X, lg


# ---------------------------------------------------------------- inputs
seqs = [list(map(int, l.split())) for l in open(a.seqs) if l.strip()]
lens = [tuple(map(int, l.split())) for l in open(a.lens) if l.strip()]
cycles = []  # per sequence: list of (pos, bonus, drafts)
for line in open(a.err):
    if not line.startswith("cyc "):
        continue
    L, R_ = line.split(" | verify")
    f = L.split()
    c = int(f[1])
    if c == 0:
        cycles.append([])
    cycles[-1].append((int(f[3]), int(f[5]), [int(x) for x in f[7:]]))
assert len(cycles) == len(seqs), (len(cycles), len(seqs))
vmaps = [(os.path.basename(f), torch.tensor([int(x) for x in open(f).read().split()], device=dev)) for f in a.vmap]
vmap = vmaps[0][1] if vmaps else None
cut98 = torch.arange(98304, device=dev)

hids = []
for spec in a.hid:
    name, path = spec.split("=", 1)
    hids.append((name, path))


def load_hidden(path, i, T, off):
    if "%d" in path:
        arr = np.fromfile(path % i, dtype=np.uint16)
        return torch.from_numpy(arr.view(np.int16)).view(torch.bfloat16).view(-1, HCW)[:T].to(dev), off
    n = T * HCW
    arr = np.fromfile(path, dtype=np.uint16, count=n, offset=off * 2)
    return torch.from_numpy(arr.view(np.int16)).view(torch.bfloat16).view(T, HCW).to(dev), off + n


D = a.depth
res = {}
t0 = time.time()
for name, path in hids:
    off = 0
    keys = ["ref", "eng", "fid", "ref98", "refmap"] + [f"map:{n}" for n, _ in vmaps[1:]]
    st_ = {k: np.zeros((D, 2), np.int64) for k in keys}
    acc_ref, acc_eng = [], []
    acc_v = {k: [] for k in keys if k not in ("eng", "fid", "ref")}
    for i, x in enumerate(seqs):
        T = len(x)
        h, off = load_hidden(path, i, T, off)
        xt = torch.tensor(x, device=dev)
        # depth-1 rows for every position q < T-1: hidden of q, token q+1, position q
        pos = torch.arange(T - 1, device=dev)
        Xd1 = torch.empty(T - 1, HCW, dtype=torch.bfloat16, device=dev)
        t1 = {}
        for c0 in range(0, T - 1, 2048):
            sl = slice(c0, min(T - 1, c0 + 2048))
            Xd1[sl] = mtp_in(h[sl], xt[sl.start + 1:sl.stop + 1])
            tt = kv_rows(Xd1[sl], pos[sl])
            for k in ("k", "v", "rk"):
                t1.setdefault(k, []).append(tt[k])
        K1, V1, RK1 = (torch.cat(t1[k]) for k in ("k", "v", "rk"))
        nbmax = (T - 1) // RATIO
        BLK1 = blocks_from(RK1[:nbmax * RATIO], torch.arange(nbmax, device=dev) * RATIO)
        cyc = cycles[i][: a.maxcyc] if a.maxcyc else cycles[i]
        for (s, bonus, edr) in cyc:
            if s + D + 1 > T:
                continue
            assert x[s] == bonus, (i, s, x[s], bonus)
            # chain: step 1 = depth-1 row at s-1; step j row at position s+j-2 with token x[s+j-1]
            cK, cV, cRK = [], [], []
            Xprev = None
            rdr, rlg = [], []
            for j in range(1, D + 1):
                p = s + j - 2
                if j == 1:
                    t = kv_rows(Xd1[s - 1:s], pos[s - 1:s])
                else:
                    Xin = mtp_in(Xprev, xt[s + j - 1:s + j])
                    t = kv_rows(Xin, torch.tensor([p], device=dev))
                    cK.append(t["k"]), cV.append(t["v"]), cRK.append(t["rk"])
                # keys: depth-1 rows 0..s-1, then chain rows s..p
                n1 = s  # depth-1 keys at positions 0..s-1
                KK = torch.cat([K1[:n1]] + cK) if cK else K1[:n1]
                VV = torch.cat([V1[:n1]] + cV) if cV else V1[:n1]
                n = KK.shape[0]
                nb = n // RATIO
                full1 = n1 // RATIO  # blocks entirely inside the depth-1 region
                if nb > full1:
                    rk_all = torch.cat([RK1[full1 * RATIO:n1]] + cRK) if cRK else RK1[full1 * RATIO:n1]
                    extra = blocks_from(rk_all[: (nb - full1) * RATIO], torch.arange(full1, nb, device=dev) * RATIO)
                    blk = torch.cat([BLK1[:full1], extra])
                else:
                    blk = BLK1[:nb]
                ao = attend(t["q"][0], t["iq"][0], KK, VV, blk, None)
                Xprev, lg = finish(t, ao.unsqueeze(0))
                lg = lg[0]
                rdr.append(int(lg.argmax()))
                rlg.append([int(lg[cut98].argmax())] + [int(v_[lg[v_].argmax()]) for _, v_ in vmaps])
            truth = x[s + 1:s + 1 + D]
            # conditional acceptance by depth: reached = all earlier correct
            okr = oke = True
            vk = [k for k in keys if k not in ("eng", "fid", "ref")]  # ref98, refmap, map:...
            okv = {k: True for k in vk}
            for j in range(D):
                cand = {"ref98": rlg[j][0]}
                for mi in range(len(vmaps)):
                    cand["refmap" if mi == 0 else f"map:{vmaps[mi][0]}"] = rlg[j][1 + mi]
                for key, ok, d_ in [("ref", okr, rdr[j])] + [(k, okv[k], cand.get(k, -1)) for k in vk]:
                    if ok:
                        st_[key][j, 1] += 1
                        st_[key][j, 0] += d_ == truth[j]
                if j < len(edr) and oke:
                    st_["eng"][j, 1] += 1
                    st_["eng"][j, 0] += edr[j] == truth[j]
                if j < len(edr) and oke and okr:  # identical inputs so far: draft vs draft
                    st_["fid"][j, 1] += 1
                    st_["fid"][j, 0] += edr[j] == rdr[j]
                okr = okr and rdr[j] == truth[j]
                for k in vk:
                    okv[k] = okv[k] and cand.get(k, -1) == truth[j]
                oke = oke and j < len(edr) and edr[j] == truth[j]
            acc_ref.append(next((j for j in range(D) if rdr[j] != truth[j]), D))
            for k in vk:
                cj = lambda j: rlg[j][0] if k == "ref98" else rlg[j][1 + (0 if k == "refmap" else [n for n, _ in vmaps].index(k[4:]))]
                acc_v[k].append(next((j for j in range(D) if cj(j) != truth[j]), D))
            acc_eng.append(next((j for j in range(min(D, len(edr))) if edr[j] != truth[j]), min(D, len(edr))))
        print(f"{name} seq {i}: {len(cyc)} cycles, {time.time() - t0:.0f}s", flush=True)
        del h, Xd1, K1, V1, RK1, BLK1
        torch.cuda.empty_cache()
    out = {k: [round(float(v[0]) / max(1, v[1]), 4) for v in st_[k]] for k in st_}
    out["n"] = {k: [int(v[1]) for v in st_[k]] for k in st_}
    out["cut"] = {f"k{k}": {"ref": round(sum(min(x_, k) for x_ in acc_ref) / len(acc_ref) + 1, 3),
                           "eng": round(sum(min(x_, k) for x_ in acc_eng) / len(acc_eng) + 1, 3)} for k in (4, 6, 8, 10, 15)}
    out["acc_ref"], out["acc_eng"] = acc_ref, acc_eng
    out["acc_v"] = acc_v  # accepted drafts per cycle (paired: same cycle, same text)
    res[name] = out
    print(name, json.dumps(out), flush=True)
json.dump(res, open(a.out, "w"), indent=1)
print("saved", a.out)

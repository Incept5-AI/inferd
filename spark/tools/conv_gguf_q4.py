#!/usr/bin/env python3
"""conv_gguf_q4.py GGUF OUT [--ref DIR] [--procs N]: a llama.cpp `qwen4exp` GGUF (Unsloth's Qwen4-35B-A3B, split files read as
one) converted once into the layout of Qwen's official FP8 release (Qwen/Qwen4-35B-A3B-FP8), which MODEL=q4 loads unchanged.

  dense linears, norms, routers, hyper-connections, GDN / attention / PLE parameters: dequantised exactly (gguf-py) to BF16
  routed experts: dequantised, then e4m3 with fp32 128x128 block scales (weight = q * weight_scale_inv), per expert
  n-gram table (per_layer_token_embd, 16 heads at ple.head_offsets): e4m3 with one global bf16 scale, 128 shards
  MTP block (blk.<layers>, nextn): to Qwen's mtp.* (eh_proj split back into fc_embedding | fc_hidden), so MODEL=q4 drafts
  with it as with the official FP8 (5 Dec 2026); vision: Unsloth's mmproj when it sits beside the model
  front end: config.json, generation_config.json and tokenizer-compat/ from the GGUF itself (tools/gguf_view.py)

Undoes llama.cpp's conversion (conversion/qwen4exp.py at upstream 7a7142b20, as the Mac loader's formats/gguf_qwen4.h does):
names and merged tensors (attn_qkv_gate, ssm_beta_alpha, hc_*_down_inject, indexer q|k), the V-head grouped -> tiled reorder,
ssm_a = -exp(A_log), squeezed conv1d, and norms stored +1 (HF's are zero-centred; linear_attn.norm is not shifted).
--ref DIR (an official checkpoint): every converted BF16 tensor is compared with the original (relative error, offsets).
Needs numpy, torch, safetensors and gguf-py (the vLLM image + PYTHONPATH with gguf); run with python -I where possible."""
import argparse, json, os, re, shutil, struct, subprocess, sys, time
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
import numpy as np

P = "model.language_model."
SHIFTED_NORMS = ("hc_norm.weight", "q_norm.weight", "k_norm.weight", "q_layernorm.weight", "k_layernorm.weight",
                 "norm_conv.weight", "norm_key.weight", "norm_query.weight")
G = {}  # per-process: name -> (reader tensor)


def shard_paths(first):
    m = re.match(r"^(.*)-(\d{5})-of-(\d{5})\.gguf$", first)
    if not m:
        return [first]
    return [f"{m.group(1)}-{i:05d}-of-{m.group(3)}.gguf" for i in range(1, int(m.group(3)) + 1)]


def open_gguf(first):
    from gguf import GGUFReader
    rd = [GGUFReader(p, "r") for p in shard_paths(first)]
    t = {}
    for r in rd:
        for x in r.tensors:
            t[x.name] = x
    return rd, t


def meta(rd, k):
    f = rd[0].fields[k]
    v = [f.parts[i] for i in f.data]
    return [x.tolist()[0] if len(x) == 1 else x.tolist() for x in v] if len(v) > 1 else v[0].tolist()[0]


def deq(name, r0=None, r1=None):
    from gguf.quants import dequantize
    x = G["t"][name]
    d = x.data if r0 is None else x.data[r0:r1]
    return np.asarray(dequantize(d, x.tensor_type), np.float32)


def bf16(a):
    import torch
    return torch.from_numpy(np.array(a, np.float32, copy=True)).to(torch.bfloat16)


def grouped_of_tiled(n, d, nk, nv):  # index map: tiled position i -> grouped position (llama.cpp wrote grouped as tiled)
    i = np.arange(n)
    r = nv // nk
    unit, off = i // d, i % d
    rr, kk = unit // nk, unit % nk
    return (kk * r + rr) * d + off


def vrows(a, d, nk, nv, start=0):  # rows [start:] are V units of d rows: tiled -> grouped
    y = a.copy()
    idx = grouped_of_tiled(a.shape[0] - start, d, nk, nv) + start
    y[idx] = a[start:]
    return y


def fp8_blocks(w):  # [E, N, K] float32 -> (e4m3 [E, N, K], scale_inv [E, N/128, K/128]): weight = q * scale_inv
    import torch
    x = torch.from_numpy(w)
    E, N, K = x.shape
    b = x.view(E, N // 128, 128, K // 128, 128)
    s = b.abs().amax(dim=(2, 4)).clamp(min=1e-12) / 448.0
    q = (b / s[:, :, None, :, None]).clamp(-448, 448).to(torch.float8_e4m3fn).view(E, N, K)
    return q, s.float()


def init(first):
    G["rd"], G["t"] = open_gguf(first)


def norm_shift():
    """1.0 when the GGUF stores the zero-centred norms folded (1 + w, llama.cpp's qwen4exp conversion), 0.0 when it keeps w.
    Decided from the layers' hc norms (median of their medians: ~0.94 folded, ~-0.06 unfolded), as the Mac loader does
    (Qwen35::detect_norm_fold, 5 Dec 2026); an unclear reading keeps llama.cpp's convention with a warning."""
    meds = [float(np.median(deq(k))) for k in G["t"] if re.match(r"^blk\.\d+\.hc_(attn|ffn)_norm\.weight$", k)]
    if not meds:
        return 1.0
    m = float(np.median(meds))
    if 0.3 <= m <= 0.7:
        print(f"warning: hc norm weights (median {m:.3f} over {len(meds)}) do not say whether the norms are stored 1 + w; "
              "assuming llama.cpp's folded convention", flush=True)
        return 1.0
    print(f"zero-centred norms stored {'folded (1 + w)' if m > 0.5 else 'unfolded (w): not shifted'} "
          f"(hc norm median {m:.3f} over {len(meds)})", flush=True)
    return 1.0 if m > 0.5 else 0.0


def conv_layer(args):
    l, out, geo = args[:3]
    mtp = len(args) > 3 and args[3]  # the MTP block: a full-attention layer written as mtp.layers.0 plus the nextn head
    from safetensors.torch import save_file
    nk, nv, dk, dv, interval, ple_layers, sh = geo
    b, c = f"blk.{l}.", ("mtp.layers.0." if mtp else f"{P}layers.{l}.")
    T = {}
    if mtp:  # llama.cpp: eh_proj = [fc_embedding | fc_hidden] along the input dim; enorm / hnorm = pre_fc_norm_* (+1)
        eh = deq(b + "nextn.eh_proj.weight"); H = eh.shape[1] // 2
        T["mtp.fc_embedding.weight"] = bf16(eh[:, :H])
        T["mtp.fc_hidden.weight"] = bf16(eh[:, H:])
        T["mtp.pre_fc_norm_embedding.weight"] = bf16(deq(b + "nextn.enorm.weight") - sh)
        T["mtp.pre_fc_norm_hidden.weight"] = bf16(deq(b + "nextn.hnorm.weight") - sh)
        T["mtp.hyper_connection_mixer.hc_norm.weight"] = bf16(deq(b + "nextn.hc_head_norm.weight") - sh)
        T["mtp.hyper_connection_mixer.input_mix_weight_down.weight"] = bf16(deq(b + "nextn.hc_head_down.weight"))
        T["mtp.hyper_connection_mixer.input_mix_weight_up.weight"] = bf16(deq(b + "nextn.hc_head_up.weight"))
    for hcn, side in (("attn_hyper_connection.", "attn"), ("mlp_hyper_connection.", "ffn")):
        T[c + hcn + "hc_norm.weight"] = bf16(deq(b + f"hc_{side}_norm.weight") - sh)
        di = deq(b + f"hc_{side}_down_inject.weight")  # [down 256 ; inject 4] x 8192
        T[c + hcn + "input_mix_weight_down.weight"] = bf16(di[:-4])
        T[c + hcn + "block_inject_weight.weight"] = bf16(di[-4:])
        T[c + hcn + "input_mix_weight_up.weight"] = bf16(deq(b + f"hc_{side}_up.weight"))
    if not mtp and (l + 1) % interval:  # Gated DeltaNet
        la = c + "linear_attn."
        qg = deq(b + "attn_qkv_gate.weight")
        nqkv = 2 * nk * dk + nv * dv
        T[la + "in_proj_qkv.weight"] = bf16(vrows(qg[:nqkv], dv, nk, nv, start=2 * nk * dk))
        T[la + "in_proj_z.weight"] = bf16(vrows(qg[nqkv:], dv, nk, nv))
        ba = deq(b + "ssm_beta_alpha.weight")
        T[la + "in_proj_b.weight"] = bf16(vrows(ba[:nv], 1, nk, nv))
        T[la + "in_proj_a.weight"] = bf16(vrows(ba[nv:], 1, nk, nv))
        o = deq(b + "ssm_out.weight")  # [H, V cols]: tiled -> grouped along the columns
        y = o.copy(); y[:, grouped_of_tiled(o.shape[1], dv, nk, nv)] = o
        T[la + "out_proj.weight"] = bf16(y)
        cv = deq(b + "ssm_conv1d.weight")  # [C, k]
        T[la + "conv1d.weight"] = bf16(vrows(cv, dv, nk, nv, start=2 * nk * dk)[:, None, :])
        a = deq(b + "ssm_a"); y = a.copy(); y[grouped_of_tiled(nv, 1, nk, nv)] = np.log(-a)
        T[la + "A_log"] = bf16(y)
        dt = deq(b + "ssm_dt.bias"); y = dt.copy(); y[grouped_of_tiled(nv, 1, nk, nv)] = dt
        T[la + "dt_bias"] = bf16(y)
        T[la + "norm.weight"] = bf16(deq(b + "ssm_norm.weight"))
    else:
        sa = c + "self_attn."
        for hf, gg in (("q_proj", "attn_q"), ("k_proj", "attn_k"), ("v_proj", "attn_v"), ("o_proj", "attn_output")):
            T[sa + hf + ".weight"] = bf16(deq(b + gg + ".weight"))
        T[sa + "q_norm.weight"] = bf16(deq(b + "attn_q_norm.weight") - sh)
        T[sa + "k_norm.weight"] = bf16(deq(b + "attn_k_norm.weight") - sh)
        T[sa + "indexer.index_qk_proj.weight"] = bf16(np.concatenate([deq(b + "indexer.q_proj.weight"), deq(b + "indexer.k_proj.weight")]))
        T[sa + "indexer.q_layernorm.weight"] = bf16(deq(b + "indexer.q_norm.weight") - sh)
        T[sa + "indexer.k_layernorm.weight"] = bf16(deq(b + "indexer.k_norm.weight") - sh)
    m = c + "mlp."
    T[m + "gate.weight"] = bf16(deq(b + "ffn_gate_inp.weight"))
    T[m + "shared_expert_gate.weight"] = bf16(deq(b + "ffn_gate_inp_shexp.weight").reshape(1, -1))
    for pj in ("gate", "up", "down"):
        T[m + f"shared_expert.{pj}_proj.weight"] = bf16(deq(b + f"ffn_{pj}_shexp.weight"))
        q, s = fp8_blocks(deq(b + f"ffn_{pj}_exps.weight"))
        for e in range(q.shape[0]):
            T[m + f"experts.{e}.{pj}_proj.weight"] = q[e].clone()
            T[m + f"experts.{e}.{pj}_proj.weight_scale_inv"] = s[e].clone()
    if not mtp and l in ple_layers:
        pp = c + "ple."
        T[pp + "conv1d.weight"] = bf16(deq(b + "ple_conv1d.weight")[:, None, :])
        T[pp + "key_proj.weight"] = bf16(deq(b + "ple_key.weight"))
        T[pp + "value_proj.weight"] = bf16(deq(b + "ple_value.weight"))
        for n in ("norm_conv", "norm_key", "norm_query"):
            T[pp + n + ".weight"] = bf16(deq(b + f"ple_{n}.weight") - sh)
    f = "model-mtp.safetensors" if mtp else f"model-layer{l:02d}.safetensors"
    save_file(T, os.path.join(out, f))
    return {k: f for k in T}


def conv_ple(args):  # one file of n-gram shards: rows [s * R, (s + 1) * R) of per_layer_token_embd, e4m3 at a global scale
    s0, s1, R, scale, out, name = args
    import torch
    from safetensors.torch import save_file
    T = {}
    for s in range(s0, s1):
        x = torch.from_numpy(deq("per_layer_token_embd.weight", s * R, (s + 1) * R))
        T[name.format(s)] = (x / scale).clamp(-448, 448).to(torch.float8_e4m3fn)
    f = f"model-ple{s0:03d}.safetensors"
    save_file(T, os.path.join(out, f))
    return {k: f for k in T}


def ple_amax(first):  # max |value| bound from the IQ4_NL / Q*_0 block scales (|kvalue| <= 127): one pass over 2-byte scales
    init(first)
    x = G["t"]["per_layer_token_embd.weight"]
    from gguf import GGMLQuantizationType as Q
    if x.tensor_type != Q.IQ4_NL:
        return float(np.abs(deq("per_layer_token_embd.weight")).max())
    raw = np.asarray(x.data).reshape(-1, 18)  # IQ4_NL block: fp16 d + 16 bytes of nibbles
    d = raw[:, :2].copy().view(np.float16).astype(np.float32)
    return float(np.abs(d).max()) * 127.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("gguf"); ap.add_argument("out")
    ap.add_argument("--ref", help="official checkpoint dir: compare every converted bf16 tensor with it")
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--view", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "gguf_view.py"))
    a = ap.parse_args()
    t0 = time.time()
    init(a.gguf); rd = G["rd"]
    arch = bytes(rd[0].fields["general.architecture"].parts[-1]).decode()
    if arch != "qwen4exp":
        sys.exit(f"{a.gguf}: architecture {arch}, not qwen4exp")
    A = "qwen4exp."
    blocks, nextn = meta(rd, A + "block_count"), meta(rd, A + "nextn_predict_layers")
    layers, interval = blocks - nextn, meta(rd, A + "full_attention_interval")
    nk, nv, dk = meta(rd, A + "ssm.group_count"), meta(rd, A + "ssm.time_step_rank"), meta(rd, A + "ssm.state_size")
    dv = meta(rd, A + "ssm.inner_size") // nv
    ple_layers = set(meta(rd, A + "ple.layers")) if isinstance(meta(rd, A + "ple.layers"), list) else {meta(rd, A + "ple.layers")}
    offs, sizes, mults = meta(rd, A + "ple.head_offsets"), meta(rd, A + "ple.head_vocab_sizes"), meta(rd, A + "ple.layer_multipliers")
    assert (layers, nk, nv, dk, dv) == (40, 16, 32, 128, 128), (layers, nk, nv, dk, dv)
    os.makedirs(a.out, exist_ok=True)
    wm = {}
    sh = norm_shift()
    geo = (nk, nv, dk, dv, interval, ple_layers, sh)
    with ProcessPoolExecutor(a.procs, mp_context=mp.get_context("spawn"), initializer=init, initargs=(a.gguf,)) as ex:
        for i, d in enumerate(ex.map(conv_layer, [(l, a.out, geo) for l in range(layers)])):
            wm.update(d)
            print(f"  layer {i} done ({time.time() - t0:.0f} s)", flush=True)
        if nextn >= 1 and f"blk.{layers}.nextn.eh_proj.weight" in G["t"]:
            wm.update(ex.submit(conv_layer, (layers, a.out, geo, True)).result())
            print(f"  MTP block done ({time.time() - t0:.0f} s)", flush=True)
        else:
            print("  no MTP block in this GGUF: no drafter", flush=True)
    # embeddings, lm_head, final hyper-connection mixer, PLE metadata tensors
    import torch
    from safetensors.torch import save_file
    T = {P + "embed_tokens.weight": bf16(deq("token_embd.weight")),
         "lm_head.weight": bf16(deq("output.weight" if "output.weight" in G["t"] else "token_embd.weight")),
         P + "hyper_connection_mixer.hc_norm.weight": bf16(deq("output_hc_norm.weight") - sh),
         P + "hyper_connection_mixer.input_mix_weight_down.weight": bf16(deq("output_hc_down.weight")),
         P + "hyper_connection_mixer.input_mix_weight_up.weight": bf16(deq("output_hc_up.weight"))}
    pl = min(ple_layers)
    pe = f"{P}layers.{pl}.ple.ple_embedding."
    T[pe + "layer_multipliers"] = torch.tensor(mults, dtype=torch.int64)
    T[pe + "ngram_heads_offsets"] = torch.tensor(offs, dtype=torch.int64)
    T[pe + "ngram_heads_vocab_sizes"] = torch.tensor(sizes, dtype=torch.int64)
    amax = ple_amax(a.gguf)
    scale = amax / 448.0
    T[pe + "ngram_embedding.weight_scale"] = torch.tensor([scale], dtype=torch.bfloat16)
    scale = float(T[pe + "ngram_embedding.weight_scale"].float()[0])  # quantise against the scale as stored
    save_file(T, os.path.join(a.out, "model-embed.safetensors"))
    wm.update({k: "model-embed.safetensors" for k in T})
    rows = G["t"]["per_layer_token_embd.weight"].data.shape[0]
    NS = 128; R = rows // NS
    assert R * NS == rows, rows
    name = pe + "ngram_embedding.shard_{}.weight"
    with ProcessPoolExecutor(a.procs, mp_context=mp.get_context("spawn"), initializer=init, initargs=(a.gguf,)) as ex:
        for d in ex.map(conv_ple, [(s, s + 8, R, scale, a.out, name) for s in range(0, NS, 8)]):
            wm.update(d)
    print(f"  n-gram table done ({time.time() - t0:.0f} s), global scale {scale:.6g}", flush=True)
    json.dump({"metadata": {"source": os.path.basename(a.gguf), "converter": "conv_gguf_q4.py"}, "weight_map": wm},
              open(os.path.join(a.out, "model.safetensors.index.json"), "w"), indent=1)
    # front end: the GGUF's own tokenizer, chat template and stop ids
    vroot = os.path.join(a.out, ".view")
    v = subprocess.run([sys.executable, "-I", a.view, a.gguf, vroot, "--quiet"], capture_output=True, text=True, check=True).stdout.strip()
    os.makedirs(os.path.join(a.out, "tokenizer-compat"), exist_ok=True)
    for f in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
        shutil.copy(os.path.join(v, f), os.path.join(a.out, "tokenizer-compat", f))
    for f in ("config.json", "generation_config.json"):
        shutil.copy(os.path.join(v, f), os.path.join(a.out, f))
    cfg = json.load(open(os.path.join(v, "config.json")))
    mm = (cfg.get("inferd_gguf") or {}).get("mmproj")
    shutil.rmtree(vroot)
    if mm and cfg.get("vision_config"):  # images: Unsloth's mmproj, mapped back to Qwen's model.visual.* (byte-identical)
        vis = mmproj_tensors(mm, a.view)
        from safetensors.torch import save_file as _sf
        _sf(vis, os.path.join(a.out, "model-visual.safetensors"))
        wm.update({k: "model-visual.safetensors" for k in vis})
        json.dump({"metadata": {"source": os.path.basename(a.gguf), "converter": "conv_gguf_q4.py"}, "weight_map": wm},
                  open(os.path.join(a.out, "model.safetensors.index.json"), "w"), indent=1)
        json.dump(QWEN4_PREPROCESSOR, open(os.path.join(a.out, "preprocessor_config.json"), "w"), indent=2)
        print(f"vision tower: {len(vis)} tensors from {os.path.basename(mm)}", flush=True)
    else:
        print("vision tower: none (no mmproj*.gguf beside the model): text only", flush=True)
    print(f"converted {len(wm)} tensors in {time.time() - t0:.0f} s -> {a.out}", flush=True)
    if a.ref:
        check_ref(a.out, a.ref, wm)
    evict(shard_paths(a.gguf) + [a.out])


# Qwen4-35B-A3B's image processor (its preprocessor_config.json minus the remote-code processor class)
QWEN4_PREPROCESSOR = {"size": {"longest_edge": 16777216, "shortest_edge": 65536}, "patch_size": 16, "temporal_patch_size": 2,
                      "merge_size": 2, "image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5],
                      "image_processor_type": "Qwen2VLImageProcessorFast"}
_MMPROJ_BLK = {"attn_qkv": "attn.qkv", "attn_out": "attn.proj", "ffn_up": "mlp.linear_fc1", "ffn_down": "mlp.linear_fc2",
               "ln1": "norm1", "ln2": "norm2"}
_MMPROJ_TOP = {"mm.0": "merger.linear_fc1", "mm.2": "merger.linear_fc2", "v.post_ln": "merger.norm",
               "v.position_embd": "pos_embed", "v.patch_embd": "patch_embed.proj"}


def mmproj_tensors(path, view):
    """{model.visual.<name>: bf16} from a llama.cpp qwen3vl_merger mmproj (inverts conversion/qwen3vl.py; the mapping and
    the re-stacked two-frame patch embedding as the Mac front end's vision.mmproj_weights, byte-identical to Qwen's)."""
    import importlib.util, torch
    sp = importlib.util.spec_from_file_location("gguf_view", view); gv = importlib.util.module_from_spec(sp); sp.loader.exec_module(gv)
    kv, ts = gv.read_gguf(path, offsets=True)
    npt = {0: np.float32, 1: np.float16, 30: np.uint16}
    raw = {}
    for name, ty, dims, off in ts:
        if ty not in npt:
            raise SystemExit(f"{path}: {name} has GGUF type {ty} (F32 / F16 / BF16 are read)")
        a = np.array(np.memmap(path, dtype=npt[ty], mode="r", offset=off, shape=tuple(reversed(dims))))
        t = torch.from_numpy(a)
        raw[name] = t.view(torch.bfloat16) if ty == 30 else t.to(torch.bfloat16)
    w = {}
    for name, x in raw.items():
        if name == "v.patch_embd.weight.1":
            continue
        if name == "v.patch_embd.weight":
            w["patch_embed.proj.weight"] = torch.stack([x, raw["v.patch_embd.weight.1"]], dim=2).contiguous()
            continue
        m = re.match(r"^v\.blk\.(\d+)\.(\w+)\.(weight|bias)$", name)
        if m and m.group(2) in _MMPROJ_BLK:
            w[f"blocks.{m.group(1)}.{_MMPROJ_BLK[m.group(2)]}.{m.group(3)}"] = x.contiguous()
            continue
        base, _, wb = name.rpartition(".")
        if base in _MMPROJ_TOP:
            w[f"{_MMPROJ_TOP[base]}.{wb}"] = x.contiguous()
            continue
        raise SystemExit(f"{path}: tensor {name} is not part of a Qwen3-VL tower")
    return {"model.visual." + k: v for k, v in w.items()}


def check_ref(out, ref, wm):  # every converted bf16 tensor vs the official checkpoint's
    from safetensors import safe_open
    rwm = json.load(open(os.path.join(ref, "model.safetensors.index.json")))["weight_map"]
    worst = {}
    for k, f in sorted(wm.items()):
        if "experts." in k or "shard_" in k or k not in rwm:
            continue
        with safe_open(os.path.join(out, f), "pt") as a_, safe_open(os.path.join(ref, rwm[k]), "pt") as b_:
            x, y = a_.get_tensor(k), b_.get_tensor(k)
        if x.shape != y.shape:
            print(f"SHAPE {k}: {tuple(x.shape)} vs {tuple(y.shape)}"); continue
        if x.dtype.is_floating_point:
            x, y = x.float(), y.float()
            rel = float((x - y).norm() / y.norm().clamp(min=1e-12))
            off = float((x - y).mean())
        else:
            rel = float((x != y).any()); off = 0.0
        cls = re.sub(r"\d+", "N", k)
        if cls not in worst or rel > worst[cls][0]:
            worst[cls] = (rel, off, k)
    for cls, (rel, off, k) in sorted(worst.items(), key=lambda z: -z[1][0]):
        flag = "  <-- CHECK" if rel > 0.1 else ""
        print(f"{rel:9.5f} rel  {off:+.4f} mean offset  {cls}{flag}")


def evict(paths):  # GB10 unified memory: CUDA counts page cache as used, so drop what a conversion read and wrote
    for p in paths:
        for root, _, files in (os.walk(p) if os.path.isdir(p) else [(os.path.dirname(p), None, [os.path.basename(p)])]):
            for f in files:
                try:
                    fd = os.open(os.path.join(root, f), os.O_RDONLY); os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED); os.close(fd)
                except OSError:
                    pass


if __name__ == "__main__":
    main()

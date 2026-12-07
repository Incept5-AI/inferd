#!/usr/bin/env python3
# ds_hctest.py MODEL_DIR LAYER T OUT_PREFIX: ds_hctest's mixes, collapse and expand against the MLX reference's
# HyperConnection / _collapse / _expand (mlx_lm deepseek_v41, the fp32 Sinkhorn fallback path), on the same inputs.
import os, sys
import numpy as np
import mlx.core as mx

md, L, T, pre = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
H, HC, ITERS, EPS, HC_EPS = 5120, 4, 20, 1e-20, 1e-6


def find(key):
    for fn in sorted(os.listdir(md)):
        if fn.endswith(".safetensors"):
            t = mx.load(os.path.join(md, fn))
            if key in t:
                return t[key]
    sys.exit(f"{key} not found")


p = f"language_model.layers.{L}.hc_attn_"
fn, base, scale = find(p + "fn"), find(p + "base"), find(p + "scale")
bf = lambda name, shape: mx.array(np.fromfile(pre + name, np.uint16).reshape(shape)).view(mx.bfloat16)
streams = bf(".st0.bin", (1, T, HC, H))
f = bf(".f.bin", (1, T, H))

# HyperConnection.__call__ (reference)
flat = streams.reshape(1, T, -1).astype(mx.float32)
flat = mx.fast.rms_norm(flat, weight=None, eps=EPS)
ids = mx.array([0] * HC + [1] * HC + [2] * HC * HC)
mix = (flat @ fn.T) * scale[ids] + base
pre_m, post_m, comb = mx.split(mix, [HC, 2 * HC], axis=-1)
pre_m = mx.sigmoid(pre_m) + HC_EPS
post_m = 2.0 * mx.sigmoid(post_m)
comb = mx.softmax(comb.reshape(1, T, HC, HC), axis=-1) + HC_EPS
eps = mx.array([HC_EPS], dtype=mx.float32)
comb = comb / (mx.sum(comb, axis=-2, keepdims=True) + eps)
for _ in range(ITERS - 1):
    comb = comb / (mx.sum(comb, axis=-1, keepdims=True) + eps)
    comb = comb / (mx.sum(comb, axis=-2, keepdims=True) + eps)
# _collapse and _expand
x_ref = mx.sum(pre_m[..., None] * streams.astype(mx.float32), axis=2).astype(streams.dtype)
mixed = mx.sum(comb[..., None] * streams[..., :, None, :], axis=2)
st_ref = (post_m[..., None] * f[..., None, :] + mixed).astype(streams.dtype)

got_mix = np.fromfile(pre + ".mix.bin", np.float32).reshape(T, 24)
ref_mix = np.concatenate([np.array(pre_m).reshape(T, 4), np.array(post_m).reshape(T, 4), np.array(comb).reshape(T, 16)], 1)
tof = lambda a: np.array(a.astype(mx.float32)).ravel()
got_x = (np.fromfile(pre + ".x.bin", np.uint16).astype(np.uint32) << 16).view(np.float32)
got_st = (np.fromfile(pre + ".st1.bin", np.uint16).astype(np.uint32) << 16).view(np.float32)
ok = True
for name, a, b, tol in (("mixes", ref_mix.ravel(), got_mix.ravel(), 1e-4), ("collapse", tof(x_ref), got_x, 2e-2),
                        ("expand", tof(st_ref), got_st, 3e-2)):
    d = np.abs(a - b).max()
    cos = float((a * b).sum() / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))
    print(f"layer {L} T={T} {name}: max|diff| {d:.6f} (max {np.abs(a).max():.3f}), cos {cos:.8f}")
    ok &= cos >= 0.99999
sys.exit(0 if ok else 1)

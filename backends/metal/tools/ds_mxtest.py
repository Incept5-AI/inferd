#!/usr/bin/env python3
# ds_mxtest.py MODEL_DIR TENSOR BITS M OUT_PREFIX: compare ds_mxtest's output with mx.quantized_matmul on the same
# weights and inputs (mode mxfp8 / mxfp4, group 32). Prints max |diff| and cosine; exit 1 if cosine < 0.9999.
import json, os, sys
import numpy as np
import mlx.core as mx

md, name, bits, M, pre = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
idx = json.load(open(os.path.join(md, "model.safetensors.index.json")))["weight_map"] if os.path.exists(
    os.path.join(md, "model.safetensors.index.json")) else None
f = None
if idx:
    f = os.path.join(md, idx[name + ".weight"])
else:
    for fn in sorted(os.listdir(md)):
        if fn.endswith(".safetensors"):
            if name + ".weight" in mx.load(os.path.join(md, fn)):
                f = os.path.join(md, fn)
                break
t = mx.load(f)
w, s = t[name + ".weight"], t[name + ".scales"]
N = w.shape[0]
K = w.shape[1] * 32 // bits
x = mx.array(np.fromfile(pre + ".x.bin", np.uint16).reshape(M, K).view(np.uint16)).view(mx.bfloat16)
y = np.fromfile(pre + ".y.bin", np.uint16).reshape(M, N)
ref = mx.quantized_matmul(x, w, s, None, transpose=True, group_size=32, bits=bits, mode="mxfp8" if bits == 8 else "mxfp4")
ref = np.array(ref.astype(mx.float32))
got = (y.astype(np.uint32) << 16).view(np.float32)
cos = float((ref * got).sum() / (np.linalg.norm(ref) * np.linalg.norm(got) + 1e-30))
print(f"{name} M={M}: max|diff| {np.abs(ref - got).max():.5f} (ref max {np.abs(ref).max():.3f}), cos {cos:.7f}")
sys.exit(0 if cos >= 0.9999 else 1)

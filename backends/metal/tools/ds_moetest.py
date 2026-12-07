#!/usr/bin/env python3
# ds_moetest.py MODEL_DIR PREFIX BITS R OUT_PREFIX: ds_moetest's output against mx.gather_qmm (sorted rhs indices).
import json, os, sys
import numpy as np
import mlx.core as mx

md, name, bits, R, pre = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
def find(key):
    for fn in sorted(os.listdir(md)):
        if fn.endswith(".safetensors"):
            t = mx.load(os.path.join(md, fn))
            if key in t:
                return t[key]
    sys.exit(f"{key} not found")
w, s = find(name + ".weight"), find(name + ".scales")
E, N = w.shape[0], w.shape[1]
K = w.shape[2] * 32 // bits
x = mx.array(np.fromfile(pre + ".x.bin", np.uint16).reshape(R, 1, K)).view(mx.bfloat16)
idx = mx.array(np.fromfile(pre + ".i.bin", np.int32).astype(np.uint32))
y = np.fromfile(pre + ".y.bin", np.uint16).reshape(R, N)
ref = mx.gather_qmm(x, w, s, None, rhs_indices=idx, transpose=True, group_size=32, bits=bits,
                    mode="mxfp4" if bits == 4 else "mxfp8", sorted_indices=True)
ref = np.array(ref.astype(mx.float32)).reshape(R, N)
got = (y.astype(np.uint32) << 16).view(np.float32)
cos = float((ref * got).sum() / (np.linalg.norm(ref) * np.linalg.norm(got) + 1e-30))
print(f"{name} R={R}: max|diff| {np.abs(ref - got).max():.5f} (ref max {np.abs(ref).max():.3f}), cos {cos:.7f}")
sys.exit(0 if cos >= 0.9999 else 1)

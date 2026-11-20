#!/usr/bin/env python3
"""GLM-5.3-Flash reference logits through oMLX 0.8.0 (the tool that wrote the oQ4e checkpoint).
  ref_glm5f.py make MODEL TOKS.txt B T        # token file (inferd's tools/ref_logits.py corpus; tokenizer only)
  ref_glm5f.py logits MODEL TOKS.txt REF.bin  # last-token logits, float32 [B][V] (decode_test check's format)
G5_LAYERS=n (logits): run only the first n decoder layers, then the same head (stream mean, norm, lm_head), to match
glm5f_test with G5_LAYERS=n (layer-by-layer debugging). Then: ref_logits.py compare-bin TOKS REF.bin ENG.bin."""
import os, sys, time
import numpy as np
from omlx.patches.mlx_vlm_glm5_next_compat import apply_mlx_vlm_glm5_next_compat_patch
assert apply_mlx_vlm_glm5_next_compat_patch(), "oMLX glm5_next patch failed"
sys.path.insert(0, os.environ.get("ENGINE_TOOLS", os.path.dirname(os.path.abspath(__file__))))  # ref_logits.py sits beside it (P3)
import ref_logits  # noqa: E402

cmd, model_dir = sys.argv[1], sys.argv[2]
if cmd == "make":
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_dir)
    B, T = int(sys.argv[4]), int(sys.argv[5])
    with open(sys.argv[3], "w") as f:
        f.write(f"{B} {T}\n")
        for ids in ref_logits.make_ids(tok, B, T):
            f.write(" ".join(map(str, ids)) + "\n")
    sys.exit(0)

import mlx.core as mx
from mlx_vlm import load as vlm_load
from mlx_vlm.models.base import create_attention_mask
# Layer-streaming reference: lazy load, then layer-major over the sequences, each layer's weights realised once and
# dropped after use (resident ~ one layer + the streams). A whole-model eval of ~165 GiB from a busy external disk hit
# Metal's command-buffer timeout, and a 256 GB Mac cannot hold whole-model loads at ~2x the weights (20 Nov).
m, proc = vlm_load(model_dir, lazy=True)
tok = getattr(proc, "tokenizer", proc)
lm = m.language_model
mdl = lm.model
n_layers = int(os.environ.get("G5_LAYERS") or 0) or len(mdl.layers)
B, T, seqs = ref_logits.read_tokens(sys.argv[3])
t0 = time.time()
hs = []
for s_ in seqs:
    h = mdl.embed_tokens(mx.array([s_]))
    hs.append(mx.contiguous(mx.broadcast_to(h[:, :, None, :], (1, len(s_), mdl.hc_mult, h.shape[-1]))))
mx.eval(hs)
fa_mask = create_attention_mask(mx.zeros((1, T, 1)), None, return_array=True)
for i in range(n_layers):
    layer = mdl.layers[i]
    for b in range(B):
        hs[b] = layer(hs[b], mask=None if layer.is_linear else fa_mask, cache=None)
        mx.eval(hs[b])
    if os.environ.get("G5_DUMP"):  # every sequence's last-token streams [4][D] after each layer (f32)
        for b in range(B):
            np.array(hs[b][0, -1].astype(mx.float32)).tofile(f"{os.environ['G5_DUMP']}/ref_L{i:02d}_s{b}.bin")
    mdl.layers[i] = None
    del layer
    mx.clear_cache()
    if i % 8 == 7 and os.environ.get("GUARD_SUDO_PW"):  # MLX reads through the file cache: drop it every 8 layers
        os.system("printf '%s\\n' \"$GUARD_SUDO_PW\" | sudo -S -p '' purge 2>/dev/null")
    print(f"layer {i}: {time.time() - t0:.0f} s, active {mx.get_active_memory() / 2**30:.1f} GiB", flush=True)
out = []
for b in range(B):
    lg = np.array(lm.lm_head(mdl.norm(hs[b].mean(axis=2)))[0, -1].astype(mx.float32))
    print(f"seq {b}: top-1 {int(lg.argmax())} {tok.decode([int(lg.argmax())])!r}", flush=True)
    out.append(lg)
np.stack(out).astype(np.float32).tofile(sys.argv[4])
print("wrote", sys.argv[4], np.stack(out).shape, "layers", n_layers)

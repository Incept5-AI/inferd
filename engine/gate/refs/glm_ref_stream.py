# GLM-5.3 reference logits, one layer at a time (2026-11-20). mlx_lm's own loader costs ~2x the weights in memory
# (file cache + copies): on a 512 GB Studio it was killed by tools/guard.sh at 220 of 390 GiB. This script builds the
# same mlx-lm model lazily (no weight is read until used), runs the decoder layers one by one over the whole sequence
# with mlx-lm's own GlmMoeDsaDecoderLayer (the math is imported, not rewritten: same mask, same top-k hand-off from
# "full" to "shared" layers as GlmMoeDsaModel.__call__), frees each layer after use, and purges the file cache every
# PURGE_EVERY layers (sudo purge, GUARD_SUDO_PW). Peak ~ one layer (~5 GiB) + activations.
#   glm_ref_stream.py <model> <tokens.txt> <out.bin> [--dense] [--all N]
#     out.bin: float32 [B, V] last-position logits per sequence (ref_logits.py compare-bin format)
#     --dense: index_topk raised past the context (no DSA selection: the mlx-lm #1453 check)
# Needs mlx-lm with cross-layer indexer sharing (git >= 4e9a1de6).
import argparse, gc, os, subprocess, sys, time
import numpy as np


def purge():
    pw = os.environ.get("GUARD_SUDO_PW")
    if pw:
        subprocess.run(["sudo", "-S", "-p", "", "purge"], input=(pw + "\n").encode(), check=False)


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("tokens")
    ap.add_argument("out")
    ap.add_argument("--dense", action="store_true")
    ap.add_argument("--purge-every", type=int, default=8)
    ap.add_argument("--dump", default="", help="layers, e.g. 0,1,2,77: residual after each, float32 [B*T, n, H]")
    ap.add_argument("--dump-file", default="")
    ap.add_argument("--router-f32", action="store_true", help="router matmul in fp32 (HF: moe_router_dtype float32)")
    a = ap.parse_args(argv)
    import mlx.core as mx
    from mlx_lm.utils import load_model
    from mlx_lm.models.base import create_attention_mask
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import ref_logits
    cfg = {"index_topk": 1 << 30} if a.dense else {}
    if a.router_f32:  # mlx-lm computes x @ gate.weight.T in bf16; the model's config (and HF) say float32
        from mlx_lm.models import deepseek_v32 as dsv32
        def gate_f32(self, x):
            return dsv32.group_expert_select(x.astype(mx.float32) @ self.weight.astype(mx.float32).T,
                                             self.e_score_correction_bias, self.top_k, self.n_group, self.topk_group,
                                             self.routed_scaling_factor, self.norm_topk_prob)
        dsv32.MoEGate.__call__ = gate_f32
    model, _ = load_model(__import__("pathlib").Path(a.model), lazy=True, model_config=cfg)
    B, T, seqs = ref_logits.read_tokens(a.tokens)
    inner = model.model
    out = []
    t0 = time.time()
    hs, prevs, masks = [], [], []
    for s in seqs:  # layer-major: every sequence through layer i, then layer i's weights are dropped
        h = inner.embed_tokens(mx.array([s]))
        masks.append(create_attention_mask(h, None, return_array=True))
        mx.eval(h)
        hs.append(h)
        prevs.append(None)
    dl = [int(x) for x in a.dump.split(",")] if a.dump else []
    dumps = {}
    for li in range(len(inner.layers)):
        layer = inner.layers[li]
        for si in range(len(seqs)):
            hs[si], prevs[si] = layer(hs[si], masks[si], None, prevs[si])
            mx.eval(hs[si]) if prevs[si] is None else mx.eval(hs[si], prevs[si])
            if li in dl:
                dumps.setdefault(li, []).append(np.array(hs[si][0].astype(mx.float32)))
        inner.layers[li] = None
        del layer
        gc.collect()
        mx.clear_cache()
        if (li + 1) % a.purge_every == 0:
            purge()
        if li % 13 == 0 or li == len(inner.layers) - 1:
            print(f"layer {li} done ({time.time() - t0:.0f} s, active {mx.get_active_memory() / 2**30:.1f} GiB)", flush=True)
    for si, s in enumerate(seqs):
        lg = model.lm_head(inner.norm(hs[si]))[0, -1].astype(mx.float32)
        mx.eval(lg)
        out.append(np.array(lg))
        print(f"seq {si}: {len(s)} tokens, top-1 {int(np.argmax(out[-1]))}", flush=True)
    np.stack(out).astype(np.float32).tofile(a.out)
    if dl and a.dump_file:  # [B*T, n_layers, H], rows ordered by sequence then position (decode_test's capture order)
        np.stack([np.concatenate(dumps[l], axis=0) for l in dl], axis=1).astype(np.float32).tofile(a.dump_file)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

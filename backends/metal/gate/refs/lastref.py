"""lastref.py MODEL TOKENS OUT.bin: the release gate's mlx_lm reference as a file (refactor step P3, refcache kind
"last:mlx_lm"). The last-position logits of each sequence, float32 [B, V], computed exactly as `ref_logits.py compare`
computes them inline (its load_model and its model call), so `ref_logits.py compare-bin TOKENS OUT.bin ENGINE.bin`
gives the same verdict as `ref_logits.py compare MODEL TOKENS ENGINE.bin` without loading the model again."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ref_logits  # noqa: E402


def load_r0q(path):
    """r0q (fn-decode, 22 Nov): the fp32 oracle without materialising fp32 weights (Flash-Next's ~170B parameters would
    be ~680 GB in fp32). Every floating parameter, including quantization scales and biases, is cast to fp32 and the
    packed integer weights are kept, so each quantized matmul / gather-qmm / embedding runs on fp32 activations with
    w = s*q + b exact in fp32 and fp32 accumulation; softmax, router, norms and recurrent state run in fp32. Needs
    MLX_ENABLE_TF32=0 (the caller sets it). An fp32-accumulation reorder of R0 (s * sum(q x) + b * sum(x)), not bytes."""
    import mlx.core as mx
    assert os.environ.get("MLX_ENABLE_TF32") == "0", "r0q needs MLX_ENABLE_TF32=0"
    try:
        from mlx_lm import load
        lm, _tok = load(path)
        call = lambda ids: lm(ids)  # noqa: E731
    except Exception:
        from mlx_vlm import load as vlm_load
        _m, _proc = vlm_load(path)
        lm = _m.language_model

        def call(ids):
            out = lm(ids)
            return getattr(out, "logits", out)
    lm.set_dtype(mx.float32)
    mx.eval(lm.parameters())
    from mlx.utils import tree_flatten
    dts = {}
    for _k, v in tree_flatten(lm.parameters()):
        dts[str(v.dtype)] = dts.get(str(v.dtype), 0) + v.size
    print(f"r0q: parameter dtypes {dts}; active {mx.get_active_memory() / 2**30:.1f} GiB", flush=True)
    return mx, call, None


def main(argv):
    model, toks, out = argv
    if os.environ.get("LASTREF_MODE") == "r0q":
        mx, m, _tok = load_r0q(model)
    else:
        mx, m, _tok = ref_logits.load_model(model)
    _, _, seqs = ref_logits.read_tokens(toks)
    refs = [np.array(m(mx.array([s]))[0, -1].astype(mx.float32)) for s in seqs]
    np.stack(refs).astype(np.float32).tofile(out)
    print(f"lastref: {len(refs)} x {refs[0].shape[0]} -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

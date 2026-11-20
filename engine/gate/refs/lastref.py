"""lastref.py MODEL TOKENS OUT.bin: the release gate's mlx_lm reference as a file (refactor step P3, refcache kind
"last:mlx_lm"). The last-position logits of each sequence, float32 [B, V], computed exactly as `ref_logits.py compare`
computes them inline (its load_model and its model call), so `ref_logits.py compare-bin TOKENS OUT.bin ENGINE.bin`
gives the same verdict as `ref_logits.py compare MODEL TOKENS ENGINE.bin` without loading the model again."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ref_logits  # noqa: E402


def main(argv):
    model, toks, out = argv
    mx, m, _tok = ref_logits.load_model(model)
    _, _, seqs = ref_logits.read_tokens(toks)
    refs = [np.array(m(mx.array([s]))[0, -1].astype(mx.float32)) for s in seqs]
    np.stack(refs).astype(np.float32).tofile(out)
    print(f"lastref: {len(refs)} x {refs[0].shape[0]} -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

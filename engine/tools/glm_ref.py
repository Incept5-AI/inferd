# GLM-5.3 (glm_moe_dsa) references for decode_test check (2026-11-20). Run under the mlx-lm env that has cross-layer
# indexer sharing (mlx-lm git >= 4e9a1de6, PR #1410; the releases up to 0.32.2 cannot load GLM-5.3).
#   glm_ref.py make <model> <tokens.txt> <B> <T>          tokens only (the tokenizer, no model load): ref_logits.make_ids
#   glm_ref.py ref <model> <tokens.txt> <out.bin> [--dense] [--topk N]
#                                                         last-position logits of each sequence, float32 [B, V];
#                                                         --dense: index_topk raised past the context (no selection),
#                                                         the mlx-lm #1453 workaround, to compare sparse with dense
#   glm_ref.py gen <model> <tokens.txt> <n> [--dense]     greedy continuation of each sequence (readable check)
# Then: ref_logits.py compare-bin <tokens.txt> <ref.bin> <engine.bin> (the same thresholds as the release gate).
import argparse, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ref_logits  # noqa: E402


def load(path, dense=False, topk=None):
    import mlx.core as mx
    from mlx_lm import load as lm_load
    cfg = None
    if dense or topk:
        cfg = {"index_topk": topk or (1 << 30)}
    model, tok = lm_load(path, model_config=cfg) if cfg else lm_load(path)
    return mx, model, tok


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("make", "ref", "gen"))
    ap.add_argument("model")
    ap.add_argument("tokens")
    ap.add_argument("c", nargs="?")
    ap.add_argument("d", nargs="?")
    ap.add_argument("--dense", action="store_true")
    ap.add_argument("--topk", type=int, default=None)
    a = ap.parse_args(argv)
    if a.cmd == "make":
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(a.model)
        B, T = int(a.c), int(a.d)
        with open(a.tokens, "w") as f:
            f.write(f"{B} {T}\n")
            for ids in ref_logits.make_ids(tok, B, T):
                f.write(" ".join(map(str, ids)) + "\n")
        return 0
    mx, model, tok = load(a.model, a.dense, a.topk)
    B, T, seqs = ref_logits.read_tokens(a.tokens)
    if a.cmd == "ref":
        out = []
        for s in seqs:
            lg = model(mx.array([s]))[0, -1].astype(mx.float32)
            mx.eval(lg)
            out.append(np.array(lg))
            print(f"ref: seq of {len(s)}: top-1 {int(np.argmax(out[-1]))} {tok.decode([int(np.argmax(out[-1]))])!r}", flush=True)
        np.stack(out).astype(np.float32).tofile(a.c)
        return 0
    from mlx_lm import generate
    for s in seqs:
        txt = generate(model, tok, prompt=s, max_tokens=int(a.c), verbose=False)
        print(f"--- seq of {len(s)} tokens, {'dense' if a.dense else 'sparse'}: {txt!r}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

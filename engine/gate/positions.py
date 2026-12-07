"""positions.py: the many-position quality gate, quality gate v2 (refactor C1, REPLAN-2026-11-22 (b) #4, D13).

One teacher-forced pass gives hundreds to thousands of scored positions, and these replace last-position sets of 4-8
samples as the exactness verdict. Each model's lane built its own set and script; this module scores them all the same
way, against references the lanes already made (it points at them and does not rebuild them):

  set       model         positions                                   R0 / R1                          dump form
  ds2047    DeepSeek V4.1 1 x 2,047 (tok2048, rows 1..2047)           dsv41_ref t2048 (ref.npz) / -     f32 rows
  hy4-8k    Hy4-flash     1 x 576 (seq8k rows 7167..7742)             ref_blk.py fp32 l41 .npy / -      streams (hy4 head)
  glm5f     GLM-5.3-Flash 8 x 1,023 = 8,184 (wide-j3k rows 2048..3070) ref_glm5f_pos.py TF32 off / on   streams (glm5f head)
  ink300    Inkling 2     4 x 30 (every 10th of 300)                  ref_inkling.py f32 / bf16         f32 rows
  ink1400   Inkling 2     2 x 70 (every 20th of 1,400)                ref_inkling.py f32 / bf16         f32 rows
  ink8k     Inkling 2     2 x 512 (every 16th of 8,192)               ref_inkling.py f32 / bf16         f32 rows
  ink8k0    Inkling 2     1 x 512 (ink8k sequence 0, the one with R1) ref_inkling.py f32 / bf16         f32 rows
  inkdec    Inkling 2     32 x 64 = 2,048 (every 8th of 512)          ref_inkling.py f32 / bf16         f32 rows
  fn-r0q    Flash-Next    tail [P, T) per sequence                    refcache tail:r0q / tail:r1       qdump tail dir
  27b-r0    Qwen3.8-27B   tail [P, T) per sequence                    refcache tail:r0 / tail:r1        qdump tail dir
  glm53-wide GLM-5.3      12 x 512 (wide 2,560, rows 2048..2559)       glm_ref_tail.py r0 / r1 (P0)      qdump tail dir
  glm53-l8  GLM-5.3       8 x 512 (16,384, rows 15872..16383)         glm_ref_tail.py r0 / r1 (22 Nov)  qdump tail dir
  qb        small models  12 x 512 (the 20 Nov qb sets)               refcache tail:r0 / tail:r1        qdump tail dir
Reference class (ref_class, printed in the report header as R0:<class>): fp32-act = activations stay fp32 between
ops (hy4-8k ref_blk fp32 CPU, ink* torch f32, fn-r0q oracle, tail:r0 = ref_dump.py r0 with the whole model in fp32,
glm53-* = glm_ref_tail.py r0: mlx-lm's GLM-5.3 graph streamed one layer at a time, every quantized linear / switch
linear / embedding dequantized to fp32 (scales and biases promoted first), all else fp32, TF32 off);
bf16-io = fp32 accumulation but bf16 activations stored between ops, the engine's own rounding points (ds2047
mlx_vlm fakequant off, glm5f oMLX TF32 off). A bf16-io R0 cannot show errors that come from rounding an activation to
bf16 (Hy4's fp32-act set exposed a long-context tail, KL 4-24, suspected bf16 indexer projections, that a bf16-io set
would hide): sparse-indexer models (GLM-F, DS, GLM-5.3) need an fp32-act long-context set too (IDEAS #25 r0q cast).
Paths are per machine (SETS below; the gate runs on the machine that holds the set). --model / --toks / --r0 / --r1
override them.

What it does:
  pack   R0 (and R1) once per checkpoint + token set + set definition: R0 becomes a top-K pack (idx, log-probs, tail
         mass, R0's NLL of the true next token over the full vocabulary, the end-of-turn flags) in the refcache,
         `<ckpt>/<tokens>/pos_<set>_<K>/`; R1, when the set has one, is scored against it there too. Later runs reuse
         both (no reference process, no head on the reference again).
  score  every arm against the pack: per position KL(R0 || arm) over R0's top-K + one tail bucket (criteria.coarse_kl,
         a lower bound of the full KL. K = 4096 (default) reproduced DeepSeek's 2,047-position full-vocabulary KL mean
         to 3 digits (1.69e-3 vs qat.py's 1.690e-3); K = 1024 was 1.2% low, one high-entropy position having 22%
         of R0's mass outside its top 1,024), top-1, the margin of a flip, NLL. Scored arms are cached by their dump's sha256, so an A/B against a
         base arm re-scores only the new arm.
  report per arm: KL mean / median / p99 / max, top-1, material flips; end-of-turn positions (the true next token or
         R0's top-1 is an end-of-turn id) separately, because one such position can decide a mean (9B c256: 40% of
         the KL sum); a paired bootstrap 95% CI of mean KL(arm) - mean KL(base) over the same positions; and, where
         the set has R1, the D10 verdict (criteria.verdict: median, mean, p99, material flips vs the band) on all
         positions and on the positions that are not end-of-turn.
Bootstrap units are whole sequences when a set has >= 8 of them, else blocks of 64 consecutive positions.
Heavy imports (mlx, torch) happen only inside the adapters that need them.
"""
import hashlib
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import criteria  # noqa: E402
import refcache  # noqa: E402

H = os.path.expanduser
# Set registry. form: f32rows (raw float32 rows of V logits), npz (key, slice), tail (qdump/ref_dump s<b>.f32/.bf16 dir
# or a refcache tail kind), streams_glm5f / streams_hy4 (final-layer streams through the model's fp32 head).
SETS = {
    "ds2047": dict(ref_class="bf16-io", model=H("~/models/DeepSeek-V4.1-Flash-1017-oQ4e-mtp"), toks=H("~/inference/results/dsv41/tok2048.txt"),
                   host="Mac Studio M5 Ultra 512 GB", r0=H("~/inference/results/dsv41/t2048/ref.npz"), r0_form="npz",
                   r0_key="logits", r0_rows=(1, 2048), form="f32rows", positions=(1, 2048),
                   note="DS 2,047 (results/ds-decode-2026-11-21 qat.sh/qat.py): ds_gen --tail 2047 q<QAT>.tail.bin; "
                        "R0 = dsv41_ref t2048 (fakequant off). No R1: A/B against a base arm only"),
    "hy4-8k": dict(ref_class="fp32-act", model=H("~/models/Hy4-flash-MLX-4bit-MTP"), toks=H("~/inference/ref/hy4/seq8k.txt"),
                   host="Mac Studio M5 Ultra 512 GB (R0 made on a Mac mini M4 Pro: ~/inference/ref/hy4, copy the .npy + seq beside the dumps)",
                   r0=H("~/inference/ref/hy4/8k/l41_s0.npy"), form="streams_hy4", first_row=7167,
                   note="Hy4 576 (results/hy4-decode-2026-11-21 gate_pos.py, m4chain.sh): hy4_test logits HY4_DUMP "
                        "HY4_DUMP_LAYER=41 [T][4][3072]; rows 7167..T-2. No R1"),
    "glm5f": dict(ref_class="bf16-io", model=H("~/models/GLM-5.3-Flash-oQ4e-mtp"), toks=H("~/inference/results/glm5f/wide-j3k/toks.txt"),
                  host="Mac Studio M5 Ultra 256 GB", r0=H("~/inference/results/glm5f-gate/r0.bin"),
                  r1=H("~/inference/results/glm5f-gate/r1.bin"), form="streams_glm5f", first_row=2048,
                  note="GLM-F 8,184 (results/glm5f-gate-2026-11-22): ref_glm5f_pos.py streams (TF32 off = R0, on = R1); "
                       "glm5f_test step G5_DUMPX G5_STEP_PF=2048 [B][T-1-F][4][D]"),
    "ink300": dict(ref_class="fp32-act", model=H("~/models/Inkling-2-Mini"), toks=H("~/inference/inkling/toks300.txt"), host="Mac mini M5 Pro",
                   r0=H("~/inference/inkling/ref300_all.bin"), r1=H("~/inference/inkling/r1bf16_300_all.bin"),
                   form="f32rows", stride=10,
                   note="Inkling (results/inkling2-mini-2026-11-22): ref_inkling.py logits ... ALL.bin 10 / ink_test "
                        "logits ... ALL.bin 10; rows = positions S-1, 2S-1, ... per sequence"),
    "ink1400": dict(ref_class="fp32-act", model=H("~/models/Inkling-2-Mini"), toks=H("~/inference/inkling/toks1400.txt"), host="Mac mini M5 Pro",
                    r0=H("~/inference/inkling/ref1400_all.bin"), r1=H("~/inference/inkling/r1_1400_all.bin"), form="f32rows", stride=20, note="as ink300, 2 x 1400"),
    "ink8k": dict(ref_class="fp32-act", model=H("~/models/Inkling-2-Mini"), toks=H("~/inference/inkling/toks8k.txt"), host="Mac mini M5 Pro",
                  r0=H("~/inference/inkling/ref8k_all.bin"), r1=H("~/inference/inkling/r1_8k_all.bin"), form="f32rows", stride=16,
                  note="Inkling #18 (results/inkling2-mini-2026-11-22): 2 x 8192 of toks16k.txt (real text + code), every 16th "
                       "position (1,024): past the 1,024 sliding window and the rings"),
    "ink8k0": dict(ref_class="fp32-act", model=H("~/models/Inkling-2-Mini"), toks=H("~/inference/inkling/toks8k_s0.txt"), host="Mac mini M5 Pro",
                   r0=H("~/inference/inkling/ref8k_s0_all.bin"), r1=H("~/inference/inkling/r1_8k_s0_all.bin"), form="f32rows", stride=16,
                   note="ink8k sequence 0 (the one with an R1): 512 positions"),
    "inkdec": dict(ref_class="fp32-act", model=H("~/models/Inkling-2-Mini"), toks=H("~/inference/inkling/toksdec.txt"), host="Mac mini M6 32 GB",
                   r0=H("~/inference/inkling/refdec_all.bin"), r1=H("~/inference/inkling/r1_dec_all.bin"), form="f32rows", stride=8,
                   note="Inkling decode-route set (23 Nov, results/inkling2-mini-2026-11-22 scripts/mkdec.py): 32 x 512 tokens, "
                        "16 code files + 16 prose documents, every 8th position (2,048). Built to judge the route of 9+ decode "
                        "rows: ink_test tfdec ... R 8 teacher-forces real steps of R rows; logits ... 1 ALL 8 is the row kernels"),
    "fn-r0q": dict(ref_class="fp32-act", model=H("~/models/Qwen3.8-Flash-Next-oQ4e-mtp"), toks=None, host="Mac Studio M5 Ultra 256 GB", form="tail",
                   r0_kind="tail:r0q", r1_kind="tail:r1", P=2048,
                   note="Flash-Next: R0 = the r0q oracle (fn-decode 81f5069: fp32 params, scales and biases, packed "
                        "ints kept, TF32 off); engine arms = qdump dirs"),
    "27b-r0": dict(ref_class="fp32-act", model=H("~/models/Qwen3.8-27B-4bit"), toks=H("~/inference/q27s/tok27/qb.txt"),
                   host="Mac Studio M5 Ultra 512 GB (r0 only) / Mac mini M5 Pro (r0, r1, r1c512; --model ~/models/Qwen3.8-27B-MLX-4bit)",
                   form="tail", r0_kind="tail:r0", r1_kind="tail:r1", P=2048,
                   note="27B R0 (results/q27-single-2026-11-21, 22 Nov: r0job.sh + r0_part.py on a Mac Studio M5 Ultra 512 GB, ckpt "
                        "5ff0eac76f35f56e): ref_dump.py r0 (fp32 dequantized, TF32 off), the 12 qb sequences, tail "
                        "[2048, T); arms = qdump tail dirs. The D16 tile-major verdict (c1 / v8 / c2048) was made on it"),
    # GLM-5.3 (glm53-decode lane, results/glm53-decode-2026-11-22): engine arms are qdump dirs (H 2048, R 1: one-row decode
    # steps over the tail, every scored row on the sparse top-2048 path); wide G=2, l8 G=1. R0 / R1 = glm_ref_tail.py r0
    # (fp32-act, dequantized fp32 layers) / r1 (mlx bf16, fp32 router), layer-streamed on a Mac Studio M5 Ultra 512 GB.
    "glm53-wide": dict(ref_class="fp32-act", model=H("~/models/GLM-5.3-4bit"), toks=H("~/inference/qbase/glm53-toks.txt"),
                       host="Mac Studio M5 Ultra 512 GB", form="tail", P=2048, r0=H("~/inference/qbase/dumps/glm53/wide/r0"),
                       r1=H("~/inference/qbase/dumps/glm53/wide/r1"),
                       note="GLM-5.3 wide (P0 2026-11-20): 12 x 2,560 prose/code/math/chat, tail [2048, 2560)"),
    "glm53-l8": dict(ref_class="fp32-act", model=H("~/models/GLM-5.3-4bit"), toks=H("~/inference/qbase/glm53-long8.txt"),
                     host="Mac Studio M5 Ultra 512 GB", form="tail", P=15872, r0=H("~/inference/qbase/dumps/glm53/long8/r0"),
                     r1=H("~/inference/qbase/dumps/glm53/long8/r1"),
                     note="GLM-5.3 long8 (22 Nov, mk_long8.py): 8 x 16,384 (2 prose, 2 code, math, 2 chat, agent), "
                          "tail [15872, 16384): every row on the sparse path"),
    "qb": dict(ref_class="fp32-act", model=None, toks=None, host="Mac mini M5 Pro / Mac mini M6 32 GB", form="tail", r0_kind="tail:r0",
               r1_kind="tail:r1", P=2048, note="small models' 12 x 512 qb sets (gate.py tokens --set qb); --model/--toks"),
}


# ----------------------------------------------------------------------------------------------------------------------
# rows: which (sequence, position) each row of a dump is, and the true next token

def read_any_tokens(path):
    """'B T' + B lines (ref_logits.py's format), or a plain whitespace list of ids (one sequence)."""
    txt = open(path).read().split("\n")
    head = txt[0].split()
    if len(head) == 2 and len(txt) > 1 and len(txt[1].split()) == int(head[1]):
        return [list(map(int, l.split())) for l in txt[1:1 + int(head[0])]]
    return [[int(x) for x in open(path).read().split()]]


def rows_of(S, seqs):
    """[(seq, pos)] in dump row order for a set definition S."""
    form = S["form"]
    if form == "tail":
        P = S.get("P", 2048)
        return [(b, p) for b, s in enumerate(seqs) for p in range(P, len(s))]
    if "stride" in S:
        k = S["stride"]
        return [(b, p) for b, s in enumerate(seqs) for p in range(k - 1, (len(s) // k) * k, k)]
    if "positions" in S:
        a, e = S["positions"]
        return [(0, p) for p in range(a, e)]
    T = len(seqs[0])
    F = S.get("first_row")
    if F is None:
        F = T - 1 - S.get("n_rows", 576)
    return [(b, p) for b in range(len(seqs)) for p in range(F, T - 1)]


def next_tokens(rows, seqs):
    return np.array([seqs[b][p + 1] if p + 1 < len(seqs[b]) else -1 for b, p in rows], np.int64)


def eot_ids(model):
    """End-of-turn ids: eos_token_id of config.json / generation_config.json (int or list)."""
    ids = set()
    for f in ("config.json", "generation_config.json"):
        p = os.path.join(model or "", f)
        if not os.path.exists(p):
            continue
        c = json.load(open(p))
        for d in (c, c.get("text_config", {})):
            e = d.get("eos_token_id")
            ids |= set(e if isinstance(e, list) else [e] if e is not None else [])
    return sorted(int(i) for i in ids)


# ----------------------------------------------------------------------------------------------------------------------
# adapters: a dump -> float32 logits in row blocks

class Head:
    """Final-layer streams -> logits through the model's fp32 head (the lanes' gate scripts' arithmetic)."""
    def __init__(self, kind, model):
        self.kind, self.model = kind, model
        if kind == "streams_glm5f":  # g5_gate_pos.py: mean of 4 streams, RMSNorm(model.norm), dequantized lm_head
            os.environ["MLX_ENABLE_TF32"] = "0"
            import mlx.core as mx
            self.mx = mx
            idx = json.load(open(os.path.join(model, "model.safetensors.index.json")))["weight_map"]
            cfg = json.load(open(os.path.join(model, "config.json")))
            self.eps = cfg.get("text_config", cfg).get("rms_norm_eps", 1e-5)
            t = lambda n: mx.load(os.path.join(model, idx[n]))[n]
            self.nw = t("language_model.model.norm.weight").astype(mx.float32)
            w, s, z = (t("language_model.lm_head." + k) for k in ("weight", "scales", "biases"))
            D = self.nw.shape[0]
            self.D = D
            self.lm = mx.dequantize(w, s.astype(mx.float32), z.astype(mx.float32), group_size=D // s.shape[1],
                                    bits=w.shape[1] * 32 // D).astype(mx.float32)
            mx.eval(self.lm, self.nw)
        elif kind == "streams_hy4":  # gate_pos.py: hc_head mix, final norm, lm_head (torch fp32)
            import torch
            self.torch = torch
            sys.path.insert(0, H(os.environ.get("HY4_REF_SRC", os.path.join(os.path.dirname(os.path.abspath(__file__)), "refs"))))
            import ref_hy4 as R
            ck = R.Ckpt(model)
            f = lambda n: ck.tensor(n, torch.float32)
            self.fn, self.base = f("model.hc_head.hc_head_fn"), f("model.hc_head.hc_head_base")
            self.sc, self.nw, self.lmw = f("model.hc_head.hc_head_scale"), f("model.norm.weight"), f("lm_head.weight")
            self.D = 3072
        else:
            raise SystemExit(f"positions: unknown head {kind}")

    def __call__(self, x):  # x: float32 [n][4][D]
        if self.kind == "streams_glm5f":
            mx = self.mx
            h = mx.array(x).mean(axis=1)
            h = h * mx.rsqrt((h * h).mean(axis=-1, keepdims=True) + self.eps) * self.nw
            return np.array(h @ self.lm.T)
        t = self.torch
        x = t.from_numpy(np.ascontiguousarray(x))
        flat = x.reshape(x.shape[0], -1)
        mix = (flat @ self.fn.T) * t.rsqrt(flat.square().mean(-1, keepdim=True) + 1e-5)
        pre = t.sigmoid(mix * self.sc + self.base) + 1e-6
        h = (pre.unsqueeze(-1) * x).sum(1)
        return ((h * t.rsqrt(h.square().mean(-1, keepdim=True) + 1e-5) * self.nw) @ self.lmw.T).numpy()


def blocks(S, path, form, rows, head=None, block=256, key=None, sl=None):
    """Yield (row offset, float32 logits [n, V]) over a dump in row order."""
    n = len(rows)
    if form == "npz":
        z = np.load(path, mmap_mode="r")
        a = z[key]
        a = a[0] if a.ndim == 3 else a
        a = a[sl[0]:sl[1]]
        assert len(a) == n, (path, len(a), n)
        for i in range(0, n, block):
            yield i, np.asarray(a[i:i + block], np.float32)
    elif form == "f32rows":
        a = np.fromfile(path, np.float32)
        assert a.size % n == 0, (path, a.size, n)
        a = a.reshape(n, -1)
        for i in range(0, n, block):
            yield i, a[i:i + block]
    elif form == "tail":
        seqs_in = sorted({b for b, _ in rows})
        i = 0
        for b in seqs_in:
            m = sum(1 for bb, _ in rows if bb == b)
            x = criteria.load_logits(path, b, m)
            if x is None:
                raise SystemExit(f"positions: {path} has no sequence {b}")
            for j in range(0, m, block):
                yield i + j, x[j:j + block]
            i += m
    elif form.startswith("streams_"):
        D = head.D
        if path.endswith(".npy"):
            a = np.load(path, mmap_mode="r")
            a = a.reshape(-1, 4, D)
            a = a[[p for _, p in rows]] if len(a) != n else a  # Hy4 refs/arms hold every row [T][4][D]
        else:
            a = np.fromfile(path, np.float32).reshape(-1, 4, D)
            if len(a) != n:  # Hy4 engine dumps: every row of one sequence
                a = a[[p for _, p in rows]]
        assert len(a) == n, (path, len(a), n)
        for i in range(0, n, block):
            yield i, head(np.asarray(a[i:i + block], np.float32))
    else:
        raise SystemExit(f"positions: unknown form {form}")


# ----------------------------------------------------------------------------------------------------------------------
# the pack (R0 as top-K, cached) and scoring

def file_id(path):
    if os.path.isdir(path):
        h = hashlib.sha256()
        for f in sorted(os.listdir(path)):
            if f.endswith((".f32", ".bf16")):
                h.update(f.encode() + refcache.sha256_file(os.path.join(path, f)).encode())
        return h.hexdigest()[:16]
    return refcache.sha256_file(path, 16)


def set_id(S, rows):
    d = {k: S.get(k) for k in ("form", "r0_form", "r0_key", "r0_rows", "positions", "stride", "first_row", "P")}
    d["rows"] = [len(rows), rows[0], rows[-1]]
    return hashlib.sha256(json.dumps(d, sort_keys=True, default=list).encode()).hexdigest()[:8]


def pack_dir(S, name, rows, K):
    cid = refcache.ckpt_id(S["model"]) if S.get("model") and os.path.isdir(S["model"]) else "nockpt"
    return os.path.join(refcache.ROOT, cid, refcache.tokens_id(S["toks"]), f"pos_{name}_{set_id(S, rows)}_K{K}")


def make_pack(S, name, r0, rows, nxt, eot, K=4096, head=None, log=print):
    """R0 -> top-K pack (cached). Returns (dir, pack dict)."""
    d = pack_dir(S, name, rows, K)
    f = os.path.join(d, "pack.npz")
    if os.path.exists(os.path.join(d, "meta.json")):
        return d, dict(np.load(f))
    os.makedirs(d, exist_ok=True)
    n = len(rows)
    idx = np.zeros((n, K), np.int32)
    lp = np.zeros((n, K), np.float32)
    tail, nll0 = np.zeros(n), np.full(n, np.nan)
    form = S.get("r0_form", S["form"])
    for i, x in blocks(S, r0, form, rows, head, key=S.get("r0_key"), sl=S.get("r0_rows")):
        a, b, c = criteria.topk_pack(x, K)
        m = len(x)
        idx[i:i + m], lp[i:i + m], tail[i:i + m] = a, b, c
        full = criteria.logsm(x)
        nx = nxt[i:i + m]
        ok = nx >= 0
        nll0[i:i + m] = np.where(ok, -full[np.arange(m), np.where(ok, nx, 0)], np.nan)
    eotf = np.isin(nxt, eot) | np.isin(idx[:, 0], eot)
    rr = np.array(rows, np.int64)
    np.savez_compressed(f, idx=idx, lp=lp, tail=tail, nll0=nll0, seq=rr[:, 0], pos=rr[:, 1], nxt=nxt, eot=eotf)
    json.dump(dict(set=name, r0=r0, r0_id=file_id(r0), rows=n, K=K, eot_ids=list(map(int, eot)), model=S.get("model"),
                   toks=S["toks"], note=S.get("note", "")), open(os.path.join(d, "meta.json"), "w"), indent=1)
    log(f"positions: packed R0 {r0} -> {d} ({n} rows, K {K}, max tail mass {np.exp(tail).max():.2e})")
    return d, dict(np.load(f))


def score_arm(S, pk, path, rows, head=None, cache=None, form=None):
    """Positions dict (criteria.COLS) of one arm against the pack; cached by (arm sha, pack) in `cache`."""
    cf = None
    if cache:
        os.makedirs(cache, exist_ok=True)
        cf = os.path.join(cache, f"{file_id(path)}-{pk['_id']}.npz")
        if os.path.exists(cf):
            return criteria.load_positions(cf)
    n = len(rows)
    out = {k: np.zeros(n) for k in ("kl", "margin", "nllc")}
    topc = np.zeros(n, np.int64)
    for i, x in blocks(S, path, form or S["form"], rows, head):
        m = len(x)
        sl = slice(i, i + m)
        out["kl"][sl] = criteria.coarse_kl(pk["idx"][sl], pk["lp"][sl], pk["tail"][sl], x)
        tc = x.argmax(axis=1)
        topc[sl] = tc
        # R0's log-prob gap between its top-1 and the arm's top-1 (= the logit gap); outside R0's top K: a lower bound
        hit = pk["idx"][sl] == tc[:, None]
        lp_tc = np.where(hit.any(1), (pk["lp"][sl] * hit).sum(1), pk["lp"][sl][:, -1])
        out["margin"][sl] = pk["lp"][sl][:, 0] - lp_tc
        lc = criteria.logsm(x)
        nx = pk["nxt"][sl]
        ok = nx >= 0
        out["nllc"][sl] = np.where(ok, -lc[np.arange(m), np.where(ok, nx, 0)], np.nan)
    z = dict(seq=pk["unit"], pos=pk["pos"], kl=out["kl"], top0=pk["idx"][:, 0].astype(np.int64), topc=topc,
             margin=out["margin"], nll0=pk["nll0"], nllc=out["nllc"], cos=np.full(n, np.nan))
    if cf:
        np.savez_compressed(cf, **z)
    return z


def units(pk):
    """Bootstrap unit per position: the sequence when >= 8 sequences, else blocks of 64 consecutive positions."""
    s, p = pk["seq"], pk["pos"]
    if len(np.unique(s)) >= 8:
        return s.astype(np.int64)
    return s.astype(np.int64) * 1_000_000 + p // 64


def sub(z, m):
    return {k: (v[m] if isinstance(v, np.ndarray) and v.shape[:1] == m.shape else v) for k, v in z.items()}


def stats(z, tau=None, p1=None):
    kl = z["kl"]
    fl = z["top0"] != z["topc"]
    mat = fl & (z["margin"] > tau) if tau is not None else fl & (p1 >= 0.5)
    return dict(n=int(len(kl)), mean=float(kl.mean()), median=float(np.median(kl)), p99=float(np.percentile(kl, 99)),
                max=float(kl.max()), top1=float(1 - fl.mean()), flips=int(fl.sum()), material=int(mat.sum()))


def run(name, arms, base=None, out=".", K=4096, over=None, log=print):
    """The gate. arms: [(name, path)]. Returns (report text, result dict)."""
    S = dict(SETS[name])
    S.update({k: v for k, v in (over or {}).items() if v})
    if S["form"] == "tail" and not S.get("r0"):
        S["r0"] = refcache.lookup(S["model"], S["toks"], S["r0_kind"])
        if not S["r0"]:
            raise SystemExit(f"positions {name}: no cached {S['r0_kind']} for this model and token set (gate.py refs make)")
        if S.get("r1_kind") and not S.get("r1"):
            S["r1"] = refcache.lookup(S["model"], S["toks"], S["r1_kind"])
    seqs = read_any_tokens(S["toks"])
    rows = rows_of(S, seqs)
    nxt = next_tokens(rows, seqs)
    eot = eot_ids(S.get("model"))
    head = Head(S["form"], S["model"]) if S["form"].startswith("streams_") else None
    d, pk = make_pack(S, name, S["r0"], rows, nxt, eot, K, head, log)
    pk["_id"] = os.path.basename(d)
    pk["unit"] = units(pk)
    p1 = np.exp(pk["lp"][:, 0].astype(np.float64))
    cache = os.path.join(d, "arms")
    r1 = None
    if S.get("r1") and not os.path.exists(S["r1"]):  # a registered R1 not made yet (GLM-5.3 long8): no D10, said so
        log(f"positions {name}: R1 {S['r1']} missing: no D10 verdict, paired CIs only")
        S["r1"] = None
    if S.get("r1"):
        r1 = score_arm(S, pk, S["r1"], rows, head, cache)
    tau = criteria.tau_of(r1) if r1 is not None else None
    eotm = pk["eot"].astype(bool)
    zs = {}
    for an, ap in arms:
        zs[an] = score_arm(S, pk, ap, rows, head, os.path.join(out, "pos-cache"))
    base = base if base in zs else (next(iter(zs)) if zs else None)
    L = [f"## positions {name}: {len(rows)} positions ({len(np.unique(pk['seq']))} sequences), R0:{S.get('ref_class', 'unknown')} {S['r0']}",
         f"pack {d}; end-of-turn ids {eot}: {int(eotm.sum())} end-of-turn positions; bootstrap units "
         f"{'sequences' if len(np.unique(pk['seq'])) >= 8 else 'blocks of 64 positions'}; material flips: "
         + (f"R0 margin > tau = {tau:.4f} (from R1)" if tau is not None else "R0 top-1 p >= 0.5 (no R1)"), "",
         "| arm | positions | KL mean | median | p99 | max | top-1 | flips (material) | EOT: n, KL mean, max | "
         f"d mean KL vs {base} [95%] |", "|---|---|---|---|---|---|---|---|---|---|"]
    res = dict(set=name, ref_class=S.get("ref_class", "unknown"), rows=len(rows), pack=d, eot_positions=int(eotm.sum()), tau=tau, arms={})
    rng = np.random.default_rng(0)
    for an, z in ([("R1", r1)] if r1 is not None else []) + list(zs.items()):
        a = stats(z, tau, p1)
        e = stats(sub(z, eotm), tau, p1[eotm]) if eotm.any() else None
        ne = stats(sub(z, ~eotm), tau, p1[~eotm])
        ci = ""
        if base and an != base and an != "R1":
            dd, lo, hi = criteria.boot(*criteria.pair(z, zs[base], lambda q: q["kl"]), rng)
            a.update(d_mean=float(dd), ci95=[float(lo), float(hi)], vs=base)
            ci = f"{dd:+.5f} [{lo:+.5f}, {hi:+.5f}]"
        a["eot"], a["not_eot"] = e, ne
        if r1 is not None and an != "R1":
            band = criteria.band_stats(r1, [], tau)
            a["d10"] = criteria.to_json(criteria.verdict(z, r1, band, tau))
            r1n, zn = sub(r1, ~eotm), sub(z, ~eotm)
            a["d10_not_eot"] = criteria.to_json(criteria.verdict(zn, r1n, criteria.band_stats(r1n, [], tau), tau))
        res["arms"][an] = a
        et = f"{e['n']}, {e['mean']:.4f}, {e['max']:.3f}" if e else "0"
        L.append(f"| {an} | {a['n']} | {a['mean']:.5f} | {a['median']:.6f} | {a['p99']:.4f} | {a['max']:.3f} | "
                 f"{a['top1'] * 100:.2f}% | {a['flips']} ({a['material']}) | {et} | {ci} |")
    if r1 is not None:
        L += ["", "D10 (criteria.verdict vs R1; all positions | not end-of-turn):", ""]
        for an in zs:
            v, w = res["arms"][an]["d10"], res["arms"][an]["d10_not_eot"]
            fail = lambda q: ", ".join(k for k, ok in q["checks"].items() if not ok) or "-"
            L.append(f"- {an}: {'PASS' if v['pass'] else 'FAIL'} (failing: {fail(v)}) | "
                     f"{'PASS' if w['pass'] else 'FAIL'} (failing: {fail(w)})")
    text = "\n".join(L) + "\n"
    os.makedirs(out, exist_ok=True)
    open(os.path.join(out, f"positions-{name}.md"), "w").write(text)
    json.dump(criteria.to_json(res), open(os.path.join(out, f"positions-{name}.json"), "w"), indent=1)
    return text, res

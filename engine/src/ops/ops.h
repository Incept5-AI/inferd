// Op families for Hy4-flash, shaped like refactor/02-ops-kernels.md §2.4-2.7 (Metal backend; kernels/model/hy4.metal):
//   StepDev     the ragged step's device tables (inferd SeqWork / Spark StepHost fields)
//   Ihc         independent hyper-connections (Mhc's sibling: no Sinkhorn, no comb; pre / post / head)
//   Norm        RMSNorm variants
//   LatentMqa   gated MLA with sinks over one shared 576-wide latent row per token (absorbed), dense / window / list
//   Indexer     KeyPool (r = 4 gated pooling) + IndexScore + TopK (front-packed, ties lowest) over pooled keys
//   MoeOp       sigmoid+bias router, latent routed experts (host-grouped for now), shared expert, combine norm
// Every op allocates its scratch in reserve() only (no allocation inside an encode: residency-set rule, 02 §2.9).
#pragma once
#include <algorithm>
#include <memory>
#include "../core/config.h"
#include "base.h"
#include "gather.h"
#include "ogq.h"
#include "lmqa_decode.h"

namespace ops {

// ---- the ragged step
struct SeqWork {
  int slot = 0;                   // cache slot (block-table row)
  int p0 = 0, n = 0;              // positions [p0, p0 + n) this step
  const std::vector<int>* toks;   // the sequence's ids, at least [0, p0 + n)
  const std::vector<int>* blocks; // paged cache blocks (32 rows each) of this sequence
};
struct StepDev {
  BufRef tok, rseq, rpos, sp0, sn, btab, mask;
  int R = 0, S = 0, bstride = 0, maxR = 0, maxS = 0, max_pos = 0;
  std::vector<int> h_rseq, h_rpos;
  void reserve(OpCtx& c, int rows, int seqs, int blocks_per_seq) {
    maxR = rows, maxS = seqs, bstride = blocks_per_seq;
    tok = c.scratch(rows * 4), rseq = c.scratch(rows * 4), rpos = c.scratch(rows * 4), mask = c.scratch(rows * 4);
    sp0 = c.scratch(seqs * 4), sn = c.scratch(seqs * 4), btab = c.scratch((size_t)seqs * blocks_per_seq * 4);
  }
  // mask[r] = 0 for ids the Engram layers leave out (pad / image / video).
  void fill(const std::vector<SeqWork>& w, int pad_id, int image_id, int video_id) {
    S = (int)w.size();
    R = 0;
    max_pos = 0;
    h_rseq.clear();
    h_rpos.clear();
    for (int s = 0; s < S; s++) {
      auto& q = w[s];
      if (R + q.n > maxR || s >= maxS || (int)q.blocks->size() > bstride) { fprintf(stderr, "step: over capacity\n"); exit(1); }
      if (q.p0 < 0 || q.p0 + q.n > (int)q.blocks->size() * 32) {  // a position past the sequence's blocks would index the
        fprintf(stderr, "step: positions [%d, %d) past the sequence's %zu blocks\n", q.p0, q.p0 + q.n, q.blocks->size());
        exit(1);  // next sequence's block-table row (IDEAS #94)
      }
      sp0.ptr<int>()[s] = q.p0;
      sn.ptr<int>()[s] = q.n;
      for (size_t b = 0; b < q.blocks->size(); b++) btab.ptr<int>()[s * bstride + b] = (*q.blocks)[b];
      for (int i = 0; i < q.n; i++, R++) {
        const int id = (*q.toks)[q.p0 + i];
        tok.ptr<int>()[R] = id;
        rseq.ptr<int>()[R] = s;
        rpos.ptr<int>()[R] = q.p0 + i;
        mask.ptr<int>()[R] = !(id == pad_id || id == image_id || id == video_id);
        h_rseq.push_back(s);
        h_rpos.push_back(q.p0 + i);
      }
      max_pos = std::max(max_pos, q.p0 + q.n - 1);
    }
  }
  HyStep args() const { return HyStep{R, S, bstride, 0}; }
};

// ---- RMSNorm. kind: "fbb" (f32 in, bf16 weight, bf16 out), "bbb", "fbf", "bff", "bbf".
inline void rmsnorm(Enc& e, const char* kind, const BufRef& in, const BufRef& w, const BufRef& out, int R, int D, float eps,
                    int in_stride = 0, int out_stride = 0, const BufRef* in2 = nullptr) {
  char nm[32];
  snprintf(nm, sizeof nm, "hy_rmsnorm_%s", kind);
  HyNorm a{R, D, in_stride ? in_stride : D, out_stride ? out_stride : D, in2 != nullptr, eps};
  e.k(nm).buf(0, in).buf(1, w).buf(2, out).args(3, a).buf(4, in2 ? *in2 : in);
  e.groups(S3(R), S3(256));
}

// ---- Ihc: HYV4FlashHyperConnection (M = 8: pre + post) and HyperHead (M = 4). X [R][4][D] f32.
struct IhcSpec { int D; float eps_norm, eps_hc, mag; };
struct IhcWeights { BufRef fn, base, scale; };
struct Ihc {
  IhcSpec sp;
  BufRef part;        // [rows][16][9] partials for the split path (steps of <= part_rows rows)
  int part_rows = 0;
  void reserve(OpCtx& c, int rows) { part_rows = rows; part = c.scratch((size_t)rows * 16 * 9 * 4); }
  void pre(Enc& e, const BufRef& X, const IhcWeights& w, const BufRef& out, const BufRef& post, int R, int M = 8) const {
    HyHc a{R, sp.D, M, 0, sp.eps_norm, sp.eps_hc, sp.mag, 0};
    if (part.buf && R <= part_rows) {  // decode-shaped: 16 partial threadgroups per row, then a finish per row
      e.k("hy_hcp_part").buf(0, X).buf(1, w.fn).buf(2, part).args(3, a);
      e.groups(S3(16, R), S3(256));
      e.k("hy_hcp_fin").buf(0, X).buf(1, part).buf(2, w.base).buf(3, w.scale).buf(4, out).buf(5, post).args(6, a);
      e.groups(S3(R), S3(256));
      return;
    }
    e.k("hy_hc_pre").buf(0, X).buf(1, w.fn).buf(2, w.base).buf(3, w.scale).buf(4, out).buf(5, post).args(6, a);
    e.groups(S3(R), S3(256));
  }
  // Decode-shaped steps (R <= part_rows, HY_HC_FUSE=1): pre + the RMSNorm after it in two launches (hy_hcp_part or,
  // with a pending post from the previous sublayer (pend_br = its branch output, coefficients in post),
  // hy_hcp_part_post; then hy_hcp_fin_norm -> xn bf16). Bits equal post + pre + rmsnorm "fbb".
  bool fuse = true;
  bool fusable(int R) const { return fuse && part.buf && R <= part_rows; }
  void pre_norm(Enc& e, const BufRef& X, const IhcWeights& w, const BufRef& xn, const BufRef& post, int R,
                const BufRef& nw, float neps, const BufRef* pend_br) const {
    HyHc a{R, sp.D, 8, 0, sp.eps_norm, sp.eps_hc, sp.mag, neps};
    if (pend_br) e.k("hy_hcp_part_post").buf(0, X).buf(1, w.fn).buf(2, part).args(3, a).buf(4, *pend_br).buf(5, post);
    else e.k("hy_hcp_part").buf(0, X).buf(1, w.fn).buf(2, part).args(3, a);
    e.groups(S3(16, R), S3(256));
    e.k("hy_hcp_fin_norm").buf(0, X).buf(1, part).buf(2, w.base).buf(3, w.scale).buf(4, xn).buf(5, post).args(6, a)
        .buf(7, nw);
    e.groups(S3(R), S3(256));
  }
  void post(Enc& e, const BufRef& X, const BufRef& br, const BufRef& post, int R) const {
    HyEw a{R, sp.D, 0, 0, 0};
    e.k("hy_hc_post").buf(0, X).buf(1, br).buf(2, post).args(3, a);
    e.threads(S3(sp.D, R), S3(256));
  }
};

// ---- LatentMqa (02 §2.5): Hy4's gated MLA with sinks, absorbed.
struct LatentSpec {
  int D = 3072, H = 32, qlora = 1024, dn = 192, dr = 64, dv = 256, dl = 512;
  float scale = 1 / 16.f, eps = 1e-5f;
  int width() const { return dl + dr; }
};
struct LatentWeights {
  QW q_a, q_b, kv_a, kv_b, gate, o;
  BufRef q_a_norm, kv_a_norm, post_norm, sinks;
};
struct KeySet {
  int mode = 0, window = 0;  // 0 dense, 1 window, 2 list (sel / selc per row)
  BufRef sel, selc, kcnt;    // kcnt: keys per row for LatentMqaDecode (mode 2)
  int sel_stride = 0;
};
class LatentMqa {
 public:
  LatentSpec sp;  // H = the widest layer's head count at reserve()
  BufRef qa, qr, qb, kva, Q, O, gt, vo, ob;
  int maxR = 0;
  // Decode rows (R < mq_min): ops::LatentMqaDecode (results/lmqa-proto-2026-11-21), one shape per layer kind, built at
  // reserve(). Fixed C per kind (64 for the sparse layers' <= 2,048 keys, 32 for the 512-key window), fp32 path,
  // Invariant policy: a row's bits do not depend on B. HY_LMQA=0: the old hy_lmqa.
  std::unique_ptr<LatentMqaDecode> dec_sp, dec_sw;
  BufRef dscr, zcnt;
  int dec_rows = 0, dec_window = 0, mq_min = 16;
  int amm_min = -1;  // HY_ABS_MM (read at the first attend; a bench may set it)
  int seq_rows = -1;  // set per step by the model: largest rows of one sequence (-1: use R)
  int idx_group_topk = 512;  // the sparse layers' key list: <= 4 x group_topk keys (dense rows: <= 4 x group_topk too)
  void reserve_decode(OpCtx& c, int Hs, int Hw, int window, int max_sparse_keys) {
    // Every row count on LatentMqaDecode by default (prefill too: 16k prefill 1,070 -> 1,197 tok/s, 21 Nov hold X), so a
    // prefill row has the same bits as the same row decoded; HY_MQ_MIN=16 restores the prefill MQA kernels (hy_lmqa_mq*).
    mq_min = getenv("HY_MQ_MIN") ? atoi(getenv("HY_MQ_MIN")) : (1 << 30);
    if (!knob::on(KN::HY_LMQA)) return;
    dec_rows = std::min(maxR, mq_min - 1);  // scratch: rows x H x chunks x 2 KiB (~2.2 GB at 1,028 rows)
    dec_window = window;
    LmqaShape s;
    s.DK = sp.width(), s.DV = sp.dl, s.q_f32 = true, s.out_f32 = true, s.sinks = true, s.scale = sp.scale;
    s.H = Hs, s.window = 0, s.grp = 4, s.C = 64;
    dec_sp = std::make_unique<LatentMqaDecode>(c.g, s);
    s.H = Hw, s.window = window, s.grp = 1, s.C = 32;
    dec_sw = std::make_unique<LatentMqaDecode>(c.g, s);
    const size_t n = std::max(dec_sp->plan(dec_rows, max_sparse_keys).scratch_bytes, dec_sw->plan(dec_rows, window).scratch_bytes);
    dscr = c.scratch(n);
    zcnt = c.scratch((size_t)maxR * 4);
    memset(zcnt.ptr<char>(), 0, (size_t)maxR * 4);
  }
  void reserve(OpCtx& c, int rows, int Hmax) {
    maxR = rows;
    const size_t R = rows;
    qa = c.scratch(R * sp.qlora * 2), qr = c.scratch(R * sp.qlora * 2);
    qb = c.scratch(R * Hmax * (sp.dn + sp.dr) * 2), kva = c.scratch(R * sp.width() * 2);
    Q = c.scratch(R * Hmax * sp.width() * 4), O = c.scratch(R * Hmax * sp.dl * 4);
    gt = c.scratch(R * Hmax * sp.dv * 2), vo = c.scratch(R * Hmax * sp.dv * 2), ob = c.scratch(R * sp.D * 2);
  }
  HyMla args(int R, int H, const KeySet& ks, float scale_or_eps) const {
    return HyMla{R, H, sp.dn, sp.dr, sp.dv, sp.dl, ks.mode, ks.window, ks.sel_stride, 0, scale_or_eps};
  }
  // Projections from the normed input xn [R][D]: q_resid (qr, also the indexer's input), q, latent row source, gate.
  void project(Gpu& g, Enc& e, const BufRef& xn, const LatentWeights& w, int R) {
    if (qmvm_ok(w.q_a.q, R) && qmvm_ok(w.kv_a.q, R) && qmvm_ok(w.gate.q, R) && w.q_a.q.bits == w.kv_a.q.bits &&
        w.q_a.q.bits == w.gate.q.bits) {  // the three siblings on xn in one launch
      mm_multi(e, xn, {{&w.q_a.q, qa}, {&w.kv_a.q, kva}, {&w.gate.q, gt}}, R);
      rmsnorm(e, "bbb", qa, w.q_a_norm, qr, R, sp.qlora, sp.eps);
      mm(g, e, qr, w.q_b.q, qb, R);
      return;
    }
    mm(g, e, xn, w.q_a.q, qa, R);
    rmsnorm(e, "bbb", qa, w.q_a_norm, qr, R, sp.qlora, sp.eps);
    mm(g, e, qr, w.q_b.q, qb, R);
    mm(g, e, xn, w.kv_a.q, kva, R);
    mm(g, e, xn, w.gate.q, gt, R);
  }
  // Latent rows of this step into the paged cache [rows][576] bf16 (normed latent + roped key).
  void write(Enc& e, const BufRef& cache, const LatentWeights& w, const StepDev& st, const BufRef& inv, int H) {
    KeySet none;
    HyMla a = args(st.R, H, none, sp.eps);
    HyStep sa = st.args();
    e.k("hy_kv_write").buf(0, kva).buf(1, w.kv_a_norm).buf(2, cache).buf(3, st.rseq).buf(4, st.rpos).buf(5, st.btab)
        .buf(6, inv).args(7, a).args(8, sa);
    e.groups(S3(st.R), S3(256));
  }
  // Attention over the cache for every row, then the value un-absorb, gate, o_proj and post_proj_norm -> out [R][D] bf16.
  void attend(Gpu& g, Enc& e, const BufRef& cache, const LatentWeights& w, const StepDev& st, const KeySet& ks,
              const BufRef& inv, int H, const BufRef& out) {
    const int R = st.R;
    HyMla a = args(R, H, ks, sp.scale);
    HyStep sa = st.args();
    static const bool qa4 = knob::on(KN::HY_QABS4);
    const bool use4 = qa4 && R < mq_min && sp.dl == 512 && sp.dn % 4 == 0;
    if (amm_min < 0) amm_min = knob::i(KN::HY_ABS_MM, 16);  // tiled fp32 GEMM absorbs from this many rows (0 off)
    // seq_rows >= 0 (Hy4 HY_PF_SEQ): the step's largest row count of one sequence decides "prefill-sized", not R, so a
    // decode step of any B keeps the decode kernels (a row's bits as at B = 1).
    const int Rs = seq_rows >= 0 ? seq_rows : R;
    // prefill-sized: hy_v_gate8, 8 rows per threadgroup (kv_b decoded once per 8 rows). It adds a word's 8 products
    // before accumulating, hy_v_gate2 accumulates each product: other bits. Keyed on Rs like the absorbs, or a decode
    // step of 16+ rows (HY_PF_SEQ: no absorb GEMM) took it and its rows lost their B <= 15 bits (a7, 23 Nov: #51).
    const bool blk = Rs >= 16;
    const bool amm = amm_min > 0 && Rs >= amm_min && sp.dl == 512 && sp.dn % 32 == 0 && sp.dv % 32 == 0;
    if (amm) {
      e.k("hy_absorb_mm_q").buf(0, qb).buf(1, w.kv_b.q.wq).buf(2, w.kv_b.q.s).buf(3, w.kv_b.q.b).buf(4, Q).buf(5, gt)
          .buf(6, vo).args(7, a);
      e.groups(S3(sp.dl / 32, (R + 31) / 32, H), S3(128));
      e.k("hy_q_rope").buf(0, qb).buf(1, Q).buf(2, st.rpos).buf(3, inv).args(4, a);
      e.threads(S3(sp.dr / 2, H, R), S3(32, 1, 1));
    } else {
      e.k(use4 ? "hy_q_absorb4" : "hy_q_absorb2").buf(0, qb).buf(1, w.kv_b.q.wq).buf(2, w.kv_b.q.s).buf(3, w.kv_b.q.b)
          .buf(4, Q).buf(5, st.rpos).buf(6, inv).args(7, a);
      e.groups(S3(H, R), S3(use4 ? 256 : 64));  // (hy_q_absorb8, 8 rows a threadgroup, measured slower: 64 accumulators)
    }
    // Prefill-sized steps: one threadgroup per row for all heads (keys read once per row); decode: LatentMqaDecode
    // (split-K over keys, all heads per key block), or with HY_LMQA=0 the old one-threadgroup-per-(head, row) kernel.
    const bool mq = R >= mq_min && H % 32 == 0 && H <= 64 && sp.width() == 576 && ks.mode != 0;
    LatentMqaDecode* dk = ks.mode == 2 ? dec_sp.get() : ks.mode == 1 ? dec_sw.get() : nullptr;
    if (!mq && dk && R <= dec_rows && dk->sh.H == H && (ks.mode != 1 || ks.window == dec_window)) {
      const int maxk = ks.mode == 2 ? std::min(st.max_pos + 1, 4 * idx_group_topk) : std::min(st.max_pos + 1, ks.window);
      LmqaPlan p = dk->plan(R, maxk);
      if (seq_rows >= 0 && R >= dk->route.big_min && seq_rows < dk->route.big_min) {  // decode-shaped: the decode chunk
        const int bm = dk->route.big_min;
        dk->route.big_min = 1 << 30;
        p = dk->plan(R, maxk);
        dk->route.big_min = bm;
      }
      LmqaIO io;
      io.q = Q, io.q_rs = H * sp.width(), io.q_hs = sp.width();
      io.cache_a = cache, io.bt_a = st.btab, io.bs_a = st.bstride;
      io.cache_b = cache, io.bt_b = st.btab, io.bs_b = st.bstride;
      io.list = ks.mode == 2 ? ks.sel : zcnt, io.count = ks.mode == 2 ? ks.kcnt : zcnt;
      io.list_stride = ks.mode == 2 ? ks.sel_stride : 1;
      io.row_seq = st.rseq, io.row_pos = st.rpos, io.sinks = w.sinks;
      io.out = O, io.o_rs = H * sp.dl, io.o_hs = sp.dl, io.scratch = dscr;
      dk->encode(e, p, io);
    } else {
      e.k(mq ? (H == 32 ? "hy_lmqa_mq1" : "hy_lmqa_mq2") : "hy_lmqa").buf(0, Q).buf(1, cache).buf(2, O).buf(3, w.sinks)
          .buf(4, st.rseq).buf(5, st.rpos).buf(6, st.btab)
          .buf(7, ks.mode == 2 ? ks.sel : st.rpos).buf(8, ks.mode == 2 ? ks.selc : st.rpos).args(9, a).args(10, sa);
      if (mq) e.groups(S3(R), S3(1024));
      else e.groups(S3(H, R), S3(256));
    }
    if (amm) {
      e.k("hy_absorb_mm_v").buf(0, O).buf(1, w.kv_b.q.wq).buf(2, w.kv_b.q.s).buf(3, w.kv_b.q.b).buf(4, Q).buf(5, gt)
          .buf(6, vo).args(7, a);
      e.groups(S3(sp.dv / 32, (R + 31) / 32, H), S3(128));
    } else {
      e.k(blk ? "hy_v_gate8" : "hy_v_gate2").buf(0, O).buf(1, w.kv_b.q.wq).buf(2, w.kv_b.q.s).buf(3, w.kv_b.q.b)
          .buf(4, gt).buf(5, vo).args(6, a);
      e.groups(S3(H, blk ? (R + 7) / 8 : R), S3(256));
    }
    mm(g, e, vo, w.o.q, ob, R);
    rmsnorm(e, "bbb", ob, w.post_norm, out, R, sp.D, sp.eps);
  }
};

// ---- Indexer (02 §2.6): KeyPool + IndexScore + TopK, Hy4's compressed indexer (HYV4FlashCompressedIndexer).
struct IndexSpec {
  int H = 16, Dh = 128, rope = 64, ratio = 4, group_topk = 512, candidate_topk = 2048;
  float eps = 1e-5f;
  float wscale() const { return 1.f / sqrtf((float)H) / sqrtf((float)Dh); }
};
struct IndexWeights {
  QW q, w, k;                    // query_projection (q_lora -> H*Dh), head_weight_projection (D -> H), token_key_projection
  BufRef tk_norm;                // token_key_norm (bf16)
  BufRef Wv, Wg, ape, key_norm;  // f32: key_value_projection, key_gate_projection [Dh][Dh], intra_group_ape [4][Dh], key_norm
};
class Indexer {
 public:
  IndexSpec sp;
  BufRef tkr, iq, iqr, iw, sc, sel, selc, kcnt;
  int maxR = 0, Gs = 0;
  bool f32 = false;  // HY_IDX_F32: q projection, head weights and token keys in fp32 (as the reference)
  void reserve(OpCtx& c, int rows, int max_ctx) {
    maxR = rows;
    Gs = max_ctx / sp.ratio + 1;
    const size_t R = rows;
    f32 = knob::on(KN::HY_IDX_F32);
    tkr = c.scratch(R * sp.Dh * 4), iq = c.scratch(R * sp.H * sp.Dh * 4), iqr = c.scratch(R * sp.H * sp.Dh * 4);
    iw = c.scratch(R * sp.H * 4), sc = c.scratch(R * Gs * 4);
    sel = c.scratch(R * sp.group_topk * 4), selc = c.scratch(R * 4), kcnt = c.scratch(R * 4);
  }
  HyIdx args(int R, int S) const {
    return HyIdx{R, S, sp.H, sp.Dh, sp.rope, Gs, sp.group_topk - 1, sp.group_topk, sp.wscale(), sp.eps};
  }
  // Token keys of this step into tk [rows][128] f32 (paged like the latents), then the groups they complete pooled
  // into gk [groups][128] f32 (8 groups per block).
  void keys(Gpu& g, Enc& e, const BufRef& xn, const IndexWeights& w, const BufRef& tk, const BufRef& gk, const StepDev& st,
            const BufRef& inv, int max_rows_per_seq) {
    HyIdx a = args(st.R, st.S);
    HyStep sa = st.args();
    if (f32) mm_f32(e, xn, w.k.q, tkr, st.R);
    else mm(g, e, xn, w.k.q, tkr, st.R);
    e.k(f32 ? "hy_tk_write_f" : "hy_tk_write").buf(0, tkr).buf(1, w.tk_norm).buf(2, tk).buf(3, st.rseq).buf(4, st.rpos).buf(5, st.btab).args(6, a).args(7, sa);
    e.groups(S3(st.R), S3(128));
    e.k("hy_pool").buf(0, tk).buf(1, w.Wv).buf(2, w.Wg).buf(3, w.ape).buf(4, w.key_norm).buf(5, gk).buf(6, st.sp0)
        .buf(7, st.sn).buf(8, st.btab).buf(9, inv).args(10, a).args(11, sa);
    e.groups(S3(max_rows_per_seq / 4 + 2, st.S), S3(128));
  }
  // Group selection for every row (selc[r] = -1: dense). qr = q_resid [R][q_lora] bf16, xn [R][D] bf16.
  KeySet select(Gpu& g, Enc& e, const BufRef& qr, const BufRef& xn, const IndexWeights& w, const BufRef& gk,
                const StepDev& st, const BufRef& inv) {
    HyIdx a = args(st.R, st.S);
    HyStep sa = st.args();
    static const bool force_dense = getenv("HY_FORCE_DENSE") && atoi(getenv("HY_FORCE_DENSE"));  // debug only
    if (force_dense) { KeySet d; d.mode = 0; return d; }
    if (st.max_pos >= sp.candidate_topk) {  // some row has more than group_topk - 1 closed groups
      if (f32) mm_f32(e, qr, w.q.q, iq, st.R), mm_f32(e, xn, w.w.q, iw, st.R);
      else mm(g, e, qr, w.q.q, iq, st.R), mm(g, e, xn, w.w.q, iw, st.R);
      e.k(f32 ? "hy_iq_rope_f" : "hy_iq_rope").buf(0, iq).buf(1, iqr).buf(2, st.rpos).buf(3, inv).args(4, a);
      e.threads(S3(sp.Dh, sp.H, st.R), S3(128));
      e.k(f32 ? "hy_idx_score_f" : "hy_idx_score").buf(0, iqr).buf(1, iw).buf(2, gk).buf(3, sc).buf(4, st.rseq).buf(5, st.rpos).buf(6, st.btab)
          .args(7, a).args(8, sa);
      e.threads(S3(std::min(Gs, st.max_pos / sp.ratio + 1), st.R), S3(256));
    }
    e.k("hy_idx_top").buf(0, sc).buf(1, sel).buf(2, selc).buf(3, st.rpos).args(4, a).buf(5, kcnt);
    e.groups(S3(st.R), S3(1024));
    KeySet ks;
    ks.mode = 2, ks.sel = sel, ks.selc = selc, ks.kcnt = kcnt, ks.sel_stride = sp.group_topk;
    return ks;
  }
};

// ---- MoeOp (02 §2.4): Hy4's LatentMoE. Router on the full width (sigmoid + bias, top 16, renormalised, x 3.998);
// routed experts on the 1536-wide latent between routed_expert_down_proj and routed_expert_up_proj, clamped SwiGLU;
// shared expert on the full width (plain SwiGLU); combine_output_norm over routed + shared.
// First cut: experts grouped on the host (one sync per step), MLX qmm per expert; GPU-sorted path later (P23).
struct MoeSpec { int D = 3072, E = 512, K = 16, I = 1536, L = 1536; float scale = 3.998f, limit = 10.f, eps = 1e-5f; };
struct MoeWeights {
  BufRef router, bias;                // bf16 [E][D], f32 [E]
  QW gu, dn;                          // experts [E][2I][L], [E][L][I]
  QW sh_g, sh_u, sh_d, lat_dn, lat_up;
  BufRef norm;
};
class MoeOp {
 public:
  MoeSpec sp;
  BufRef rlog, ridx, rw, sg, su, sa, sh, lin, acc, accb, ro, rows, wts, xg, gug, act, yg;
  int maxR = 0;
  void reserve(OpCtx& c, int rows_) {
    maxR = rows_;
    const size_t R = rows_, P = R * sp.K;
    ridx = c.scratch(P * 4), rw = c.scratch(P * 4), rlog = c.scratch(R * sp.E * 4);
    sg = c.scratch(R * sp.I * 2), su = c.scratch(R * sp.I * 2), sa = c.scratch(R * sp.I * 2), sh = c.scratch(R * sp.D * 2);
    lin = c.scratch(R * sp.L * 2), acc = c.scratch(R * sp.L * 4), accb = c.scratch(R * sp.L * 2), ro = c.scratch(R * sp.D * 2);
    rows = c.scratch(P * 4), wts = c.scratch(P * 4), xg = c.scratch(P * sp.L * 2), gug = c.scratch(P * 2 * sp.I * 2);
    act = c.scratch(P * sp.I * 2), yg = c.scratch(P * sp.L * 2);
  }
  // Part 1 (one command buffer): router, shared expert, latent down projection.
  void route(Gpu& g, Enc& e, const BufRef& xn, const MoeWeights& w, int R) {
    HyMoe a{R, sp.D, sp.E, sp.K, sp.I, 0, 0, 0, sp.scale, sp.limit};
    const int rmm = rlog_mm;  // tiled fp32 GEMM router from this many rows (0 off)
    if (rmm > 0 && R >= rmm && sp.D % 32 == 0 && sp.E % 32 == 0) {
      e.k("hy_rlog_mm").buf(0, xn).buf(1, w.router).buf(2, rlog).args(3, a);
      e.groups(S3(sp.E / 32, (R + 31) / 32), S3(128));
    } else {
      e.k("hy_rlog").buf(0, xn).buf(1, w.router).buf(2, rlog).args(3, a);
      e.groups(S3((sp.E + 7) / 8, R), S3(256));
    }
    e.k("hy_rsel").buf(0, rlog).buf(1, w.bias).buf(2, ridx).buf(3, rw).args(4, a);
    e.groups(S3(R), S3(256));
    mm(g, e, xn, w.sh_g.q, sg, R);
    mm(g, e, xn, w.sh_u.q, su, R);
    HyEw s{R, sp.I, 0, 0, 0.f};
    e.k("hy_swiglu").buf(0, sg).buf(1, su).buf(2, sa).args(3, s);
    e.threads(S3(sp.I, R), S3(256));
    mm(g, e, sa, w.sh_d.q, sh, R);
    mm(g, e, xn, w.lat_dn.q, lin, R);
  }
  // Decode steps (R <= 8): the whole MoE in one command buffer, experts planned on the GPU (no host sync).
  BufRef plan;
  static constexpr int kGpuRows = 8;
  void reserve_gpu(OpCtx& c) { plan = c.scratch((size_t)(1 + 2 * kGpuRows * sp.K + kGpuRows * sp.K * kGpuRows) * 4); }
  void experts_gpu(Gpu& g, Enc& e, const MoeWeights& w, int R, const BufRef& out) {
    HyMoe a{R, sp.L, sp.E, sp.K, sp.I, sp.L, 0, 0, sp.scale, sp.limit};
    e.k("hy_xm_plan").buf(0, ridx).buf(1, plan).args(2, a);
    e.groups(S3(1), S3(256));
    e.k("hy_xm_gu").buf(0, lin).buf(1, plan).buf(2, w.gu.q.wq).buf(3, w.gu.q.s).buf(4, w.gu.q.b).buf(5, act).args(6, a);
    e.groups(S3(sp.I / 8, R * sp.K), S3(256));
    e.k("hy_xm_dn").buf(0, act).buf(1, plan).buf(2, w.dn.q.wq).buf(3, w.dn.q.s).buf(4, w.dn.q.b).buf(5, yg).args(6, a);
    e.groups(S3(sp.L / 8, R * sp.K), S3(256));
    e.k("hy_xm_comb").buf(0, yg).buf(1, rw).buf(2, accb).args(3, a);
    e.threads(S3(sp.L, R), S3(256));
    mm(g, e, accb, w.lat_up.q, ro, R);
    rmsnorm(e, "bbb", ro, w.norm, out, R, sp.D, sp.eps, 0, 0, &sh);
  }
  // Steps of > 8 rows: rows sorted by expert on the GPU (main's moe_sort / moe_gather, kernels/moe/moe.metal), MLX's gathered
  // NAX qmm (kernels/moe/mlx_gather.metal: each expert's weights once per row tile), one command buffer, no host sync.
  // (glm5flash c11ffc2 did the same for GLM-5.3-Flash.)
  BufRef moffs, mperm, minv;
  void reserve_sorted(OpCtx& c) {
    moffs = c.scratch((size_t)sp.E * 4 + 16), mperm = c.scratch((size_t)maxR * sp.K * 4), minv = c.scratch((size_t)maxR * sp.K * 4);
    if (ogq_level() > 0) {  // MOE_OGQ: tile lists (gate / up, down), counts, sorted row -> token row
      const int RK = maxR * sp.K;
      ot0 = c.scratch(ogq_list_bytes(RK, sp.E)), ot1 = c.scratch(ogq_list_bytes(RK, sp.E)), oc = c.scratch(16),
      orm = c.scratch((size_t)RK * 4);
    }
  }
  // MOE_OGQ (ogq-all, 26 Nov; default 2 here, identical bits): 1 = the routed experts' gate/up and down on omg_gqmm (src/ops/ogq.h),
  // 2 = also gate/up from the token rows in place (no moe_gather). Same bits as mlx_gqmm.
  static int ogq_level() { static const int v = [] { const int v = knob::i(KN::MOE_OGQ, 2); fprintf(stderr, "inferd: MOE_OGQ=%d (%s): %s routed experts %s\n", v, knob::set(KN::MOE_OGQ) ? "set explicitly" : "default", "Hy4", v == 2 ? "on omg_gqmm, gate/up from the token rows in place" : v == 1 ? "on omg_gqmm" : "on MLX's gathered qmm (off)"); return v; }(); return v; }
  BufRef ot0, ot1, oc, orm;
  void gqmm(Gpu& g, Enc& e, const BufRef& A, const QW& W, const BufRef& C, int R) {
    if (!g.nax) return gqmm_sg(g, e, A, W.q.wq, W.q.s, W.q.b, moffs, C, R, W.q.N, W.q.K, W.E, W.q.bits);  // M1-M4
    const int bm = R / W.E >= 16 ? 64 : 16;
    char nm[40];
    snprintf(nm, sizeof nm, "mlx_gqmm_b%d_bm%d", W.q.bits, bm);
    e.k(g.pso_fc(nm, {{40, false}, {200, false}, {201, W.q.N % 64 == 0}, {202, W.q.K % 64 == 0}}))
        .buf(0, A).buf(1, W.q.wq).buf(2, W.q.s).buf(3, W.q.b).buf(4, moffs).buf(5, C).args(6, R).args(7, W.q.N)
        .args(8, W.q.K).args(9, W.E);
    const int tiles = (R + bm - 1) / bm + std::min(W.E, R);
    e.groups(S3((W.q.N + 63) / 64, tiles), S3(bm == 64 ? 128 : 64));
  }
  void experts_sorted(Gpu& g, Enc& e, const MoeWeights& w, int R, const BufRef& out) {
    const int RK = R * sp.K;
    struct { int R, E; } sa{RK, sp.E};
    e.k("moe_sort").buf(0, ridx).buf(1, moffs).buf(2, mperm).buf(3, minv).args(4, sa);
    e.groups(S3(1), S3(1024));
    struct { int K, div; } ga{sp.L, sp.K};
    const bool og = ot0.buf && ogq_shape_ok(g.nax, w.gu.q.bits, w.gu.q.N, w.gu.q.K, sp.E, w.gu.q.flipped) &&
                    ogq_shape_ok(g.nax, w.dn.q.bits, w.dn.q.N, w.dn.q.K, sp.E, w.dn.q.flipped) && w.gu.f.group == 64 &&
                    w.dn.f.group == 64;
    const bool og_map = og && ogq_level() >= 2;
    const OgqPlan pgu = ogq_plan(RK, sp.E, w.gu.q.K), pdn = ogq_plan(RK, sp.E, w.dn.q.K);
    if (og) {
      ogq_tiles(e, moffs, mperm, ot0, oc, orm, RK, sp.E, pgu.bm, og_map ? sp.K : 0);
      ogq_tiles(e, moffs, mperm, ot1, oc.at(4), orm, RK, sp.E, pdn.bm, 0);
    }
    if (!og_map) {
      e.k("moe_gather").buf(0, lin).buf(1, mperm).buf(2, xg).args(3, ga);
      e.threads(S3(sp.L, RK), S3(256));
    }
    if (og) ogq_gemm(e, pgu, og_map ? lin : xg, w.gu.q.wq, w.gu.q.s, w.gu.q.b, ot0, oc, orm, gug, RK, sp.E, w.gu.q.N, w.gu.q.K, og_map);
    else gqmm(g, e, xg, w.gu, gug, RK);
    HyEw s{RK, sp.I, 0, 2 * sp.I, sp.limit};
    e.k("hy_swiglu").buf(0, gug).buf(1, gug).buf(2, act).args(3, s);
    e.threads(S3(sp.I, RK), S3(256));
    if (og) ogq_gemm(e, pdn, act, w.dn.q.wq, w.dn.q.s, w.dn.q.b, ot1, oc.at(4), orm, yg, RK, sp.E, w.dn.q.N, w.dn.q.K, false);
    else gqmm(g, e, act, w.dn, yg, RK);
    HyMoe a{R, sp.L, sp.E, sp.K, sp.I, sp.L, 0, 0, sp.scale, sp.limit};
    e.k("hy_comb_sorted").buf(0, yg).buf(1, rw).buf(2, minv).buf(3, accb).args(4, a);
    e.threads(S3(sp.L, R), S3(256));
    mm(g, e, accb, w.lat_up.q, ro, R);
    rmsnorm(e, "bbb", ro, w.norm, out, R, sp.D, sp.eps, 0, 0, &sh);
  }
  // Decode steps (R <= 8), the decodek kernels (kernels/moe/moe_m1.metal, results/decodek-proto-2026-11-21, "new-rr"):
  // latent down projection (qmv), m1_logits (router, each router row read once for all rows), m1_route2 (rank-form
  // top-k = hy_rsel's picks and weights), m1_gu (routed gate/up on the latent + the shared expert's gate/up on the full
  // width, one launch), m1_dn (routed + shared down), m1_comb_hy4 (bf16 latent combine in pick order), up projection,
  // combine norm (+ shared). Exact class: fp32 sums in a fixed order, the old chain's bf16 rounding points; a row's
  // bits do not depend on B. Shapes: gu / dn 1 simdgroup x 2 rows, router split 2 (the prototype's measured best).
  BufRef rsg, ctr;
  bool m1 = false;
  // Mid-M (hy4-scale, 22 Nov): the m1 path up to m1_max rows (HY_M1_MAX; pick slots work at any R, the logits run 16
  // rows a launch past 8); sh_rows > 1 (HY_M1_SH): one shared-expert slot per sh rows (each slot reads the shared weights
  // once for its rows; dot2 / dot1 accumulate each row alone, so a row's bits do not change). rlog_mm: HY_RLOG_MM.
  int m1_max = 8, sh_rows = 1, rlog_mm = 16, m1_cap = 1 << 30;  // m1_cap: per-step limit set by the model (as qmvm_cfg.cap)
  struct M1Args { int R, umax; float scale, rlim, slim; int pad; };
  struct M1Comb { int R, D; };
  void reserve_m1(OpCtx& c, const MoeWeights* any) {
    m1 = knob::on(KN::HY_M1) && sp.D == 3072 && sp.E == 512 && sp.K == 16 && sp.I == 1536 && sp.L == 1536;
    m1_max = knob::i(KN::HY_M1_MAX, 64), sh_rows = knob::i(KN::HY_M1_SH, 1), rlog_mm = knob::i(KN::HY_RLOG_MM, 16);
    rsg = c.scratch((size_t)maxR * 4), ctr = c.scratch(16);
    memset(ctr.ptr<char>(), 0, 16);
    (void)any;
  }
  bool m1_ok(const MoeWeights& w, int R) const {
    return m1 && R <= std::min({m1_max, m1_cap, maxR}) && w.gu.q.bits == 4 && w.dn.q.bits == 4 && w.sh_g.q.bits == 4 && w.sh_u.q.bits == 4 &&
           w.sh_d.q.bits == 4 && w.gu.f.group == 64 && w.dn.f.group == 64 && w.sh_g.f.group == 64 &&
           w.sh_u.f.group == 64 && w.sh_d.f.group == 64;
  }
  void decode_m1(Gpu& g, Enc& e, const BufRef& xn, const MoeWeights& w, int R, const BufRef& out) {
    mm(g, e, xn, w.lat_dn.q, lin, R);
    const M1Args a{R, std::min(sp.E, R * sp.K), sp.scale, sp.limit, INFINITY, 0};
    char nm[40];
    for (int r0 = 0; r0 < R; r0 += 16) {  // a logit's sum does not depend on MAXB or on the other rows
      const int n = std::min(16, R - r0), mb = n <= 1 ? 1 : n <= 2 ? 2 : n <= 4 ? 4 : n <= 8 ? 8 : 16;
      const M1Args ac{n, std::min(sp.E, n * sp.K), sp.scale, sp.limit, INFINITY, 0};
      snprintf(nm, sizeof nm, "m1_logits_hy4_s2_b%d", mb);
      e.k(nm).buf(0, xn.at((size_t)r0 * sp.D * 2)).buf(1, w.router).buf(2, w.router).buf(3, w.router)
          .buf(4, rlog.at((size_t)r0 * sp.E * 4)).buf(5, w.bias).buf(6, ctr).buf(7, ridx).buf(8, rw).buf(9, rsg).buf(10, ctr)
          .args(11, ac);
      e.groups(S3((sp.E + 3) / 4), S3(256));
    }
    // shared-expert slots after the R * K pick slots: one per row (sh 1), or one per sh rows
    const int sslots = sh_rows > 1 ? (R + sh_rows - 1) / sh_rows : R;
    e.k("m1_route2_hy4").buf(0, rlog).buf(1, w.bias).buf(2, ridx).buf(3, rw).buf(4, rsg).args(5, a);
    e.groups(S3(R), S3(256));
    const size_t urow = (size_t)sp.I * (sp.L * 4 / 8), us = (size_t)sp.I * (sp.L / 64) * 2;  // up half of [2I][L]
    if (sh_rows > 1) snprintf(nm, sizeof nm, "m1_gu_hy4_n1_r2_b1_pxm%d", sh_rows);
    e.k(sh_rows > 1 ? nm : "m1_gu_hy4_n1_r2_b1_px").buf(0, lin).buf(1, xn).buf(2, w.gu.q.wq).buf(3, w.gu.q.s).buf(4, w.gu.q.b)
        .buf(5, w.gu.q.wq.at(urow)).buf(6, w.gu.q.s.at(us)).buf(7, w.gu.q.b.at(us))
        .buf(8, w.sh_g.q.wq).buf(9, w.sh_g.q.s).buf(10, w.sh_g.q.b).buf(11, w.sh_u.q.wq).buf(12, w.sh_u.q.s)
        .buf(13, w.sh_u.q.b).buf(14, rlog).buf(15, w.bias).buf(16, ctr).buf(17, ridx).buf(18, rw).buf(19, rsg)
        .buf(20, act).buf(21, sa).args(22, a);
    e.groups(S3((std::max(sp.I, sp.I) + 1) / 2, R * sp.K + sslots), S3(32));
    if (sh_rows > 1) snprintf(nm, sizeof nm, "m1_dn_hy4_n1_r2_b1_pkm%d", sh_rows);
    e.k(sh_rows > 1 ? nm : "m1_dn_hy4_n1_r2_b1_pk").buf(0, act).buf(1, sa).buf(2, w.dn.q.wq).buf(3, w.dn.q.s).buf(4, w.dn.q.b)
        .buf(5, w.sh_d.q.wq).buf(6, w.sh_d.q.s).buf(7, w.sh_d.q.b).buf(8, ctr).buf(9, ridx).buf(10, yg).buf(11, sh)
        .args(12, a);
    e.groups(S3((std::max(sp.L, sp.D) + 1) / 2, R * sp.K + sslots), S3(32));
    const M1Comb ca{R, sp.L};
    e.k("m1_comb_hy4").buf(0, accb).buf(1, yg).buf(2, rw).args(3, ca);
    e.threads(S3(sp.L, R), S3(256));
    mm(g, e, accb, w.lat_up.q, ro, R);
    rmsnorm(e, "bbb", ro, w.norm, out, R, sp.D, sp.eps, 0, 0, &sh);
  }
  // Part 2 (after the host has read ridx / rw): routed experts, up projection, combine norm -> out [R][D] bf16.
  void experts(Gpu& g, Enc& e, const MoeWeights& w, int R, const BufRef& out) {
    std::vector<std::vector<std::pair<int, float>>> by(sp.E);
    for (int t = 0; t < R; t++)
      for (int k = 0; k < sp.K; k++) by[ridx.ptr<int>()[t * sp.K + k]].push_back({t, rw.ptr<float>()[t * sp.K + k]});
    HyEw z{0, 0, R * sp.L, 0, 0};
    e.k("hy_zero").buf(0, acc).args(1, z);
    e.threads(S3(R * sp.L), S3(256));
    size_t off = 0;
    for (int x = 0; x < sp.E; x++) {
      const int n = (int)by[x].size();
      if (!n) continue;
      for (int i = 0; i < n; i++) { rows.ptr<int>()[off + i] = by[x][i].first; wts.ptr<float>()[off + i] = by[x][i].second; }
      BufRef rr = rows.at(off * 4), ww = wts.at(off * 4), xx = xg.at(off * sp.L * 2), yy = yg.at(off * sp.L * 2);
      BufRef g1 = gug.at(off * 2 * sp.I * 2), a1 = act.at(off * sp.I * 2);
      HyEw ga{0, sp.L, n, 0, 0};
      e.k("hy_gather").buf(0, lin).buf(1, rr).buf(2, xx).args(3, ga);
      e.threads(S3(sp.L, n), S3(256));
      mm(g, e, xx, w.gu.at(x), g1, n);
      HyEw sa_{n, sp.I, 0, 2 * sp.I, sp.limit};
      e.k("hy_swiglu").buf(0, g1).buf(1, g1).buf(2, a1).args(3, sa_);
      e.threads(S3(sp.I, n), S3(256));
      mm(g, e, a1, w.dn.at(x), yy, n);
      e.k("hy_scatter").buf(0, yy).buf(1, rr).buf(2, ww).buf(3, acc).args(4, ga);
      e.threads(S3(sp.L, n), S3(256));
      off += n;
    }
    HyEw cv{0, 0, R * sp.L, 0, 0};
    e.k("hy_f2b").buf(0, acc).buf(1, accb).args(2, cv);
    e.threads(S3(R * sp.L), S3(256));
    mm(g, e, accb, w.lat_up.q, ro, R);
    rmsnorm(e, "bbb", ro, w.norm, out, R, sp.D, sp.eps, 0, 0, &sh);
  }
};

}  // namespace ops

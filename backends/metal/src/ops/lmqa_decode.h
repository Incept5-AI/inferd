// LatentMqaDecode: the host side of the LatentMqa decode kernels (kernels/attn/latent_mqa_decode.metal: fp32 path,
// kernels/attn/latent_mqa_nax.metal: tensor-unit path; lmqa_common.h: the shared key-set rule). Built once per layer
// kind at load (PSOs, route table); per step: plan(B, max_keys) -> grid and scratch size, then encode(). Written so
// the refactor's ops::Backend::latent_mqa (P16) can return it behind LatentMqaI unchanged (refactor/02-ops-kernels.md
// §2.5): the per-step call takes BufRefs and ints only, with no strings, lookups or allocation.
//
// Contract (the full text, with the measurements behind the route table: results/lmqa-proto-2026-11-21/README.md):
//   * One query row per sequence position (decode, or speculative verify rows: a row is a row). Row r has a sequence
//     row_seq[r] (block-table row) and a position row_pos[r]. Every head attends to the same key set:
//       1. window part from cache A: positions max(0, pos - window + 1) .. pos when shape.window > 0; with no window,
//          a row with count[r] < 0 is dense: 0 .. pos;
//       2. list part from cache B: count[r] keys, key j at position grp * list[r][j / grp] + j % grp. A list entry < 0
//          is a masked key. The list is any order; the bits depend on it, so a deterministic caller passes the
//          ascending list (inferd-determinism kernels/model/g5_keylist.h: g5_key_list -> grp 1 with the key count
//          n, g5_win_list -> grp 4 with count = 4 * windows - (3 - pos % 4)).
//   * Caches are paged bf16 rows of DK (row stride DK): row of (seq, p) = bt[seq * bs + p / 32] * 32 + p % 32. Values
//     are the first DV columns of the same row. An unpaged per-sequence cache is a table of consecutive blocks.
//   * Queries: bf16 or f32 (shape.q_f32), element (r, h, d) at q[r * q_rs + h * q_hs + d]. Output: bf16 or f32
//     (shape.out_f32), (r, h, d) at out[r * o_rs + h * o_hs + d]. Sinks (optional): f32 [H], added once to the
//     softmax denominator as exp(sink - M).
//   * Bits: run-to-run deterministic. For a fixed path and shape.C they do not depend on B, the other rows, the head
//     grouping or max_keys, so a row's output is batch invariant within one path. The two paths give different bits.
//     LmqaPolicy::Invariant pins one path per shape (batch invariant for every B); LmqaPolicy::Fastest switches path
//     at the measured B threshold (batch invariant only on each side of it). Without neural accelerators (M1-M4) only
//     the fp32 path exists and no tensor-op pipeline is ever created.
//   * Exact class (refactor/02-ops-kernels.md §1.8): fp32 path F32 P; NAX path bf16 x bf16 products (exact) with
//     fp32 accumulation, f32 queries split exactly into 3 bf16 parts, P as hi/lo bf16 (PPrec HiLo).
//   * Limits: DK in {512, 576}, DV 512, H a multiple of 16, C a multiple of 16 <= 256, max_keys <= 1024 * C.
#pragma once
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <string>
#include "../backend/metal/gpu.h"
#include "../core/config.h"

namespace ops {

// Mirrors LmqaArgs in kernels/attn/lmqa_common.h.
struct LmqaArgs {
  int R, H, S, C, q_rs, q_hs, o_rs, o_hs, window, grp, list_stride, bsa, bsb;
  float scale;
};

// One layer kind (fixed at load).
struct LmqaShape {
  int H = 64, DK = 576, DV = 512;
  bool q_f32 = false, out_f32 = false, sinks = false;
  int window = 0;     // > 0: sliding window over cache A
  int grp = 1;        // list entry -> grp consecutive positions
  float scale = 1.f;
  int C = 64;         // keys per chunk; the bits depend on it, so it is fixed per layer kind
};

enum class LmqaPath : uint8_t { F32, Nax };
enum class LmqaPolicy : uint8_t {
  Invariant,  // one path for every B (batch invariant at any B)
  Fastest,    // the faster path per B (the NAX path from nax_min_b rows)
};

// Which path, head group and staging per B. Defaults (21 Nov, a Mac Studio M5 Ultra 512 GB, results/lmqa-proto-2026-11-21 README "NAX
// variant"): the fp32 path everywhere, HG 16, QREG + register prefetch at B = 1. The NAX path was within -10% .. +25%
// of the fp32 path at B >= 8 (faster only on GLM-5.3-Flash, by 2-10%) and slower at B = 1, so it is an opt-in entry:
// set nax_min_b (Fastest) or invariant_nax (Invariant).
struct LmqaRoute {
  int nax_min_b = 1 << 30;     // Fastest: the NAX path from this many rows on
  bool invariant_nax = false;  // Invariant: the path for every B
  int f32_hg = 16, nax_hg = 16;
  bool f32_b1_qreg = true, f32_b1_pf = true, nax_pf = false;
  // Prefill-sized steps (B >= big_min rows; env LMQA_PF_MIN, default off): chunk big_c keys instead of shape.C
  // (LMQA_PF_C; fewer partials to write and merge) and/or the NAX path (LMQA_PF_NAX=1, head group LMQA_PF_HG).
  // Prefill rows then have other bits than decode rows of the same position (a different C / path).
  int big_min = 1 << 30, big_c = 0, big_hg = 0;
  bool big_nax = false;
};

struct LmqaPlan {
  LmqaPath path = LmqaPath::F32;
  int HG = 16, QS = 1;
  bool qreg = false, pf = false;  // pf: next block's keys prefetched into registers
  int R = 0, S = 0, C = 0;
  size_t off_ml = 0, off_qs = 0;  // scratch offsets: partial o at 0, then (m, l), then split queries
  size_t scratch_bytes = 0;
};

struct LmqaIO {
  BufRef q;            int q_rs = 0, q_hs = 0;
  BufRef cache_a, bt_a; int bs_a = 0;
  BufRef cache_b, bt_b; int bs_b = 0;   // the same as A when there is one cache
  BufRef list, count;  int list_stride = 1;
  BufRef row_seq, row_pos;
  BufRef sinks;                         // f32 [H] when shape.sinks
  BufRef out;          int o_rs = 0, o_hs = 0;
  BufRef scratch;                       // >= plan.scratch_bytes, 16-byte aligned offset
};

class LatentMqaDecode {
 public:
  LmqaShape sh;
  LmqaPolicy policy;
  LmqaRoute route;
  bool nax = false;

  LatentMqaDecode(Gpu& g, const LmqaShape& s, LmqaPolicy p = LmqaPolicy::Invariant)
      : sh(s), policy(p), nax(g.nax) {
    if ((sh.DK != 512 && sh.DK != 576) || sh.DV != 512 || sh.H % 16 || sh.C % 16 || sh.C < 16 || sh.C > 256 ||
        sh.grp < 1) {
      fprintf(stderr, "LatentMqaDecode: unsupported shape (H %d, DK %d, DV %d, C %d)\n", sh.H, sh.DK, sh.DV, sh.C);
      exit(1);
    }
    route = default_route(sh, g);
    char n[96];
    for (int i = 0; i < 3; i++) {
      const int hg = 16 << i;
      if (hg > sh.H) break;
      for (int qr = 0; qr < 2; qr++)
        for (int pf = 0; pf < 2; pf++) {
          snprintf(n, sizeof n, "lmqa_split_h%d_d%d_%s%s%s", hg, sh.DK, sh.q_f32 ? "f" : "b", qr ? "_r" : "", pf ? "_p" : "");
          f32_pso[i][qr][pf] = ok(g.pso(n), 16 * hg);
        }
      if (nax && hg <= 32)  // never on a GPU without neural accelerators; NAX HG is 16 or 32
        for (int pf = 0; pf < 2; pf++) {
          snprintf(n, sizeof n, "lmqa_split_nax_h%d_d%d_q%d%s", hg, sh.DK, sh.q_f32 ? 3 : 1, pf ? "_p" : "");
          nax_pso[i][pf] = ok(g.pso(n), nax_threads(hg));
        }
    }
    if (nax && sh.q_f32) qsplit_pso = g.pso("lmqa_qsplit3");
    snprintf(n, sizeof n, "lmqa_combine_%s_s%d", sh.out_f32 ? "f" : "b", sh.sinks ? 1 : 0);
    comb_pso = g.pso(n);
  }

  // Grid and scratch for B rows whose largest key set has max_keys keys. path_override / hg_override: harness only.
  LmqaPlan plan(int B, int max_keys, int path_override = -1, int hg_override = 0, int qreg_override = -1,
               int pf_override = -1) const {
    LmqaPlan p;
    bool use_nax = policy == LmqaPolicy::Invariant ? route.invariant_nax : B >= route.nax_min_b;
    if (path_override >= 0) use_nax = path_override == 1;
    use_nax = use_nax && nax;
    p.path = use_nax ? LmqaPath::Nax : LmqaPath::F32;
    p.HG = use_nax ? route.nax_hg : route.f32_hg;
    if (hg_override) p.HG = hg_override;
    p.HG = std::min({p.HG, sh.H, use_nax ? 32 : 64});
    p.qreg = !use_nax && B == 1 && route.f32_b1_qreg;
    if (qreg_override >= 0) p.qreg = qreg_override;
    p.pf = use_nax ? route.nax_pf : B == 1 && route.f32_b1_pf;
    if (pf_override >= 0) p.pf = pf_override;
    const bool big = B >= route.big_min;
    if (big && route.big_nax && path_override < 0) {
      use_nax = nax;
      p.path = use_nax ? LmqaPath::Nax : LmqaPath::F32;
      p.HG = std::min({use_nax ? route.nax_hg : route.f32_hg, sh.H, use_nax ? 32 : 64});
      p.qreg = false, p.pf = use_nax ? route.nax_pf : false;
    }
    if (big && route.big_hg && hg_override == 0) p.HG = std::min({route.big_hg, sh.H, use_nax ? 32 : 64});
    p.QS = use_nax && sh.q_f32 ? 3 : 1;
    p.R = B;
    p.C = big && route.big_c ? route.big_c : sh.C;
    p.S = std::max(1, (max_keys + p.C - 1) / p.C);  // the plan's chunk (big_c on prefill-sized steps)
    if (p.S > 1024) { fprintf(stderr, "LatentMqaDecode: %d keys > 1024 chunks of %d\n", max_keys, sh.C); exit(1); }
    const size_t po = (size_t)B * sh.H * p.S * sh.DV * 4, pml = (size_t)B * sh.H * p.S * 2 * 4;
    p.off_ml = po;
    p.off_qs = (po + pml + 255) & ~(size_t)255;
    p.scratch_bytes = p.off_qs + (p.QS > 1 ? (size_t)p.QS * B * sh.H * sh.DK * 2 : 0);
    return p;
  }

  // Split kernel (and the f32-query split on the NAX path), then the combine, into e (in order).
  void encode(Enc& e, const LmqaPlan& p, const LmqaIO& io) const {
    encode_split(e, p, io);
    encode_combine(e, p, io);
  }
  // The two halves, for callers that batch several independent decodes on a concurrent encoder: every split, one
  // barrier, every combine (a NAX plan with f32 queries keeps its query split inside encode_split, in order).
  void encode_split(Enc& e, const LmqaPlan& p, const LmqaIO& io) const {
    const LmqaArgs a = args(p, io);
    const int hi = p.HG == 16 ? 0 : p.HG == 32 ? 1 : 2;
    if (p.path == LmqaPath::Nax) {
      if (!nax || !nax_pso[hi][p.pf]) { fprintf(stderr, "LatentMqaDecode: NAX plan on a GPU without it\n"); exit(1); }
      BufRef q = io.q;
      if (p.QS > 1) {
        q = io.scratch.at(p.off_qs);
        e.k(qsplit_pso).buf(0, io.q).buf(1, q).args(2, a);
        e.threads(S3(sh.DK, sh.H, p.R), S3(64));
      }
      e.k(nax_pso[hi][p.pf]);
      bind_split(e, q, io, p, a);
      e.groups(S3(p.S, sh.H / p.HG, p.R), S3(nax_threads(p.HG)));
    } else {
      e.k(f32_pso[hi][p.qreg][p.pf]);
      bind_split(e, io.q, io, p, a);
      e.groups(S3(p.S, sh.H / p.HG, p.R), S3(16 * p.HG));
    }
  }
  void encode_combine(Enc& e, const LmqaPlan& p, const LmqaIO& io) const {
    const LmqaArgs a = args(p, io);
    e.k(comb_pso).buf(0, io.scratch).buf(1, io.scratch.at(p.off_ml)).buf(2, io.sinks.buf ? io.sinks : io.scratch)
        .buf(3, io.out).args(4, a);
    e.groups(S3(sh.H, p.R), S3(128));
  }

  // The route table per GPU class. Without neural accelerators the NAX path does not exist; on M5-class GPUs the
  // 21 Nov measurements give the same answer (fp32 path), see LmqaRoute.
  static LmqaRoute default_route(const LmqaShape&, Gpu&) {
    LmqaRoute r{};
    r.big_min = knob::i(KN::LMQA_PF_MIN, r.big_min);
    r.big_c = knob::i(KN::LMQA_PF_C, 0);
    r.big_hg = knob::i(KN::LMQA_PF_HG, 0);
    r.big_nax = knob::on(KN::LMQA_PF_NAX);
    if (r.big_c && (r.big_c % 16 || r.big_c < 16 || r.big_c > 256)) { fprintf(stderr, "LMQA_PF_C: 16..256, multiple of 16\n"); exit(1); }
    return r;
  }

 private:
  id<MTLComputePipelineState> f32_pso[3][2][2] = {}, nax_pso[2][2] = {}, qsplit_pso = nil, comb_pso = nil;

  static int nax_threads(int hg) { return 8 * hg; }    // latent_mqa_nax.metal: NSG
  static id<MTLComputePipelineState> ok(id<MTLComputePipelineState> p, int threads) {
    return (int)p.maxTotalThreadsPerThreadgroup >= threads ? p : nil;
  }
  LmqaArgs args(const LmqaPlan& p, const LmqaIO& io) const {
    LmqaArgs a{};
    a.R = p.R; a.H = sh.H; a.S = p.S; a.C = p.C;
    a.q_rs = io.q_rs; a.q_hs = io.q_hs; a.o_rs = io.o_rs; a.o_hs = io.o_hs;
    a.window = sh.window; a.grp = sh.grp; a.list_stride = io.list_stride; a.bsa = io.bs_a; a.bsb = io.bs_b;
    a.scale = sh.scale;
    return a;
  }
  void bind_split(Enc& e, const BufRef& q, const LmqaIO& io, const LmqaPlan& p, const LmqaArgs& a) const {
    e.buf(0, q).buf(1, io.cache_a).buf(2, io.cache_b.buf ? io.cache_b : io.cache_a).buf(3, io.list).buf(4, io.row_seq)
        .buf(5, io.row_pos).buf(6, io.count).buf(7, io.bt_a).buf(8, io.bt_b.buf ? io.bt_b : io.bt_a)
        .buf(9, io.scratch).buf(10, io.scratch.at(p.off_ml)).args(11, a);
  }
};

}  // namespace ops

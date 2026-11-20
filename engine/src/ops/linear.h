// Quantized and dense linears: the GEMM routing by row count and weight format, and its scratch (refactor P11b,
// PLAN.md P11 / 02-ops-kernels.md §2.3). Moved out of Qwen35 unchanged: the knob-reading members are in their old
// order, and Qwen35 declares its LinearOps where they were, so every knob is read at the same point as before.
// RoutePolicy as data (P12) replaces the route functions below.
#pragma once
#include <algorithm>
#include <vector>
#include "../core/config.h"
#include "../gpu.h"
#include "../weights.h"
#include "ctx.h"

// Argument structs; must match the kernels (kernels/core.metal, w4a8.metal, qmst.metal and MLX's steel GEMMs).
struct GemmArgs { int M, N, K, xr = 0; };  // xr: XOR mask for flipped 4-bit nibbles (W4A8)
// MLX steel GEMMSpiltKParams (sic, steel/gemm/params.h)
struct MlxSplitKParams {
  int M, N, K, lda, ldb, ldc, tiles_n, tiles_m, split_k_partitions, split_k_partition_stride, split_k_partition_size,
      swizzle_log, gemm_k_iterations_aligned;
};
// MLX steel GEMMParams (steel/gemm/params.h)
struct MlxGemmParams {
  int M, N, K, lda, ldb, ldd, tiles_n, tiles_m;
  int64_t batch_stride_a, batch_stride_b, batch_stride_d;
  int swizzle_log, gemm_k_iterations_aligned, batch_ndim;
};
struct ActArgs { int I; };
struct SplitArgs { int M, N, K, k_len; };
struct ReduceArgs { int M, N, S, add; };
struct QmstArgs { int M, N, K, steps, split, spread; };
struct A8Args { int M, K; };
struct W4A8Args { int M, N, K, gps, split; };
struct FlipArgs { uint32_t n32, mask; };
constexpr int kSplitRows = 1024;
constexpr int kSplitMaxN = 34816;  // widest output the split-K scratch is sized for (pmax)

struct LinearOps {
  Gpu& g;
  int max_tokens;  // rows a step may carry (OpCtx); the activation scratch is sized for it
  bool no_qa8;     // Flash-Next (qwen4): no QA8 (mixed 4/8-bit; PF8 cost it quality there; not gated)
  LinearOps(const OpCtx& c, bool no_qa8) : g(c.g), max_tokens(c.max_tokens), no_qa8(no_qa8) {}
  LinearOps(const LinearOps&) = delete;
  LinearOps& operator=(const LinearOps&) = delete;
  BufRef splitk;  // split-K float partials, S * M <= kSplitRows
  BufRef tmp;     // the model's [max_tokens, hidden] bf16 scratch: mode 1 (add into C) goes through it on the qmm paths
  BufRef a8u, a8x;  // W4A8 activation scratch: uint8 [T, Kmax] and float2 (scale, sum) [T, Kmax/64]
  int a8_kmax = 0;  // Kmax the scratch is sized for (reserve_a8 grows it for wider GEMMs, e.g. the drafter's fc)
  // Grow the W4A8 activation scratch for a GEMM of K columns over up to max_tokens rows. The DFlash2 drafter's fc
  // has K = 5 x hidden = 25,600 > the target's widest (17,408): until 2026-11-01 its context append overflowed
  // a8u/a8x whenever it ran more than ~0.68 x max_tokens rows (a prompt's prefill chunk), corrupting the context
  // ring with NaN; on the M4 Pro this drafted junk (1.0 tokens/cycle) and the server emitted garbage.
  void reserve_a8(int K) {
    if (!use_w4a8 || K <= a8_kmax) return;
    g.release(a8u.buf);  // with a residency set the replaced scratch would stay allocated (refactor P1)
    g.release(a8x.buf);
    a8u = g.alloc((size_t)max_tokens * K);
    a8x = g.alloc((size_t)max_tokens * (K / 64) * 8);
    a8_kmax = K;
  }
  // M <= qmv_max: our matvec (weights reused across R rows). Larger M: MLX's NAX matmul (third_party/mlx),
  // which has no residual epilogue, so mode 1 goes through `tmp` plus an add.
  int qmv_max = knob::i(KN::QMV_MAX);
  int qmv_rows = knob::i(KN::QMV_ROWS);
  int qmvt_max = knob::i(KN::QMVT_MAX);  // qmvt4 is slower than MLX's qmm so far
  // W4A8 (kernels/w4a8.metal): 4-bit weights x int8 activations on the integer tensor path for every GEMM with
  // M > qmv_max. W4A8=0 turns it off (bf16 activations through MLX's qmm, weights left unflipped).
  bool use_w4a8 = knob::on(KN::W4A8);
  int w4a8_max = knob::i(KN::W4A8_MAX);  // M >= this: MLX qmm (flip-aware; faster from ~256 rows)
  int sg_bm = knob::i(KN::SG_BM), sg_bk = knob::i(KN::SG_BK),
      sg_bn = knob::i(KN::SG_BN), sg_w = knob::i(KN::SG_W);  // mlx_qmm_sg tile shape (variants in mlx_qmm_sg.metal)
  // SG_TILES (no neural accelerators; on since 2026-11-15, 0 = the 0.4.2 routing): row tiles in 8-row steps from 6
  // rows (sg_tile below), so qmv_wide keeps 1..5 rows and mlx_qmm_sg starts at 6. Measured on an M3 Max only (30
  // cores), so the default is on up to 40 GPU cores: the 0.4.2 thresholds were set on an 80-core M3 Ultra, where one
  // 8-row tile of a narrow output is too few threadgroups to judge from here (SG_TILES=1 tries it there).
  int sg_tiles = knob::i(KN::SG_TILES, g.cores <= 40);
  int sg_min = knob::i(KN::SG_MIN, sg_tiles ? 6 : 11);  // no neural accelerators: M >= this goes to mlx_qmm_sg
  // (bf16 activations, tile by sg_tile): faster than W4A8 from 12 rows on M3 Ultra and ~13x lower KL on the logits
  // QA8 auto: on with neural accelerators for the 27B-class models unless PF8 is forced (PF8=1). It beats both MLX's
  // bf16 qmm and PF8 on the Studio (16k prefill 1,842 / 2,432 / 2,680 tok/s) without PF8's int8 copies, so an auto
  // PF8 stays off where QA8 is on.
  // Needs the flipped 4-bit linears flip_weights lists (W4A8=0 skips it, and an 8-bit checkpoint has none): auto is off.
  int qa8_auto() const {
    bool has4 = false;
    for (const QLinear* q : pf8_list) has4 |= q->bits == 4 && q->K % 256 == 0;
    return g.nax && !no_qa8 && pf8_on <= 0 && has4 ? 1 : 0;
  }
  // PF8 (kernels/pf8.metal, engine-pf 2026-11-02): for steps of >= PF8_MIN rows (default 512) the linears run as
  // one int8 x int8 matmul2d over all of K on Hadamard-rotated, per-row-scaled copies (activations rotated and
  // quantized per row per step). The copies are built at load (int8: 2x the 4-bit weights' bytes: 27B +22.7 GiB,
  // Flash-Next ~+3 GiB). Default (server, tools/server.mm): auto for the 27B-class models (on when the KV pool left after
  // the copies still holds max_running x max_ctx; tools: on with >= 40 GiB working set), OFF for Flash-Next (PF8=1
  // enables it: +9% prefill, but its 32k tail moved to KL 0.0229 vs 0.0205). PF8=0 / PF8=1 override. Studio 16k: 27B
  // 1,841 -> 2,555 tok/s, Flash-Next 4,279 -> 4,677; M5 Pro 8k: 27B 424-463 -> 823-837 (2 Nov 2026).
  int pf8_on = knob::i(KN::PF8);  // -1: auto (the server decides by KV room; tools by machine)
  static inline bool pf8_defer = false;  // set by the server before construction: leave an auto PF8 undecided
  std::vector<QLinear*> pf8_list;
  // K <= 32,768: pf8_act holds two 512-blocks per simdgroup and launches at most 32 simdgroups (R02 audit)
  bool pf8_eligible(const QLinear* q) const {
    return (q->bits == 4 || q->bits == 8) && q->K % 512 == 0 && q->K <= 32768 && !q->ldk && q->N > 0;
  }
  size_t pf8_estimate() const {  // bytes pf8_prepare would allocate
    size_t b = 0;
    int mk = 0;
    for (const QLinear* q : pf8_list)
      if (pf8_eligible(q) && q->r8.buf == nil) { b += (size_t)q->N * q->K + (size_t)q->N * 4; mk = std::max(mk, q->K); }
    return b + (size_t)max_tokens * mk + (size_t)max_tokens * 4;
  }
  int pf8_min = knob::i(KN::PF8_MIN);
  int pf8_tile = knob::i(KN::PF8_TILE);  // 0: 128x128 (8 simdgroups), 1: 64x128, 2: 128x64
  BufRef pf8_sgn, pf8_a, pf8_sx;
  int pf8_maxk = 0;
  size_t pf8_bytes = 0;
  void pf8_prepare(const std::vector<QLinear*>& ws) {
    if (pf8_sgn.buf == nil) {
      pf8_sgn = g.alloc(512 * 4);
      uint32_t h = 0x9E3779B9u;  // fixed signs (xorshift)
      for (int i = 0; i < 512; i++) {
        h ^= h << 13; h ^= h >> 17; h ^= h << 5;
        pf8_sgn.ptr<float>()[i] = (h >> 7) & 1 ? 1.f : -1.f;
      }
    }
    id<MTLCommandBuffer> cb = [g.queue commandBuffer];
    Enc e(g, cb);
    for (QLinear* q : ws) {
      if (!pf8_eligible(q) || q->r8.buf != nil) continue;
      id<MTLBuffer> b = g.alloc((size_t)q->N * q->K + (size_t)q->N * 4);
      q->r8 = BufRef(b, 0);
      q->r8s = BufRef(b, (size_t)q->N * q->K);
      pf8_bytes += (size_t)q->N * q->K + (size_t)q->N * 4;
      struct { int K, bits, xr; } a{q->K, q->bits, q->flipped ? (q->bits == 4 ? 8 : 0x80) : 0};
      e.k("pf8_wrot").buf(0, q->wq).buf(1, q->s).buf(2, q->b).buf(3, pf8_sgn).buf(4, q->r8).buf(5, q->r8s).args(6, a);
      e.groups(S3(q->N), S3(32 * std::min(16, q->K / 512)));
      pf8_maxk = std::max(pf8_maxk, q->K);
    }
    e.end();
    [cb commit];
    [cb waitUntilCompleted];
    if (pf8_maxk) {
      pf8_a = g.alloc((size_t)max_tokens * pf8_maxk);
      pf8_sx = g.alloc((size_t)max_tokens * 4);
    }
  }
  bool pf8_route(const QLinear& W, int M) const {
    return pf8_on > 0 && W.r8.buf != nil && M >= pf8_min && M <= max_tokens && !a8_ready && W.K <= pf8_maxk && W.K % 512 == 0 && g.nax;
  }
  void pf8(Enc& e, const BufRef& A, const QLinear& W, const BufRef& C, int M, int mode) {
    const int nb = W.K / 512, nsg = std::min(32, (nb + 1) / 2);
    struct { int K, lda; } aa{W.K, W.K};
    e.k("pf8_act").buf(0, A).buf(1, pf8_sgn).buf(2, pf8_a).buf(3, pf8_sx).args(4, aa);
    e.groups(S3(M), S3(32 * nsg));
    struct { int M, N, K, ldc; } ga{M, W.N, W.K, W.N};
    const int TM = pf8_tile == 1 ? 64 : 128, TN = pf8_tile == 2 ? 64 : 128, NS = pf8_tile == 0 ? 8 : 4;
    char nm[32];
    snprintf(nm, sizeof nm, "pf8_%dx%ds%d_m%d", TM, TN, NS, mode);
    e.k(nm).buf(0, pf8_a).buf(1, W.r8).buf(2, pf8_sx).buf(3, W.r8s).buf(4, C).args(5, ga);
    e.groups(S3((M + TM - 1) / TM, (W.N + TN - 1) / TN), S3(32 * NS));
  }
  // QA8 (kernels/qa8.metal, engine-a8 2026-11-04; after oMLX 0.7.4's oq_a8_nax, Apache-2.0): prefill GEMMs of >= QA8_MIN
  // rows as int8 activations (one scale per row per 64-group, as W4A8) x the checkpoint's own packed 4-bit weights,
  // decoded in registers into 16x32x16 int8 matmul2d fragments. No weight copy (PF8 needs +22.7 GiB on the 27B).
  // QA8=0/1 forces; -1 = auto (decided by the server / the tools in qa8_auto). PF8 takes precedence where it is on.
  // Not for Flash-Next (qwen4: mixed 4/8-bit, PF8 cost it quality there; not gated).
  int qa8_on = knob::i(KN::QA8);
  int qa8_min = knob::i(KN::QA8_MIN);
  int qa8_tile = knob::i(KN::QA8_TILE);  // index into kQa8Tiles; -1: per machine
  int qa8_rf = knob::i(KN::QA8_RF);         // 1: row tiles fastest (weight tile shared), 0: columns
  static constexpr int kQa8Tiles[][2] = {{1, 2}, {2, 2}, {4, 2}, {2, 4}, {4, 4}, {1, 4}, {8, 2}};  // (WM, WN): 32 WM x 32 WN
  BufRef qa8u, qa8x;
  int qa8_kmax = 0;
  bool qa8_route(const QLinear& W, int M) const {
    return qa8_on > 0 && g.nax && !no_qa8 && W.bits == 4 && !W.ldk && W.K % 256 == 0 && W.N % 32 == 0 && M >= qa8_min &&
           M <= max_tokens && !a8_ready && W.K <= qa8_kmax;
  }
  void qa8_prepare() {  // activation scratch for the widest 4-bit linear (int8 [T, K] + float2 [K/64, T])
    int mk = 0;
    for (QLinear* q : pf8_list) if (q->bits == 4) mk = std::max(mk, q->K);
    if (mk <= qa8_kmax) return;
    qa8u = g.alloc((size_t)max_tokens * mk);
    qa8x = g.alloc((size_t)max_tokens * (mk / 64) * 8);
    qa8_kmax = mk;
  }
  size_t qa8_bytes() const { return (size_t)max_tokens * qa8_kmax + (size_t)max_tokens * (qa8_kmax / 64) * 8; }
  void qa8(Enc& e, const BufRef& A, const QLinear& W, const BufRef& C, int M, int mode) {
    struct { int M, K, lda; } qa{M, W.K, W.K};
    e.k("qa8_quant").buf(0, A).buf(1, qa8u).buf(2, qa8x).args(3, qa);
    e.threads(S3(W.K / 64 * 32, M), S3(256));
    // Default tile per GPU size, column tiles fastest (decode_test gemmcmp at 2,048 rows, x MLX's bf16 qmm; NOTES
    // 2026-11-04): Studio (80 cores) 128x64 1.61 (field 1.40-1.61); M5 Pro (20) 64x64 1.60 (1.46-1.60); M6 (12) 64x64
    // 2.22 (1.85-2.30; 128x64 is its worst). The tile does not change the results (each output's sums run in order).
    const int ti = qa8_tile >= 0 && qa8_tile < (int)(sizeof kQa8Tiles / sizeof kQa8Tiles[0]) ? qa8_tile : g.cores >= 30 ? 2 : 1;
    const bool rf = qa8_rf >= 0 ? qa8_rf : false;
    const int WM = kQa8Tiles[ti][0], WN = kQa8Tiles[ti][1];
    const int BM = 32 * WM, BN = 32 * WN, tm = (M + BM - 1) / BM, tn = (W.N + BN - 1) / BN;  // N % 32 == 0
    struct { int M, N, K; uint32_t xr; int tiles_x; } ga{M, W.N, W.K, W.flipped ? 0x88888888u : 0u, tm};
    char nm[40];
    snprintf(nm, sizeof nm, "qa8_%dx%d_m%d_rf%d", WM, WN, mode, rf ? 1 : 0);
    e.k(nm).buf(0, qa8u).buf(1, W.wq).buf(2, W.s).buf(3, W.b).buf(4, qa8x).buf(5, C).args(6, ga);
    if (rf) e.groups(S3(tm * tn), S3(32 * WM * WN));
    else e.groups(S3(tn, tm), S3(32 * WM * WN));
  }
  // Flip quantized weights in place for the integer tensor path (each underlying matrix exactly once).
  // qmst (kernels/qmst.metal): small-batch 4-bit GEMM on repacked weights (QMST=1). The repack is a copy for now.
  int qmst_on = knob::i(KN::QMST);  // off: in the server it cut 8k decode 189 -> 111 tok/s
  int qmst_max = knob::i(KN::QMST_MAX);
  void repack(const std::vector<QLinear*>& ws) {
    for (QLinear* q : ws) {
      if (q->bits != 4 || q->K % 64 || q->rp.buf != nil) continue;
      const int N = q->N, K = q->K, KJ = K / 32, KG = K / 64, tiles = (N + 31) / 32;
      q->rp = g.alloc((size_t)tiles * KJ * 32 * 16);
      q->rsb = g.alloc((size_t)tiles * KG * 32 * 4);
      const uint32_t* W = q->wq.ptr<uint32_t>();
      const uint16_t *S = q->s.ptr<uint16_t>(), *B = q->b.ptr<uint16_t>();
      uint32_t* P = q->rp.ptr<uint32_t>();
      uint16_t* PS = q->rsb.ptr<uint16_t>();
      const uint32_t xr = q->flipped ? 0x88888888u : 0;
      dispatch_apply(tiles, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t t) {
        for (int c = 0; c < 32; c++) {
          const int n = std::min((int)t * 32 + c, N - 1);
          for (int j = 0; j < KJ; j++)
            for (int w = 0; w < 4; w++) P[(((size_t)t * KJ + j) * 32 + c) * 4 + w] = W[(size_t)n * (K / 8) + j * 4 + w] ^ xr;
          for (int gg = 0; gg < KG; gg++) {
            PS[(((size_t)t * KG + gg) * 32 + c) * 2] = S[(size_t)n * KG + gg];
            PS[(((size_t)t * KG + gg) * 32 + c) * 2 + 1] = B[(size_t)n * KG + gg];
          }
        }
      });
    }
  }
  // lane4 (kernels/lane.metal, LANE=1): TensorFold-style small-batch GEMM on a repacked copy (experiment).
  // Off by default: a win in decode_test on the M5 Max (40 cores) but slower on the M5 Ultra, and drafter acceptance
  // fell on both (2.82 -> 2.33 tokens per cycle on the Studio). The copy is the 4-bit weights again (~15 GB).
  int lane_on = knob::i(KN::LANE);
  int lane_max = knob::i(KN::LANE_MAX);
  int lane_min = knob::i(KN::LANE_MIN);  // 1-2 rows stay on qmv4 (faster in the full step)
  int lane_sk = knob::i(KN::LANE_SK);  // 0: by the tile count
  BufRef lane_xs;
  void repack_lane(const std::vector<QLinear*>& ws) {
    for (QLinear* q : ws) {
      if (q->bits != 4 || q->K % 64 || q->lp.buf != nil) continue;
      const int N = q->N, K = q->K, KG = K / 64, tiles = (N + 31) / 32;
      q->lp = g.alloc((size_t)tiles * KG * 1024);
      q->lsb = g.alloc((size_t)KG * N * 4);
      q->sbn = N;
      const uint32_t* W = q->wq.ptr<uint32_t>();
      const uint16_t *S = q->s.ptr<uint16_t>(), *B = q->b.ptr<uint16_t>();
      uint32_t* P = q->lp.ptr<uint32_t>();
      uint16_t* SB = q->lsb.ptr<uint16_t>();
      const uint32_t xr = q->flipped ? 0 : 0x88888888u;  // the copy is always flipped (signed int4 q - 8)
      dispatch_apply(tiles, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t t) {
        for (int c = 0; c < 32; c++) {
          const int n = std::min((int)t * 32 + c, N - 1);
          for (int gg = 0; gg < KG; gg++) {
            for (int w = 0; w < 8; w++) P[(((size_t)t * KG + gg) * 32 + c) * 8 + w] = W[(size_t)n * (K / 8) + gg * 8 + w] ^ xr;
            if ((int)t * 32 + c < N) {
              SB[((size_t)gg * N + n) * 2] = S[(size_t)n * KG + gg];
              SB[((size_t)gg * N + n) * 2 + 1] = B[(size_t)n * KG + gg];
            }
          }
        }
      });
    }
  }
  bool lane_route(const QLinear& W, int M) const { return lane_on && W.lp.buf != nil && M > lane_min && M <= lane_max; }
  void lane(Enc& e, const BufRef& A, const QLinear& W, const BufRef& C, int M, int mode) {
    const int KG = W.K / 64, tiles = (W.N + 31) / 32;
    int sk = lane_sk;
    if (!sk) sk = tiles >= 1000 && tiles < 5000 ? 8 : 4;  // M5 Max, M=8: 4 simdgroups per tile ~508 GB/s, 8 on gate_up
    struct { int M, K; } xa{M, W.K};
    e.k("lane_xsum").buf(0, A).buf(1, lane_xs).args(2, xa);
    e.threads(S3(KG * 32, M), S3(256));
    struct { int M, N, K, SBN; } la{M, W.N, W.K, W.sbn};
    const int rt = 1;
    char name[32];
    snprintf(name, sizeof name, "lane4_s%d_m%d_r%d", sk, mode, rt);
    e.k(name).buf(0, A).buf(1, W.lp).buf(2, W.lsb).buf(3, lane_xs).buf(4, C).args(5, la);
    e.groups(S3((M + 16 * rt - 1) / (16 * rt), tiles), S3(32 * sk));
  }
  bool qmst_route(const QLinear& W, int M) const { return qmst_on && W.rp.buf != nil && M > qmv_max && M <= qmst_max; }
  void qmst(Enc& e, const BufRef& A, const QLinear& W, const BufRef& C, int M, int mode) {
    static int nsg = knob::i(KN::QMST_NSG);
    static int per_core = knob::i(KN::QMST_TGS);   // split K until this many TGs per core
    static int spread = knob::i(KN::QMST_SPREAD);
    const int KJ = W.K / 32, tgs = (W.N + 32 * nsg - 1) / (32 * nsg);
    int S = 1;
    if (mode != 2)
      while (S < 8 && tgs * S < per_core * g.cores && KJ / (S * 2) >= 16 && S * 2 * M <= kSplitRows && W.N <= kSplitMaxN) S *= 2;
    const int steps = (KJ + S - 1) / S;
    QmstArgs a{M, W.N, W.K, steps, S, spread};
    char name[32];
    snprintf(name, sizeof name, "qmst_r%d_s%d_m%d", M <= 8 ? 8 : 16, nsg, S > 1 ? 3 : mode);
    e.k(name).buf(0, A).buf(1, W.rp).buf(2, W.rsb).buf(4, S > 1 ? splitk : C).args(5, a);
    e.groups(S3(tgs, 1, S), S3(32 * nsg));
    if (S > 1) {
      ReduceArgs ra{M, W.N, S, mode == 1};
      e.k("splitk_reduce").buf(0, splitk).buf(1, C).args(2, ra);
      e.threads(S3(W.N, M), S3(256));
    }
  }

  void flip(const std::vector<QLinear*>& ws) {
    if (qmst_on) repack(ws);
    if (lane_on) { repack_lane(ws); if (lane_xs.buf == nil) lane_xs = g.alloc((size_t)256 * 512 * 4); }
    if (!use_w4a8) return;
    id<MTLCommandBuffer> cb = [g.queue commandBuffer];
    Enc e(g, cb);
    for (QLinear* q : ws) {
      if ((q->bits != 4 && q->bits != 8) || q->K % 512 || q->flipped) continue;
      FlipArgs a{(uint32_t)((size_t)q->N * q->K * q->bits / 32), q->bits == 4 ? 0x88888888u : 0x80808080u};
      e.k("w_flip").buf(0, q->wq).args(1, a);
      e.threads(S3(a.n32), S3(256));
      q->flipped = true;
    }
    e.end();
    [cb commit];
    [cb waitUntilCompleted];
  }
  void w4a8(Enc& e, const BufRef& A, const QLinear& W, const BufRef& C, int M, int mode, bool defer = false) {
    const int kg = W.K / 64;
    if (!a8_ready) {
      A8Args qa{M, W.K};
      e.k("a8_quant").buf(0, A).buf(1, a8u).buf(2, a8x).args(3, qa);
      e.threads(S3(kg * 32, M), S3(256));
    }
    a8_ready = false;
    // Row tile 32, except 16 for M <= 16 (one 5-row verify block: 22.5 -> 20.4 ms per step, more threadgroups in
    // flight on a bandwidth-bound shape). W4A8_TM / W4A8_TN to retest.
    static int TMe = knob::i(KN::W4A8_TM);
    static int TNe = knob::i(KN::W4A8_TN);
    const int TM = TMe ? TMe : M <= 16 ? 16 : 32;
    const int TN = TM == 16 ? TNe : 128, tn = (W.N + TN - 1) / TN, tm = (M + TM - 1) / TM, tiles = tn * tm;
    int S = 1;
    // Split K below 480 tiles on the 80-core Ultra; small GPUs have enough tiles sooner (M5 Pro best at 60-120,
    // M6 best without splitting: 3 x cores = 36 skips N=5120's 40 tiles).
    static int split_below = knob::i(KN::W4A8_SPLIT_TILES, g.cores >= 60 ? 480 : 3 * g.cores);
    static int split_cape = knob::i(KN::W4A8_SPLIT_CAP);
    // Fewer, larger splits pay off (Ultra, 8-row verify: cap 2560 -> 480 took the step 25.4 -> 24.2 ms; 40 rows best
    // at 960). Scaled by core count: 6x / 12x cores.
    const int split_cap = split_cape ? split_cape : (TM == 16 ? 6 : 12) * g.cores;
    if (mode != 2 && tiles < split_below)  // narrow outputs (N=5120: 40 tiles per 32 rows) split K over groups
      for (int c : {8, 4, 2})
        if (kg % c == 0 && tiles * c <= split_cap && c * M <= kSplitRows && W.N <= kSplitMaxN) { S = c; break; }
    W4A8Args a{M, W.N, W.K, kg / S, S};
    char name[32];
    static int NSGe = knob::i(KN::W4A8_NSG);  // simdgroups per tile (experiment)
    static int NSGw = knob::i(KN::W4A8_NSGW);  // simdgroups for 32/64-row tiles (experiment)
    const int NSG = W.bits != 4 ? 4 : TM == 16 ? NSGe : TM == 64 ? 8 : NSGw;
    if (NSG != 4) snprintf(name, sizeof name, "w4a8_%dx%ds%d_m%d", TM, TN, NSG, S > 1 ? 3 : mode);
    else snprintf(name, sizeof name, "w%da8_%dx%d_m%d", W.bits, TM, TN, S > 1 ? 3 : mode);
    e.k(name).buf(0, a8u).buf(1, W.wq).buf(2, W.s).buf(3, W.b).buf(5, a8x).buf(6, S > 1 ? splitk : C).args(7, a);
    e.groups(S3(tm, tn, S), S3(32 * NSG));
    if (S > 1 && defer) {
      pending = PendingSplit{C, M, W.N, S};
      return;
    }
    if (S > 1) {
      ReduceArgs ra{M, W.N, S, mode == 1};
      e.k("splitk_reduce").buf(0, splitk).buf(1, C).args(2, ra);
      e.threads(S3(W.N, M), S3(256));
    }
  }

  // Tile for mlx_qmm_sg by M (M3 Ultra, ms per 27B step over all linears; W4A8 in brackets): the kernel is MMA-bound
  // (~20 ms + 2.2 ms per tile row), so the tile that pads M least wins, but a partial tile pays for MLX's bounds-checked
  // loads, so the 1x4 copy (mlx_qmm_sgw, BM in steps of 8) is used only where M fills it exactly. 12/16 rows 2x2
  // 16x64x16 61.5/54.0 [63.9/59.4]; 20/32 rows 2x2 32x64x16 ~89.5 [102.5/97.3]; 24 rows 1x4 24x32 81.0 [102.8];
  // 40/48 rows 1x4 109.2/124.5, other 33..47 2x2 16x64x32 ~134 [~163 as 32x32x32]; 49..64 2x2 32x64x32 158 [161];
  // above 64, MLX's default 32x32x32.
  // fine (SG_TILES, 2026-11-15; M3 Max, the same measure, the table above -> this one): there the 1x4 copy costs ~15 ms
  // + 28 ms per row tile + 5.4 ms per tile row, a partial tile as much as a full one at BM 8/16/32 and 4-6% more at BM
  // 24/40/48/56 (their 4-per-thread loader), which still beats every coarser tile. So M rounds up to 8 rows through 56:
  // 6/7/8 rows 109/136/136 (qmv_wide, two tiles) -> 86; 9/10 rows 162/164 -> 125; 12/16 rows 135/132 -> 125; 17/20 rows
  // 219/220 -> 175/177; 28/32 rows 228/226 -> 217/219; 33/36 rows 343 -> 268/271; 44 rows 346 -> 318; 49/52/56 rows
  // 402/403/404 -> 367/369/347. 57..64 rows stay 2x2 32x64x32 (406; a 64-row 1x4 tile 442, two 32-row ones 411). Above
  // 64 rows a row tile costs kSgRow ms (5.84 / 5.57 / 5.54 / 5.66 per row) and the cheapest padded total wins: 72/80
  // rows 605/607 -> 495/485 (two 40-row tiles), 96 rows 605 -> 574, 104/112 rows 787/788 -> 681/664 (two 56-row tiles),
  // 120 rows 791 -> 712, 168 rows 1165 -> 975; 128 and 256 rows stay 32x32x32 (786/1540; 920/1596 in 40-row tiles);
  // 512/1024/2048 rows 3027/6016/12016 -> 2934/5825/11453.
  static constexpr int kSgRow[4][2] = {{32, 187}, {40, 223}, {48, 266}, {56, 317}};  // (tile rows, ms per row tile)
  static void sg_tile(int M, bool fine, bool& sgw, int& bm, int& bk, int& bn) {
    sgw = false, bk = 64;
    if (fine && M <= 56) sgw = true, bm = (M + 7) / 8 * 8, bn = 32;
    else if (fine && M > 64) {
      int best = 0, cost = 1 << 30;
      for (int i = 0; i < 4; i++)
        if (const int c = (M + kSgRow[i][0] - 1) / kSgRow[i][0] * kSgRow[i][1]; c < cost) best = i, cost = c;
      if (best) sgw = true, bm = kSgRow[best][0], bn = 32;
      else bm = 32, bk = 32, bn = 32;
    }
    else if (M == 24 || M == 40 || M == 48) sgw = true, bm = M, bn = 32;
    else if (M <= 16) bm = 16, bn = 16;
    else if (M <= 32) bm = 32, bn = 16;
    else if (M <= 48) bm = 16, bn = 32;
    else if (M <= 64) bm = 32, bn = 32;
    else bm = 32, bk = 32, bn = 32;
  }
  // Rows the wide linears compute for a step of T rows: they run whole row tiles, so rows up to this count add nothing
  // to the GEMMs (the scheduler's SPEC_FILL spends them as verify rows). T where rows are not padded. The tile stays
  // the same for every count in between (sg_tile's costs only grow with M; W4A8 and QA8 tiles are fixed per regime).
  int fill_rows(int T) const {
    if (!g.nax) {
      if (!sg_tiles || knob::raw(KN::SG_BM) || T < sg_min || T <= wide_max) return T;
      bool sgw;
      int bm, bk, bn;
      sg_tile(T, true, sgw, bm, bk, bn);
      return (T + bm - 1) / bm * bm;
    }
    if (use_w4a8 && T > qmv_max && T < w4a8_max) {  // w4a8: 16-row tiles through 16 rows, 32 above
      static const int TMe = knob::i(KN::W4A8_TM);
      const int TM = TMe ? TMe : T <= 16 ? 16 : 32;
      return std::min((T + TM - 1) / TM * TM, w4a8_max - 1);
    }
    if (qa8_on > 0 && T >= qa8_min) {  // qa8: 32 * WM rows per tile, the same choice as there
      const int ti = qa8_tile >= 0 && qa8_tile < (int)(sizeof kQa8Tiles / sizeof kQa8Tiles[0]) ? qa8_tile : g.cores >= 30 ? 2 : 1;
      const int BM = 32 * kQa8Tiles[ti][0];
      return std::min((T + BM - 1) / BM * BM, max_tokens);
    }
    return T;
  }

  // MLX's NAX quantized matmul (patched: buffer 11 = the weight row length of a K-slice view); mode 1 adds into C.
  void mlx_qmm(Enc& e, const BufRef& A, const QLinear& W, const BufRef& C, int M, int mode, int bm) {
    char name[48];
    if (!g.nax) {  // no neural accelerators: MLX's simdgroup qmm (tile per sg_tile, 128 threads)
      int bm = sg_bm, bk = sg_bk, bn = sg_bn;
      bool sgw = sg_w;
      if (!knob::set(KN::SG_BM)) sg_tile(M, sg_tiles, sgw, bm, bk, bn);
      if (W.ldk && !sgw) sgw = true, bm = bm == 16 ? 16 : 32, bn = 32;  // K-slice views: only the 1x4 copy takes ldw
      if (sgw)
        snprintf(name, sizeof name, "mlx_qmm_sgw_b%d_al%s_%dx%d", W.bits, W.N % bn == 0 ? "true" : "false", bm, bn);
      else if (bm == 32 && bk == 32 && bn == 32)
        snprintf(name, sizeof name, "mlx_qmm_sg_b%d_al%s", W.bits, W.N % 32 == 0 ? "true" : "false");
      else
        snprintf(name, sizeof name, "mlx_qmm_sg_b%d_al%s_%dx%dx%d", W.bits, W.N % bn == 0 ? "true" : "false", bm, bk, bn);
      const BufRef& out = mode == 1 ? tmp : C;
      e.k(g.pso_fc(name, {{40, W.flipped}})).buf(0, W.wq).buf(1, W.s).buf(2, W.b).buf(3, A).buf(4, out).args(5, W.K).args(6, W.N).args(7, M);
      if (sgw) { int ldw = W.ldk ? W.ldk : W.K; e.args(8, ldw); }
      e.groups(S3((W.N + bn - 1) / bn, (M + bm - 1) / bm), S3(128));
      if (mode == 1) {
        ActArgs aa{W.N};
        e.k("add_inplace").buf(0, C).buf(1, tmp).args(2, aa);
        e.threads(S3(W.N, M), S3(256));
      }
      return;
    }
    snprintf(name, sizeof name, "mlx_qmm_b%d_bm%d_al%s", W.bits, bm, W.N % 64 == 0 ? "true" : "false");
    const BufRef& out = mode == 1 ? tmp : C;
    int zero = 0;
    e.k(g.pso_fc(name, {{40, W.flipped}})).buf(0, W.wq).buf(1, W.s).buf(2, W.b).buf(3, A).buf(4, out).args(5, W.K).args(6, W.N).args(7, M);
    e.args(8, zero).args(11, W.ldk);  // patched: activation / weight row lengths (0 = K)
    e.groups(S3((W.N + 63) / 64, (M + bm - 1) / bm), S3(128));
    if (mode == 1) {
      ActArgs aa{W.N};
      e.k("add_inplace").buf(0, C).buf(1, tmp).args(2, aa);
      e.threads(S3(W.N, M), S3(256));
    }
  }

  // defer: a split-K residual (mode 1) result may leave its reduce to the next rmsnorm_for of C.
  void gemm(Enc& e, const BufRef& A, const QLinear& W, const BufRef& C, int M, int mode, bool defer = false) {
    flush_split(e);
    // Flipped weights: qmv4/qmv8 (xr), WxA8, and MLX's qmm / our split-K (function constant 40) all flip back.
    if (W.ldk && (M <= qmv_max || W.bits == 16 || a8_ready)) { fprintf(stderr, "K-slice view off the qmm path\n"); exit(1); }
    if (W.ldk) { mlx_qmm(e, A, W, C, M, mode, M <= 32 ? 32 : 64); return; }  // K-slice views: MLX's qmm only
    if (pf8_route(W, M)) { pf8(e, A, W, C, M, mode); return; }
    if (qa8_route(W, M)) { qa8(e, A, W, C, M, mode); return; }
    if (wide_route(W, M) && !a8_ready) { qmv_wide(e, A, W, C, M, mode); return; }
    if (lane_route(W, M) && !a8_ready) { lane(e, A, W, C, M, mode); return; }
    if (qmst_route(W, M) && !a8_ready) { qmst(e, A, W, C, M, mode); return; }
    if (w4a8_route(W, M)) { w4a8(e, A, W, C, M, mode, defer && defer_split && mode == 1); return; }
    if (a8_ready) { fprintf(stderr, "a8_ready with a non-W4A8 GEMM\n"); exit(1); }
    GemmArgs a{M, W.N, W.K, !W.flipped ? 0 : W.bits == 4 ? 0x8888 : (int)0x80808080u};
    char name[48];
    if (W.bits == 16) {
      if (M <= 2 && W.K % 512 == 0) {
        snprintf(name, sizeof name, "gemv16_r%d_m%d", M <= 1 ? 1 : 2, mode);
        e.k(name).buf(0, A).buf(1, W.wq).buf(4, C).args(5, a);
        e.groups(S3((M + 1) / 2, (W.N + 7) / 8), S3(64));
        return;
      }
      if (M <= 64) {
        // Split K: a 64x64 output tile grid this small (N=5120: 80 tiles) cannot fill the GPU.
        const int tiles_n = (W.N + 63) / 64, tiles_m = (M + 63) / 64, tiles = tiles_n * tiles_m;
        int S = 1;
        for (int c : {16, 8, 4, 2})
          if (tiles * c <= 2560 && c * M <= kSplitRows && W.K / c >= 256) { S = c; break; }
        int part = (W.K / S + 255) / 256 * 256;
        S = (W.K + part - 1) / part;
        MlxSplitKParams sp{M, W.N, W.K, W.K, W.K, W.N, tiles_n, tiles_m, S, M * W.N, part, 0, part / 256};
        auto pso = g.pso_fc("mlx_gemm_splitk_bf16_nt_bm64_bn64_bk256", {{200, M % 64 == 0}, {201, W.N % 64 == 0}});
        e.k(pso).buf(0, A).buf(1, W.wq).buf(2, splitk).args(3, sp);
        e.groups(S3(tiles * S, 1, 1), S3(128));
        ReduceArgs ra{M, W.N, S, mode == 1};
        e.k("splitk_reduce").buf(0, splitk).buf(1, C).args(2, ra);
        e.threads(S3(W.N, M), S3(256));
        return;
      }
      // MLX NAX bf16 GEMM (transposed weights); mode 1 adds the result into C afterwards.
      const bool big = M >= 512;
      const int BM = big ? 128 : 64, BN = 128, BK = big ? 512 : 256;
      MlxGemmParams gp{M, W.N, W.K, W.K, W.K, W.N, (W.N + BN - 1) / BN, (M + BM - 1) / BM, 0, 0, 0, 0, W.K / BK, 0};
      auto pso = g.pso_fc(big ? "mlx_gemm_bf16_nt_bm128_bn128_bk512" : "mlx_gemm_bf16_nt_bm64_bn128_bk256",
                          {{10, false}, {100, false}, {110, false}, {200, M % BM == 0}, {201, W.N % BN == 0},
                           {202, W.K % BK == 0}});
      const BufRef& out = mode == 1 ? tmp : C;
      e.k(pso).buf(0, A).buf(1, W.wq).buf(3, out).args(4, gp);
      e.groups(S3(gp.tiles_n, gp.tiles_m, 1), S3(big ? 512 : 256));
      if (mode == 1) {
        ActArgs aa{W.N};
        e.k("add_inplace").buf(0, C).buf(1, tmp).args(2, aa);
        e.threads(S3(W.N, M), S3(256));
      }
      return;
    }
    // Narrow output, long K (Flash-Next's hyper-connection down projections: 384 x 10,240): the GEMV gives N / 8
    // threadgroups, too few to stream the weights at bandwidth; the split-K path below spreads K instead.
    static const int narrow_n = knob::i(KN::QMV_NARROW_N);  // Flash-Next B=1 18.83 -> 17.02 ms
    const bool narrow = W.N <= narrow_n && W.K >= 4096 && (W.bits == 4 || W.bits == 8);
    if (M <= qmv_max && W.K % 64 == 0 && !narrow) {  // any K % 64 (the GEMVs skip a partial tail block)
      int R = M <= 1 ? 1 : qmv_rows;
      snprintf(name, sizeof name, "qmv%d_r%d_m%d", W.bits, R, mode);
      e.k(name).buf(0, A).buf(1, W.wq).buf(2, W.s).buf(3, W.b).buf(4, C).args(5, a);
      e.groups(S3((M + R - 1) / R, (W.N + 7) / 8), S3(64));
      return;
    }
    if (W.bits == 4 && M <= qmvt_max && W.K % 512 == 0) {
      int R = M <= 8 ? 8 : 16;
      snprintf(name, sizeof name, "qmvt4_r%d_m%d", R, mode);
      e.k(name).buf(0, A).buf(1, W.wq).buf(2, W.s).buf(3, W.b).buf(4, C).args(5, a);
      e.groups(S3((M + R - 1) / R, (W.N + 7) / 8), S3(64));
      return;
    }
    int bm = M <= 32 ? 32 : 64;
    int tiles = (W.N + 63) / 64 * ((M + bm - 1) / bm);
    if (tiles < 640 && g.nax) {  // qmm_splitk is built on the NAX tiles
      // Narrow output: split K so the GPU has enough threadgroups, then reduce (and add the residual).
      int S = 1;
      for (int c : {16, 8, 4, 2})
        if ((W.K / 64) % c == 0 && tiles * c <= 2560 && c * M <= kSplitRows) { S = c; break; }
      if (S > 1) {
        SplitArgs sa{M, W.N, W.K, W.K / S};
        snprintf(name, sizeof name, "qmm_splitk_b%d_bm%d", W.bits, bm);
        e.k(g.pso_fc(name, {{40, W.flipped}})).buf(0, W.wq).buf(1, W.s).buf(2, W.b).buf(3, A).buf(4, splitk).args(5, sa);
        e.groups(S3((W.N + 63) / 64, (M + bm - 1) / bm, S), S3(128));
        ReduceArgs ra{M, W.N, S, mode == 1};
        e.k("splitk_reduce").buf(0, splitk).buf(1, C).args(2, ra);
        e.threads(S3(W.N, M), S3(256));
        return;
      }
    }
    mlx_qmm(e, A, W, C, M, mode, bm);
  }

  // The next GEMM's int8 activations are already in a8u/a8x (written by a fused producer: rmsnorm_a8, silu_mul_a8).
  bool a8_ready = false;
  // A split-K residual GEMM whose reduce was deferred into the next rmsnorm (splitk_res_norm): its target buffer,
  // rows and splits. flush_split() runs the plain reduce when something else needs the buffer first.
  struct PendingSplit { BufRef C; int M = 0, N = 0, S = 0; } pending;
  // Off by default: splitk_res_norm runs one threadgroup per row, and at 8 rows that is slower than the parallel
  // splitk_reduce it replaces (Studio, 8-row verify step 23.9 -> 24.7 ms) although it saves ~290 dispatches.
  bool defer_split = knob::on(KN::DEFER_SPLIT);
  void flush_split(Enc& e) {
    if (!pending.S) return;
    ReduceArgs ra{pending.M, pending.N, pending.S, 1};
    e.k("splitk_reduce").buf(0, splitk).buf(1, pending.C).args(2, ra);
    e.threads(S3(pending.N, pending.M), S3(256));
    pending.S = 0;
  }
  int fuse_a8 = knob::i(KN::FUSE_A8);  // 0 off, 1 silu_mul_a8, 3 also rmsnorm_a8
  bool w4a8_route(const QLinear& W, int M) const { return W.flipped && M > qmv_max && M < w4a8_max && !qmst_route(W, M) && !lane_route(W, M) && !wide_route(W, M); }
  // No neural accelerators (M3/M4): MLX's qmv_wide for small blocks (verify rows), whose int8 matmul2d is emulated.
  // WIDE_MIN..WIDE_MAX rows (WIDE_MAX=0: off), WIDE_NV vectors per threadgroup (MLX caps it at 5), WIDE_KL lanes per row.
  int wide_min = knob::i(KN::WIDE_MIN);  // M3 Ultra decode: qmv4 30.0 ms, qmv_wide 27.2
  // WIDE_MAX: 10 with SG_TILES=0 (M3 Ultra: 8 rows 57 vs 69 ms (W4A8), 12 rows 78 vs 69); 5 with the 8-row tile (M3 Max,
  // ms per 27B step, 3/4/5 rows 59.5/69.7/83.1 against 85-86 for the tile; two wide tiles: 6/7/8 rows 109/136/136).
  int wide_max = knob::i(KN::WIDE_MAX, sg_tiles ? 5 : 10);
  int wide_nv = knob::i(KN::WIDE_NV);
  int wide_kl = knob::i(KN::WIDE_KL);  // 0: 16 lanes up to 3 rows, else 8
  bool wide_route(const QLinear& W, int M) const {
    return !g.nax && M >= wide_min && M <= wide_max && !W.ldk && (W.bits == 4 || W.bits == 8) && W.K % 64 == 0;
  }
  void qmv_wide(Enc& e, const BufRef& A, const QLinear& W, const BufRef& C, int M, int mode) {
    const int tiles = (M + wide_nv - 1) / wide_nv, nv = (M + tiles - 1) / tiles;  // fewest tiles, smallest NV
    char name[48];
    const int kl = wide_kl ? wide_kl : M <= 3 ? 16 : 8;
    snprintf(name, sizeof name, "mlx_qmv_wide_b%d_nv%d_kl%d", W.bits, nv, kl);
    const BufRef& out = mode == 1 ? tmp : C;
    const int rows_tg = 2 * 32 / kl;
    e.k(g.pso_fc(name, {{40, W.flipped}})).buf(0, W.wq).buf(1, W.s).buf(2, W.b).buf(3, A).buf(4, out).args(5, W.K).args(6, W.N).args(7, M);
    e.groups(S3(tiles, (W.N + rows_tg - 1) / rows_tg), S3(32, 2));
    if (mode == 1) {
      ActArgs aa{W.N};
      e.k("add_inplace").buf(0, C).buf(1, tmp).args(2, aa);
      e.threads(S3(W.N, M), S3(256));
    }
  }
};

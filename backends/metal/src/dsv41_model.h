// DeepSeek-V4.1-Flash for serving (2026-11-20): the whole model resident, many sequences per step. Built from the
// first-light kernels of kernels/model/dsv41.metal (gated layer by layer against tools/dsv41_ref.py, see tools/ds_fwd.mm);
// numerics are bf16 activations (no QAT fake-quant). Engram tables stay on disk: each step preads only the rows its
// tokens hash to.
//
// Per sequence (DsSeq): the last W-1 window rows of every layer; for each KV source layer its compressed rows and index
// keys (capacity fixed at creation: max context / ratio), and, at ratio 2, the pending odd token (compressor kv | gate)
// that completes its group in a later step; the token history (Engram n-grams). No recurrent state elsewhere: the
// hyper-connection streams and pre-mixes live only inside a step.
//
// step(): rows of several sequences (prefill chunks and single decode rows) go through every layer together for the
// row-wise parts (hyper-connections, norms, projections, MoE); attention, compression and the indexer run per sequence.
// The indexer's top-k (and the candidate blocks of the candidate source) is chosen on the host, so each index-source
// layer costs one GPU round trip.
#pragma once
#include <algorithm>
#include <array>
#include <tuple>
#include <atomic>
#include <cmath>
#include <functional>
#include <map>
#include <memory>
#include <vector>
#include <dispatch/dispatch.h>
#include <dirent.h>
#include <fcntl.h>
#include <limits.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include "backend/metal/gpu.h"
#include "mxq.h"
#include "ops/ogq.h"
#include "dsv41.h"
#include "core/config.h"
#include "core/json.h"
#include "ops/lmqa_decode.h"
#include "models/dsv41/exl3.h"

struct DsLin {
  MxLinear mx;
  BufRef bf;
  int N = 0, K = 0;
  bool is_mx = false;
  bool tiled = false;  // repacked tile-major (ds_tile_mx8, 32-row tiles): only ds_mm8t may read it
};
inline DsLin ds_load_lin(Gpu& g, const Checkpoint& ck, const std::string& p) {
  DsLin l;
  if (ck.has(p + ".trellis")) {  // EXL3 pack (models/dsv41/exl3.h): folded to bf16 at load
    l.bf = x3_fold(g, ck, p, l.K, l.N);
    return l;
  }
  const TensorInfo& w = ck.info(p + ".weight");
  if (w.dtype == "F16") {  // EXL3 packs keep small linears as F16 (BF16 / FP8 values in the release: exact in BF16)
    if (w.shape.size() != 2) ck.reject(p + ".weight", "expected a 2-D F16 linear");
    l.bf = x3_load_f16_as(g, ck, p + ".weight", "BF16");
    l.N = (int)w.shape[0]; l.K = (int)w.shape[1];
    return l;
  }
  if (w.dtype == "U32") {
    if (ck.has(p + ".biases")) ck.reject(p + ".weight", "affine-quantized linears are not supported here");
    const TensorInfo& s = ck.info(p + ".scales");
    l.mx = load_mx(g, ck, p, (int)(w.shape[1] * 32 / (s.shape[1] * 32)));
    l.N = l.mx.N; l.K = l.mx.K; l.is_mx = true;
  } else {
    if (w.dtype != "BF16") ck.reject(p + ".weight", "expected BF16 or MX weights");
    l.bf = ck.load(g, p + ".weight");
    l.N = (int)w.shape[0]; l.K = (int)w.shape[1];
  }
  return l;
}
// C [M, N] (row stride ldd) = A [M, K] (row stride lda) x W [N, K]^T, bf16, through the vendored MLX NAX GEMM.
struct DsGemmP {
  int M, N, K, lda, ldb, ldd, tiles_n, tiles_m;
  int64_t batch_stride_a, batch_stride_b, batch_stride_d;
  int swizzle_log, gemm_k_iterations_aligned, batch_ndim;
};
inline void ds_gemm_bf16(Gpu& g, Enc& e, const BufRef& A, int lda, const BufRef& W, const BufRef& C, int ldd, int M, int N, int K) {
  const bool big = M >= 512;
  const int BM = big ? 128 : 64, BN = 128, BK = big ? 512 : 256;
  DsGemmP gp{M, N, K, lda, K, ldd, (N + BN - 1) / BN, (M + BM - 1) / BM, 0, 0, 0, 0, K / BK, 0};
  auto pso = g.pso_fc(big ? "mlx_gemm_bf16_nt_bm128_bn128_bk512" : "mlx_gemm_bf16_nt_bm64_bn128_bk256",
                      {{10, false}, {100, false}, {110, false}, {200, M % BM == 0}, {201, N % BN == 0}, {202, K % BK == 0}});
  e.k(pso).buf(0, A).buf(1, W).buf(3, C).args(4, gp);
  e.groups(MTLSizeMake(gp.tiles_n, gp.tiles_m, 1), MTLSizeMake(big ? 512 : 256, 1, 1));
}
// Row thresholds for the GEMV -> GEMM switch (DS_QMV_ROWS: MX qmv up to this many rows, MLX's default 8;
// DS_GEMM16_ROWS: bf16 GEMM from this many rows, 16). A GEMV re-reads the weights for every row.
inline const int ds_qmv_rows = knob::i(KN::DS_QMV_ROWS);
inline const int ds_gemm16_rows = knob::i(KN::DS_GEMM16_ROWS);
// Scratch for the dense A8 path (one projection at a time: only used outside phase sections), set up by Dsv41::load.
struct DsA8Dense { BufRef qa, sa, tiles, cnt, zero, iota; int max_rows = 0, rows = 0; };
inline DsA8Dense ds_a8d;
inline bool ds_a8d_ok(const DsLin& l, int T) {
  return ds_a8d.rows > 0 && T >= ds_a8d.rows && T <= ds_a8d.max_rows && l.is_mx && l.mx.bits == 8 && l.mx.w8.buf != nil;
}
// DS_ROWS (p20-ds step 3): steps of at most this many rows run the decode row kernels (kernels/model/dsv41_dec.metal
// ds_rows: 32 B of weights per lane, every row of the step from one weight read, fixed fp32 order). 0 = MLX qmv /
// ds_gemv.
inline const int ds_rows_max = knob::i(KN::DS_ROWS);
// y[z][r][n] = x[z][r] . W[z][n] for T <= 8 rows: wt 0 MXFP8 (W codes, S scales), 1 bf16 (S unused); f32 or bf16 out.
// Element strides: ldx / ldy per row, xz / wz / sz / yz per z (wz in weight elements; MXFP8: bytes of codes).
// PROF_KERNELS only: the dense row / tile kernels' table rows also name the shape (N x K) and rows, so one kernel
// instance shared by several projections is split by projection.
inline void ds_prof_shape(Enc& e, int N, int K, int T) {
  if (!Enc::prof) return;
  char b[48];
  snprintf(b, sizeof b, " [%dx%d T%d]", N, K, T);
  e.pname += b;
}
// DS_ROWS_TCHK state (diagnostic): the reference scratch, one result slot per checked call, and each call's shape.
inline bool ds_rowst_bypass = false;
inline int ds_rowst_on = knob::i(KN::DS_ROWS_T);  // tools may flip it
inline int ds_rowst_min = std::max(2, knob::i(KN::DS_ROWS_T_MIN));
struct DsRowstChk {
  static constexpr size_t kSlots = 1 << 18;
  BufRef ref, slots;
  size_t ref_bytes = 0;
  int next = 0;
  struct Sh { int wt, N, K, T; };
  std::vector<Sh> shape;
};
inline DsRowstChk ds_rowst_chk;
// Prints the DS_ROWS_TCHK totals (call after the GPU work finished): calls and differing calls per (wt, N, K, T).
inline void ds_rowst_report() {
  if (ds_rowst_chk.next == 0) return;
  std::map<std::tuple<int, int, int, int>, std::array<long, 3>> m;  // calls, calls that differ, bytes that differ
  long calls = 0, bad = 0, pend = 0;
  const int* sl = ds_rowst_chk.slots.ptr<int>();
  for (int i = 0; i < ds_rowst_chk.next; i++) {
    const auto& h = ds_rowst_chk.shape[i];
    auto& v = m[{h.wt, h.N, h.K, h.T}];
    if (sl[i] < 0) { pend++; continue; }
    v[0]++; calls++;
    if (sl[i] > 0) { v[1]++; v[2] += sl[i]; bad++; }
  }
  printf("rowst check (DS_ROWS_TCHK): %ld calls compared, %ld differ from the reference row kernels (%ld not run)\n", calls, bad, pend);
  for (auto& [k, v] : m)
    printf("  wt %d N %6d K %5d T %d: %ld calls, %ld differ, %ld bytes differ\n", std::get<0>(k), std::get<1>(k), std::get<2>(k),
           std::get<3>(k), v[0], v[1], v[2]);
}
// Knock-outs (timing only: the output is garbage): ds_gen --kos sets this to ",a,b," between timed runs. Items: "dense"
// (every ds_rows_run call), "NxK" (that shape), "x" (the routed experts' gather GEMVs). Empty (always, outside
// ds_gen --kos): nothing is skipped.
inline std::string ds_ko;
inline bool ds_ko_hit(const char* item) { return !ds_ko.empty() && ds_ko.find(std::string(",") + item + ",") != std::string::npos; }
inline bool ds_ko_shape(int N, int K) {
  if (ds_ko.empty()) return false;
  if (ds_ko_hit("dense")) return true;
  char b[32];
  snprintf(b, sizeof b, "%dx%d", N, K);
  return ds_ko_hit(b);
}
inline void ds_rows_run(Gpu& g, Enc& e, int wt, const BufRef& W, const BufRef& S, const BufRef& x, int ldx, const BufRef& y,
                        int ldy, int N, int K, int T, bool f32, int Z = 1, long xz = 0, long wz = 0, long sz = 0, long yz = 0) {
  if (!ds_ko.empty() && ds_ko_shape(N, K)) return;
  static const int nc1 = knob::i(KN::DS_ROWS_NC);  // one-row calls: columns a lane group (2 or 4; else ds_rows)
  static const char* const wtn[3] = {"mx8", "bf16", "m8b"};  // wt 2: MXFP8 codes of a bf16 tensor, bf16 arithmetic
  if (T == 1 && wt != 2 && (nc1 == 2 || nc1 == 4)) {
    static id<MTLComputePipelineState> p1[2][3][2][2] = {};
    const int chunk1 = wt == 0 ? 32 : 16, ncg = K / chunk1;
    const int li1 = ncg % 32 == 0 ? 0 : ncg % 8 == 0 ? 1 : 2, lpc1 = li1 == 0 ? 32 : li1 == 1 ? 8 : 4;
    auto& q = p1[wt][li1][nc1 == 4][f32];
    if (!q) {
      char n[64];
      snprintf(n, sizeof n, "ds_rows1_%s_l%d_c%d_%s", wt == 0 ? "mx8" : "bf16", lpc1, nc1, f32 ? "f" : "b");
      q = g.pso_ptr(n);
      g.pso_names[(__bridge void*)q] = n;
    }
    struct { int N, K, T, ldx, ldy; long xz, wz, sz, yz; } a1{N, K, 1, ldx, ldy, xz, wt == 0 ? wz / 4 : wz, sz, yz};
    e.k(q).buf(0, W).buf(1, wt == 0 ? S : W).buf(2, x).buf(3, y).args(4, a1);
    ds_prof_shape(e, N, K, T);
    const int cols = 8 * (32 / lpc1) * nc1;
    e.groups(MTLSizeMake((N + cols - 1) / cols, 1, Z), MTLSizeMake(256, 1, 1));
    return;
  }
  // DS_ROWS_T (config.h, default 7 from 4 rows; kernels/model/dsv41_rowst.metal; a bit mask of weight types: 1 MXFP8, 2 bf16, 4 MXFP8 codes
  // of bf16 (WOA8), 7 all): multi-row calls of DS_ROWS_T_MIN (4) .. any rows on
  // simdgroup_float8x8 tiles of 8 columns x 8 rows, the one-row kernels' bits (LPC 32 / 8; LPC 4 keeps ds_rowsc).
  // DS_ROWS_TCHK=1 (diagnostic): every such call also runs the ds_rowsc / ds_rows reference into a scratch and counts
  // differing bytes per call on the GPU (ds_rowst_report()).
  if (((ds_rowst_on >> wt) & 1) && T >= ds_rowst_min && !ds_rowst_bypass && N % 8 == 0) {
    const int chunkt = wt == 0 ? 32 : 16, nct = K / chunkt;
    const int lpct = nct % 32 == 0 ? 32 : nct % 8 == 0 ? 8 : 0;
    if (lpct > 0) {
      static id<MTLComputePipelineState> pt[3][2][2] = {};
      auto& q = pt[wt][lpct == 8][f32];
      if (!q) {
        char n[48];
        snprintf(n, sizeof n, "ds_rowst_%s_l%d_%s", wtn[wt], lpct, f32 ? "f" : "b");
        q = g.pso_ptr(n);
        g.pso_names[(__bridge void*)q] = n;
      }
      struct { int N, K, T, ldx, ldy; long xz, wz, sz, yz; } at{N, K, T, ldx, ldy, xz, wt == 0 ? wz / 4 : wz, sz, yz};
      e.k(q).buf(0, W).buf(1, wt != 1 ? S : W).buf(2, x).buf(3, y).args(4, at);
      ds_prof_shape(e, N, K, T);
      e.groups(MTLSizeMake(N / 8, (T + 7) / 8, Z), MTLSizeMake(256, 1, 1));
      static const bool chk = knob::on(KN::DS_ROWS_TCHK);
      if (chk && ds_rowst_chk.next < (int)ds_rowst_chk.kSlots) {
        const int es = f32 ? 4 : 2;
        const size_t need = ((size_t)(Z - 1) * yz + (size_t)(T - 1) * ldy + N) * es;
        if (!ds_rowst_chk.ref.buf || ds_rowst_chk.ref_bytes < need) {
          ds_rowst_chk.ref_bytes = std::max(need, (size_t)64 << 20);
          ds_rowst_chk.ref = g.alloc(ds_rowst_chk.ref_bytes);
        }
        if (!ds_rowst_chk.slots.buf) {
          ds_rowst_chk.slots = g.alloc(ds_rowst_chk.kSlots * 4);
          memset(ds_rowst_chk.slots.ptr<int>(), 0xFF, ds_rowst_chk.kSlots * 4);
        }
        e.bar();
        ds_rowst_bypass = true;
        ds_rows_run(g, e, wt, W, S, x, ldx, ds_rowst_chk.ref, ldy, N, K, T, f32, Z, xz, wz, sz, yz);
        ds_rowst_bypass = false;
        e.bar();
        const int slot = ds_rowst_chk.next++;
        ds_rowst_chk.shape.push_back({wt, N, K, T});
        struct { int N, T, ldy, Z, es, slot; long yz; } ca{N, T, ldy, Z, es, slot, yz};
        e.k("ds_rowst_cmp").buf(0, y).buf(1, ds_rowst_chk.ref).buf(2, ds_rowst_chk.slots).args(3, ca);
        e.groups(MTLSizeMake(1, 1, 1), MTLSizeMake(256, 1, 1));
        e.bar();
      }
      return;
    }
  }
  static const int mc8 = knob::i(KN::DS_ROWS_MC);  // multi-row calls: columns a lane group (2 or 4; else ds_rows)
  static const int mcb = knob::i(KN::DS_ROWS_MCB);  // the same for bf16 weights (0: as DS_ROWS_MC)
  const int mc = wt == 1 && mcb > 0 && (mc8 == 2 || mc8 == 4) ? mcb : mc8;
  if (T >= 2 && (mc == 2 || mc == 4)) {  // T > 8: the 8-row instance, one row tile a grid row (same per-row bits)
    static id<MTLComputePipelineState> pm[3][3][2][4][2] = {};
    const int chunkm = wt == 0 ? 32 : 16, ncg = K / chunkm;
    const int lim = ncg % 32 == 0 ? 0 : ncg % 8 == 0 ? 1 : 2, lpcm = lim == 0 ? 32 : lim == 1 ? 8 : 4;
    const int rim = T <= 2 ? 0 : T <= 4 ? 1 : T <= 6 ? 2 : 3, RTm = rim == 0 ? 2 : rim == 1 ? 4 : rim == 2 ? 6 : 8;
    auto& q = pm[wt][lim][mc == 4][rim][f32];
    if (!q) {
      char n[64];
      static const bool rx = knob::i(KN::DS_ROWS_X, 0) > 0;  // env while config.h is frozen
      if (rx && wt == 0) snprintf(n, sizeof n, "ds_rowsx_mx8_l%d_c%d_r%d_%s", lpcm, mc, RTm, f32 ? "f" : "b");
      else snprintf(n, sizeof n, "ds_rowsc_%s_l%d_c%d_r%d_%s", wtn[wt], lpcm, mc, RTm, f32 ? "f" : "b");
      q = g.pso_ptr(n);
      g.pso_names[(__bridge void*)q] = n;
    }
    struct { int N, K, T, ldx, ldy; long xz, wz, sz, yz; } am{N, K, T, ldx, ldy, xz, wt == 0 ? wz / 4 : wz, sz, yz};
    e.k(q).buf(0, W).buf(1, wt != 1 ? S : W).buf(2, x).buf(3, y).args(4, am);
    ds_prof_shape(e, N, K, T);
    const int cols = 8 * (32 / lpcm) * mc;
    e.groups(MTLSizeMake((N + cols - 1) / cols, (T + RTm - 1) / RTm, Z), MTLSizeMake(256, 1, 1));
    return;
  }
  static id<MTLComputePipelineState> pc[3][3][4][2] = {};
  static const int ru = knob::i(KN::DS_ROWS_U);  // loads issued ahead (2 or 4: ds_rowsu; else ds_rows)
  const int chunk = wt == 0 ? 32 : 16, nc = K / chunk;
  const int li = nc % 32 == 0 ? 0 : nc % 8 == 0 ? 1 : 2, lpc = li == 0 ? 32 : li == 1 ? 8 : 4;
  static const int r1 = knob::i(KN::DS_ROWS_R1);  // the instance one-row calls use (same per-row bits at any RT)
  const int Te = T == 1 ? r1 : T;
  const int ri = Te <= 1 ? 0 : Te <= 2 ? 1 : Te <= 4 ? 2 : 3, RT = 1 << ri;
  auto& p = pc[wt][li][ri][f32];
  if (!p) {
    char n[64];
    if ((ru == 2 || ru == 4) && wt != 2) snprintf(n, sizeof n, "ds_rowsu%d_%s_l%d_r%d_%s", ru, wt == 0 ? "mx8" : "bf16", lpc, RT, f32 ? "f" : "b");
    else snprintf(n, sizeof n, "ds_rows_%s_l%d_r%d_%s", wtn[wt], lpc, RT, f32 ? "f" : "b");
    p = g.pso_ptr(n);
    g.pso_names[(__bridge void*)p] = n;  // PROF_KERNELS names it
  }
  struct { int N, K, T, ldx, ldy; long xz, wz, sz, yz; } a{N, K, T, ldx, ldy, xz, wt == 0 ? wz / 4 : wz, sz, yz};
  e.k(p).buf(0, W).buf(1, wt != 1 ? S : W).buf(2, x).buf(3, y).args(4, a);
  ds_prof_shape(e, N, K, T);
  const int cols = 8 * (32 / lpc);
  e.groups(MTLSizeMake((N + cols - 1) / cols, (T + RT - 1) / RT, Z), MTLSizeMake(256, 1, 1));
}
// ds_mm8 / ds_mm16 (kernels/model/dsv41_mma.metal): the same product on matmul2d row tiles (TM 8 or 16 rows, KSG
// simdgroups split K inside a threadgroup, summed in a fixed order; KC groups of activations staged a chunk, mx8 only).
// N % 32 == 0, K % 64 == 0, T <= TM. wz in weight elements (bytes of codes for mx8), sz in scale bytes.
struct DsMmCfg { int tm = 8, ksg = 4, kc = 2, tn = 0; bool ah = false; int np = 1; int ws = 0; };  // ws > 0: ds_mm8w with KS = ws (ah)  // tn: 0 MLX layout, 32 / 64 tile-major (ds_tile_*); ah: x is half (ds_mm8h, tn 32)
inline void ds_mm_run(Gpu& g, Enc& e, int wt, const BufRef& W, const BufRef& S, const BufRef& x, int ldx, const BufRef& y,
                      int ldy, int N, int K, int T, bool f32, int Z, long xz, long wz, long sz, long yz, DsMmCfg c) {
  char n[64];
  if (wt == 0 && c.ah && c.ws) snprintf(n, sizeof n, "ds_mm8w_m%d_s%d_k%d_%s", c.tm, c.ksg, c.ws, f32 ? "f" : "b");
  else if (wt == 0 && c.ah) snprintf(n, sizeof n, "ds_mm8h_m%d_s%d_p%d_%s", c.tm, c.ksg, c.np, f32 ? "f" : "b");
  else if (wt == 0) {
    if (c.tn) snprintf(n, sizeof n, "ds_mm8t%d_m%d_s%d_k%d_%s", c.tn, c.tm, c.ksg, c.kc, f32 ? "f" : "b");
    else snprintf(n, sizeof n, "ds_mm8_m%d_s%d_k%d_%s", c.tm, c.ksg, c.kc, f32 ? "f" : "b");
  } else snprintf(n, sizeof n, "ds_mm16%s_m%d_s%d_%s", c.tn ? "t" : "", c.tm, c.ksg, f32 ? "f" : "b");
  static std::map<std::string, id<MTLComputePipelineState>> cache;
  auto& q = cache[n];
  if (!q) {
    q = g.pso_ptr(n);
    g.pso_names[(__bridge void*)q] = n;
  }
  struct { int N, K, T, ldx, ldy; long xz, wz, sz, yz; } am{N, K, T, ldx, ldy, xz, wz, sz, yz};
  e.k(q).buf(0, W).buf(1, wt == 0 ? S : W).buf(2, x).buf(3, y).args(4, am);
  ds_prof_shape(e, N, K, T);
  const int tn = wt == 0 && c.tn == 64 ? 64 : 32;
  e.groups(MTLSizeMake(N / tn, 1, Z), MTLSizeMake(32 * c.ksg, 1, 1));
}
// Tile-major repack in place (host, unified memory; the GPU must not be using the buffers). mx8: codes [Z][N][K] ->
// per tile of TN rows and 32-group one TN x 32 block; scales [Z][N][K/32] -> per (tile, group) TN bytes. bf16 [Z][N][K]
// -> per tile of 32 rows and 64-group one 32 x 64 block.
inline void ds_tile_bytes(uint8_t* base, int Z, int N, int K, int TN, int gb, int es) {
  // generic: rows of K elements of es bytes, groups of gb elements; block (t, g) = TN rows x gb elements
  const size_t rowb = (size_t)K * es, mat = (size_t)N * rowb, blk = (size_t)gb * es;
  const int nG = K / gb;
  std::vector<uint8_t> tmp(mat);
  for (int z = 0; z < Z; z++) {
    uint8_t* m = base + z * mat;
    memcpy(tmp.data(), m, mat);
    dispatch_apply((size_t)(N / TN), dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t t) {
      for (int g = 0; g < nG; g++)
        for (int c = 0; c < TN; c++)
          memcpy(m + (((size_t)t * nG + g) * TN + c) * blk, tmp.data() + ((size_t)t * TN + c) * rowb + (size_t)g * blk, blk);
    });
  }
}
inline void ds_tile_mx8(const BufRef& w, const BufRef& s, int Z, int N, int K, int TN) {
  ds_tile_bytes(w.ptr<uint8_t>(), Z, N, K, TN, 32, 1);
  ds_tile_bytes(s.ptr<uint8_t>(), Z, N, K / 32, TN, 1, 1);
}
inline void ds_tile_bf16(const BufRef& w, int Z, int N, int K) { ds_tile_bytes(w.ptr<uint8_t>(), Z, N, K, 32, 64, 2); }
// DS_WOA8 (env, opt-in while config.h is frozen): a lossless MXFP8 re-encode of a bf16 tensor at load (attn.wo_a: the
// oQ4e checkpoint stores it as bf16, but every value is the release checkpoint's E4M3 code x E8M0 32 x 32 block scale,
// checked 22 Nov on layers 0/3/21/39). Per 32-group of a row: the smallest power-of-two scale that fits the group's
// amax under 448, then every value must encode exactly; on any miss it returns false and the caller keeps bf16. The
// row kernels' wt 2 (ds_rows / ds_rowsc "m8b") decode code x scale to the same fp32 value and run wt 1's fma order,
// so outputs are bit-identical at half the weight bytes.
inline bool ds_e4m3_enc(float x, uint8_t& code) {  // exact only
  const uint8_t sg = std::signbit(x) ? 0x80 : 0;
  const float a = std::fabs(x);
  if (a == 0.f) { code = sg; return true; }
  int e;
  const float fr = std::frexp(a, &e);  // a = fr * 2^e, fr in [0.5, 1)
  int E = e - 1;                       // a = (2 fr) 2^E
  if (E >= -6) {
    if (E > 8) return false;
    const float m8 = (std::ldexp(a, -E) - 1.f) * 8.f;
    const int m = (int)m8;
    if ((float)m != m8 || (E == 8 && m == 7)) return false;
    code = sg | (uint8_t)((E + 7) << 3) | (uint8_t)m;
    return true;
  }
  const float m8 = std::ldexp(a, 9);  // subnormal: m x 2^-9
  const int m = (int)m8;
  if ((float)m != m8 || m < 1 || m > 7) return false;
  code = sg | (uint8_t)m;
  return true;
}
inline bool ds_mx8_from_bf16(Gpu& g, const BufRef& bf, size_t n, BufRef& codes, BufRef& scales) {
  codes = g.alloc(n);
  scales = g.alloc(n / 32);
  const uint16_t* w = bf.ptr<uint16_t>();
  uint8_t* c = codes.ptr<uint8_t>();
  uint8_t* sc = scales.ptr<uint8_t>();
  std::atomic<long> bad_{0};
  std::atomic<long>* bad = &bad_;
  const size_t nG = n / 32, chunk = 4096;
  dispatch_apply((nG + chunk - 1) / chunk, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t t) {
    for (size_t gi = t * chunk; gi < std::min(nG, (t + 1) * chunk); gi++) {
      float v[32], amax = 0.f;
      for (int i = 0; i < 32; i++) {
        const uint32_t u = (uint32_t)w[gi * 32 + i] << 16;
        memcpy(&v[i], &u, 4);
        amax = std::max(amax, std::fabs(v[i]));
      }
      int k = 0;
      if (amax > 0.f) {
        int e;
        std::frexp(amax, &e);
        k = (e - 1) - 8;                          // amax / 2^k in [256, 512)
        if (std::ldexp(amax, -k) > 448.f) k++;
      }
      if (k + 127 < 1 || k + 127 > 254) { (*bad)++; continue; }
      sc[gi] = (uint8_t)(k + 127);
      for (int i = 0; i < 32; i++) {
        uint8_t q;
        if (!ds_e4m3_enc(std::ldexp(v[i], -k), q)) { (*bad)++; break; }
        c[gi * 32 + i] = q;
        // the kernel's decode: E4M3 as fp16 / 256, times 2^k * 256
        const uint16_t hb = (uint16_t)(((q & 0x80u) << 8) | ((q & 0x7Fu) << 7));
        const float dec = (float)(*(const __fp16*)&hb) * std::ldexp(1.f, k + 8);
        if (memcmp(&dec, &v[i], 4) != 0) { (*bad)++; break; }
      }
    }
  });
  return bad_.load() == 0;
}
inline bool ds_woa8_on() { static const bool v = knob::i(KN::DS_WOA8) > 0; return v; }
// The most rows a step runs on the row kernels (DS_ROWS, <= 32; above 8 rows the 8-row instances tile the rows, so a
// row's bits do not depend on the step's row count: IDEAS #76's rule).
// DS_MID_DEC (23 Nov, as Hy4's HY_MID_DEC): the routes above 8 rows are for DECODE-SHAPED steps only, i.e. steps in
// which every sequence has at most DS_MID_DEC (8) rows. Dsv41::step sets ds_rows_wide per step. A prompt chunk of
// 9..32 rows (a prompt's tail) keeps the 8-row cap and so the prefill kernels and bits it had before DS_ROWS grew:
// routing is by row class, not by the step's total rows.
inline bool ds_rows_wide = false;
inline int ds_rows_cap() { return ds_rows_max > 0 ? std::min(ds_rows_max, ds_rows_wide ? 32 : 8) : 0; }
inline bool ds_rows_ok(const DsLin& l, int T) {
  if (T > ds_rows_cap()) return false;
  if (l.is_mx) return l.mx.bits == 8 && l.K % 128 == 0 && l.N % 8 == 0;
  return l.K % 64 == 0 && l.N % 8 == 0;
}
inline void ds_run_lin(Gpu& g, Enc& e, const BufRef& x, const DsLin& l, const BufRef& y, int T) {
  if (ds_rows_ok(l, T)) {
    if (l.is_mx) ds_rows_run(g, e, 0, l.mx.w, l.mx.s, x, l.K, y, l.N, l.N, l.K, T, false);
    else ds_rows_run(g, e, 1, l.bf, l.bf, x, l.K, y, l.N, l.N, l.K, T, false);
    return;
  }
  if (l.is_mx && e.autobar && ds_a8d_ok(l, T)) {  // MXFP8 at >= DS_A8D rows: INT8 activations x INT8 codes (a8mx.metal)
    const int K = l.K, N = l.N, mt = (T + 127) / 128 + 1;
    struct { int R, K, ldx; } st{T, K, K};
    e.k("ds_a8_stage_g64").buf(0, x).buf(1, ds_a8d.qa).buf(2, ds_a8d.sa).args(3, st);
    e.groups(MTLSizeMake(K / 64, T, 1), MTLSizeMake(32, 1, 1));
    struct { int E, M, BM, max_tiles; } ta{1, T, 128, mt};
    e.k("ds_a8_tiles").buf(0, ds_a8d.zero).buf(1, ds_a8d.tiles).buf(2, ds_a8d.cnt).args(3, ta);
    e.threads(MTLSizeMake(1, 1, 1), MTLSizeMake(1, 1, 1));
    char name[32];
    snprintf(name, sizeof name, "ds_a8_int8_%d", K / 32);
    struct { int N, K, n_tok; float limit; } ga{N, K, T, 0.f};
    e.k(name).buf(0, ds_a8d.qa).buf(1, ds_a8d.sa).buf(2, l.mx.w8).buf(3, l.mx.s8).buf(4, l.mx.w8).buf(5, l.mx.s8)
        .buf(6, ds_a8d.iota).buf(7, ds_a8d.tiles).buf(8, ds_a8d.cnt).buf(9, y).args(10, ga);
    e.groups(MTLSizeMake(N / 64, mt, 1), MTLSizeMake(32, 2, 4));
    return;
  }
  if (l.is_mx) { mx_gemm(g, e, x, l.mx, y, T, ds_qmv_rows); return; }
  if (T >= ds_gemm16_rows && l.K % 64 == 0 && !knob::present(KN::DS_NO_BF16_GEMM)) { ds_gemm_bf16(g, e, x, l.K, l.bf, y, l.N, T, l.N, l.K); return; }
  if (l.K % 4 == 0) {  // decode: one simdgroup per output
    struct { int N, K, lda, ldy; } ga{l.N, l.K, l.K, l.N};
    e.k("ds_gemv_bf16").buf(0, x).buf(1, l.bf).buf(2, y).args(3, ga);
    e.groups(MTLSizeMake((l.N + 7) / 8, T, 1), MTLSizeMake(256, 1, 1));
    return;
  }
  struct { int N, K; } a{l.N, l.K};
  e.k("ds_linear_bf16").buf(0, x).buf(1, l.bf).buf(2, y).args(3, a);
  e.threads(MTLSizeMake(l.N, T, 1), MTLSizeMake(64, 1, 1));
}
// y[b, :] = x[lhs[b], :] x W[rhs[b]]^T for b < B (MLX's fp_gather_qmv_fast: one GEMV per (row, expert) pair; no sort).
// x rows have stride ldx; y rows stride N. Decode-sized MoE: each expert usually serves one row.
inline void mx_gather_qmv(Gpu& g, Enc& e, const BufRef& x, int ldx, const MxExperts& W, const BufRef& lhs, const BufRef& rhs,
                          const BufRef& y, int B, const BufRef& dummy) {
  if (!ds_ko.empty() && ds_ko_hit("x")) return;
  char name[128];
  const bool fast = route::RoutePolicy::mx_qmv_fast(W.N, W.K, W.bits);
  static const int gq = knob::i(KN::DS_GQMV);  // ds_gqmv: MLX's arithmetic, loads first (RPS * 10 + NSG; 1 = 42)
  // DS_GQMV_K (env, timing while config.h is frozen): only the projection with this K (5120 gate/up, 2304 down)
  static const int gqk = knob::i(KN::DS_GQMV_K, 0);
  if (gq > 0 && (gqk == 0 || gqk == W.K) && W.bits == 4 && std::string(W.mode()) == "mxfp4" && ((W.K == 5120 && fast) || (W.K == 2304 && !fast))) {
    const int rps = gq == 1 ? 4 : gq / 10, nsg = gq == 1 ? 2 : gq % 10;
    if (rps > 0 && nsg > 0 && W.N % (rps * nsg) == 0) {
      snprintf(name, sizeof name, "ds_gqmv_k%d_r%d_s%d", W.K, rps, nsg);
      const int N = W.N;
      e.k(name).buf(0, W.w).buf(1, W.s).buf(2, x).buf(3, lhs).buf(4, rhs).buf(5, y).args(6, N).args(7, ldx);
      e.groups(MTLSizeMake(1, N / (rps * nsg), B), MTLSizeMake(32, nsg, 1));
      return;
    }
  }
  // DS_XL (env, timing while config.h is frozen): ds_xl, MLX's gather bodies with PF * 10 + NSG (e.g. 14: next block's
  // loads first, 4 simdgroups); DS_XL_K restricts it to one projection's K. Row-major weights and scales (no repack).
  static const int xl = knob::i(KN::DS_XL, 0);
  static const int xlk = knob::i(KN::DS_XL_K, 0);
  if (xl > 0 && (xlk == 0 || xlk == W.K) && W.bits == 4 && std::string(W.mode()) == "mxfp4" && W.N % (4 * (xl % 10)) == 0 &&
      W.K % 32 == 0 && (!fast || W.K % 512 == 0)) {
    snprintf(name, sizeof name, "ds_xl_s%d_w0_s0_f%d_p%d", xl % 10, fast ? 1 : 0, xl / 10);
    const int K = W.K, N = W.N;
    const int64_t l = ldx;
    e.k(name).buf(0, W.w).buf(1, W.s).buf(2, x).buf(3, lhs).buf(4, rhs).buf(5, y).args(6, K).args(7, N).args(8, l);
    e.groups(MTLSizeMake(1, N / (4 * (xl % 10)), B), MTLSizeMake(32, xl % 10, 1));
    return;
  }
  // qmv_fast's rule (route.h, as mx_gemm): the down projection (K 2304) is not a multiple of its K step.
  if (W.affine) {  // MLX affine experts (kernels/moe/ds_affine.metal): MLX's own qmv_fast rule, biases in buffer 2
    const bool af = W.N % 8 == 0 && W.K % 512 == 0;
    snprintf(name, sizeof name, "affine_gather_qmv%s_bfloat16_t_gs_%d_b_%d", af ? "_fast" : "", W.gs, W.bits);
    const int K = W.K, N = W.N, one = 1;
    const int xshape[3] = {B, 1, K}, wshape[3] = {W.E, N, K}, bshape[1] = {B};
    const int64_t xstr[1] = {ldx}, wstr[1] = {(int64_t)N * K * W.bits / 32}, sstr[1] = {(int64_t)N * K / W.gs}, lstr[1] = {1}, rstr[1] = {1};
    e.k(g.pso_fc(name, {{40, false}})).buf(0, W.w).buf(1, W.s).buf(2, W.b).buf(3, x).buf(4, lhs).buf(5, rhs).buf(6, y)
        .args(7, K).args(8, N).args(9, one).args(10, xshape).args(11, xstr).args(12, one).args(13, wshape).args(14, wstr)
        .args(15, sstr).args(16, sstr).args(17, one).args(18, bshape).args(19, lstr).args(20, rstr);
    e.groups(MTLSizeMake(1, (N + 7) / 8, B), MTLSizeMake(32, 2, 1));
    return;
  }
  snprintf(name, sizeof name, "%s_gather_qmv%s_bfloat16_t_gs_32_b_%d", W.mode(), fast ? "_fast" : "", W.bits);
  const int K = W.K, N = W.N, one = 1;
  const int xshape[3] = {B, 1, K}, wshape[3] = {W.E, N, K}, bshape[1] = {B};
  const int64_t xstr[1] = {ldx}, wstr[1] = {(int64_t)N * K * W.bits / 32}, sstr[1] = {(int64_t)N * K / 32}, lstr[1] = {1}, rstr[1] = {1};
  e.k(name).buf(0, W.w).buf(1, W.s).buf(2, dummy).buf(3, x).buf(4, lhs).buf(5, rhs).buf(6, y)
      .args(7, K).args(8, N).args(9, one).args(10, xshape).args(11, xstr).args(12, one).args(13, wshape).args(14, wstr)
      .args(15, sstr).args(16, one).args(17, bshape).args(18, lstr).args(19, rstr);
  e.groups(MTLSizeMake(1, (N + 7) / 8, B), MTLSizeMake(32, 2, 1));
}

// p20-ds: routed experts with each expert's weights read once for all its (row, pick) pairs (kernels/linear/mlx_fpq.metal
// ds_xqmv; plan from ds_xplan, built once per layer). x row of pair p = p / xdiv; y row = p. Needs ldx == K.
constexpr int kXMR = 8;
inline size_t ds_xplan_ints(int np) { return 1 + 2 * (size_t)np + (size_t)kXMR * np; }
// mr: the most pairs one expert can have (the rows of the call: a row picks an expert once), 2 / 4 / 8 (IDEAS #59: the
// kernels' accumulators are sized for it; env DS_XQMV_MR=0 keeps 8). The plan, the per-pair arithmetic and bits are the same.
inline int ds_xmr(int rows) {
  static const bool off = knob::i(KN::DS_XQMV_MR, 1) == 0;  // set to 0 (any value atoi reads as 0)
  return off || rows > 4 ? kXMR : rows > 2 ? 4 : 2;
}
inline void ds_xplan_run(Enc& e, const BufRef& ridx, const BufRef& plan, int np, int mr = kXMR) {
  static const bool par = knob::i(KN::DS_XPLAN_PAR) > 0;  // ds-mac: one threadgroup in parallel (same per-pair bits)
  if (par && np <= 1024) {
    e.k("ds_xplan_par").buf(0, ridx).buf(1, plan).args(2, np).args(3, np).args(4, mr);
    e.groups(MTLSizeMake(1, 1, 1), MTLSizeMake(1024, 1, 1));
    return;
  }
  e.k("ds_xplan").buf(0, ridx).buf(1, plan).args(2, np).args(3, np).args(4, mr);
  e.threads(MTLSizeMake(1, 1, 1), MTLSizeMake(1, 1, 1));
}
inline bool ds_xqmv_swap() { static const bool v = knob::i(KN::DS_XQMV_SWAP) > 0; return v; }
inline int ds_xqmv_swap_bits() { static const int v = knob::i(KN::DS_XQMV_SWAP); return v; }  // 1 gate/up, 2 down
// per-projection accumulator size (0: ds_xmr); a group holds at most this many pairs (plan cap)
inline int ds_xmr(int rows);
inline int ds_xmr_up(int rows) { static const int v = knob::i(KN::DS_XQMV_MR_UP); return v == 2 || v == 4 || v == 8 ? v : ds_xmr(rows); }
inline int ds_xmr_dn(int rows) { static const int v = knob::i(KN::DS_XQMV_MR_DN); return v == 2 || v == 4 || v == 8 ? v : ds_xmr(rows); }
inline void ds_xqmv_run(Enc& e, const BufRef& x, const MxExperts& W, const BufRef& plan, const BufRef& y, int np, int xdiv,
                        int mr = kXMR, int sw = -1) {
  const bool fast = route::RoutePolicy::mx_qmv_fast(W.N, W.K, W.bits);
  const bool swp = sw < 0 ? ds_xqmv_swap() : sw > 0;
  struct { int K, N, xdiv, maxg; long wstr, sstr; } a{W.K, W.N, xdiv, np, (long)W.N * W.K * W.bits / 32, (long)W.N * W.K / 32};
  const std::string sfx = std::string(mr == kXMR ? "" : "_m" + std::to_string(mr)) + (swp ? "_s" : "");
  e.k((std::string(fast ? "ds_xqmv_fast_mxfp4" : "ds_xqmv_mxfp4") + sfx).c_str()).buf(0, W.w).buf(1, W.s).buf(2, x).buf(3, plan).buf(4, y).args(5, a)
      .buf(6, W.w).buf(7, W.s).buf(8, y);
  if (swp) e.groups(MTLSizeMake((W.N + 7) / 8, np, 1), MTLSizeMake(32, 2, 1));
  else e.groups(MTLSizeMake(np, (W.N + 7) / 8, 1), MTLSizeMake(32, 2, 1));
}
// gate and up (same shape, same x) in one launch
inline void ds_xqmv2_run(Enc& e, const BufRef& x, const MxExperts& W, const MxExperts& W2, const BufRef& plan, const BufRef& y,
                         const BufRef& y2, int np, int xdiv, int mr = kXMR, int sw = -1) {
  const bool fast = route::RoutePolicy::mx_qmv_fast(W.N, W.K, W.bits);
  const bool swp = sw < 0 ? ds_xqmv_swap() : sw > 0;
  struct { int K, N, xdiv, maxg; long wstr, sstr; } a{W.K, W.N, xdiv, np, (long)W.N * W.K * W.bits / 32, (long)W.N * W.K / 32};
  const std::string sfx = std::string(mr == kXMR ? "" : "_m" + std::to_string(mr)) + (swp ? "_s" : "");
  e.k((std::string(fast ? "ds_xqmv2_fast_mxfp4" : "ds_xqmv2_mxfp4") + sfx).c_str()).buf(0, W.w).buf(1, W.s).buf(2, x).buf(3, plan).buf(4, y).args(5, a)
      .buf(6, W2.w).buf(7, W2.s).buf(8, y2);
  if (swp) e.groups(MTLSizeMake(2 * ((W.N + 7) / 8), np, 1), MTLSizeMake(32, 2, 1));
  else e.groups(MTLSizeMake(np, 2 * ((W.N + 7) / 8), 1), MTLSizeMake(32, 2, 1));
}

// YaRN RoPE "frequencies" (the per-pair divisor of the position) as mlx's YarnRoPE, dims = rope_dim.
inline std::vector<float> ds_rope_freqs(const Dsv41Config& c, bool yarn) {
  const int dims = c.rope_dim;
  const float base = yarn ? c.compress_rope_theta : c.rope_theta, sf = yarn ? c.yarn_factor : 1.f;
  const int orig = yarn ? c.yarn_orig : 4096;
  auto corr = [&](float rot) { return (dims * std::log(orig / (rot * 2 * (float)M_PI))) / (2 * std::log(base)); };
  int lo = std::max(0, (int)std::floor(corr(yarn ? c.yarn_beta_fast : 32.f)));
  int hi = std::min(dims - 1, (int)std::ceil(corr(yarn ? c.yarn_beta_slow : 1.f)));
  float minv = lo, maxv = hi;
  if (minv == maxv) maxv += 0.001f;
  std::vector<float> f(dims / 2);
  for (int i = 0; i < dims / 2; i++) {
    const float extra = std::pow(base, (float)(2 * i) / dims), inter = sf * extra;
    const float ramp = std::min(1.f, std::max(0.f, (i - minv) / (maxv - minv)));
    const float mask = 1.f - ramp;
    f[i] = (inter * extra) / (inter * mask + extra * (1.f - mask));
  }
  return f;
}

// MLX steel GEMM parameters (as src/qwen35.h's MlxGemmParams)
struct DsGemmParams {
  int M, N, K, lda, ldb, ldd, tiles_n, tiles_m;
  int64_t batch_stride_a, batch_stride_b, batch_stride_d;
  int swizzle_log, gemm_k_iterations_aligned, batch_ndim;
};

// A sequence's state at a prompt's end, enough to resume there later: the window rings and ratio-2 pending rows are
// copied (they are overwritten as the sequence goes on); compressed rows and index keys are append-only, so their row
// counts are all that is kept (later rows are simply rewritten).
struct DsSnap {
  int pos = -1;
  std::vector<int> hist;
  std::vector<BufRef> win;
  std::vector<BufRef> dring;  // DSpark's context rings (when the sequence has them)
  std::map<int, BufRef> pend;
  std::map<int, int> G;
  bool dec_stale = false;  // taken after a chunk that skipped the decoder half (DS_CONE): not restorable
  // DS_REPLAY: the cone's tail ring as of the snapshot (layer 20's input rows of the last replay_rows positions), so a
  // resumed turn that adds fewer rows than the replay still replays the last replay_rows positions, as a cold run would
  BufRef tail_st, tail_mix;
  int tail_n = 0, tail_end = -1;
};

// Window rows live in a per-layer ring: position p at row p % kDsRing (p20-ds: the decode attention reads them in place
// through a block table; the prefill kernels copy them out). kDsRing >= window - 1 + the largest step that takes the
// in-place path (DS_LMQA rows).
constexpr int kDsRing = 256;
struct DsSeq {
  int pos = 0, cap = 0;                 // tokens already cached; capacity in tokens
  std::vector<int> hist;                // every token so far (Engram)
  std::vector<BufRef> win;              // per layer: ring of the window rows, [kDsRing, D] (position p at row p % kDsRing)
  std::map<int, BufRef> comp, idxk;     // per KV source: compressed rows [cap/ratio, D], index keys [cap/ratio, Di]
  std::map<int, int> G;                 // per KV source: rows written
  std::map<int, BufRef> pend;           // ratio-2 sources: [2, D] = kv_c | gate of the pending odd token
  // DSpark verify (p20-ds step 5): ratio-2 sources' compressor inputs of the last verify step ([kVerifyMax + 1] rows of
  // kv_c, then as many of gate; row 0 = position vk0), so a rejected tail can rebuild the pending row.
  std::map<int, BufRef> vk;
  int vk0 = 0;
  std::vector<BufRef> dring;            // DSpark: per drafter stage, its context keys [kDsRing, D] by position
  // Exact prefill cone (DS_CONE, p20-ds step 6): the midpoint layer's input rows (4 streams, and the pre that collapses
  // them) of the last positions, by position (ring of Dsv41::cone_ring rows); tail_end = the position after the last
  // saved row, tail_n = how many consecutive rows before it are saved.
  BufRef tail_st, tail_mix;
  int tail_end = -1, tail_n = 0;
  bool dec_stale = false;  // a chunk skipped the decoder half (prompt_end false): the decoder rings are stale until a cone
};

struct Dsv41 {
  struct Layer {
    dispatch_group_t eg_grp = nullptr;  // DS_ENGRAM_ASYNC: this layer's row reads in flight during the step's encode
    int ratio = 0;
    bool src = false, isrc = false, engram = false;
    DsLin wqa, wqb, wkv, wob, cwkv, cwg, iwqb, iwp, iwk, s1, s2, s3, egwkv;
    BufRef woa8, woa8s;  // DS_WOA8: wo_a as MXFP8 codes / E8M0 scales (empty: bf16 rows)
    BufRef hcA[3], hcF[3], anw, qnw, kvnw, fnw, sinks, woa, cnw, iknw, gw, gb, egqw, egkw, freqs;
    BufRef gbvl;  // mm: ffn.gate.bias_vl, the selection bias of image-span rows (empty: the checkpoint has none)
    MxExperts w1, w2, w3;
    X3Experts xw1, xw2, xw3;  // EXL3 packs: the routed experts (w1..w3 then hold only E)
    const TensorInfo *egw = nullptr, *egs = nullptr, *egb = nullptr;
    // Engram table tensors as read: egn tensors, each egrb[k] bytes a row from file offset egoff[k] (4-bit: packed
    // weight W / 2, bf16 scales W / 16, bf16 biases W / 16; DS_ENGRAM_FP8: E4M3 weight W, E8M0 scale W / 32).
    bool egfp8 = false;
    int egn = 3;
    uint64_t egoff[3] = {0, 0, 0};
    size_t egrb[3] = {0, 0, 0};
    int egfd[3] = {-1, -1, -1};
    const char* egmap[3] = {nullptr, nullptr, nullptr};
    char* egres[3] = {nullptr, nullptr, nullptr};  // DS_ENGRAM_RESIDENT=1: the three table tensors in host memory  // the three table tensors, mapped read-only (DS_ENGRAM_PREAD=1: pread)
    BufRef egrB[3];  // prefetched rows of the next step's prompt chunks (engram_prefetch)
    BufRef egr[3];  // this step's rows: packed 4-bit, scales, biases  // cached descriptors of the table files (the checkpoint's are F_NOCACHE)
    std::vector<int64_t> eg_mult, eg_primes, eg_offs;
  };
  Gpu& g;
  Checkpoint& ck;
  Dsv41Config c;
  std::vector<Layer> L;
  BufRef embed, head, fnorm;
  std::vector<int> tmap;
  int pad = 0, max_rows = 0, H = 0, D = 0, NH = 0, V = 0, IH = 0, DI = 0, KSEL = 0;
  // step scratch, sized for max_rows rows
  BufRef tok, posb, st, mixA, mixF, x, xn, f, qa, qn, q, kv, att, oa, ckv, cgt, iq, wpb, wpf;
  BufRef st2, mixA2, xn2, posb2, rowsel;  // CED: compaction targets (swapped with st / mixA / xn / posb) and kept rows
  int ced_min = 0, ced_mid = -1;
  size_t pf_hits = 0;                    // Engram rows served from a prefetch (all layers)          // CED: rows per item from which it applies (DS_CED, 0 = off); midpoint layer
  BufRef ridx, rw, offs, perm, inv, xs, g1, u3, act, dn, sg, su, sa, so, emb, egkv, egw_rows, egs_rows, egb_rows, lg, lgb, selpool, rlog, iota, rowof;
  BufRef dummy;
  // mm: image-span rows of the step. imgsel: one flag per row for each row set (in, after the cone, after CED: 3 x
  // max_rows ints); imgrows: the rows that take an embeds row; imgemb: those rows (grown on the first image step).
  BufRef imgsel, imgrows, imgemb;
  size_t imgemb_rows = 0;
  // p20-ds decode: LatentMqa attention (one op for both layer kinds: window 128 + an optional list), GPU selection
  std::unique_ptr<ops::LatentMqaDecode> lmqa;
  BufRef bt_ring, bt_iota, zint, selcnt, candmask, pkv, pki, pks;  // + greedy picks: partials, picks
  std::vector<id<MTLCommandBuffer>> inflight;  // this step's committed, unwaited buffers (DS_COMMIT_EVERY)
  // DS_EARLY (p20-ds, drafts behind the verify): when set, a DSpark verify step (all_rows items) commits its head and
  // picks without waiting and encodes this into the next command buffer (picks -> acceptance, drafter ingest and the
  // next draft pass, all on the GPU); the step then waits for that buffer. Cleared by the caller.
  std::function<void(Enc&)> after_picks;
  int commit_every = knob::i(KN::DS_COMMIT_EVERY);
  size_t candmask_cap = 0;
  static constexpr int kDsTab = 1 << 16;  // block-table entries: positions < 2M
  size_t chk_rows = 0, chk_bad = 0;       // DS_TOPK_CHECK: rows compared, rows that differ
  // Per-layer scratch arena (window copies, pending-row copies, index scores and tiles, selections): reset at every
  // layer, grown only between layers. Nothing is allocated inside a step, so a residency set over every buffer (which
  // never forgets an allocation) does not grow.
  id<MTLBuffer> arena = nil;
  size_t arena_cap = 0, arena_off = 0;

  Dsv41(Gpu& g_, Checkpoint& ck_) : g(g_), ck(ck_) {}
  X3Scratch x3s;          // EXL3 packs: routed-expert scratch (xh, fp32 partials, tile list)
  std::unique_ptr<Checkpoint> x3ck;  // DS_X3_EXPERTS: the EXL3 pack the routed experts come from
  const Checkpoint& x3_experts_ck() {
    const char* d = knob::raw(KN::DS_X3_EXPERTS);
    if (!d || !*d) return ck;
    if (!x3ck) {
      if (!ds_is_exl3(d)) { fprintf(stderr, "DS_X3_EXPERTS=%s: not an EXL3 pack (config.json quantization_config)\n", d); exit(1); }
      x3ck = std::make_unique<Checkpoint>(d, ds_exl3_names());
      fprintf(stderr, "deepseek_v41: routed experts from the EXL3 pack %s (DS_X3_EXPERTS)\n", d);
    }
    if (!x3ck->has("language_model.layers.0.ffn.experts.0.w1.trellis")) { fprintf(stderr, "DS_X3_EXPERTS: no EXL3 experts in %s\n", d); exit(1); }
    return *x3ck;
  }
  size_t x3_bytes = 0;
  // attn.wo_a: [o_groups * o_lora, K] bf16 rows; EXL3 packs store it as o_groups slices (each [o_lora] x K), folded.
  BufRef ds_load_woa(const std::string& p) {
    if (!ck.has(p + "attn.wo_a.slice.0.trellis")) return ds_load_as(g, ck, p + "attn.wo_a.weight");
    int K0 = 0, N0 = 0, hb = 0;
    x3_shape(ck, p + "attn.wo_a.slice.0", K0, N0, hb);
    const int G = c.o_groups;
    BufRef out = g.alloc((size_t)G * N0 * K0 * 2);
    for (int s = 0; s < G; s++) {
      int K_ = 0, N_ = 0;
      x3_fold_into(g, ck, p + "attn.wo_a.slice." + std::to_string(s), out.at((size_t)s * N0 * K0 * 2), K_, N_);
      if (K_ != K0 || N_ != N0) ck.reject(p + "attn.wo_a.slice." + std::to_string(s) + ".trellis", "slices differ");
    }
    if ((size_t)G * N0 != (size_t)c.o_groups * c.o_lora) ck.reject(p + "attn.wo_a.slice.0.trellis", "wo_a slices do not make o_groups x o_lora rows");
    return out;
  }

  void arena_reserve(size_t bytes) {
    arena_off = 0;
    if (bytes <= arena_cap) return;
    if (arena) g.release(arena);
    arena = nil;
    arena_cap = std::max(bytes, arena_cap * 3 / 2);
    arena = g.alloc(arena_cap);
  }
  BufRef tmp(size_t bytes) {
    bytes = (bytes + 255) & ~(size_t)255;
    if (arena_off + bytes > arena_cap) { fprintf(stderr, "deepseek_v41: scratch arena overflow\n"); abort(); }
    BufRef r(arena, arena_off);
    arena_off += bytes;
    return r;
  }
  // A sequence's caches leave the residency set with it (call before destroying a DsSeq).
  void free_seq(DsSeq& s) {
    if (!g.resident) return;
    auto drop = [&](BufRef& b) { if (b.buf) [g.resident removeAllocation:b.buf]; };
    for (auto& b : s.win) drop(b);
    for (auto& [l, b] : s.comp) drop(b);
    for (auto& [l, b] : s.idxk) drop(b);
    for (auto& [l, b] : s.pend) drop(b);
    drop(s.tail_st); drop(s.tail_mix);  // the cone ring (it stayed in the residency set: ~105 MiB a freed sequence)
    [g.resident commit];
  }
  // A finished sequence kept for its prefix (ds_server's cache): without DS_REPLAY its cone ring is never read again
  // (restore() clears the tail), so it is released here and allocated again by restore(): ~105 MiB less per kept
  // sequence on DeepSeek V4.1 (ds-256: 64 agents on a 256 GB Mac).
  void park_seq(DsSeq& s) {
    if (replay_rows > 0 || !s.tail_st.buf) return;
    g.release(s.tail_st.buf); g.release(s.tail_mix.buf);  // out of the residency set; ARC frees them with the BufRefs
    s.tail_st = {}; s.tail_mix = {};
    s.tail_end = -1; s.tail_n = 0;
  }

  void load(const std::string& tables_json, int max_rows_) {
    c.parse(ck.config);
    max_rows = max_rows_;
    // DS_CONE: a prompt's last chunk grows to the cone's rows (window + (layers - 1 - mid) x (window - 1)) from the
    // midpoint on, and every other row of the step (decode rows, other chunks) sits beside it, so the step's rows after
    // the cone reach max_rows_ - 1 + cone rows. L4c (IDEAS #89): max(max_rows_, cone) overflowed every per-row scratch
    // buffer by the step's decode rows (mu1: 1 + 2541 rows into 2541; junk, then NaN logits).
    if (knob::on(KN::DS_CONE))
      max_rows = max_rows_ + c.window + (c.layers - 1 - c.layers / 2) * (c.window - 1);
    H = c.hidden; D = c.head_dim; NH = c.heads; V = c.vocab; IH = c.idx_heads; DI = c.idx_dim; KSEL = c.idx_topk;
    const std::string P = "language_model.";
    json::Value tj = json::parse(Checkpoint::slurp(tables_json));
    for (auto& v : tj["token_map"].a) tmap.push_back(v.i());
    pad = tj["pad"].i();
    embed = ck.load(g, P + "embed.weight");
    if (ck.has(P + "head.trellis")) { int K_, N_; head = x3_fold(g, ck, P + "head", K_, N_); }
    else head = ds_load_as(g, ck, P + "head.weight");
    fnorm = ck.load(g, P + "norm.weight");
    L.resize(c.layers);
    int ei = 0;
    for (int l = 0; l < c.layers; l++) {
      const std::string p = P + "layers." + std::to_string(l) + ".";
      Layer& y = L[l];
      y.ratio = c.ratio[l];
      y.src = y.ratio > 0 && c.kv_src[l] == l;
      y.isrc = y.ratio > 0 && c.idx_src[l] == l;
      y.engram = std::find(c.engram_layers.begin(), c.engram_layers.end(), l) != c.engram_layers.end();
      std::vector<float> fr = ds_rope_freqs(c, y.ratio > 0);
      y.freqs = g.alloc(fr.size() * 4);
      memcpy(y.freqs.ptr<float>(), fr.data(), fr.size() * 4);
      const char* hn[3] = {"_fn", "_base", "_scale"};
      for (int i = 0; i < 3; i++) { y.hcA[i] = ck.load(g, p + "hc_attn" + hn[i]); y.hcF[i] = ck.load(g, p + "hc_ffn" + hn[i]); }
      y.anw = ck.load(g, p + "attn_norm.weight"); y.qnw = ck.load(g, p + "attn.q_norm.weight");
      y.kvnw = ck.load(g, p + "attn.kv_norm.weight"); y.fnw = ck.load(g, p + "ffn_norm.weight");
      y.sinks = ck.load(g, p + "attn.attn_sink"); y.woa = ds_load_woa(p);
      if (ds_woa8_on()) {
        const size_t nw = (size_t)c.o_groups * c.o_lora * (c.heads * c.head_dim / c.o_groups);
        if (!ds_mx8_from_bf16(g, y.woa, nw, y.woa8, y.woa8s)) {
          fprintf(stderr, "DS_WOA8: layer %d wo_a is not exactly MXFP8; keeping bf16 rows\n", l);
          y.woa8 = y.woa8s = BufRef{};
        }
      }
      y.wqa = ds_load_lin(g, ck, p + "attn.wq_a"); y.wqb = ds_load_lin(g, ck, p + "attn.wq_b");
      y.wkv = ds_load_lin(g, ck, p + "attn.wkv"); y.wob = ds_load_lin(g, ck, p + "attn.wo_b");
      if (y.src) {
        y.cwkv = ds_load_lin(g, ck, p + "attn.compressor.wkv");
        if (y.ratio > 1) y.cwg = ds_load_lin(g, ck, p + "attn.compressor.wgate");
        y.cnw = ck.load(g, p + "attn.compressor.norm.weight");
        y.iwk = ds_load_lin(g, ck, p + "attn.indexer.wk");
        y.iknw = ck.load(g, p + "attn.indexer.k_norm.weight");
      }
      if (y.isrc) { y.iwqb = ds_load_lin(g, ck, p + "attn.indexer.wq_b"); y.iwp = ds_load_lin(g, ck, p + "attn.indexer.weights_proj"); }
      y.gw = ds_load_as(g, ck, p + "ffn.gate.weight"); y.gb = ds_load_as(g, ck, p + "ffn.gate.bias", true);
      if (ck.has(p + "ffn.gate.bias_vl")) {  // mm: image rows select experts with this bias (weights stay unbiased)
        const TensorInfo &tb = ck.info(p + "ffn.gate.bias"), &tv = ck.info(p + "ffn.gate.bias_vl");
        const size_t tbn = tb.dtype == "F16" ? tb.nbytes * 2 : tb.nbytes;  // EXL3 packs: F16 bias, loaded as F32
        if (tv.dtype != (tb.dtype == "F16" ? std::string("F32") : tb.dtype) || tv.nbytes != tbn) { fprintf(stderr, "deepseek_v41: %sffn.gate.bias_vl: %s, %zu bytes; gate.bias %s, %zu\n", p.c_str(), tv.dtype.c_str(), tv.nbytes, tb.dtype.c_str(), tb.nbytes); exit(1); }
        y.gbvl = ck.load(g, p + "ffn.gate.bias_vl");
      }
      const Checkpoint& xck = x3_experts_ck();  // DS_X3_EXPERTS: another folder's EXL3 experts
      if (xck.has(p + "ffn.experts.0.w1.trellis")) {  // EXL3 pack: the experts stay EXL3 (x3_run)
        y.xw1 = load_x3_experts(g, xck, p + "ffn.experts", "w1", c.experts);
        y.xw3 = load_x3_experts(g, xck, p + "ffn.experts", "w3", c.experts);
        y.xw2 = load_x3_experts(g, xck, p + "ffn.experts", "w2", c.experts);
        if (y.xw1.K != c.hidden || y.xw1.N != c.moe_inter || y.xw3.K != c.hidden || y.xw3.N != c.moe_inter ||
            y.xw2.K != c.moe_inter || y.xw2.N != c.hidden) { fprintf(stderr, "deepseek_v41: layer %d EXL3 expert shapes differ from config\n", l); exit(1); }
        y.w1.E = y.w3.E = y.w2.E = c.experts;
        x3_bytes += (y.xw1.estride + y.xw2.estride + y.xw3.estride) * 4 * c.experts;
      } else {
      y.w1 = load_ds_experts(g, ck, p + "ffn.experts.w1", c.hidden, 4);
      y.w3 = load_ds_experts(g, ck, p + "ffn.experts.w3", c.hidden, 4);
      y.w2 = load_ds_experts(g, ck, p + "ffn.experts.w2", c.moe_inter, 4);
      }
      if (y.w1.E != c.experts) { fprintf(stderr, "deepseek_v41: %d experts in the files, %d in config: expert-pruned (REAP) checkpoints are not supported\n", y.w1.E, c.experts); exit(1); }
      y.s1 = ds_load_lin(g, ck, p + "ffn.shared_experts.w1"); y.s3 = ds_load_lin(g, ck, p + "ffn.shared_experts.w3");
      y.s2 = ds_load_lin(g, ck, p + "ffn.shared_experts.w2");
      if (y.engram) {
        y.egwkv = ds_load_lin(g, ck, p + "engram.wkv");
        y.egqw = ck.load(g, p + "engram.q_weight"); y.egkw = ck.load(g, p + "engram.k_weight");
        const char* fp8dir = knob::raw(KN::DS_ENGRAM_FP8);
        if ((!fp8dir || !*fp8dir) && !ck.has(p + "engram.embed.weight")) {
          fprintf(stderr, "deepseek_v41: the checkpoint has no Engram tables (an EXL3 pack): set DS_ENGRAM_FP8 to a folder with the "
                          "release's shards 47 / 48\n");
          exit(1);
        }
        if (fp8dir && *fp8dir) {  // the release's FP8 tables (ds-256): own reader, own descriptors, the checkpoint's are unused
          ds_engram_fp8_open(y, fp8dir, l, c.engram_dim);
        } else {
        y.egw = &ck.info(p + "engram.embed.weight"); y.egs = &ck.info(p + "engram.embed.scales"); y.egb = &ck.info(p + "engram.embed.biases");
        const TensorInfo* tis[3] = {y.egw, y.egs, y.egb};
        y.egoff[0] = y.egw->off; y.egoff[1] = y.egs->off; y.egoff[2] = y.egb->off;
        y.egrb[0] = c.engram_dim / 2; y.egrb[1] = y.egrb[2] = c.engram_dim / 32 * 2;
        for (int k = 0; k < 3; k++) {  // own descriptors with the file cache on: random 128-byte rows, hot n-grams repeat
          char path[PATH_MAX];
          if (fcntl(tis[k]->fd, F_GETPATH, path) == -1 || (y.egfd[k] = open(path, O_RDONLY)) < 0) { perror("engram table"); exit(1); }
          // DS_ENGRAM_MMAP=1: rows by memcpy from a read-only mapping instead of pread. Measured 20 Nov: faster once the
          // rows are cached, but cold pages (a fresh prompt) were ~5x slower (6k-token prompt 18-22 s vs 4.3 s), so
          // pread stays the default and the next chunk's rows are prefetched while a step runs (engram_prefetch).
          struct stat st_;
          if (knob::on(KN::DS_ENGRAM_MMAP) && fstat(y.egfd[k], &st_) == 0) {
            void* m_ = mmap(nullptr, (size_t)st_.st_size, PROT_READ, MAP_SHARED, y.egfd[k], 0);
            if (m_ != MAP_FAILED) { madvise(m_, (size_t)st_.st_size, MADV_RANDOM); y.egmap[k] = (const char*)m_; }
          }
        }
        if (knob::on(KN::DS_ENGRAM_RESIDENT)) {  // read once, past the file cache
          const double t0 = CFAbsoluteTimeGetCurrent();
          size_t tot = 0;
          for (int k = 0; k < 3; k++) {
            void* m_ = nullptr;
            if (posix_memalign(&m_, 16384, tis[k]->nbytes) != 0) { perror("engram resident"); exit(1); }
            ck.read_into(*tis[k], (char*)m_, tis[k]->nbytes);
            y.egres[k] = (char*)m_; tot += tis[k]->nbytes;
          }
          fprintf(stderr, "deepseek_v41: Engram tables of layer %d resident: %.1f GiB in %.1f s\n", l, tot / 1073741824.0,
                  CFAbsoluteTimeGetCurrent() - t0);
        }
        }
        auto& J = tj["layers"].a[ei++];
        for (auto& v : J["multipliers"].a) y.eg_mult.push_back(v.i64());
        for (auto& row : J["primes"].a) for (auto& v : row.a) y.eg_primes.push_back(v.i64());
        for (auto& v : J["offsets"].a) y.eg_offs.push_back(v.i64());
      }
      if (l % 8 == 7) fprintf(stderr, "deepseek_v41: loaded layer %d\n", l);
    }
    const size_t R = max_rows, RK = R * c.topk, I = c.moe_inter;
    auto B = [&](size_t n) { return g.alloc(std::max<size_t>(n, 16)); };
    tok = B(R * 4); posb = B(R * 4); st = B(R * 4 * H * 2); mixA = B(R * 24 * 4); mixF = B(R * 24 * 4);
    x = B(R * H * 2); xn = B(R * H * 2); f = B(R * H * 2); qa = B(R * c.q_lora * 2); qn = B(R * c.q_lora * 2);
    q = B(R * NH * D * 2); kv = B(R * D * 2); att = B(R * NH * D * 2); oa = B(R * c.o_groups * c.o_lora * 2);
    ckv = B(R * D * 2); cgt = B(R * D * 2); iq = B(R * IH * DI * 2); wpb = B(R * IH * 2); wpf = B(R * IH * 4);
    ridx = B(RK * 4); rw = B(RK * 4); offs = B((size_t)c.experts * 4); perm = B(RK * 4); inv = B(RK * 4);
    xs = B(RK * H * 2); g1 = B(RK * I * 2); u3 = B(RK * I * 2); act = B(RK * I * 2); dn = B(RK * H * 2);
    sg = B(R * I * 2); su = B(R * I * 2); sa = B(R * I * 2); so = B(R * H * 2);
    emb = B(R * 24 * c.engram_dim * 2); egkv = B(R * 5 * H * 2);
    if (L[0].xw1 || std::any_of(L.begin(), L.end(), [](const Layer& y) { return (bool)y.xw1; })) {
      const size_t W_ = std::max<size_t>(H, I);
      x3s.max_tiles = (int)(RK + c.experts);
      x3s.xa = B(RK * W_ * 2); x3s.xb = B(RK * W_ * 2); x3s.part = B(RK * W_ * 4); x3s.part_floats = RK * W_;
      x3s.nax = g.nax && knob::on(KN::DS_X3_NAX);
      if (knob::on(KN::DS_X3_GLU)) x3s.part2 = B(RK * I * 4);  // pf082m: the up expert's partials (+RK x I x 4 bytes)
      x3s.tiles = B((size_t)x3s.max_tiles * 16); x3s.tcount = B(16);
      fprintf(stderr, "deepseek_v41: EXL3 routed experts, %.1f GiB; dense EXL3 linears folded to bf16\n", x3_bytes / 1073741824.0);
    }
    for (Layer& y : L)
      if (y.engram)
        for (BufRef* b : {y.egr, y.egrB})
          for (int k = 0; k < 3; k++) b[k] = B(R * 24 * (k < y.egn ? y.egrb[k] : 0));
    lg = B((size_t)V * 4 * 64);
    lgb = B((size_t)V * 2 * 64);
    selpool = B(R * KSEL * 4);
    selcnt = B(R * 4);
    xq = B(R * H * 2); ones = B(RK * 4);
    for (size_t b = 0; b < RK; b++) ones.ptr<float>()[b] = 1.f;
    pkv = B(std::max<size_t>(R, 64) * 64 * 4); pki = B(std::max<size_t>(R, 64) * 64 * 4); pks = B(R * 4);
    zint = B(R * 4);
    imgsel = B(3 * R * 4); imgrows = B(R * 4);
    memset(zint.ptr<char>(), 0, R * 4);
    bt_ring = B(kDsTab * 4); bt_iota = B(kDsTab * 4);
    for (int j = 0; j < kDsTab; j++) { bt_ring.ptr<int>()[j] = j % (kDsRing / 32); bt_iota.ptr<int>()[j] = j; }
    if (lmqa_rows > 0) {
      ops::LmqaShape ls;
      ls.H = NH; ls.DK = D; ls.DV = D; ls.q_f32 = false; ls.out_f32 = false; ls.sinks = true;
      ls.window = c.window; ls.grp = 1; ls.scale = 1.f / std::sqrt((float)D); ls.C = 32;
      lmqa = std::make_unique<ops::LatentMqaDecode>(g, ls);
      if (lmqa_rows > kDsRing - c.window + 1) lmqa_rows = kDsRing - c.window + 1;
    }
    rlog = B(R * (size_t)c.experts * 4);
    iota = B(RK * 4); rowof = B(RK * 4);  // gather-GEMV indices: b -> b, and b -> b / topk (its row)
    for (size_t b = 0; b < RK; b++) { iota.ptr<uint32_t>()[b] = (uint32_t)b; rowof.ptr<uint32_t>()[b] = (uint32_t)(b / c.topk); }
    dummy = B(1024);
    if (const char* ce = knob::raw(KN::DS_CED); ce && atoi(ce) > 0) {  // CED needs a ratio-1 midpoint that every later layer reads
      const int mid = c.layers / 2;
      bool ok = L[mid].src && L[mid].ratio == 1;
      for (int l = mid + 1; l < c.layers; l++) ok = ok && !L[l].src && !L[l].engram && (L[l].ratio == 0 || c.kv_src[l] == mid);
      for (int l = mid; l < c.layers; l++) ok = ok && !L[l].engram;
      if (ok) {
        ced_min = atoi(ce); ced_mid = mid;
        st2 = B(R * 4 * H * 2); mixA2 = B(R * 24 * 4); xn2 = B(R * H * 2); posb2 = B(R * 4); rowsel = B(R * 4);
        fprintf(stderr, "deepseek_v41: CED prefill from %d rows: layers %d.. run on each item's last %d rows\n", ced_min, mid, c.window);
      } else fprintf(stderr, "deepseek_v41: DS_CED ignored: this layer layout has no CED midpoint\n");
    }
    if (knob::on(KN::DS_CONE)) {
      const int mid = c.layers / 2;
      bool ok = L[mid].src && L[mid].ratio == 1;
      for (int l = mid + 1; l < c.layers; l++) ok = ok && !L[l].src && !L[l].engram && (L[l].ratio == 0 || c.kv_src[l] == mid);
      if (ok && ced_min <= 0) {
        cone_mid = mid;
        cone_rows = c.window + (c.layers - 1 - mid) * (c.window - 1);
        if (const int rp = knob::i(KN::DS_REPLAY); rp > 0) {
          replay_rows = std::max(c.window, rp == 1 ? c.window : rp);
          cone_rows = std::min(cone_rows, replay_rows);
          fprintf(stderr, "deepseek_v41: DS_REPLAY: decoder SWA bounded replay of %d rows (approximate; window cut at the replay start)\n", cone_rows);
        } else fprintf(stderr, "deepseek_v41: DS_REPLAY=0: exact cone of %d decoder rows (bounded replay is in `fast`)\n", cone_rows);
        cone_ring = (cone_rows + 31) / 32 * 32;
        if (!st2.buf) { st2 = B(R * 4 * H * 2); mixA2 = B(R * 24 * 4); xn2 = B(R * H * 2); posb2 = B(R * 4); rowsel = B(R * 4); }
        mixF2 = B(R * 24 * 4);
        if ((int)R < cone_rows) { fprintf(stderr, "deepseek_v41: DS_CONE needs max_rows >= %d (have %zu)\n", cone_rows, R); exit(1); }
        fprintf(stderr, "deepseek_v41: exact prefill cone: layers %d.. run on each prompt chunk's last %d rows\n", mid, cone_rows);
        if (knob::on(KN::DS_CONE_SHRINK) && replay_rows <= 0) {
          cone_shrink = true;
          shrsel = B(R * 4 * (size_t)c.layers);
          fprintf(stderr, "deepseek_v41: DS_CONE_SHRINK: layer l > %d keeps window + (%d - l) x %d rows of a cone\n", mid, c.layers - 1, c.window - 1);
        }
      } else fprintf(stderr, "deepseek_v41: DS_CONE ignored (layer layout, or DS_CED set)\n");
    }
    // Dense A8 (DS_A8D rows, 0 = off): INT8 copies of the MXFP8 projections with K / 32 in {40, 72, 160, 256} and N % 64 == 0
    if (const char* a8d = knob::raw(KN::DS_A8D); a8d && atoi(a8d) > 0) {
      ds_a8d.rows = atoi(a8d); ds_a8d.max_rows = (int)R;
      size_t kmax = 0, extra = 0;
      std::vector<DsLin*> lins;
      for (Layer& y : L)
        for (DsLin* d : {&y.wqa, &y.wqb, &y.wkv, &y.wob, &y.cwkv, &y.cwg, &y.iwk, &y.iwqb, &y.iwp, &y.s1, &y.s2, &y.s3})
          if (d->is_mx && d->mx.bits == 8 && d->N % 64 == 0 && d->K % 64 == 0 &&
              (d->K / 32 == 40 || d->K / 32 == 72 || d->K / 32 == 160 || d->K / 32 == 256)) lins.push_back(d);
      id<MTLCommandBuffer> cb = [g.queue commandBuffer];
      Enc e(g, cb);
      for (DsLin* d : lins) {
        MxLinear& m = d->mx;
        const size_t wb = (size_t)m.N * m.K, sb = (size_t)m.N * m.K / 32;
        m.w8 = g.alloc(wb); m.s8 = g.alloc(sb); extra += wb + sb; kmax = std::max(kmax, (size_t)m.K);
        const int total = (int)sb;
        e.k("ds_mxfp8_to_int8").buf(0, m.w).buf(1, m.s).buf(2, m.w8).buf(3, m.s8).args(4, total);
        e.threads(MTLSizeMake(total, 1, 1), MTLSizeMake(256, 1, 1));
      }
      e.end(); commit(cb);
      ds_a8d.qa = B(R * kmax); ds_a8d.sa = B(R * (kmax / 64) * 4); ds_a8d.tiles = B((R / 128 + 2) * 16);
      ds_a8d.cnt = B(16); ds_a8d.zero = B(16); memset(ds_a8d.zero.ptr<char>(), 0, 16); ds_a8d.iota = iota;
      fprintf(stderr, "deepseek_v41: dense A8 from %d rows: %zu MXFP8 projections, +%.1f GiB INT8 copies\n", ds_a8d.rows,
              lins.size(), extra / 1073741824.0);
    }
  }

  // Bytes one request holds on the GPU in ds_server: its sequence (seq_bytes), the exact prefill cone's ring (tail_st,
  // tail_mix, when the cone is on) and its prompt-end snapshot (window rings, pending rows, the cone ring under replay).
  // kept = true: a finished sequence in the cache (park_seq has released its cone ring unless DS_REPLAY keeps it).
  size_t req_bytes(int cap, bool kept = false) const {
    const size_t cone = cone_mid > 0 ? (size_t)cone_ring * 4 * H * 2 + (size_t)cone_ring * 24 * 4 : 0;
    const size_t snap = (size_t)c.layers * kDsRing * D * 2 + (size_t)c.layers * 2 * D * 2 + (replay_rows > 0 ? cone : 0);
    return seq_bytes(cap) + (kept && replay_rows == 0 ? 0 : cone) + snap;
  }
  // Bytes a sequence of `cap` tokens holds in caches (for admission).
  size_t seq_bytes(int cap) const {
    size_t b = (size_t)c.layers * kDsRing * D * 2;
    for (int l = 0; l < c.layers; l++)
      if (L[l].src) b += (size_t)(cap / L[l].ratio + 1) * (D + DI) * 2 + 4 * D;
    return b;
  }
  void init_seq(DsSeq& s, int cap) {
    s.pos = 0; s.cap = cap; s.hist.clear();
    s.win.assign(c.layers, BufRef());
    for (int l = 0; l < c.layers; l++) s.win[l] = g.alloc((size_t)kDsRing * D * 2);
    for (int l = 0; l < c.layers; l++)
      if (L[l].src) {
        const size_t rows = cap / L[l].ratio + 1;
        s.comp[l] = g.alloc(rows * D * 2); s.idxk[l] = g.alloc(rows * DI * 2); s.G[l] = 0;
        if (L[l].ratio == 2) s.pend[l] = g.alloc((size_t)2 * D * 2);
      }
    if (cone_mid > 0 && !s.tail_st.buf) { s.tail_st = g.alloc((size_t)cone_ring * 4 * H * 2); s.tail_mix = g.alloc((size_t)cone_ring * 24 * 4); }
    s.tail_end = -1; s.tail_n = 0; s.dec_stale = false;
  }

  // DSpark verify: after a step that ran T rows of s as one all_rows item from position p0, keep only the first `keep`
  // rows (the anchor and the accepted drafts). The window ring needs nothing (later positions overwrite their rows);
  // compressed rows and index keys are cut to the kept groups; a ratio-2 source whose kept end is odd gets its pending
  // row back from the step's saved compressor inputs; Engram's token history is cut.
  void verify_keep(DsSeq& s, int p0, int keep) {
    id<MTLCommandBuffer> cb = [g.queue commandBuffer];
    Enc e(g, cb);
    verify_keep_enc(e, s, p0, keep);
    e.end();
    commit(cb);
  }
  // verify_keep's work into the caller's encoder (ds-mac: several sequences' keeps in one command buffer)
  void verify_keep_enc(Enc& e, DsSeq& s, int p0, int keep) {
    const int q = p0 + keep;
    s.pos = q;
    s.hist.resize(q);
    for (int l = 0; l < c.layers; l++) {
      if (!L[l].src) continue;
      s.G[l] = q / L[l].ratio;
      if (L[l].ratio == 2 && (q & 1)) {
        const int r = (q - 1) - s.vk0;
        copy16(e, s.vk.at(l).at((size_t)r * D * 2), s.pend.at(l), D);
        copy16(e, s.vk.at(l).at((size_t)(kVerifyMax + 1 + r) * D * 2), s.pend.at(l).at((size_t)D * 2), D);
      }
    }
  }

  // Snapshot / restore (prefix reuse for agents' follow-up turns).
  void snapshot(DsSeq& s, DsSnap& sn) {
    if (sn.win.empty()) {
      sn.win.resize(c.layers);
      for (int l = 0; l < c.layers; l++) sn.win[l] = g.alloc((size_t)kDsRing * D * 2);
      for (auto& [l, b] : s.pend) sn.pend[l] = g.alloc((size_t)2 * D * 2);
    }
    if (sn.dring.size() != s.dring.size()) {
      for (auto& b : sn.dring) g.release(b.buf);
      sn.dring.clear();
      for (size_t k = 0; k < s.dring.size(); k++) sn.dring.push_back(g.alloc((size_t)kDsRing * D * 2));
    }
    sn.pos = s.pos; sn.hist = s.hist; sn.G = s.G; sn.dec_stale = s.dec_stale;
    const bool tail = replay_rows > 0 && s.tail_st.buf && s.tail_end == s.pos && s.tail_n > 0;
    if (tail && !sn.tail_st.buf) { sn.tail_st = g.alloc((size_t)cone_ring * 4 * H * 2); sn.tail_mix = g.alloc((size_t)cone_ring * 24 * 4); }
    sn.tail_n = tail ? s.tail_n : 0; sn.tail_end = tail ? s.tail_end : -1;
    id<MTLCommandBuffer> cb = [g.queue commandBuffer];
    Enc e(g, cb);
    if (tail) { copy16(e, s.tail_st, sn.tail_st, (size_t)cone_ring * 4 * H); copy16(e, s.tail_mix, sn.tail_mix, (size_t)cone_ring * 48); }
    for (int l = 0; l < c.layers; l++) copy16(e, s.win[l], sn.win[l], (size_t)kDsRing * D);
    for (auto& [l, b] : s.pend) copy16(e, b, sn.pend[l], (size_t)2 * D);
    for (size_t k = 0; k < s.dring.size(); k++) copy16(e, s.dring[k], sn.dring[k], (size_t)kDsRing * D);
    e.end();
    commit(cb);
  }
  void restore(DsSeq& s, const DsSnap& sn) {
    if (sn.dec_stale) { fprintf(stderr, "deepseek_v41: restore of a snapshot taken mid-prompt (DS_CONE tail not kept)\n"); abort(); }
    if (cone_mid > 0 && !s.tail_st.buf) { s.tail_st = g.alloc((size_t)cone_ring * 4 * H * 2); s.tail_mix = g.alloc((size_t)cone_ring * 24 * 4); }  // park_seq
    s.pos = sn.pos; s.hist = sn.hist; s.G = sn.G;
    s.tail_end = -1; s.tail_n = 0; s.dec_stale = false;  // the cone's tail ring is not part of a snapshot
    id<MTLCommandBuffer> cb = [g.queue commandBuffer];
    Enc e(g, cb);
    // DS_REPLAY: bring the tail back and mark the decoder rings stale, so the next prompt end replays the last
    // replay_rows positions (reaching back into the snapshot's tail) exactly as a cold run of the same text does
    if (replay_rows > 0 && sn.tail_st.buf && sn.tail_end == sn.pos && s.tail_st.buf) {
      copy16(e, sn.tail_st, s.tail_st, (size_t)cone_ring * 4 * H); copy16(e, sn.tail_mix, s.tail_mix, (size_t)cone_ring * 48);
      s.tail_n = sn.tail_n; s.tail_end = sn.tail_end; s.dec_stale = true;
    }
    for (int l = 0; l < c.layers; l++) copy16(e, sn.win[l], s.win[l], (size_t)kDsRing * D);
    for (auto& [l, b] : sn.pend) copy16(e, b, s.pend.at(l), (size_t)2 * D);
    // DSpark's context keys as of the snapshot: without them a resumed prompt shorter than the window would draft
    // over keys a later turn's decode wrote into the same ring rows
    for (size_t k = 0; k < sn.dring.size() && k < s.dring.size(); k++) copy16(e, sn.dring[k], s.dring[k], (size_t)kDsRing * D);
    e.end();
    commit(cb);
  }
  void free_snap(DsSnap& sn) {
    for (auto& b : sn.win) g.release(b.buf);
    for (auto& [l, b] : sn.pend) g.release(b.buf);
    for (auto& b : sn.dring) g.release(b.buf);
    if (sn.tail_st.buf) { g.release(sn.tail_st.buf); g.release(sn.tail_mix.buf); sn.tail_st = {}; sn.tail_mix = {}; }
    sn.win.clear(); sn.pend.clear(); sn.dring.clear();
  }

  double gpu_busy = 0;  // seconds of GPU time over every waited command buffer (DSpark round accounting in ds_gen)
  void commit(id<MTLCommandBuffer> cb) {
    [cb commit];
    [cb waitUntilCompleted];
    gpu_busy += cb.GPUEndTime - cb.GPUStartTime;
    if (cb.error) { fprintf(stderr, "deepseek_v41: GPU error: %s\n", cb.error.localizedDescription.UTF8String); exit(1); }
  }
  // A hyper-connection's mixes for R rows.
  void hc_mix(Enc& e, const BufRef* hc, const BufRef& out, int R) {
    // Default: the one-threadgroup-per-row ds_hc_mix (verified; every gate and benchmark ran it, as DS_HC1=1).
    // DS_HC_SPLIT=1: ds_hc_part + ds_hc_fin, faster but its logits moved (cos 0.993 vs check4 at T=2048, 20 Nov 08:00):
    // unverified, so opt-in.
    static const bool one = !(knob::on(KN::DS_HC_SPLIT));
    const int K = 4 * H;
    if (one || K % 512) {
      struct { int H, iters; float eps, hc_eps; } ma{H, c.hc_iters, c.eps, c.hc_eps};
      e.k("ds_hc_mix").buf(0, st).buf(1, hc[0]).buf(2, hc[1]).buf(3, hc[2]).buf(4, out).args(5, ma);
      e.groups(MTLSizeMake(R, 1, 1), MTLSizeMake(256, 1, 1));
      return;
    }
    const int S = K / 512;
    BufRef part = tmp((size_t)R * S * 25 * 4);
    struct { int H, S; } pa{H, S};
    e.k("ds_hc_part").buf(0, st).buf(1, hc[0]).buf(2, part).args(3, pa);
    e.groups(MTLSizeMake(S, R, 1), MTLSizeMake(256, 1, 1));
    struct { int H, iters; float eps, hc_eps; int S, T; } fa{H, c.hc_iters, c.eps, c.hc_eps, S, R};
    e.k("ds_hc_fin").buf(0, part).buf(1, hc[1]).buf(2, hc[2]).buf(3, out).args(4, fa);
    e.threads(MTLSizeMake(R, 1, 1), MTLSizeMake(64, 1, 1));
  }
  // DS_MHC_FUSED (p20-ds): one boundary in two launches (kernels/model/dsv41_dec.metal): the mixes of `hc` into
  // mix_out; the streams collapsed with mix_prev's pre (stream 0 when first), RMS-normed with w into y.
  void mhc(Enc& e, const BufRef* hc, const BufRef& mix_out, const BufRef& mix_prev, const BufRef& w, const BufRef& y, int R,
           bool first_) {
    const int S = 4 * H / 512;
    BufRef part = tmp((size_t)R * S * 25 * 4);
    struct { int H, S, iters; float eps, hc_eps; int first, skip; } a{H, S, c.hc_iters, c.eps, c.hc_eps, first_ ? 1 : 0, 0};
    e.k("ds_mhc_part").buf(0, st).buf(1, hc[0]).buf(2, part).args(3, a);
    e.groups(MTLSizeMake(S, R, 1), MTLSizeMake(256, 1, 1));
    e.k(mhc_wide ? "ds_mhc_pre_w" : "ds_mhc_pre").buf(0, st).buf(1, part).buf(2, hc[1]).buf(3, hc[2]).buf(4, mix_out).buf(5, mix_prev).buf(6, w)
        .buf(7, y).args(8, a);
    e.groups(MTLSizeMake(R, 1, 1), MTLSizeMake(mhc_wide ? 1024 : 256, 1, 1));
  }
  bool mhc_fused = knob::on(KN::DS_MHC_FUSED);
  bool mhc_wide = knob::on(KN::DS_MHC_WIDE);
  // DS_CONE (p20-ds step 6, TF's exact "decoder suffix cone"): the layers after the ratio-1 midpoint read only its
  // compressed rows and their own window, so the prompt's last row (and the last window - 1 rows every later layer's
  // ring needs) depend only on the last cone_rows = window + (layers - 1 - mid) * (window - 1) rows of the midpoint's
  // input. A prompt chunk runs the encoder half (and the midpoint's compression) on every row, then the decoder half on
  // those rows only, taken from the sequence's tail ring and the chunk. The first window - 1 rows a decoder layer
  // computes are wrong (their window reaches before the cone) and are never read by a row that is kept. Bit-identical to
  // running every row as long as the kernels' per-row results do not depend on the row count (gated).
  int cone_mid = -1, cone_rows = 0, cone_ring = 0;
  // DS_CONE_SHRINK: the decoder half of a cone step drops each item's first window - 1 rows before every layer in
  // (cone_mid, shrink_stop]; shrsel holds one row list per layer (host-written while earlier layers are still
  // encoded, so never shared between layers). cm_base / sel_base: each item's first row in the candidate-mask and
  // selection-count row space (= ro[i] when no rows were dropped since they were written).
  bool cone_shrink = false;
  int shrink_stop = -1;
  BufRef shrsel;
  std::vector<int> cm_base, sel_base;
  // DS_REPLAY (opt-in, approximate; arXiv 2609.19969 sec. 3.2.2 "decoder SWA bounded replay", Pico's CED): the cone
  // shrinks to replay_rows (>= window) and a prompt end that replays (it adds >= replay_rows rows, or follows chunks that
  // skipped the decoder half) cuts every decoder layer's window at the replay's first row: a query at position i reads
  // window keys in [max(s, i - W + 1), i]. The midpoint's compression (every layer's global KV) stays exact for every row;
  // only the decoder layers' window KV of the replay rows (and the rows that read it) differ from a full pass.
  int replay_rows = 0;
  BufRef mixF2;
  // DS_QAT (p20-ds step 4): DeepSeek's official activation rounding (fakequant.py / kernel.py): FP8 inputs of the FP8
  // linears and experts, FP8 window key, FP4 compressed KV (e4m3 scales, 16) and indexer q / k (ue8m0, 32), FP8 o
  // before wo_a and wo_b, FP8 Engram rows; routed expert outputs weighted before the down projection's rounding.
  // 0 = bf16 activations (the pre-21-Nov engine, named "bf16act").
  bool qat = knob::on(KN::DS_QAT);
  bool dec_phases = knob::on(KN::DS_DEC_PHASES);  // decode layers: independent dispatches overlap (same bits)
  bool index_dec = knob::on(KN::DS_INDEX_DEC);
  bool router_rank = knob::on(KN::DS_ROUTER_RANK);  // routing through ds_router_rank  // decode-row indexer scores through ds_index_dec
  BufRef xq, ones;
  void fq8(Enc& e, const BufRef& in, const BufRef& out, size_t n) {
    struct { int n, mode; } a{(int)n, 0};
    e.k("ds_fq8").buf(0, in).buf(1, out).args(2, a);
    e.threads(MTLSizeMake(n, 1, 1), MTLSizeMake(256, 1, 1));
  }
  void fq8h(Enc& e, const BufRef& in, const BufRef& out, const BufRef& outh, size_t n) {  // fq8 + a half copy (ds_mm8h input)
    struct { int n, mode; } a{(int)n, 0};
    e.k("ds_fq8h").buf(0, in).buf(1, out).args(2, a).buf(3, outh);
    e.threads(MTLSizeMake(n, 1, 1), MTLSizeMake(256, 1, 1));
  }
  void fq4(Enc& e, const BufRef& x_, size_t n, int mode) {
    struct { int n, mode; } a{(int)n, mode};
    e.k("ds_fq4").buf(0, x_).buf(1, x_).args(2, a);
    e.threads(MTLSizeMake(n, 1, 1), MTLSizeMake(256, 1, 1));
  }
  void norm(Enc& e, const BufRef& in, const BufRef& w, const BufRef& o, int rows, int Dn) {
    struct { int D; float eps; int is, os; } a{Dn, c.eps, Dn, Dn};
    e.k("ds_rmsnorm").buf(0, in).buf(1, w).buf(2, o).args(3, a);
    e.groups(MTLSizeMake(rows, 1, 1), MTLSizeMake(256, 1, 1));
  }
  void rope_p(Enc& e, const BufRef& xb, const BufRef& fr, int rows, int heads, int Dh, int inverse) {
    struct { int heads, D; float scale; int inverse; } a{heads, Dh, 1.f, inverse};
    e.k("ds_rope_p").buf(0, xb).buf(1, fr).buf(2, posb).args(3, a);
    e.threads(MTLSizeMake(32, heads, rows), MTLSizeMake(32, 1, 1));
  }
  void rope0(Enc& e, const BufRef& xb, const BufRef& fr, int rows, int heads, int Dh, int pos0, float scale) {
    struct { int heads, D, pos0; float scale; int inverse; } a{heads, Dh, pos0, scale, 0};
    e.k("ds_rope").buf(0, xb).buf(1, fr).args(2, a);
    e.threads(MTLSizeMake(32, heads, rows), MTLSizeMake(32, 1, 1));
  }
  void copy16(Enc& e, const BufRef& src, const BufRef& dst, size_t n) {
    if (!n) return;
    struct { int n; } a{(int)n};
    e.k("ds_copy16").buf(0, src).buf(1, dst).args(2, a);
    e.threads(MTLSizeMake(n, 1, 1), MTLSizeMake(256, 1, 1));
  }

  // Ring <-> contiguous rows (at most two copies each: the ring wraps once).
  void ring_read(Enc& e, const BufRef& ring, int p0, int n, const BufRef& dst) {
    for (int k = 0; k < n;) {
      const int r = (p0 + k) % kDsRing, m = std::min(n - k, kDsRing - r);
      copy16(e, ring.at((size_t)r * D * 2), dst.at((size_t)k * D * 2), (size_t)m * D);
      k += m;
    }
  }
  void ring_write(Enc& e, const BufRef& src, int p0, int n, const BufRef& ring) {  // n <= kDsRing
    for (int k = 0; k < n;) {
      const int r = (p0 + k) % kDsRing, m = std::min(n - k, kDsRing - r);
      copy16(e, src.at((size_t)k * D * 2), ring.at((size_t)r * D * 2), (size_t)m * D);
      k += m;
    }
  }

  // all_rows (DSpark verify): picks for every row of the item, not only the last; it also keeps the ratio-2 compressor
  // inputs so verify_keep() can roll a rejected tail back.
  // prompt_end (DS_CONE): this chunk ends the prompt (or whatever the caller will read next), so the decoder half runs
  // on its cone; false skips the decoder half for the chunk (one throwaway row) and only saves the midpoint's input rows.
  // emb (mm, image prompts): bf16 rows [n, H] for this item's toks >= V (image-span rows: content keys), the i-th such
  // id taking row i; null when it has none. Those rows take the row as their input, the image routing bias (bias_vl)
  // and no Engram (their compressed token is dead for the n-gram hash, and their gate is zero).
  struct Item { DsSeq* s; std::vector<int> toks; bool all_rows = false; bool prompt_end = true; const uint16_t* emb = nullptr; };
  // The rows an item keeps from the midpoint on: kc of its own last rows, nt tail rows saved by its earlier chunks.
  // Decode / verify rows and chunks after a full decoder pass read valid rings (no tail rows; the cone may still drop a
  // long chunk's early rows); a chunk that skips the decoder half keeps one throwaway row; after a skipped chunk, the
  // prompt's last chunk reaches into the tail.
  void cone_plan(const Item& it, int T, int& kc, int& nt) const {
    const DsSeq& s = *it.s;
    const int avail = s.tail_end == s.pos ? s.tail_n : 0;
    nt = 0;
    if (!it.prompt_end) kc = 1;
    else { kc = std::min(T, cone_rows); nt = s.dec_stale ? std::min(cone_rows - kc, avail) : 0; }
  }
  // A step's rows after the cone: what every per-row scratch buffer must hold from the midpoint on (= its rows in
  // when no cone runs). A prompt-end chunk of a stale sequence grows to as many as cone_rows; another chunk shrinks to
  // one row. step() aborts above max_rows; a caller that builds steps from several requests asks fits() first.
  int rows_after(const std::vector<Item>& items, bool* cone = nullptr) const {
    const int n = (int)items.size();
    int R = 0, R2 = 0;
    bool cs = false;
    for (int i = 0; i < n; i++) {
      const int T = (int)items[i].toks.size();
      R += T;
      if (cone_mid > 0) {
        int kc, nt;
        cone_plan(items[i], T, kc, nt);
        R2 += kc + nt;
        cs = cs || !items[i].prompt_end || items[i].s->dec_stale;
      }
    }
    cs = cone_mid > 0 && (cs || R > n);
    if (cone) *cone = cs;
    return cs ? R2 : R;
  }
  bool fits(const std::vector<Item>& items) const {
    int R = 0;
    for (auto& it : items) R += (int)it.toks.size();
    return R <= max_rows && rows_after(items) <= max_rows;
  }
  std::vector<int> rows_out;  // per item: rows it had at the step's end (DS_CONE shrinks a prompt chunk to its cone)
  static constexpr int kVerifyMax = 15;  // ds-mac (15 Dec): 8 -> 15 for deeper copy-draft verifies (DS_VERIFY_ROWS)
  // Testing (ds_gen --all, the 2,047-position prefill gate): when set, a one-item step writes the fp32 logits of every
  // row (the decode head's row kernels, 64 rows a pass) to all_out [R, V]; needs DS_CONE=0 (the cone drops rows).
  float* all_out = nullptr;
  // DSpark taps: the mean of the 4 streams entering each of these layers, per row, bf16 [R, 3, H] (taps_on).
  bool taps_on = false;
  int tap_l[3] = {-1, -1, -1};
  BufRef taps;
  // KV-source compression of every item's rows (phases P1..P6 of step's per-sequence section; the caller is inside a
  // phase section). Appends compressed rows and index keys and advances s.G[l].
  void compress_rows(Enc& e, Layer& y, int l, std::vector<Item>& items, const std::vector<int>& ro, int n) {
    const int ratio = y.ratio;
    struct C1 { BufRef cr, ik, ck_, cg_; int G0 = 0, T = 0, ng = 0, nr = 0; bool odd = false; };
    std::vector<C1> cs(n);
    {
            for (int i = 0; i < n; i++) {
              DsSeq& s = *items[i].s;
              C1& u = cs[i];
              u.T = ro[i + 1] - ro[i]; u.G0 = s.G[l];
              u.cr = s.comp[l].at((size_t)u.G0 * D * 2); u.ik = s.idxk[l].at((size_t)u.G0 * DI * 2);
              if (ratio == 1) { u.ng = u.T; continue; }
              u.odd = s.pos & 1; u.nr = u.T + (u.odd ? 1 : 0); u.ng = u.nr / 2;
              u.ck_ = tmp((size_t)u.nr * D * 2); u.cg_ = tmp((size_t)u.nr * D * 2);
            }
            if (ratio != 1) {
              for (int i = 0; i < n; i++) {  // P1: gather the pending row and this step's rows
                DsSeq& s = *items[i].s; C1& u = cs[i];
                if (u.odd) { copy16(e, s.pend[l], u.ck_, D); copy16(e, s.pend[l].at((size_t)D * 2), u.cg_, D); }
                copy16(e, ckv.at((size_t)ro[i] * D * 2), u.ck_.at((size_t)(u.odd ? D : 0) * 2), (size_t)u.T * D);
                copy16(e, cgt.at((size_t)ro[i] * D * 2), u.cg_.at((size_t)(u.odd ? D : 0) * 2), (size_t)u.T * D);
              }
              e.bar();
              for (int i = 0; i < n; i++)  // verify items: keep the compressor inputs for verify_keep()
                if (items[i].all_rows && cs[i].nr <= kVerifyMax + 1) {
                  DsSeq& s = *items[i].s; C1& u = cs[i];
                  BufRef& v = s.vk[l];
                  if (!v.buf) v = g.alloc((size_t)2 * (kVerifyMax + 1) * D * 2);
                  copy16(e, u.ck_, v, (size_t)u.nr * D);
                  copy16(e, u.cg_, v.at((size_t)(kVerifyMax + 1) * D * 2), (size_t)u.nr * D);
                  s.vk0 = s.pos - (u.odd ? 1 : 0);
                }
              for (int i = 0; i < n; i++) {  // P2: pool pairs; the last odd row waits for its partner
                DsSeq& s = *items[i].s; C1& u = cs[i];
                if (u.ng > 0) {
                  struct { int G, D; } pa{u.ng, D};
                  e.k("ds_pool2").buf(0, u.ck_).buf(1, u.cg_).buf(2, u.cr).args(3, pa);
                  e.threads(MTLSizeMake(D, u.ng, 1), MTLSizeMake(256, 1, 1));
                }
                if (u.nr & 1) {
                  copy16(e, u.ck_.at((size_t)(u.nr - 1) * D * 2), s.pend[l], D);
                  copy16(e, u.cg_.at((size_t)(u.nr - 1) * D * 2), s.pend[l].at((size_t)D * 2), D);
                }
              }
              e.bar();
            }
            for (int i = 0; i < n; i++) {  // P3: norm (ratio 1: from this step's latent rows)
              C1& u = cs[i];
              if (u.ng > 0) norm(e, ratio == 1 ? ckv.at((size_t)ro[i] * D * 2) : u.cr, y.cnw, u.cr, u.ng, D);
            }
            e.bar();
            for (int i = 0; i < n; i++) if (cs[i].ng > 0) ds_run_lin(g, e, cs[i].cr, y.iwk, cs[i].ik, cs[i].ng);  // P4: index keys (unroped latent)
            e.bar();
            for (int i = 0; i < n; i++) {  // P5
              C1& u = cs[i];
              if (u.ng == 0) continue;
              norm(e, u.ik, y.iknw, u.ik, u.ng, DI);
              rope0(e, u.cr, y.freqs, u.ng, 1, D, u.G0, (float)ratio);
            }
            e.bar();
            for (int i = 0; i < n; i++) if (cs[i].ng > 0) rope0(e, cs[i].ik, y.freqs, cs[i].ng, 1, DI, cs[i].G0, (float)ratio);  // P6
            if (qat)  // QAT: compressed KV FP4 (e4m3 scales, 16), after its RoPE (P5)
              for (int i = 0; i < n; i++) if (cs[i].ng > 0) fq4(e, cs[i].cr, (size_t)cs[i].ng * D, 1);
            e.bar();
            if (qat) {  // QAT: index keys FP4 (ue8m0, 32), after their RoPE (P6)
              for (int i = 0; i < n; i++) if (cs[i].ng > 0) fq4(e, cs[i].ik, (size_t)cs[i].ng * DI, 0);
              e.bar();
            }
            for (int i = 0; i < n; i++) items[i].s->G[l] = cs[i].G0 + cs[i].ng;
          }
  }


  // One step over several sequences; writes each item's last-row logits (f32, V each) to out[i * V] (out may be null),
  // and with picks, each item's greedy token (argmax on the GPU, ties to the lower id) to picks[i].
  // With all_rows items (a DSpark verify), out gets every head row's logits in the order of the picks instead.
  void step(std::vector<Item>& items, float* out, int* picks = nullptr) {
    const int n = (int)items.size();
    std::vector<int> ro(n + 1, 0), pos0(n);
    for (int i = 0; i < n; i++) { ro[i + 1] = ro[i] + (int)items[i].toks.size(); pos0[i] = items[i].s->pos; }
    int R = ro[n];  // CED (below) shrinks it to the kept rows from the midpoint layer on
    if (R > max_rows) { fprintf(stderr, "deepseek_v41: step of %d rows > %d\n", R, max_rows); abort(); }
    {  // decode-shaped: every sequence has at most DS_MID_DEC rows (0: any step, the cap goes by total rows)
      static const int mid = knob::i(KN::DS_MID_DEC);
      // ds-mac: a verify item (all_rows) of up to DS_VERIFY_ROWS rows also counts as decode-shaped (prompt chunks keep mid)
      static const int vrows = std::min(knob::i(KN::DS_VERIFY_ROWS), kVerifyMax + 1);
      int mx = 0;
      for (int i = 0; i < n; i++) {
        const int t = ro[i + 1] - ro[i];
        mx = std::max(mx, items[i].all_rows && t <= vrows ? std::min(t, std::max(mid, 1)) : t);
      }
      ds_rows_wide = mid <= 0 || mx <= mid;
    }
    // DS_CONE: the step runs the cone when any row is a prompt chunk's (more rows than items, a chunk that skips the
    // decoder half, or a stale sequence's last chunk, which needs its tail rows even at one row). Its rows from the
    // midpoint on are checked against the scratch before anything is encoded.
    bool cone_step = false;
    const int R_in = R;
    const int R_after = rows_after(items, &cone_step);  // = R without a cone
    if (R_after > max_rows) { fprintf(stderr, "deepseek_v41: step of %d rows after the cone > %d\n", R_after, max_rows); abort(); }
    // mm: image-span rows (ids >= V). The token buffer gets id 0 there (the embedding pass reads a valid row, then
    // the image rows are overwritten); hist keeps the content keys (prefix matching).
    std::vector<int> img_row;  // this step's image rows (row index), in row order
    for (int i = 0; i < n; i++) {
      DsSeq& s = *items[i].s;
      if (s.pos + (int)items[i].toks.size() > s.cap) { fprintf(stderr, "deepseek_v41: sequence over its capacity\n"); abort(); }
      for (int r = 0; r < (int)items[i].toks.size(); r++) {
        int t = items[i].toks[r];
        if (t >= V) {
          if (!items[i].emb) { fprintf(stderr, "deepseek_v41: image row (id %d) without embeds\n", t); abort(); }
          img_row.push_back(ro[i] + r);
          t = 0;
        }
        tok.ptr<int>()[ro[i] + r] = t;
        posb.ptr<int>()[ro[i] + r] = s.pos + r;
      }
      s.hist.insert(s.hist.end(), items[i].toks.begin(), items[i].toks.end());
    }
    const bool img_step = !img_row.empty();
    std::vector<int> sel_h;   // img_step: the current row set's flags (host copy of the imgsel slice in use)
    BufRef sel_b;             // that slice
    int sel_slot = 0;
    if (img_step) {
      const int ni = (int)img_row.size();
      if ((size_t)ni > imgemb_rows) {  // between steps: nothing in flight reads it
        if (imgemb.buf) g.release(imgemb.buf);
        imgemb_rows = std::max<size_t>(ni, std::min<size_t>(max_rows, (size_t)ni * 2));
        imgemb = g.alloc(imgemb_rows * H * 2);
      }
      sel_h.assign(R, 0);
      for (int i = 0, j = 0; i < n; i++) {
        int k = 0;  // the item's image rows so far: its embeds row
        for (int r = 0; r < (int)items[i].toks.size(); r++)
          if (items[i].toks[r] >= V) {
            memcpy(imgemb.ptr<char>() + (size_t)j * H * 2, items[i].emb + (size_t)k * H, (size_t)H * 2);
            sel_h[ro[i] + r] = 1;
            j++; k++;
          }
      }
      memcpy(imgrows.ptr<int>(), img_row.data(), (size_t)ni * 4);
      sel_b = imgsel;
      memcpy(sel_b.ptr<int>(), sel_h.data(), (size_t)R * 4);
    }
    // mm: a compaction (cone / CED) moved the rows: the flags of the new row set into the next imgsel slice
    auto sel_set = [&](std::vector<int> nh) {
      sel_h = std::move(nh);
      sel_slot++;
      if (sel_slot > 2) { fprintf(stderr, "deepseek_v41: more than two row compactions in a step\n"); abort(); }
      sel_b = imgsel.at((size_t)sel_slot * max_rows * 4);
      memcpy(sel_b.ptr<int>(), sel_h.data(), sel_h.size() * 4);
    };
    const double te0 = CFAbsoluteTimeGetCurrent();
    if (pf_group) dispatch_group_wait(pf_group, DISPATCH_TIME_FOREVER);  // a prefetch for this step has finished
    // host reads first: rows depend only on tokens. DS_ENGRAM_ASYNC (decode and verify steps, no prefetch involved):
    // the reads run in the background and each Engram layer waits for its own rows just before it is encoded, so they
    // overlap the encode and the earlier layers' GPU work (DS_COMMIT_EVERY commits them as it goes).
    eg_async_step = engram_async && pf.empty() && pf_next.empty();
    for (Layer& y : L) if (y.engram) {
      if (eg_async_step) {
        if (!y.eg_grp) y.eg_grp = dispatch_group_create();
        Layer* yp = &y; std::vector<Item>* ip = &items; const std::vector<int>* rp = &ro; const int Rr = R;
        dispatch_group_async(y.eg_grp, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{ engram_rows(*yp, *ip, *rp, Rr); });
      } else engram_rows(y, items, ro, R);
    }
    pf.clear();
    if (!pf_next.empty()) engram_prefetch(std::move(pf_next));  // the next step's prompt chunks, while this one runs
    pf_next.clear();
    const double t_engram = CFAbsoluteTimeGetCurrent() - te0;
    // GPU candidate masks: one row of NB bytes per step row (NB of the candidate source after this step's rows)
    int cstride = 16;
    if (gpu_topk && c.cand_src >= 0 && c.cand_block > 0) {
      const int cs_ = c.kv_src[c.cand_src], cr_ = std::max(L[c.cand_src].ratio, 1);
      for (int i = 0; i < n; i++) {
        const int Gc = items[i].s->G[cs_] + (ro[i + 1] - ro[i]) / cr_ + 1;
        cstride = std::max(cstride, ((Gc + c.cand_block - 1) / c.cand_block + 15) & ~15);
      }
      // The mask is written at the candidate source (the cone's layer, after the cone) and read by later layers, so
      // its rows are the step's rows AFTER the cone: sized for exactly those (it was rows in + one cone, which holds
      // only while at most one stale prompt-end chunk is in a step).
      const size_t cm_rows = std::max(R, R_after);
      if (cm_rows * cstride > candmask_cap) {  // between steps: nothing in flight
        if (candmask.buf) g.release(candmask.buf);
        candmask_cap = cm_rows * cstride * 3 / 2;
        candmask = g.alloc(candmask_cap);
      }
    }
    // One command buffer for the whole step; it is flushed (committed, waited, restarted) only where the host needs
    // GPU results (index-source layers: the top-k) or before the scratch arena grows, and at the end.
    id<MTLCommandBuffer> cb = [g.queue commandBuffer];
    static const bool conc = knob::on(KN::DS_CONC);  // DS_CONC=0: serial encoder
    Enc e(g, cb, conc);
    int nflush = 0;
    auto flush = [&] {
      if (Enc::prof) return;  // PROF_KERNELS: every dispatch already ran on its own
      e.end(); commit(cb); cb = [g.queue commandBuffer]; e.restart(cb); nflush++;
    };
    {
      struct { int H; } a{H};
      e.k("ds_embed4").buf(0, tok).buf(1, embed).buf(2, st).args(3, a);
      e.threads(MTLSizeMake(H, R, 1), MTLSizeMake(256, 1, 1));
      if (img_step) {  // mm: image rows take their embeds row in all 4 streams
        e.k("ds_embed_rows").buf(0, imgrows).buf(1, imgemb).buf(2, st).args(3, a);
        e.threads(MTLSizeMake(H, img_row.size(), 1), MTLSizeMake(256, 1, 1));
      }
    }
    // CED (DS_CED=N, opt-in; oMLX's "CED prefill"): items with >= N rows run the decoder half (layers mid .. end, which
    // read only the midpoint layer's compressed KV) on their last `window` rows. The midpoint layer still compresses
    // every row; those decoder layers' window starts empty at the kept rows. Not exact: the kept rows' window misses
    // the dropped rows (the last row's window is complete, the rows before it see fewer decoder-layer rows).
    std::vector<char> ced(n, 0);
    bool ced_any = false;
    if (ced_min > 0 && ced_mid > 0)
      for (int i = 0; i < n; i++)
        if (ro[i + 1] - ro[i] >= std::max(ced_min, c.window + 1)) ced[i] = 1, ced_any = true;
    // DS_REPLAY: which items replay (decided on the state before this step: the cone below updates dec_stale / pos)
    std::vector<char> rpl(n, 0);
    if (replay_rows > 0 && cone_mid > 0)
      for (int i = 0; i < n; i++)
        if (items[i].prompt_end && (ro[i + 1] - ro[i] >= cone_rows || items[i].s->dec_stale)) rpl[i] = 1;
    bool first = true;
    static const bool prof = knob::present(KN::DS_PROF);
    double tA = 0, tB = 0, tS = 0, tC = 0;
    auto now = [] { return CFAbsoluteTimeGetCurrent(); };
    const double tstep = now();
    inflight.clear();
    std::vector<std::vector<int>> selv(n);
    std::vector<BufRef> selb(n);
    std::vector<int> selsrc(n, -1);
    std::vector<std::vector<char>> cand(n);
    std::vector<int> cand_nb(n, 0);
    cm_base.assign(n, 0);
    sel_base.assign(n, 0);
    // DS_CONE_SHRINK: the last layer that may drop rows (the DSpark taps read one row set from their first layer on)
    int shr_stop = -1;
    if (cone_shrink && cone_step && !img_step && gpu_topk && !topk_check && ced_min <= 0) {
      shr_stop = c.layers - 1;
      if (taps_on)
        for (int k = 0; k < 3; k++) if (tap_l[k] > cone_mid) shr_stop = std::min(shr_stop, tap_l[k]);
    }
    for (int l = 0; l < c.layers; l++) {
      @autoreleasepool {
        Layer& y = L[l];
        const int ratio = y.ratio;
        // DS_CONE_SHRINK: before decoder layer l, keep each item's last window + (layers - 1 - l) x (window - 1) rows.
        // Those are the rows whose inputs are exact at l (the cone loses window - 1 exact rows a layer); the dropped
        // rows' outputs reach no kept row's window, the last row, the rings' last window rows or the taps.
        if (l > cone_mid && l <= shr_stop) {
          const int keep_l = c.window + (c.layers - 1 - l) * (c.window - 1);
          std::vector<int> ro2(n + 1, 0), d(n, 0), keep;
          bool any = false;
          for (int i = 0; i < n; i++) {
            const int T = ro[i + 1] - ro[i];
            d[i] = T > keep_l ? T - keep_l : 0;
            any = any || d[i] > 0;
            ro2[i + 1] = ro2[i] + T - d[i];
            for (int r = d[i]; r < T; r++) keep.push_back(ro[i] + r);
          }
          if (any) {
            const int R2 = ro2[n];
            const BufRef rs = shrsel.at((size_t)l * max_rows * 4);
            memcpy(rs.ptr<int>(), keep.data(), keep.size() * 4);
            struct { int words, rows; } ga{4 * H / 2, R2}, gm{24, R2}, gp{1, R2};
            e.phases_begin();
            e.k("ds_rows_gather").buf(0, st).buf(1, st2).buf(2, rs).args(3, ga);
            e.threads(MTLSizeMake(ga.words, R2, 1), MTLSizeMake(256, 1, 1));
            e.k("ds_rows_gather").buf(0, mixF).buf(1, mixF2).buf(2, rs).args(3, gm);
            e.threads(MTLSizeMake(gm.words, R2, 1), MTLSizeMake(256, 1, 1));
            e.k("ds_rows_gather").buf(0, posb).buf(1, posb2).buf(2, rs).args(3, gp);
            e.threads(MTLSizeMake(gp.words, R2, 1), MTLSizeMake(256, 1, 1));
            e.phases_end();
            std::swap(st, st2); std::swap(mixF, mixF2); std::swap(posb, posb2);
            for (int i = 0; i < n; i++)
              if (d[i]) {
                items[i].s->pos += d[i];
                cm_base[i] += d[i];
                sel_base[i] += d[i];
                if (selb[i].buf) selb[i] = selb[i].at((size_t)d[i] * KSEL * 4);
              }
            ro = ro2; R = R2;
          }
        }
        {  // this layer's scratch: window copies, pending rows, scores (+ GEMM tiles), selections
          size_t need = 4096 + 2 * ((size_t)R * (4 * H / 512 + 1) * 25 * 4 + 256);  // + hc_mix partials (attention, FFN)
          {  // + the A8 MoE scratch
            const size_t RK_ = (size_t)R * c.topk, I_ = c.moe_inter, E_ = 384;
            need += R * (size_t)H + R * 4 + RK_ * 4 + RK_ * I_ + (I_ / 64) * RK_ * 4 + ((RK_ + 31) / 32 + E_) * 16 * 2 + 16 + 8 * 256;
          }
          for (int i = 0; i < n; i++) {
            // the cone adds the tail rows cone_plan gives a stale prompt-end chunk (it was counted as cone_rows for every
            // item: with packed chunks the arena reserve reached 11.8 GiB and ran a 256 GB Mac out of memory, ds-256)
            int T = ro[i + 1] - ro[i];
            if (l == cone_mid) { int kc_ = 0, nt_ = 0; cone_plan(items[i], T, kc_, nt_); T += nt_; }
            need += ((size_t)(std::min(items[i].s->pos, c.window - 1) + T) * D * 2 + 256) + 2 * ((size_t)(T + 1) * D * 2 + 256);
            if (lmqa && T <= lmqa_rows) need += lmqa->plan(T, c.window + KSEL).scratch_bytes + 256;
            if (ratio > 0) {
              const int ks = c.kv_src[l];
              const size_t Gs = (size_t)items[i].s->G[ks] + T + 1;
              need += (size_t)T * Gs * 6 + 1024;
            }
          }
          if (need > arena_cap) flush();  // never re-home the arena under work in flight
          arena_reserve(need);
        }
        double t1 = now();
        bool compressed_early = false;
        if (y.engram) {
          if (eg_async_step) dispatch_group_wait(y.eg_grp, DISPATCH_TIME_FOREVER);
          engram_apply(e, y, R, img_step ? (int)img_row.size() : 0);
        }
        if (taps_on)
          for (int k = 0; k < 3; k++)
            if (l == tap_l[k]) {
              struct { int H, slot; } ta{H, k};
              e.k("ds_tap").buf(0, st).buf(1, taps).args(2, ta);
              e.threads(MTLSizeMake(H, R, 1), MTLSizeMake(256, 1, 1));
            }
        std::vector<BufRef> sc(n);
        {
          struct { int H, iters; float eps, hc_eps; } ma{H, c.hc_iters, c.eps, c.hc_eps};
          if (mhc_fused) mhc(e, y.hcA, mixA, mixF, y.anw, xn, R, first);
          else {
            hc_mix(e, y.hcA, mixA, R);
            struct { int H, first; } ca{H, first ? 1 : 0};
            e.k("ds_hc_collapse").buf(0, st).buf(1, mixF).buf(2, x).args(3, ca);
            e.threads(MTLSizeMake(H, R, 1), MTLSizeMake(256, 1, 1));
            norm(e, x, y.anw, xn, R, H);
          }
          if (cone_step && l == cone_mid) {  // exact cone (DS_CONE): compress every row, keep each item's cone
            ds_run_lin(g, e, xn, y.cwkv, ckv, R);  // the midpoint is ratio 1 (no gate)
            e.phases_begin();
            compress_rows(e, y, l, items, ro, n);
            e.phases_end();
            compressed_early = true;
            // ring <-> rows of `w` 16-bit words each (at most two copies: the ring wraps once)
            auto ringcp = [&](const BufRef& rows, const BufRef& ring, int p0, int nr, int w, bool to_ring) {
              for (int k = 0; k < nr;) {
                const int r = (p0 + k) % cone_ring, m_ = std::min(nr - k, cone_ring - r);
                const BufRef a = rows.at((size_t)k * w * 2), b = ring.at((size_t)r * w * 2);
                copy16(e, to_ring ? a : b, to_ring ? b : a, (size_t)m_ * w);
                k += m_;
              }
            };
            std::vector<int> ro2(n + 1, 0), nt(n, 0), kc(n, 0), keep;
            for (int i = 0; i < n; i++) {
              const int T = ro[i + 1] - ro[i];
              cone_plan(items[i], T, kc[i], nt[i]);
              ro2[i + 1] = ro2[i] + nt[i] + kc[i];
              for (int r = T - kc[i]; r < T; r++) keep.push_back(ro[i] + r);
            }
            e.phases_begin();
            for (int i = 0; i < n; i++) {  // tail rows into the new row set (they were saved by earlier chunks)
              DsSeq& s = *items[i].s;
              if (!nt[i]) continue;
              ringcp(st2.at((size_t)ro2[i] * 4 * H * 2), s.tail_st, s.pos - nt[i], nt[i], 4 * H, false);
              ringcp(mixF2.at((size_t)ro2[i] * 24 * 4), s.tail_mix, s.pos - nt[i], nt[i], 48, false);
            }
            memcpy(rowsel.ptr<int>(), keep.data(), keep.size() * 4);
            for (int i = 0, k0 = 0; i < n; i++) {  // the chunk's kept rows
              struct { int words, rows; } ga{4 * H / 2, kc[i]}, gm{24, kc[i]};
              e.k("ds_rows_gather").buf(0, st).buf(1, st2.at((size_t)(ro2[i] + nt[i]) * 4 * H * 2)).buf(2, rowsel.at((size_t)k0 * 4)).args(3, ga);
              e.threads(MTLSizeMake(ga.words, kc[i], 1), MTLSizeMake(256, 1, 1));
              e.k("ds_rows_gather").buf(0, mixF).buf(1, mixF2.at((size_t)(ro2[i] + nt[i]) * 24 * 4)).buf(2, rowsel.at((size_t)k0 * 4)).args(3, gm);
              e.threads(MTLSizeMake(gm.words, kc[i], 1), MTLSizeMake(256, 1, 1));
              k0 += kc[i];
            }
            for (int i = 0; i < n; i++) {  // save this chunk's midpoint input rows for later chunks' cones
              DsSeq& s = *items[i].s;
              const int T = ro[i + 1] - ro[i], p0 = s.pos, k = std::min(T, cone_ring);
              ringcp(st.at((size_t)(ro[i] + T - k) * 4 * H * 2), s.tail_st, p0 + T - k, k, 4 * H, true);
              ringcp(mixF.at((size_t)(ro[i] + T - k) * 24 * 4), s.tail_mix, p0 + T - k, k, 48, true);
              s.tail_n = std::min(cone_ring, (s.tail_end == p0 ? s.tail_n : 0) + T);
              s.tail_end = p0 + T;
              s.dec_stale = !items[i].prompt_end;
            }
            e.phases_end();
            for (int i = 0; i < n; i++) {
              DsSeq& s = *items[i].s;
              const int T = ro[i + 1] - ro[i], first_p = s.pos + T - kc[i] - nt[i];
              for (int r = 0; r < nt[i] + kc[i]; r++) posb2.ptr<int>()[ro2[i] + r] = first_p + r;
              s.pos = first_p;  // the kept rows' first position (the step end adds their count)
            }
            if (img_step) {  // mm: the kept rows' image flags, by position (tail rows included)
              std::vector<int> nh(ro2[n], 0);
              for (int i = 0; i < n; i++)
                for (int r = 0; r < ro2[i + 1] - ro2[i]; r++) nh[ro2[i] + r] = items[i].s->hist[items[i].s->pos + r] >= V;
              sel_set(std::move(nh));
            }
            std::swap(st, st2); std::swap(mixF, mixF2); std::swap(posb, posb2);
            ro = ro2; R = ro2[n];
            // the midpoint's boundary again, on the kept rows
            if (mhc_fused) mhc(e, y.hcA, mixA, mixF, y.anw, xn, R, false);
            else {
              hc_mix(e, y.hcA, mixA, R);
              struct { int H, first; } ca{H, 0};
              e.k("ds_hc_collapse").buf(0, st).buf(1, mixF).buf(2, x).args(3, ca);
              e.threads(MTLSizeMake(H, R, 1), MTLSizeMake(256, 1, 1));
              norm(e, x, y.anw, xn, R, H);
            }
          }
          if (ced_any && l == ced_mid) {  // CED: compress every row now, then keep each CED item's last window rows
            ds_run_lin(g, e, xn, y.cwkv, ckv, R);  // the midpoint is ratio 1 (no gate)
            e.phases_begin();
            compress_rows(e, y, l, items, ro, n);
            e.phases_end();
            compressed_early = true;
            std::vector<int> keep;
            std::vector<int> ro2(n + 1, 0);
            for (int i = 0; i < n; i++) {
              const int T = ro[i + 1] - ro[i], Tk = ced[i] ? c.window : T;
              for (int r = T - Tk; r < T; r++) keep.push_back(ro[i] + r);
              ro2[i + 1] = ro2[i] + Tk;
              if (ced[i]) items[i].s->pos += T - Tk;  // the kept rows' first position (the step end adds Tk)
            }
            memcpy(rowsel.ptr<int>(), keep.data(), keep.size() * 4);
            const int R2 = (int)keep.size();
            auto gather = [&](BufRef& a, BufRef& b, int words) {
              struct { int words, rows; } ga{words, R2};
              e.k("ds_rows_gather").buf(0, a).buf(1, b).buf(2, rowsel).args(3, ga);
              e.threads(MTLSizeMake(words, R2, 1), MTLSizeMake(256, 1, 1));
              std::swap(a, b);
            };
            gather(st, st2, 4 * H / 2); gather(mixA, mixA2, 24); gather(xn, xn2, H / 2); gather(posb, posb2, 1);
            if (img_step) {  // mm: the kept rows' image flags
              std::vector<int> nh(R2);
              for (int k = 0; k < R2; k++) nh[k] = sel_h[keep[k]];
              sel_set(std::move(nh));
            }
            ro = ro2; R = R2;
          }
          const BufRef& xl = qat ? xq : xn;  // QAT: FP8 input of the FP8 linears
          // DS_DEC_PHASES: decode-sized steps on row kernels (no scratch, one dispatch a linear) run the projections as
          // 4 dependency levels with explicit barriers; the same kernels on the same inputs, so the same bits.
          const bool phd = dec_phases && e.conc && !qat && ds_rows_ok(y.wqa, R) && ds_rows_ok(y.wkv, R) && ds_rows_ok(y.wqb, R) &&
                           (!(y.src && !compressed_early) || (ds_rows_ok(y.cwkv, R) && (ratio <= 1 || ds_rows_ok(y.cwg, R)))) &&
                           (!y.isrc || (ds_rows_ok(y.iwqb, R) && ds_rows_ok(y.iwp, R)));
          if (phd) {
            e.phases_begin();
            ds_run_lin(g, e, xn, y.wqa, qa, R);
            ds_run_lin(g, e, xn, y.wkv, kv, R);
            if (y.src && !compressed_early) {
              ds_run_lin(g, e, xn, y.cwkv, ckv, R);
              if (ratio > 1) ds_run_lin(g, e, xn, y.cwg, cgt, R);
            }
            if (y.isrc) ds_run_lin(g, e, xn, y.iwp, wpb, R);
            e.bar();
            norm(e, qa, y.qnw, qn, R, c.q_lora);
            norm(e, kv, y.kvnw, kv, R, D);
            if (y.isrc) {
              struct { int n; float scale; } wa{R * IH, 1.f / std::sqrt((float)DI * IH)};
              e.k("ds_bf16_to_f32_scaled").buf(0, wpb).buf(1, wpf).args(2, wa);
              e.threads(MTLSizeMake(R * IH, 1, 1), MTLSizeMake(256, 1, 1));
            }
            e.bar();
            ds_run_lin(g, e, qn, y.wqb, q, R);
            rope_p(e, kv, y.freqs, R, 1, D, 0);
            if (y.isrc) ds_run_lin(g, e, qn, y.iwqb, iq, R);
            e.bar();
            rope_p(e, q, y.freqs, R, NH, D, 0);
            if (y.isrc) rope_p(e, iq, y.freqs, R, IH, DI, 0);
            e.phases_end();
          } else {
          if (qat) fq8(e, xn, xq, (size_t)R * H);
          ds_run_lin(g, e, xl, y.wqa, qa, R);
          norm(e, qa, y.qnw, qn, R, c.q_lora);
          if (qat) fq8(e, qn, qn, (size_t)R * c.q_lora);  // feeds wq_b and the indexer's wq_b only
          ds_run_lin(g, e, qn, y.wqb, q, R);
          rope_p(e, q, y.freqs, R, NH, D, 0);
          ds_run_lin(g, e, xl, y.wkv, kv, R);
          norm(e, kv, y.kvnw, kv, R, D);
          rope_p(e, kv, y.freqs, R, 1, D, 0);
          if (qat) fq8(e, kv, kv, (size_t)R * D);  // the window key, rope tail included
          if (y.src && !compressed_early) {
            ds_run_lin(g, e, xn, y.cwkv, ckv, R);
            if (ratio > 1) ds_run_lin(g, e, xn, y.cwg, cgt, R);
          }
          if (y.isrc) {
            ds_run_lin(g, e, qn, y.iwqb, iq, R);
            rope_p(e, iq, y.freqs, R, IH, DI, 0);
            if (qat) fq4(e, iq, (size_t)R * IH * DI, 0);
            ds_run_lin(g, e, xn, y.iwp, wpb, R);
            struct { int n; float scale; } wa{R * IH, 1.f / std::sqrt((float)DI * IH)};
            e.k("ds_bf16_to_f32_scaled").buf(0, wpb).buf(1, wpf).args(2, wa);
            e.threads(MTLSizeMake(R * IH, 1, 1), MTLSizeMake(256, 1, 1));
          }
          }  // !phd
        }
        double t2 = now();
        tA += t2 - t1;
        // per sequence: compression (KV sources) and index scores (index sources). Phase-major (conc): each phase
        // runs for every sequence, then one barrier, so many sequences' small kernels overlap.
        {
          e.phases_begin();
          const bool do_compress = !compressed_early;
          if (y.src && do_compress) compress_rows(e, y, l, items, ro, n);
          if (y.isrc) {  // P7: index scores
            for (int i = 0; i < n; i++) {
              DsSeq& s = *items[i].s;
              const int T = ro[i + 1] - ro[i];
              const int Gs = s.G[c.kv_src[l]];
              if (Gs <= 0) continue;
              sc[i] = tmp((size_t)T * Gs * 4);
              if (T >= gemm_rows && !knob::present(KN::DS_NAIVE_INDEX)) {
                e.autobar = true;  // a chain of dependent dispatches
                index_scores_gemm(e, iq.at((size_t)ro[i] * IH * DI * 2), s.idxk[c.kv_src[l]], wpf.at((size_t)ro[i] * IH * 4), sc[i], T,
                                  Gs, ratio, s.pos);
                e.autobar = false;
              } else if (index_dec && DI == 128 && IH <= 32) {  // decode rows: ds_index_dec (32 keys a threadgroup)
                struct { int T, G, heads, Di, ratio, pos0; } sa_{T, Gs, IH, DI, ratio, s.pos};
                e.k("ds_index_dec").buf(0, iq.at((size_t)ro[i] * IH * DI * 2)).buf(1, s.idxk[c.kv_src[l]])
                    .buf(2, wpf.at((size_t)ro[i] * IH * 4)).buf(3, sc[i]).args(4, sa_);
                e.groups(MTLSizeMake((Gs + 31) / 32, T, 1), MTLSizeMake(256, 1, 1));
              } else {
                struct { int T, G, heads, Di, ratio, pos0; } sa_{T, Gs, IH, DI, ratio, s.pos};
                e.k("ds_index_score").buf(0, iq.at((size_t)ro[i] * IH * DI * 2)).buf(1, s.idxk[c.kv_src[l]])
                    .buf(2, wpf.at((size_t)ro[i] * IH * 4)).buf(3, sc[i]).args(4, sa_);
                e.threads(MTLSizeMake(Gs, T, 1), MTLSizeMake(64, 1, 1));
              }
            }
          }
          e.phases_end();
        }
        double t3 = now();
        if (y.isrc && gpu_topk) gpu_select(e, l, items, ro, sc, selb, selsrc, cand_nb, cstride);
        if (y.isrc && (!gpu_topk || topk_check)) flush();  // the host needs the scores
        tB += now() - t3;
        t3 = now();
        if (y.isrc && !gpu_topk) for (int i = 0; i < n; i++) select(i, l, items, ro, sc[i], selb, selsrc, cand, cand_nb);
        if (y.isrc && gpu_topk && topk_check) check_select(l, items, ro, sc, cand, cstride);
        double t4 = now();
        tS += t4 - t3;
        // attention per sequence (phase-major as above), then the row-wise rest of the layer
        {
          e.phases_begin();
          std::vector<BufRef> wbs(n);
          std::vector<int> nps(n);
          std::vector<char> inpl(n, 0);  // in place: LatentMqa decode over the ring (rows written before attention)
          for (int i = 0; i < n; i++) {  // P1: window rows = the kept window + this step's rows
            DsSeq& s = *items[i].s;
            const bool cut = (ced[i] && l >= ced_mid) || (rpl[i] && l >= cone_mid);  // CED / DS_REPLAY: window starts here
            const int T = ro[i + 1] - ro[i], np = cut ? 0 : std::min(s.pos, c.window - 1);
            nps[i] = np;
            if (lmqa && T <= lmqa_rows && !cut) {
              inpl[i] = 1;
              ring_write(e, kv.at((size_t)ro[i] * D * 2), s.pos, T, s.win[l]);
              continue;
            }
            wbs[i] = tmp((size_t)(np + T) * D * 2);
            ring_read(e, s.win[l], s.pos - np, np, wbs[i]);
            copy16(e, kv.at((size_t)ro[i] * D * 2), wbs[i].at((size_t)np * D * 2), (size_t)T * D);
          }
          e.bar();
          std::vector<std::pair<ops::LmqaPlan, ops::LmqaIO>> lio;
          for (int i = 0; i < n; i++) {  // P2: attention
            DsSeq& s = *items[i].s;
            const int T = ro[i + 1] - ro[i], np = nps[i];
            const BufRef& wb = wbs[i];
            const bool has_sel = ratio > 0 && selsrc[i] == c.idx_src[l] && s.G[c.kv_src[l]] > 0;
            if (inpl[i]) {
              const ops::LmqaPlan lp = lmqa->plan(T, c.window + (has_sel ? KSEL : 0));
              ops::LmqaIO io;
              io.q = q.at((size_t)ro[i] * NH * D * 2); io.q_rs = NH * D; io.q_hs = D;
              io.cache_a = s.win[l]; io.bt_a = bt_ring; io.bs_a = kDsTab;
              io.cache_b = has_sel ? s.comp[c.kv_src[l]] : s.win[l]; io.bt_b = bt_iota; io.bs_b = kDsTab;
              io.list = has_sel ? selb[i] : zint; io.count = has_sel ? selcnt.at((size_t)sel_base[i] * 4) : zint;
              io.list_stride = KSEL;
              io.row_seq = zint; io.row_pos = posb.at((size_t)ro[i] * 4);
              io.sinks = y.sinks;
              io.out = att.at((size_t)ro[i] * NH * D * 2); io.o_rs = NH * D; io.o_hs = D;
              io.scratch = tmp(lp.scratch_bytes);
              lmqa->encode_split(e, lp, io);  // the combines follow every split after one barrier (below)
              lio.push_back({lp, io});
              continue;
            }
            struct { int heads, D, W, K, pos0, wbase; float scale; } aa{NH, D, c.window, has_sel ? KSEL : 0, s.pos, s.pos - np,
                                                                          1.f / std::sqrt((float)D)};
            const bool hl = !(attn_nax_rows > 0 && T >= attn_nax_rows) && attn_hl_rows > 0 && T >= attn_hl_rows;
            if (((attn_nax_rows > 0 && T >= attn_nax_rows) || hl) && has_sel && NH % 32 == 0 && D == 512) {
              // prefill: oMLX's tensor-unit window + top-k attention (kernels/attn/dsattn_nax.metal), 32 heads per threadgroup
              struct { int offset, W, ratio, NP, NS, L, K, H; float scale; } na{s.pos, c.window, std::max(ratio, 1),
                  s.G[c.kv_src[l]], np + T, T, KSEL, NH, 1.f / std::sqrt((float)D)};
              e.k(hl ? "ds_attn_nax_hl" : attn_nax_plo ? "ds_attn_nax_plo" : "ds_attn_nax").buf(0, q.at((size_t)ro[i] * NH * D * 2)).buf(1, wb)
                  .buf(2, s.comp[c.kv_src[l]]).buf(3, selb[i]).buf(4, y.sinks).buf(5, att.at((size_t)ro[i] * NH * D * 2)).args(6, na);
              e.groups(MTLSizeMake(T, NH / 32, 1), MTLSizeMake(256, 1, 1));
            } else if (attn_mma_rows > 0 && T >= attn_mma_rows && NH == 64 && D == 512) {  // (slower: 3.5x) matrix tiles
              e.k("ds_attn_mma").buf(0, q.at((size_t)ro[i] * NH * D * 2)).buf(1, wb).buf(2, ratio > 0 ? s.comp[c.kv_src[l]] : dummy)
                  .buf(3, y.sinks).buf(4, att.at((size_t)ro[i] * NH * D * 2)).buf(5, has_sel ? selb[i] : dummy).args(6, aa);
              e.groups(MTLSizeMake(1, T, 1), MTLSizeMake(512, 1, 1));
            } else if (attn3) {  // one simdgroup per (head, row), no barriers
              e.k("ds_attn3").buf(0, q.at((size_t)ro[i] * NH * D * 2)).buf(1, wb).buf(2, ratio > 0 ? s.comp[c.kv_src[l]] : dummy)
                  .buf(3, y.sinks).buf(4, att.at((size_t)ro[i] * NH * D * 2)).buf(5, has_sel ? selb[i] : dummy).args(6, aa);
              e.groups(MTLSizeMake((NH + 7) / 8, T, 1), MTLSizeMake(256, 1, 1));
            } else {
              e.k("ds_attn2").buf(0, q.at((size_t)ro[i] * NH * D * 2)).buf(1, wb).buf(2, ratio > 0 ? s.comp[c.kv_src[l]] : dummy)
                  .buf(3, y.sinks).buf(4, att.at((size_t)ro[i] * NH * D * 2)).buf(5, has_sel ? selb[i] : dummy).args(6, aa);
              e.groups(MTLSizeMake(NH, T, 1), MTLSizeMake(256, 1, 1));
            }
          }
          e.bar();
          if (!lio.empty()) {  // P2b: the LatentMqa combines
            for (auto& [lp, io] : lio) lmqa->encode_combine(e, lp, io);
            e.bar();
          }
          for (int i = 0; i < n; i++) {  // P3: this step's rows into the ring (in-place items wrote theirs in P1)
            if (inpl[i]) continue;
            const int T = ro[i + 1] - ro[i], keep = std::min(T, kDsRing);
            ring_write(e, kv.at((size_t)(ro[i] + T - keep) * D * 2), items[i].s->pos + T - keep, keep, items[i].s->win[l]);
          }
          e.phases_end();
          rope_p(e, att, y.freqs, R, NH, D, 1);
          if (qat) fq8(e, att, att, (size_t)R * NH * D);  // o before wo_a (the official code; mlx-vlm omits it)
          const int Kg = NH * D / c.o_groups;
          if (R >= 16 && R > ds_rows_cap() && !knob::present(KN::DS_NO_BF16_GEMM)) {  // wo_a: one GEMM per group (block-diagonal)
            for (int gi = 0; gi < c.o_groups; gi++)
              ds_gemm_bf16(g, e, att.at((size_t)gi * Kg * 2), NH * D, y.woa.at((size_t)gi * c.o_lora * Kg * 2),
                           oa.at((size_t)gi * c.o_lora * 2), c.o_groups * c.o_lora, R, c.o_lora, Kg);
          } else if (R <= ds_rows_cap() && Kg % 64 == 0 && c.o_lora % 8 == 0) {
            // decode: every group in one row-kernel launch (z = group)
            if (y.woa8.buf != nil)  // DS_WOA8: same bits, half the bytes
              ds_rows_run(g, e, 2, y.woa8, y.woa8s, att, NH * D, oa, c.o_groups * c.o_lora, c.o_lora, Kg, R, false, c.o_groups,
                          Kg, (long)c.o_lora * Kg, (long)c.o_lora * Kg / 32, c.o_lora);
            else
            ds_rows_run(g, e, 1, y.woa, y.woa, att, NH * D, oa, c.o_groups * c.o_lora, c.o_lora, Kg, R, false, c.o_groups, Kg,
                        (long)c.o_lora * Kg, 0, c.o_lora);
          } else {  // decode: a GEMV per group
            for (int gi = 0; gi < c.o_groups; gi++) {
              struct { int N, K, lda, ldy; } gv{c.o_lora, Kg, NH * D, c.o_groups * c.o_lora};
              e.k("ds_gemv_bf16").buf(0, att.at((size_t)gi * Kg * 2)).buf(1, y.woa.at((size_t)gi * c.o_lora * Kg * 2))
                  .buf(2, oa.at((size_t)gi * c.o_lora * 2)).args(3, gv);
              e.groups(MTLSizeMake((c.o_lora + 7) / 8, R, 1), MTLSizeMake(256, 1, 1));
            }
          }
          if (qat) fq8(e, oa, oa, (size_t)R * c.o_groups * c.o_lora);
          ds_run_lin(g, e, oa, y.wob, f, R);
          struct { int H; } ea{H};
          e.k("ds_hc_expand").buf(0, st).buf(1, mixA).buf(2, f).args(3, ea);
          e.threads(MTLSizeMake(H, R, 1), MTLSizeMake(256, 1, 1));
          // FFN
          struct { int H, iters; float eps, hc_eps; } ma{H, c.hc_iters, c.eps, c.hc_eps};
          if (mhc_fused) mhc(e, y.hcF, mixF, mixA, y.fnw, xn, R, false);
          else {
            hc_mix(e, y.hcF, mixF, R);
            struct { int H, first; } ca{H, 0};
            e.k("ds_hc_collapse").buf(0, st).buf(1, mixA).buf(2, x).args(3, ca);
            e.threads(MTLSizeMake(H, R, 1), MTLSizeMake(256, 1, 1));
            norm(e, x, y.fnw, xn, R, H);
          }
          const int E_ = y.w1.E, K = c.topk, RK = R * K, I = c.moe_inter;
          struct { int E, H, k; float rs; } ra{E_, H, K, c.routed_scale};
          struct { int I; float lim; } swa{I, c.swiglu_limit};
          // mm: a step with image rows selects with bias_vl on those rows (ds_router_topk_vl: the same code with the
          // bias chosen per row); text-only steps encode exactly what they did before.
          const bool vl = img_step && y.gbvl.buf;
          auto router_vl = [&] {
            e.k("ds_router_topk_vl").buf(0, rlog).buf(1, y.gb).buf(2, ridx).buf(3, rw).args(4, ra).buf(5, y.gbvl).buf(6, sel_b);
            e.groups(MTLSizeMake(R, 1, 1), MTLSizeMake(32, 1, 1));
          };
          // DS_DEC_PHASES: router, shared expert and routed experts as 5 dependency levels (same kernels, same bits)
          // ds-mac (15 Dec): DS_XQMV inside the phases (plan level after the router; xqmv2 gate/up, then xqmv down). The
          // xqmv kernels are MXFP4-only: affine (MLX 2/3/4/8-bit) experts take the phased gather GEMVs, EXL3 experts no phases.
          const bool phx = xqmv_rows > 0 && R >= xqmv_rows && !y.xw1 && y.w1.mx4() && y.w3.mx4() && y.w2.mx4();
          const bool phf = dec_phases && e.conc && !qat && !y.xw1 && R <= gather_rows && (phx ? xqmv_phased : true) && !router_rank &&
                           R <= ds_rows_cap() && H % 64 == 0 && E_ % 8 == 0 &&
                           ds_rows_ok(y.s1, R) && ds_rows_ok(y.s3, R) && ds_rows_ok(y.s2, R) && mhc_fused;
          if (phf) {
            e.phases_begin();
            ds_rows_run(g, e, 1, y.gw, y.gw, xn, H, rlog, E_, E_, H, R, true);
            ds_run_lin(g, e, xn, y.s1, sg, R);
            ds_run_lin(g, e, xn, y.s3, su, R);
            e.bar();
            if (vl) router_vl();
            else {
            e.k("ds_router_topk").buf(0, rlog).buf(1, y.gb).buf(2, ridx).buf(3, rw).args(4, ra);
            e.groups(MTLSizeMake(R, 1, 1), MTLSizeMake(32, 1, 1));
            }
            e.k("ds_swiglu").buf(0, sg).buf(1, su).buf(2, sa).args(3, swa);
            e.threads(MTLSizeMake(I, R, 1), MTLSizeMake(256, 1, 1));
            e.bar();
            // DS_XSKIP (timing only, outputs wrong): 1 drops the routed gate/up and down GEMVs, 2 only down, 3 only gate/up
            static const int xskip = knob::i(KN::DS_XSKIP, 0);
            if (phx) {  // each picked expert's weights once for all its pairs (per-pair bits = the gather GEMVs')
              const int mr = ds_xmr_up(R), mr2 = ds_xmr_dn(R);
              BufRef plan = tmp(ds_xplan_ints(RK) * 4), plan2 = mr2 == mr ? plan : tmp(ds_xplan_ints(RK) * 4);
              ds_xplan_run(e, ridx, plan, RK, mr);
              if (mr2 != mr) ds_xplan_run(e, ridx, plan2, RK, mr2);
              ds_run_lin(g, e, sa, y.s2, so, R);
              e.bar();
              ds_xqmv2_run(e, xn, y.w1, y.w3, plan, g1, u3, RK, K, mr, ds_xqmv_swap_bits() & 1);
              e.bar();
              e.k("ds_swiglu").buf(0, g1).buf(1, u3).buf(2, act).args(3, swa);
              e.threads(MTLSizeMake(I, RK, 1), MTLSizeMake(256, 1, 1));
              e.bar();
              ds_xqmv_run(e, act, y.w2, plan2, dn, RK, 1, mr2, (ds_xqmv_swap_bits() >> 1) & 1);
              e.bar();
              struct { int H, k; } cbx{H, K};
              e.k("ds_comb_expand").buf(0, dn).buf(1, iota).buf(2, rw).buf(3, so).buf(4, st).buf(5, mixF).args(6, cbx);
              e.threads(MTLSizeMake(H, R, 1), MTLSizeMake(256, 1, 1));
              e.phases_end();
            } else {
            if (xskip != 1 && xskip != 3) {
              mx_gather_qmv(g, e, xn, H, y.w1, rowof, ridx, g1, RK, dummy);
              mx_gather_qmv(g, e, xn, H, y.w3, rowof, ridx, u3, RK, dummy);
            }
            ds_run_lin(g, e, sa, y.s2, so, R);
            e.bar();
            e.k("ds_swiglu").buf(0, g1).buf(1, u3).buf(2, act).args(3, swa);
            e.threads(MTLSizeMake(I, RK, 1), MTLSizeMake(256, 1, 1));
            e.bar();
            if (xskip != 1 && xskip != 2) mx_gather_qmv(g, e, act, I, y.w2, iota, ridx, dn, RK, dummy);
            e.bar();
            struct { int H, k; } cba{H, K};
            e.k("ds_comb_expand").buf(0, dn).buf(1, iota).buf(2, rw).buf(3, so).buf(4, st).buf(5, mixF).args(6, cba);
            e.threads(MTLSizeMake(H, R, 1), MTLSizeMake(256, 1, 1));
            e.phases_end();
            }
          } else {
          {  // router logits as a GEMV, then the selection (one simdgroup per row)
            if (R <= ds_rows_cap() && H % 64 == 0 && E_ % 8 == 0)
              ds_rows_run(g, e, 1, y.gw, y.gw, xn, H, rlog, E_, E_, H, R, true);
            else {
              struct { int N, K, lda, ldy; } gv{E_, H, H, E_};
              e.k("ds_gemv_f32").buf(0, xn).buf(1, y.gw).buf(2, rlog).args(3, gv);
              e.groups(MTLSizeMake((E_ + 7) / 8, R, 1), MTLSizeMake(256, 1, 1));
            }
            if (vl) router_vl();
            else if (router_rank && E_ <= 1024 && K <= 16) {  // the same picks, every expert's rank in parallel
              e.k("ds_router_rank").buf(0, rlog).buf(1, y.gb).buf(2, ridx).buf(3, rw).args(4, ra);
              e.groups(MTLSizeMake(R, 1, 1), MTLSizeMake(128, 1, 1));
            } else {
              e.k("ds_router_topk").buf(0, rlog).buf(1, y.gb).buf(2, ridx).buf(3, rw).args(4, ra);
              e.groups(MTLSizeMake(R, 1, 1), MTLSizeMake(32, 1, 1));
            }
          }
          const BufRef* cinv = &inv;
          const bool qx = qat && !(R > gather_rows && a8_rows > 0 && RK >= a8_rows);  // (the A8 opt-in keeps its own rounding)
          const BufRef& xe = qx ? xq : xn;  // QAT: FP8 expert / shared-expert input (the router reads xn)
          if (qx) fq8(e, xn, xq, (size_t)R * H);
          // QAT: the routed activation is weighted, rounded to bf16, then FP8 (map: act row -> its routing slot)
          auto swiglu_routed = [&](const BufRef& map) {
            if (qx) {
              e.k("ds_swiglu_w").buf(0, g1).buf(1, u3).buf(2, act).buf(3, rw).buf(4, map).args(5, swa);
              e.threads(MTLSizeMake(I, RK, 1), MTLSizeMake(256, 1, 1));
              fq8(e, act, act, (size_t)RK * I);
            } else {
              e.k("ds_swiglu").buf(0, g1).buf(1, u3).buf(2, act).args(3, swa);
              e.threads(MTLSizeMake(I, RK, 1), MTLSizeMake(256, 1, 1));
            }
          };
          const bool mx4 = !y.xw1 && y.w1.mx4() && y.w3.mx4() && y.w2.mx4();  // MXFP4-only kernels below (affine experts: generic)
          if (y.xw1) {  // EXL3 pack (models/dsv41/exl3.h): Hadamard in, trellis GEMM, Hadamard out, per tile of rows
            static const int x3_sort_rows = knob::i(KN::DS_X3_SORT_ROWS);
            if (R <= gather_rows && R < x3_sort_rows) {  // decode: one tile per (row, expert) pair, outputs in (row, slot) order
              e.k("x3_pair_tiles").buf(0, ridx).buf(1, x3s.tiles).buf(2, x3s.tcount).args(3, RK);
              e.threads(MTLSizeMake(RK, 1, 1), MTLSizeMake(64, 1, 1));
              x3_run(e, x3s, y.xw1, xe, H, rowof, x3s.xa, g1, I, RK, 1, RK);
              x3_run(e, x3s, y.xw3, xe, H, rowof, x3s.xb, u3, I, RK, 1, RK);
              swiglu_routed(iota);
              x3_run(e, x3s, y.xw2, act, I, iota, x3s.xa, dn, H, RK, 1, RK);
              cinv = &iota;
            } else {  // prefill: rows sorted by expert, tiles of up to 8 rows of one expert
              struct { int R, E; } sa_{RK, E_};
              e.k("moe_sort").buf(0, ridx).buf(1, offs).buf(2, perm).buf(3, inv).args(4, sa_);
              e.groups(MTLSizeMake(1, 1, 1), MTLSizeMake(1024, 1, 1));
              struct { int K, div; } gta{H, K};
              e.k("moe_gather").buf(0, xe).buf(1, perm).buf(2, xs).args(3, gta);
              e.threads(MTLSizeMake(H, RK, 1), MTLSizeMake(256, 1, 1));
              // DS_X3_BM=128 (pf082m, same bits: x3_mm128n runs x3_mm64n's 32-row matmuls): tiles of up to 128 rows on NAX GPUs
              static const int x3_bm = knob::i(KN::DS_X3_BM);
              const int bm = R <= gather_rows ? 8 : x3_bm == 128 && x3s.nax ? 128 : 64, mt = (RK + bm - 1) / bm + std::min(E_, RK);  // x3_mm64: each expert decoded once per 64 rows
              struct { int E, M, BM, max_tiles; } ta{E_, RK, bm, mt};
              e.k("ds_a8_tiles").buf(0, offs).buf(1, x3s.tiles).buf(2, x3s.tcount).args(3, ta);
              e.threads(MTLSizeMake(1, 1, 1), MTLSizeMake(1, 1, 1));
              if (x3s.part2.buf != nil && !qx && y.xw2.K == I && I % 128 == 0) {  // DS_X3_GLU (pf082m, same bits): had_out x 2 + swiglu + had_in in one pass
                x3_run(e, x3s, y.xw1, xs, H, iota, x3s.xa, g1, I, mt, bm, RK, 3);
                x3_run(e, x3s, y.xw3, xs, H, iota, x3s.xb, u3, I, mt, bm, RK, 3, &x3s.part2);
                x3_glu_had(e, x3s, y.xw1, y.xw3, y.xw2, x3s.xa, mt, bm, c.swiglu_limit);
                x3_run(e, x3s, y.xw2, act, I, iota, x3s.xa, dn, H, mt, bm, RK, 6);
              } else {
              x3_run(e, x3s, y.xw1, xs, H, iota, x3s.xa, g1, I, mt, bm, RK);
              x3_run(e, x3s, y.xw3, xs, H, iota, x3s.xb, u3, I, mt, bm, RK);
              swiglu_routed(perm);
              x3_run(e, x3s, y.xw2, act, I, iota, x3s.xa, dn, H, mt, bm, RK);
              }
            }
          } else if (R <= gather_rows && xqmv_rows > 0 && R >= xqmv_rows && mx4) {
            // several rows: each expert's weights once for every pair that picked it (same per-pair bits as below)
            const int mr = ds_xmr_up(R), mr2 = ds_xmr_dn(R);
            BufRef plan = tmp(ds_xplan_ints(RK) * 4), plan2 = mr2 == mr ? plan : tmp(ds_xplan_ints(RK) * 4);
            ds_xplan_run(e, ridx, plan, RK, mr);
            if (mr2 != mr) ds_xplan_run(e, ridx, plan2, RK, mr2);
            ds_xqmv2_run(e, xe, y.w1, y.w3, plan, g1, u3, RK, K, mr, ds_xqmv_swap_bits() & 1);
            swiglu_routed(iota);
            ds_xqmv_run(e, act, y.w2, plan2, dn, RK, 1, mr2, (ds_xqmv_swap_bits() >> 1) & 1);
            cinv = &iota;
          } else if (R <= gather_rows) {  // decode: one GEMV per (row, expert), outputs in (row, slot) order
            mx_gather_qmv(g, e, xe, H, y.w1, rowof, ridx, g1, RK, dummy);
            mx_gather_qmv(g, e, xe, H, y.w3, rowof, ridx, u3, RK, dummy);
            swiglu_routed(iota);
            mx_gather_qmv(g, e, act, I, y.w2, iota, ridx, dn, RK, dummy);
            cinv = &iota;
          } else if (a8_rows > 0 && RK >= a8_rows && H % 64 == 0 && I == 2304 && H == 5120 && mx4) {
            // prefill, A8 (kernels/moe/a8mx.metal, oMLX's INT8-activation sorted gather): int8 token rows once, then the
            // gate/up GEMM with the clamped SwiGLU in its epilogue, int8 hidden rows per 64-group, the down GEMM.
            struct { int R, E; } sa_{RK, E_};
            e.k("moe_sort").buf(0, ridx).buf(1, offs).buf(2, perm).buf(3, inv).args(4, sa_);
            e.groups(MTLSizeMake(1, 1, 1), MTLSizeMake(1024, 1, 1));
            BufRef qx = tmp((size_t)R * H), sx = tmp((size_t)R * 4), rmap = tmp((size_t)RK * 4);
            BufRef qh = tmp((size_t)RK * I), sh = tmp((size_t)(I / 64) * RK * 4);
            const int mt64 = (RK + 63) / 64 + std::min(E_, RK), mt32 = (RK + 31) / 32 + std::min(E_, RK);
            BufRef t64 = tmp((size_t)mt64 * 16), t32 = tmp((size_t)mt32 * 16), tc = tmp(16);
            struct { int R, K, ldx; } st1{R, H, H}, st2{RK, I, I};
            e.k("ds_a8_stage_row").buf(0, xn).buf(1, qx).buf(2, sx).args(3, st1);
            e.groups(MTLSizeMake(R, 1, 1), MTLSizeMake(256, 1, 1));
            struct { int n, div; } rm{RK, K};
            e.k("ds_a8_rmap").buf(0, perm).buf(1, rmap).args(2, rm);
            e.threads(MTLSizeMake(RK, 1, 1), MTLSizeMake(256, 1, 1));
            struct { int E, M, BM, max_tiles; } ta{E_, RK, 64, mt64}, tb{E_, RK, 32, mt32};
            e.k("ds_a8_tiles").buf(0, offs).buf(1, t64).buf(2, tc).args(3, ta);
            e.threads(MTLSizeMake(1, 1, 1), MTLSizeMake(1, 1, 1));
            e.k("ds_a8_tiles").buf(0, offs).buf(1, t32).buf(2, tc.at(4)).args(3, tb);
            e.threads(MTLSizeMake(1, 1, 1), MTLSizeMake(1, 1, 1));
            struct { int N, K, n_tok; float limit; } gu{2 * I, H, R, c.swiglu_limit}, dna{H, I, RK, 0.f};
            e.k("ds_a8_mxfp4_gu").buf(0, qx).buf(1, sx).buf(2, y.w1.w).buf(3, y.w1.s).buf(4, y.w3.w).buf(5, y.w3.s)
                .buf(6, rmap).buf(7, t64).buf(8, tc).buf(9, act).args(10, gu);
            e.groups(MTLSizeMake(2 * I / 64, mt64, 1), MTLSizeMake(32, 2, 2));
            e.k("ds_a8_stage_g64").buf(0, act).buf(1, qh).buf(2, sh).args(3, st2);
            e.groups(MTLSizeMake(I / 64, RK, 1), MTLSizeMake(32, 1, 1));
            e.k("ds_a8_mxfp4_dn").buf(0, qh).buf(1, sh).buf(2, y.w2.w).buf(3, y.w2.s).buf(4, y.w2.w).buf(5, y.w2.s)
                .buf(6, iota).buf(7, t32).buf(8, tc.at(4)).buf(9, dn).args(10, dna);
            e.groups(MTLSizeMake(H / 64, mt32, 1), MTLSizeMake(32, 2, 1));
          } else {  // prefill: rows sorted by expert, MLX's gathered matmul
            struct { int R, E; } sa_{RK, E_};
            e.k("moe_sort").buf(0, ridx).buf(1, offs).buf(2, perm).buf(3, inv).args(4, sa_);
            e.groups(MTLSizeMake(1, 1, 1), MTLSizeMake(1024, 1, 1));
            struct { int K, div; } gta{H, K};
            // MOE_OGQ (ogq-all, default 0 here): MXFP4 experts on oMLX's sorted gathered qmm (omg_gqmm_fp4, src/ops/ogq.h;
            // same dequant and tensor ops as mx_gqmm); 2 = w1 / w3 read the token rows in place (no moe_gather).
            static const int ogl = knob::i(KN::MOE_OGQ);
            auto fp4ok = [&](const MxExperts& W) { return W.mx4() && ogq_shape_ok(g.nax, 4, W.N, W.K, E_); };
            const bool og = ogl > 0 && fp4ok(y.w1) && fp4ok(y.w3) && fp4ok(y.w2);
            const bool og_map = og && ogl >= 2;
            if (og) {
              const OgqPlan pgu = ogq_plan(RK, E_, H), pdn = ogq_plan(RK, E_, I);
              BufRef ot0 = tmp(ogq_list_bytes(RK, E_)), ot1 = tmp(ogq_list_bytes(RK, E_)), oc = tmp(16), orm = tmp((size_t)RK * 4);
              ogq_tiles(e, offs, perm, ot0, oc, orm, RK, E_, pgu.bm, og_map ? K : 0);
              ogq_tiles(e, offs, perm, ot1, oc.at(4), orm, RK, E_, pdn.bm, 0);
              if (!og_map) {
                e.k("moe_gather").buf(0, xe).buf(1, perm).buf(2, xs).args(3, gta);
                e.threads(MTLSizeMake(H, RK, 1), MTLSizeMake(256, 1, 1));
              }
              const BufRef& a = og_map ? xe : xs;
              ogq_gemm(e, pgu, a, y.w1.w, y.w1.s, y.w1.s, ot0, oc, orm, g1, RK, E_, I, H, og_map, true);
              ogq_gemm(e, pgu, a, y.w3.w, y.w3.s, y.w3.s, ot0, oc, orm, u3, RK, E_, I, H, og_map, true);
              swiglu_routed(perm);
              ogq_gemm(e, pdn, act, y.w2.w, y.w2.s, y.w2.s, ot1, oc.at(4), orm, dn, RK, E_, H, I, false, true);
            } else {
            e.k("moe_gather").buf(0, xe).buf(1, perm).buf(2, xs).args(3, gta);
            e.threads(MTLSizeMake(H, RK, 1), MTLSizeMake(256, 1, 1));
            mx_gqmm(g, e, xs, y.w1, offs, g1, RK);
            mx_gqmm(g, e, xs, y.w3, offs, u3, RK);
            swiglu_routed(perm);
            mx_gqmm(g, e, act, y.w2, offs, dn, RK);
            }
          }
          ds_run_lin(g, e, xe, y.s1, sg, R);
          ds_run_lin(g, e, xe, y.s3, su, R);
          e.k("ds_swiglu").buf(0, sg).buf(1, su).buf(2, sa).args(3, swa);
          e.threads(MTLSizeMake(I, R, 1), MTLSizeMake(256, 1, 1));
          if (qx) fq8(e, sa, sa, (size_t)R * I);
          ds_run_lin(g, e, sa, y.s2, so, R);
          const BufRef& cw = qx ? ones : rw;  // QAT: the routing weights are already in the routed rows
          struct { int H, k; } cba{H, K};
          if (mhc_fused) {  // combine + expand in one launch
            e.k("ds_comb_expand").buf(0, dn).buf(1, *cinv).buf(2, cw).buf(3, so).buf(4, st).buf(5, mixF).args(6, cba);
            e.threads(MTLSizeMake(H, R, 1), MTLSizeMake(256, 1, 1));
          } else {
            e.k("ds_moe_combine").buf(0, dn).buf(1, *cinv).buf(2, cw).buf(3, so).buf(4, f).args(5, cba);
            e.threads(MTLSizeMake(H, R, 1), MTLSizeMake(256, 1, 1));
            e.k("ds_hc_expand").buf(0, st).buf(1, mixF).buf(2, f).args(3, ea);
            e.threads(MTLSizeMake(H, R, 1), MTLSizeMake(256, 1, 1));
          }
          }  // !phf
        }
        tC += now() - t4;
        first = false;
      }
      // DS_COMMIT_EVERY (p20-ds): commit layer 0 alone, then every N layers, without waiting, so the GPU starts while
      // the host encodes the rest (one queue: the buffers run in order). 0 = one buffer for the step.
      if (commit_every > 0 && !Enc::prof && l + 1 < c.layers && (l == 0 || (l + 1) % commit_every == 0)) {
        e.end(); [cb commit]; inflight.push_back(cb); cb = [g.queue commandBuffer]; e.restart(cb);
      }
    }
    // final collapse, norm, head on each item's last row
    {
      struct { int H, first; } ca{H, 0};
      e.k("ds_hc_collapse").buf(0, st).buf(1, mixF).buf(2, x).args(3, ca);
      e.threads(MTLSizeMake(H, R, 1), MTLSizeMake(256, 1, 1));
      norm(e, x, fnorm, xn, R, H);
    }
    const double th = now();
    // greedy picks on the GPU: argmax of each row's logits (ds_argmax_part over P chunks, then ds_argmax_fin)
    auto pick = [&](const BufRef& lgr, bool bf, int m, int base) {
      struct { int V, ld, P, chunk; } aa{V, V, 64, (V + 63) / 64};
      e.k(bf ? "ds_argmax_part_bf16" : "ds_argmax_part_f32").buf(0, lgr).buf(1, pkv).buf(2, pki).args(3, aa);
      e.groups(MTLSizeMake(aa.P, m, 1), MTLSizeMake(256, 1, 1));
      e.k("ds_argmax_fin").buf(0, pkv).buf(1, pki).buf(2, pks.at((size_t)base * 4)).args(3, aa);
      e.groups(MTLSizeMake(m, 1, 1), MTLSizeMake(32, 1, 1));
    };
    auto finish = [&] {  // the step's last buffer: commit, wait (earlier ones ran first: one queue), check them all
      if (!Enc::prof) e.end();  // (PROF_KERNELS: every dispatch already ran; its encoder ends once, below)
      commit(cb);
      for (id<MTLCommandBuffer> b : inflight) {
        if (b.error) { fprintf(stderr, "deepseek_v41: GPU error: %s\n", b.error.localizedDescription.UTF8String); exit(1); }
        gpu_busy += b.GPUEndTime - b.GPUStartTime;
      }
      inflight.clear();
      cb = [g.queue commandBuffer]; e.restart(cb);
    };
    bool any_all = false;
    for (auto& it : items) any_all = any_all || it.all_rows;
    if (all_out) {  // testing: every row's logits (one item)
      if (n != 1 || cone_mid > 0 || ds_rows_max <= 0) { fprintf(stderr, "deepseek_v41: all_out needs one item, DS_CONE=0, DS_ROWS\n"); abort(); }
      for (int r0 = 0; r0 < R; r0 += 64) {
        const int m = std::min(64, R - r0);
        ds_rows_run(g, e, 1, head, head, xn.at((size_t)r0 * H * 2), H, lg, V, V, H, m, true);
        finish();
        memcpy(all_out + (size_t)r0 * V, lg.ptr<float>(), (size_t)m * V * 4);
      }
      if (out) memcpy(out, all_out + (size_t)(R - 1) * V, (size_t)V * 4);
      if (picks) { fprintf(stderr, "deepseek_v41: all_out takes no picks\n"); abort(); }
    } else if (any_all) {  // DSpark verify: picks for every row of all_rows items (the last row of the others), row kernels
      int hr = 0;
      for (int i = 0; i < n; i++) {
        const int T = ro[i + 1] - ro[i], nr = items[i].all_rows ? T : 1, r0 = ro[i + 1] - nr;
        if (hr + nr > 64 || !picks) { fprintf(stderr, "deepseek_v41: all_rows needs picks and <= 64 head rows\n"); abort(); }
        ds_rows_run(g, e, 1, head, head, xn.at((size_t)r0 * H * 2), H, lg.at((size_t)hr * V * 4), V, V, H, nr, true);
        hr += nr;
      }
      pick(lg, false, hr, 0);
      if (after_picks) {  // DS_EARLY: the verify's buffer runs while the host encodes the chain behind it
        if (!Enc::prof) { e.end(); [cb commit]; inflight.push_back(cb); cb = [g.queue commandBuffer]; e.restart(cb); }
        after_picks(e);
      }
      finish();
      memcpy(picks, pks.ptr<int>(), (size_t)hr * 4);
      if (out) memcpy(out, lg.ptr<float>(), (size_t)hr * V * 4);  // DS_SPEC_SAMPLE: every head row's logits, in pick order
      picks = nullptr;  // written
    } else if (n >= 8 && ds_rows_max > 0 && H % 64 == 0 && V % 8 == 0) {
      // many sequences: gather their last rows, then the row kernels in 8-row tiles (fp32 logits, the same bits as one
      // row alone: batch invariant). The bf16 GEMM below rounded the logits to bf16 at >= 8 sequences (ds_batch_test).
      for (int base = 0; base < n; base += 64) {
        const int m = std::min(64, n - base);
        for (int k = 0; k < m; k++) copy16(e, xn.at((size_t)(ro[base + k + 1] - 1) * H * 2), x.at((size_t)k * H * 2), H);
        ds_rows_run(g, e, 1, head, head, x, H, lg, V, V, H, m, true);
        if (picks) pick(lg, false, m, base);
        finish();
        if (out) memcpy(out + (size_t)base * V, lg.ptr<float>(), (size_t)m * V * 4);
      }
    } else if (n >= 8 && !knob::present(KN::DS_NO_BF16_GEMM)) {  // many sequences: gather their last rows, one head GEMM (bf16 logits)
      for (int base = 0; base < n; base += 64) {
        const int m = std::min(64, n - base);
        for (int k = 0; k < m; k++) copy16(e, xn.at((size_t)(ro[base + k + 1] - 1) * H * 2), x.at((size_t)k * H * 2), H);
        ds_gemm_bf16(g, e, x, H, head, lgb, V, m, V, H);
        if (picks) pick(lgb, true, m, base);
        finish();
        if (out) {
          const uint16_t* src = lgb.ptr<uint16_t>();
          for (size_t k = 0; k < (size_t)m * V; k++) {
            const uint32_t u = (uint32_t)src[k] << 16;
            memcpy(out + (size_t)base * V + k, &u, 4);
          }
        }
      }
    } else
    for (int base = 0; base < n; base += 64) {  // lg holds 64 rows of logits
      const int m = std::min(64, n - base);
      for (int k = 0; k < m; k++) {
        const int i = base + k;
        if (ds_rows_max > 0 && H % 64 == 0 && V % 8 == 0) {
          ds_rows_run(g, e, 1, head, head, xn.at((size_t)(ro[i + 1] - 1) * H * 2), H, lg.at((size_t)k * V * 4), V, V, H, 1, true);
          continue;
        }
        struct { int N, K, lda, ldy; } gv{V, H, H, V};
        e.k("ds_gemv_f32").buf(0, xn.at((size_t)(ro[i + 1] - 1) * H * 2)).buf(1, head).buf(2, lg.at((size_t)k * V * 4)).args(3, gv);
        e.groups(MTLSizeMake((V + 7) / 8, 1, 1), MTLSizeMake(256, 1, 1));
      }
      if (picks) pick(lg, false, m, base);
      finish();
      if (out) memcpy(out + (size_t)base * V, lg.ptr<float>(), (size_t)m * V * 4);
    }
    if (picks) memcpy(picks, pks.ptr<int>(), (size_t)n * 4);
    e.end();
    if (prof) fprintf(stderr, "step %d rows x %d seqs: %.1f ms (%d flushes; encode %.1f ms, top-k %.1f ms, head+tail %.1f ms; engram reads %.1f ms before; %d rows in)\n", R, n,
                      (now() - tstep) * 1e3, nflush, (tA + tC) * 1e3, tS * 1e3, (now() - th) * 1e3, t_engram * 1e3, R_in);
    rows_out.resize(n);
    for (int i = 0; i < n; i++) { items[i].s->pos += ro[i + 1] - ro[i]; rows_out[i] = ro[i + 1] - ro[i]; }
  }

  int gather_rows = knob::i(KN::DS_GATHER_ROWS);
  bool engram_async = knob::on(KN::DS_ENGRAM_ASYNC), eg_async_step = false;
  int xqmv_rows = knob::i(KN::DS_XQMV);  // MoE: gather GEMVs up to this many rows
  bool xqmv_phased = knob::i(KN::DS_XQMV_PHASED) > 0;  // ds-mac: DS_XQMV inside the phased FFN (else phases off there)
  // DS_LMQA (p20-ds): sequences with at most this many rows in a step attend through ops::LatentMqaDecode (split-K
  // fp32, deterministic, window rows read in place from the ring); 0 = ds_attn3 / the prefill kernels for every row.
  int lmqa_rows = knob::i(KN::DS_LMQA);
  // DS_GPU_TOPK (p20-ds): the indexer's top-k and the candidate blocks on the GPU (kernels/model/dsv41_dec.metal), no
  // mid-step flush; 0 = the host partial_sort. DS_TOPK_CHECK=1: both, compared row by row (flushes; testing only).
  bool gpu_topk = knob::on(KN::DS_GPU_TOPK);
  bool topk_check = knob::on(KN::DS_TOPK_CHECK);
  bool attn3 = !knob::present(KN::DS_ATTN2);
  // DS_ATTN_MMA_ROWS: sequences with at least this many rows in a step use ds_attn_mma (0 = never)
  int attn_mma_rows = knob::i(KN::DS_ATTN_MMA_ROWS);  // simdgroup-matrix tiles: 3.5x slower, off
  // DS_ATTN_NAX: sequences with at least this many rows use the tensor-unit sparse attention (0 = never);
  // DS_ATTN_PLO=1 feeds P V a second (low) fp16 piece of P
  int attn_nax_rows = knob::i(KN::DS_ATTN_NAX);
  bool attn_nax_plo = knob::on(KN::DS_ATTN_PLO);
  // DS_ATTN_HL (p20-ds, P25's exact prefill attention): sequences with at least this many rows use the tensor-unit
  // sparse attention with bf16 x bf16 -> fp32 scores and P split into bf16 hi + lo (ds_attn_nax_hl). On random data at
  // DeepSeek's shape it differs from the fp32 ds_attn3 by bf16 output rounding only (0.1-0.2% of outputs, 1 ulp;
  // fp16 P: 1.5-8%), 5-8x faster (tools/ds_attn_test). An explicit DS_ATTN_NAX takes precedence.
  int attn_hl_rows = knob::i(KN::DS_ATTN_HL);
  // DS_A8 (opt-in, approximate: activations rounded to int8 per row / per 64-group): routed experts through the
  // INT8-activation gather from this many sorted rows (top-k x rows). Default 0: the exact bf16-activation path.
  int a8_rows = knob::i(KN::DS_A8);  // DS_ATTN2=1: the first (barrier per key) attention kernel
  int gemm_rows = knob::i(KN::DS_INDEX_GEMM_ROWS);
  // Index scores of T query rows against Gs keys: one MLX bf16 GEMM per index head into a [T, Gs] bf16 tile, then a
  // ReLU-weighted accumulate into the f32 scores (the last head applies the visibility mask).
  void index_scores_gemm(Enc& e, const BufRef& iqr, const BufRef& keys, const BufRef& wr, const BufRef& out, int T, int Gs,
                         int ratio, int pos0) {
    // DS_INDEX_NAX (rows, 64; 0 off): oMLX's fused tensor-unit scorer, all heads per 32x32 block (exact up to fp32
    // summation order: the head dot products are not rounded to bf16 as the GEMM path's tile is). The GEMM path
    // re-reads and re-writes the f32 [T, Gs] scores once per index head (32x), which grows with the context.
    static const int nax_rows = knob::i(KN::DS_INDEX_NAX);
    if (nax_rows > 0 && T >= nax_rows && DI == 128) {
      struct { int S, P, before, pool_len, ratio, H; } na{T, Gs, pos0, Gs, ratio, IH};
      e.k("ds_index_nax").buf(0, iqr).buf(1, keys).buf(2, wr).buf(3, out).args(4, na);
      e.groups(MTLSizeMake((Gs + 63) / 64, (T + 63) / 64, 1), MTLSizeMake(128, 1, 1));
      return;
    }
    BufRef tile = tmp((size_t)T * Gs * 2);
    const int BM = 64, BN = 128, BK = 256;
    DsGemmParams gp{T, Gs, DI, IH * DI, DI, Gs, (Gs + BN - 1) / BN, (T + BM - 1) / BM, 0, 0, 0, 0, DI / BK, 0};
    auto pso = g.pso_fc("mlx_gemm_bf16_nt_bm64_bn128_bk256", {{10, false}, {100, false}, {110, false}, {200, T % BM == 0},
                                                              {201, Gs % BN == 0}, {202, DI % BK == 0}});
    for (int h = 0; h < IH; h++) {
      e.k(pso).buf(0, iqr.at((size_t)h * DI * 2)).buf(1, keys).buf(3, tile).args(4, gp);
      e.groups(MTLSizeMake(gp.tiles_n, gp.tiles_m, 1), MTLSizeMake(256, 1, 1));
      struct { int T, G, heads, h, ratio, pos0; } aa{T, Gs, IH, h, ratio, pos0};
      e.k("ds_index_accum").buf(0, tile).buf(1, wr).buf(2, out).args(3, aa);
      e.threads(MTLSizeMake(Gs, T, 1), MTLSizeMake(256, 1, 1));
    }
  }

  // Engram rows of every row of the step: hash ids on the host, rows pread from the table into the layer's own row
  // buffers (before the step is encoded: the rows depend only on the tokens).
  // Engram table-row ids of T rows at positions p0.. (24 per row: 3 n-gram orders x 8 heads); tok(p) = token at p >= 0.
  template <class F> void engram_ids(Layer& y, int p0, int T, F tok, int64_t* ids) {
    for (int r = 0; r < T; r++) {
      const int p = p0 + r;
      int64_t tk[4];
      bool blocked = false;
      for (int k = 0; k < 4; k++) {
        blocked = blocked || p < k;
        // mm: an image-span row (id >= V) is a dead source: it blocks this shift and every higher one (pad), as a
        // position before 0 does (mlx_vlm NgramHashState.DEAD)
        const int t = blocked ? 0 : tok(p - k);
        blocked = blocked || t >= V;
        tk[k] = blocked ? pad : tmap[t];
      }
      uint64_t roll = (uint64_t)(tk[0] * y.eg_mult[0]);
      for (int o = 1; o < 4; o++) {
        roll ^= (uint64_t)(tk[o] * y.eg_mult[o]);
        for (int h = 0; h < 8; h++) {
          const int c_ = (o - 1) * 8 + h;
          ids[(size_t)r * 24 + c_] = (int64_t)roll % y.eg_primes[c_] + y.eg_offs[c_];
        }
      }
    }
  }
  // Copy the rows of ids (id < 0: skipped) into dst (packed 4-bit, scales, biases), in parallel.
  // DS_ENGRAM_FP8 (ds-256): layer l's Engram table from the release's FP8 shards in dir (layers.<l>.engram.embed.weight
  // F8_E4M3 [rows, W] and .scale F8_E8M0 [rows, W / 32]), read with our own descriptors (pread, or DS_ENGRAM_MMAP).
  void ds_engram_fp8_open(Layer& y, const std::string& dir, int l, int W) {
    const std::string wn = "layers." + std::to_string(l) + ".engram.embed.weight", sn = "layers." + std::to_string(l) + ".engram.embed.scale";
    std::string fw, fs; uint64_t ow = 0, os_ = 0; int64_t rw = -1, rs = -1;
    DIR* dp = opendir(dir.c_str());
    if (!dp) { fprintf(stderr, "DS_ENGRAM_FP8: cannot open %s\n", dir.c_str()); exit(1); }
    while (dirent* de = readdir(dp)) {
      const std::string n = de->d_name;
      if (n.size() < 12 || n.substr(n.size() - 12) != ".safetensors") continue;
      const std::string path = dir + "/" + n;
      const int fd = open(path.c_str(), O_RDONLY);
      uint64_t hl = 0;
      if (fd < 0 || pread(fd, &hl, 8, 0) != 8 || hl < 2 || hl > (100ull << 20)) { if (fd >= 0) close(fd); continue; }
      std::string h(hl, '\0');
      const bool ok = pread(fd, h.data(), hl, 8) == (ssize_t)hl;
      close(fd);
      if (!ok) continue;
      json::Value hv = json::parse(h);
      for (const std::string* name : {&wn, &sn}) {
        if (!hv.has(*name)) continue;
        const json::Value& v = hv[*name];
        const bool isw = name == &wn;
        if (v["dtype"].s != (isw ? "F8_E4M3" : "F8_E8M0") || v["shape"].a.size() != 2 ||
            v["shape"].a[1].i64() != (isw ? W : W / 32)) {
          fprintf(stderr, "DS_ENGRAM_FP8: %s in %s: expected %s [rows, %d]\n", name->c_str(), path.c_str(), isw ? "F8_E4M3" : "F8_E8M0", isw ? W : W / 32);
          exit(1);
        }
        (isw ? fw : fs) = path; (isw ? ow : os_) = 8 + hl + v["data_offsets"].a[0].u64(); (isw ? rw : rs) = v["shape"].a[0].i64();
      }
    }
    closedir(dp);
    if (fw.empty() || fs.empty() || rw != rs) { fprintf(stderr, "DS_ENGRAM_FP8: layer %d's table (%s, %s) not found in %s\n", l, wn.c_str(), sn.c_str(), dir.c_str()); exit(1); }
    for (size_t i = 0; i < c.engram_layers.size(); i++)
      if (c.engram_layers[i] == l && c.engram_rows[i] != rw) { fprintf(stderr, "DS_ENGRAM_FP8: layer %d has %lld rows, config %lld\n", l, (long long)rw, (long long)c.engram_rows[i]); exit(1); }
    y.egfp8 = true; y.egn = 2;
    y.egoff[0] = ow; y.egoff[1] = os_; y.egrb[0] = (size_t)W; y.egrb[1] = (size_t)W / 32;
    const std::string* paths[2] = {&fw, &fs};
    for (int k = 0; k < 2; k++) {
      if ((y.egfd[k] = open(paths[k]->c_str(), O_RDONLY)) < 0) { perror("DS_ENGRAM_FP8 table"); exit(1); }
      struct stat st_;
      if (knob::on(KN::DS_ENGRAM_MMAP) && fstat(y.egfd[k], &st_) == 0) {
        void* m_ = mmap(nullptr, (size_t)st_.st_size, PROT_READ, MAP_SHARED, y.egfd[k], 0);
        if (m_ != MAP_FAILED) { madvise(m_, (size_t)st_.st_size, MADV_RANDOM); y.egmap[k] = (const char*)m_; }
      }
    }
    if (knob::on(KN::DS_ENGRAM_RESIDENT)) { fprintf(stderr, "DS_ENGRAM_FP8: DS_ENGRAM_RESIDENT is not supported with FP8 tables\n"); exit(1); }
    fprintf(stderr, "deepseek_v41: Engram layer %d: release FP8 table, %lld rows (%s)\n", l, (long long)rw, fw.c_str());
  }
  void engram_read(Layer& y, const int64_t* idp, size_t nid, const BufRef* dst) {
    const int n = y.egn;  // tensors a row: 3 (4-bit: weight, scales, biases) or 2 (FP8: weight, scale)
    const size_t wb = y.egrb[0], sb = y.egrb[1], bb = y.egrb[2];
    char *pw = dst[0].ptr<char>(), *ps = dst[1].ptr<char>(), *pb = dst[2].ptr<char>();
    const size_t ow = y.egoff[0], os_ = y.egoff[1], ob = y.egoff[2];
    if (y.egres[0] || (y.egmap[0] && y.egmap[1] && (n < 3 || y.egmap[2]))) {
      const char *mw = y.egres[0] ? y.egres[0] : y.egmap[0] + ow, *ms = y.egres[1] ? y.egres[1] : y.egmap[1] + os_,
                 *mb = n < 3 ? nullptr : y.egres[2] ? y.egres[2] : y.egmap[2] + ob;
      dispatch_apply((nid + 255) / 256, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t blk) {
        for (size_t k = blk * 256; k < std::min(nid, blk * 256 + 256); k++) {
          if (idp[k] < 0) continue;
          const size_t r = (size_t)idp[k];
          memcpy(pw + k * wb, mw + r * wb, wb); memcpy(ps + k * sb, ms + r * sb, sb);
          if (mb) memcpy(pb + k * bb, mb + r * bb, bb);
        }
      });
      return;
    }
    const int fw = y.egfd[0], fs = y.egfd[1], fb = y.egfd[2];
    __block bool bad = false;
    // rows in parallel. A decode step has 24 ids a layer: one id a block (p20-ds, 22 Nov), so cold rows (fresh text, the
    // pages not cached) are read concurrently instead of 72 serial preads (~8 ms a served token at 16k).
    const size_t bs_ = nid <= 1024 ? 1 : 256;
    dispatch_apply((nid + bs_ - 1) / bs_, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t blk) {
      for (size_t k = blk * bs_; k < std::min(nid, blk * bs_ + bs_); k++) {
        if (idp[k] < 0) continue;
        const size_t r = (size_t)idp[k];
        if (pread(fw, pw + k * wb, wb, ow + r * wb) != (ssize_t)wb || pread(fs, ps + k * sb, sb, os_ + r * sb) != (ssize_t)sb ||
            (n == 3 && pread(fb, pb + k * bb, bb, ob + r * bb) != (ssize_t)bb)) bad = true;
      }
    });
    if (bad) { perror("engram pread"); exit(1); }
  }

  // Engram prefetch (ds_server, prefill): the next step's prompt chunks are known, so their table rows are read into
  // egrB on a background queue while the current step runs. step() copies a prefetched chunk whose (sequence,
  // position, tokens) match one of its items instead of reading it.
  struct EgPrefetch { DsSeq* s; int p0; std::vector<int> toks, ctx; int row0; };
  std::vector<EgPrefetch> pf;
  dispatch_group_t pf_group = nullptr;
  dispatch_queue_t pf_queue = nullptr;
  // The caller (ds_server) sets pf_next before step(); step() consumes the previous prefetch, then starts this one.
  // ctx: the tokens at positions p0 - 3 .. p0 + T - 1 (entries before position 0 unused).
  std::vector<EgPrefetch> pf_next;
  void engram_prefetch(std::vector<EgPrefetch> next) {
    if (!pf_group) { pf_group = dispatch_group_create(); pf_queue = dispatch_queue_create("engram-prefetch", DISPATCH_QUEUE_SERIAL); }
    dispatch_group_wait(pf_group, DISPATCH_TIME_FOREVER);  // egrB is ours again
    int rows = 0;
    for (auto& q : next) { q.row0 = rows; rows += (int)q.toks.size(); }
    if (rows == 0 || rows > max_rows) { pf.clear(); return; }
    pf = std::move(next);
    dispatch_group_async(pf_group, pf_queue, ^{
      for (Layer& y : L) {
        if (!y.engram) continue;
        std::vector<int64_t> ids((size_t)rows * 24);
        for (auto& q : pf) {
          const int p0 = q.p0;
          const int* cx = q.ctx.data();
          engram_ids(y, p0, (int)q.toks.size(), [&](int p) { return cx[p - (p0 - 3)]; }, ids.data() + (size_t)q.row0 * 24);
        }
        engram_read(y, ids.data(), ids.size(), y.egrB);
      }
    });
  }

  void engram_rows(Layer& y, std::vector<Item>& items, const std::vector<int>& ro, int R) {
    const int n = (int)items.size();
    std::vector<int64_t> ids((size_t)R * 24, -1);
    for (int i = 0; i < n; i++) {
      DsSeq& s = *items[i].s;
      const int T = ro[i + 1] - ro[i];
      const EgPrefetch* hit = nullptr;
      for (auto& q : pf) if (q.s == &s && q.p0 == s.pos && q.toks == items[i].toks) { hit = &q; break; }
      if (hit) {  // prefetched: copy the rows
        for (int k = 0; k < y.egn; k++) {
          const size_t rb = y.egrb[k];
          memcpy(y.egr[k].ptr<char>() + (size_t)ro[i] * 24 * rb, y.egrB[k].ptr<char>() + (size_t)hit->row0 * 24 * rb, (size_t)T * 24 * rb);
        }
        pf_hits += T;
        continue;
      }
      engram_ids(y, s.pos, T, [&](int p) { return s.hist[p]; }, ids.data() + (size_t)ro[i] * 24);
    }
    engram_read(y, ids.data(), ids.size(), y.egr);
  }
  // Dequantize the rows, project them, gate and add to the streams (encoded into the step's command buffer).
  // nimg (mm): the step's image rows (imgrows) get a zero Engram value row, so the gate adds nothing to them
  // (mlx_vlm's _engram_apply_gate: gate = 0 off the token mask).
  void engram_apply(Enc& e, Layer& y, int R, int nimg = 0) {
    const int W = c.engram_dim;
    struct { int rows, D; } da{R * 24, W};
    if (y.egfp8) e.k("ds_engram_dequant_fp8").buf(0, y.egr[0]).buf(1, y.egr[1]).buf(3, emb).args(4, da);
    else e.k("ds_engram_dequant").buf(0, y.egr[0]).buf(1, y.egr[1]).buf(2, y.egr[2]).buf(3, emb).args(4, da);
    e.threads(MTLSizeMake(W, R * 24, 1), MTLSizeMake(256, 1, 1));
    if (qat) fq8(e, emb, emb, (size_t)R * 24 * W);  // QAT: FP8 rows into the Engram projection
    ds_run_lin(g, e, emb, y.egwkv, egkv, R);
    if (nimg > 0) {
      struct { int H; } za{H};
      e.k("ds_eg_zero_val").buf(0, imgrows).buf(1, egkv).args(2, za);
      e.threads(MTLSizeMake(H, nimg, 1), MTLSizeMake(256, 1, 1));
    }
    struct { int H; float eps; } ga{H, c.eps};
    e.k("ds_engram_gate").buf(0, st).buf(1, egkv).buf(2, y.egqw).buf(3, y.egkw).args(4, ga);
    e.groups(MTLSizeMake(4, R, 1), MTLSizeMake(256, 1, 1));
  }

  // GPU top-k of every sequence's index scores (and the candidate blocks at the candidate source): no host round trip.
  // cand_nb[i] > 0: the sequence's candidate mask (rows at candmask + ro[i] * cstride) applies at later index layers.
  void gpu_select(Enc& e, int l, std::vector<Item>& items, const std::vector<int>& ro, const std::vector<BufRef>& sc,
                  std::vector<BufRef>& selb, std::vector<int>& selsrc, std::vector<int>& cand_nb, int cstride) {
    const int n = (int)items.size(), ratio = L[l].ratio;
    const bool is_cand = l == c.cand_src;
    e.phases_begin();
    if (is_cand)
      for (int i = 0; i < n; i++) {
        const int T = ro[i + 1] - ro[i], Gs = items[i].s->G[c.kv_src[l]];
        cand_nb[i] = 0;
        if (Gs <= 0) continue;
        const int NB = (Gs + c.cand_block - 1) / c.cand_block;
        if (NB <= c.cand_topk_blocks) continue;  // every block kept: no mask
        DsSelArgs a{Gs, KSEL, ratio, items[i].s->pos, c.cand_block, NB, cstride, c.cand_topk_blocks};
        e.k("ds_cand_blocks").buf(0, sc[i]).buf(1, candmask.at((size_t)ro[i] * cstride)).args(2, a);
        e.groups(MTLSizeMake(T, 1, 1), MTLSizeMake(1024, 1, 1));
        cand_nb[i] = NB;
        cm_base[i] = ro[i];
      }
    e.bar();
    for (int i = 0; i < n; i++) {
      const int T = ro[i + 1] - ro[i], Gs = items[i].s->G[c.kv_src[l]];
      if (Gs <= 0) continue;
      const bool uses = c.cand_src >= 0 && c.cand_src < l && cand_nb[i] > 0;
      DsSelArgs a{Gs, KSEL, ratio, items[i].s->pos, c.cand_block, uses ? cand_nb[i] : 0, cstride, uses ? 1 : 0};
      selb[i] = selpool.at((size_t)ro[i] * KSEL * 4);
      selsrc[i] = l;
      sel_base[i] = ro[i];
      e.k("ds_topk_sel").buf(0, sc[i]).buf(1, uses ? candmask.at((size_t)cm_base[i] * cstride) : dummy).buf(2, selb[i])
          .buf(3, selcnt.at((size_t)ro[i] * 4)).args(4, a);
      e.groups(MTLSizeMake(T, 1, 1), MTLSizeMake(1024, 1, 1));
    }
    e.phases_end();
  }
  struct DsSelArgs { int G, K, ratio, pos0, cb, cnb, cstride, use_cand; };
  // DS_TOPK_CHECK: the host selection of the same scores (after the flush), compared with the GPU's lists (valid keys in
  // order) and, at the candidate source, its masks. chk_cand / chk_nb: the host's candidate state within the step.
  std::vector<std::vector<char>> chk_cand;
  std::vector<int> chk_nb;
  void check_select(int l, std::vector<Item>& items, const std::vector<int>& ro, std::vector<BufRef>& sc,
                    std::vector<std::vector<char>>&, int cstride) {
    const int n = (int)items.size();
    if (l <= c.cand_src || chk_cand.size() != (size_t)n) { chk_cand.assign(n, {}); chk_nb.assign(n, 0); }
    std::vector<BufRef> sb(n);
    std::vector<int> ss(n, -1);
    for (int i = 0; i < n; i++) {
      const int T = ro[i + 1] - ro[i], Gs = items[i].s->G[c.kv_src[l]];
      if (Gs <= 0) continue;
      std::vector<int> hs((size_t)T * KSEL), hc(T);
      select(i, l, items, ro, sc[i], sb, ss, chk_cand, chk_nb, hs.data(), hc.data());
      const int* gs = selpool.ptr<int>() + (size_t)ro[i] * KSEL;
      const int* gc = selcnt.ptr<int>() + ro[i];
      size_t bad = 0;
      for (int t = 0; t < T; t++) {
        std::vector<int> a, b;
        for (int k = 0; k < KSEL; k++) if (hs[(size_t)t * KSEL + k] >= 0) a.push_back(hs[(size_t)t * KSEL + k]);
        for (int k = 0; k < gc[t]; k++) b.push_back(gs[(size_t)t * KSEL + k]);
        bool ok = a == b;
        for (int k = gc[t]; k < KSEL; k++) ok = ok && gs[(size_t)t * KSEL + k] == -1;
        if (l == c.cand_src && chk_nb[i] > c.cand_topk_blocks) {
          const unsigned char* gm = candmask.ptr<unsigned char>() + (size_t)(ro[i] + t) * cstride;
          for (int b_ = 0; b_ < chk_nb[i]; b_++) ok = ok && (gm[b_] != 0) == (chk_cand[i][(size_t)t * chk_nb[i] + b_] != 0);
        }
        bad += !ok;
      }
      chk_rows += T; chk_bad += bad;
      if (bad) fprintf(stderr, "DS_TOPK_CHECK: layer %d seq %d: %zu of %d rows differ (G %d, pos %d)\n", l, i, bad, T, Gs, items[i].s->pos);
    }
  }

  // Host top-k of one sequence's index scores (and the candidate blocks when l is the candidate source).
  // sel_to / cnt_to (DS_TOPK_CHECK): write the lists there instead of the selection pool.
  void select(int i, int l, std::vector<Item>& items, const std::vector<int>& ro, BufRef& sc, std::vector<BufRef>& selb,
              std::vector<int>& selsrc, std::vector<std::vector<char>>& cand, std::vector<int>& cand_nb,
              int* sel_to = nullptr, int* cnt_to = nullptr) {
    DsSeq& s = *items[i].s;
    const int T = ro[i + 1] - ro[i], ratio = L[l].ratio, Gs = s.G[c.kv_src[l]];
    if (Gs <= 0) return;
    const int NB = (Gs + c.cand_block - 1) / c.cand_block;
    const bool is_cand = l == c.cand_src, uses_cand = c.cand_src >= 0 && c.cand_src < l && !cand[i].empty();
    if (is_cand) { cand[i].assign((size_t)T * NB, 1); cand_nb[i] = NB; }
    selb[i] = selpool.at((size_t)ro[i] * KSEL * 4);  // read by later layers too: not in the per-layer arena
    selsrc[i] = l;
    sel_base[i] = ro[i];
    int* sel = sel_to ? sel_to : selb[i].ptr<int>();
    int* cnt = cnt_to ? cnt_to : selcnt.ptr<int>() + ro[i];
    float* S = sc.ptr<float>();
    const int pos = s.pos, KS = KSEL;
    char* candp = is_cand || uses_cand ? cand[i].data() : nullptr;
    const int cnb = cand_nb[i];
    dispatch_apply((size_t)T, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t tt) {  // rows in parallel
      const int t = (int)tt;
      std::vector<int> ord;
      std::vector<float> bs;
      float* row = S + (size_t)t * Gs;
      const int nv = std::min(Gs, (pos + t + 1) / ratio);
      if (is_cand && NB > c.cand_topk_blocks) {
        bs.assign(NB, -INFINITY);
        for (int j = 0; j < nv; j++) bs[j / c.cand_block] = std::max(bs[j / c.cand_block], row[j]);
        const int last = nv > 0 ? (nv - 1) / c.cand_block : -1;
        ord.resize(NB);
        for (int b = 0; b < NB; b++) ord[b] = b;
        std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) {
          const float va = a == last ? INFINITY : bs[a], vb = b == last ? INFINITY : bs[b];
          return va > vb; });
        char* cr = candp + (size_t)t * NB;
        for (int r = 0; r < NB; r++) cr[ord[r]] = r < c.cand_topk_blocks && bs[ord[r]] > -INFINITY;
      }
      if (uses_cand) {
        const char* cr = candp + (size_t)t * cnb;
        for (int j = 0; j < nv && j / c.cand_block < cnb; j++) if (!cr[j / c.cand_block]) row[j] = -INFINITY;
      }
      int* o = sel + (size_t)t * KS;
      cnt[t] = std::min(nv, KS);  // -1 entries inside are masked keys
      if (nv <= KS) {
        for (int k = 0; k < KS; k++) o[k] = k < nv ? k : -1;
        return;
      }
      ord.resize(nv);
      for (int j = 0; j < nv; j++) ord[j] = j;
      std::partial_sort(ord.begin(), ord.begin() + KS, ord.end(), [&](int a, int b) {
        return row[a] > row[b] || (row[a] == row[b] && a < b); });
      std::sort(ord.begin(), ord.begin() + KS);
      for (int k = 0; k < KS; k++) o[k] = row[ord[k]] > -INFINITY ? ord[k] : -1;
    });
  }
};

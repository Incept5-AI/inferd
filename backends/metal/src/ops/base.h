// Op layer basics (refactor/02-ops-kernels.md §2.1-2.3, first cut for Hy4-flash; branch hy4flash, 20 Nov 2026).
// OpCtx (src/ops/ctx.h: device + step capacity + scratch arena + command-buffer runner), QW (a quantized linear or a stack of them, with its format),
// tensor loads and the exact-profile linear route. QW / load_qw / the arena / mm are adapted from glm5flash's
// src/glm5f.h (51e477a..56c5f0f, same authors); the route is the `exact` table: qmv4/8 for M <= 8 (K % 512),
// MLX's NAX qmm otherwise. No int8-activation kernel is routed here (exact by default).
#pragma once
#include <chrono>
#include <cmath>
#include <cstring>
#include <functional>
#include <map>
#include <string>
#include <vector>
#include "../weights.h"
#include "ctx.h"
#include "hy4_args.h"

namespace ops {

// Tensor format descriptor (02 §2.2). Only affine MLX-packed 4/8-bit is loadable today; bf16 / FP8 / GGUF would be
// converted at load (flash-hy4/LOG.md formats rule).
struct TensorFormat {
  int bits = 4, group = 64;
};

// A quantized weight, possibly a stack [E][N][K] (experts); at(e) is matrix e as a QLinear.
struct QW {
  QLinear q;
  TensorFormat f;
  int E = 1;
  size_t wq_stride = 0, s_stride = 0;
  QLinear at(int e) const {
    QLinear r = q;
    r.wq = q.wq.at((size_t)e * wq_stride);
    r.s = q.s.at((size_t)e * s_stride);
    r.b = q.b.at((size_t)e * s_stride);
    return r;
  }
};

inline BufRef load_raw(OpCtx& c, const Checkpoint& ck, const std::string& name) {
  auto& ti = ck.info(name);
  BufRef r = c.alloc(ti.nbytes);
  ck.read_into(ti, r.ptr<char>(), ti.nbytes);
  return r;
}

// Affine MLX-packed weight (U32 + bf16 scales/biases); bits and group from the shapes, checked against the
// checkpoint's quantization config (per-tensor override or global).
inline QW load_qw(OpCtx& c, const Checkpoint& ck, const std::string& p) {
  auto& w = ck.info(p + ".weight");
  if (w.dtype != "U32") ck.reject(p + ".weight", w.dtype + " weights need a load-time conversion (not built yet)");
  auto& sc = ck.info(p + ".scales");
  const int rank = (int)w.shape.size();
  if ((rank != 2 && rank != 3) || sc.shape.size() != (size_t)rank) ck.reject(p + ".weight", "expected rank 2 or 3");
  ck.need_dtype(p + ".scales", "BF16");
  ck.need_dtype(p + ".biases", "BF16");
  QW r;
  r.E = rank == 3 ? (int)w.shape[0] : 1;
  const int N = (int)w.shape[rank - 2], wk = (int)w.shape[rank - 1], G = (int)sc.shape[rank - 1];
  int group = 64, bits = 4;
  if (ck.config.has("quantization")) {
    const json::Value& q = ck.config["quantization"];
    if (q.has("group_size")) group = (int)q["group_size"].n;
    if (q.has("bits")) bits = (int)q["bits"].n;
    if (q.has(p)) {
      if (q[p].has("group_size")) group = (int)q[p]["group_size"].n;
      if (q[p].has("bits")) bits = (int)q[p]["bits"].n;
    }
  }
  const int K = G * group;
  if ((bits != 4 && bits != 8) || (int64_t)wk * 32 != (int64_t)K * bits) ck.reject(p + ".weight", "shape does not match the quantization config");
  if (group != 64) ck.reject(p + ".weight", "group " + std::to_string(group) + ": the linear kernels are group 64 only");
  r.f = {bits, group};
  r.q.wq = load_raw(c, ck, p + ".weight");
  r.q.s = load_raw(c, ck, p + ".scales");
  r.q.b = load_raw(c, ck, p + ".biases");
  r.q.N = N;
  r.q.K = K;
  r.q.bits = bits;
  r.wq_stride = (size_t)N * wk * 4;
  r.s_stride = (size_t)N * G * 2;
  return r;
}

// A small float tensor (BF16 / F16 / F32) as f32 on the host.
inline std::vector<float> read_f32(const Checkpoint& ck, const std::string& name) {
  auto& ti = ck.info(name);
  const size_t n = ti.nbytes / (ti.dtype == "F32" ? 4 : 2);
  std::vector<float> f(n);
  if (ti.dtype == "F32") { ck.read_into(ti, f.data(), n * 4); return f; }
  std::vector<uint16_t> h(n);
  ck.read_into(ti, h.data(), n * 2);
  for (size_t i = 0; i < n; i++) {
    if (ti.dtype == "BF16") { uint32_t u = (uint32_t)h[i] << 16; memcpy(&f[i], &u, 4); }
    else if (ti.dtype == "F16") f[i] = (float)*(const _Float16*)&h[i];
    else ck.reject(name, "expected a float tensor, got " + ti.dtype);
  }
  return f;
}
inline BufRef load_f32(OpCtx& c, const Checkpoint& ck, const std::string& name) {
  auto f = read_f32(ck, name);
  BufRef b = c.alloc(f.size() * 4);
  memcpy(b.ptr<char>(), f.data(), f.size() * 4);
  return b;
}
// A BF16 tensor kept as is (norm weights, Engram vectors); F32 sources are rounded to nearest even.
inline BufRef load_b16(OpCtx& c, const Checkpoint& ck, const std::string& name) {
  auto& ti = ck.info(name);
  if (ti.dtype == "BF16") return load_raw(c, ck, name);
  auto f = read_f32(ck, name);
  BufRef b = c.alloc(f.size() * 2);
  uint16_t* h = b.ptr<uint16_t>();
  for (size_t i = 0; i < f.size(); i++) {
    uint32_t u;
    memcpy(&u, &f[i], 4);
    u += 0x7fff + ((u >> 16) & 1);
    h[i] = (uint16_t)(u >> 16);
  }
  return b;
}
inline float bf16_to_f(uint16_t h) { uint32_t u = (uint32_t)h << 16; float f; memcpy(&f, &u, 4); return f; }
inline uint16_t f_to_bf16(float f) { uint32_t u; memcpy(&u, &f, 4); u += 0x7fff + ((u >> 16) & 1); return (uint16_t)(u >> 16); }

// The linear op, exact profile (02 §2.3): C[M][N] (bf16) = A[M][K] (bf16) W^T; lda = A's row length (0 = K).
// M <= 8 with contiguous rows and K % 512: inferd's qmv4/8 (one read of W for up to 2 rows a tile); else MLX's NAX qmm.
// qmvm (kernels/linear/qmv_multi.metal, HY_QMVM=1): decode rows (M <= 8) on the qdot.h row kernel, up to three
// sibling matrices (same input, same K and bits) in one launch. Exact class; a row's bits do not depend on the shape
// (RPS x NSG), the batch or its siblings. Shape from HY_QMVM_SHAPE "RPS,NSG" (default 2,4); bench tools may change it.
// max: the largest row count routed here (HY_QMVM_MAX; Hy4 default 64); rows are taken MPS (Hy4: 2) at a time, and from ysplit
// rows on, each group of mps (4; 2, 8 or 16: HY_QMVM_MPS) rows is its own threadgroup row (grid y; weights re-read per group, mostly from cache): more
// threadgroups in flight for the latency-bound narrow outputs. Neither changes a row's bits.
struct QmvmCfg { bool on = false; int rps = 2, nsg = 4, max = 8, ysplit = 1 << 30, mps = 4, yrps = 0, ynsg = 0, cap = 1 << 30; bool plain = false; };
// plain: set per step by the model with cap (Hy4: prefill-shaped steps): no grid-y split, 4-row passes, shape rps x nsg, i.e.
// the pre-L3d launch for every qmvm call of that step (same bits; the L3d shapes are tuned for decode steps only).
// cap: a per-step limit on max set by the model (Hy4: 8 for steps holding a sequence with more than 8 rows, i.e. prefill pieces).
// yrps / ynsg (HY_QMVM_YSHAPE "rps,nsg"): the shape for split steps (M >= ysplit); 0 = rps / nsg. A row's bits do not
// depend on the shape.
inline QmvmCfg qmvm_cfg;
inline bool qmvm_k(int K) { return K == 3072 || K == 1024 || K == 1536 || K == 8192 || K == 16384 || K == 13824; }
inline bool qmvm_ok(const QLinear& W, int M) {
  const int rps = !qmvm_cfg.plain && M >= qmvm_cfg.ysplit && qmvm_cfg.yrps > 0 ? qmvm_cfg.yrps : qmvm_cfg.rps;
  return qmvm_cfg.on && M >= 1 && M <= std::min(qmvm_cfg.max, qmvm_cfg.cap) && qmvm_k(W.K) && (W.bits == 4 || W.bits == 8) && !W.flipped && W.ldk == 0 &&
         W.N % rps == 0;
}
struct MmOut { const QLinear* W; BufRef C; };
inline void mm_multi(Enc& e, const BufRef& A, std::initializer_list<MmOut> outs, int M) {
  const MmOut* o = outs.begin();
  const bool pl = qmvm_cfg.plain, ysp = !pl && M >= qmvm_cfg.ysplit && qmvm_cfg.yrps > 0;
  const int cmps = pl ? 4 : qmvm_cfg.mps;
  const int rps = ysp ? qmvm_cfg.yrps : qmvm_cfg.rps, nsg = ysp ? qmvm_cfg.ynsg : qmvm_cfg.nsg;
  const int n = (int)outs.size(), K = o[0].W->K, bits = o[0].W->bits, P = rps * nsg;
  char nm[48];
  const bool s24 = rps == 2 && nsg == 4;  // the 8- and 16-row passes exist for shape 2 x 4 only
  const int mps = M == 1 || (ysp && cmps == 1) ? 1 : s24 && cmps == 16 && M > 8 ? 16
                : s24 && cmps >= 8 && M > 4 ? 8 : cmps == 2 ? 2 : 4;
  snprintf(nm, sizeof nm, "qmvm%d_k%d_r%d_n%d_b%d", bits, K, rps, nsg, mps);
  struct { int R, N0, N1, N2; } a{M, o[0].W->N, n > 1 ? o[1].W->N : 0, n > 2 ? o[2].W->N : 0};
  e.k(nm).buf(0, A);
  int tgs = 0;
  for (int j = 0; j < 3; j++) {
    const MmOut& m = o[j < n ? j : 0];
    e.buf(1 + 4 * j, m.W->wq).buf(2 + 4 * j, m.W->s).buf(3 + 4 * j, m.W->b).buf(4 + 4 * j, m.C);
    if (j < n) tgs += (m.W->N + P - 1) / P;
  }
  e.args(13, a);
  e.groups(S3(tgs, !pl && M >= qmvm_cfg.ysplit ? (M + mps - 1) / mps : 1), S3(32 * nsg));
}
// fp32 outputs at any row count (qmvmf: the qdot.h rows, every row looped; used where the reference keeps a linear's
// output in fp32, Hy4's indexer under HY_IDX_F32). K in {3072, 1024}; shape 2 x 4.
inline void mm_f32(Enc& e, const BufRef& A, const QLinear& W, const BufRef& C, int M) {
  if ((W.K != 3072 && W.K != 1024) || (W.bits != 4 && W.bits != 8) || W.flipped || W.N % 2) {
    fprintf(stderr, "mm_f32: unsupported linear (K %d, bits %d)\n", W.K, W.bits);
    exit(1);
  }
  char nm[48];
  snprintf(nm, sizeof nm, "qmvmf%d_k%d_r2_n4_b%d", W.bits, W.K, M == 1 ? 1 : 4);
  struct { int R, N0, N1, N2; } a{M, W.N, 0, 0};
  e.k(nm).buf(0, A);
  for (int j = 0; j < 3; j++) e.buf(1 + 4 * j, W.wq).buf(2 + 4 * j, W.s).buf(3 + 4 * j, W.b).buf(4 + 4 * j, C);
  e.args(13, a);
  e.groups(S3((W.N + 7) / 8), S3(128));
}
inline void mm(Gpu& g, Enc& e, const BufRef& A, const QLinear& W, const BufRef& C, int M, int lda = 0) {
  char name[48];
  if (lda == 0 && qmvm_ok(W, M)) { mm_multi(e, A, {{&W, C}}, M); return; }
  static const bool use_qmv = !knob::raw(KN::HY_NO_QMV);
  if (use_qmv && lda == 0 && M <= 8 && W.K % 512 == 0 && (W.bits == 4 || W.bits == 8)) {
    const int R = M <= 1 ? 1 : 2;
    snprintf(name, sizeof name, "qmv%d_r%d_m0", W.bits, R);
    struct { int M, N, K, xr; } ga{M, W.N, W.K, 0};
    e.k(name).buf(0, A).buf(1, W.wq).buf(2, W.s).buf(3, W.b).buf(4, C).args(5, ga);
    e.groups(S3((M + R - 1) / R, (W.N + 7) / 8), S3(64));
    return;
  }
  const int bm = M <= 32 ? 32 : 64;
  snprintf(name, sizeof name, "mlx_qmm_b%d_bm%d_al%s", W.bits, bm, W.N % 64 == 0 ? "true" : "false");
  int zero = 0;
  e.k(g.pso_fc(name, {{40, false}})).buf(0, W.wq).buf(1, W.s).buf(2, W.b).buf(3, A).buf(4, C).args(5, W.K).args(6, W.N).args(7, M);
  e.args(8, lda).args(11, zero);
  e.groups(S3((W.N + 63) / 64, (M + bm - 1) / bm), S3(128));
}

// Host inverse frequencies as torch computes them: 1 / base ** (arange(0, dim, 2) / dim) in float32.
inline std::vector<float> rope_inv_freq(double base, int dim) {
  std::vector<float> f(dim / 2);
  for (int i = 0; i < dim / 2; i++) f[i] = 1.0f / powf((float)base, (float)(2 * i) / (float)dim);
  return f;
}

}  // namespace ops

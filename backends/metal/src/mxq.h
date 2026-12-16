// MX-format linears (MXFP8 / MXFP4: E4M3 or E2M1 values in groups of 32 sharing one E8M0 exponent byte), as in
// oMLX's DeepSeek-V4.1 checkpoints: weights U32 [N, K * bits / 32], scales U8 [N, K / 32]. Run with MLX's vendored
// FP-quantized kernels (kernels/mlx_fpq*.metal): fp_qmv_fast / fp_qmv for a few rows, fp_qmm_t_nax above.
#pragma once
#include "backend/metal/gpu.h"
#include "ops/route.h"
#include "weights.h"

struct MxLinear {
  BufRef w, s;
  BufRef w8, s8;  // MXFP8 only, optional: INT8 codes + rescaled E8M0 scales for the A8 prefill GEMM (ds_mxfp8_to_int8)
  int N = 0, K = 0, bits = 8;
  const char* mode() const { return bits == 8 ? "mxfp8" : "mxfp4"; }
};

// prefix.weight (U32) and prefix.scales (U8) of an MX-quantized linear.
inline MxLinear load_mx(Gpu& g, const Checkpoint& ck, const std::string& p, int bits) {
  MxLinear m;
  m.bits = bits;
  const TensorInfo& w = ck.info(p + ".weight");
  const TensorInfo& s = ck.info(p + ".scales");
  if (w.dtype != "U32" || s.dtype != "U8" || w.shape.size() != 2 || s.shape.size() != 2)
    ck.reject(p + ".weight", "expected an MX-quantized linear (U32 weight, U8 scales, 2-D)");
  m.N = (int)w.shape[0];
  m.K = (int)(w.shape[1] * 32 / bits);
  if (s.shape[0] != m.N || s.shape[1] * 32 != m.K) ck.reject(p + ".scales", "scales do not match the weight");
  m.w = g.alloc(w.nbytes);
  m.s = g.alloc(s.nbytes);
  ck.read_into(w, m.w.ptr<char>(), w.nbytes);
  ck.read_into(s, m.s.ptr<char>(), s.nbytes);
  return m;
}

// C [M, N] = A [M, K] x W^T, bf16 rows (row strides K and N). MLX's own routing (route.h kMx): qmv for
// M <= qmv_rows (qmv_fast when N % 8 and qmv_fast's K step, pack factor x 2 x SIMD width, divide), else qmm_t_nax.
inline void mx_gemm(Gpu& g, Enc& e, const BufRef& A, const MxLinear& W, const BufRef& C, int M, int qmv_rows = 8) {
  char name[160];
  const route::Kern k = route::RoutePolicy::pick_mx(route::RoutePolicy::mx_shape(W.N, W.K, W.bits), M, qmv_rows);
  if (k != route::Kern::MxQmmNax) {
    const bool fast = k == route::Kern::MxQmvFast;
    snprintf(name, sizeof name, "%s_%s_bfloat16_t_gs_32_b_%d_batch_0", W.mode(), fast ? "qmv_fast" : "qmv", W.bits);
    e.k(name).buf(0, W.w).buf(1, W.s).buf(3, A).buf(4, C).args(5, W.K).args(6, W.N);
    e.groups(MTLSizeMake(M, (W.N + 7) / 8, 1), MTLSizeMake(32, 2, 1));
    return;
  }
  const int bm = M <= 32 ? 32 : 64;
  snprintf(name, sizeof name, "%s_qmm_t_nax_bfloat16_t_gs_32_b_%d_bm%d_bn64_bk64_wm2_wn2_alN_%s_batch_0", W.mode(), W.bits,
           bm, W.N % 64 == 0 ? "true" : "false");
  e.k(name).buf(0, W.w).buf(1, W.s).buf(3, A).buf(4, C).args(5, W.K).args(6, W.N).args(7, M);
  e.groups(MTLSizeMake((W.N + 63) / 64, (M + bm - 1) / bm, 1), MTLSizeMake(32, 2, 2));
}

// Stacked MX-quantized experts [E, N, K] (oMLX: prefix.weight U32 [E, N, K * bits / 32], prefix.scales U8 [E, N, K / 32]).
// affine (ds-256): MLX affine experts of low-bit MLX checkpoints: weight U32 [E, N, K * bits / 32], bf16 scales and
// biases [E, N, K / gs], bits 2 / 3 / 4 / 8, gs 64 / 128 (kernels/moe/ds_affine*.metal). Every MXFP4-only path checks mx4().
struct MxExperts {
  BufRef w, s, b;
  int E = 0, N = 0, K = 0, bits = 4, gs = 32;
  bool affine = false;
  const char* mode() const { return affine ? "affine" : bits == 8 ? "mxfp8" : "mxfp4"; }
  bool mx4() const { return !affine && bits == 4; }
};

inline MxExperts load_mx_experts(Gpu& g, const Checkpoint& ck, const std::string& p, int bits) {
  MxExperts m;
  m.bits = bits;
  const TensorInfo& w = ck.info(p + ".weight");
  const TensorInfo& s = ck.info(p + ".scales");
  if (w.dtype != "U32" || s.dtype != "U8" || w.shape.size() != 3 || s.shape.size() != 3)
    ck.reject(p + ".weight", "expected MX-quantized experts (U32 weight, U8 scales, 3-D)");
  m.E = (int)w.shape[0];
  m.N = (int)w.shape[1];
  m.K = (int)(w.shape[2] * 32 / bits);
  if (s.shape[0] != m.E || s.shape[1] != m.N || s.shape[2] * 32 != m.K) ck.reject(p + ".scales", "scales do not match");
  m.w = g.alloc(w.nbytes);
  m.s = g.alloc(s.nbytes);
  ck.read_into(w, m.w.ptr<char>(), w.nbytes);
  ck.read_into(s, m.s.ptr<char>(), s.nbytes);
  return m;
}

// Stacked experts of input width K: MX (prefix.weight + U8 scales, `mx_bits`) as before, or MLX affine when the
// checkpoint has prefix.biases (bits and group size from the shapes; K is the model's, so neither is guessed).
inline MxExperts load_ds_experts(Gpu& g, const Checkpoint& ck, const std::string& p, int K, int mx_bits) {
  if (!ck.has(p + ".biases")) return load_mx_experts(g, ck, p, mx_bits);
  MxExperts m;
  const TensorInfo& w = ck.info(p + ".weight");
  const TensorInfo& s = ck.info(p + ".scales");
  const TensorInfo& b = ck.info(p + ".biases");
  if (w.dtype != "U32" || s.dtype != "BF16" || b.dtype != "BF16" || w.shape.size() != 3 || s.shape != b.shape || s.shape.size() != 3)
    ck.reject(p + ".weight", "expected affine experts (U32 weight, BF16 scales and biases, 3-D)");
  m.affine = true;
  m.E = (int)w.shape[0]; m.N = (int)w.shape[1]; m.K = K;
  if (w.shape[2] * 32 % K || s.shape[2] == 0 || K % s.shape[2]) ck.reject(p + ".weight", "shapes do not match K " + std::to_string(K));
  m.bits = (int)(w.shape[2] * 32 / K);
  m.gs = (int)(K / s.shape[2]);
  if ((m.bits != 2 && m.bits != 3 && m.bits != 4 && m.bits != 8) || (m.gs != 64 && m.gs != 128))
    ck.reject(p + ".weight", "affine experts need 2 / 3 / 4 / 8 bits and group 64 or 128 (have " + std::to_string(m.bits) +
              " bits, group " + std::to_string(m.gs) + ")");
  if (s.shape[0] != m.E || s.shape[1] != m.N) ck.reject(p + ".scales", "scales do not match");
  m.w = g.alloc(w.nbytes); m.s = g.alloc(s.nbytes); m.b = g.alloc(b.nbytes);
  ck.read_into(w, m.w.ptr<char>(), w.nbytes);
  ck.read_into(s, m.s.ptr<char>(), s.nbytes);
  ck.read_into(b, m.b.ptr<char>(), b.nbytes);
  return m;
}

// C [R, N] = rows of A [R, K] sorted by expert, each times its expert's W^T; offs[e] = the first row of expert e
// (kernels/moe/moe.metal moe_sort). MLX's fp_gather_qmm_rhs_nax (rows per tile bm 32 or 64).
inline void mx_gqmm(Gpu& g, Enc& e, const BufRef& A, const MxExperts& W, const BufRef& offs, const BufRef& C, int R) {
  if (W.affine) {  // MLX's affine gathered qmm (kernels/moe/ds_affine*.metal); never flipped (constant 40)
    char name[64];
    if (!g.nax) {
      snprintf(name, sizeof name, "ds_agqmm_sg_b%d_g%d", W.bits, W.gs);
      e.k(g.pso_fc(name, {{40, false}, {201, W.N % 32 == 0}, {202, W.K % 32 == 0}}))
          .buf(0, A).buf(1, W.w).buf(2, W.s).buf(3, W.b).buf(4, offs).buf(5, C).args(6, R).args(7, W.N).args(8, W.K).args(9, W.E);
      e.groups(MTLSizeMake((W.N + 31) / 32, (R + 15) / 16 + std::min(W.E, R), 1), MTLSizeMake(64, 1, 1));
      return;
    }
    const int bm = R / std::max(W.E, 1) >= 16 ? 64 : 16;
    snprintf(name, sizeof name, "ds_agqmm_b%d_g%d_bm%d", W.bits, W.gs, bm);
    e.k(g.pso_fc(name, {{40, false}, {200, false}, {201, W.N % 64 == 0}, {202, W.K % 64 == 0}}))
        .buf(0, A).buf(1, W.w).buf(2, W.s).buf(3, W.b).buf(4, offs).buf(5, C).args(6, R).args(7, W.N).args(8, W.K).args(9, W.E);
    e.groups(MTLSizeMake((W.N + 63) / 64, (R + bm - 1) / bm + std::min(W.E, R), 1), MTLSizeMake(bm == 64 ? 128 : 64, 1, 1));
    return;
  }
  if (!g.nax) {  // M1-M4: the NAX gathered qmm is wrong there (src/ops/gather.h); MLX's non-NAX fp_gather_qmm_rhs
    char name[160];
    snprintf(name, sizeof name, "%s_gather_qmm_rhs_nt_bfloat16_t_gs_32_b_%d_bm_16_bn_32_bk_32_wm_1_wn_2", W.mode(), W.bits);
    e.k(g.pso_fc(name, {{201, W.N % 32 == 0}, {202, W.K % 32 == 0}}))
        .buf(0, A).buf(1, W.w).buf(2, W.s).buf(4, offs).buf(5, C).args(6, R).args(7, W.N).args(8, W.K).args(9, W.E);
    e.groups(MTLSizeMake((W.N + 31) / 32, std::min(R, (R + 15) / 16 + W.E - 1), 1), MTLSizeMake(32, 2, 1));
    return;
  }
  const int bm = R / std::max(W.E, 1) >= 16 ? 64 : 32;
  char name[160];
  snprintf(name, sizeof name, "%s_gather_qmm_rhs_nax_nt_bfloat16_t_gs_32_b_%d_bm_%d_bn_64_bk_64_wm_2_wn_2", W.mode(), W.bits, bm);
  e.k(g.pso_fc(name, {{200, false}, {201, W.N % 64 == 0}, {202, W.K % 64 == 0}}))
      .buf(0, A).buf(1, W.w).buf(2, W.s).buf(4, offs).buf(5, C).args(6, R).args(7, W.N).args(8, W.K).args(9, W.E);
  e.groups(MTLSizeMake((W.N + 63) / 64, std::min(R, (R + bm - 1) / bm + W.E - 1), 1), MTLSizeMake(32, 2, 2));
}

// glm53-decode (22 Nov): GLM-5.3's 4-bit matvecs at <= 2 rows with every row's bits independent of R, by construction.
// Built WITHOUT fast math (build.sh: -fno-fast-math, -ffp-contract=off) and with every multiply-add written as an explicit
// fma(), so the GPU compiler has no freedom to reassociate or contract differently in the R = 1 and R = 2 instantiations
// (with fast math it did: glm_qmv4_sk_r1 / _r2 and qmv4_r1 / _r2 rounded some rows differently on the real checkpoint,
// glm_rowdiff h19, IDEAS #64 / #84). A verify row (T = 2) then gets exactly the one-row decode bits, at the R = 1 cost
// (GLM_ROWS2 bits 1 / 2 ran the R = 2 code at M = 1 instead: +3.3% at 16k B=1).
// Same tiling and per-lane order as qmv4 (kernels/common/core.metal) and glm_qmv4_sk (kernels/model/glm.metal): 16
// consecutive K values a lane, x pre-scaled by 16^-j so the nibbles are masked in place, 4 output rows per simdgroup.
// Per lane and block: xs = xs + (((a0 + a1) + a2) + a3) per group of four; acc = an fma chain over the 16 values in order;
// res = fma(s, acc, fma(b, xs, res)). Kept in its own file so no existing kernel's codegen changes (IDEAS #84).
#include <metal_stdlib>
using namespace metal;

struct GemmArgs { int M, N, K, xr; };
struct GlmSkArgs { int M, N, K, xr, SK; };

// One K block (512 values) of up to 4 weight rows x R activation rows, in a fixed op order.
template <int R>
inline void qx_block(device const bfloat* xp, int K, int M, int m0, device const ushort* ws, int kq,
                     device const bfloat* sp, device const bfloat* bp, int kg, int row0, int N, ushort xr,
                     thread float (&res)[R][4]) {
  constexpr int ROWS = 4, VPT = 16;
  float xt[R][VPT], xs[R];
#pragma unroll
  for (int r = 0; r < R; r++) {
    xs[r] = 0;
    bool ok = m0 + r < M;
#pragma unroll
    for (int i = 0; i < VPT; i += 4) {
      float a0 = ok ? float(xp[r * K + i]) : 0.f, a1 = ok ? float(xp[r * K + i + 1]) : 0.f;
      float a2 = ok ? float(xp[r * K + i + 2]) : 0.f, a3 = ok ? float(xp[r * K + i + 3]) : 0.f;
      xs[r] = xs[r] + (((a0 + a1) + a2) + a3);
      xt[r][i] = a0;
      xt[r][i + 1] = a1 * 0.0625f;      // exact (power of two)
      xt[r][i + 2] = a2 * 0.00390625f;
      xt[r][i + 3] = a3 * 0.000244140625f;
    }
  }
#pragma unroll
  for (int j = 0; j < ROWS; j++) {
    if (row0 + j >= N) break;
    device const ushort* w = ws + (size_t)j * kq;
    ushort wv[4] = {ushort(w[0] ^ xr), ushort(w[1] ^ xr), ushort(w[2] ^ xr), ushort(w[3] ^ xr)};
    float s = sp[(size_t)j * kg], b = bp[(size_t)j * kg];
    float q[16];
#pragma unroll
    for (int u = 0; u < 4; u++) {
      q[4 * u] = float(wv[u] & 0xf);
      q[4 * u + 1] = float(wv[u] & 0xf0);
      q[4 * u + 2] = float(wv[u] & 0xf00);
      q[4 * u + 3] = float(wv[u] & 0xf000);
    }
#pragma unroll
    for (int r = 0; r < R; r++) {
      float acc = xt[r][0] * q[0];
#pragma unroll
      for (int i = 1; i < VPT; i++) acc = fma(xt[r][i], q[i], acc);
      res[r][j] = fma(s, acc, fma(b, xs[r], res[r][j]));
    }
  }
}

// qmv4 at R rows, strict: grid threadgroups (ceil(M / R), ceil(N / 8)), 64 threads. K % 64 == 0 (lanes past the row
// end skip the tail block, as qmv4).
template <int R, int MODE>
kernel void glm_qmv4x(device const bfloat* A [[buffer(0)]], device const uint* Wq [[buffer(1)]],
                      device const bfloat* S [[buffer(2)]], device const bfloat* Bz [[buffer(3)]],
                      device void* Cv [[buffer(4)]], constant GemmArgs& p [[buffer(5)]],
                      uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]]) {
  constexpr int ROWS = 4, VPT = 16, BLOCK = 32 * VPT, GQ = 64;
  const int M = p.M, N = p.N, K = p.K;
  const int row0 = tg.y * 8 + sg * ROWS, m0 = tg.x * R;
  if (row0 >= N) return;
  const int kq = K / 4, kg = K / GQ;
  device const ushort* ws = (device const ushort*)Wq + (size_t)row0 * kq + lane * 4;
  device const bfloat* sp = S + (size_t)row0 * kg + lane / 4;
  device const bfloat* bp = Bz + (size_t)row0 * kg + lane / 4;
  device const bfloat* xp = A + (size_t)m0 * K + lane * VPT;
  float res[R][ROWS];
#pragma unroll
  for (int r = 0; r < R; r++)
#pragma unroll
    for (int j = 0; j < ROWS; j++) res[r][j] = 0;
  for (int k = 0; k < K; k += BLOCK) {
    if (k + (int)lane * VPT < K) qx_block<R>(xp, K, M, m0, ws, kq, sp, bp, kg, row0, N, ushort(p.xr), res);
    ws += BLOCK / 4;
    sp += BLOCK / GQ;
    bp += BLOCK / GQ;
    xp += BLOCK;
  }
#pragma unroll
  for (int r = 0; r < R; r++) {
#pragma unroll
    for (int j = 0; j < ROWS; j++) {
      float v = simd_sum(res[r][j]);
      int m = m0 + r, n = row0 + j;
      if (lane != 0 || m >= M || n >= N) continue;
      size_t o = (size_t)m * N + n;
      if (MODE == 2) ((device float*)Cv)[o] = v;
      else if (MODE == 1) ((device bfloat*)Cv)[o] = bfloat(v + float(((device bfloat*)Cv)[o]));
      else ((device bfloat*)Cv)[o] = bfloat(v);
    }
  }
}
#define QX(R, MODE)                                                                                 \
  template [[host_name("glm_qmv4x_r" #R "_m" #MODE)]] kernel void glm_qmv4x<R, MODE>(              \
      device const bfloat*, device const uint*, device const bfloat*, device const bfloat*,        \
      device void*, constant GemmArgs&, uint2, uint, uint);
QX(1, 0) QX(1, 1) QX(1, 2)
QX(2, 0) QX(2, 1) QX(2, 2)
QX(3, 0) QX(3, 1) QX(3, 2)  // GLM_ROWS2 bit 64: steps of 3 / 4 rows (depth-2 verify, B = 2 verify)
QX(4, 0) QX(4, 1) QX(4, 2)

// glm_qmv4_sk, strict: the K slice tg.z of SK; fp32 partials part[z][m][n] (combined by glm_sk_comb in glm.metal).
template <int R>
kernel void glm_qmv4x_sk(device const bfloat* A [[buffer(0)]], device const uint* Wq [[buffer(1)]],
                         device const bfloat* S [[buffer(2)]], device const bfloat* Bz [[buffer(3)]],
                         device float* part [[buffer(4)]], constant GlmSkArgs& p [[buffer(5)]],
                         uint3 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]]) {
  constexpr int ROWS = 4, VPT = 16, BLOCK = 32 * VPT, GQ = 64;
  const int M = p.M, N = p.N, K = p.K;
  const int row0 = tg.y * 8 + sg * ROWS, m0 = tg.x * R;
  if (row0 >= N) return;
  const int KS = K / p.SK, kb = tg.z * KS, ke = kb + KS;
  const int kq = K / 4, kg = K / GQ;
  device const ushort* ws = (device const ushort*)Wq + (size_t)row0 * kq + kb / 4 + lane * 4;
  device const bfloat* sp = S + (size_t)row0 * kg + kb / GQ + lane / 4;
  device const bfloat* bp = Bz + (size_t)row0 * kg + kb / GQ + lane / 4;
  device const bfloat* xp = A + (size_t)m0 * K + kb + lane * VPT;
  float res[R][ROWS];
#pragma unroll
  for (int r = 0; r < R; r++)
#pragma unroll
    for (int j = 0; j < ROWS; j++) res[r][j] = 0;
  for (int k = kb; k < ke; k += BLOCK) {
    qx_block<R>(xp, K, M, m0, ws, kq, sp, bp, kg, row0, N, ushort(p.xr), res);
    ws += BLOCK / 4;
    sp += BLOCK / GQ;
    bp += BLOCK / GQ;
    xp += BLOCK;
  }
#pragma unroll
  for (int r = 0; r < R; r++) {
#pragma unroll
    for (int j = 0; j < ROWS; j++) {
      float v = simd_sum(res[r][j]);
      int m = m0 + r, n = row0 + j;
      if (lane != 0 || m >= M || n >= N) continue;
      part[((size_t)tg.z * M + m) * N + n] = v;
    }
  }
}
template [[host_name("glm_qmv4x_sk_r1")]] kernel void glm_qmv4x_sk<1>(device const bfloat*, device const uint*,
    device const bfloat*, device const bfloat*, device float*, constant GlmSkArgs&, uint3, uint, uint);
template [[host_name("glm_qmv4x_sk_r2")]] kernel void glm_qmv4x_sk<2>(device const bfloat*, device const uint*,
    device const bfloat*, device const bfloat*, device float*, constant GlmSkArgs&, uint3, uint, uint);
template [[host_name("glm_qmv4x_sk_r3")]] kernel void glm_qmv4x_sk<3>(device const bfloat*, device const uint*,
    device const bfloat*, device const bfloat*, device float*, constant GlmSkArgs&, uint3, uint, uint);
template [[host_name("glm_qmv4x_sk_r4")]] kernel void glm_qmv4x_sk<4>(device const bfloat*, device const uint*,
    device const bfloat*, device const bfloat*, device float*, constant GlmSkArgs&, uint3, uint, uint);

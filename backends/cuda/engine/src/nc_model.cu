// Mistral NemoChonk on the DGX Spark: kernels + model (lane nc-spark, 18 Dec 2026). See nc_model.h. Every kernel is a
// one-to-one port of the Mac lane's kernels/model/nemochonk.metal (same arithmetic, fp32 throughout; warps = simdgroups).
#include "nc_model.h"

#include <algorithm>
#include <fcntl.h>
#include <fstream>
#include <sstream>
#include <thread>

#include "gemm.h"
#include "skinny.h"

namespace nc {

// ------------------------------------------------------------------------------------------------------- device helpers
__device__ __forceinline__ float sigm(float x) { return 1.f / (1.f + expf(-x)); }
__device__ __forceinline__ float silu(float x) { return x / (1.f + expf(-x)); }
__device__ __forceinline__ float softplus(float x) { return x > 20.f ? x : log1pf(expf(x)); }
__device__ __forceinline__ float wsum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}
// block sum over NW warps, fixed order; every thread gets the total
template <int NW>
__device__ __forceinline__ float bsum(float v, float* red) {
  const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
  v = wsum(v);
  if (lane == 0) red[w] = v;
  __syncthreads();
  float t = 0;
#pragma unroll
  for (int i = 0; i < NW; i++) t += red[i];
  __syncthreads();
  return t;
}
__device__ __forceinline__ float b2f(bf16 x) { return __bfloat162float(x); }
__device__ __forceinline__ bf16 f2b(float x) { return __float2bfloat16(x); }

// ---- bf16 GEMV / small GEMM: C[m][n] = sum_k A[m][k] W[n][k]; K % 256 == 0. One warp per n, R rows per block.
// grid (ceil(M/R), ceil(N/8)), 256 threads. F32: f32 out, else bf16.
template <int R, bool F32>
__global__ void k_mv16(const bf16* __restrict__ A, const bf16* __restrict__ W, void* Cv, int M, int N, int K, int lda, int ldc) {
  const int n = blockIdx.y * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31, m0 = blockIdx.x * R;
  if (n >= N) return;
  const bf16* w = W + (size_t)n * K;
  float acc[R];
#pragma unroll
  for (int i = 0; i < R; i++) acc[i] = 0;
#pragma unroll 4
  for (int k = lane * 8; k < K; k += 256) {  // unrolled: several weight loads in flight per lane (same order of sums)
    const uint4 wv = __ldg((const uint4*)(w + k));
    const bf16* wb = (const bf16*)&wv;
    float wf[8];
#pragma unroll
    for (int j = 0; j < 8; j++) wf[j] = b2f(wb[j]);
#pragma unroll
    for (int i = 0; i < R; i++) {
      if (m0 + i >= M) break;
      const uint4 xv = *(const uint4*)(A + (size_t)(m0 + i) * lda + k);
      const bf16* xb = (const bf16*)&xv;
      float s0 = 0, s1 = 0;
#pragma unroll
      for (int j = 0; j < 4; j++) s0 = fmaf(wf[j], b2f(xb[j]), s0);
#pragma unroll
      for (int j = 4; j < 8; j++) s1 = fmaf(wf[j], b2f(xb[j]), s1);
      acc[i] += s0 + s1;
    }
  }
#pragma unroll
  for (int i = 0; i < R; i++) {
    if (m0 + i >= M) break;
    const float v = wsum(acc[i]);
    if (lane != 0) continue;
    const size_t o = (size_t)(m0 + i) * ldc + n;
    if (F32) ((float*)Cv)[o] = v;
    else ((bf16*)Cv)[o] = f2b(v);
  }
}

// ---- NC_W8: MXFP8 GEMV for <= 8 rows: C[m][n] = sum_k A[m][k] e4m3(Wq[n][k]) 2^(Ws[n][k / 32] - 127); K % 256 == 0.
// One warp per n (k_mv16's layout: a lane 8 elements per 256), R rows per block.
template <int R>
__global__ void k_mv8(const bf16* __restrict__ A, const uint8_t* __restrict__ Wq, const uint8_t* __restrict__ Ws, bf16* C,
                      int M, int N, int K, int lda, int ldc) {
  const int n = blockIdx.y * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31, m0 = blockIdx.x * R;
  if (n >= N) return;
  const uint8_t* w = Wq + (size_t)n * K;
  const uint8_t* ws = Ws + (size_t)n * (K / 32);
  float acc[R];
#pragma unroll
  for (int i = 0; i < R; i++) acc[i] = 0;
#pragma unroll 4
  for (int k = lane * 8; k < K; k += 256) {
    const uint2 wv = __ldg((const uint2*)(w + k));
    const float sc = __uint_as_float((uint32_t)ws[k >> 5] << 23);
    const __nv_fp8_e4m3* wb = (const __nv_fp8_e4m3*)&wv;
    float wf[8];
#pragma unroll
    for (int j = 0; j < 8; j++) wf[j] = float(wb[j]) * sc;
#pragma unroll
    for (int i = 0; i < R; i++) {
      if (m0 + i >= M) break;
      const uint4 xv = *(const uint4*)(A + (size_t)(m0 + i) * lda + k);
      const bf16* xb = (const bf16*)&xv;
      float s0 = 0, s1 = 0;
#pragma unroll
      for (int j = 0; j < 4; j++) s0 = fmaf(wf[j], b2f(xb[j]), s0);
#pragma unroll
      for (int j = 4; j < 8; j++) s1 = fmaf(wf[j], b2f(xb[j]), s1);
      acc[i] += s0 + s1;
    }
  }
#pragma unroll
  for (int i = 0; i < R; i++) {
    if (m0 + i >= M) break;
    const float v = wsum(acc[i]);
    if (lane == 0) C[(size_t)(m0 + i) * ldc + n] = f2b(v);
  }
}

// ---- embedding into the 3 streams (image rows take their imgb row)
__global__ void k_embed(const bf16* E, const int* tok, float* S, int T, int D, const int* imap, const bf16* imgb) {
  const int d = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
  if (d >= D || t >= T) return;
  const float x = imap[t] >= 0 ? b2f(imgb[(size_t)t * D + d]) : b2f(E[(size_t)tok[t] * D + d]);
  for (int s = 0; s < 3; s++) S[((size_t)t * 3 + s) * D + d] = x;
}

// ---- wide-residual read + RMS norm; grid T x 256, D <= 4096
__global__ void k_read(const float* S, const bf16* w, bf16* Y, int D, float eps, float r0, float r1, float r2) {
  __shared__ float red[8];
  const int t = blockIdx.x;
  float v[16];
  float ss = 0;
  const float* s0 = S + (size_t)t * 3 * D;
  int n = 0;
  for (int d = threadIdx.x; d < D; d += 256, n++) {
    const float x = r0 * s0[d] + r1 * s0[D + d] + r2 * s0[2 * D + d];
    v[n] = x;
    ss = fmaf(x, x, ss);
  }
  const float rs = rsqrtf(bsum<8>(ss, red) / D + eps);
  n = 0;
  for (int d = threadIdx.x; d < D; d += 256, n++) Y[(size_t)t * D + d] = f2b(b2f(w[d]) * (v[n] * rs));
}

// ---- wide-residual write: S_s = S_s k_s + w_s (U0 + U1)
__global__ void k_write(float* S, const bf16* U0, const bf16* U1, int T, int D, int nupd, float w0, float w1, float w2,
                        float k0, float k1, float k2) {
  const int d = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
  if (d >= D || t >= T) return;
  float u = b2f(U0[(size_t)t * D + d]);
  if (nupd > 1) u += b2f(U1[(size_t)t * D + d]);
  float* s = S + (size_t)t * 3 * D + d;
  s[0] = fmaf(w0, u, s[0] * k0);
  s[D] = fmaf(w1, u, s[D] * k1);
  s[2 * D] = fmaf(w2, u, s[2 * D] * k2);
}

// ---- NC_WR_FUSE (pf082s, 22 Dec): k_write followed by NR k_reads of the same rows in one pass (grid T, 256 threads, as
// k_read). Each element is updated exactly as k_write does, and each read combines the updated floats exactly as k_read
// does (same expression, same per-thread order, same block sum), so S and the read outputs are bit-identical; S is read
// once instead of 1 + NR times.
template <int NR>
__global__ void k_write_read(float* S, const bf16* U0, const bf16* U1, int D, int nupd, float w0, float w1, float w2,
                             float k0, float k1, float k2, float eps, float a0, float a1, float a2, const bf16* wa, bf16* Ya,
                             float b0, float b1, float b2, const bf16* wb, bf16* Yb) {
  __shared__ float red[8];
  const int t = blockIdx.x;
  float va[16], vb[16];
  float ssa = 0, ssb = 0;
  float* s0 = S + (size_t)t * 3 * D;
  int n = 0;
  for (int d = threadIdx.x; d < D; d += 256, n++) {
    float u = b2f(U0[(size_t)t * D + d]);
    if (nupd > 1) u += b2f(U1[(size_t)t * D + d]);
    const float x0 = fmaf(w0, u, s0[d] * k0), x1 = fmaf(w1, u, s0[D + d] * k1), x2 = fmaf(w2, u, s0[2 * D + d] * k2);
    s0[d] = x0;
    s0[D + d] = x1;
    s0[2 * D + d] = x2;
    if (NR >= 1) { const float x = a0 * x0 + a1 * x1 + a2 * x2; va[n] = x; ssa = fmaf(x, x, ssa); }
    if (NR >= 2) { const float x = b0 * x0 + b1 * x1 + b2 * x2; vb[n] = x; ssb = fmaf(x, x, ssb); }
  }
  if (NR >= 1) {
    const float rs = rsqrtf(bsum<8>(ssa, red) / D + eps);
    n = 0;
    for (int d = threadIdx.x; d < D; d += 256, n++) Ya[(size_t)t * D + d] = f2b(b2f(wa[d]) * (va[n] * rs));
  }
  if (NR >= 2) {
    const float rs = rsqrtf(bsum<8>(ssb, red) / D + eps);
    n = 0;
    for (int d = threadIdx.x; d < D; d += 256, n++) Yb[(size_t)t * D + d] = f2b(b2f(wb[d]) * (vb[n] * rs));
  }
}

// ---- GDP causal short conv (4) + SiLU; rt[t] = {slot, pos, local index, seq}
__global__ void k_conv(const bf16* X, const float* st, const float* w, float* Y, int T, int C, int ld, const int4* rt) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
  if (c >= C || t >= T) return;
  const int loc = rt[t].z;
  const float* sts = st + (size_t)rt[t].x * 3 * C;
  float acc = 0;
  for (int j = 0; j < 4; j++) {
    const int tl = loc - 3 + j;
    const float x = tl >= 0 ? b2f(X[(size_t)(t - 3 + j) * ld + c]) : sts[(3 + tl) * C + c];
    acc = fmaf(w[c * 4 + j], x, acc);
  }
  Y[(size_t)t * C + c] = silu(acc);
}
// conv state after the step; grid (C, S); sq = {first row, rows, slot}
__global__ void k_conv_state(const bf16* X, float* st, int C, int ld, const int4* sq) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= C) return;
  const int4 q = sq[blockIdx.y];
  float* sts = st + (size_t)q.z * 3 * C;
  float n[3];
  for (int i = 0; i < 3; i++) {
    const int k = q.y + i;
    n[i] = k < 3 ? sts[k * C + c] : b2f(X[(size_t)(q.x + k - 3) * ld + c]);
  }
  for (int i = 0; i < 3; i++) sts[i * C + c] = n[i];
}
// conv tail after each row of the step (verify tapes, before k_conv_state; the Mac's 4c87db7 per-row form): tp[t][3][C]
// = the last 3 inputs of (state ++ the sequence's rows up to row t); grid (C, T)
__global__ void k_conv_tape(const bf16* X, const float* st, float* tp, int T, int C, int ld, const int4* rt) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
  if (c >= C || t >= T) return;
  const int i = rt[t].z, r0 = t - i;
  const float* sts = st + (size_t)rt[t].x * 3 * C;
  for (int j = 0; j < 3; j++) {
    const int m = i + 1 + j;
    tp[((size_t)t * 3 + j) * C + c] = m < 3 ? sts[m * C + c] : b2f(X[(size_t)(r0 + m - 3) * ld + c]);
  }
}

struct GdpA { int T, H, dk, dv, NH, ld, zoff, boff, doff; float scale, eps; int tape; };
// ---- GDP prep: L2-normed q (x scale) and k, beta = sigmoid, g = -exp(A_log) softplus(decay + dt_bias); grid (T, H) x 128
__global__ void k_gdp_prep(const float* CV, const bf16* P, const float* alog, const float* dtb, float* Q, float* Kn, float* B,
                           float* G, GdpA a) {
  __shared__ float red[4];
  const int t = blockIdx.x, h = blockIdx.y, d = threadIdx.x, H = a.H, dk = a.dk, NH = a.NH;
  const int C = H * dk + H * NH * dk + H * NH * a.dv;
  const float* row = CV + (size_t)t * C;
  {
    const float q = row[h * dk + d];
    const float n = bsum<4>(q * q, red);
    Q[((size_t)t * H + h) * dk + d] = q * rsqrtf(n + 1e-6f) * a.scale;
  }
  for (int j = 0; j < NH; j++) {
    const float k = row[H * dk + (h * NH + j) * dk + d];
    const float n = bsum<4>(k * k, red);
    Kn[(((size_t)t * H + h) * NH + j) * dk + d] = k * rsqrtf(n + 1e-6f);
  }
  const bf16* p = P + (size_t)t * a.ld;
  if (d < NH) B[((size_t)t * H + h) * NH + d] = sigm(b2f(p[a.boff + h * NH + d]));
  if (d == 0) G[(size_t)t * H + h] = -expf(alog[h]) * softplus(b2f(p[a.doff + h]) + dtb[h]);
}
// ---- GDP scan: per head state St[dv][dk] f32; per token decay then NH delta steps, o = St q. grid (H, S) x 256:
// thread = (row i = tid / 4, quarter c = tid % 4 of the 128 key columns)
__global__ void __launch_bounds__(256) k_gdp_scan(const float* CV, const float* Q, const float* Kn, const float* B,
                                                  const float* G, float* state, float* O, GdpA a, const int4* sq, float* tape) {
  const int h = blockIdx.x, i = threadIdx.x / 4, c = threadIdx.x % 4, H = a.H, NH = a.NH, dk = 128, dv = 64;
  const int C = H * dk + H * NH * dk + H * NH * dv;
  const int4 q = sq[blockIdx.y];
  float* stp = state + (((size_t)q.z * H + h) * dv + i) * dk + c * 32;
  float S[32];
#pragma unroll
  for (int j = 0; j < 32; j++) S[j] = stp[j];
  for (int t = q.x; t < q.x + q.y; t++) {
    const float decay = expf(G[(size_t)t * H + h]);
#pragma unroll
    for (int j = 0; j < 32; j++) S[j] *= decay;
    for (int u = 0; u < NH; u++) {
      const float* k = Kn + (((size_t)t * H + h) * NH + u) * dk + c * 32;
      float kv = 0;
#pragma unroll
      for (int j = 0; j < 32; j++) kv = fmaf(S[j], k[j], kv);
      kv += __shfl_xor_sync(0xffffffffu, kv, 1);
      kv += __shfl_xor_sync(0xffffffffu, kv, 2);
      const float v = CV[(size_t)t * C + H * dk + H * NH * dk + (h * NH + u) * dv + i];
      const float delta = (v - kv) * B[((size_t)t * H + h) * NH + u];
#pragma unroll
      for (int j = 0; j < 32; j++) S[j] = fmaf(delta, k[j], S[j]);
    }
    const float* qp = Q + ((size_t)t * H + h) * dk + c * 32;
    float o = 0;
#pragma unroll
    for (int j = 0; j < 32; j++) o = fmaf(S[j], qp[j], o);
    o += __shfl_xor_sync(0xffffffffu, o, 1);
    o += __shfl_xor_sync(0xffffffffu, o, 2);
    if (c == 0) O[((size_t)t * H + h) * dv + i] = o;
    if (a.tape) {  // every row of the step, at its global row index
      float* tp = tape + ((((size_t)t * H + h) * dv + i) * dk + c * 32);
#pragma unroll
      for (int j = 0; j < 32; j++) tp[j] = S[j];
    }
  }
#pragma unroll
  for (int j = 0; j < 32; j++) stp[j] = S[j];
}
// ---- lane pf082s (21 Dec): k_gdp_scan with each token's inputs staged in shared memory ahead of use (NC_GDP_STAGE=1).
// k_gdp_scan reads k / v / beta / g / q from global memory inside its sequential token loop, so every token waits on
// several dependent round trips (16k prefill: ~4.8 us a token, 23% of prefill). Here GS_TT tokens at a time are copied
// with cp.async into a 2-stage ring while the previous GS_TT tokens compute. The thread mapping, the expressions and
// their order are k_gdp_scan's, so the state and outputs are the same bits; only where the operands come from changes.
// k is stored with 4 floats of padding per 32-float quarter so the 4 quarters' LDS.128 fall on different banks.
constexpr int GS_TT = 8, GS_KQ = 36;  // tokens a stage; padded floats per key quarter
constexpr int GS_TOK = 3 * 4 * GS_KQ + 4 * GS_KQ + 3 * 64 + 4 + 4;  // K[NH=3][4][36] Q[4][36] V[3][64] B[3]+pad G+pad
constexpr size_t GS_SMEM = (size_t)2 * GS_TT * GS_TOK * 4;
__device__ __forceinline__ void gs_cp16(float* sm, const float* gm) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"((uint32_t)__cvta_generic_to_shared(sm)), "l"(gm));
}
__device__ __forceinline__ void gs_cp4(float* sm, const float* gm) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"((uint32_t)__cvta_generic_to_shared(sm)), "l"(gm));
}
__global__ void __launch_bounds__(256) k_gdp_scan_s(const float* CV, const float* Q, const float* Kn, const float* B,
                                                    const float* G, float* state, float* O, GdpA a, const int4* sq,
                                                    float* tape) {
  extern __shared__ __align__(16) float gsm[];
  // blockIdx.z: row group (NC_GDP_STAGE=2 / 4 split a head's 64 state rows over 2 / 4 blocks of 128 / 64 threads; rows
  // are independent, so each row's arithmetic is unchanged; 24 heads otherwise fill only 24 of the 48 SMs)
  const int nt = blockDim.x;
  const int h = blockIdx.x, i = threadIdx.x / 4 + blockIdx.z * (nt / 4), c = threadIdx.x % 4, H = a.H, NH = 3, dk = 128,
            dv = 64;
  const int C = H * dk + H * NH * dk + H * NH * dv;
  const int4 q = sq[blockIdx.y];
  const int t0 = q.x, t1 = q.x + q.y;
  auto stage = [&](int s, int tb) {  // tokens tb .. tb + GS_TT - 1 (those < t1) into ring slot s
    float* base = gsm + (size_t)s * GS_TT * GS_TOK;
    for (int x = threadIdx.x; x < GS_TT * 176; x += nt) {
      const int tt = x / 176, r = x % 176, t = tb + tt;
      if (t >= t1) continue;
      float* tok = base + tt * GS_TOK;
      if (r < 96) {  // k: 3 x 128 floats, 32 chunks a key
        const int u = r / 32, w = r % 32, qq = w / 8, m = w % 8;
        gs_cp16(tok + (u * 4 + qq) * GS_KQ + m * 4, Kn + (((size_t)t * H + h) * NH + u) * dk + qq * 32 + m * 4);
      } else if (r < 128) {  // q: 128 floats
        const int w = r - 96, qq = w / 8, m = w % 8;
        gs_cp16(tok + 3 * 4 * GS_KQ + qq * GS_KQ + m * 4, Q + ((size_t)t * H + h) * dk + qq * 32 + m * 4);
      } else {  // v: 3 x 64 floats
        const int w = r - 128;
        gs_cp16(tok + 16 * GS_KQ + w * 4, CV + (size_t)t * C + H * dk + H * NH * dk + (size_t)h * NH * dv + w * 4);
      }
    }
    if (threadIdx.x < GS_TT * 4) {  // beta x 3, g
      const int tt = threadIdx.x / 4, w = threadIdx.x % 4, t = tb + tt;
      if (t < t1) {
        float* tok = base + tt * GS_TOK + 16 * GS_KQ + 3 * 64;
        if (w < 3) gs_cp4(tok + w, B + ((size_t)t * H + h) * NH + w);
        else gs_cp4(tok + 4, G + (size_t)t * H + h);
      }
    }
  };
  float* stp = state + (((size_t)q.z * H + h) * dv + i) * dk + c * 32;
  float S[32];
#pragma unroll
  for (int j = 0; j < 32; j++) S[j] = stp[j];
  stage(0, t0);
  asm volatile("cp.async.commit_group;\n" ::);
  for (int tb = t0, s = 0; tb < t1; tb += GS_TT, s ^= 1) {
    if (tb + GS_TT < t1) stage(s ^ 1, tb + GS_TT);
    asm volatile("cp.async.commit_group;\n" ::);
    asm volatile("cp.async.wait_group 1;\n" ::);
    __syncthreads();
    const float* base = gsm + (size_t)s * GS_TT * GS_TOK;
    const int te = min(tb + GS_TT, t1);
    for (int t = tb; t < te; t++) {
      const float* tok = base + (t - tb) * GS_TOK;
      const float decay = expf(tok[16 * GS_KQ + 3 * 64 + 4]);
#pragma unroll
      for (int j = 0; j < 32; j++) S[j] *= decay;
      for (int u = 0; u < NH; u++) {
        const float* k = tok + (u * 4 + c) * GS_KQ;
        float kv = 0;
#pragma unroll
        for (int j = 0; j < 32; j++) kv = fmaf(S[j], k[j], kv);
        kv += __shfl_xor_sync(0xffffffffu, kv, 1);
        kv += __shfl_xor_sync(0xffffffffu, kv, 2);
        const float v = tok[16 * GS_KQ + u * dv + i];
        const float delta = (v - kv) * tok[16 * GS_KQ + 3 * 64 + u];
#pragma unroll
        for (int j = 0; j < 32; j++) S[j] = fmaf(delta, k[j], S[j]);
      }
      const float* qp = tok + 3 * 4 * GS_KQ + c * GS_KQ;
      float o = 0;
#pragma unroll
      for (int j = 0; j < 32; j++) o = fmaf(S[j], qp[j], o);
      o += __shfl_xor_sync(0xffffffffu, o, 1);
      o += __shfl_xor_sync(0xffffffffu, o, 2);
      if (c == 0) O[((size_t)t * H + h) * dv + i] = o;
      if (a.tape) {
        float* tp = tape + ((((size_t)t * H + h) * dv + i) * dk + c * 32);
#pragma unroll
        for (int j = 0; j < 32; j++) tp[j] = S[j];
      }
    }
    __syncthreads();  // every thread is done with slot s before the next iteration's stage() refills it
  }
  asm volatile("cp.async.wait_group 0;\n" ::);
#pragma unroll
  for (int j = 0; j < 32; j++) stp[j] = S[j];
}
// ---- GDP output: rmsnorm_per_head(o * silu(z)) * w; grid (T, H) x 64
__global__ void k_gdp_out(const float* O, const bf16* P, const bf16* w, bf16* Y, GdpA a) {
  __shared__ float red[2];
  const int t = blockIdx.x, h = blockIdx.y, dv = a.dv, i = threadIdx.x;
  const float z = b2f(P[(size_t)t * a.ld + a.zoff + h * dv + i]);
  const float y = O[((size_t)t * a.H + h) * dv + i] * silu(z);
  const float rs = rsqrtf(bsum<2>(y * y, red) / dv + a.eps);
  Y[(size_t)t * a.H * dv + h * dv + i] = f2b(b2f(w[h * dv + i]) * (y * rs));
}

// ---- attention: K / V rows into the cache [slot][pos][Dh]: bf16, or (Q8) int8 with one f32 scale per (slot, position)
// each, absmax / 127, round half to even (the Mac's nc_kv_store_q8). grid T x 256 (Dh)
template <bool Q8>
__global__ void k_kv_store(const bf16* X, void* kc, void* vc, int T, int Dh, int ctx, int ld, int koff, int voff, const int4* rt,
                           float* ks, float* vs) {
  __shared__ float rk[8], rv[8];
  const int d = threadIdx.x, t = blockIdx.x;
  const size_t row = (size_t)rt[t].x * ctx + rt[t].y;
  const bf16 k = X[(size_t)t * ld + koff + d], v = X[(size_t)t * ld + voff + d];
  if (!Q8) {
    ((bf16*)kc)[row * Dh + d] = k;
    ((bf16*)vc)[row * Dh + d] = v;
    return;
  }
  float mk = fabsf(b2f(k)), mv = fabsf(b2f(v));
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) { mk = fmaxf(mk, __shfl_xor_sync(0xffffffffu, mk, o)); mv = fmaxf(mv, __shfl_xor_sync(0xffffffffu, mv, o)); }
  if ((d & 31) == 0) { rk[d >> 5] = mk; rv[d >> 5] = mv; }
  __syncthreads();
  float ak = 0, av = 0;
  for (int i = 0; i < 8; i++) { ak = fmaxf(ak, rk[i]); av = fmaxf(av, rv[i]); }
  const float sk = ak > 0 ? ak / 127.f : 1.f, sv = av > 0 ? av / 127.f : 1.f;
  ((int8_t*)kc)[row * Dh + d] = (int8_t)rintf(b2f(k) / sk);
  ((int8_t*)vc)[row * Dh + d] = (int8_t)rintf(b2f(v) / sv);
  if (d == 0) { ks[row] = sk; vs[row] = sv; }
}
// 8 K or V elements of a cache row as floats (bf16, or int8 x the row's scale)
template <bool Q8>
__device__ __forceinline__ void kv8ld(const void* base, size_t row, int d0, const float* sc, float* out) {
  if (Q8) {
    const uint2 u = *(const uint2*)((const int8_t*)base + row * 256 + d0);
    const int8_t* b = (const int8_t*)&u;
    const float s = sc[row];
#pragma unroll
    for (int j = 0; j < 8; j++) out[j] = float(b[j]) * s;
  } else {
    const uint4 u = *(const uint4*)((const bf16*)base + row * 256 + d0);
    const bf16* b = (const bf16*)&u;
#pragma unroll
    for (int j = 0; j < 8; j++) out[j] = b2f(b[j]);
  }
}
// dense causal MQA (1 KV head, Dh 256, NoPE) or sparse over a key list (SEL); grid (T, H) x 256: 8 warps split the
// keys, a lane holds 8 dims; online softmax per warp, combined in order
template <bool SEL, bool Q8>
__global__ void k_attn(const bf16* Xq, const void* kc0, const void* vc0, bf16* Y, int H, int ctx, int ldq, float scale,
                       const int4* rt, const int* idx, const int* cnt, int topk, const float* ks, const float* vs) {
  __shared__ float sm[8], sl[8], sacc[8][256];
  const int t = blockIdx.x, h = blockIdx.y, Dh = 256, lane = threadIdx.x & 31, wp = threadIdx.x >> 5, d0 = lane * 8;
  const size_t base = (size_t)rt[t].x * ctx;
  const int n = SEL ? cnt[t] : rt[t].y + 1;
  const int* list = SEL ? idx + (size_t)t * topk : nullptr;
  float q[8];
  {
    const uint4 qv = *(const uint4*)(Xq + (size_t)t * ldq + h * Dh + d0);
    const bf16* qb = (const bf16*)&qv;
#pragma unroll
    for (int j = 0; j < 8; j++) q[j] = b2f(qb[j]) * scale;
  }
  float m = -INFINITY, l = 0, acc[8];
#pragma unroll
  for (int j = 0; j < 8; j++) acc[j] = 0;
  for (int i = wp; i < n; i += 8) {
    const int k = SEL ? list[i] : i;
    float kf[8], vf[8];
    kv8ld<Q8>(kc0, base + k, d0, ks, kf);
    float s = 0;
#pragma unroll
    for (int j = 0; j < 8; j++) s = fmaf(q[j], kf[j], s);
    s = wsum(s);
    const float mn = fmaxf(m, s), c = expf(m - mn), p = expf(s - mn);
    l = l * c + p;
    kv8ld<Q8>(vc0, base + k, d0, vs, vf);
#pragma unroll
    for (int j = 0; j < 8; j++) acc[j] = fmaf(p, vf[j], acc[j] * c);
    m = mn;
  }
  if (lane == 0) { sm[wp] = m; sl[wp] = l; }
#pragma unroll
  for (int j = 0; j < 8; j++) sacc[wp][d0 + j] = acc[j];
  __syncthreads();
  if (wp != 0) return;
  float M = -INFINITY;
  for (int g = 0; g < 8; g++) M = fmaxf(M, sm[g]);
  float L = 0, o[8];
#pragma unroll
  for (int j = 0; j < 8; j++) o[j] = 0;
  for (int g = 0; g < 8; g++) {
    if (sm[g] == -INFINITY) continue;
    const float c = expf(sm[g] - M);
    L += sl[g] * c;
#pragma unroll
    for (int j = 0; j < 8; j++) o[j] = fmaf(c, sacc[g][d0 + j], o[j]);
  }
#pragma unroll
  for (int j = 0; j < 8; j++) Y[(size_t)t * H * Dh + h * Dh + d0 + j] = f2b(o[j] / L);
}

// the same attention with HG query heads per block (grid (T, H / HG)): every K / V row is read once for HG heads. Per
// head the arithmetic of k_attn exactly (8 warps split the keys i = wp, wp + 8, ...; online softmax per warp; warps
// combined in order), so the outputs are bit-identical; NC_ATTN_HG=1 keeps k_attn.
template <bool SEL, int HG, bool Q8, bool SKIPC = false>
__global__ void __launch_bounds__(256) k_attn_hg(const bf16* Xq, const void* kc0, const void* vc0, bf16* Y, int H, int ctx,
                                                 int ldq, float scale, const int4* rt, const int* idx, const int* cnt, int topk,
                                                 const float* ks, const float* vs) {
  __shared__ float sm[8][HG], sl[8][HG], sacc[8][256];
  const int t = blockIdx.x, h0 = blockIdx.y * HG, Dh = 256, lane = threadIdx.x & 31, wp = threadIdx.x >> 5, d0 = lane * 8;
  const size_t base = (size_t)rt[t].x * ctx;
  const int n = SEL ? cnt[t] : rt[t].y + 1;
  const int* list = SEL ? idx + (size_t)t * topk : nullptr;
  float q[HG][8], m[HG], l[HG], acc[HG][8];
#pragma unroll
  for (int g = 0; g < HG; g++) {
    const uint4 qv = *(const uint4*)(Xq + (size_t)t * ldq + (h0 + g) * Dh + d0);
    const bf16* qb = (const bf16*)&qv;
#pragma unroll
    for (int j = 0; j < 8; j++) { q[g][j] = b2f(qb[j]) * scale; acc[g][j] = 0; }
    m[g] = -INFINITY; l[g] = 0;
  }
  for (int i = wp; i < n; i += 8) {
    const int k = SEL ? list[i] : i;
    float kf[8], vf[8];
    kv8ld<Q8>(kc0, base + k, d0, ks, kf);
    kv8ld<Q8>(vc0, base + k, d0, vs, vf);
#pragma unroll
    for (int g = 0; g < HG; g++) {
      float s = 0;
#pragma unroll
      for (int j = 0; j < 8; j++) s = fmaf(q[g][j], kf[j], s);
      s = wsum(s);
      const float mn = fmaxf(m[g], s), p = expf(s - mn);
      // SKIPC (NC_ATTN_SKIPC, pf082s 22 Dec): when the running max does not move, c = expf(0) = 1 exactly and l * 1, acc * 1
      // are exact, so skipping the rescale gives the same bits (mn is warp-uniform: no divergence)
      if (SKIPC && mn == m[g]) {
        l[g] = l[g] + p;
#pragma unroll
        for (int j = 0; j < 8; j++) acc[g][j] = fmaf(p, vf[j], acc[g][j]);
      } else {
        const float c = expf(m[g] - mn);
        l[g] = l[g] * c + p;
#pragma unroll
        for (int j = 0; j < 8; j++) acc[g][j] = fmaf(p, vf[j], acc[g][j] * c);
      }
      m[g] = mn;
    }
  }
#pragma unroll
  for (int g = 0; g < HG; g++) {
    if (lane == 0) { sm[wp][g] = m[g]; sl[wp][g] = l[g]; }
#pragma unroll
    for (int j = 0; j < 8; j++) sacc[wp][d0 + j] = acc[g][j];
    __syncthreads();
    if (wp == 0) {
      float M = -INFINITY;
      for (int w = 0; w < 8; w++) M = fmaxf(M, sm[w][g]);
      float L = 0, o[8];
#pragma unroll
      for (int j = 0; j < 8; j++) o[j] = 0;
      for (int w = 0; w < 8; w++) {
        if (sm[w][g] == -INFINITY) continue;
        const float c = expf(sm[w][g] - M);
        L += sl[w][g] * c;
#pragma unroll
        for (int j = 0; j < 8; j++) o[j] = fmaf(c, sacc[w][d0 + j], o[j]);
      }
#pragma unroll
      for (int j = 0; j < 8; j++) Y[(size_t)t * H * Dh + (h0 + g) * Dh + d0 + j] = f2b(o[j] / L);
    }
    __syncthreads();
  }
}

// ---- tanh-clamped squared ReLU in place (RND: clamp rounded to bf16 first, the routed experts' torch path)
template <bool RND>
__global__ void k_relu2(bf16* X, int n, int cols, float clamp) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x, r = blockIdx.y;
  if (c >= cols || r >= n) return;
  bf16* p = X + (size_t)r * cols + c;
  float v = clamp * tanhf(b2f(*p) / clamp);
  if (RND) v = b2f(f2b(v));
  v = fmaxf(v, 0.f);
  *p = f2b(v * v);
}

// ---- router: sigmoid scores, top-K by score + bias (ties: lower index), weights = score / sum x scale. grid T x E(512)
__global__ void k_topk(const float* L, const float* bias, int* idx, float* wt, int E, int K, float scale) {
  __shared__ float bk[16], sel_s[16];
  __shared__ int bi[16], sel[16];
  const int t = blockIdx.x, e = threadIdx.x, lane = e & 31, w = e >> 5, nw = E / 32;
  const float score = sigm(L[(size_t)t * E + e]);
  float key = score + bias[e];
  for (int j = 0; j < K; j++) {
    float k = key;
    int i = e;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      const float k2 = __shfl_xor_sync(0xffffffffu, k, o);
      const int i2 = __shfl_xor_sync(0xffffffffu, i, o);
      if (k2 > k || (k2 == k && i2 < i)) { k = k2; i = i2; }
    }
    if (lane == 0) { bk[w] = k; bi[w] = i; }
    __syncthreads();
    if (e == 0) {
      float bkk = bk[0];
      int bii = bi[0];
      for (int g = 1; g < nw; g++)
        if (bk[g] > bkk || (bk[g] == bkk && bi[g] < bii)) { bkk = bk[g]; bii = bi[g]; }
      sel[j] = bii;
    }
    __syncthreads();
    if (e == sel[j]) { key = -INFINITY; sel_s[j] = score; }
    __syncthreads();
  }
  if (e == 0) {
    float sum = 0;
    for (int j = 0; j < K; j++) sum += sel_s[j];
    for (int j = 0; j < K; j++) {
      idx[(size_t)t * K + j] = sel[j];
      wt[(size_t)t * K + j] = sel_s[j] / sum * scale;
    }
  }
}

// ---- routed experts: per (row, pick) pair, MXFP4 weights [E][N][K/2] (low nibble first) with E8M0 scales [E][N][K/32].
// y[p][n] = sum_k W[rhs[p]][n][k] x[lhs[p]][k] (fp32, bf16 out). grid (ceil(N/8), B) x 256: one warp per n, a lane per
// 32-wide group.
__constant__ float kFp4[16] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f, -0.f, -.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f};
__device__ __forceinline__ float e8m0(uint8_t e) { return e ? __uint_as_float((uint32_t)e << 23) : __uint_as_float(0x00400000u); }
// one 32-wide group's partial dot product (shared by the per-pair and grouped kernels: the same arithmetic, same bits)
// lut: kFp4 copied to shared memory by the caller (a __constant__ read with lane-divergent indices serialises: the
// per-pair GEMV ran at ~58 GB/s with it, 92% of all GPU time in a 2k prefill; nsys 18 Dec)
__device__ __forceinline__ float xq_part(const uint4 wv, const bf16* __restrict__ xg, const float* lut) {
  const uint8_t* wb = (const uint8_t*)&wv;
  float part = 0;
#pragma unroll
  for (int j = 0; j < 4; j++) {
    const uint4 xv = *(const uint4*)(xg + j * 8);
    const bf16* xb = (const bf16*)&xv;
#pragma unroll
    for (int b = 0; b < 4; b++) {
      const uint8_t v = wb[j * 4 + b];
      part = fmaf(lut[v & 15], b2f(xb[2 * b]), part);
      part = fmaf(lut[v >> 4], b2f(xb[2 * b + 1]), part);
    }
  }
  return part;
}
__global__ void k_xqmv(const uint8_t* __restrict__ W, const uint8_t* __restrict__ Sc, const bf16* __restrict__ x, int ldx,
                       const int* lhs, const int* rhs, bf16* y, int N, int K) {
  __shared__ float lut[16];
  if (threadIdx.x < 16) lut[threadIdx.x] = kFp4[threadIdx.x];
  __syncthreads();
  const int n = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31, p = blockIdx.y;
  if (n >= N) return;
  const int e = rhs[p];
  const uint8_t* w = W + ((size_t)e * N + n) * (K / 2);
  const uint8_t* s = Sc + ((size_t)e * N + n) * (K / 32);
  const bf16* xr = x + (size_t)lhs[p] * ldx;
  float acc = 0;
  for (int g = lane; g < K / 32; g += 32) acc = fmaf(xq_part(*(const uint4*)(w + g * 16), xr + g * 32, lut), e8m0(s[g]), acc);
  acc = wsum(acc);
  if (lane == 0) y[(size_t)p * N + n] = f2b(acc);
}
// ---- routed experts grouped by expert (decode / verify rows; lane nemochonk's a1d45d1 idea, CUDA): each selected
// expert's weights are read once for every pair that picked it. Per pair the arithmetic of k_xqmv (xq_part, the same
// group order, the same warp sum): bit-identical outputs.
// plan (one block, E threads): pairs [0, np) of idx sorted stably by expert; groups: gexp / gstart / gcnt, ngrp.
// layout of `plan`: [0] ngrp, [1 .. E] gexp, [E+1 .. 2E] gstart, [2E+1 .. 3E] gcnt, [3E+1 ..] order (np)
__global__ void k_xplan(const int* idx, int np, int E, int* plan) {
  __shared__ int cnt[512], off[512], gid[512];
  const int e = threadIdx.x;
  int c = 0;
  for (int p = 0; p < np; p++) c += idx[p] == e;
  cnt[e] = c;
  __syncthreads();
  if (e == 0) {
    int o = 0, g = 0;
    for (int i = 0; i < E; i++) { off[i] = o; o += cnt[i]; gid[i] = cnt[i] ? g++ : -1; }
    plan[0] = g;
  }
  __syncthreads();
  if (c) {
    const int g = gid[e];
    plan[1 + g] = e; plan[1 + E + g] = off[e]; plan[1 + 2 * E + g] = c;
    int* order = plan + 1 + 3 * E;
    int k = off[e];
    for (int p = 0; p < np; p++) if (idx[p] == e) order[k++] = p;
  }
}
// lane pf082s (21 Dec): k_xplan's plan from a shared-memory histogram and atomic placement (NC_XPLAN_PAR=1; launch with
// 1024 threads). k_xplan has each of E threads scan all np pairs twice (np = 20,480 at a 2048-row step: 4% of prefill).
// The groups, offsets and counts are the same; the pairs inside a group come in another order, which changes no value:
// every consumer computes each pair's row on its own (k_xmma: a row's mma sequence over K; k_xqmv_g: per pair) and
// writes it at the pair's own index.
__global__ void __launch_bounds__(1024) k_xplan_par(const int* idx, int np, int E, int* plan) {
  __shared__ int cnt[512], cur[512], gid[512];
  for (int e = threadIdx.x; e < E; e += blockDim.x) cnt[e] = 0;
  __syncthreads();
  for (int p = threadIdx.x; p < np; p += blockDim.x) atomicAdd(&cnt[idx[p]], 1);
  __syncthreads();
  if (threadIdx.x == 0) {
    int o = 0, g = 0;
    for (int i = 0; i < E; i++) { cur[i] = o; o += cnt[i]; gid[i] = cnt[i] ? g++ : -1; }
    plan[0] = g;
  }
  __syncthreads();
  for (int e = threadIdx.x; e < E; e += blockDim.x)
    if (cnt[e]) { const int g = gid[e]; plan[1 + g] = e; plan[1 + E + g] = cur[e]; plan[1 + 2 * E + g] = cnt[e]; }
  __syncthreads();
  int* order = plan + 1 + 3 * E;
  for (int p = threadIdx.x; p < np; p += blockDim.x) order[atomicAdd(&cur[idx[p]], 1)] = p;
}
__global__ void k_xqmv_g(const uint8_t* __restrict__ W, const uint8_t* __restrict__ Sc, const bf16* __restrict__ x, int ldx,
                         int xdiv, const int* plan, bf16* y, int N, int K, int E) {
  __shared__ float lut[16];
  const int g = blockIdx.y;
  if (g >= plan[0]) return;
  if (threadIdx.x < 16) lut[threadIdx.x] = kFp4[threadIdx.x];
  __syncthreads();
  const int n = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  if (n >= N) return;
  const int e = plan[1 + g], s0 = plan[1 + E + g], cnt = plan[1 + 2 * E + g];
  const int* order = plan + 1 + 3 * E + s0;
  const uint8_t* w = W + ((size_t)e * N + n) * (K / 2);
  const uint8_t* s = Sc + ((size_t)e * N + n) * (K / 32);
  for (int c0 = 0; c0 < cnt; c0 += 8) {
    const int m = min(8, cnt - c0);
    float acc[8];
    const bf16* xr[8];
#pragma unroll
    for (int j = 0; j < 8; j++) { acc[j] = 0; xr[j] = x + (size_t)(j < m ? order[c0 + j] / xdiv : 0) * ldx; }
    for (int gg = lane; gg < K / 32; gg += 32) {
      const uint4 wv = *(const uint4*)(w + gg * 16);
      const float sc = e8m0(s[gg]);
#pragma unroll
      for (int j = 0; j < 8; j++)
        if (j < m) acc[j] = fmaf(xq_part(wv, xr[j] + gg * 32, lut), sc, acc[j]);
    }
#pragma unroll
    for (int j = 0; j < 8; j++) {
      if (j >= m) break;
      const float v = wsum(acc[j]);
      if (lane == 0) y[(size_t)order[c0 + j] * N + n] = f2b(v);
    }
  }
}

// ---- routed experts for prefill rows on the tensor cores (NC_MOE_MMA, default on; lane nc-spark 18 Dec): pairs grouped by
// expert (k_xplan), tiles of 16 pairs x 128 outputs; MXFP4 weights dequantised to bf16 in shared memory (exact: an e2m1
// value times a power of two), activations bf16, mma.sync m16n8k16 with f32 accumulation. The same products as k_xqmv in
// another summation order (a reorder, not an approximation): KL-gated, not byte-identical.
// tiles: [0] count, then (group, first pair in the group) per tile, from k_xtiles
__global__ void k_xtiles(const int* plan, int E, int* tiles, int step) {
  if (threadIdx.x != 0) return;
  int n = 0;
  const int ng = plan[0];
  for (int g = 0; g < ng; g++)
    for (int r = 0; r < plan[1 + 2 * E + g]; r += step) { tiles[1 + 2 * n] = g; tiles[2 + 2 * n] = r; n++; }
  tiles[0] = n;
}
// k_relu2<true>'s arithmetic on one value (keep the two in step)
__device__ __forceinline__ bf16 relu2_rnd(bf16 x, float clamp) {
  float v = clamp * tanhf(b2f(x) / clamp);
  v = b2f(f2b(v));
  v = fmaxf(v, 0.f);
  return f2b(v * v);
}
template <bool ACT>
__device__ __forceinline__ bf16 xact(float acc, float clamp) { return ACT ? relu2_rnd(f2b(acc), clamp) : f2b(acc); }
__device__ __forceinline__ void mma16816(float* c, const uint32_t* a, const uint32_t* b) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
// grid (N / 128, max tiles); 128 threads = 4 warps, warp w covers outputs [w * 32, w * 32 + 32) of the block's 128
// MT (NC_XMMA_MT, lane ncopt 19 Dec): a tile carries up to 16 x MT pairs of one expert, so each dequantised weight
// slice in shared memory serves MT row groups (weight reads / MT); every row's mma sequence over K is unchanged
// ACT (pf082s, 22 Dec; NC_XMMA_ACT=1): the epilogue applies k_relu2<true>'s arithmetic to the bf16-rounded output (the same
// device code on the same value: bytes identical to the separate pass), so eh is written once and never re-read for it
template <int MT, bool ACT = false>
__global__ void __launch_bounds__(128) k_xmma(const uint8_t* __restrict__ W, const uint8_t* __restrict__ Sc,
                                              const bf16* __restrict__ x, int ldx, int xdiv, const int* plan,
                                              const int* tiles, bf16* y, int N, int K, int E, float clamp = 0.f) {
  constexpr int KB = 32, PAD = 8;
  __shared__ __align__(16) bf16 As[16 * MT][KB + PAD];
  __shared__ __align__(16) bf16 Bs[128][KB + PAD];
  __shared__ float lut[16];
  __shared__ int rows[16 * MT];
  const int t = blockIdx.y;
  if (t >= tiles[0]) return;
  const int g = tiles[1 + 2 * t], r0 = tiles[2 + 2 * t];
  const int e = plan[1 + g], s0 = plan[1 + E + g], cnt = plan[1 + 2 * E + g];
  const int* order = plan + 1 + 3 * E + s0;
  const int m = min(16 * MT, cnt - r0), n0 = blockIdx.x * 128, tid = threadIdx.x, lane = tid & 31, wp = tid >> 5;
  if (tid < 16) lut[tid] = kFp4[tid];
  for (int i = tid; i < 16 * MT; i += 128) rows[i] = i < m ? order[r0 + i] : -1;
  __syncthreads();
  float c[MT][4][4];
#pragma unroll
  for (int u = 0; u < MT; u++) for (int j = 0; j < 4; j++) for (int q = 0; q < 4; q++) c[u][j][q] = 0;
  const uint8_t* wbase = W + ((size_t)e * N + n0) * (K / 2);
  const uint8_t* sbase = Sc + ((size_t)e * N + n0) * (K / 32);
  // the next K slice's weights, scale and activations are loaded into registers while this slice's mma runs (lane ncopt,
  // 19 Dec: the same values and arithmetic, only the load schedule changes)
  constexpr int NA = (64 * MT + 127) / 128;
  auto lda = [&](int k0, uint4* av) {
#pragma unroll
    for (int u = 0; u < NA; u++) {
      const int i = tid + u * 128;
      av[u] = make_uint4(0, 0, 0, 0);
      if (i < 64 * MT) { const int r = i >> 2, q = i & 3; if (rows[r] >= 0) av[u] = *(const uint4*)(x + (size_t)(rows[r] / xdiv) * ldx + k0 + q * 8); }
    }
  };
  uint4 av[NA], wv = *(const uint4*)(wbase + (size_t)tid * (K / 2));
  float sc = e8m0(sbase[(size_t)tid * (K / 32)]);
  lda(0, av);
  for (int k0 = 0; k0 < K; k0 += KB) {
    // A: 16 x MT rows x 32 bf16 (zero rows past m)
#pragma unroll
    for (int u = 0; u < NA; u++) {
      const int i = tid + u * 128;
      if (i < 64 * MT) *(uint4*)&As[i >> 2][(i & 3) * 8] = av[u];
    }
    // B: 128 outputs x 32 k: thread tid dequantises output row tid (16 packed bytes + one E8M0 scale)
    {
      const uint8_t* wb = (const uint8_t*)&wv;
      __align__(16) bf16 tmp[32];
#pragma unroll
      for (int b = 0; b < 16; b++) { tmp[2 * b] = f2b(lut[wb[b] & 15] * sc); tmp[2 * b + 1] = f2b(lut[wb[b] >> 4] * sc); }
#pragma unroll
      for (int q = 0; q < 4; q++) *(uint4*)&Bs[tid][q * 8] = *(const uint4*)&tmp[q * 8];
    }
    if (k0 + KB < K) {
      wv = *(const uint4*)(wbase + (size_t)tid * (K / 2) + (k0 + KB) / 2);
      sc = e8m0(sbase[(size_t)tid * (K / 32) + (k0 + KB) / 32]);
      lda(k0 + KB, av);
    }
    __syncthreads();
#pragma unroll
    for (int kk = 0; kk < KB; kk += 16) {
      const int gr = lane >> 2, gc = (lane & 3) * 2;
      uint32_t b[4][2];
#pragma unroll
      for (int j = 0; j < 4; j++) {
        const int n = wp * 32 + j * 8 + gr;
        b[j][0] = *(const uint32_t*)&Bs[n][kk + gc];
        b[j][1] = *(const uint32_t*)&Bs[n][kk + gc + 8];
      }
#pragma unroll
      for (int u = 0; u < MT; u++) {
        if (u * 16 >= m) break;
        uint32_t a[4];
        a[0] = *(const uint32_t*)&As[u * 16 + gr][kk + gc];
        a[1] = *(const uint32_t*)&As[u * 16 + gr + 8][kk + gc];
        a[2] = *(const uint32_t*)&As[u * 16 + gr][kk + gc + 8];
        a[3] = *(const uint32_t*)&As[u * 16 + gr + 8][kk + gc + 8];
#pragma unroll
        for (int j = 0; j < 4; j++) mma16816(c[u][j], a, b[j]);
      }
    }
    __syncthreads();
  }
  const int gr = lane >> 2, gc = (lane & 3) * 2;
#pragma unroll
  for (int u = 0; u < MT; u++)
#pragma unroll
    for (int j = 0; j < 4; j++) {
      const int n = n0 + wp * 32 + j * 8 + gc, r = u * 16 + gr;
      if (r < m) { bf16* o = y + (size_t)rows[r] * N + n; o[0] = xact<ACT>(c[u][j][0], clamp); o[1] = xact<ACT>(c[u][j][1], clamp); }
      if (r + 8 < m) { bf16* o = y + (size_t)rows[r + 8] * N + n; o[0] = xact<ACT>(c[u][j][2], clamp); o[1] = xact<ACT>(c[u][j][3], clamp); }
    }
}

// ---- routed combine: r = bf16(sum_j wt ye); out = w rmsnorm(r); grid T x 256
__global__ void k_moe_comb(const bf16* Ye, const float* wt, const bf16* w, bf16* Y, int L, int K, float eps) {
  __shared__ float red[8];
  const int t = blockIdx.x;
  float v[4];
  float ss = 0;
  int n = 0;
  for (int d = threadIdx.x; d < L; d += 256, n++) {
    float acc = 0;
    for (int j = 0; j < K; j++) acc = fmaf(wt[(size_t)t * K + j], b2f(Ye[((size_t)t * K + j) * L + d]), acc);
    acc = b2f(f2b(acc));
    v[n] = acc;
    ss = fmaf(acc, acc, ss);
  }
  const float rs = rsqrtf(bsum<8>(ss, red) / L + eps);
  n = 0;
  for (int d = threadIdx.x; d < L; d += 256, n++) Y[(size_t)t * L + d] = f2b(b2f(w[d]) * (v[n] * rs));
}

// ---- DSA lightning indexer
__global__ void k_layernorm(const bf16* X, const bf16* w, const bf16* b, bf16* Y, int D, float eps) {
  __shared__ float red[8];
  const int t = blockIdx.x;
  const bf16* x = X + (size_t)t * D;
  float s = 0;
  for (int d = threadIdx.x; d < D; d += 256) s += b2f(x[d]);
  const float mean = bsum<8>(s, red) / D;
  float v = 0;
  for (int d = threadIdx.x; d < D; d += 256) { const float c = b2f(x[d]) - mean; v = fmaf(c, c, v); }
  const float rs = rsqrtf(bsum<8>(v, red) / D + eps);
  for (int d = threadIdx.x; d < D; d += 256) Y[(size_t)t * D + d] = f2b((b2f(x[d]) - mean) * rs * b2f(w[d]) + b2f(b[d]));
}
// indexer keys: LayerNorm(128) of KW[t][0..127] -> K[slot][pos][128]: f32 (Q 0), bf16 (1), int8 + a scale per position
// (2: absmax / 127, round half to even; the Mac's nc_ix_k_q8); grid T x 128
template <int Q>
__global__ void k_ix_k(const bf16* KW, const bf16* w, const bf16* b, void* K, int ctx, int ldk, const int4* rt, float* KS) {
  __shared__ float red[4], rm[4];
  const int t = blockIdx.x, d = threadIdx.x;
  const float x = b2f(KW[(size_t)t * ldk + d]);
  const float mean = bsum<4>(x, red) / 128.f;
  const float c = x - mean;
  const float rs = rsqrtf(bsum<4>(c * c, red) / 128.f + 1e-6f);
  const float y = c * rs * b2f(w[d]) + b2f(b[d]);
  const size_t row = (size_t)rt[t].x * ctx + rt[t].y;
  if (Q == 0) ((float*)K)[row * 128 + d] = y;
  else if (Q == 1) ((bf16*)K)[row * 128 + d] = f2b(y);
  else {
    float m = fabsf(y);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if ((d & 31) == 0) rm[d >> 5] = m;
    __syncthreads();
    const float am = fmaxf(fmaxf(rm[0], rm[1]), fmaxf(rm[2], rm[3]));
    const float sc = am > 0 ? am / 127.f : 1.f;
    ((int8_t*)K)[row * 128 + d] = (int8_t)rintf(y / sc);
    if (d == 0) KS[row] = sc;
  }
}
// scores[t][s] = sum_h wscale KW[t][128 + h] relu(q_h . k_s); grid (ceil(nmax/8), T) x 256: a warp per key
template <int Q>
__global__ void k_ix_score(const bf16* Qx, const bf16* KW, const void* K, float* Sc, int ctx, int ldq, int ldk, float wscale,
                           const int4* rt, const float* KS) {
  const int t = blockIdx.y, lane = threadIdx.x & 31, s = blockIdx.x * 8 + (threadIdx.x >> 5), n = rt[t].y + 1;
  if (s >= n) return;
  const size_t kr = (size_t)rt[t].x * ctx + s;
  float4 kv;
  if (Q == 0) kv = *(const float4*)((const float*)K + kr * 128 + lane * 4);
  else if (Q == 1) { const bf16* k = (const bf16*)K + kr * 128 + lane * 4; kv = make_float4(b2f(k[0]), b2f(k[1]), b2f(k[2]), b2f(k[3])); }
  else {
    const int8_t* k = (const int8_t*)K + kr * 128 + lane * 4;
    const float sc = KS[kr];
    kv = make_float4(float(k[0]) * sc, float(k[1]) * sc, float(k[2]) * sc, float(k[3]) * sc);
  }
  float score = 0;
  for (int h = 0; h < 4; h++) {
    const bf16* q = Qx + (size_t)t * ldq + h * 128 + lane * 4;
    const float d = wsum(b2f(q[0]) * kv.x + b2f(q[1]) * kv.y + b2f(q[2]) * kv.z + b2f(q[3]) * kv.w);
    score = fmaf(b2f(KW[(size_t)t * ldk + 128 + h]) * wscale, fmaxf(d, 0.f), score);
  }
  if (lane == 0) Sc[(size_t)t * ctx + s] = score;
}
// the same scores, tiled (NC_IX_TILE=1, default): a block takes 16 query rows x 64 keys, the rows' queries in shared
// memory, so each indexer key is read once per 16 rows instead of once per row (k_ix_score read ~26 GB per layer per
// 512-row chunk at 100k keys). Per (row, key) k_ix_score's expression; whether the compiler contracts it the same way
// is checked by bytes (NC_IX_TILE, off by default). grid (ceil(nmax / 64), ceil(T / 16)) x 256
template <int Q>
__global__ void __launch_bounds__(256) k_ix_score_t(const bf16* Qx, const bf16* KW, const void* K, float* Sc, int T, int ctx,
                                                    int ldq, int ldk, float wscale, const int4* rt, const float* KS) {
  __shared__ float qs[16][512];
  __shared__ float ws[16][4];
  __shared__ int npos[16], slot[16];
  const int r0 = blockIdx.y * 16, lane = threadIdx.x & 31, wp = threadIdx.x >> 5;
  for (int i = threadIdx.x; i < 16 * 512; i += 256) {
    const int r = i / 512, c = i % 512;
    qs[r][c] = r0 + r < T ? b2f(Qx[(size_t)(r0 + r) * ldq + c]) : 0.f;
  }
  if (threadIdx.x < 64) {
    const int r = threadIdx.x / 4, h = threadIdx.x % 4;
    ws[r][h] = r0 + r < T ? b2f(KW[(size_t)(r0 + r) * ldk + 128 + h]) * wscale : 0.f;
  }
  if (threadIdx.x < 16) {
    const int r = threadIdx.x;
    npos[r] = r0 + r < T ? rt[r0 + r].y + 1 : 0;
    slot[r] = r0 + r < T ? rt[r0 + r].x : 0;
  }
  __syncthreads();
  for (int ks = wp; ks < 64; ks += 8) {
    const int s = blockIdx.x * 64 + ks;
    int cached_slot = -1;
    float4 kv = make_float4(0, 0, 0, 0);
    for (int r = 0; r < 16; r++) {
      if (s >= npos[r]) continue;
      if (slot[r] != cached_slot) {  // rows of one sequence share a slot: load the key once
        cached_slot = slot[r];
        const size_t kr = (size_t)slot[r] * ctx + s;
        if (Q == 0) kv = *(const float4*)((const float*)K + kr * 128 + lane * 4);
        else if (Q == 1) { const bf16* k = (const bf16*)K + kr * 128 + lane * 4; kv = make_float4(b2f(k[0]), b2f(k[1]), b2f(k[2]), b2f(k[3])); }
        else {
          const int8_t* k = (const int8_t*)K + kr * 128 + lane * 4;
          const float sc = KS[kr];
          kv = make_float4(float(k[0]) * sc, float(k[1]) * sc, float(k[2]) * sc, float(k[3]) * sc);
        }
      }
      float score = 0;
      for (int h = 0; h < 4; h++) {
        const float* q = &qs[r][h * 128 + lane * 4];
        // k_ix_score's arithmetic as nvcc 13.5 compiles it (its SASS, lane ncopt 19 Dec): FMUL q1 ky, then FFMA q0 kx,
        // q2 kz, q3 kw, spelled out so this kernel cannot contract differently
        const float d = wsum(__fmaf_rn(q[3], kv.w, __fmaf_rn(q[2], kv.z, __fmaf_rn(q[0], kv.x, __fmul_rn(q[1], kv.y)))));
        score = fmaf(ws[r][h], fmaxf(d, 0.f), score);
      }
      if (lane == 0) Sc[(size_t)(r0 + r) * ctx + s] = score;
    }
  }
}
// lane pf082s (21 Dec): k_ix_score_t's scores without warp shuffles (NC_IX_SIMT=1, f32 indexer keys). k_ix_score_t spends
// 5 shuffles per (row, key, head) on wsum. Here one thread owns one key and four rows: it forms the same 32 lane
// partials (lane l's FMUL / FFMA chain over elements 4l .. 4l+3) and adds them in wsum's tree, which for every lane is
// the xor butterfly 16, 8, 4, 2, 1: leaves visited in bit-reversed order, a pending sum combined whenever the visit
// count's low bits complete a subtree. Float addition is commutative, so the same tree gives the same bits.
// A block takes 16 rows x 64 keys of one slot; a block whose rows span two slots runs k_ix_score_t's body.
constexpr int IXS_KLD = 132;  // padded floats per key row in shared memory (conflict-free LDS.128 across 8 threads)
constexpr size_t IXS_SMEM = (16 * 512 + 64 * IXS_KLD) * 4;
__device__ __forceinline__ int rev5(int j) { return __brev(j) >> 27; }
__global__ void __launch_bounds__(256) k_ix_score_s(const bf16* Qx, const bf16* KW, const float* K, float* Sc, int T, int ctx,
                                                    int ldq, int ldk, float wscale, const int4* rt) {
  extern __shared__ __align__(16) float ism[];
  float (*qs)[512] = (float (*)[512])ism;
  float* ks_ = ism + 16 * 512;
  __shared__ float ws[16][4];
  __shared__ int npos[16], slot[16], same;
  const int r0 = blockIdx.y * 16, tid = threadIdx.x, lane = tid & 31, wp = tid >> 5;
  for (int i = tid; i < 16 * 512; i += 256) {
    const int r = i / 512, c = i % 512;
    qs[r][c] = r0 + r < T ? b2f(Qx[(size_t)(r0 + r) * ldq + c]) : 0.f;
  }
  if (tid < 64) {
    const int r = tid / 4, h = tid % 4;
    ws[r][h] = r0 + r < T ? b2f(KW[(size_t)(r0 + r) * ldk + 128 + h]) * wscale : 0.f;
  }
  if (tid < 16) {
    npos[tid] = r0 + tid < T ? rt[r0 + tid].y + 1 : 0;
    slot[tid] = r0 + tid < T ? rt[r0 + tid].x : -1;
  }
  __syncthreads();
  if (tid == 0) {
    int sl = -1, ok = 1;
    for (int r = 0; r < 16; r++) if (slot[r] >= 0) { if (sl < 0) sl = slot[r]; else if (slot[r] != sl) ok = 0; }
    same = ok ? sl : -2;
  }
  __syncthreads();
  const int sl = same;
  if (sl == -1) return;  // no rows
  const int s0 = blockIdx.x * 64;
  if (sl == -2) {  // rows of two sequences: k_ix_score_t's per-row path (same expressions)
    for (int kk = wp; kk < 64; kk += 8) {
      const int s = s0 + kk;
      for (int r = 0; r < 16; r++) {
        if (s >= npos[r]) continue;
        const float4 kv = *(const float4*)(K + ((size_t)slot[r] * ctx + s) * 128 + lane * 4);
        float score = 0;
        for (int h = 0; h < 4; h++) {
          const float* q = &qs[r][h * 128 + lane * 4];
          const float d = wsum(__fmaf_rn(q[3], kv.w, __fmaf_rn(q[2], kv.z, __fmaf_rn(q[0], kv.x, __fmul_rn(q[1], kv.y)))));
          score = fmaf(ws[r][h], fmaxf(d, 0.f), score);
        }
        if (lane == 0) Sc[(size_t)(r0 + r) * ctx + s] = score;
      }
    }
    return;
  }
  int nmax = 0;
  for (int r = 0; r < 16; r++) nmax = max(nmax, npos[r]);
  for (int i = tid; i < 64 * 32; i += 256) {  // the slot's keys s0 .. s0 + 63 (zeros past the longest row)
    const int kk = i / 32, c = i % 32, s = s0 + kk;
    float4 v = make_float4(0, 0, 0, 0);
    if (s < nmax) v = *(const float4*)(K + ((size_t)sl * ctx + s) * 128 + c * 4);
    *(float4*)&ks_[kk * IXS_KLD + c * 4] = v;
  }
  __syncthreads();
  const int kk = (wp & 1) * 32 + lane, s = s0 + kk, rb = (wp >> 1) * 4;  // this thread: key kk, rows rb .. rb + 3
  const float* kp = &ks_[kk * IXS_KLD];
  float st[4][4][5], cur[4][4];  // per (row, head): pending subtree sums by level, the running leaf pair
#pragma unroll 1
  for (int j = 0; j < 32; j++) {
    const int l = rev5(j);
    const float4 kv = *(const float4*)(kp + l * 4);
#pragma unroll
    for (int r = 0; r < 4; r++)
#pragma unroll
      for (int h = 0; h < 4; h++) {
        const float4 q = *(const float4*)&qs[rb + r][h * 128 + l * 4];
        float v = __fmaf_rn(q.w, kv.w, __fmaf_rn(q.z, kv.z, __fmaf_rn(q.x, kv.x, __fmul_rn(q.y, kv.y))));
        // combine with completed subtrees: level b holds the sum of the previous 2^b leaves when bit b of j is set
#pragma unroll
        for (int b = 0; b < 5; b++) {
          if (!((j >> b) & 1)) { st[r][h][b] = v; break; }
          v = st[r][h][b] + v;
          if (b == 4) cur[r][h] = v;
        }
      }
  }
#pragma unroll
  for (int r = 0; r < 4; r++) {
    float score = 0;
#pragma unroll
    for (int h = 0; h < 4; h++) score = fmaf(ws[rb + r][h], fmaxf(cur[r][h], 0.f), score);
    if (s < npos[rb + r]) Sc[(size_t)(r0 + rb + r) * ctx + s] = score;
  }
}
// lane pf082s (22 Dec): k_ix_score_t's scores by transpose-reduction (NC_IX_TR=1, f32 indexer keys). wsum reduces one
// (row, key, head) per warp with 5 shuffles. Here a warp holds 32 keys' lane partials at once (lane l: the FMUL / FFMA
// chain over elements 4l .. 4l+3, k_ix_score_t's expression) and halves them with xor offsets 16, 8, 4, 2, 1: at offset
// o each lane keeps half of its outputs and adds the partner lane's (l ^ o) partials of the same outputs, so every key's
// sum pairs lanes exactly as wsum's butterfly does (bit 4 first). 31 shuffles per 32 keys instead of 160. After the last
// step lane l holds key kperm(l). Same block tile as k_ix_score_t (16 rows x 64 keys); a block whose rows span two
// slots runs the per-row path.
__device__ __forceinline__ void ix_treduce(float (&a)[32], int lane) {
#pragma unroll
  for (int o = 16; o >= 1; o >>= 1) {
    const bool up = lane & o;
#pragma unroll
    for (int i = 0; i < o; i++) {
      const float send = up ? a[i] : a[i + o], keep = up ? a[i + o] : a[i];
      a[i] = keep + __shfl_xor_sync(0xffffffffu, send, o);
    }
  }
}
// the output index lane l holds after ix_treduce: at offset o the lane with bit o set keeps the upper half
__device__ __forceinline__ int ix_kperm(int lane) {
  int idx = 0;
#pragma unroll
  for (int o = 16, w = 16; o >= 1; o >>= 1, w >>= 1) if (lane & o) idx += w;
  return idx;
}
constexpr int IXT_KLD = 132;
constexpr size_t IXT_SMEM = (16 * 512 + 64 * IXT_KLD) * 4;
__global__ void __launch_bounds__(256) k_ix_score_x(const bf16* Qx, const bf16* KW, const float* K, float* Sc, int T, int ctx,
                                                    int ldq, int ldk, float wscale, const int4* rt) {
  extern __shared__ __align__(16) float ism2[];
  float (*qs)[512] = (float (*)[512])ism2;
  float* ks_ = ism2 + 16 * 512;
  __shared__ float ws[16][4];
  __shared__ int npos[16], slot[16], same;
  const int r0 = blockIdx.y * 16, tid = threadIdx.x, lane = tid & 31, wp = tid >> 5;
  for (int i = tid; i < 16 * 512; i += 256) {
    const int r = i / 512, c = i % 512;
    qs[r][c] = r0 + r < T ? b2f(Qx[(size_t)(r0 + r) * ldq + c]) : 0.f;
  }
  if (tid < 64) {
    const int r = tid / 4, h = tid % 4;
    ws[r][h] = r0 + r < T ? b2f(KW[(size_t)(r0 + r) * ldk + 128 + h]) * wscale : 0.f;
  }
  if (tid < 16) {
    npos[tid] = r0 + tid < T ? rt[r0 + tid].y + 1 : 0;
    slot[tid] = r0 + tid < T ? rt[r0 + tid].x : -1;
  }
  __syncthreads();
  if (tid == 0) {
    int sl = -1, ok = 1;
    for (int r = 0; r < 16; r++) if (slot[r] >= 0) { if (sl < 0) sl = slot[r]; else if (slot[r] != sl) ok = 0; }
    same = ok ? sl : -2;
  }
  __syncthreads();
  const int sl = same;
  if (sl == -1) return;
  const int s0 = blockIdx.x * 64;
  if (sl == -2) {
    for (int kk = wp; kk < 64; kk += 8) {
      const int s = s0 + kk;
      for (int r = 0; r < 16; r++) {
        if (s >= npos[r]) continue;
        const float4 kv = *(const float4*)(K + ((size_t)slot[r] * ctx + s) * 128 + lane * 4);
        float score = 0;
        for (int h = 0; h < 4; h++) {
          const float* q = &qs[r][h * 128 + lane * 4];
          const float d = wsum(__fmaf_rn(q[3], kv.w, __fmaf_rn(q[2], kv.z, __fmaf_rn(q[0], kv.x, __fmul_rn(q[1], kv.y)))));
          score = fmaf(ws[r][h], fmaxf(d, 0.f), score);
        }
        if (lane == 0) Sc[(size_t)(r0 + r) * ctx + s] = score;
      }
    }
    return;
  }
  int nmax = 0;
  for (int r = 0; r < 16; r++) nmax = max(nmax, npos[r]);
  if (s0 >= nmax) return;
  for (int i = tid; i < 64 * 32; i += 256) {
    const int kk = i / 32, c = i % 32, s = s0 + kk;
    float4 v = make_float4(0, 0, 0, 0);
    if (s < nmax) v = *(const float4*)(K + ((size_t)sl * ctx + s) * 128 + c * 4);
    *(float4*)&ks_[kk * IXT_KLD + c * 4] = v;
  }
  __syncthreads();
  const int kb = (wp & 1) * 32, rb = (wp >> 1) * 4, mine = kb + ix_kperm(lane), s = s0 + mine;
#pragma unroll 1
  for (int r = rb; r < rb + 4; r++) {
    if (s0 + kb >= npos[r]) continue;  // warp-uniform: none of this warp's keys is in the row's range
    float score = 0;
#pragma unroll 1
    for (int h = 0; h < 4; h++) {
      const float4 q = *(const float4*)&qs[r][h * 128 + lane * 4];
      float a[32];
#pragma unroll
      for (int o = 0; o < 32; o++) {
        const float4 kv = *(const float4*)&ks_[(kb + o) * IXT_KLD + lane * 4];
        a[o] = __fmaf_rn(q.w, kv.w, __fmaf_rn(q.z, kv.z, __fmaf_rn(q.x, kv.x, __fmul_rn(q.y, kv.y))));
      }
      ix_treduce(a, lane);
      score = fmaf(ws[r][h], fmaxf(a[0], 0.f), score);
    }
    if (s < npos[r]) Sc[(size_t)(r0 + r) * ctx + s] = score;
  }
}
__device__ __forceinline__ uint32_t ord_key(float f) {
  const uint32_t u = __float_as_uint(f);
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
// per row: the topk largest scores (ties: lower key), listed in ascending key order; grid T x 1024
template <bool RADIX>
__global__ void __launch_bounds__(1024) k_ix_topk(const float* Sc, int* idx, int* cnt, int topk, int ctx, const int4* rt) {
  __shared__ uint32_t red[32], scan_gt[1024], scan_eq[1024];
  const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
  const int n = rt[t].y + 1;
  int* out = idx + (size_t)t * topk;
  if (n <= topk) {
    for (int s = tid; s < n; s += 1024) out[s] = s;
    if (tid == 0) cnt[t] = n;
    return;
  }
  const float* sc = Sc + (size_t)t * ctx;
  uint32_t th = 0;
  if (RADIX) {
    // the same threshold (the topk-th largest key, which is what the bit bisection finds) by an 8-bit radix select:
    // 4 passes over the row instead of 32 (lane ncopt, 19 Dec); per-warp histograms, then a fixed-order scan
    __shared__ uint32_t hist[32][256];
    __shared__ uint32_t sel[2];
    uint32_t prefix = 0, mask = 0, need = (uint32_t)topk;
    for (int shift = 24; shift >= 0; shift -= 8) {
      for (int i = lane; i < 256; i += 32) hist[w][i] = 0;
      __syncthreads();
      for (int s = tid; s < n; s += 1024) {
        const uint32_t k = ord_key(sc[s]);
        if ((k & mask) == prefix) atomicAdd(&hist[w][(k >> shift) & 255], 1u);
      }
      __syncthreads();
      if (tid < 256) { uint32_t c = 0; for (int i = 0; i < 32; i++) c += hist[i][tid]; hist[0][tid] = c; }
      __syncthreads();
      if (tid == 0) {
        uint32_t c = 0;
        int d = 255;
        for (; d > 0; d--) { if (c + hist[0][d] >= need) break; c += hist[0][d]; }
        sel[0] = (uint32_t)d; sel[1] = need - c;
      }
      __syncthreads();
      prefix |= sel[0] << shift; mask |= 255u << shift; need = sel[1];
      __syncthreads();
    }
    th = prefix;
  } else
  for (int bit = 31; bit >= 0; bit--) {
    const uint32_t cand = th | (1u << bit);
    uint32_t c = 0;
    for (int s = tid; s < n; s += 1024) c += ord_key(sc[s]) >= cand;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) c += __shfl_xor_sync(0xffffffffu, c, o);
    if (lane == 0) red[w] = c;
    __syncthreads();
    uint32_t tot = 0;
    for (int i = 0; i < 32; i++) tot += red[i];
    __syncthreads();
    if (tot >= (uint32_t)topk) th = cand;
  }
  const int chunk = (n + 1023) / 1024, s0 = tid * chunk, s1 = min(n, s0 + chunk);
  uint32_t gt = 0, eq = 0;
  for (int s = s0; s < s1; s++) { const uint32_t k = ord_key(sc[s]); gt += k > th; eq += k == th; }
  scan_gt[tid] = gt; scan_eq[tid] = eq;
  __syncthreads();
  if (tid == 0) {
    uint32_t g = 0, e = 0;
    for (int i = 0; i < 1024; i++) { const uint32_t a1 = scan_gt[i], b1 = scan_eq[i]; scan_gt[i] = g; scan_eq[i] = e; g += a1; e += b1; }
    red[0] = g;
  }
  __syncthreads();
  const uint32_t need_eq = (uint32_t)topk - red[0];
  uint32_t g = scan_gt[tid], e = scan_eq[tid];
  for (int s = s0; s < s1; s++) {
    const uint32_t k = ord_key(sc[s]);
    if (k > th) { out[g + min(e, need_eq)] = s; g++; }
    else if (k == th) { if (e < need_eq) out[g + e] = s; e++; }
  }
  if (tid == 0) cnt[t] = topk;
}

__global__ void k_gather_rows(const bf16* X, const int* rows, bf16* Y, int D) {
  const int d = blockIdx.x * blockDim.x + threadIdx.x;
  if (d < D) Y[(size_t)blockIdx.y * D + d] = X[(size_t)rows[blockIdx.y] * D + d];
}
// RMS norm rows -> bf16 Y[t * ldy + d]; SRC 0 bf16 X, 1 f32 X, 2 embedding row tok[t]. grid T x 256
template <int SRC>
__global__ void k_rms(const void* Xv, const bf16* w, bf16* Y, int D, int ldx, int ldy, float eps, const int* tok) {
  __shared__ float red[8];
  const int t = blockIdx.x;
  float v[16];
  float ss = 0;
  int n = 0;
  for (int d = threadIdx.x; d < D; d += 256, n++) {
    float x;
    if (SRC == 0) x = b2f(((const bf16*)Xv)[(size_t)t * ldx + d]);
    else if (SRC == 1) x = ((const float*)Xv)[(size_t)t * ldx + d];
    else x = b2f(((const bf16*)Xv)[(size_t)tok[t] * D + d]);
    v[n] = x;
    ss = fmaf(x, x, ss);
  }
  const float rs = rsqrtf(bsum<8>(ss, red) / D + eps);
  n = 0;
  for (int d = threadIdx.x; d < D; d += 256, n++) Y[(size_t)t * ldy + d] = f2b(b2f(w[d]) * (v[n] * rs));
}
// R = (add ? R : 0) + U0 + (n_upd > 1 ? U1 : 0)
__global__ void k_resid(float* R, const bf16* U0, const bf16* U1, int n, int add, int nupd) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  float u = b2f(U0[i]);
  if (nupd > 1) u += b2f(U1[i]);
  R[i] = add ? R[i] + u : u;
}

static inline void kcheck(const char* w) {
  static const bool sync = getenv("NC_SYNC") && atoi(getenv("NC_SYNC"));
  cudaError_t e = cudaGetLastError();
  if (e == cudaSuccess && sync) e = cudaDeviceSynchronize();
  if (e != cudaSuccess) DIE("nemochonk: %s: %s", w, cudaGetErrorString(e));
}

// ------------------------------------------------------------------------------------------------------------- config
Config::Config(const JVal& p) {
  auto gi = [&](const JVal& o, const char* k, int& v) { if (o.has(k)) v = (int)o[k].n; };
  auto gf = [&](const JVal& o, const char* k, float& v) { if (o.has(k)) v = (float)o[k].n; };
  gi(p, "dim", D); gi(p, "n_layers", L); gi(p, "n_heads", H); gi(p, "head_dim", Dh); gi(p, "vocab_size", V);
  gi(p, "hidden_dim", Fd); gf(p, "norm_eps", eps); gf(p, "squared_relu_tanh_clamp_scale", clamp);
  const auto& g = p["gdp"];
  gi(g, "n_qk_heads", gH); gi(g, "qk_head_dim", dk); gi(g, "v_head_dim", dv); gi(g, "num_householder", NH);
  gi(g, "conv_kernel_size", conv);
  const auto& m = p["moe"];
  gi(m, "num_experts", E); gi(m, "num_experts_per_tok", K); gi(m, "expert_hidden_dim", Fe);
  gi(m, "expert_latent_dim", Lat); gf(m, "routed_scale", rscale);
  gi(p["dsa"], "topk", topk);
  gf(p["residual"]["wide_residual"]["retention"], "max_forget", max_forget);
  pattern = p["pattern"].s.empty() ? p["hybrid_layer_pattern"].s : p["pattern"].s;
  auto bad = [&](const char* w) { DIE("nemochonk: unsupported config: %s", w); };
  if ((int)pattern.size() != L) bad("pattern length != n_layers");
  for (int i = 0; i < L;) {
    Block b{pattern[i], 0, i, -1};
    if (b.mixer != 'M' && b.mixer != '*') bad("pattern: a block must start with M or *");
    if (i + 1 < L && (pattern[i + 1] == '-' || pattern[i + 1] == 'E')) { b.ffn = pattern[i + 1]; b.fi = b.ffn == 'E' ? i : i + 1; i += 2; }
    else i += 1;
    blocks.push_back(b);
  }
  if (dk != 128 || dv != 64 || NH != 3 || conv != 4 || Dh != 256 || p["n_kv_heads"].n != 1 || K > 16 || E != 512 || D > 4096)
    bad("shape (dk 128, dv 64, 3 Householder steps, conv 4, Dh 256, 1 KV head, top-k <= 16, 512 experts, D <= 4096)");
  if (m["renorm_strategy"].s != "NORMALIZED_SIGMOID" || m["router_bias_space"].s != "score") bad("routing");
  if (p["nope"].s != "nope") bad("RoPE");
  if (p["gdp"]["decay"]["lower_bound"].t != JVal::NUL) bad("decay lower bound");
  if (p["ffn_type"].s != "squared_relu") bad("ffn_type");
}

// ---------------------------------------------------------------------------------------------------------- loading
static float hsigm(float x) { return 1.f / (1.f + std::exp(-x)); }
static std::vector<float> host_f32(const STensor& s) {
  std::vector<float> v;
  if (s.dtype == "F32") { v.resize(s.bytes / 4); memcpy(v.data(), s.data, s.bytes); }
  else if (s.dtype == "BF16") {
    v.resize(s.bytes / 2);
    for (size_t i = 0; i < v.size(); i++) { uint32_t u = (uint32_t)((const uint16_t*)s.data)[i] << 16; memcpy(&v[i], &u, 4); }
  } else DIE("nemochonk: dtype %s", s.dtype.c_str());
  return v;
}
// upload tensors (concatenated, in order) to one device buffer; stream 0, synchronous (load gotcha)
void* Model::up(const SafeTensors& ts, const std::vector<std::string>& names, size_t* rows, size_t pad_bytes) {
  size_t bytes = 0, r = 0;
  for (auto& n : names) { bytes += ts.get(n).bytes; r += ts.get(n).shape[0]; }
  uint8_t* d = dalloc<uint8_t>(bytes + pad_bytes);
  size_t off = 0;
  for (auto& n : names) {
    const STensor& s = ts.get(n);
    CK(cudaMemcpy(d + off, s.data, s.bytes, cudaMemcpyHostToDevice));
    ts.release(s);
    off += s.bytes;
  }
  if (pad_bytes) CK(cudaMemset(d + off, 0, pad_bytes));
  weight_bytes += bytes;
  if (rows) *rows = r;
  return d;
}
float* Model::upf(const SafeTensors& ts, const std::string& n) {
  auto v = host_f32(ts.get(n));
  float* d = dalloc<float>(v.size());
  CK(cudaMemcpy(d, v.data(), v.size() * 4, cudaMemcpyHostToDevice));
  weight_bytes += v.size() * 4;
  return d;
}
Model::Conn Model::conn(const SafeTensors& ts, const std::string& p, bool write) {
  Conn c{};
  auto r = host_f32(ts.get(p + ".reader.read_logit"));
  for (int s = 0; s < 3; s++) c.r[s] = hsigm(r[s]);
  if (write) {
    auto w = host_f32(ts.get(p + ".writer.write_logit"));
    auto k = host_f32(ts.get(p + ".writer.discount.retention_logit"));
    for (int s = 0; s < 3; s++) { c.w[s] = 2.f * hsigm(w[s]); c.k[s] = 1.f - cfg.max_forget * hsigm(-k[s]); }
  }
  return c;
}

static std::vector<std::string> ckpt_files(const std::string& dir) {
  std::vector<std::string> files;
  std::ifstream ix(dir + "/consolidated.safetensors.index.json");
  if (ix) {
    std::stringstream ss; ss << ix.rdbuf();
    const std::string txt = ss.str();
    JVal v = JParse(txt).parse();
    std::map<std::string, int> seen;
    for (auto& kv : v["weight_map"].o) if (!seen[kv.second.s]++) files.push_back(dir + "/" + kv.second.s);
  } else files.push_back(dir + "/consolidated.safetensors");
  return files;
}
// Unified memory: the checkpoint's page cache competes with every later cudaMalloc (the front end's vision tower got
// CUDA OOM with 61 GiB "available", 59 GiB of it this file's cache: 18 Dec). Drop it once uploaded, as fn_model does.
static void drop_page_cache(const std::vector<std::string>& files) {
  for (auto& f : files) {
    const int fd = ::open(f.c_str(), O_RDONLY);
    if (fd >= 0) { posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED); ::close(fd); }
  }
}

Model::Model(const std::string& dir, const JVal& params, int max_tokens_, int n_slots_, int max_ctx_, int max_out_, bool with_mtp)
    : cfg(params), max_tokens(max_tokens_), n_slots(n_slots_), max_ctx((max_ctx_ + 31) / 32 * 32), max_out(max_out_),
      max_seqs(n_slots_) {
  CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
  CK(cudaEventCreate(&ev0));
  CK(cudaEventCreate(&ev1));
  const std::vector<std::string> files = ckpt_files(dir);
  {
    SafeTensors ts;
    for (auto& f : files) ts.open(f);
    load_all(ts);
    if (with_mtp) load_mtp(ts);
    quant_w8(ts);
  }
  drop_page_cache(files);
  alloc_caches();
  alloc_scratch();
  CK(cudaDeviceSynchronize());
}

void Model::load_all(const SafeTensors& ts) {
  embed = (bf16*)up(ts, {"tok_embeddings.weight"});
  head = (bf16*)up(ts, {"output.weight"});
  fnorm_w = (bf16*)up(ts, {"norm.weight"});
  { auto r = host_f32(ts.get("wide_residual_readout.read_logit")); for (int s = 0; s < 3; s++) fr[s] = hsigm(r[s]); }
  Ls.resize(cfg.blocks.size());
  for (size_t bi = 0; bi < cfg.blocks.size(); bi++) {
    Layer& y = Ls[bi];
    y.b = cfg.blocks[bi];
    const std::string M = "layers." + std::to_string(y.b.mi) + ".";
    y.ac = conn(ts, M + "attention_connection", true);
    y.anorm = (bf16*)up(ts, {M + "attention_norm.weight"});
    if (y.b.mixer == 'M') {
      y.gidx = nG++;
      size_t r = 0;
      y.Wp = (bf16*)up(ts, {M + "attention.wq.weight", M + "attention.wk.weight", M + "attention.wv.weight",
                            M + "attention.wo_gate.weight", M + "attention.w_beta.weight", M + "attention.w_decay.weight"}, &r);
      if ((int)r != cfg.gdpN()) DIE("nemochonk: GDP projection rows %zu != %d", r, cfg.gdpN());
      y.np = (int)r;
      y.Wo = (bf16*)up(ts, {M + "attention.wo.weight"});
      y.no_k = cfg.gH * cfg.dv;
      std::vector<float> cw;
      for (const char* p : {"q", "k", "v"}) { auto v = host_f32(ts.get(M + "attention." + p + "_conv1d.weight")); cw.insert(cw.end(), v.begin(), v.end()); }
      if ((int)cw.size() != cfg.convC() * 4) DIE("nemochonk: conv taps %zu", cw.size());
      y.convw = dalloc<float>(cw.size());
      CK(cudaMemcpy(y.convw, cw.data(), cw.size() * 4, cudaMemcpyHostToDevice));
      y.alog = upf(ts, M + "attention.decay.A_log");
      y.dtb = upf(ts, M + "attention.decay.dt_bias");
      y.onorm = (bf16*)up(ts, {M + "attention.o_norm.weight"});
    } else {
      y.aidx = nA++;
      size_t r = 0;
      y.Wp = (bf16*)up(ts, {M + "attention.wq.weight", M + "attention.wk.weight", M + "attention.wv.weight"}, &r);
      y.np = (int)r;
      y.Wo = (bf16*)up(ts, {M + "attention.wo.weight"});
      y.no_k = cfg.H * cfg.Dh;
      const std::string I = M + "attention.indexer.";
      y.ixqn_w = (bf16*)up(ts, {I + "q_input_norm.weight"});
      y.ixqn_b = (bf16*)up(ts, {I + "q_input_norm.bias"});
      y.ixq = (bf16*)up(ts, {I + "wq_b.weight"});
      size_t ir = 0;
      y.ixkw = (bf16*)up(ts, {I + "wk.weight", I + "weights_proj.weight"}, &ir, (size_t)(kIxN - 132) * cfg.D * 2);
      if (ir != 132) DIE("nemochonk: indexer key rows %zu", ir);
      y.ixkn_w = (bf16*)up(ts, {I + "k_norm.weight"});
      y.ixkn_b = (bf16*)up(ts, {I + "k_norm.bias"});
    }
    if (y.b.ffn) {
      const std::string F = "layers." + std::to_string(y.b.fi) + ".";
      y.fc = conn(ts, F + "ffn_connection", true);
      y.fnorm = (bf16*)up(ts, {F + "ffn_norm.weight"});
      if (y.b.ffn == '-') {
        y.W1 = (bf16*)up(ts, {F + "ffn.ffn.w1.weight"});
        y.W2 = (bf16*)up(ts, {F + "ffn.ffn.w2.weight"});
        y.f1 = (int)ts.get(F + "ffn.ffn.w1.weight").shape[0];
      } else {
        { auto r = host_f32(ts.get(F + "shortcut_moe_reader.read_logit")); for (int s = 0; s < 3; s++) y.sr[s] = hsigm(r[s]); }
        y.snorm = (bf16*)up(ts, {F + "shortcut_moe_pre_norm.weight"});
        y.gate = (bf16*)up(ts, {F + "gate.weight"});
        y.rbias = upf(ts, F + "router_biases");
        y.down = (bf16*)up(ts, {F + "routed_expert_down_proj.weight"});
        y.up = (bf16*)up(ts, {F + "routed_expert_up_proj.weight"});
        y.lnorm = (bf16*)up(ts, {F + "routed_expert_norm.weight"});
        y.W1 = (bf16*)up(ts, {F + "shared_experts.w1.weight"});
        y.W2 = (bf16*)up(ts, {F + "shared_experts.w2.weight"});
        y.f1 = (int)ts.get(F + "shared_experts.w1.weight").shape[0];
        const STensor& i1 = ts.get(F + "experts.0.w1.weight");
        const STensor& i2 = ts.get(F + "experts.0.w2.weight");
        if (i1.dtype != "U8" || i1.shape[0] != cfg.Fe || i1.shape[1] * 2 != cfg.Lat || i2.shape[0] != cfg.Lat || i2.shape[1] * 2 != cfg.Fe)
          DIE("nemochonk: unexpected expert layout");
        auto stack = [&](const char* w, const char* suffix) {
          std::vector<std::string> n;
          for (int e = 0; e < cfg.E; e++) n.push_back(F + "experts." + std::to_string(e) + "." + w + ".weight" + suffix);
          return n;
        };
        y.e1w = (uint8_t*)up(ts, stack("w1", ""));
        y.e1s = (uint8_t*)up(ts, stack("w1", "_scale"));
        y.e2w = (uint8_t*)up(ts, stack("w2", ""));
        y.e2s = (uint8_t*)up(ts, stack("w2", "_scale"));
      }
    }
    fprintf(stderr, "\rnemochonk: loaded block %zu / %zu (%.1f GiB)", bi + 1, cfg.blocks.size(), weight_bytes / 1073741824.0);
  }
  fprintf(stderr, "\n");
}

void Model::load_mtp(const SafeTensors& ts) {
  const std::string M = "mtp_layers.0.";
  if (!ts.has(M + "attention.wq.weight")) DIE("nemochonk: no MTP head in the checkpoint");
  Layer& y = mtp;
  y.b = {'*', 'E', -1, -1};
  y.aidx = nA;
  y.anorm = (bf16*)up(ts, {M + "attention_norm.weight"});
  size_t r = 0;
  y.Wp = (bf16*)up(ts, {M + "attention.wq.weight", M + "attention.wk.weight", M + "attention.wv.weight"}, &r);
  y.np = (int)r;
  y.Wo = (bf16*)up(ts, {M + "attention.wo.weight"});
  const std::string I = M + "attention.indexer.";
  y.ixqn_w = (bf16*)up(ts, {I + "q_input_norm.weight"});
  y.ixqn_b = (bf16*)up(ts, {I + "q_input_norm.bias"});
  y.ixq = (bf16*)up(ts, {I + "wq_b.weight"});
  y.ixkw = (bf16*)up(ts, {I + "wk.weight", I + "weights_proj.weight"}, nullptr, (size_t)(kIxN - 132) * cfg.D * 2);
  y.ixkn_w = (bf16*)up(ts, {I + "k_norm.weight"});
  y.ixkn_b = (bf16*)up(ts, {I + "k_norm.bias"});
  y.fnorm = (bf16*)up(ts, {M + "ffn_norm.weight"});
  y.snorm = (bf16*)up(ts, {M + "shortcut_moe_pre_norm.weight"});
  y.gate = (bf16*)up(ts, {M + "gate.weight"});
  y.rbias = upf(ts, M + "router_biases");
  y.down = (bf16*)up(ts, {M + "routed_expert_down_proj.weight"});
  y.up = (bf16*)up(ts, {M + "routed_expert_up_proj.weight"});
  y.lnorm = (bf16*)up(ts, {M + "routed_expert_norm.weight"});
  y.W1 = (bf16*)up(ts, {M + "shared_experts.w1.weight"});
  y.W2 = (bf16*)up(ts, {M + "shared_experts.w2.weight"});
  y.f1 = (int)ts.get(M + "shared_experts.w1.weight").shape[0];
  auto stack = [&](const char* w, const char* suffix) {
    std::vector<std::string> n;
    for (int e = 0; e < cfg.E; e++) n.push_back(M + "experts." + std::to_string(e) + "." + w + ".weight" + suffix);
    return n;
  };
  y.e1w = (uint8_t*)up(ts, stack("w1", "")); y.e1s = (uint8_t*)up(ts, stack("w1", "_scale"));
  y.e2w = (uint8_t*)up(ts, stack("w2", "")); y.e2s = (uint8_t*)up(ts, stack("w2", "_scale"));
  mtp_lin = (bf16*)up(ts, {"mtp_linear.weight"});
  mtp_ne = (bf16*)up(ts, {"mtp_norm_e.weight"});
  mtp_nh = (bf16*)up(ts, {"mtp_norm_h.weight"});
  mtp_nf = (bf16*)up(ts, {"mtp_norm.weight"});
  has_mtp = true;
  const size_t T = max_tokens, D = cfg.D;
  mcat = dalloc<bf16>(T * 2 * D); mres = dalloc<float>(T * D); mh = dalloc<bf16>(T * D); mhin = dalloc<bf16>(T * D);
  dlog = dalloc<float>((size_t)max_out * cfg.V);
  CK(cudaMallocHost(&h_dlog, (size_t)max_out * cfg.V * 4));
  fprintf(stderr, "nemochonk: MTP head loaded (%.1f GiB of weights in all)\n", weight_bytes / 1073741824.0);
}

void Model::alloc_caches() {
  const size_t C = cfg.convC();
  dsa = max_ctx > cfg.topk;
  const int nAc = nA + (has_mtp ? 1 : 0);
  const size_t ixe = ixq == 0 ? 4 : ixq == 1 ? 2 : 1;
  if (dsa)
    for (int i = 0; i < nAc; i++) {
      ixk.push_back(dalloc<uint8_t>((size_t)n_slots * max_ctx * 128 * ixe));
      ixs.push_back(ixq == 2 ? dalloc<float>((size_t)n_slots * max_ctx) : nullptr);
    }
  for (int i = 0; i < nG; i++) {
    cst.push_back(dalloc<float>((size_t)n_slots * 3 * C));
    sst.push_back(dalloc<float>((size_t)n_slots * cfg.gH * cfg.dv * cfg.dk));
    CK(cudaMemset(cst.back(), 0, (size_t)n_slots * 3 * C * 4));
    CK(cudaMemset(sst.back(), 0, (size_t)n_slots * cfg.gH * cfg.dv * cfg.dk * 4));
  }
  const size_t kve = kv8 ? 1 : 2;
  for (int i = 0; i < nAc; i++) {
    kc.push_back(dalloc<uint8_t>((size_t)n_slots * max_ctx * cfg.Dh * kve));
    vc.push_back(dalloc<uint8_t>((size_t)n_slots * max_ctx * cfg.Dh * kve));
    ks.push_back(kv8 ? dalloc<float>((size_t)n_slots * max_ctx) : nullptr);
    vs.push_back(kv8 ? dalloc<float>((size_t)n_slots * max_ctx) : nullptr);
  }
  if (kv8 || ixq) fprintf(stderr, "nemochonk: fast cache forms: NC_KV8=%d NC_IXQ=%d (%zu bytes per token per slot)\n", kv8, ixq, kv_bytes_per_token());
}
void Model::alloc_scratch() {
  const size_t T = max_tokens, D = cfg.D, R = T * cfg.K;
  S = dalloc<float>(T * 3 * D);
  xn = dalloc<bf16>(T * D); sc = dalloc<bf16>(T * D); fn = dalloc<bf16>(T * D);
  P = dalloc<bf16>(T * cfg.gdpN());
  CV = dalloc<float>(T * cfg.convC());
  Qn = dalloc<float>(T * cfg.gH * cfg.dk);
  Kn = dalloc<float>(T * cfg.gH * cfg.NH * cfg.dk);
  Bt = dalloc<float>(T * cfg.gH * cfg.NH);
  G = dalloc<float>(T * cfg.gH);
  O = dalloc<float>(T * cfg.gH * cfg.dv);
  go = dalloc<bf16>(T * cfg.gH * cfg.dv);
  ao = dalloc<bf16>(T * cfg.H * cfg.Dh);
  u0 = dalloc<bf16>(T * D); u1 = dalloc<bf16>(T * D);
  ffh = dalloc<bf16>(T * std::max(cfg.Fd, cfg.Fe));
  rl = dalloc<float>(T * cfg.E);
  idx = dalloc<int>(R); wt = dalloc<float>(R);
  lat = dalloc<bf16>(T * cfg.Lat); lat2 = dalloc<bf16>(T * cfg.Lat);
  eh = dalloc<bf16>(R * cfg.Fe); ye = dalloc<bf16>(R * cfg.Lat);
  lhs = dalloc<int>(R); iota = dalloc<int>(R);
  xplan = dalloc<int>(2 * (1 + 3 * (size_t)cfg.E + R));  // decode / verify plan, then the prefill (MMA) plan
  xtiles = dalloc<int>(1 + 2 * (R / 16 + cfg.E));
  {
    std::vector<int> a(R), b(R);
    for (size_t p = 0; p < R; p++) { a[p] = (int)(p / cfg.K); b[p] = (int)p; }
    CK(cudaMemcpy(lhs, a.data(), R * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(iota, b.data(), R * 4, cudaMemcpyHostToDevice));
  }
  fin = dalloc<bf16>(T * D);
  fout = dalloc<bf16>((size_t)max_out * D);
  logits = dalloc<float>((size_t)max_out * cfg.V);
  toks = dalloc<int>(T); imap = dalloc<int>(T); imgb = dalloc<bf16>(T * D);
  rtab = dalloc<int>(T * 4); stab = dalloc<int>((size_t)n_slots * 4); otab = dalloc<int>(max_out);
  CK(cudaMallocHost(&h_toks, T * 4)); CK(cudaMallocHost(&h_imap, T * 4)); CK(cudaMallocHost(&h_imgb, T * D * 2));
  CK(cudaMallocHost(&h_rtab, T * 16)); CK(cudaMallocHost(&h_stab, (size_t)n_slots * 16)); CK(cudaMallocHost(&h_otab, (size_t)max_out * 4));
  CK(cudaMallocHost(&h_logits, (size_t)max_out * cfg.V * 4));
  if (dsa) {
    ixln = dalloc<bf16>(T * D); ixqo = dalloc<bf16>(T * 512); ixkwo = dalloc<bf16>(T * kIxN);
    ixsc = dalloc<float>(T * (size_t)max_ctx); ixidx = dalloc<int>(T * (size_t)cfg.topk); ixcnt = dalloc<int>(T);
  }
}


// ---------------------------------------------------------------------------------------------------------- NC_W8
// e4m3 rounding and the block-scale rule: the Mac lane's model.h (e3a857e) verbatim, so both engines hold the same bytes.
static uint8_t e4m3(float v) {  // round to nearest even, saturating at 448 (e4m3fn)
  static std::vector<float> pos = [] { std::vector<float> t(127); for (int b = 0; b < 127; b++) {
    const int ex = b >> 3, m = b & 7; t[b] = ex == 0 ? m / 8.f * std::ldexp(1.f, -6) : (1 + m / 8.f) * std::ldexp(1.f, ex - 7); } return t; }();
  const uint8_t sgn = v < 0 ? 0x80 : 0;
  float a = std::fabs(v);
  if (!(a < 448.f)) return sgn | 0x7E;
  int lo = int(std::upper_bound(pos.begin(), pos.end(), a) - pos.begin()) - 1;
  if (lo < 0) return sgn;
  if (lo >= 126) return sgn | 126;
  const float d0 = a - pos[lo], d1 = pos[lo + 1] - a;
  const int b = d0 < d1 ? lo : d1 < d0 ? lo + 1 : ((lo & 1) == 0 ? lo : lo + 1);
  return sgn | (uint8_t)b;
}
static float hbf(uint16_t h) { uint32_t u = (uint32_t)h << 16; float f; memcpy(&f, &u, 4); return f; }
// the bf16 tensors `names` (concatenated rows, [N][K]) -> MXFP8; own_scales: the checkpoint's <name>qscale_weight (f32,
// powers of two, [rows][K / 32]); else computed power-of-two scales (absmax / 448 rounded up)
Model::Q8 Model::make_q8(const SafeTensors& ts, const std::vector<std::string>& names, int N, int K, bool own_scales) {
  const int G = K / 32;
  std::vector<const uint16_t*> rowsrc;
  std::vector<const float*> scsrc;
  std::vector<std::vector<float>> scbuf;
  for (auto& n : names) {
    const STensor& t = ts.get(n);
    if (t.dtype != "BF16" || t.shape[1] != K) DIE("nemochonk: NC_W8: %s is not bf16 [*][%d]", n.c_str(), K);
    for (int64_t r = 0; r < t.shape[0]; r++) rowsrc.push_back((const uint16_t*)t.data + (size_t)r * K);
    if (own_scales) {
      const std::string k = n.substr(0, n.size() - std::string("weight").size()) + "qscale_weight";
      scbuf.push_back(host_f32(ts.get(k)));
      if ((int64_t)scbuf.back().size() != t.shape[0] * G) DIE("nemochonk: NC_W8: %s has %zu scales", k.c_str(), scbuf.back().size());
      for (int64_t r = 0; r < t.shape[0]; r++) scsrc.push_back(scbuf.back().data() + (size_t)r * G);
    }
  }
  if ((int)rowsrc.size() != N) DIE("nemochonk: NC_W8: %d rows, expected %d", (int)rowsrc.size(), N);
  std::vector<uint8_t> qw((size_t)N * K), sw((size_t)N * G);
  auto job = [&](int n0, int n1) {
    for (int n = n0; n < n1; n++)
      for (int gi = 0; gi < G; gi++) {
        const uint16_t* r = rowsrc[n] + gi * 32;
        float sc;
        if (own_scales) sc = scsrc[n][gi];
        else {
          float am = 0;
          for (int j = 0; j < 32; j++) am = std::max(am, std::fabs(hbf(r[j])));
          sc = am > 0 ? std::ldexp(1.f, (int)std::ceil(std::log2(am / 448.f))) : 1.f;
        }
        int ex = 0;
        const float fr = std::frexp(sc, &ex);
        if (fr != 0.5f) DIE("nemochonk: NC_W8: a block scale is not a power of two");
        sw[(size_t)n * G + gi] = (uint8_t)(127 + ex - 1);
        for (int j = 0; j < 32; j++) qw[(size_t)n * K + gi * 32 + j] = e4m3(hbf(r[j]) / sc);
      }
  };
  std::vector<std::thread> th;
  const int nt = 16;
  for (int i = 0; i < nt; i++) th.emplace_back(job, (int)((long)N * i / nt), (int)((long)N * (i + 1) / nt));
  for (auto& t : th) t.join();
  Q8 q;
  q.w = dalloc<uint8_t>(qw.size());
  q.s = dalloc<uint8_t>(sw.size());
  CK(cudaMemcpy(q.w, qw.data(), qw.size(), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(q.s, sw.data(), sw.size(), cudaMemcpyHostToDevice));
  weight_bytes += qw.size() + sw.size();
  return q;
}
void Model::quant_w8(const SafeTensors& ts) {
  if (!w8) return;
  const int D = cfg.D;
  auto both = [&](Layer& y, const std::string& M, const std::string& F) {
    if (y.b.mixer == '*') {
      y.qWp = make_q8(ts, {M + "attention.wq.weight", M + "attention.wk.weight", M + "attention.wv.weight"}, y.np, D, true);
      y.qWo = make_q8(ts, {M + "attention.wo.weight"}, D, cfg.H * cfg.Dh, true);
      y.qixq = make_q8(ts, {M + "attention.indexer.wq_b.weight"}, 512, D, true);
    } else if (w8 >= 2) {
      y.qWp = make_q8(ts, {M + "attention.wq.weight", M + "attention.wk.weight", M + "attention.wv.weight", M + "attention.wo_gate.weight",
                           M + "attention.w_beta.weight", M + "attention.w_decay.weight"}, y.np, D, false);
      y.qWo = make_q8(ts, {M + "attention.wo.weight"}, D, cfg.gH * cfg.dv, false);
    }
    if (y.b.ffn == '-') {
      y.qW1 = make_q8(ts, {F + "ffn.ffn.w1.weight"}, y.f1, D, true);
      y.qW2 = make_q8(ts, {F + "ffn.ffn.w2.weight"}, D, y.f1, true);
    } else if (y.b.ffn == 'E') {
      y.qW1 = make_q8(ts, {F + "shared_experts.w1.weight"}, y.f1, D, true);
      y.qW2 = make_q8(ts, {F + "shared_experts.w2.weight"}, D, y.f1, true);
      if (w8 >= 2) {
        y.qdown = make_q8(ts, {F + "routed_expert_down_proj.weight"}, cfg.Lat, D, false);
        y.qup = make_q8(ts, {F + "routed_expert_up_proj.weight"}, D, cfg.Lat, false);
      }
    }
  };
  for (Layer& y : Ls) both(y, "layers." + std::to_string(y.b.mi) + ".", "layers." + std::to_string(y.b.fi) + ".");
  if (has_mtp) both(mtp, "mtp_layers.0.", "mtp_layers.0.");
  fprintf(stderr, "nemochonk: NC_W8=%d: MXFP8 copies made (%.1f GiB of weights in all)\n", w8, weight_bytes / 1073741824.0);
}

// ---------------------------------------------------------------------------------------------------------- dispatch
// C [M][N] = A [M][K] W^T; M <= 8 (or N % 8 != 0): the row kernel; else CUTLASS bf16 GEMM (f32 or bf16 out).
void Model::lin(const bf16* A, const bf16* W, void* C, int M, int N, int K, bool f32out, int ldc, const Q8* q) {
  if (ldc < 0) ldc = N;
  if (q && q->w && M <= 8 && !f32out) {
    dim3 g(cdiv(M, M <= 4 ? 4 : 8), cdiv(N, 8));
    if (M <= 4) k_mv8<4><<<g, 256, 0, st>>>(A, q->w, q->s, (bf16*)C, M, N, K, K, ldc);
    else k_mv8<8><<<g, 256, 0, st>>>(A, q->w, q->s, (bf16*)C, M, N, K, K, ldc);
    kcheck("mv8");
    return;
  }
  if (M <= 8 || N % 8 || ldc != N) {
    const int R = M <= 4 ? 4 : 8;
    dim3 g(cdiv(M, R), cdiv(N, 8));
    if (R == 4) {
      if (f32out) k_mv16<4, true><<<g, 256, 0, st>>>(A, W, C, M, N, K, K, ldc);
      else k_mv16<4, false><<<g, 256, 0, st>>>(A, W, C, M, N, K, K, ldc);
    } else {
      if (f32out) k_mv16<8, true><<<g, 256, 0, st>>>(A, W, C, M, N, K, K, ldc);
      else k_mv16<8, false><<<g, 256, 0, st>>>(A, W, C, M, N, K, K, ldc);
    }
    kcheck("mv16");
    return;
  }
  if (!f32out && M <= skinny_max && K % 64 == 0) {  // NC_SKINNY_MAX: decode-sized batches on the weight-streaming GEMM
    gemm_bf16_skinny(A, W, (bf16*)C, M, N, K, st);
    kcheck("skinny");
    return;
  }
  if (f32out) gemm_bf16_f32(A, W, (float*)C, M, N, K, st);
  else gemm_bf16(A, W, (bf16*)C, M, N, K, st);
  kcheck("gemm_bf16");
}
void Model::read(const float* r, const bf16* w, bf16* Y, int T) {
  k_read<<<T, 256, 0, st>>>(S, w, Y, cfg.D, cfg.eps, r[0], r[1], r[2]);
}
void Model::write_read(const Conn& c, const bf16* U0, const bf16* U1, int T, const float* ra, const bf16* wa, bf16* Ya,
                       const float* rb, const bf16* wb, bf16* Yb) {
  if (cfg.D > 16 * 256) DIE("NC_WR_FUSE: D %d > 4096", cfg.D);
  const float z[3] = {0, 0, 0};
  const float* b = rb ? rb : z;
  if (rb)
    k_write_read<2><<<T, 256, 0, st>>>(S, U0, U1 ? U1 : U0, cfg.D, U1 ? 2 : 1, c.w[0], c.w[1], c.w[2], c.k[0], c.k[1], c.k[2],
                                       cfg.eps, ra[0], ra[1], ra[2], wa, Ya, b[0], b[1], b[2], wb, Yb);
  else
    k_write_read<1><<<T, 256, 0, st>>>(S, U0, U1 ? U1 : U0, cfg.D, U1 ? 2 : 1, c.w[0], c.w[1], c.w[2], c.k[0], c.k[1], c.k[2],
                                       cfg.eps, ra[0], ra[1], ra[2], wa, Ya, b[0], b[1], b[2], wb, Yb);
}
void Model::write(const Conn& c, const bf16* U0, const bf16* U1, int T) {
  k_write<<<dim3(cdiv(cfg.D, 256), T), 256, 0, st>>>(S, U0, U1 ? U1 : U0, T, cfg.D, U1 ? 2 : 1, c.w[0], c.w[1], c.w[2],
                                                    c.k[0], c.k[1], c.k[2]);
}

void Model::gdp(const Layer& y, int T, int Sq) {
  const int C = cfg.convC(), N = y.np, H = cfg.gH;
  lin(xn, y.Wp, P, T, N, cfg.D, false, -1, &y.qWp);
  k_conv<<<dim3(cdiv(C, 256), T), 256, 0, st>>>(P, cst[y.gidx], y.convw, CV, T, C, N, (const int4*)rtab);
  if (tape_on) k_conv_tape<<<dim3(cdiv(C, 256), T), 256, 0, st>>>(P, cst[y.gidx], tapec[y.gidx], T, C, N, (const int4*)rtab);
  k_conv_state<<<dim3(cdiv(C, 256), Sq), 256, 0, st>>>(P, cst[y.gidx], C, N, (const int4*)stab);
  GdpA a{T, H, cfg.dk, cfg.dv, cfg.NH, N, C, C + H * cfg.dv, C + H * cfg.dv + H * cfg.NH, 1.f / std::sqrt((float)cfg.dk), cfg.eps,
         tape_on ? 1 : 0};
  k_gdp_prep<<<dim3(T, H), 128, 0, st>>>(CV, P, y.alog, y.dtb, Qn, Kn, Bt, G, a);
  // pf082s: staged scan (same bits); 1 = one block a head, 2 / 4 = the head's rows split over 2 / 4 blocks; 0 = k_gdp_scan.
  // Default 2 (21 Dec): logits byte-identical to stage 0 / 0.8.1 (9,216 tokens), nc_check prefill 8k 1,594 -> 2,012,
  // 32k 1,353 -> 1,646, 128k 873 -> 986 tok/s (runs 4340 / 4370, paired, interleaved)
  static const int gstage = getenv("NC_GDP_STAGE") ? atoi(getenv("NC_GDP_STAGE")) : 2;
  if (gstage && cfg.NH == 3 && cfg.dk == 128 && cfg.dv == 64) {
    const int rs = gstage == 4 ? 4 : gstage == 2 ? 2 : 1;
    static bool attr = false;
    if (!attr) { CK(cudaFuncSetAttribute(k_gdp_scan_s, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)GS_SMEM)); attr = true; }
    k_gdp_scan_s<<<dim3(H, Sq, rs), 256 / rs, GS_SMEM, st>>>(CV, Qn, Kn, Bt, G, sst[y.gidx], O, a, (const int4*)stab,
                                                   tape_on ? tapes[y.gidx] : nullptr);
  } else
    k_gdp_scan<<<dim3(H, Sq), 256, 0, st>>>(CV, Qn, Kn, Bt, G, sst[y.gidx], O, a, (const int4*)stab, tape_on ? tapes[y.gidx] : nullptr);
  k_gdp_out<<<dim3(T, H), 64, 0, st>>>(O, P, y.onorm, go, a);
  kcheck("gdp");
  lin(go, y.Wo, u0, T, cfg.D, H * cfg.dv, false, -1, &y.qWo);
}

void Model::attn(const Layer& y, int T, int maxn) {
  const int N = y.np, Dh = cfg.Dh, ai = y.aidx;
  lin(xn, y.Wp, P, T, N, cfg.D, false, -1, &y.qWp);
  void *k = kc[ai], *v = vc[ai];
  const float *ksc = ks[ai], *vsc = vs[ai];
  if (kv8) k_kv_store<true><<<T, 256, 0, st>>>(P, k, v, T, Dh, max_ctx, N, cfg.H * Dh, cfg.H * Dh + Dh, (const int4*)rtab, ks[ai], vs[ai]);
  else k_kv_store<false><<<T, 256, 0, st>>>(P, k, v, T, Dh, max_ctx, N, cfg.H * Dh, cfg.H * Dh + Dh, (const int4*)rtab, nullptr, nullptr);
  const float scale = 1.f / std::sqrt((float)Dh);
  const int* sel_idx = nullptr;
  const int* sel_cnt = nullptr;
  if (dsa) {
    lin(xn, y.ixkw, ixkwo, T, kIxN, cfg.D);
    if (ixq == 0) k_ix_k<0><<<T, 128, 0, st>>>(ixkwo, y.ixkn_w, y.ixkn_b, ixk[ai], max_ctx, kIxN, (const int4*)rtab, nullptr);
    else if (ixq == 1) k_ix_k<1><<<T, 128, 0, st>>>(ixkwo, y.ixkn_w, y.ixkn_b, ixk[ai], max_ctx, kIxN, (const int4*)rtab, nullptr);
    else k_ix_k<2><<<T, 128, 0, st>>>(ixkwo, y.ixkn_w, y.ixkn_b, ixk[ai], max_ctx, kIxN, (const int4*)rtab, ixs[ai]);
    if (maxn > cfg.topk) {
      k_layernorm<<<T, 256, 0, st>>>(xn, y.ixqn_w, y.ixqn_b, ixln, cfg.D, 1e-6f);
      lin(ixln, y.ixq, ixqo, T, 512, cfg.D, false, -1, &y.qixq);
      const float ws = 1.f / std::sqrt(128.f) / std::sqrt(4.f);
      if (ix_tile) {
        const dim3 g(cdiv(maxn, 64), cdiv(T, 16));
        // pf082s NC_IX_SIMT=1 (opt-in): byte-identical but slower (16k 1,959 -> 1,774 tok/s, pfU): off
        static const bool ix_simt = getenv("NC_IX_SIMT") && atoi(getenv("NC_IX_SIMT"));
        // pf082s NC_IX_TR (default on; 0 = k_ix_score_t): logits SAME on 9,216 tokens; paired 16k 1,953 -> 2,145 tok/s,
        // 64k 1,390 -> 1,836 (pfY, 2190 MHz)
        static const bool ix_tr = !getenv("NC_IX_TR") || atoi(getenv("NC_IX_TR"));
        if (ixq == 0 && ix_tr) {
          static bool attr2 = false;
          if (!attr2) { CK(cudaFuncSetAttribute(k_ix_score_x, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)IXT_SMEM)); attr2 = true; }
          k_ix_score_x<<<g, 256, IXT_SMEM, st>>>(ixqo, ixkwo, (const float*)ixk[ai], ixsc, T, max_ctx, 512, kIxN, ws, (const int4*)rtab);
        } else if (ixq == 0 && ix_simt) {
          static bool attr = false;
          if (!attr) { CK(cudaFuncSetAttribute(k_ix_score_s, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)IXS_SMEM)); attr = true; }
          k_ix_score_s<<<g, 256, IXS_SMEM, st>>>(ixqo, ixkwo, (const float*)ixk[ai], ixsc, T, max_ctx, 512, kIxN, ws, (const int4*)rtab);
        } else if (ixq == 0) k_ix_score_t<0><<<g, 256, 0, st>>>(ixqo, ixkwo, ixk[ai], ixsc, T, max_ctx, 512, kIxN, ws, (const int4*)rtab, nullptr);
        else if (ixq == 1) k_ix_score_t<1><<<g, 256, 0, st>>>(ixqo, ixkwo, ixk[ai], ixsc, T, max_ctx, 512, kIxN, ws, (const int4*)rtab, nullptr);
        else k_ix_score_t<2><<<g, 256, 0, st>>>(ixqo, ixkwo, ixk[ai], ixsc, T, max_ctx, 512, kIxN, ws, (const int4*)rtab, ixs[ai]);
      } else {
        const dim3 g(cdiv(maxn, 8), T);
        if (ixq == 0) k_ix_score<0><<<g, 256, 0, st>>>(ixqo, ixkwo, ixk[ai], ixsc, max_ctx, 512, kIxN, ws, (const int4*)rtab, nullptr);
        else if (ixq == 1) k_ix_score<1><<<g, 256, 0, st>>>(ixqo, ixkwo, ixk[ai], ixsc, max_ctx, 512, kIxN, ws, (const int4*)rtab, nullptr);
        else k_ix_score<2><<<g, 256, 0, st>>>(ixqo, ixkwo, ixk[ai], ixsc, max_ctx, 512, kIxN, ws, (const int4*)rtab, ixs[ai]);
      }
      if (ix_radix) k_ix_topk<true><<<T, 1024, 0, st>>>(ixsc, ixidx, ixcnt, cfg.topk, max_ctx, (const int4*)rtab);
      else k_ix_topk<false><<<T, 1024, 0, st>>>(ixsc, ixidx, ixcnt, cfg.topk, max_ctx, (const int4*)rtab);
      sel_idx = ixidx; sel_cnt = ixcnt;
    }
  }
  const int4* rt = (const int4*)rtab;
  const int tk = cfg.topk;
#define NC_ATTN(SEL, Q8)                                                                                                     \
  do {                                                                                                                      \
    if (attn_hg == 16) k_attn_hg<SEL, 16, Q8><<<dim3(T, cfg.H / 16), 256, 0, st>>>(P, k, v, ao, cfg.H, max_ctx, N, scale, rt, sel_idx, sel_cnt, tk, ksc, vsc); \
    else if (attn_hg == 8) k_attn_hg<SEL, 8, Q8><<<dim3(T, cfg.H / 8), 256, 0, st>>>(P, k, v, ao, cfg.H, max_ctx, N, scale, rt, sel_idx, sel_cnt, tk, ksc, vsc); \
    else if (attn_hg == 4 && attn_skipc) k_attn_hg<SEL, 4, Q8, true><<<dim3(T, cfg.H / 4), 256, 0, st>>>(P, k, v, ao, cfg.H, max_ctx, N, scale, rt, sel_idx, sel_cnt, tk, ksc, vsc); \
    else if (attn_hg == 4) k_attn_hg<SEL, 4, Q8><<<dim3(T, cfg.H / 4), 256, 0, st>>>(P, k, v, ao, cfg.H, max_ctx, N, scale, rt, sel_idx, sel_cnt, tk, ksc, vsc); \
    else if (attn_hg == 2) k_attn_hg<SEL, 2, Q8><<<dim3(T, cfg.H / 2), 256, 0, st>>>(P, k, v, ao, cfg.H, max_ctx, N, scale, rt, sel_idx, sel_cnt, tk, ksc, vsc); \
    else k_attn<SEL, Q8><<<dim3(T, cfg.H), 256, 0, st>>>(P, k, v, ao, cfg.H, max_ctx, N, scale, rt, sel_idx, sel_cnt, tk, ksc, vsc); \
  } while (0)
  static const bool attn_skipc = getenv("NC_ATTN_SKIPC") && atoi(getenv("NC_ATTN_SKIPC"));
  if (attn_hg > 1 && cfg.H % attn_hg) DIE("NC_ATTN_HG=%d does not divide %d heads", attn_hg, cfg.H);
  if (sel_idx) { if (kv8) NC_ATTN(true, true); else NC_ATTN(true, false); }
  else { if (kv8) NC_ATTN(false, true); else NC_ATTN(false, false); }
#undef NC_ATTN
  kcheck("attn");
  lin(ao, y.Wo, u0, T, cfg.D, cfg.H * Dh, false, -1, &y.qWo);
}

void Model::moe(const Layer& y, int T) {
  const int R = T * cfg.K;
  lin(sc, y.gate, rl, T, cfg.E, cfg.D, true);
  k_topk<<<T, cfg.E, 0, st>>>(rl, y.rbias, idx, wt, cfg.E, cfg.K, cfg.rscale);
  lin(sc, y.down, lat, T, cfg.Lat, cfg.D, false, -1, &y.qdown);
  // rows [0, Tg) (decode / verify: the leading sequences of <= kGroupRows rows) grouped by expert, the rest per pair
  int Tg = moe_grouped ? (moe_group_all ? T : std::min(T, moe_tg)) : 0;
  // NC_MOE_MMA_DECODE_MIN (opt-in, a reorder): a step whose grouped (decode / verify) rows carry at least this many
  // expert pairs sends them to the tensor-core path too (the per-pair arithmetic stays for smaller batches)
  if (moe_mma && moe_mma_decode_min > 0 && Tg * cfg.K >= moe_mma_decode_min) Tg = 0;
  const int Rg = Tg * cfg.K;
  static const bool xpar = !getenv("NC_XPLAN_PAR") || atoi(getenv("NC_XPLAN_PAR"));  // pf082s
  auto xplan_k = [&](const int* ix, int np, int* pl) {
    if (xpar && cfg.E <= 512) k_xplan_par<<<1, 1024, 0, st>>>(ix, np, cfg.E, pl);
    else k_xplan<<<1, cfg.E, 0, st>>>(ix, np, cfg.E, pl);
  };
  if (Rg) xplan_k(idx, Rg, xplan);
  if (Rg) k_xqmv_g<<<dim3(cdiv(cfg.Fe, 8), Rg), 256, 0, st>>>(y.e1w, y.e1s, lat, cfg.Lat, cfg.K, xplan, eh, cfg.Fe, cfg.Lat, cfg.E);
  // prefill rows [Tg, T): tensor-core tiles (NC_MOE_MMA) or per pair. The MMA plan groups the pairs [Rg, R) by expert.
  const bool mma = moe_mma && R - Rg >= std::min(moe_mma_min, std::max(1, moe_mma_decode_min > 0 ? moe_mma_decode_min : moe_mma_min));
  int* pplan = xplan + (1 + 3 * (size_t)cfg.E + (size_t)max_tokens * cfg.K);
  const int mt = xmma_mt == 2 || xmma_mt == 4 || xmma_mt == 8 ? xmma_mt : 1;  // 8: pf082s, 128-pair tiles
  const int maxtiles = (R - Rg) / (16 * mt) + cfg.E;
  // NC_XMMA_ACT (pf082s, 22 Dec; default 1, 0 = the separate k_relu2 pass): relu2 in the first expert GEMM's epilogue. Same
  // bits (pfBG: all-row logits SAME at chunk 2048 and 4096), 32k real-text prefill 2,137 -> 2,227/2,231 tok/s.
  static const bool xact_on = !getenv("NC_XMMA_ACT") || atoi(getenv("NC_XMMA_ACT"));
  auto xmma = [&](const uint8_t* w, const uint8_t* sc, const bf16* xx, int ldx, int xdiv, bf16* yy, int N, int K, bool act = false) {
    const dim3 gd(N / 128, maxtiles);
    if (act) {
      if (mt == 8) k_xmma<8, true><<<gd, 128, 0, st>>>(w, sc, xx, ldx, xdiv, pplan, xtiles, yy, N, K, cfg.E, cfg.clamp);
      else if (mt == 4) k_xmma<4, true><<<gd, 128, 0, st>>>(w, sc, xx, ldx, xdiv, pplan, xtiles, yy, N, K, cfg.E, cfg.clamp);
      else if (mt == 2) k_xmma<2, true><<<gd, 128, 0, st>>>(w, sc, xx, ldx, xdiv, pplan, xtiles, yy, N, K, cfg.E, cfg.clamp);
      else k_xmma<1, true><<<gd, 128, 0, st>>>(w, sc, xx, ldx, xdiv, pplan, xtiles, yy, N, K, cfg.E, cfg.clamp);
      return;
    }
    if (mt == 8) k_xmma<8><<<gd, 128, 0, st>>>(w, sc, xx, ldx, xdiv, pplan, xtiles, yy, N, K, cfg.E);
    else if (mt == 4) k_xmma<4><<<gd, 128, 0, st>>>(w, sc, xx, ldx, xdiv, pplan, xtiles, yy, N, K, cfg.E);
    else if (mt == 2) k_xmma<2><<<gd, 128, 0, st>>>(w, sc, xx, ldx, xdiv, pplan, xtiles, yy, N, K, cfg.E);
    else k_xmma<1><<<gd, 128, 0, st>>>(w, sc, xx, ldx, xdiv, pplan, xtiles, yy, N, K, cfg.E);
  };
  if (mma) {
    xplan_k(idx + Rg, R - Rg, pplan);
    k_xtiles<<<1, 32, 0, st>>>(pplan, cfg.E, xtiles, 16 * mt);
    xmma(y.e1w, y.e1s, lat + (size_t)Tg * cfg.Lat, cfg.Lat, cfg.K, eh + (size_t)Rg * cfg.Fe, cfg.Fe, cfg.Lat, xact_on);
  } else if (R > Rg)
    k_xqmv<<<dim3(cdiv(cfg.Fe, 8), R - Rg), 256, 0, st>>>(y.e1w, y.e1s, lat, cfg.Lat, lhs + Rg, idx + Rg, eh + (size_t)Rg * cfg.Fe,
                                                         cfg.Fe, cfg.Lat);
  {
    const int ra = (mma && xact_on) ? Rg : R;  // rows [Rg, R) already activated in the xmma epilogue
    if (ra) k_relu2<true><<<dim3(cdiv(cfg.Fe, 256), ra), 256, 0, st>>>(eh, ra, cfg.Fe, cfg.clamp);
  }
  if (Rg) k_xqmv_g<<<dim3(cdiv(cfg.Lat, 8), Rg), 256, 0, st>>>(y.e2w, y.e2s, eh, cfg.Fe, 1, xplan, ye, cfg.Lat, cfg.Fe, cfg.E);
  if (mma)
    xmma(y.e2w, y.e2s, eh + (size_t)Rg * cfg.Fe, cfg.Fe, 1, ye + (size_t)Rg * cfg.Lat, cfg.Lat, cfg.Fe);
  else if (R > Rg)
    k_xqmv<<<dim3(cdiv(cfg.Lat, 8), R - Rg), 256, 0, st>>>(y.e2w, y.e2s, eh, cfg.Fe, iota + Rg, idx + Rg, ye + (size_t)Rg * cfg.Lat,
                                                          cfg.Lat, cfg.Fe);
  k_moe_comb<<<T, 256, 0, st>>>(ye, wt, y.lnorm, lat2, cfg.Lat, cfg.K, cfg.eps);
  kcheck("moe");
  lin(lat2, y.up, u1, T, cfg.D, cfg.Lat, false, -1, &y.qup);
}
void Model::ffn_dense(const Layer& y, int T) {
  lin(fn, y.W1, ffh, T, y.f1, cfg.D, false, -1, &y.qW1);
  k_relu2<false><<<dim3(cdiv(y.f1, 256), T), 256, 0, st>>>(ffh, T, y.f1, cfg.clamp);
  lin(ffh, y.W2, u0, T, cfg.D, y.f1, false, -1, &y.qW2);
}

double Model::step(const std::vector<Seq>& seqs) {
  int T = 0, maxn = 0;
  if (tape_on) {
    int rows = 0;
    for (auto& q : seqs) rows += q.n;
    if (rows > tape_rows) DIE("nemochonk: verify step of %d rows > tape rows %d", rows, tape_rows);
  }
  std::vector<int> orow;
  for (size_t si = 0; si < seqs.size(); si++) {
    const Seq& q = seqs[si];
    if (q.slot >= n_slots || q.pos0 + q.n > max_ctx || q.out > q.n || q.n < 1)
      DIE("nemochonk: bad step sequence (slot %d, pos0 %d, n %d)", q.slot, q.pos0, q.n);
    if (T + q.n > max_tokens) DIE("nemochonk: step too large (T %d)", T + q.n);
    int* s4 = h_stab + si * 4;
    s4[0] = T; s4[1] = q.n; s4[2] = q.slot; s4[3] = 0;
    for (int i = 0; i < q.n; i++) { int* r4 = h_rtab + (size_t)(T + i) * 4; r4[0] = q.slot; r4[1] = q.pos0 + i; r4[2] = i; r4[3] = (int)si; }
    for (int i = q.n - q.out; i < q.n; i++) orow.push_back(T + i);
    memcpy(h_toks + T, q.tok, q.n * 4);
    for (int i = 0; i < q.n; i++) {
      const int k = q.eix ? q.eix[i] : -1;
      h_imap[T + i] = k;
      if (k >= 0) memcpy(h_imgb + (size_t)(T + i) * cfg.D, q.emb + (size_t)k * cfg.D, cfg.D * 2);
    }
    T += q.n;
    maxn = std::max(maxn, q.pos0 + q.n);
  }
  const int n_out = (int)orow.size(), Sq = (int)seqs.size();
  moe_tg = 0;
  for (const Seq& q : seqs) { if (q.n > kGroupRows) break; moe_tg += q.n; }
  if (n_out > max_out || Sq > max_seqs) DIE("nemochonk: step too large (n_out %d, S %d)", n_out, Sq);
  memcpy(h_otab, orow.data(), n_out * 4);
  CK(cudaMemcpyAsync(rtab, h_rtab, (size_t)T * 16, cudaMemcpyHostToDevice, st));
  CK(cudaMemcpyAsync(stab, h_stab, (size_t)Sq * 16, cudaMemcpyHostToDevice, st));
  CK(cudaMemcpyAsync(otab, h_otab, (size_t)n_out * 4, cudaMemcpyHostToDevice, st));
  CK(cudaMemcpyAsync(toks, h_toks, (size_t)T * 4, cudaMemcpyHostToDevice, st));
  CK(cudaMemcpyAsync(imap, h_imap, (size_t)T * 4, cudaMemcpyHostToDevice, st));
  bool any_img = false;
  for (const Seq& q : seqs) any_img |= q.eix != nullptr;
  if (any_img) CK(cudaMemcpyAsync(imgb, h_imgb, (size_t)T * cfg.D * 2, cudaMemcpyHostToDevice, st));
  CK(cudaEventRecord(ev0, st));
  k_embed<<<dim3(cdiv(cfg.D, 256), T), 256, 0, st>>>(embed, toks, S, T, cfg.D, imap, imgb);
  // NC_WR_FUSE (pf082s, 22 Dec; default 1, 0 = separate passes): every wide-residual write runs fused with the reads that
  // follow it (the next sublayer's, or the next layer's attention-side and shared-expert reads): k_write_read. Same bits
  // (pfBK: all-row logits SAME at chunks 2048 / 4096 / 1); 32k real-text prefill 2,230 -> 2,270 tok/s.
  static const bool wr_fuse = !getenv("NC_WR_FUSE") || atoi(getenv("NC_WR_FUSE"));
  bool pre = false;  // this layer's ac / sr reads were already done by the previous write
  for (size_t li = 0; li < Ls.size(); li++) {
    const Layer& y = Ls[li];
    const Layer* nx = li + 1 < Ls.size() ? &Ls[li + 1] : nullptr;
    const bool moe_l = y.b.ffn == 'E';
    if (!pre) {
      read(y.ac.r, y.anorm, xn, T);
      if (moe_l) read(y.sr, y.snorm, sc, T);
    }
    pre = false;
    // the write that ends a layer, fused with the next layer's leading reads
    auto end_write = [&](const Conn& c, const bf16* U1) {
      if (wr_fuse && nx) {
        const bool nmoe = nx->b.ffn == 'E';
        write_read(c, u0, U1, T, nx->ac.r, nx->anorm, xn, nmoe ? nx->sr : nullptr, nmoe ? nx->snorm : nullptr, nmoe ? sc : nullptr);
        pre = true;
      } else {
        write(c, u0, U1, T);
      }
    };
    if (y.b.mixer == 'M') gdp(y, T, Sq);
    else attn(y, T, maxn);
    if (!y.b.ffn) { end_write(y.ac, nullptr); continue; }
    if (wr_fuse) write_read(y.ac, u0, nullptr, T, y.fc.r, y.fnorm, fn, nullptr, nullptr, nullptr);
    else { write(y.ac, u0, nullptr, T); read(y.fc.r, y.fnorm, fn, T); }
    if (moe_l) moe(y, T);
    ffn_dense(y, T);
    end_write(y.fc, moe_l ? u1 : nullptr);
  }
  read(fr, fnorm_w, fin, T);
  k_gather_rows<<<dim3(cdiv(cfg.D, 256), n_out), 256, 0, st>>>(fin, otab, fout, cfg.D);
  lin(fout, head, logits, n_out, cfg.V, cfg.D, true);
  CK(cudaEventRecord(ev1, st));
  CK(cudaMemcpyAsync(h_logits, logits, (size_t)n_out * cfg.V * 4, cudaMemcpyDeviceToHost, st));
  CK(cudaStreamSynchronize(st));
  kcheck("step");
  float ms = 0;
  CK(cudaEventElapsedTime(&ms, ev0, ev1));
  return ms / 1000.0;
}

void Model::zero_slot(int s) {
  const size_t C = cfg.convC(), ssz = (size_t)cfg.gH * cfg.dv * cfg.dk;
  for (int i = 0; i < nG; i++) {
    CK(cudaMemsetAsync(cst[i] + (size_t)s * 3 * C, 0, 3 * C * 4, st));
    CK(cudaMemsetAsync(sst[i] + (size_t)s * ssz, 0, ssz * 4, st));
  }
  CK(cudaStreamSynchronize(st));
}

double Model::draft(int slot, const int* tok, const bf16* H, int pos0, int n) {
  std::vector<DRow> rows;
  for (int i = 0; i < n; i++) rows.push_back({slot, pos0 + i, tok[i]});
  return draft(rows, H, {n - 1});
}
// a drafter pass over rows of several sequences (row i: slot, cache position, input token; hidden H[i]); logits for the
// rows in `outs` go to draft_logits() rows 0.. in that order, their output hiddens stay in mh at their row (Mac 4c87db7)
double Model::draft(const std::vector<DRow>& rows, const bf16* H, const std::vector<int>& outs) {
  const int D = cfg.D, n = (int)rows.size(), no = (int)outs.size();
  if (n > max_tokens || no > max_out) DIE("nemochonk: draft pass too large (%d rows, %d outputs)", n, no);
  int maxn = 0;
  for (int i = 0; i < n; i++) {
    int* r4 = h_rtab + (size_t)i * 4; r4[0] = rows[i].slot; r4[1] = rows[i].pos; r4[2] = i; r4[3] = 0;
    h_toks[i] = rows[i].tok >= cfg.V ? 10 : rows[i].tok;  // image rows: the [IMG] embedding
    maxn = std::max(maxn, rows[i].pos + 1);
  }
  memcpy(h_otab, outs.data(), no * 4);
  CK(cudaMemcpyAsync(rtab, h_rtab, (size_t)n * 16, cudaMemcpyHostToDevice, st));
  CK(cudaMemcpyAsync(toks, h_toks, (size_t)n * 4, cudaMemcpyHostToDevice, st));
  CK(cudaMemcpyAsync(otab, h_otab, (size_t)no * 4, cudaMemcpyHostToDevice, st));
  moe_tg = n <= kGroupRows ? n : 0;
  CK(cudaEventRecord(ev0, st));
  k_rms<2><<<n, 256, 0, st>>>(embed, mtp_ne, mcat, D, D, 2 * D, cfg.eps, toks);
  k_rms<0><<<n, 256, 0, st>>>(H, mtp_nh, mcat + D, D, D, 2 * D, cfg.eps, toks);
  lin(mcat, mtp_lin, u0, n, D, 2 * D);
  k_resid<<<cdiv(n * D, 256), 256, 0, st>>>(mres, u0, u0, n * D, 0, 1);
  const Layer& y = mtp;
  k_rms<1><<<n, 256, 0, st>>>(mres, y.anorm, xn, D, D, D, cfg.eps, toks);
  k_rms<1><<<n, 256, 0, st>>>(mres, y.snorm, sc, D, D, D, cfg.eps, toks);
  attn(y, n, maxn);
  k_resid<<<cdiv(n * D, 256), 256, 0, st>>>(mres, u0, u0, n * D, 1, 1);
  k_rms<1><<<n, 256, 0, st>>>(mres, y.fnorm, fn, D, D, D, cfg.eps, toks);
  moe(y, n);
  ffn_dense(y, n);
  k_resid<<<cdiv(n * D, 256), 256, 0, st>>>(mres, u0, u1, n * D, 1, 2);
  k_rms<1><<<n, 256, 0, st>>>(mres, mtp_nf, mh, D, D, D, cfg.eps, toks);
  k_gather_rows<<<dim3(cdiv(D, 256), no), 256, 0, st>>>(mh, otab, fout, D);
  lin(fout, head, dlog, no, cfg.V, D, true);
  CK(cudaEventRecord(ev1, st));
  CK(cudaMemcpyAsync(h_dlog, dlog, (size_t)no * cfg.V * 4, cudaMemcpyDeviceToHost, st));
  CK(cudaStreamSynchronize(st));
  kcheck("draft");
  float ms = 0;
  CK(cudaEventElapsedTime(&ms, ev0, ev1));
  return ms / 1000.0;
}
// rows (indices into src, bf16 [.][D]) copied contiguous into mhin: the drafter's hidden inputs for a batched pass
const bf16* Model::gather_hidden(const bf16* src, const std::vector<int>& rows) {
  memcpy(h_otab, rows.data(), rows.size() * 4);
  CK(cudaMemcpyAsync(otab, h_otab, rows.size() * 4, cudaMemcpyHostToDevice, st));
  k_gather_rows<<<dim3(cdiv(cfg.D, 256), (int)rows.size()), 256, 0, st>>>(src, otab, mhin, cfg.D);
  CK(cudaStreamSynchronize(st));
  return mhin;
}

void Model::enable_spec(int rows) {
  tape_rows = rows;
  const size_t C = cfg.convC(), ss = (size_t)cfg.gH * cfg.dv * cfg.dk;
  for (int i = 0; i < nG; i++) { tapes.push_back(dalloc<float>(rows * ss)); tapec.push_back(dalloc<float>((size_t)rows * 3 * C)); }
}
double Model::commit_rows(int slot, int k) {
  const size_t C = cfg.convC(), ss = (size_t)cfg.gH * cfg.dv * cfg.dk;
  CK(cudaEventRecord(ev0, st));
  for (int i = 0; i < nG; i++) {
    CK(cudaMemcpyAsync(sst[i] + (size_t)slot * ss, tapes[i] + (size_t)k * ss, ss * 4, cudaMemcpyDeviceToDevice, st));
    CK(cudaMemcpyAsync(cst[i] + (size_t)slot * 3 * C, tapec[i] + (size_t)k * 3 * C, 3 * C * 4, cudaMemcpyDeviceToDevice, st));
  }
  CK(cudaEventRecord(ev1, st));
  CK(cudaStreamSynchronize(st));
  float ms = 0;
  CK(cudaEventElapsedTime(&ms, ev0, ev1));
  return ms / 1000.0;
}
size_t Model::state_bytes() const { return (size_t)nG * ((size_t)3 * cfg.convC() * 4 + (size_t)cfg.gH * cfg.dv * cfg.dk * 4); }
void Model::save_state(int s, std::vector<char>& out) const {
  const size_t C = cfg.convC(), cb = 3 * C * 4, sb = (size_t)cfg.gH * cfg.dv * cfg.dk * 4;
  out.resize(state_bytes());
  char* o = out.data();
  for (int i = 0; i < nG; i++) {
    CK(cudaMemcpyAsync(o, (char*)cst[i] + (size_t)s * cb, cb, cudaMemcpyDeviceToHost, st)); o += cb;
    CK(cudaMemcpyAsync(o, (char*)sst[i] + (size_t)s * sb, sb, cudaMemcpyDeviceToHost, st)); o += sb;
  }
  CK(cudaStreamSynchronize(st));
}
void Model::load_state(int s, const std::vector<char>& in) {
  const size_t C = cfg.convC(), cb = 3 * C * 4, sb = (size_t)cfg.gH * cfg.dv * cfg.dk * 4;
  const char* o = in.data();
  for (int i = 0; i < nG; i++) {
    CK(cudaMemcpyAsync((char*)cst[i] + (size_t)s * cb, o, cb, cudaMemcpyHostToDevice, st)); o += cb;
    CK(cudaMemcpyAsync((char*)sst[i] + (size_t)s * sb, o, sb, cudaMemcpyHostToDevice, st)); o += sb;
  }
  CK(cudaStreamSynchronize(st));
}
void Model::copy_slot(int src, int dst, int n_pos) {
  const size_t C = cfg.convC(), ssz = (size_t)cfg.gH * cfg.dv * cfg.dk;
  for (int i = 0; i < nG; i++) {
    CK(cudaMemcpyAsync(cst[i] + (size_t)dst * 3 * C, cst[i] + (size_t)src * 3 * C, 3 * C * 4, cudaMemcpyDeviceToDevice, st));
    CK(cudaMemcpyAsync(sst[i] + (size_t)dst * ssz, sst[i] + (size_t)src * ssz, ssz * 4, cudaMemcpyDeviceToDevice, st));
  }
  const size_t ixe = ixq == 0 ? 4 : ixq == 1 ? 2 : 1, kve = kv8 ? 1 : 2, ctx = max_ctx;
  for (size_t i = 0; i < ixk.size(); i++) {
    CK(cudaMemcpyAsync(ixk[i] + dst * ctx * 128 * ixe, ixk[i] + src * ctx * 128 * ixe, (size_t)n_pos * 128 * ixe, cudaMemcpyDeviceToDevice, st));
    if (ixs[i]) CK(cudaMemcpyAsync(ixs[i] + dst * ctx, ixs[i] + src * ctx, (size_t)n_pos * 4, cudaMemcpyDeviceToDevice, st));
  }
  for (int i = 0; i < nA; i++) {
    const size_t kv = ctx * cfg.Dh * kve;
    CK(cudaMemcpyAsync(kc[i] + dst * kv, kc[i] + src * kv, (size_t)n_pos * cfg.Dh * kve, cudaMemcpyDeviceToDevice, st));
    CK(cudaMemcpyAsync(vc[i] + dst * kv, vc[i] + src * kv, (size_t)n_pos * cfg.Dh * kve, cudaMemcpyDeviceToDevice, st));
    if (kv8) {
      CK(cudaMemcpyAsync(ks[i] + dst * ctx, ks[i] + src * ctx, (size_t)n_pos * 4, cudaMemcpyDeviceToDevice, st));
      CK(cudaMemcpyAsync(vs[i] + dst * ctx, vs[i] + src * ctx, (size_t)n_pos * 4, cudaMemcpyDeviceToDevice, st));
    }
  }
  CK(cudaStreamSynchronize(st));
}
// cache bytes per token per slot: K / V (+ scales) and indexer keys (+ scales) of every attention set (MTP included)
size_t Model::kv_bytes_per_token() const {
  const size_t sets = nA + (has_mtp ? 1 : 0);
  const size_t kvb = kv8 ? 2 * (cfg.Dh + 4) : 2 * cfg.Dh * 2;
  const size_t ixb = !dsa ? 0 : ixq == 0 ? 512 : ixq == 1 ? 256 : 132;
  return sets * (kvb + ixb);
}

}  // namespace nc

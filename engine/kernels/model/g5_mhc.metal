// GLM-5.3-Flash mHC boundary in two launches (refactor P19e; TF 1.3.2's hc_core.boundary shape, design only:
// results/tf-glm5f-decode-2026-11-21 §2 / §5 #4). Replaces, at decode-sized steps, the four launches
//   g5_hc_expand (or m1_comb_hcx_g5) -> g5_hcp_part -> g5_hcp_fin -> g5_rmsnorm
// with
//   g5b_part<MODE>: the pending expand of the previous branch, in place (MODE 1: r [R][D]; MODE 2: the MoE combine
//                   bf16(bf16(sum_k w_k y_k) + shared), as m1_comb_hcx_g5; MODE 0: none), then the 24 mix dot products
//                   and the sum of squares of the 4 x D streams -> 16 partials per row;
//   g5b_fin:        the mixes (pre, post, Sinkhorn comb) as g5_hcp_fin, the collapsed row and the next RMSNorm -> xn.
// Each part threadgroup owns all 4 streams of a range of d, so the in-place expand never races another threadgroup.
// Exact class: fp32 with explicit fma in fixed orders, the reference's bf16 rounding points (X, collapsed row, the
// norm's x * r), batch invariant (nothing crosses rows). Build with -fno-fast-math -ffp-contract=off.
#include <metal_stdlib>
using namespace metal;

struct G5bArgs { int R, D, n; float eps, neps; int pad; };  // n: Sinkhorn iterations; eps: mHC norm; neps: RMSNorm

// grid (16, R) threadgroups of 256: chunk c covers d in [c * D / 16, (c + 1) * D / 16) of every stream.
template <int MODE, typename FT>  // FT: the fn matrix's storage (float, or bfloat when every value is bf16-exact: P19q)
kernel void g5b_part(device bfloat* X [[buffer(0)]], device const FT* fn [[buffer(1)]], device float* part [[buffer(2)]],
                     device const bfloat* r [[buffer(3)]], device const bfloat* y [[buffer(4)]],
                     device const bfloat* ysh [[buffer(5)]], device const float* rw [[buffer(6)]],
                     device const float* post [[buffer(7)]], device const float* comb [[buffer(8)]],
                     constant G5bArgs& a [[buffer(9)]], uint2 tg [[threadgroup_position_in_grid]],
                     uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                     uint sg [[simdgroup_index_in_threadgroup]]) {
  constexpr int TOPK = 8;
  const int D = a.D, W = 4 * D, c = (int)tg.x, t = (int)tg.y, CH = D / 16;
  device bfloat* xr = X + (size_t)t * W;
  threadgroup float red[8][25];
  float acc[25];
  for (int j = 0; j < 25; j++) acc[j] = 0.f;
  for (int d = c * CH + (int)tid; d < (c + 1) * CH; d += 256) {
    float xs[4];
    for (int s = 0; s < 4; s++) xs[s] = float(xr[(size_t)s * D + d]);
    if (MODE != 0) {
      float rv;
      if (MODE == 1) {
        rv = float(r[(size_t)t * D + d]);
      } else {
        float v = 0.f;
        for (int k = 0; k < TOPK; k++) v = fma(rw[t * TOPK + k], float(y[((size_t)t * TOPK + k) * D + d]), v);
        rv = float(bfloat(float(bfloat(v)) + float(ysh[(size_t)t * D + d])));
      }
      float nx[4];
      for (int i = 0; i < 4; i++) {
        float v = post[t * 4 + i] * rv;
        for (int j = 0; j < 4; j++) v = fma(comb[t * 16 + j * 4 + i], xs[j], v);
        nx[i] = float(bfloat(v));
      }
      for (int i = 0; i < 4; i++) { xs[i] = nx[i]; xr[(size_t)i * D + d] = bfloat(nx[i]); }
    }
    for (int s = 0; s < 4; s++) {
      const float v = xs[s];
      acc[24] = fma(v, v, acc[24]);
      device const FT* f = fn + (size_t)s * D + d;
      for (int j = 0; j < 24; j++) acc[j] = fma(v, float(f[(size_t)j * W]), acc[j]);
    }
  }
  for (int j = 0; j < 25; j++) { const float s = simd_sum(acc[j]); if (lane == 0) red[sg][j] = s; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < 25) {
    float s = 0.f;
    for (int k = 0; k < 8; k++) s += red[k][tid];
    part[((size_t)t * 16 + c) * 25 + tid] = s;
  }
}

// g5b_fin_ser: the first P19e version (one thread computes the mixes and the Sinkhorn; ~30 us a boundary at B=1,
// laptop), kept to byte-check g5b_fin. grid R threadgroups of 256 (D <= 8192). xn = bf16(w * bf16(xc * rsqrt(mean xc^2 + neps))), xc = bf16(sum_i pre_i X_i).
kernel void g5b_fin_ser(device const bfloat* X [[buffer(0)]], device const float* part [[buffer(1)]],
                    device const float* base [[buffer(2)]], device const float* scale [[buffer(3)]],
                    device const bfloat* nw [[buffer(4)]], device bfloat* xn [[buffer(5)]], device float* post [[buffer(6)]],
                    device float* comb [[buffer(7)]], constant G5bArgs& a [[buffer(8)]],
                    uint t [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  const int D = a.D, W = 4 * D;
  threadgroup float tg_pre[4], red[8];
  if (tid == 0) {
    float m[25];
    for (int j = 0; j < 25; j++) { float s = 0.f; for (int c = 0; c < 16; c++) s += part[((size_t)t * 16 + c) * 25 + j]; m[j] = s; }
    const float rr = rsqrt(m[24] / W + a.eps);
    for (int j = 0; j < 24; j++) m[j] *= rr;
    const float eps = 1e-6f;
    for (int i = 0; i < 4; i++) {
      tg_pre[i] = 1.f / (1.f + exp(-fma(m[i], scale[0], base[i]))) + eps;
      post[(size_t)t * 4 + i] = 2.f / (1.f + exp(-fma(m[4 + i], scale[1], base[4 + i])));
    }
    float cm[4][4];
    for (int i = 0; i < 4; i++) {
      float mx = -INFINITY;
      for (int j = 0; j < 4; j++) { cm[i][j] = fma(m[8 + i * 4 + j], scale[2], base[8 + i * 4 + j]); mx = max(mx, cm[i][j]); }
      float s = 0.f;
      for (int j = 0; j < 4; j++) { cm[i][j] = exp(cm[i][j] - mx); s += cm[i][j]; }
      for (int j = 0; j < 4; j++) cm[i][j] = cm[i][j] / s + eps;
    }
    for (int j = 0; j < 4; j++) { float s = 0.f; for (int i = 0; i < 4; i++) s += cm[i][j]; for (int i = 0; i < 4; i++) cm[i][j] /= s + eps; }
    for (int it = 1; it < a.n; it++) {
      for (int i = 0; i < 4; i++) { float s = 0.f; for (int j = 0; j < 4; j++) s += cm[i][j]; for (int j = 0; j < 4; j++) cm[i][j] /= s + eps; }
      for (int j = 0; j < 4; j++) { float s = 0.f; for (int i = 0; i < 4; i++) s += cm[i][j]; for (int i = 0; i < 4; i++) cm[i][j] /= s + eps; }
    }
    for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) comb[(size_t)t * 16 + i * 4 + j] = cm[i][j];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  device const bfloat* xr = X + (size_t)t * W;
  constexpr int PT = 32;  // values a thread (D <= 256 * PT)
  float xc[PT], ss = 0.f;
  for (int k = 0; k < PT; k++) {
    const int d = (int)tid + 256 * k;
    if (d >= D) break;
    float v = 0.f;
    for (int i = 0; i < 4; i++) v = fma(tg_pre[i], float(xr[(size_t)i * D + d]), v);
    xc[k] = float(bfloat(v));
    ss = fma(xc[k], xc[k], ss);
  }
  ss = simd_sum(ss);
  if (lane == 0) red[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tot = 0.f;
  for (int s = 0; s < 8; s++) tot += red[s];
  const float rn = rsqrt(tot / D + a.neps);
  for (int k = 0; k < PT; k++) {
    const int d = (int)tid + 256 * k;
    if (d >= D) break;
    xn[(size_t)t * D + d] = bfloat(float(nw[d]) * float(bfloat(xc[k] * rn)));
  }
}

// grid R threadgroups of 256 (D <= 8192). xn = bf16(w * bf16(xc * rsqrt(mean xc^2 + neps))), xc = bf16(sum_i pre_i X_i).
// The mixes and the Sinkhorn run on simdgroup 0, one lane per value (P19o): lane j sums mix j's 16 partials, lanes
// 0..15 own comb element (i = lane / 4, j = lane % 4) and form each row / column sum from shuffles in g5b_fin_ser's
// order (0 + v0 + v1 + v2 + v3), so every value is computed by the same operations in the same order: bytes equal
// g5b_fin_ser's (~30 us -> a few us a boundary: the serial version spent its time on ~700 IEEE divisions in one thread).
kernel void g5b_fin(device const bfloat* X [[buffer(0)]], device const float* part [[buffer(1)]],
                    device const float* base [[buffer(2)]], device const float* scale [[buffer(3)]],
                    device const bfloat* nw [[buffer(4)]], device bfloat* xn [[buffer(5)]], device float* post [[buffer(6)]],
                    device float* comb [[buffer(7)]], constant G5bArgs& a [[buffer(8)]],
                    uint t [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  const int D = a.D, W = 4 * D;
  threadgroup float tg_pre[4], red[8];
  if (sg == 0) {
    const int L = (int)lane;
    float mj = 0.f;
    if (L < 25) for (int c = 0; c < 16; c++) mj += part[((size_t)t * 16 + c) * 25 + L];
    const float rr = rsqrt(simd_shuffle(mj, 24) / W + a.eps);
    mj *= rr;
    const float eps = 1e-6f;
    if (L < 4) tg_pre[L] = 1.f / (1.f + exp(-fma(mj, scale[0], base[L]))) + eps;
    else if (L < 8) post[(size_t)t * 4 + L - 4] = 2.f / (1.f + exp(-fma(mj, scale[1], base[L])));
    const int q = L & 15, i = q >> 2, j = q & 3;
    float c = fma(simd_shuffle(mj, (ushort)(8 + q)), scale[2], base[8 + q]);
    float mx = -INFINITY;
    for (int k = 0; k < 4; k++) mx = max(mx, simd_shuffle(c, (ushort)(i * 4 + k)));
    c = exp(c - mx);
    float s = 0.f;
    for (int k = 0; k < 4; k++) s += simd_shuffle(c, (ushort)(i * 4 + k));
    c = c / s + eps;
    s = 0.f;
    for (int k = 0; k < 4; k++) s += simd_shuffle(c, (ushort)(k * 4 + j));
    c /= s + eps;
    for (int it = 1; it < a.n; it++) {
      s = 0.f;
      for (int k = 0; k < 4; k++) s += simd_shuffle(c, (ushort)(i * 4 + k));
      c /= s + eps;
      s = 0.f;
      for (int k = 0; k < 4; k++) s += simd_shuffle(c, (ushort)(k * 4 + j));
      c /= s + eps;
    }
    if (L < 16) comb[(size_t)t * 16 + L] = c;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  device const bfloat* xr = X + (size_t)t * W;
  constexpr int PT = 32;  // values a thread (D <= 256 * PT)
  float xc[PT], ss = 0.f;
  for (int k = 0; k < PT; k++) {
    const int d = (int)tid + 256 * k;
    if (d >= D) break;
    float v = 0.f;
    for (int i = 0; i < 4; i++) v = fma(tg_pre[i], float(xr[(size_t)i * D + d]), v);
    xc[k] = float(bfloat(v));
    ss = fma(xc[k], xc[k], ss);
  }
  ss = simd_sum(ss);
  if (lane == 0) red[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tot = 0.f;
  for (int s = 0; s < 8; s++) tot += red[s];
  const float rn = rsqrt(tot / D + a.neps);
  for (int k = 0; k < PT; k++) {
    const int d = (int)tid + 256 * k;
    if (d >= D) break;
    xn[(size_t)t * D + d] = bfloat(float(nw[d]) * float(bfloat(xc[k] * rn)));
  }
}


// g5b_fin1k (P19s): g5b_fin for D = 4096 on 1024 threads, same bytes. Simdgroup 0 runs g5b_fin's head while every
// thread already holds its 4 x 4 stream values; the collapse runs 4 values a thread into threadgroup memory, and the
// RMSNorm's sum of squares is then taken by threads 0..255 in g5b_fin's order (thread t: d = t + 256 k, k ascending;
// simd_sum per simdgroup; simdgroups 0..7 in order). Studio PROF: g5b_fin 26.7 us a call (91 a step at B=1).
kernel void g5b_fin1k(device const bfloat* X [[buffer(0)]], device const float* part [[buffer(1)]],
                      device const float* base [[buffer(2)]], device const float* scale [[buffer(3)]],
                      device const bfloat* nw [[buffer(4)]], device bfloat* xn [[buffer(5)]], device float* post [[buffer(6)]],
                      device float* comb [[buffer(7)]], constant G5bArgs& a [[buffer(8)]],
                      uint t [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  constexpr int D = 4096, W = 4 * D, PT = D / 1024;
  threadgroup float tg_pre[4], red[8], xs[D];
  device const bfloat* xr = X + (size_t)t * W;
  float xv[PT][4];
#pragma unroll
  for (int k = 0; k < PT; k++)
#pragma unroll
    for (int i = 0; i < 4; i++) xv[k][i] = float(xr[(size_t)i * D + (int)tid + 1024 * k]);
  if (sg == 0) {
    const int L = (int)lane;
    float mj = 0.f;
    if (L < 25) for (int c = 0; c < 16; c++) mj += part[((size_t)t * 16 + c) * 25 + L];
    const float rr = rsqrt(simd_shuffle(mj, 24) / W + a.eps);
    mj *= rr;
    const float eps = 1e-6f;
    if (L < 4) tg_pre[L] = 1.f / (1.f + exp(-fma(mj, scale[0], base[L]))) + eps;
    else if (L < 8) post[(size_t)t * 4 + L - 4] = 2.f / (1.f + exp(-fma(mj, scale[1], base[L])));
    const int q = L & 15, i = q >> 2, j = q & 3;
    float c = fma(simd_shuffle(mj, (ushort)(8 + q)), scale[2], base[8 + q]);
    float mx = -INFINITY;
    for (int k = 0; k < 4; k++) mx = max(mx, simd_shuffle(c, (ushort)(i * 4 + k)));
    c = exp(c - mx);
    float s = 0.f;
    for (int k = 0; k < 4; k++) s += simd_shuffle(c, (ushort)(i * 4 + k));
    c = c / s + eps;
    s = 0.f;
    for (int k = 0; k < 4; k++) s += simd_shuffle(c, (ushort)(k * 4 + j));
    c /= s + eps;
    for (int it = 1; it < a.n; it++) {
      s = 0.f;
      for (int k = 0; k < 4; k++) s += simd_shuffle(c, (ushort)(i * 4 + k));
      c /= s + eps;
      s = 0.f;
      for (int k = 0; k < 4; k++) s += simd_shuffle(c, (ushort)(k * 4 + j));
      c /= s + eps;
    }
    if (L < 16) comb[(size_t)t * 16 + L] = c;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
  for (int k = 0; k < PT; k++) {
    float v = 0.f;
#pragma unroll
    for (int i = 0; i < 4; i++) v = fma(tg_pre[i], xv[k][i], v);
    xs[(int)tid + 1024 * k] = float(bfloat(v));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < 256) {
    float ss = 0.f;
    for (int k = 0; k < D / 256; k++) { const float c = xs[(int)tid + 256 * k]; ss = fma(c, c, ss); }
    ss = simd_sum(ss);
    if (lane == 0) red[sg] = ss;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tot = 0.f;
  for (int s = 0; s < 8; s++) tot += red[s];
  const float rn = rsqrt(tot / D + a.neps);
#pragma unroll
  for (int k = 0; k < PT; k++) {
    const int d = (int)tid + 1024 * k;
    xn[(size_t)t * D + d] = bfloat(float(nw[d]) * float(bfloat(xs[d] * rn)));
  }
}

// g5b_part2 (P19t): g5b_part on 8x the threadgroups, same bytes. g5b_part's unit of summation is one simdgroup: for
// D = 4096 (CH = 256) each thread owns one d, its 25 values are fma chains over the 4 streams in order, then simd_sum
// over 32 consecutive d, then the 8 simdgroups of a chunk in order, then the 16 chunks in order (g5b_fin). Here a
// threadgroup owns one such simdgroup range (c2 = 0..127 -> d in [32 c2, 32 c2 + 32)) and splits the 25 values over 4
// simdgroups (6, 6, 6, 7 values); the expand of stream i is done by simdgroup i into threadgroup memory (same ops as
// g5b_part's nx[i]), and each simd_sum lands in part2[t][c2][j]. g5b_fin1k2 adds the 8 simd_sums of a chunk from 0 in
// order, then the 16 chunks from 0 in order: g5b_part + g5b_fin's sequence. D = 4096 only (one d a thread).
template <int MODE, typename FT>
kernel void g5b_part2(device bfloat* X [[buffer(0)]], device const FT* fn [[buffer(1)]], device float* part [[buffer(2)]],
                      device const bfloat* r [[buffer(3)]], device const bfloat* y [[buffer(4)]],
                      device const bfloat* ysh [[buffer(5)]], device const float* rw [[buffer(6)]],
                      device const float* post [[buffer(7)]], device const float* comb [[buffer(8)]],
                      constant G5bArgs& a [[buffer(9)]], uint2 tg [[threadgroup_position_in_grid]],
                      uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  constexpr int TOPK = 8, D = 4096, W = 4 * D;
  const int c2 = (int)tg.x, t = (int)tg.y, d = c2 * 32 + (int)lane, i = (int)sg;
  device bfloat* xr = X + (size_t)t * W;
  threadgroup float xs[4][32];
  if (MODE == 0) {
    xs[i][lane] = float(xr[(size_t)i * D + d]);
  } else {
    float x4[4];
    for (int s = 0; s < 4; s++) x4[s] = float(xr[(size_t)s * D + d]);
    float rv;
    if (MODE == 1) {
      rv = float(r[(size_t)t * D + d]);
    } else {
      float v = 0.f;
      for (int k = 0; k < TOPK; k++) v = fma(rw[t * TOPK + k], float(y[((size_t)t * TOPK + k) * D + d]), v);
      rv = float(bfloat(float(bfloat(v)) + float(ysh[(size_t)t * D + d])));
    }
    float v = post[t * 4 + i] * rv;
    for (int j = 0; j < 4; j++) v = fma(comb[t * 16 + j * 4 + i], x4[j], v);
    xs[i][lane] = float(bfloat(v));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);  // every simdgroup has read the old streams before any is rewritten
  if (MODE != 0) xr[(size_t)i * D + d] = bfloat(xs[i][lane]);
  const int j0 = 6 * i, nj = i == 3 ? 7 : 6;  // simdgroup 3: mixes 18..23 and the sum of squares (24)
  float acc[7];
  for (int q = 0; q < 7; q++) acc[q] = 0.f;
  for (int s = 0; s < 4; s++) {
    const float v = xs[s][lane];
    device const FT* f = fn + (size_t)s * D + d;
    for (int q = 0; q < 6; q++) acc[q] = fma(v, float(f[(size_t)(j0 + q) * W]), acc[q]);
    if (i == 3) acc[6] = fma(v, v, acc[6]);
  }
  device float* pp = part + ((size_t)t * 128 + c2) * 25 + j0;
  for (int q = 0; q < 7; q++) {
    if (q >= nj) break;
    const float s = simd_sum(acc[q]);
    if (lane == 0) pp[q] = s;
  }
}

// g5b_fin1k2: g5b_fin1k over g5b_part2's 128 x 25 partials a row (same bytes as g5b_part + g5b_fin1k).
kernel void g5b_fin1k2(device const bfloat* X [[buffer(0)]], device const float* part [[buffer(1)]],
                       device const float* base [[buffer(2)]], device const float* scale [[buffer(3)]],
                       device const bfloat* nw [[buffer(4)]], device bfloat* xn [[buffer(5)]], device float* post [[buffer(6)]],
                       device float* comb [[buffer(7)]], constant G5bArgs& a [[buffer(8)]],
                       uint t [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  constexpr int D = 4096, W = 4 * D, PT = D / 1024;
  threadgroup float tg_pre[4], red[8], xs[D], cs[16][25];
  device const bfloat* xr = X + (size_t)t * W;
  float xv[PT][4];
#pragma unroll
  for (int k = 0; k < PT; k++)
#pragma unroll
    for (int i = 0; i < 4; i++) xv[k][i] = float(xr[(size_t)i * D + (int)tid + 1024 * k]);
  if (tid < 400) {  // chunk c's value j: its 8 simdgroup sums from 0 in order (g5b_part's red loop)
    const int c = (int)tid / 25, j = (int)tid % 25;
    device const float* p = part + ((size_t)t * 128 + c * 8) * 25 + j;
    float s = 0.f;
    for (int k = 0; k < 8; k++) s += p[k * 25];
    cs[c][j] = s;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0) {
    const int L = (int)lane;
    float mj = 0.f;
    if (L < 25) for (int c = 0; c < 16; c++) mj += cs[c][L];
    const float rr = rsqrt(simd_shuffle(mj, 24) / W + a.eps);
    mj *= rr;
    const float eps = 1e-6f;
    if (L < 4) tg_pre[L] = 1.f / (1.f + exp(-fma(mj, scale[0], base[L]))) + eps;
    else if (L < 8) post[(size_t)t * 4 + L - 4] = 2.f / (1.f + exp(-fma(mj, scale[1], base[L])));
    const int q = L & 15, i = q >> 2, j = q & 3;
    float c = fma(simd_shuffle(mj, (ushort)(8 + q)), scale[2], base[8 + q]);
    float mx = -INFINITY;
    for (int k = 0; k < 4; k++) mx = max(mx, simd_shuffle(c, (ushort)(i * 4 + k)));
    c = exp(c - mx);
    float s = 0.f;
    for (int k = 0; k < 4; k++) s += simd_shuffle(c, (ushort)(i * 4 + k));
    c = c / s + eps;
    s = 0.f;
    for (int k = 0; k < 4; k++) s += simd_shuffle(c, (ushort)(k * 4 + j));
    c /= s + eps;
    for (int it = 1; it < a.n; it++) {
      s = 0.f;
      for (int k = 0; k < 4; k++) s += simd_shuffle(c, (ushort)(i * 4 + k));
      c /= s + eps;
      s = 0.f;
      for (int k = 0; k < 4; k++) s += simd_shuffle(c, (ushort)(k * 4 + j));
      c /= s + eps;
    }
    if (L < 16) comb[(size_t)t * 16 + L] = c;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
  for (int k = 0; k < PT; k++) {
    float v = 0.f;
#pragma unroll
    for (int i = 0; i < 4; i++) v = fma(tg_pre[i], xv[k][i], v);
    xs[(int)tid + 1024 * k] = float(bfloat(v));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < 256) {
    float ss = 0.f;
    for (int k = 0; k < D / 256; k++) { const float c = xs[(int)tid + 256 * k]; ss = fma(c, c, ss); }
    ss = simd_sum(ss);
    if (lane == 0) red[sg] = ss;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tot = 0.f;
  for (int s = 0; s < 8; s++) tot += red[s];
  const float rn = rsqrt(tot / D + a.neps);
#pragma unroll
  for (int k = 0; k < PT; k++) {
    const int d = (int)tid + 1024 * k;
    xn[(size_t)t * D + d] = bfloat(float(nw[d]) * float(bfloat(xs[d] * rn)));
  }
}

// P19u (G5_BDSK): g5b_fin1k2's work in two independent parts, same bytes. g5b_fin3_body = g5b_fin1k2 without the
// Sinkhorn (simdgroup 0: the mix sums, pre, post; then the collapse and the RMSNorm -> xn); g5b_sk_body = the Sinkhorn
// comb from the same partials (the same sums in the same order, then g5b_fin1k2's comb code). comb is read only by the
// next boundary's expand, so the Sinkhorn's dependent chain need not precede the collapse: G5_BDSK=1 runs both in one
// launch on two threadgroups a row (g5b_fin1k4); G5_BDSK=2 dispatches g5b_sk2 without a barrier before the next kernel
// on a concurrent encoder (g5b_fin1k3 + g5b_sk2). Nothing crosses threadgroups.
struct G5bFinTg { float tg_pre[4], red[8], xs[4096], cs[16][25]; };
static inline void g5b_fin3_body(device const bfloat* X, device const float* part, device const float* base,
                                 device const float* scale, device const bfloat* nw, device bfloat* xn, device float* post,
                                 constant G5bArgs& a, uint t, uint tid, uint lane, uint sg, threadgroup G5bFinTg& m) {
  constexpr int D = 4096, W = 4 * D, PT = D / 1024;
  device const bfloat* xr = X + (size_t)t * W;
  float xv[PT][4];
#pragma unroll
  for (int k = 0; k < PT; k++)
#pragma unroll
    for (int i = 0; i < 4; i++) xv[k][i] = float(xr[(size_t)i * D + (int)tid + 1024 * k]);
  if (tid < 400) {  // chunk c's value j: its 8 simdgroup sums from 0 in order (g5b_part's red loop)
    const int c = (int)tid / 25, j = (int)tid % 25;
    device const float* p = part + ((size_t)t * 128 + c * 8) * 25 + j;
    float s = 0.f;
    for (int k = 0; k < 8; k++) s += p[k * 25];
    m.cs[c][j] = s;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0) {
    const int L = (int)lane;
    float mj = 0.f;
    if (L < 25) for (int c = 0; c < 16; c++) mj += m.cs[c][L];
    const float rr = rsqrt(simd_shuffle(mj, 24) / W + a.eps);
    mj *= rr;
    const float eps = 1e-6f;
    if (L < 4) m.tg_pre[L] = 1.f / (1.f + exp(-fma(mj, scale[0], base[L]))) + eps;
    else if (L < 8) post[(size_t)t * 4 + L - 4] = 2.f / (1.f + exp(-fma(mj, scale[1], base[L])));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
  for (int k = 0; k < PT; k++) {
    float v = 0.f;
#pragma unroll
    for (int i = 0; i < 4; i++) v = fma(m.tg_pre[i], xv[k][i], v);
    m.xs[(int)tid + 1024 * k] = float(bfloat(v));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < 256) {
    float ss = 0.f;
    for (int k = 0; k < D / 256; k++) { const float c = m.xs[(int)tid + 256 * k]; ss = fma(c, c, ss); }
    ss = simd_sum(ss);
    if (lane == 0) m.red[sg] = ss;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tot = 0.f;
  for (int s = 0; s < 8; s++) tot += m.red[s];
  const float rn = rsqrt(tot / D + a.neps);
#pragma unroll
  for (int k = 0; k < PT; k++) {
    const int d = (int)tid + 1024 * k;
    xn[(size_t)t * D + d] = bfloat(float(nw[d]) * float(bfloat(m.xs[d] * rn)));
  }
}
// The Sinkhorn comb from the partials (every thread of the threadgroup reaches the one barrier; >= 400 threads).
static inline void g5b_sk_body(device const float* part, device const float* base, device const float* scale,
                               device float* comb, constant G5bArgs& a, uint t, uint tid, uint lane, uint sg,
                               threadgroup G5bFinTg& m) {
  constexpr int D = 4096, W = 4 * D;
  if (tid < 400) {
    const int c = (int)tid / 25, j = (int)tid % 25;
    device const float* p = part + ((size_t)t * 128 + c * 8) * 25 + j;
    float s = 0.f;
    for (int k = 0; k < 8; k++) s += p[k * 25];
    m.cs[c][j] = s;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg != 0) return;
  const int L = (int)lane;
  float mj = 0.f;
  if (L < 25) for (int c = 0; c < 16; c++) mj += m.cs[c][L];
  const float rr = rsqrt(simd_shuffle(mj, 24) / W + a.eps);
  mj *= rr;
  const float eps = 1e-6f;
  const int q = L & 15, i = q >> 2, j = q & 3;
  float c = fma(simd_shuffle(mj, (ushort)(8 + q)), scale[2], base[8 + q]);
  float mx = -INFINITY;
  for (int k = 0; k < 4; k++) mx = max(mx, simd_shuffle(c, (ushort)(i * 4 + k)));
  c = exp(c - mx);
  float s = 0.f;
  for (int k = 0; k < 4; k++) s += simd_shuffle(c, (ushort)(i * 4 + k));
  c = c / s + eps;
  s = 0.f;
  for (int k = 0; k < 4; k++) s += simd_shuffle(c, (ushort)(k * 4 + j));
  c /= s + eps;
  for (int it = 1; it < a.n; it++) {
    s = 0.f;
    for (int k = 0; k < 4; k++) s += simd_shuffle(c, (ushort)(i * 4 + k));
    c /= s + eps;
    s = 0.f;
    for (int k = 0; k < 4; k++) s += simd_shuffle(c, (ushort)(k * 4 + j));
    c /= s + eps;
  }
  if (L < 16) comb[(size_t)t * 16 + L] = c;
}
#define G5B_FINARGS                                                                                                    \
  device const bfloat *X [[buffer(0)]], device const float *part [[buffer(1)]], device const float *base [[buffer(2)]], \
      device const float *scale [[buffer(3)]], device const bfloat *nw [[buffer(4)]], device bfloat *xn [[buffer(5)]],  \
      device float *post [[buffer(6)]], device float *comb [[buffer(7)]], constant G5bArgs &a [[buffer(8)]]
kernel void g5b_fin1k3(G5B_FINARGS, uint t [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup G5bFinTg m;
  g5b_fin3_body(X, part, base, scale, nw, xn, post, a, t, tid, lane, sg, m);
}
kernel void g5b_sk2(G5B_FINARGS, uint t [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup G5bFinTg m;
  g5b_sk_body(part, base, scale, comb, a, t, tid, lane, sg, m);
}
// g5b_fin1k4 (P19u, G5_BDSK=1): grid (R, 2) threadgroups of 1024: y = 0 runs g5b_fin1k3 (collapse + RMSNorm -> xn,
// post), y = 1 runs the Sinkhorn comb. Two independent threadgroups a row (nothing passes between them), one launch:
// the Sinkhorn's dependent chain runs beside the collapse instead of before it. Same bytes as g5b_fin1k2.
kernel void g5b_fin1k4(G5B_FINARGS, uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup G5bFinTg m;
  if (tg.y == 0) g5b_fin3_body(X, part, base, scale, nw, xn, post, a, tg.x, tid, lane, sg, m);
  else g5b_sk_body(part, base, scale, comb, a, tg.x, tid, lane, sg, m);
}

#define G5B_PART2(MODE, FT, sfx)                                                                                        \
  template [[host_name("g5b_part2" #MODE sfx)]] kernel void g5b_part2<MODE, FT>(                                       \
      device bfloat*, device const FT*, device float*, device const bfloat*, device const bfloat*,                     \
      device const bfloat*, device const float*, device const float*, device const float*, constant G5bArgs&, uint2,   \
      uint, uint);
G5B_PART2(0, float, "")
G5B_PART2(1, float, "")
G5B_PART2(2, float, "")
G5B_PART2(0, bfloat, "h")
G5B_PART2(1, bfloat, "h")
G5B_PART2(2, bfloat, "h")

#define G5B_PART(MODE, FT, sfx)                                                                                         \
  template [[host_name("g5b_part" #MODE sfx)]] kernel void g5b_part<MODE, FT>(                                         \
      device bfloat*, device const FT*, device float*, device const bfloat*, device const bfloat*,                     \
      device const bfloat*, device const float*, device const float*, device const float*, constant G5bArgs&, uint2,   \
      uint, uint, uint);
G5B_PART(0, float, "")
G5B_PART(1, float, "")
G5B_PART(2, float, "")
G5B_PART(0, bfloat, "h")
G5B_PART(1, bfloat, "h")
G5B_PART(2, bfloat, "h")

// Affine (MLX) quantized row dot products for decode kernels: one lane reads 8 bytes of a weight row per step (4-bit:
// 16 values, 8-bit: 8 values), as MLX's qmv_fast; a simdgroup covers 32 x 8 bytes per row per step. Weights are MLX
// affine, group 64: w = s * q + b, Wq packed little-endian (4-bit: element j of a uint32 at bits 4j; 8-bit: byte j).
//
// Exactness (kernels that include this build with -fno-fast-math -ffp-contract=off):
// - x is bf16, q an integer of <= 8 bits, so every product x * q is exact in fp32; 4-bit x is pre-scaled by 16^-j,
//   which is exact (power of two), so a nibble can be masked in place (w & 0xf0 = 16 q).
// - Sums are sequential fp32 in a fixed order; the row result per lane is s * dot + b * sum(x); lanes are added by
//   simd_sum. Nothing depends on the grid, the batch or the other rows, so callers are batch invariant.
// FLIP: the weights were XOR-flipped at load for an int8-activation kernel (W4A8: q ^ 8, W8A8: q ^ 0x80); undone here.
#pragma once
#include <metal_stdlib>
using namespace metal;

template <int BITS> struct QStep {
  static constant constexpr int V = BITS == 4 ? 16 : 8;  // values per lane per step
  static constant constexpr int K = 32 * V;              // values per simdgroup per step (K must be a multiple)
  static constant constexpr int LPG = 64 / V;            // lanes per quantization group
};

// x slice of one lane (V values at p) -> xt (pre-scaled for 4-bit); returns the fp32 sum of the V values (sequential).
template <int BITS, typename P> inline float qload(P p, thread float* xt);
template <> inline float qload<4, device const bfloat*>(device const bfloat* p, thread float* xt) {
  float s = 0.f;
#pragma unroll
  for (int i = 0; i < 16; i += 4) {
    const bfloat4 v = *(device const bfloat4*)(p + i);
    const float a = v.x, b = v.y, c = v.z, d = v.w;
    s += a; s += b; s += c; s += d;
    xt[i] = a; xt[i + 1] = b * 0.0625f; xt[i + 2] = c * 0.00390625f; xt[i + 3] = d * 0.000244140625f;
  }
  return s;
}
template <> inline float qload<8, device const bfloat*>(device const bfloat* p, thread float* xt) {
  float s = 0.f;
  const bfloat4 v0 = *(device const bfloat4*)p, v1 = *(device const bfloat4*)(p + 4);
  xt[0] = v0.x; xt[1] = v0.y; xt[2] = v0.z; xt[3] = v0.w; xt[4] = v1.x; xt[5] = v1.y; xt[6] = v1.z; xt[7] = v1.w;
#pragma unroll
  for (int i = 0; i < 8; i++) s += xt[i];
  return s;
}
// Threadgroup-memory x (fp32 values that are bf16-exact), same arithmetic.
template <> inline float qload<4, threadgroup const float*>(threadgroup const float* p, thread float* xt) {
  float s = 0.f;
#pragma unroll
  for (int i = 0; i < 16; i += 4) {
    const float a = p[i], b = p[i + 1], c = p[i + 2], d = p[i + 3];
    s += a; s += b; s += c; s += d;
    xt[i] = a; xt[i + 1] = b * 0.0625f; xt[i + 2] = c * 0.00390625f; xt[i + 3] = d * 0.000244140625f;
  }
  return s;
}
template <> inline float qload<8, threadgroup const float*>(threadgroup const float* p, thread float* xt) {
  float s = 0.f;
#pragma unroll
  for (int i = 0; i < 8; i++) { xt[i] = p[i]; s += xt[i]; }
  return s;
}

// One lane's 8 weight bytes (already loaded as uint2) dotted with xt: sum q_i * x_i (exact products, fma chain).
template <int BITS, bool FLIP> inline float qdot(uint2 w, thread const float* xt);
template <> inline float qdot<4, false>(uint2 w, thread const float* xt) {
  float a = 0.f;
  const uint u[2] = {w.x, w.y};
#pragma unroll
  for (int h = 0; h < 2; h++)
#pragma unroll
    for (int j = 0; j < 2; j++) {
      const uint v = (u[h] >> (16 * j)) & 0xffffu;
      const thread float* x = xt + 8 * h + 4 * j;
      a = fma(x[0], float(v & 0x000fu), a);
      a = fma(x[1], float(v & 0x00f0u), a);
      a = fma(x[2], float(v & 0x0f00u), a);
      a = fma(x[3], float(v & 0xf000u), a);
    }
  return a;
}
template <> inline float qdot<4, true>(uint2 w, thread const float* xt) {
  return qdot<4, false>(w ^ uint2(0x88888888u), xt);
}
template <> inline float qdot<8, false>(uint2 w, thread const float* xt) {
  float a = 0.f;
#pragma unroll
  for (int i = 0; i < 4; i++) a = fma(xt[i], float((w.x >> (8 * i)) & 0xffu), a);
#pragma unroll
  for (int i = 0; i < 4; i++) a = fma(xt[4 + i], float((w.y >> (8 * i)) & 0xffu), a);
  return a;
}
template <> inline float qdot<8, true>(uint2 w, thread const float* xt) {
  return qdot<8, false>(w ^ uint2(0x80808080u), xt);
}
// The lane's contribution of one group slice: s * dot + b * sum(x) (two products, one add; no contraction).
inline float qpart(float s, float b, float dot, float sx) {
  const float t1 = s * dot, t2 = b * sx;
  return t1 + t2;
}

inline float sigmoid_f(float x) { return 1.f / (1.f + exp(-x)); }  // precise exp (-fno-fast-math)

// Weight-row dot products for RPS rows of one matrix pair (gate/up) or one matrix (down), MAXB input rows.
// rows[m]: the input row index of member m (its row in x), or -1.
// PF > 0 (read-ahead, 23 Nov; cold weight reads on a Mac Studio M5 Ultra 512 GB): the weight words of block b + PF are loaded before
// block b is computed (blocks 0..PF before the first), so up to PF + 1 blocks of every row are in flight at once. The
// same operands in the same order: the same bits. PF = 0 is the original loop, unchanged.
template <int BITS, bool FLIP, int K, int RPS, int MAXB, int PF = 0>
inline void dot2(device const bfloat* x, thread const int* rows, device const uchar* gw, device const bfloat* gs,
                 device const bfloat* gz, device const uchar* uw, device const bfloat* us, device const bfloat* uz,
                 uint lane, thread float* ag, thread float* au) {
  constexpr int V = QStep<BITS>::V, SK = QStep<BITS>::K, NB = K / SK, RBY = K * BITS / 8, KG = K / 64, GPS = SK / 64;
  const int g0 = (int)lane / QStep<BITS>::LPG;
#pragma unroll
  for (int i = 0; i < RPS * MAXB; i++) { ag[i] = 0.f; au[i] = 0.f; }
  gw += lane * 8; uw += lane * 8;
  if (PF > 0) {
    constexpr int NA = PF > 0 ? NB : 1;
    uint2 ag_w[NA][RPS], au_w[NA][RPS];
#pragma unroll
    for (int q = 0; q <= PF && q < NB; q++)
#pragma unroll
      for (int j = 0; j < RPS; j++) {
        ag_w[q][j] = *(device const uint2*)(gw + j * RBY + q * 256);
        au_w[q][j] = *(device const uint2*)(uw + j * RBY + q * 256);
      }
#pragma unroll
    for (int b = 0; b < NB; b++) {
      float s0[RPS], z0[RPS], s1[RPS], z1[RPS];
#pragma unroll
      for (int j = 0; j < RPS; j++) {
        if (b > 0 && b + PF < NB) {
          ag_w[b + PF][j] = *(device const uint2*)(gw + j * RBY + (b + PF) * 256);
          au_w[b + PF][j] = *(device const uint2*)(uw + j * RBY + (b + PF) * 256);
        }
        s0[j] = gs[j * KG + b * GPS + g0]; z0[j] = gz[j * KG + b * GPS + g0];
        s1[j] = us[j * KG + b * GPS + g0]; z1[j] = uz[j * KG + b * GPS + g0];
      }
#pragma unroll
      for (int m = 0; m < MAXB; m++) {
        if (rows[m] < 0) continue;
        float xt[V];
        const float sx = qload<BITS>(x + (size_t)rows[m] * K + b * SK + lane * V, xt);
#pragma unroll
        for (int j = 0; j < RPS; j++) {
          ag[j * MAXB + m] += qpart(s0[j], z0[j], qdot<BITS, FLIP>(ag_w[b][j], xt), sx);
          au[j * MAXB + m] += qpart(s1[j], z1[j], qdot<BITS, FLIP>(au_w[b][j], xt), sx);
        }
      }
    }
    return;
  }
  for (int b = 0; b < NB; b++) {
    uint2 wg[RPS], wu[RPS];
    float s0[RPS], z0[RPS], s1[RPS], z1[RPS];
#pragma unroll
    for (int j = 0; j < RPS; j++) {
      wg[j] = *(device const uint2*)(gw + j * RBY + b * 256);
      wu[j] = *(device const uint2*)(uw + j * RBY + b * 256);
      s0[j] = gs[j * KG + b * GPS + g0]; z0[j] = gz[j * KG + b * GPS + g0];
      s1[j] = us[j * KG + b * GPS + g0]; z1[j] = uz[j * KG + b * GPS + g0];
    }
#pragma unroll
    for (int m = 0; m < MAXB; m++) {
      if (rows[m] < 0) continue;
      float xt[V];
      const float sx = qload<BITS>(x + (size_t)rows[m] * K + b * SK + lane * V, xt);
#pragma unroll
      for (int j = 0; j < RPS; j++) {
        ag[j * MAXB + m] += qpart(s0[j], z0[j], qdot<BITS, FLIP>(wg[j], xt), sx);
        au[j * MAXB + m] += qpart(s1[j], z1[j], qdot<BITS, FLIP>(wu[j], xt), sx);
      }
    }
  }
}
template <int BITS, bool FLIP, int K, int RPS, int MAXB, int PF = 0>  // PF: as dot2
inline void dot1(device const bfloat* x, thread const int* rows, device const uchar* w, device const bfloat* ws,
                 device const bfloat* wz, uint lane, thread float* acc) {
  constexpr int V = QStep<BITS>::V, SK = QStep<BITS>::K, NB = K / SK, RBY = K * BITS / 8, KG = K / 64, GPS = SK / 64;
  const int g0 = (int)lane / QStep<BITS>::LPG;
#pragma unroll
  for (int i = 0; i < RPS * MAXB; i++) acc[i] = 0.f;
  w += lane * 8;
  if (PF > 0) {
    constexpr int NA = PF > 0 ? NB : 1;
    uint2 wa[NA][RPS];
#pragma unroll
    for (int q = 0; q <= PF && q < NB; q++)
#pragma unroll
      for (int j = 0; j < RPS; j++) wa[q][j] = *(device const uint2*)(w + j * RBY + q * 256);
#pragma unroll
    for (int b = 0; b < NB; b++) {
      float s[RPS], z[RPS];
#pragma unroll
      for (int j = 0; j < RPS; j++) {
        if (b > 0 && b + PF < NB) wa[b + PF][j] = *(device const uint2*)(w + j * RBY + (b + PF) * 256);
        s[j] = ws[j * KG + b * GPS + g0]; z[j] = wz[j * KG + b * GPS + g0];
      }
#pragma unroll
      for (int m = 0; m < MAXB; m++) {
        if (rows[m] < 0) continue;
        float xt[V];
        const float sx = qload<BITS>(x + (size_t)rows[m] * K + b * SK + lane * V, xt);
#pragma unroll
        for (int j = 0; j < RPS; j++) acc[j * MAXB + m] += qpart(s[j], z[j], qdot<BITS, FLIP>(wa[b][j], xt), sx);
      }
    }
    return;
  }
  for (int b = 0; b < NB; b++) {
    uint2 wv[RPS];
    float s[RPS], z[RPS];
#pragma unroll
    for (int j = 0; j < RPS; j++) {
      wv[j] = *(device const uint2*)(w + j * RBY + b * 256);
      s[j] = ws[j * KG + b * GPS + g0]; z[j] = wz[j * KG + b * GPS + g0];
    }
#pragma unroll
    for (int m = 0; m < MAXB; m++) {
      if (rows[m] < 0) continue;
      float xt[V];
      const float sx = qload<BITS>(x + (size_t)rows[m] * K + b * SK + lane * V, xt);
#pragma unroll
      for (int j = 0; j < RPS; j++) acc[j * MAXB + m] += qpart(s[j], z[j], qdot<BITS, FLIP>(wv[j], xt), sx);
    }
  }
}


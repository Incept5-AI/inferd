// Inkling 2 Mini's DSpark drafter on GB10 (see ink_drafter.h; study log the development notes). Weights are the checkpoint's bf16;
// sums and softmaxes in f32.
#include "ink_drafter.h"
#include "ink_dflash2.h"

#include <chrono>
#include <cstring>

#include "gemm.h"
#include "ink_kernels.h"
#include "safetensors.h"
#include "sampler_dev.cuh"

using namespace ink;

namespace dsk {
constexpr int NL = Drafter::NL, W = Drafter::W, HQ = Drafter::H, HKV_ = Drafter::HKV, DH_ = Drafter::DH, RANK_ = Drafter::RANK;
constexpr int QKVW = (HQ + 2 * HKV_) * DH_;  // 5120
constexpr float THETA = 1e6f;
__device__ __forceinline__ float bf(bf16 v) { return __bfloat162float(v); }
__device__ __forceinline__ float wsum(float v) {
#pragma unroll
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(~0u, v, o);
  return v;
}
// block sum over nw warps (red: nw floats of shared memory)
__device__ __forceinline__ float bsum(float v, float* red, int nw) {
  v = wsum(v);
  if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
  __syncthreads();
  float t = 0;
  for (int i = 0; i < nw; i++) t += red[i];
  __syncthreads();
  return t;
}
// RoPE (halves), theta^(-2i/Dh): x in shared memory [DH]; returns element d
__device__ __forceinline__ float rope_at(const float* x, int d, int pos) {
  const int half = DH_ / 2, i = d % half;
  const float inv = powf(THETA, -(float)(2 * i) / (float)DH_);
  float s, c;
  sincosf((float)pos * inv, &s, &c);
  const float x1 = x[i], x2 = x[i + half];
  return d < half ? x1 * c - x2 * s : x1 * s + x2 * c;
}

// taps -> the 4 mixtures of each listed target row: i < 3 -> mix[i][idx] (bf16), 3 -> the slot's Markov ring
__global__ __launch_bounds__(256) void k_mix(const bf16* taps, const int* rows, const int* pos, const int* slot,
                                             const float* alpha, const bf16* w0, const bf16* w1, const bf16* w2,
                                             const bf16* w3, bf16* mix, int mstride, bf16* mkr, int cap) {
  __shared__ float red[8];
  const int idx = blockIdx.x, tid = threadIdx.x;
  const bf16* t = taps + (size_t)rows[idx] * 4 * D;
  for (int i = 0; i < 4; i++) {
    const bf16* w = i == 0 ? w0 : i == 1 ? w1 : i == 2 ? w2 : w3;
    float m[D / 256], ss = 0.f;
#pragma unroll
    for (int k = 0; k < D / 256; k++) {
      const int d = tid + 256 * k;
      float a = 0.f;
#pragma unroll
      for (int j = 0; j < 4; j++) a = fmaf(bf(t[(size_t)j * D + d]), alpha[i * 4 + j], a);
      m[k] = a;
      ss = fmaf(a, a, ss);
    }
    const float rs = rsqrtf(bsum(ss, red, 8) / D + EPS);
#pragma unroll
    for (int k = 0; k < D / 256; k++) {
      const int d = tid + 256 * k;
      const bf16 o = __float2bfloat16(bf(w[d]) * (m[k] * rs));
      if (i < 3) mix[((size_t)i * mstride + idx) * D + d] = o;
      else mkr[((size_t)slot[idx] * cap + pos[idx] % cap) * D + d] = o;
    }
  }
}
__global__ void k_tag_reset(int* tag, int cap) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < cap) tag[i] = -1;
}
// context K / V of draft layer l into the rings: k = rope(k_norm_ctx * rms_head(k), pos), v as projected
__global__ __launch_bounds__(DH_) void k_ctx_store(const bf16* kv, const bf16* knorm, bf16* RK, bf16* RV, int* tag,
                                                   const int* pos, const int* slot, int l, int cap) {
  __shared__ float red[4], x[DH_];
  const int hd = blockIdx.x, idx = blockIdx.y, d = threadIdx.x, p = pos[idx], sl = slot[idx];
  const bf16* row = kv + (size_t)idx * 2 * HKV_ * DH_;
  const float k = bf(row[hd * DH_ + d]);
  const float ss = bsum(k * k, red, DH_ / 32);
  x[d] = bf(knorm[l * DH_ + d]) * (k * rsqrtf(ss / DH_ + EPS));
  __syncthreads();
  const size_t o = ((((size_t)sl * NL + l) * HKV_ + hd) * cap + (p % cap)) * DH_ + d;
  RK[o] = __float2bfloat16(rope_at(x, d, p));
  RV[o] = row[(HKV_ + hd) * DH_ + d];
  if (l == 0 && hd == 0 && d == 0) tag[(size_t)sl * cap + (p % cap)] = p;
}
// block inputs: row W b: embed_norm(embed[anchor[b]]); the others: mask_embed. f32 [R][D]
__global__ __launch_bounds__(256) void k_embed(const int* anchor, const bf16* E, const bf16* w, const bf16* mask, float* X) {
  __shared__ float red[8];
  const int r = blockIdx.x, b = r / W, j = r % W, tid = threadIdx.x;
  float* xo = X + (size_t)r * D;
  if (j) {
    for (int d = tid; d < D; d += 256) xo[d] = bf(mask[d]);
    return;
  }
  const bf16* e = E + (size_t)anchor[b] * D;
  float ss = 0.f;
  for (int d = tid; d < D; d += 256) { const float v = bf(e[d]); ss = fmaf(v, v, ss); }
  const float rs = rsqrtf(bsum(ss, red, 8) / D + EPS);
  for (int d = tid; d < D; d += 256) xo[d] = bf(w[d]) * (bf(e[d]) * rs);
}
// Y[o] = bf16(w * rms_norm(X[row(o)])): rows all (skip = 0) or the mask rows only (skip = 1: o -> row W b + j, j >= 1)
__global__ __launch_bounds__(256) void k_rms(const float* X, const bf16* w, bf16* Y, int skip) {
  __shared__ float red[8];
  const int o = blockIdx.x, tid = threadIdx.x;
  const int r = skip ? (o / (W - 1)) * W + o % (W - 1) + 1 : o;
  const float* xr = X + (size_t)r * D;
  float ss = 0.f;
  for (int d = tid; d < D; d += 256) ss = fmaf(xr[d], xr[d], ss);
  const float rs = rsqrtf(bsum(ss, red, 8) / D + EPS);
  for (int d = tid; d < D; d += 256) Y[(size_t)o * D + d] = __float2bfloat16(bf(w[d]) * (xr[d] * rs));
}
// block q / k: per-head RMS norm and RoPE at pos[b] + j. q -> Q f32 [R][H][Dh], k -> BK bf16 [R][Hkv][Dh]
__global__ __launch_bounds__(DH_) void k_qk(const bf16* qkv, const bf16* qn, const bf16* kn, float* Q, bf16* BK,
                                            const int* pos) {
  __shared__ float red[4], x[DH_];
  const int hd = blockIdx.x, r = blockIdx.y, b = r / W, j = r % W, d = threadIdx.x;
  const float v = bf(qkv[(size_t)r * QKVW + hd * DH_ + d]);
  const float ss = bsum(v * v, red, DH_ / 32);
  const bool isq = hd < HQ;
  x[d] = bf(isq ? qn[d] : kn[d]) * (v * rsqrtf(ss / DH_ + EPS));
  __syncthreads();
  const float o = rope_at(x, d, pos[b] + j);
  if (isq) Q[((size_t)r * HQ + hd) * DH_ + d] = o;
  else BK[((size_t)r * HKV_ + (hd - HQ)) * DH_ + d] = __float2bfloat16(o);
}
// block attention: a block row attends the slot's ring rows tagged [pos - win, pos) and the W block keys of its
// sequence (no causal mask). One block of 128 threads per (KV head, row): its 3 query heads together.
constexpr int NKMAX = Drafter::CAP + W;
__global__ __launch_bounds__(128) void k_attn(const float* Q, const bf16* BK, const bf16* qkv, const bf16* RK,
                                              const bf16* RV, const int* tag, const int* pos, const int* slots, bf16* O,
                                              int layer, int cap, int win) {
  constexpr int G = 3;
  __shared__ float q[G][DH_], sc[G][NKMAX], red[4], stat[2][G];
  const int kh = blockIdx.x, r = blockIdx.y, b = r / W, p = pos[b], slot = slots[b], tid = threadIdx.x;
  const int nk = cap + W;
  for (int g = 0; g < G; g++) q[g][tid] = Q[((size_t)r * HQ + kh * G + g) * DH_ + tid];
  __syncthreads();
  const bf16* rk = RK + (((size_t)slot * NL + layer) * HKV_ + kh) * cap * DH_;
  const bf16* rv = RV + (((size_t)slot * NL + layer) * HKV_ + kh) * cap * DH_;
  const int* tg = tag + (size_t)slot * cap;
  const float scale = rsqrtf((float)DH_);
  // scores: one warp per key, the lanes over the head dimension (4 each: coalesced 256-byte key rows)
  float mx[G] = {-INFINITY, -INFINITY, -INFINITY};
  const int lane = tid & 31, wp = tid >> 5;
  float ql[G][4];
#pragma unroll
  for (int g = 0; g < G; g++)
#pragma unroll
    for (int e = 0; e < 4; e++) ql[g][e] = q[g][lane * 4 + e];
  for (int k = wp; k < nk; k += 4) {
    bool ok;
    const bf16* kr;
    if (k < cap) {
      const int t = tg[k];
      ok = t >= 0 && t < p && t >= p - win;
      kr = rk + (size_t)k * DH_;
    } else {
      ok = true;
      kr = BK + ((size_t)(b * W + (k - cap)) * HKV_ + kh) * DH_;
    }
    if (!ok) {  // warp-uniform
      if (lane == 0)
#pragma unroll
        for (int g = 0; g < G; g++) sc[g][k] = -INFINITY;
      continue;
    }
    const uint2 u = *(const uint2*)(kr + lane * 4);
    const bf16* kb = (const bf16*)&u;
    float acc[G] = {0.f, 0.f, 0.f};
#pragma unroll
    for (int e = 0; e < 4; e++) {
      const float kv = bf(kb[e]);
#pragma unroll
      for (int g = 0; g < G; g++) acc[g] = fmaf(kv, ql[g][e], acc[g]);
    }
#pragma unroll
    for (int g = 0; g < G; g++) {
#pragma unroll
      for (int o = 16; o; o >>= 1) acc[g] += __shfl_xor_sync(~0u, acc[g], o);
      const float s = acc[g] * scale;
      if (lane == 0) sc[g][k] = s;
      mx[g] = fmaxf(mx[g], s);
    }
  }
  __syncthreads();
  for (int g = 0; g < G; g++) {
    float m = mx[g];
#pragma unroll
    for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(~0u, m, o));
    if ((tid & 31) == 0) red[tid >> 5] = m;
    __syncthreads();
    if (tid == 0) stat[0][g] = fmaxf(fmaxf(red[0], red[1]), fmaxf(red[2], red[3]));
    __syncthreads();
  }
  float z[G] = {0.f, 0.f, 0.f};
  for (int k = tid; k < nk; k += 128)
#pragma unroll
    for (int g = 0; g < G; g++) {
      const float e = expf(sc[g][k] - stat[0][g]);
      sc[g][k] = e;
      z[g] += e;
    }
  for (int g = 0; g < G; g++) {
    const float t = bsum(z[g], red, 4);
    if (tid == 0) stat[1][g] = t;
  }
  __syncthreads();
  // O = P V over the ring (8 keys per iteration: the loads are independent, so they overlap) then the block rows
  float acc[G] = {0.f, 0.f, 0.f};
  for (int k0 = 0; k0 < cap; k0 += 8) {
    float v[8];
#pragma unroll
    for (int j = 0; j < 8; j++) {
      const int k = k0 + j;
      const bool live = k < cap && (sc[0][k] != 0.f || sc[1][k] != 0.f || sc[2][k] != 0.f);  // masked or underflow
      v[j] = live ? bf(rv[(size_t)k * DH_ + tid]) : 0.f;
    }
#pragma unroll
    for (int j = 0; j < 8; j++)
      if (k0 + j < cap)
#pragma unroll
        for (int g = 0; g < G; g++) acc[g] = fmaf(sc[g][k0 + j], v[j], acc[g]);
  }
  for (int k = cap; k < nk; k++) {
    const float v = bf(qkv[(size_t)(b * W + (k - cap)) * QKVW + (HQ + HKV_ + kh) * DH_ + tid]);
#pragma unroll
    for (int g = 0; g < G; g++) acc[g] = fmaf(sc[g][k], v, acc[g]);
  }
#pragma unroll
  for (int g = 0; g < G; g++) O[((size_t)r * HQ + kh * G + g) * DH_ + tid] = __float2bfloat16(acc[g] / stat[1][g]);
}
// The same attention, one block per (KV head, sequence) for all W block rows: the ring's K / V are read once per
// sequence, not once per block row (the old kernel re-read 528 KB per row from DRAM: ~1.4 ms a call at 8 sequences).
// 8 warps = the W block rows, each with its 3 query heads; keys in chunks of 32 staged as f32 in shared memory, online
// softmax per (row, head); lane = key for the scores, lane = 4 dims for P V. The mask depends on the sequence only.
constexpr int A2_KC = 32;
__global__ __launch_bounds__(256) void k_attn2(const float* Q, const bf16* BK, const bf16* qkv, const bf16* RK,
                                               const bf16* RV, const int* tag, const int* pos, const int* slots, bf16* O,
                                               int layer, int cap, int win) {
  constexpr int G = 3;
  __shared__ __align__(16) float Ks[A2_KC][DH_ + 1];
  __shared__ __align__(16) float Vs[A2_KC][DH_];
  __shared__ __align__(16) float qs[W][G][DH_];
  __shared__ int okk[A2_KC];
  const int kh = blockIdx.x, b = blockIdx.y, p = pos[b], slot = slots[b], tid = threadIdx.x, lane = tid & 31,
            j = tid >> 5, r = b * W + j;
  for (int i = tid; i < W * G * DH_; i += 256) {
    const int jj = i / (G * DH_), g = (i / DH_) % G, d = i % DH_;
    qs[jj][g][d] = Q[((size_t)(b * W + jj) * HQ + kh * G + g) * DH_ + d];
  }
  const bf16* rk = RK + (((size_t)slot * NL + layer) * HKV_ + kh) * cap * DH_;
  const bf16* rv = RV + (((size_t)slot * NL + layer) * HKV_ + kh) * cap * DH_;
  const int* tg = tag + (size_t)slot * cap;
  const float scale = rsqrtf((float)DH_);
  const int nk = cap + W;
  float m[G], l[G], acc[G][4];
#pragma unroll
  for (int g = 0; g < G; g++) { m[g] = -INFINITY; l[g] = 0.f; acc[g][0] = acc[g][1] = acc[g][2] = acc[g][3] = 0.f; }
  for (int k0 = 0; k0 < nk; k0 += A2_KC) {
    __syncthreads();
    if (tid < A2_KC) {
      const int k = k0 + tid;
      bool ok = k < nk;
      if (ok && k < cap) { const int t = tg[k]; ok = t >= 0 && t < p && t >= p - win; }
      okk[tid] = ok;
    }
    // stage 32 keys: 8 threads per key row, 16 dims (32 bytes) each
    {
      const int kr = tid >> 3, c = (tid & 7) * 16, k = k0 + kr;
      float kf[16], vf[16];
      if (k < nk) {
        const bf16 *ks, *vs;
        if (k < cap) { ks = rk + (size_t)k * DH_ + c; vs = rv + (size_t)k * DH_ + c; }
        else {
          ks = BK + ((size_t)(b * W + (k - cap)) * HKV_ + kh) * DH_ + c;
          vs = qkv + (size_t)(b * W + (k - cap)) * QKVW + (HQ + HKV_ + kh) * DH_ + c;
        }
        const uint4 k0v = *(const uint4*)ks, k1v = *(const uint4*)(ks + 8), v0v = *(const uint4*)vs, v1v = *(const uint4*)(vs + 8);
        const bf16* kb0 = (const bf16*)&k0v; const bf16* kb1 = (const bf16*)&k1v;
        const bf16* vb0 = (const bf16*)&v0v; const bf16* vb1 = (const bf16*)&v1v;
#pragma unroll
        for (int e = 0; e < 8; e++) { kf[e] = bf(kb0[e]); kf[8 + e] = bf(kb1[e]); vf[e] = bf(vb0[e]); vf[8 + e] = bf(vb1[e]); }
      } else {
#pragma unroll
        for (int e = 0; e < 16; e++) kf[e] = vf[e] = 0.f;
      }
#pragma unroll
      for (int e = 0; e < 16; e++) { Ks[kr][c + e] = kf[e]; Vs[kr][c + e] = vf[e]; }
    }
    __syncthreads();
    // scores: lane = key
    const bool ok = okk[lane] != 0;
    float sc[G] = {0.f, 0.f, 0.f};
#pragma unroll 8
    for (int d = 0; d < DH_; d++) {
      const float kv = Ks[lane][d];
#pragma unroll
      for (int g = 0; g < G; g++) sc[g] = fmaf(qs[j][g][d], kv, sc[g]);
    }
#pragma unroll
    for (int g = 0; g < G; g++) {
      const float sv = ok ? sc[g] * scale : -INFINITY;
      float cm = sv;
#pragma unroll
      for (int o = 16; o; o >>= 1) cm = fmaxf(cm, __shfl_xor_sync(~0u, cm, o));
      const float mn = fmaxf(m[g], cm);
      if (mn == -INFINITY) { sc[g] = 0.f; continue; }  // nothing valid yet
      const float corr = expf(m[g] - mn), pv = ok ? expf(sv - mn) : 0.f;
      float ps = pv;
#pragma unroll
      for (int o = 16; o; o >>= 1) ps += __shfl_xor_sync(~0u, ps, o);
      l[g] = l[g] * corr + ps;
#pragma unroll
      for (int e = 0; e < 4; e++) acc[g][e] *= corr;
      m[g] = mn;
      sc[g] = pv;
    }
    for (int kk = 0; kk < A2_KC; kk++) {
      const float4 vv = *(const float4*)&Vs[kk][lane * 4];
#pragma unroll
      for (int g = 0; g < G; g++) {
        const float pk = __shfl_sync(~0u, sc[g], kk);
        acc[g][0] = fmaf(pk, vv.x, acc[g][0]); acc[g][1] = fmaf(pk, vv.y, acc[g][1]);
        acc[g][2] = fmaf(pk, vv.z, acc[g][2]); acc[g][3] = fmaf(pk, vv.w, acc[g][3]);
      }
    }
  }
#pragma unroll
  for (int g = 0; g < G; g++)
#pragma unroll
    for (int e = 0; e < 4; e++)
      O[((size_t)r * HQ + kh * G + g) * DH_ + lane * 4 + e] = __float2bfloat16(acc[g][e] / l[g]);
}
__global__ void k_addf(float* Hx, const float* Y, size_t n) {
  const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) Hx[i] += Y[i];
}
// hh[r][i] = silu(g) * u from gu [R][2 I] = [gate | up]
__global__ void k_silu(const bf16* GU, bf16* Hh, int I) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x, r = blockIdx.y;
  if (i >= I) return;
  const float g = bf(GU[(size_t)r * 2 * I + i]), u = bf(GU[(size_t)r * 2 * I + I + i]);
  Hh[(size_t)r * I + i] = __float2bfloat16(g / (1.f + expf(-g)) * u);
}
// Markov step input: [state (rank) | markov_w1[prev[b]] (rank) | dh[b][step] (D) | rows_f[b] (D)] bf16; rows_f = the
// Markov mixture of the newest committed context row (position pos[b] - 1)
__global__ __launch_bounds__(256) void k_mk_in(const bf16* state, const bf16* w1, const int* prev, const bf16* dh,
                                               const bf16* mkr, const int* pos, const int* slots, bf16* IN, int step,
                                               int cap) {
  const int b = blockIdx.x, tid = threadIdx.x;
  bf16* o = IN + (size_t)b * (2 * RANK_ + 2 * D);
  for (int i = tid; i < RANK_; i += 256) {
    o[i] = step ? state[b * RANK_ + i] : __float2bfloat16(0.f);  // a block starts from state 0
    o[RANK_ + i] = w1[(size_t)prev[b] * RANK_ + i];
  }
  const bf16* hr = dh + ((size_t)b * (W - 1) + step) * D;
  const bf16* f = mkr + ((size_t)slots[b] * cap + (pos[b] - 1 + cap) % cap) * D;
  for (int d = tid; d < D; d += 256) {
    o[2 * RANK_ + d] = hr[d];
    o[2 * RANK_ + D + d] = f[d];
  }
}
__device__ __forceinline__ float rb(float v) { return bf(__float2bfloat16(v)); }
// GRU-style update: gate = sigmoid(p[0:r]); state = gate state + (1 - gate) tanh(p[r:2r]); latent = tanh(p[2r:3r])
// (each product rounded to bf16 as the reference computes it)
__global__ __launch_bounds__(RANK_) void k_mk_gate(const float* P, const bf16* bias, bf16* state, bf16* latent, int first) {
  const int b = blockIdx.x, i = threadIdx.x;
  const float* p = P + (size_t)b * 3 * RANK_;
  const float g = rb(1.f / (1.f + expf(-(p[i] + bf(bias[i])))));
  const float th = rb(tanhf(p[RANK_ + i] + bf(bias[RANK_ + i])));
  const float kept = first ? 0.f : rb(g * bf(state[b * RANK_ + i]));
  const float blend = rb(rb(1.f - g) * th);
  state[b * RANK_ + i] = __float2bfloat16(kept + blend);
  latent[b * RANK_ + i] = __float2bfloat16(tanhf(p[2 * RANK_ + i] + bf(bias[2 * RANK_ + i])));
}
// proposal: argmax over the unpadded vocabulary of base[b][step] + markov[b] + fold_bias (the softcap is monotone)
__global__ __launch_bounds__(1024) void k_pick(const float* base, const float* mk, const float* fbias, int* prev,
                                               int* drafts, int step) {
  __shared__ float bv[32];
  __shared__ int bi[32];
  const int b = blockIdx.x;
  const float* xb = base + ((size_t)b * (W - 1) + step) * VPAD;
  const float* m = mk + (size_t)b * VPAD;
  float v = -INFINITY;
  int id = 0x7fffffff;
  for (int i = threadIdx.x; i < VU; i += 1024) {
    const float l = xb[i] + m[i] + fbias[i];
    if (l > v) { v = l; id = i; }
  }
  for (int o = 16; o; o >>= 1) {
    const float v2 = __shfl_xor_sync(~0u, v, o);
    const int i2 = __shfl_xor_sync(~0u, id, o);
    if (v2 > v || (v2 == v && i2 < id)) { v = v2; id = i2; }
  }
  if ((threadIdx.x & 31) == 0) { bv[threadIdx.x >> 5] = v; bi[threadIdx.x >> 5] = id; }
  __syncthreads();
  if (threadIdx.x == 0) {
    for (int w = 1; w < 32; w++)
      if (bv[w] > v || (bv[w] == v && bi[w] < id)) { v = bv[w]; id = bi[w]; }
    prev[b] = id;
    drafts[b * (W - 1) + step] = id;
  }
}
// SPEC_Q (2026-11-26): k_pick for a step with sampled sequences. Rows with sp[b].temp > 0 take the top SAMPLE_QK of
// the same proposal logits (softcapped as the target's, FINAL_CAP: monotone, so the same top 16), sample the draft from
// them processed as the request's sampler would (smp::q_sample; Philox stream 2 at the drafted position) and record q
// (qid / qp row qdst[b] + step). Greedy rows (temp 0) take k_pick's argmax exactly (same sums, same tie rule).
__global__ __launch_bounds__(1024) void k_pick_q(const float* base, const float* mk, const float* fbias, int* prev,
                                                 int* drafts, int step, const DraftSamp* sp, const int* qdst, int* qid,
                                                 float* qp) {
  constexpr int K = SAMPLE_QK;
  const int b = blockIdx.x;
  const float* xb = base + ((size_t)b * (W - 1) + step) * VPAD;
  const float* m = mk + (size_t)b * VPAD;
  __shared__ float bv[32], s_sc[K];
  __shared__ int bi[32], bw[32], s_id[K];
  if (!(sp[b].temp >= 1e-5f)) {  // k_pick
    float v = -INFINITY;
    int id = 0x7fffffff;
    for (int i = threadIdx.x; i < VU; i += 1024) {
      const float l = xb[i] + m[i] + fbias[i];
      if (l > v) { v = l; id = i; }
    }
    for (int o = 16; o; o >>= 1) {
      const float v2 = __shfl_xor_sync(~0u, v, o);
      const int i2 = __shfl_xor_sync(~0u, id, o);
      if (v2 > v || (v2 == v && i2 < id)) { v = v2; id = i2; }
    }
    if ((threadIdx.x & 31) == 0) { bv[threadIdx.x >> 5] = v; bi[threadIdx.x >> 5] = id; }
    __syncthreads();
    if (threadIdx.x == 0) {
      for (int w = 1; w < 32; w++)
        if (bv[w] > v || (bv[w] == v && bi[w] < id)) { v = bv[w]; id = bi[w]; }
      prev[b] = id;
      drafts[b * (W - 1) + step] = id;
    }
    return;
  }
  // per-thread sorted top K (ids ascending within a thread, so ties keep the lower id first), then K block rounds
  float tv[K];
  int ti[K];
#pragma unroll
  for (int i = 0; i < K; i++) tv[i] = -INFINITY, ti[i] = 0x7fffffff;
  for (int i = threadIdx.x; i < VU; i += 1024) {
    const float v = xb[i] + m[i] + fbias[i];
    if (v > tv[K - 1]) {
      int j = K - 1;
      while (j > 0 && tv[j - 1] < v) tv[j] = tv[j - 1], ti[j] = ti[j - 1], j--;
      tv[j] = v, ti[j] = i;
    }
  }
  int head = 0;
  for (int k = 0; k < K; k++) {
    float v = -INFINITY;
    int id = 0x7fffffff;
#pragma unroll
    for (int j = 0; j < K; j++)
      if (j == head) v = tv[j], id = ti[j];
    if (head >= K) v = -INFINITY, id = 0x7fffffff;
    int who = threadIdx.x;
    for (int o = 16; o; o >>= 1) {
      const float ov = __shfl_xor_sync(~0u, v, o);
      const int oi = __shfl_xor_sync(~0u, id, o), ow = __shfl_xor_sync(~0u, who, o);
      if (ov > v || (ov == v && oi < id)) v = ov, id = oi, who = ow;
    }
    if ((threadIdx.x & 31) == 0) bv[threadIdx.x >> 5] = v, bi[threadIdx.x >> 5] = id, bw[threadIdx.x >> 5] = who;
    __syncthreads();
    if (threadIdx.x < 32) {
      v = bv[threadIdx.x], id = bi[threadIdx.x], who = bw[threadIdx.x];
      for (int o = 16; o; o >>= 1) {
        const float ov = __shfl_xor_sync(~0u, v, o);
        const int oi = __shfl_xor_sync(~0u, id, o), ow = __shfl_xor_sync(~0u, who, o);
        if (ov > v || (ov == v && oi < id)) v = ov, id = oi, who = ow;
      }
      if (threadIdx.x == 0) {
        const bool ok = id < VU && v > -INFINITY;
        s_sc[k] = ok ? tanhf(v / FINAL_CAP) * FINAL_CAP : -INFINITY;  // the target's final softcap
        s_id[k] = ok ? id : 0;
        bw[0] = who;
      }
    }
    __syncthreads();
    if (threadIdx.x == bw[0]) head++;
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    const DraftSamp P = sp[b];
    const int row = qdst[b] + step;
    const int c = smp::q_sample(s_sc, s_id, P, P.pos + 1 + step, qp + (size_t)row * K);
    for (int j = 0; j < K; j++) qid[(size_t)row * K + j] = s_id[j];
    prev[b] = s_id[c];
    drafts[b * (W - 1) + step] = s_id[c];
  }
}
}  // namespace dsk

// ---- depth controller (host)
double InkDepth::tmodel(int k) const {
  const double *t = cost->t, *tn = cost->tn;
  if (tn[k] > 0) return t[k];
  double n = 0, sk = 0, stt = 0, skk = 0, skt = 0;
  for (int j = 0; j <= KM; j++)
    if (tn[j] > 0) { n++; sk += j; stt += t[j]; skk += j * j; skt += j * t[j]; }
  if (n == 0) return 1 + 0.2 * k;
  double a, b;
  if (n == 1 || n * skk - sk * sk == 0) { a = stt / (n + 0.2 * sk); b = 0.2 * a; }
  else { b = (n * skt - sk * stt) / (n * skk - sk * sk); a = (stt - b * sk) / n; if (b < 0) b = 0; }
  return std::max(1e-4, a + b * k);
}
int InkDepth::choose(int K) {
  if (zero_run >= probe_every) return std::min(K, 2);
  double best = -1;
  int bk = K;
  for (int k = 0; k <= K; k++) {
    double e = 1, pr = 1;
    for (int j = 1; j <= k; j++) { pr *= rate(j); e += pr; }
    const double v = e / tmodel(k);
    if (v > best) { best = v; bk = k; }
  }
  const int phase = nround++ % 16;  // every 8th round probes a neighbour, so both neighbours' round times are measured
  if (phase == 7) return std::min(K, bk + 1);
  if (phase == 15) return std::max(bk > 1 ? 1 : 0, bk - 1);
  return bk;
}
void InkDepth::update(int k, int a, double sec, bool first) {
  const double f = first ? 0.98 : 1.0;  // one step = one round: forgetting, round time and the probe clock advance once
  double *t = cost->t, *tn = cost->tn;
  for (int j = 1; j <= k; j++) { hit[j] *= f; tot[j] *= f; }
  for (int j = 1; j <= std::min(a + 1, k); j++) { tot[j] += 1; hit[j] += j <= a; }
  if (k) { ph = ph * f + a; pt = pt * f + std::min(a + 1, k); }
  if (!first) return;
  t[k] = tn[k] > 0 ? (sec < t[k] ? 0.5 * t[k] + 0.5 * sec : 0.9 * t[k] + 0.1 * sec) : sec;
  tn[k] += 1;
  if (k && zero_run >= probe_every) probe_every = a >= 1 ? 8 : std::min(64, probe_every * 2);
  zero_run = k == 0 ? zero_run + 1 : 0;
}

static double now_s() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

Drafter::W8 Drafter::quant(const bf16* Wt, size_t N, int K) {
  W8 w;
  if (!dw8) return w;
  w.q = dalloc<uint8_t>(N * K);
  w.s = dalloc<float>(N);
  for (size_t r0 = 0; r0 < N; r0 += 32768) {  // grid.x <= 65535
    const int n = (int)std::min<size_t>(32768, N - r0);
    inkk::w8_quant(Wt + r0 * K, n, K, w.q + r0 * K, w.s + r0, st);
  }
  CK(cudaStreamSynchronize(st));
  return w;
}

void Drafter::lin(const bf16* A, const bf16* Wt, void* C, bool f32out, int M, int N, int K, const W8& w8) {
  if (w8.q && M <= inkk::W8_MAX && K <= 3072) inkk::w8_gemv(A, K, w8.q, w8.s, C, f32out, N, M, N, K, st);
  else if (w8.q && M <= 128) inkk::skinny8(A, w8.q, w8.s, C, f32out, N, M, N, K, st);
  else if (M <= 64) inkk::skinny(A, Wt, C, f32out, N, M, N, K, st);
  else if (f32out) gemm_bf16_f32(A, Wt, (float*)C, M, N, K, st);
  else gemm_bf16(A, Wt, (bf16*)C, M, N, K, st);
}

void Drafter::load(const std::string&, InkModel& target, int max_seqs, int max_ctx_rows) {
  tgt = &target;
  st = target.st;
  max_b = max_seqs;
  max_ctx = max_ctx_rows;
  n_slots = target.max_slots + target.n_snap;
  block = std::max(2, std::min(env_int("DRAFT_BLOCK", 8), W));
  adapt = env_int("DRAFT_ADAPT", 1) != 0;
  fixed_k = std::max(0, std::min(env_int("DRAFT_K", block - 1), block - 1));
  target.enable_spec();
  if (const char* d2 = getenv("DRAFT_DF2"); d2 && *d2) {  // DFlash2: its own weights, rings and forward (ink_dflash2.cu)
    if (block != InkDF2::BLK) DIE("DRAFT_DF2 needs DRAFT_BLOCK %d (got %d)", InkDF2::BLK, block);
    df2 = new InkDF2();
    df2->load(d2, target, max_seqs, max_ctx_rows, n_slots);
    const size_t B = max_b;
    d_qid = dalloc<int>(B * (W - 1) * SAMPLE_QK);
    d_qp = dalloc<float>(B * (W - 1) * SAMPLE_QK);
    d_samp = dalloc<DraftSamp>(B);
    d_qdst = dalloc<int>(B);
    CK(cudaMallocHost(&h_samp, sizeof(DraftSamp) * B));
    CK(cudaMallocHost(&h_qdst, 4 * B));
    ctl.assign(target.max_slots, SlotCtl());
    for (auto& c : ctl) c.d.cost = &cost[1];
    fprintf(stderr, "df2: block %d (%s depth%s); device total %.2f GB\n", block, adapt ? "cost-priced" : "fixed",
            adapt ? "" : (" " + std::to_string(fixed_k)).c_str(), DevMem::total() / 1e9);
    const char* rev = getenv("DRAFT_DF2_REV");
    fprintf(stderr, "drafter: dflash2 %s (%s)\n", rev && *rev ? rev : "unpinned", d2);
    return;
  }
  {
    const char* note = getenv("DRAFT_NOTE");
    fprintf(stderr, "drafter: dspark%s%s%s\n", note && *note ? " (" : "", note && *note ? note : "", note && *note ? ")" : "");
  }
  SafeTensors sf;
  sf.open(target.dir + "/mtp.safetensors");
  size_t wbytes = 0;
  auto b16 = [&](const std::string& n, size_t want = 0) -> bf16* {
    const STensor& t = sf.get(n);
    if (t.dtype != "BF16" || (want && (size_t)t.numel() != want)) DIE("dspark: %s: dtype %s, %ld elements", n.c_str(), t.dtype.c_str(), (long)t.numel());
    bf16* p = dalloc<bf16>(t.numel());
    CK(cudaMemcpy(p, t.data, t.bytes, cudaMemcpyHostToDevice));
    wbytes += t.bytes;
    return p;
  };
  auto cat = [&](const std::vector<std::string>& ns, size_t rows_want) -> bf16* {
    size_t n = 0;
    for (auto& s : ns) n += sf.get(s).numel();
    if (n != rows_want * D) DIE("dspark: %s...: %zu elements", ns[0].c_str(), n);
    bf16* p = dalloc<bf16>(n);
    size_t off = 0;
    for (auto& s : ns) {
      const STensor& t = sf.get(s);
      if (t.dtype != "BF16") DIE("dspark: %s dtype", s.c_str());
      CK(cudaMemcpy(p + off, t.data, t.bytes, cudaMemcpyHostToDevice));
      off += t.numel();
      wbytes += t.bytes;
    }
    return p;
  };
  auto host_f = [&](const std::string& n) {
    const STensor& t = sf.get(n);
    if (t.dtype != "BF16") DIE("dspark: %s dtype", n.c_str());
    std::vector<float> v(t.numel());
    for (size_t i = 0; i < v.size(); i++) {
      uint32_t u = (uint32_t)((const uint16_t*)t.data)[i] << 16;
      memcpy(&v[i], &u, 4);
    }
    return v;
  };
  kn_ctx = dalloc<bf16>(NL * DH);
  for (int l = 0; l < NL; l++) {
    const std::string p = "layers." + std::to_string(l) + ".", a = p + "self_attn.";
    Lyr& y = Ls[l];
    y.in_ln = b16(p + "input_layernorm.weight", D);
    y.post_ln = b16(p + "post_attention_layernorm.weight", D);
    y.mixw = b16(p + "dflare_norm.weight", D);
    y.qn = b16(a + "q_norm.weight", DH);
    y.kn = b16(a + "k_norm.weight", DH);
    y.Wqkv = cat({a + "q_proj.weight", a + "k_proj.weight", a + "v_proj.weight"}, (H + 2 * HKV) * DH);
    y.Wkvc = cat({a + "k_proj_ctx.weight", a + "v_proj_ctx.weight"}, 2 * HKV * DH);
    y.Wo = b16(a + "o_proj.weight", (size_t)D * H * DH);
    y.Wgu = cat({p + "mlp.gate_proj.weight", p + "mlp.up_proj.weight"}, 2 * I);
    y.Wd = b16(p + "mlp.down_proj.weight", (size_t)D * I);
    const STensor& t = sf.get(a + "k_norm_ctx.weight");
    CK(cudaMemcpy(kn_ctx + l * DH, t.data, DH * 2, cudaMemcpyHostToDevice));
  }
  norm = b16("norm.weight", D);
  mask = b16("mask_embed", D);
  mk_norm = b16("markov_head.dflare_norm.weight", D);
  w1 = b16("markov_head.markov_w1.weight", (size_t)VOC * RANK);
  rnn_w = b16("markov_head.rnn_proj.weight", (size_t)3 * RANK * (2 * RANK + 2 * D));
  rnn_b = b16("markov_head.rnn_proj.bias", 3 * RANK);
  {  // alpha = bf16(softmax_f32(fuse_weight)) [4][4], kept as f32
    auto fw = host_f("fuse_weight");
    float al[16];
    for (int i = 0; i < 4; i++) {
      float mx = -INFINITY, z = 0;
      for (int j = 0; j < 4; j++) mx = std::max(mx, fw[i * 4 + j]);
      float e[4];
      for (int j = 0; j < 4; j++) { e[j] = std::exp(fw[i * 4 + j] - mx); z += e[j]; }
      for (int j = 0; j < 4; j++) {
        float v = e[j] / z;
        uint32_t u;
        memcpy(&u, &v, 4);
        u = (u + 0x7fff + ((u >> 16) & 1)) & 0xffff0000u;  // round to bf16 (nearest even)
        memcpy(&v, &u, 4);
        al[i * 4 + j] = v;
      }
    }
    alpha = dalloc<float>(16);
    CK(cudaMemcpy(alpha, al, 64, cudaMemcpyHostToDevice));
  }
  {  // fold = unembed @ hidden_out.weight [VPAD][rank] (bf16), fbias = unembed @ hidden_out.bias [VPAD] (f32)
    const STensor& ho = sf.get("markov_head.hidden_out.weight");  // [D][rank]
    if (ho.dtype != "BF16" || ho.numel() != (int64_t)D * RANK) DIE("dspark: hidden_out shape");
    std::vector<uint16_t> hoT((size_t)RANK * D);
    for (int d = 0; d < D; d++)
      for (int r = 0; r < RANK; r++) hoT[(size_t)r * D + d] = ((const uint16_t*)ho.data)[(size_t)d * RANK + r];
    bf16* d_hoT = dalloc<bf16>(hoT.size());
    CK(cudaMemcpy(d_hoT, hoT.data(), hoT.size() * 2, cudaMemcpyHostToDevice));
    bf16* hob = b16("markov_head.hidden_out.bias", D);
    fold = dalloc<bf16>((size_t)VPAD * RANK);
    fbias = dalloc<float>(VPAD);
    for (int r0 = 0; r0 < VPAD; r0 += 2048) {
      const int n = std::min(2048, VPAD - r0);
      gemm_bf16(target.unembed + (size_t)r0 * D, d_hoT, fold + (size_t)r0 * RANK, n, RANK, D, st);
    }
    inkk::skinny(hob, target.unembed, fbias, true, VPAD, 1, VPAD, D, st);
    CK(cudaStreamSynchronize(st));
    wbytes += (size_t)VPAD * RANK * 2;
  }
  dw8 = env_int("DRAFT_W8", 1) != 0;
  for (int l = 0; l < NL; l++) {
    q_qkv[l] = quant(Ls[l].Wqkv, dsk::QKVW, D);
    q_o[l] = quant(Ls[l].Wo, D, H * DH);
    q_gu[l] = quant(Ls[l].Wgu, 2 * I, D);
    q_d[l] = quant(Ls[l].Wd, D, I);
  }
  q_fold = quant(fold, VPAD, RANK);
  q_rnn = quant(rnn_w, 3 * RANK, 2 * RANK + 2 * D);
  if (dw8) {
    if (target.unembed8) { q_head.q = target.unembed8; q_head.s = target.su8; }
    else q_head = quant(target.unembed, VPAD, D);
  }
  // state
  const size_t ring = (size_t)NL * HKV * CAP * DH;
  RK = dalloc<bf16>(n_slots * ring);
  RV = dalloc<bf16>(n_slots * ring);
  tag = dalloc<int>((size_t)n_slots * CAP);
  mkr = dalloc<bf16>((size_t)n_slots * CAP * D);
  CK(cudaMemset(tag, 0xff, (size_t)n_slots * CAP * 4));
  CK(cudaMemset(mkr, 0, (size_t)n_slots * CAP * D * 2));
  // scratch
  mix = dalloc<bf16>((size_t)3 * max_ctx * D);
  kvc = dalloc<bf16>((size_t)NL * max_ctx * 2 * HKV * DH);
  d_rows = dalloc<int>(3 * (size_t)max_ctx);
  d_pos = d_rows + max_ctx;
  d_slot = d_pos + max_ctx;
  const size_t B = max_b, R = B * W;
  d_anchor = dalloc<int>(4 * B);
  d_bpos = d_anchor + B; d_bslot = d_bpos + B; d_prev = d_bslot + B;
  d_drafts = dalloc<int>(B * (W - 1));
  h = dalloc<float>(R * D); y = dalloc<float>(R * D); x = dalloc<bf16>(R * D);
  qkv = dalloc<bf16>(R * dsk::QKVW); Q = dalloc<float>(R * H * DH); BK = dalloc<bf16>(R * HKV * DH);
  ob = dalloc<bf16>(R * H * DH); gu = dalloc<bf16>(R * 2 * I); hh = dalloc<bf16>(R * I);
  dh = dalloc<bf16>(B * (W - 1) * D); base = dalloc<float>(B * (W - 1) * VPAD);
  mkin = dalloc<bf16>(B * (2 * RANK + 2 * D)); mkp = dalloc<float>(B * 3 * RANK);
  state = dalloc<bf16>(B * RANK); latent = dalloc<bf16>(B * RANK); mklog = dalloc<float>(B * VPAD);
  CK(cudaMemset(state, 0, B * RANK * 2));
  d_qid = dalloc<int>(B * (W - 1) * SAMPLE_QK);
  d_qp = dalloc<float>(B * (W - 1) * SAMPLE_QK);
  d_samp = dalloc<DraftSamp>(B);
  d_qdst = dalloc<int>(B);
  CK(cudaMallocHost(&h_samp, sizeof(DraftSamp) * B));
  CK(cudaMallocHost(&h_qdst, 4 * B));
  ctl.assign(target.max_slots, SlotCtl());
  for (auto& c : ctl) c.d.cost = &cost[1];
  fprintf(stderr, "dspark: %.2f GB of weights, block %d (%s depth%s), rings %.2f GB for %d slots; device total %.2f GB\n",
          wbytes / 1e9, block, adapt ? "cost-priced" : "fixed", adapt ? "" : (" " + std::to_string(fixed_k)).c_str(),
          (2 * ring * 2 + (size_t)CAP * D * 2 + CAP * 4) * (double)n_slots / 1e9, n_slots, DevMem::total() / 1e9);
}

void Drafter::copy_slot(int src, int dst) {
  if (df2) { df2->copy_slot(src, dst); return; }
  const size_t ring = (size_t)NL * HKV * CAP * DH * 2, mk = (size_t)CAP * D * 2, tg = (size_t)CAP * 4;
  CK(cudaMemcpyAsync((char*)RK + dst * ring, (char*)RK + src * ring, ring, cudaMemcpyDeviceToDevice, st));
  CK(cudaMemcpyAsync((char*)RV + dst * ring, (char*)RV + src * ring, ring, cudaMemcpyDeviceToDevice, st));
  CK(cudaMemcpyAsync((char*)mkr + dst * mk, (char*)mkr + src * mk, mk, cudaMemcpyDeviceToDevice, st));
  CK(cudaMemcpyAsync((char*)tag + dst * tg, (char*)tag + src * tg, tg, cudaMemcpyDeviceToDevice, st));
}

void Drafter::append_context(const int* rows, const int* pos, const int* slot, int n) {
  if (n <= 0) return;
  if (df2) { df2->append_context(rows, pos, slot, n); return; }
  if (n > max_ctx) DIE("dspark: %d context rows (max %d)", n, max_ctx);
  // a sequence that starts over (position 0) drops the slot's previous context
  for (int i = 0; i < n; i++)
    if (pos[i] == 0) dsk::k_tag_reset<<<cdiv(CAP, 256), 256, 0, st>>>(tag + (size_t)slot[i] * CAP, CAP);
  // only the newest window of a long prefill chunk can ever be attended; all rows are cheap enough to write
  CK(cudaMemcpyAsync(d_rows, rows, (size_t)n * 4, cudaMemcpyHostToDevice, st));
  CK(cudaMemcpyAsync(d_pos, pos, (size_t)n * 4, cudaMemcpyHostToDevice, st));
  CK(cudaMemcpyAsync(d_slot, slot, (size_t)n * 4, cudaMemcpyHostToDevice, st));
  dsk::k_mix<<<n, 256, 0, st>>>(tgt->taps, d_rows, d_pos, d_slot, alpha, Ls[0].mixw, Ls[1].mixw, Ls[2].mixw, mk_norm, mix,
                               max_ctx, mkr, CAP);
  const int kvw = 2 * HKV * DH;
  for (int l = 0; l < NL; l++) {
    bf16* kv = kvc + (size_t)l * max_ctx * kvw;
    lin(mix + (size_t)l * max_ctx * D, Ls[l].Wkvc, kv, false, n, kvw, D);
    dsk::k_ctx_store<<<dim3(HKV, gy(n)), DH, 0, st>>>(kv, kn_ctx, RK, RV, tag, d_pos, d_slot, l, CAP);
  }
  CK(cudaStreamSynchronize(st));  // the host arrays above are the caller's
}

void Drafter::draft(const int* slot, const int* pos, const int* bonus, int S, int* out) {
  const double t_now = now_s();
  nd.assign(S, 0);
  std::vector<int> act, a_anchor, a_pos, a_slot;
  int kmax = 0;
  const int Sb = std::min(S, 64);
  static const int max_seqs_draft = env_int("DRAFT_SEQS", 64);  // no drafts above this many decoding sequences
  const double dt = t_now - last_draft_t;
  last_draft_t = t_now;
  bool seen_first = false;
  for (int i = 0; i < S; i++) {  // the verdicts of the previous step, into the table of the load it ran at
    SlotCtl& c = ctl[slot[i]];
    const int adv = pos[i] - c.last_pos;
    if (c.last_pos >= 0 && adv >= 1 && adv <= c.last_k + 1 && dt < 5.0) {
      InkDepth& pd = pool[std::min(c.last_S, 64)];
      pd.cost = &cost[std::min(c.last_S, 64)];
      pd.update(c.last_k, adv - 1, dt, !seen_first);
      seen_first = true;
      n_rounds++; n_drafted += c.last_k; n_accepted += adv - 1;
    }
  }
  int kstep = fixed_k;
  if (adapt) {
    pool[Sb].cost = &cost[Sb];
    kstep = pool[Sb].choose(block - 1);
    if (S > 1 && pool_steps[Sb]++ % 32 == 31) kstep = 0;
  }
  if (S > max_seqs_draft) kstep = 0;
  for (int i = 0; i < S; i++) {
    SlotCtl& c = ctl[slot[i]];
    const int k = kstep;
    c.last_pos = pos[i]; c.last_k = k; c.last_t = t_now; c.last_S = S;
    nd[i] = k;
    if (k > 0) {
      act.push_back(i); a_anchor.push_back(bonus[i]); a_pos.push_back(pos[i]); a_slot.push_back(slot[i]);
      kmax = std::max(kmax, k);
    }
  }
  const int B = (int)act.size();
  // SPEC_Q: sampled drafts for the active sequences with temp > 0 (the scheduler fills samp only when one exists)
  q_on = false;
  if (B && (int)samp.size() == S) {
    for (int j = 0; j < B; j++) {
      h_samp[j] = samp[act[j]], h_qdst[j] = act[j] * (block - 1);
      q_on |= h_samp[j].temp >= 1e-5f;
    }
    if (q_on) {  // h_samp / h_qdst are free: the previous draft() synchronized the stream before returning
      CK(cudaMemcpyAsync(d_samp, h_samp, sizeof(DraftSamp) * B, cudaMemcpyHostToDevice, st));
      CK(cudaMemcpyAsync(d_qdst, h_qdst, 4 * B, cudaMemcpyHostToDevice, st));
    }
  }
  if (!B) return;
  if (df2) {  // DFlash2 proposes all 7 drafts in one pass; the depth (nd) decides how many the verify step takes
    std::vector<int> hd((size_t)B * (W - 1));
    df2->propose(a_anchor.data(), a_pos.data(), a_slot.data(), B, hd.data(), q_on ? d_samp : nullptr, d_qdst, d_qid, d_qp);
    for (int j = 0; j < B; j++)
      for (int s = 0; s < nd[act[j]]; s++) out[(size_t)act[j] * (block - 1) + s] = hd[(size_t)j * (W - 1) + s];
    return;
  }
  if (B > max_b) DIE("dspark: %d sequences > %d", B, max_b);
  const int R = B * W, M7 = B * (W - 1);
  CK(cudaMemcpyAsync(d_anchor, a_anchor.data(), B * 4, cudaMemcpyHostToDevice, st));
  CK(cudaMemcpyAsync(d_prev, a_anchor.data(), B * 4, cudaMemcpyHostToDevice, st));
  CK(cudaMemcpyAsync(d_bpos, a_pos.data(), B * 4, cudaMemcpyHostToDevice, st));
  CK(cudaMemcpyAsync(d_bslot, a_slot.data(), B * 4, cudaMemcpyHostToDevice, st));
  dsk::k_embed<<<R, 256, 0, st>>>(d_anchor, tgt->embed, tgt->embed_norm, mask, h);
  for (int l = 0; l < NL; l++) {
    const Lyr& L = Ls[l];
    dsk::k_rms<<<R, 256, 0, st>>>(h, L.in_ln, x, 0);
    lin(x, L.Wqkv, qkv, false, R, dsk::QKVW, D, q_qkv[l]);
    dsk::k_qk<<<dim3(H + HKV, gy(R)), DH, 0, st>>>(qkv, L.qn, L.kn, Q, BK, d_bpos);
    static const int attn2 = env_int("DRAFT_ATTN2", 1);
    if (attn2) dsk::k_attn2<<<dim3(HKV, B), 256, 0, st>>>(Q, BK, qkv, RK, RV, tag, d_bpos, d_bslot, ob, l, CAP, WINC);
    else dsk::k_attn<<<dim3(HKV, gy(R)), 128, 0, st>>>(Q, BK, qkv, RK, RV, tag, d_bpos, d_bslot, ob, l, CAP, WINC);
    lin(ob, L.Wo, y, true, R, D, H * DH, q_o[l]);
    dsk::k_addf<<<cdiv(R * D, 256), 256, 0, st>>>(h, y, (size_t)R * D);
    dsk::k_rms<<<R, 256, 0, st>>>(h, L.post_ln, x, 0);
    lin(x, L.Wgu, gu, false, R, 2 * I, D, q_gu[l]);
    dsk::k_silu<<<dim3(cdiv(I, 256), gy(R)), 256, 0, st>>>(gu, hh, I);
    lin(hh, L.Wd, y, true, R, D, I, q_d[l]);
    dsk::k_addf<<<cdiv(R * D, 256), 256, 0, st>>>(h, y, (size_t)R * D);
  }
  dsk::k_rms<<<M7, 256, 0, st>>>(h, norm, dh, 1);
  lin(dh, tgt->unembed, base, true, M7, VPAD, D, q_head);
  for (int s = 0; s < kmax; s++) {
    dsk::k_mk_in<<<B, 256, 0, st>>>(state, w1, d_prev, dh, mkr, d_bpos, d_bslot, mkin, s, CAP);
    lin(mkin, rnn_w, mkp, true, B, 3 * RANK, 2 * RANK + 2 * D, q_rnn);
    dsk::k_mk_gate<<<B, RANK, 0, st>>>(mkp, rnn_b, state, latent, s == 0 ? 1 : 0);
    lin(latent, fold, mklog, true, B, VPAD, RANK, q_fold);
    if (q_on)
      dsk::k_pick_q<<<B, 1024, 0, st>>>(base, mklog, fbias, d_prev, d_drafts, s, d_samp, d_qdst, d_qid, d_qp);
    else
      dsk::k_pick<<<B, 1024, 0, st>>>(base, mklog, fbias, d_prev, d_drafts, s);
  }
  std::vector<int> hd((size_t)B * (W - 1));
  CK(cudaMemcpyAsync(hd.data(), d_drafts, hd.size() * 4, cudaMemcpyDeviceToHost, st));
  CK(cudaStreamSynchronize(st));
  for (int j = 0; j < B; j++)
    for (int s = 0; s < nd[act[j]]; s++) out[(size_t)act[j] * (block - 1) + s] = hd[(size_t)j * (W - 1) + s];
}

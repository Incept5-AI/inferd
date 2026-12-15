// DeepSeek V4.1 kernels (see ds_kernels.h). First light: correctness first, fp32 arithmetic, fixed orders.
#include <cfloat>
#include <cuda_fp8.h>

#include "ds_exl3.h"
#include "ds_kernels.h"
#include "ds_model.h"

using namespace ds;

namespace {

__device__ __forceinline__ float bf(bf16 v) { return __bfloat162float(v); }
__device__ __forceinline__ float bfr(float v) { return __bfloat162float(__float2bfloat16_rn(v)); }

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int m = 16; m; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m);
  return v;
}
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
  for (int m = 16; m; m >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, m));
  return v;
}
// Block sum for blockDim.x <= 1024 (red: >= 32 floats of smem); result in every thread.
__device__ float block_sum(float v, float* red) {
  const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = (blockDim.x + 31) >> 5;
  v = warp_sum(v);
  __syncthreads();
  if (lane == 0) red[w] = v;
  __syncthreads();
  float t = 0.f;
  for (int i = 0; i < nw; i++) t += red[i];  // fixed order
  return t;
}

// ---------------------------------------------------------------- embed / mHC / expand / norms
__global__ void k_embed(const int* tok, const bf16* embed, bf16* hs) {
  const int row = blockIdx.x;
  const uint4* src = reinterpret_cast<const uint4*>(embed + (size_t)tok[row] * D);
  uint4* dst = reinterpret_cast<uint4*>(hs + (size_t)row * HC * D);
  for (int i = threadIdx.x; i < D / 8; i += blockDim.x) {
    const uint4 v = src[i];
#pragma unroll
    for (int s = 0; s < HC; s++) dst[s * (D / 8) + i] = v;
  }
}

constexpr int HC_T = 256;
// MODE 0: one CTA a row does everything. DS_HC_SPLIT (30 Nov, small steps): MODE 1 = grid (rows, 3), CTA y computes
// mixes 8y..8y+7 (one warp each, the same per-lane order as MODE 0, and the same block-sum norm) into mtmp; MODE 2 =
// one CTA a row reads them and does the Sinkhorn + collapse + norm. Bit-identical to MODE 0 (each value is computed by
// the same arithmetic in the same order; only which CTA runs it changes).
template <int MODE>
__global__ void __launch_bounds__(HC_T) k_hc(const bf16* __restrict__ hs, const float* __restrict__ fn,
                                             const float* __restrict__ scale, const float* __restrict__ base,
                                             const float* __restrict__ pre_in, const bf16* __restrict__ nw,
                                             bf16* __restrict__ x, float* __restrict__ mix_out, float* __restrict__ mtmp) {
  __shared__ __align__(16) bf16 hsm[HC * D];
  __shared__ float red[32], mixes[NMIX], pre_s[HC];
  const int row = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const uint4* src = reinterpret_cast<const uint4*>(hs + (size_t)row * HC * D);
  // MODE 3 (DS_HC_SIDE): the Sinkhorn of MODE 1's mixes only (-> mix_out); MODE 4: the collapse + norm only (-> x)
  if (MODE != 3)
    for (int i = tid; i < HC * D / 8; i += HC_T) reinterpret_cast<uint4*>(hsm)[i] = src[i];
  __syncthreads();
  if (fn && (MODE == 2 || MODE == 3)) {
    if (tid < NMIX) mixes[tid] = mtmp[(size_t)row * NMIX + tid];
    __syncthreads();
  }
  if (fn && (MODE == 0 || MODE == 1)) {
    float ss = 0.f;
    for (int i = tid; i < HC * D; i += HC_T) {
      const float v = bf(hsm[i]);
      ss += v * v;
    }
    ss = block_sum(ss, red);
    const float rstd = rsqrtf(ss / (HC * D) + EPS);
    // MODE 1: gridDim.y CTAs share the row's 24 dots (24 / gridDim.y each, one warp a dot; DS_HC_CTAS)
    const int kpc = MODE == 1 ? NMIX / gridDim.y : 0;
    const int k0 = MODE == 1 ? blockIdx.y * kpc + warp : warp;
    const int k1 = MODE == 1 ? (warp < kpc ? k0 + 1 : k0) : NMIX;
    for (int k = k0; k < k1; k += HC_T / 32) {
      const float* f = fn + (size_t)k * HC * D;
      float acc = 0.f;
      for (int i = lane; i < HC * D; i += 32) acc += (bf(hsm[i]) * rstd) * f[i];
      acc = warp_sum(acc);
      if (lane == 0) {
        if (MODE == 1) mtmp[(size_t)row * NMIX + k] = acc;
        else mixes[k] = acc;
      }
    }
    if (MODE == 1) return;
    __syncthreads();
  }
  if (fn && MODE != 4) {
    if (warp == 0) {
      const int s = min(lane, HC - 1);
      const bool act = lane < HC;
      const float pre = 1.f / (1.f + expf(-(mixes[s] * scale[0] + base[s]))) + HC_EPS;
      const float post = 2.f / (1.f + expf(-(mixes[HC + s] * scale[1] + base[HC + s])));
      float c[HC];
      float mx = -FLT_MAX;
#pragma unroll
      for (int t = 0; t < HC; t++) {
        c[t] = mixes[2 * HC + s * HC + t] * scale[2] + base[2 * HC + s * HC + t];
        mx = fmaxf(mx, c[t]);
      }
      float sum = 0.f;
#pragma unroll
      for (int t = 0; t < HC; t++) {
        c[t] = expf(c[t] - mx);
        sum += c[t];
      }
#pragma unroll
      for (int t = 0; t < HC; t++) c[t] = act ? c[t] / sum + HC_EPS : 0.f;
      auto colnorm = [&]() {
#pragma unroll
        for (int t = 0; t < HC; t++) {
          float col = c[t] + __shfl_xor_sync(0xffffffffu, c[t], 1);
          col += __shfl_xor_sync(0xffffffffu, col, 2);
          c[t] = c[t] / (col + HC_EPS);
        }
      };
      colnorm();
      for (int it = 1; it < HCI; it++) {
        float rs = 0.f;
#pragma unroll
        for (int t = 0; t < HC; t++) rs += c[t];
#pragma unroll
        for (int t = 0; t < HC; t++) c[t] = act ? c[t] / (rs + HC_EPS) : 0.f;
        colnorm();
      }
      if (act) {
        float* mo = mix_out + (size_t)row * NMIX;
        mo[s] = pre;
        mo[HC + s] = post;
#pragma unroll
        for (int t = 0; t < HC; t++) mo[2 * HC + s * HC + t] = c[t];
      }
    }
  }
  if (MODE == 3) return;
  if (tid < HC) pre_s[tid] = pre_in ? pre_in[(size_t)row * NMIX + tid] : (tid == 0 ? 1.f : 0.f);
  __syncthreads();
  constexpr int PER = D / HC_T;  // 20
  float v[PER];
  float ss = 0.f;
#pragma unroll
  for (int j = 0; j < PER; j++) {
    const int d = tid + j * HC_T;
    float a = 0.f;
#pragma unroll
    for (int s = 0; s < HC; s++) a += pre_s[s] * bf(hsm[s * D + d]);
    v[j] = bfr(a);
    ss += v[j] * v[j];
  }
  ss = block_sum(ss, red);
  const float r2 = rsqrtf(ss / D + EPS);
  bf16* xo = x + (size_t)row * D;
#pragma unroll
  for (int j = 0; j < PER; j++) {
    const int d = tid + j * HC_T;
    xo[d] = __float2bfloat16_rn(v[j] * r2 * bf(nw[d]));
  }
}

__global__ void k_expand(bf16* __restrict__ hs, const float* __restrict__ y, const float* __restrict__ mix, int M) {
  const long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= (long)M * D) return;
  const int row = (int)(i / D), d = (int)(i % D);
  const float* m = mix + (size_t)row * NMIX;
  const float yv = bfr(y[i]);
  bf16* h = hs + (size_t)row * HC * D + d;
  float hv[HC];
#pragma unroll
  for (int s = 0; s < HC; s++) hv[s] = bf(h[s * D]);
#pragma unroll
  for (int t = 0; t < HC; t++) {
    float mixed = 0.f;
#pragma unroll
    for (int s = 0; s < HC; s++) mixed += m[2 * HC + s * HC + t] * hv[s];
    h[t * D] = __float2bfloat16_rn(m[HC + t] * yv + mixed);
  }
}

__global__ void k_rmsnorm(const bf16* x, int ldx, bf16* y, int ldy, const bf16* w, int n) {
  __shared__ float red[32];
  const int row = blockIdx.x;
  const bf16* xr = x + (size_t)row * ldx;
  float ss = 0.f;
  for (int i = threadIdx.x; i < n; i += blockDim.x) {
    const float v = bf(xr[i]);
    ss += v * v;
  }
  ss = block_sum(ss, red);
  const float r = rsqrtf(ss / n + EPS);
  for (int i = threadIdx.x; i < n; i += blockDim.x) y[(size_t)row * ldy + i] = __float2bfloat16_rn(bf(xr[i]) * r * bf(w[i]));
}

// ---------------------------------------------------------------- RoPE
__device__ __forceinline__ void rot(float a, float b, float c, float s, float& oa, float& ob) {
  oa = a * c - b * s;
  ob = a * s + b * c;
}
__global__ void k_rope(bf16* x, int rows, int heads, int dim, const int* pos, const int* rowmap, int ratio,
                       const float* table, int inverse) {
  const long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= (long)rows * heads * 32) return;
  const int pr = (int)(i % 32), hh = (int)((i / 32) % heads), r = (int)(i / (32 * heads));
  int p = pos[rowmap ? rowmap[r] : r];
  if (ratio > 1) p = p / ratio * ratio;
  const float c = table[(size_t)p * 64 + pr], s = inverse ? -table[(size_t)p * 64 + 32 + pr] : table[(size_t)p * 64 + 32 + pr];
  bf16* e = x + ((size_t)r * heads + hh) * dim + dim - 64 + 2 * pr;
  float oa, ob;
  rot(bf(e[0]), bf(e[1]), c, s, oa, ob);
  e[0] = __float2bfloat16_rn(oa);
  e[1] = __float2bfloat16_rn(ob);
}
__global__ void k_rope_store(const bf16* src, int rows, int dim, const int* rowmap, DsRows r, int ratio,
                             const float* table, int rope, bf16* dst, int rpp) {
  const long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= (long)rows * (dim / 2)) return;
  const int k = (int)(i % (dim / 2)), n = (int)(i / (dim / 2));
  const int row = rowmap ? rowmap[n] : n;
  const int p = r.rpos[row], j = p / ratio;
  const bf16* e = src + (size_t)n * dim + 2 * k;
  bf16* o = dst + ds_prow(r, r.rseq[row], j, rpp, dim) + 2 * k;
  const int pr = k - (dim - 64) / 2;
  if (!rope || pr < 0) {
    o[0] = e[0];
    o[1] = e[1];
    return;
  }
  const int pp = j * ratio;
  float oa, ob;
  rot(bf(e[0]), bf(e[1]), table[(size_t)pp * 64 + pr], table[(size_t)pp * 64 + 32 + pr], oa, ob);
  o[0] = __float2bfloat16_rn(oa);
  o[1] = __float2bfloat16_rn(ob);
}

// ---------------------------------------------------------------- compressor (ratio 2)
__global__ void k_compress2(const float* kv, const float* sc, const int* rows, DsRows r, const float* pend_kv,
                            const float* pend_sc, const bf16* nw, bf16* lat) {
  __shared__ float red[32];
  const int i = blockIdx.x, row = rows[i], s = r.rseq[row], slot = r.sslot[s];
  const int p = r.rpos[row];
  const bool prev_in_step = p - 1 >= r.sctx0[s];
  float v[HD / 256];
  float ss = 0.f;
#pragma unroll
  for (int j = 0; j < HD / 256; j++) {
    const int d = threadIdx.x + j * 256;
    const float k0 = prev_in_step ? kv[(size_t)(row - 1) * HD + d] : pend_kv[(size_t)slot * HD + d];
    const float s0 = prev_in_step ? sc[(size_t)(row - 1) * HD + d] : pend_sc[(size_t)slot * HD + d];
    const float k1 = kv[(size_t)row * HD + d], s1 = sc[(size_t)row * HD + d];
    const float m = fmaxf(s0, s1);
    const float e0 = expf(s0 - m), e1 = expf(s1 - m), z = e0 + e1;
    v[j] = bfr(k0 * (e0 / z) + k1 * (e1 / z));
    ss += v[j] * v[j];
  }
  ss = block_sum(ss, red);
  const float rr = rsqrtf(ss / HD + EPS);
#pragma unroll
  for (int j = 0; j < HD / 256; j++) {
    const int d = threadIdx.x + j * 256;
    lat[(size_t)i * HD + d] = __float2bfloat16_rn(v[j] * rr * bf(nw[d]));
  }
}
__global__ void k_pend2(const float* kv, const float* sc, DsRows r, float* pend_kv, float* pend_sc) {
  const int s = blockIdx.x;
  const int last = r.srow0[s + 1] - 1, p = r.send[s] - 1;
  if (p % 2) return;  // the chunk ends on a completed pair
  const int slot = r.sslot[s];
  for (int d = threadIdx.x; d < HD; d += blockDim.x) {
    pend_kv[(size_t)slot * HD + d] = kv[(size_t)last * HD + d];
    pend_sc[(size_t)slot * HD + d] = sc[(size_t)last * HD + d];
  }
}

// ---------------------------------------------------------------- f16-weight GEMV (router, indexer weights)
__global__ void k_gemv_f16(const bf16* x, int ldx, const half* W, float* y, int M, int N, int K) {
  const long gw = ((long)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  if (gw >= (long)M * N) return;
  const int row = (int)(gw / N), n = (int)(gw % N);
  const bf16* xr = x + (size_t)row * ldx;
  const half* wr = W + (size_t)n * K;
  float acc = 0.f;
  for (int k = lane * 8; k < K; k += 256) {
    const uint4 xv = *reinterpret_cast<const uint4*>(xr + k);
    const uint4 wv = *reinterpret_cast<const uint4*>(wr + k);
    const bf16* xp = reinterpret_cast<const bf16*>(&xv);
    const half* wp = reinterpret_cast<const half*>(&wv);
#pragma unroll
    for (int j = 0; j < 8; j++) acc += bf(xp[j]) * __half2float(wp[j]);
  }
  acc = warp_sum(acc);
  if (lane == 0) y[(size_t)row * N + n] = acc;
}
// The same GEMV for prompt chunks (DS_GEMV_TILE, 2026-12-06): one warp per R rows x C outputs instead of one output, so
// the f16 weight rows and the activation rows are read once per tile instead of once per output (at 2,048 rows the
// router read its 3.9 MB weight 2,048 times: ~0.87 ms a layer). Every output keeps k_gemv_f16's own arithmetic: the
// same lane split of K, the same per-lane loop order and expression, the same warp_sum, so the bits are identical.
template <int R, int C>
__global__ void k_gemv_f16_t(const bf16* x, int ldx, const half* W, float* y, int M, int N, int K) {
  const long gw = ((long)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  const int ntn = (N + C - 1) / C;
  if (gw >= (long)((M + R - 1) / R) * ntn) return;
  const int r0 = (int)(gw / ntn) * R, n0 = (int)(gw % ntn) * C;
  float acc[R][C];
#pragma unroll
  for (int r = 0; r < R; r++)
#pragma unroll
    for (int c = 0; c < C; c++) acc[r][c] = 0.f;
  for (int k = lane * 8; k < K; k += 256) {
    uint4 wv[C];
#pragma unroll
    for (int c = 0; c < C; c++)
      wv[c] = n0 + c < N ? *reinterpret_cast<const uint4*>(W + (size_t)(n0 + c) * K + k) : make_uint4(0, 0, 0, 0);
#pragma unroll
    for (int r = 0; r < R; r++) {
      if (r0 + r >= M) break;
      const uint4 xv = *reinterpret_cast<const uint4*>(x + (size_t)(r0 + r) * ldx + k);
      const bf16* xp = reinterpret_cast<const bf16*>(&xv);
#pragma unroll
      for (int c = 0; c < C; c++) {
        const half* wp = reinterpret_cast<const half*>(&wv[c]);
#pragma unroll
        for (int j = 0; j < 8; j++) acc[r][c] += bf(xp[j]) * __half2float(wp[j]);
      }
    }
  }
#pragma unroll
  for (int r = 0; r < R; r++)
#pragma unroll
    for (int c = 0; c < C; c++) {
      const float v = warp_sum(acc[r][c]);
      if (lane == 0 && r0 + r < M && n0 + c < N) y[(size_t)(r0 + r) * N + n0 + c] = v;
    }
}

// ---------------------------------------------------------------- indexer
// Rows row_off + blockIdx.x; scores go to sc row blockIdx.x (a tile of rows: the score scratch is bounded, not
// rows x MAX_CTX, 30 Nov). cand: one bit per block of 8 keys, cld 32-bit words per row (global row).
__global__ void __launch_bounds__(256) k_iscore(const bf16* qi, const float* wraw, const bf16* ikey, int rpp,
                                                DsRows r, int ratio, const uint32_t* cand, int cld, float* sc, int ld,
                                                int row_off) {
  __shared__ float qs[IH][ID];
  __shared__ float ws[IH];
  const int row = row_off + blockIdx.x, s = r.rseq[row];
  const int nk = r.send[s] / ratio, nv = (r.rpos[row] + 1) / ratio;
  const int t0 = blockIdx.y * 256;
  if (t0 >= nk) return;
  for (int i = threadIdx.x; i < IH * ID; i += 256) qs[i / ID][i % ID] = bf(qi[(size_t)row * IH * ID + i]);
  if (threadIdx.x < IH)
    ws[threadIdx.x] = bfr(wraw[(size_t)row * IH + threadIdx.x]) * (0.08838834764831845f * 0.17677669529663687f);
  __syncthreads();
  const int t = t0 + threadIdx.x;
  if (t >= nk) return;
  float out = -INFINITY;
  if (t < nv && (!cand || ((cand[(size_t)row * cld + t / (CBS * 32)] >> ((t / CBS) & 31)) & 1u))) {
    float acc[IH];
#pragma unroll
    for (int h = 0; h < IH; h++) acc[h] = 0.f;
    const uint4* kp = reinterpret_cast<const uint4*>(ikey + ds_prow(r, s, t, rpp, ID));
    for (int c = 0; c < ID / 8; c++) {
      const uint4 kv = kp[c];
      const bf16* kb = reinterpret_cast<const bf16*>(&kv);
      float k8[8];
#pragma unroll
      for (int j = 0; j < 8; j++) k8[j] = bf(kb[j]);
#pragma unroll
      for (int h = 0; h < IH; h++)
#pragma unroll
        for (int j = 0; j < 8; j++) acc[h] += qs[h][c * 8 + j] * k8[j];
    }
    out = 0.f;
#pragma unroll
    for (int h = 0; h < IH; h++) out += fmaxf(acc[h], 0.f) * ws[h];
  }
  sc[(size_t)blockIdx.x * ld + t] = out;
}

__device__ __forceinline__ uint32_t okey(float f) {
  const uint32_t b = __float_as_uint(f == 0.f ? 0.f : f);  // -0 ranks as +0 (the Mac engine's rule)
  return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

// Radix select of the k largest keys among n (key(i) gives the orderable uint). Leaves in sel[0..k) the chosen
// indices (any order); returns k. Block of TOPK_T threads; hist / misc in smem.
constexpr int TOPK_T = 512;
template <typename KeyF>
__device__ void radix_select(KeyF key, int n, int k, int* sel, int* hist, int* misc) {
  // misc: 0 prefix, 1 mask, 2 kneed, 3 nsel, 4 neq
  if (threadIdx.x == 0) {
    misc[0] = 0, misc[1] = 0, misc[2] = k, misc[3] = 0, misc[4] = 0;
  }
  for (int pass = 3; pass >= 0; pass--) {
    const int shift = pass * 8;
    for (int i = threadIdx.x; i < 256; i += blockDim.x) hist[i] = 0;
    __syncthreads();
    const uint32_t prefix = (uint32_t)misc[0], mask = (uint32_t)misc[1];
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
      const uint32_t u = key(i);
      if ((u & mask) == prefix) atomicAdd(&hist[(u >> shift) & 255], 1);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
      int need = misc[2], cum = 0;
      for (int b = 255; b >= 0; b--) {
        if (cum + hist[b] >= need) {
          misc[2] = need - cum;
          misc[0] = (int)(prefix | ((uint32_t)b << shift));
          misc[1] = (int)(mask | (255u << shift));
          break;
        }
        cum += hist[b];
      }
    }
    __syncthreads();
  }
  const uint32_t T = (uint32_t)misc[0];
  const int need_eq = misc[2];
  for (int i = threadIdx.x; i < n; i += blockDim.x)
    if (key(i) > T) sel[atomicAdd(&misc[3], 1)] = i;
  // keys equal to the threshold: the lowest indices first (was: atomic order, so the chosen set of a tie, e.g. many
  // zero indexer scores at 64k, changed from run to run; 2026-11-28). The set is deterministic; its order in sel is not
  // (k_topk sorts it, k_cand uses membership only).
  __shared__ int wsum[32];
  const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = (blockDim.x + 31) >> 5;
  int base = 0;
  for (int c0 = 0; c0 < n && base < need_eq; c0 += blockDim.x) {
    const int i = c0 + threadIdx.x;
    const bool eq = i < n && key(i) == T;
    const unsigned b = __ballot_sync(0xffffffffu, eq);
    if (lane == 0) wsum[w] = __popc(b);
    __syncthreads();
    int off = base, tot = 0;
    for (int k = 0; k < nw; k++) {
      if (k < w) off += wsum[k];
      tot += wsum[k];
    }
    if (eq && off + __popc(b & ((1u << lane) - 1)) < need_eq) sel[atomicAdd(&misc[3], 1)] = i;
    __syncthreads();
    base += tot;
  }
  __syncthreads();
}

__global__ void __launch_bounds__(TOPK_T) k_topk(const float* sc, int ld, DsRows r, int ratio, int* topk, int row_off) {
  __shared__ int sel[ITOPK], hist[256], misc[8];
  const int row = row_off + blockIdx.x, s = r.rseq[row];
  const int n = r.send[s] / ratio, nv = (r.rpos[row] + 1) / ratio;
  const int kk = min(ITOPK, n);
  int* out = topk + (size_t)row * ITOPK;
  if (nv <= ITOPK) {  // every key the row may see, in order, masked or not (the Mac engine's rule)
    for (int i = threadIdx.x; i < ITOPK; i += blockDim.x) out[i] = i < nv ? i : -1;
    return;
  }
  const float* rs = sc + (size_t)blockIdx.x * ld;
  radix_select([&](int i) { return okey(rs[i]); }, n, kk, sel, hist, misc);
  // bitonic sort of sel[0..512) ascending (kk == 512 here)
  for (int k2 = 2; k2 <= ITOPK; k2 <<= 1)
    for (int j = k2 >> 1; j > 0; j >>= 1) {
      for (int i = threadIdx.x; i < ITOPK; i += blockDim.x) {
        const int l = i ^ j;
        if (l > i) {
          const bool up = (i & k2) == 0;
          const int a = sel[i], b = sel[l];
          if ((a > b) == up) sel[i] = b, sel[l] = a;
        }
      }
      __syncthreads();
    }
  // chosen keys past the row's limit or with score -inf (masked) become -1, front-packed: the valid keys ascending, then
  // -1s (the Mac engine's ds_topk_sel; attention walks this list, so its order is part of the result)
  if (threadIdx.x == 0) {
    int c = 0;
    for (int i = 0; i < ITOPK; i++)
      if (sel[i] < nv && rs[sel[i]] != -INFINITY) out[c++] = sel[i];
    for (; c < ITOPK; c++) out[c] = -1;
  }
}

__global__ void __launch_bounds__(TOPK_T) k_cand(const float* sc, int ld, DsRows r, int ratio, uint32_t* cand, int cld,
                                                  int row_off) {
  __shared__ int sel[CBLK], hist[256], misc[8];
  const int row = row_off + blockIdx.x, s = r.rseq[row];
  const int n = r.send[s] / ratio, nv = (r.rpos[row] + 1) / ratio;
  const int nb = cdiv(n, CBS), last = nv >= 1 ? (nv - 1) / CBS : -1;
  const float* rs = sc + (size_t)blockIdx.x * ld;
  uint32_t* out = cand + (size_t)row * cld;  // bit b: block b (was one byte per block, 30 Nov; same set)
  auto bmax = [&](int b) {
    float m = -INFINITY;
    for (int t = b * CBS; t < min(n, b * CBS + CBS); t++) m = fmaxf(m, rs[t]);
    return m;
  };
  for (int b = threadIdx.x; b < cld; b += blockDim.x) out[b] = 0;
  __syncthreads();
  if (nb <= CBLK) {
    for (int b = threadIdx.x; b < nb; b += blockDim.x)
      if (bmax(b) > -INFINITY) atomicOr(&out[b >> 5], 1u << (b & 31));
    return;
  }
  radix_select([&](int b) { return b == last ? 0xffffffffu : okey(bmax(b)); }, nb, CBLK, sel, hist, misc);
  for (int i = threadIdx.x; i < CBLK; i += blockDim.x) {
    const int b = sel[i];
    if (bmax(b) > -INFINITY) atomicOr(&out[b >> 5], 1u << (b & 31));
  }
}

// ---------------------------------------------------------------- attention core
// DS_KV8 key rows (ds_kernels.h): a pool base / key pointer with bit 0 set is an FP8 row; kv_load returns 8 bf16 values
// either way (an FP8 code times its row scale, rounded to bf16). A bf16 pool takes the unchanged load.
__device__ __forceinline__ const bf16* pool_row(const bf16* pool, const DsRows& r, int s, int t, int rpp) {
  const uintptr_t u = reinterpret_cast<uintptr_t>(pool);
  if (!(u & 1)) return pool + ds_prow(r, s, t, rpp, HD);
  const uint8_t* b = reinterpret_cast<const uint8_t*>(u & ~(uintptr_t)1);
  return reinterpret_cast<const bf16*>(reinterpret_cast<uintptr_t>(b + ds_prow(r, s, t, rpp, DS_KV8_ROW)) | 1);
}
__device__ __forceinline__ float kv8_f(uint8_t c) {
  return __half2float(__half(__nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t)c, __NV_E4M3)));
}
__device__ __forceinline__ uint4 kv_load(const bf16* p, int c) {
  const uintptr_t u = reinterpret_cast<uintptr_t>(p);
  if (!(u & 1)) return reinterpret_cast<const uint4*>(p)[c];
  const uint8_t* row = reinterpret_cast<const uint8_t*>(u & ~(uintptr_t)1);
  const float sc = *reinterpret_cast<const float*>(row + HD);
  const uint2 w = reinterpret_cast<const uint2*>(row)[c];
  const uint8_t* b = reinterpret_cast<const uint8_t*>(&w);
  uint4 o;
  uint32_t* oo = &o.x;
#pragma unroll
  for (int i = 0; i < 4; i++) {
    const __nv_bfloat162 v = __floats2bfloat162_rn(kv8_f(b[2 * i]) * sc, kv8_f(b[2 * i + 1]) * sc);
    oo[i] = *reinterpret_cast<const uint32_t*>(&v);
  }
  return o;
}

constexpr int AT_H = 16, AT_KT = 16, AT_MAXK = WIN + ITOPK, AT_LDK = HD + 8;
constexpr size_t AT_SMEM = (size_t)AT_H * HD * 2 + (size_t)AT_KT * AT_LDK * 2 + (size_t)AT_H * AT_MAXK * 4 +
                           (size_t)AT_MAXK * sizeof(void*);

__global__ void __launch_bounds__(256) k_attn(const bf16* __restrict__ q, const bf16* __restrict__ kvw,
                                              const bf16* __restrict__ ring_l, const bf16* __restrict__ pool, int rpp,
                                              const int* __restrict__ topk, const float* __restrict__ sink, DsRows r,
                                              const float* __restrict__ table, int Hl, bf16* __restrict__ o) {
  extern __shared__ __align__(16) uint8_t smem[];
  bf16* qs = reinterpret_cast<bf16*>(smem);
  bf16* ks = qs + AT_H * HD;
  float* sc = reinterpret_cast<float*>(ks + AT_KT * AT_LDK);
  const bf16** kp = reinterpret_cast<const bf16**>(sc + AT_H * AT_MAXK);
  __shared__ int nk_s;
  const int row = blockIdx.x, h0 = blockIdx.y * AT_H, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int s = r.rseq[row], slot = r.sslot[s], ctx0 = r.sctx0[s], row0 = r.srow0[s];
  const int p = r.rpos[row], lo = max(0, p - WIN + 1), nwin = p - lo + 1;
  // key pointers: window positions lo..p, then the selected pool rows (ascending)
  for (int i = tid; i < nwin; i += 256) {
    const int pp = lo + i;
    kp[i] = pp >= ctx0 ? kvw + (size_t)(row0 + pp - ctx0) * HD : ring_l + ((size_t)slot * RING + pp % RING) * HD;
  }
  // the selected pool rows: k_topk front-packs them (valid indices ascending, then -1), so every thread places its
  // entries at their own index and the last valid one sets the count (was: thread 0 alone, 512 dependent loads ~150 us
  // a call at one row; 30 Nov). Same pointers in the same order.
  if (tid == 0) nk_s = nwin;
  __syncthreads();
  if (pool && topk) {
    const int* tk = topk + (size_t)row * ITOPK;
    for (int i = tid; i < ITOPK; i += 256) {
      const int t = tk[i];
      if (t >= 0) {
        kp[nwin + i] = pool_row(pool, r, s, t, rpp);
        if (i == ITOPK - 1 || tk[i + 1] < 0) nk_s = nwin + i + 1;
      }
    }
  }
  for (int i = tid; i < AT_H * HD / 8; i += 256)
    reinterpret_cast<uint4*>(qs)[i] = reinterpret_cast<const uint4*>(q + ((size_t)row * Hl + h0) * HD)[i];
  __syncthreads();
  const int nk = nk_s;
  const float scale = 0.04419417382415922f;  // 512^-0.5
  // scores
  for (int k0 = 0; k0 < nk; k0 += AT_KT) {
    const int kt = min(AT_KT, nk - k0);
    for (int i = tid; i < AT_KT * HD / 8; i += 256) {
      const int kk = i / (HD / 8), c = i % (HD / 8);
      uint4 v = make_uint4(0, 0, 0, 0);
      if (kk < kt) v = kv_load(kp[k0 + kk], c);
      *reinterpret_cast<uint4*>(ks + kk * AT_LDK + c * 8) = v;
    }
    __syncthreads();
    {
      const int hh = tid / AT_KT, kk = tid % AT_KT;
      if (kk < kt) {
        const __nv_bfloat162* qa = reinterpret_cast<const __nv_bfloat162*>(qs + hh * HD);
        const __nv_bfloat162* ka = reinterpret_cast<const __nv_bfloat162*>(ks + kk * AT_LDK);
        float acc = 0.f;
        for (int d = 0; d < HD / 2; d++) {
          const float2 a = __bfloat1622float2(qa[d]), b = __bfloat1622float2(ka[d]);
          acc += a.x * b.x;
          acc += a.y * b.y;
        }
        sc[hh * AT_MAXK + k0 + kk] = acc * scale;
      }
    }
    __syncthreads();
  }
  // softmax with the sink (warp w: heads 2w, 2w+1)
  for (int hh = warp * 2; hh < warp * 2 + 2; hh++) {
    float* sr = sc + hh * AT_MAXK;
    const float sk = sink[h0 + hh];
    float m = sk;
    for (int i = lane; i < nk; i += 32) m = fmaxf(m, sr[i]);
    m = warp_max(m);
    float z = 0.f;
    for (int i = lane; i < nk; i += 32) z += expf(sr[i] - m);
    z = warp_sum(z) + expf(sk - m);
    const float iz = 1.f / z;
    for (int i = lane; i < nk; i += 32) sr[i] = expf(sr[i] - m) * iz;
  }
  __syncthreads();
  // O = P V (V = the same rows); thread: dims 2 tid, 2 tid + 1 of all 16 heads
  float acc[AT_H][2];
#pragma unroll
  for (int hh = 0; hh < AT_H; hh++) acc[hh][0] = acc[hh][1] = 0.f;
  for (int k0 = 0; k0 < nk; k0 += AT_KT) {
    const int kt = min(AT_KT, nk - k0);
    for (int i = tid; i < AT_KT * HD / 8; i += 256) {
      const int kk = i / (HD / 8), c = i % (HD / 8);
      if (kk < kt) *reinterpret_cast<uint4*>(ks + kk * AT_LDK + c * 8) = kv_load(kp[k0 + kk], c);
    }
    __syncthreads();
    for (int kk = 0; kk < kt; kk++) {
      const float2 v = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(ks + kk * AT_LDK)[tid]);
#pragma unroll
      for (int hh = 0; hh < AT_H; hh++) {
        const float pw = sc[hh * AT_MAXK + k0 + kk];
        acc[hh][0] += pw * v.x;
        acc[hh][1] += pw * v.y;
      }
    }
    __syncthreads();
  }
  // inverse RoPE on the last 64 dims (pairs 2 tid, 2 tid + 1 for tid >= 224), bf16 out
  const int d = 2 * tid;
  const int pr = (d - (HD - 64)) / 2;
#pragma unroll
  for (int hh = 0; hh < AT_H; hh++) {
    float a = bfr(acc[hh][0]), b = bfr(acc[hh][1]);  // attention output is bf16 before the inverse rotation
    if (pr >= 0) {
      const float c = table[(size_t)p * 64 + pr], sn = -table[(size_t)p * 64 + 32 + pr];
      float oa, ob;
      rot(a, b, c, sn, oa, ob);
      a = oa, b = ob;
    }
    __nv_bfloat162 w2 = __floats2bfloat162_rn(a, b);
    *reinterpret_cast<__nv_bfloat162*>(o + ((size_t)row * Hl + h0 + hh) * HD + d) = w2;
  }
}

// Tensor-core attention core (DS_ATTN_TC=1, 2026-11-28). Same keys, softmax and output as k_attn. Exact class:
// QK^T on bf16 mma with fp32 accumulation (the products are exact, only the summation order differs from k_attn);
// P V with P split hi + lo into two bf16 mmas (relative error of P <= 2^-16, far below the bf16 output rounding).
// One CTA per (row, 16 heads), 8 warps. Scores: key tiles of 32 = 4 n8-tiles x 2 K halves per warp pair.
// P V: warp w owns output dims [64 w, 64 w + 64) (8 n8-tiles).
constexpr int TC_KT = 32, TC_LD = HD + 8;
constexpr size_t TC_SMEM = (size_t)AT_H * TC_LD * 2 + (size_t)TC_KT * TC_LD * 2 + (size_t)AT_H * AT_MAXK * 4 +
                           (size_t)AT_MAXK * sizeof(void*) + (size_t)4 * 16 * 8 * 4;

__device__ __forceinline__ void mma_bf16(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                         uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t pack_bf(bf16 lo, bf16 hi) {
  return (uint32_t)__bfloat16_as_ushort(lo) | ((uint32_t)__bfloat16_as_ushort(hi) << 16);
}
// fp32 pair -> (hi, lo) bf16 pairs: x = hi + lo + O(2^-16 x)
__device__ __forceinline__ void split2(float x, float y, uint32_t& hi, uint32_t& lo) {
  const bf16 xh = __float2bfloat16_rn(x), yh = __float2bfloat16_rn(y);
  hi = pack_bf(xh, yh);
  lo = pack_bf(__float2bfloat16_rn(x - __bfloat162float(xh)), __float2bfloat16_rn(y - __bfloat162float(yh)));
}

// SPLIT (DS_ATTN_SPLIT=n, small steps; 30 Nov): grid z = n key ranges (whole 32-key tiles). Each CTA keeps its range's
// max m, sum z = sum exp(s - m) and unnormalized O = sum exp(s - m) V (fp32) in part; k_attn_comb merges the ranges
// with the sink. Exact class (fp32 sums, the same hi/lo bf16 P split), not bit-identical to SPLIT = false (P is
// normalized after the PV product instead of before it, and the sums are regrouped).
template <bool SPLIT>
__global__ void __launch_bounds__(256) k_attn_tc(const bf16* __restrict__ q, const bf16* __restrict__ kvw,
                                                 const bf16* __restrict__ ring_l, const bf16* __restrict__ pool, int rpp,
                                                 const int* __restrict__ topk, const float* __restrict__ sink, DsRows r,
                                                 const float* __restrict__ table, int Hl, bf16* __restrict__ o,
                                                 float* __restrict__ part) {
  extern __shared__ __align__(16) uint8_t smem[];
  bf16* qs = reinterpret_cast<bf16*>(smem);
  bf16* ks = qs + AT_H * TC_LD;
  float* sc = reinterpret_cast<float*>(ks + TC_KT * TC_LD);
  const bf16** kp = reinterpret_cast<const bf16**>(sc + AT_H * AT_MAXK);
  float* red = reinterpret_cast<float*>(kp + AT_MAXK);
  __shared__ int nk_s;
  const int row = blockIdx.x, h0 = blockIdx.y * AT_H, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int g = lane >> 2, t = lane & 3;
  const int s = r.rseq[row], slot = r.sslot[s], ctx0 = r.sctx0[s], row0 = r.srow0[s];
  const int p = r.rpos[row], lo = max(0, p - WIN + 1), nwin = p - lo + 1;
  for (int i = tid; i < nwin; i += 256) {
    const int pp = lo + i;
    kp[i] = pp >= ctx0 ? kvw + (size_t)(row0 + pp - ctx0) * HD : ring_l + ((size_t)slot * RING + pp % RING) * HD;
  }
  // the selected pool rows: k_topk front-packs them (valid indices ascending, then -1), so every thread places its
  // entries at their own index and the last valid one sets the count (was: thread 0 alone, 512 dependent loads ~150 us
  // a call at one row; 30 Nov). Same pointers in the same order.
  if (tid == 0) nk_s = nwin;
  __syncthreads();
  if (pool && topk) {
    const int* tk = topk + (size_t)row * ITOPK;
    for (int i = tid; i < ITOPK; i += 256) {
      const int t = tk[i];
      if (t >= 0) {
        kp[nwin + i] = pool_row(pool, r, s, t, rpp);
        if (i == ITOPK - 1 || tk[i + 1] < 0) nk_s = nwin + i + 1;
      }
    }
  }
  for (int i = tid; i < AT_H * HD / 8; i += 256) {
    const int hh = i / (HD / 8), c = i % (HD / 8);
    *reinterpret_cast<uint4*>(qs + hh * TC_LD + c * 8) =
        reinterpret_cast<const uint4*>(q + ((size_t)row * Hl + h0 + hh) * HD)[c];
  }
  __syncthreads();
  int kb0 = 0, kb1 = nk_s;  // this CTA's keys
  if (SPLIT) {
    const int tiles = (nk_s + TC_KT - 1) / TC_KT, per = (tiles + gridDim.z - 1) / gridDim.z;
    kb0 = min(nk_s, (int)blockIdx.z * per * TC_KT), kb1 = min(nk_s, kb0 + per * TC_KT);
  }
  const int nk = kb1 - kb0, nkp = (nk + TC_KT - 1) / TC_KT * TC_KT;
  const float scale = 0.04419417382415922f;  // 512^-0.5
  auto stage = [&](int k0, int kt) {
    for (int i = tid; i < TC_KT * HD / 8; i += 256) {
      const int kk = i / (HD / 8), c = i % (HD / 8);
      uint4 v = make_uint4(0, 0, 0, 0);
      if (kk < kt) v = kv_load(kp[kb0 + k0 + kk], c);
      *reinterpret_cast<uint4*>(ks + kk * TC_LD + c * 8) = v;
    }
  };
  // ---- scores: warp = (n8 tile nt = warp & 3, K half kh = warp >> 2)
  const int nt = warp & 3, kh = warp >> 2;
  for (int k0 = 0; k0 < nk; k0 += TC_KT) {
    const int kt = min(TC_KT, nk - k0);
    stage(k0, kt);
    __syncthreads();
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    const bf16* kb = ks + (nt * 8 + g) * TC_LD;
#pragma unroll 4
    for (int ks16 = kh * (HD / 32); ks16 < (kh + 1) * (HD / 32); ks16++) {
      const int d0 = ks16 * 16 + 2 * t;
      const uint32_t a0 = *reinterpret_cast<const uint32_t*>(qs + g * TC_LD + d0);
      const uint32_t a1 = *reinterpret_cast<const uint32_t*>(qs + (g + 8) * TC_LD + d0);
      const uint32_t a2 = *reinterpret_cast<const uint32_t*>(qs + g * TC_LD + d0 + 8);
      const uint32_t a3 = *reinterpret_cast<const uint32_t*>(qs + (g + 8) * TC_LD + d0 + 8);
      const uint32_t b0 = *reinterpret_cast<const uint32_t*>(kb + d0);
      const uint32_t b1 = *reinterpret_cast<const uint32_t*>(kb + d0 + 8);
      mma_bf16(acc, a0, a1, a2, a3, b0, b1);
    }
    if (kh == 1) {
      float* rp = red + nt * 128 + lane * 4;
      rp[0] = acc[0], rp[1] = acc[1], rp[2] = acc[2], rp[3] = acc[3];
    }
    __syncthreads();
    if (kh == 0) {
      const float* rp = red + nt * 128 + lane * 4;
      const int kc = nt * 8 + 2 * t;
      if (kc < kt) sc[g * AT_MAXK + k0 + kc] = (acc[0] + rp[0]) * scale, sc[(g + 8) * AT_MAXK + k0 + kc] = (acc[2] + rp[2]) * scale;
      if (kc + 1 < kt)
        sc[g * AT_MAXK + k0 + kc + 1] = (acc[1] + rp[1]) * scale, sc[(g + 8) * AT_MAXK + k0 + kc + 1] = (acc[3] + rp[3]) * scale;
    }
    __syncthreads();
  }
  // ---- softmax with the sink (as k_attn); the padded tail of each row gets P = 0
  for (int hh = warp * 2; hh < warp * 2 + 2; hh++) {
    float* sr = sc + hh * AT_MAXK;
    const float sk = SPLIT ? -INFINITY : sink[h0 + hh];
    float m = sk;
    for (int i = lane; i < nk; i += 32) m = fmaxf(m, sr[i]);
    m = warp_max(m);
    float z = 0.f;
    for (int i = lane; i < nk; i += 32) z += expf(sr[i] - m);
    z = warp_sum(z) + (SPLIT ? 0.f : expf(sk - m));
    const float iz = SPLIT ? 1.f : 1.f / z;
    for (int i = lane; i < nk; i += 32) sr[i] = expf(sr[i] - m) * iz;
    for (int i = nk + lane; i < nkp; i += 32) sr[i] = 0.f;
    if (SPLIT && lane == 0) {  // [row][head][split][m, z]
      float* pm = part + ((((size_t)row * Hl + h0 + hh) * gridDim.z + blockIdx.z) * 2);
      pm[0] = nk ? m : -INFINITY, pm[1] = nk ? z : 0.f;
    }
  }
  __syncthreads();
  // ---- O = P V: warp w owns dims [64 w, 64 w + 64)
  float acc[8][4];
#pragma unroll
  for (int j = 0; j < 8; j++) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;
  for (int k0 = 0; k0 < nk; k0 += TC_KT) {
    stage(k0, min(TC_KT, nk - k0));
    __syncthreads();
#pragma unroll
    for (int kb = 0; kb < TC_KT; kb += 16) {
      const float* p0 = sc + g * AT_MAXK + k0 + kb + 2 * t;
      const float* p1 = sc + (g + 8) * AT_MAXK + k0 + kb + 2 * t;
      uint32_t ah[4], al[4];
      split2(p0[0], p0[1], ah[0], al[0]);
      split2(p1[0], p1[1], ah[1], al[1]);
      split2(p0[8], p0[9], ah[2], al[2]);
      split2(p1[8], p1[9], ah[3], al[3]);
      const bf16* v0 = ks + (kb + 2 * t) * TC_LD;
#pragma unroll
      for (int j = 0; j < 8; j++) {
        const int n = warp * 64 + j * 8 + g;
        const uint32_t b0 = pack_bf(v0[n], v0[TC_LD + n]);
        const uint32_t b1 = pack_bf(v0[8 * TC_LD + n], v0[9 * TC_LD + n]);
        mma_bf16(acc[j], ah[0], ah[1], ah[2], ah[3], b0, b1);
        mma_bf16(acc[j], al[0], al[1], al[2], al[3], b0, b1);
      }
    }
    __syncthreads();
  }
  if (SPLIT) {  // unnormalized O of this range: [row][head][split][512] after the m / z block
    float* po = part + (size_t)gridDim.x * Hl * gridDim.z * 2;
#pragma unroll
    for (int j = 0; j < 8; j++) {
      const int d = warp * 64 + j * 8 + 2 * t;
#pragma unroll
      for (int half = 0; half < 2; half++) {
        const int hh = g + 8 * half;
        float* dst = po + ((((size_t)row * Hl + h0 + hh) * gridDim.z + blockIdx.z) * HD + d);
        dst[0] = acc[j][2 * half], dst[1] = acc[j][2 * half + 1];
      }
    }
    return;
  }
  // ---- bf16, inverse RoPE on the last 64 dims, store (C layout: [head g | g + 8][dim n0 + 2t, + 1])
#pragma unroll
  for (int j = 0; j < 8; j++) {
    const int d = warp * 64 + j * 8 + 2 * t, pr = (d - (HD - 64)) / 2;
#pragma unroll
    for (int half = 0; half < 2; half++) {
      const int hh = g + 8 * half;
      float a = bfr(acc[j][2 * half]), b = bfr(acc[j][2 * half + 1]);
      if (d >= HD - 64) {
        const float c = table[(size_t)p * 64 + pr], sn = -table[(size_t)p * 64 + 32 + pr];
        float oa, ob;
        rot(a, b, c, sn, oa, ob);
        a = oa, b = ob;
      }
      *reinterpret_cast<__nv_bfloat162*>(o + ((size_t)row * Hl + h0 + hh) * HD + d) = __floats2bfloat162_rn(a, b);
    }
  }
}

// DS_ATTN_X (1 Dec, exact: bit-identical to k_attn_tc<false>). k_attn_tc<false> is three phases in one CTA per (row, 16
// heads): (a) every score (acc_kh0 + acc_kh1) * scale, each key on its own; (b) per head a max, a lane-strided sum and
// P = exp(s - m) / z; (c) O = P V as one chain of mma ops over the keys per output element, each dim on its own. At one
// row that is 2 CTAs walking ~640 keys twice (~160 us a layer). Here (a) runs over CTAs by chunks of key tiles
// (k_attn_x_sc, scores to the part scratch), and (b) + (c) over CTAs by 64-dim slices (k_attn_x_pv: each CTA redoes
// (b) for its 16 heads with the same loops, then its dims' mma chains in the same order). Every output element sees the
// same instructions on the same operands in the same order, hence the same bits; batch invariance is unchanged.
constexpr int AX_D = 64, AX_LD = AX_D + 8;  // dims per k_attn_x_pv CTA, its V stage row stride

// keys of a row: the window (positions lo..p), then the selected pool rows (k_topk front-packs them)
__device__ __forceinline__ const bf16* ax_key(int i, int nwin, int lo, int ctx0, int row0, int slot, const bf16* kvw,
                                              const bf16* ring_l, const bf16* pool, int rpp, const int* tk,
                                              const DsRows& r, int s) {
  if (i < nwin) {
    const int pp = lo + i;
    return pp >= ctx0 ? kvw + (size_t)(row0 + pp - ctx0) * HD : ring_l + ((size_t)slot * RING + pp % RING) * HD;
  }
  return pool_row(pool, r, s, tk[i - nwin], rpp);
}
// the row's key count, as k_attn_tc: nwin, plus the valid selected rows (ascending, then -1)
__device__ __forceinline__ void ax_count(int& nk_s, int nwin, const bf16* pool, const int* tk) {
  if (threadIdx.x == 0) nk_s = nwin;
  __syncthreads();
  if (pool && tk)
    for (int i = threadIdx.x; i < ITOPK; i += blockDim.x)
      if (tk[i] >= 0 && (i == ITOPK - 1 || tk[i + 1] < 0)) nk_s = nwin + i + 1;
  __syncthreads();
}

// (a) grid (M, Hl / AT_H, chunks of tpc 32-key tiles): sc[row][head][key] (fp32, ld AT_MAXK)
__global__ void __launch_bounds__(256) k_attn_x_sc(const bf16* __restrict__ q, const bf16* __restrict__ kvw,
                                                   const bf16* __restrict__ ring_l, const bf16* __restrict__ pool,
                                                   int rpp, const int* __restrict__ topk, DsRows r, int Hl, int tpc,
                                                   float* __restrict__ scg) {
  extern __shared__ __align__(16) uint8_t smem[];
  bf16* qs = reinterpret_cast<bf16*>(smem);
  bf16* ks = qs + AT_H * TC_LD;
  float* red = reinterpret_cast<float*>(ks + TC_KT * TC_LD);
  __shared__ int nk_s;
  const int row = blockIdx.x, h0 = blockIdx.y * AT_H, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int g = lane >> 2, t = lane & 3;
  const int s = r.rseq[row], slot = r.sslot[s], ctx0 = r.sctx0[s], row0 = r.srow0[s];
  const int p = r.rpos[row], lo = max(0, p - WIN + 1), nwin = p - lo + 1;
  const int* tk = topk ? topk + (size_t)row * ITOPK : nullptr;
  ax_count(nk_s, nwin, pool, tk);
  const int nk = nk_s, kc0 = blockIdx.z * tpc * TC_KT, kc1 = min(nk, kc0 + tpc * TC_KT);
  if (kc0 >= nk) return;
  for (int i = tid; i < AT_H * HD / 8; i += 256) {
    const int hh = i / (HD / 8), c = i % (HD / 8);
    *reinterpret_cast<uint4*>(qs + hh * TC_LD + c * 8) =
        reinterpret_cast<const uint4*>(q + ((size_t)row * Hl + h0 + hh) * HD)[c];
  }
  const float scale = 0.04419417382415922f;  // 512^-0.5, as k_attn_tc
  float* sco = scg + ((size_t)row * Hl + h0) * AT_MAXK;
  const int nt = warp & 3, kh = warp >> 2;
  for (int k0 = kc0; k0 < kc1; k0 += TC_KT) {
    const int kt = min(TC_KT, nk - k0);
    for (int i = tid; i < TC_KT * HD / 8; i += 256) {
      const int kk = i / (HD / 8), c = i % (HD / 8);
      uint4 v = make_uint4(0, 0, 0, 0);
      if (kk < kt) v = kv_load(ax_key(k0 + kk, nwin, lo, ctx0, row0, slot, kvw, ring_l, pool, rpp, tk, r, s), c);
      *reinterpret_cast<uint4*>(ks + kk * TC_LD + c * 8) = v;
    }
    __syncthreads();
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    const bf16* kb = ks + (nt * 8 + g) * TC_LD;
#pragma unroll 4
    for (int ks16 = kh * (HD / 32); ks16 < (kh + 1) * (HD / 32); ks16++) {
      const int d0 = ks16 * 16 + 2 * t;
      const uint32_t a0 = *reinterpret_cast<const uint32_t*>(qs + g * TC_LD + d0);
      const uint32_t a1 = *reinterpret_cast<const uint32_t*>(qs + (g + 8) * TC_LD + d0);
      const uint32_t a2 = *reinterpret_cast<const uint32_t*>(qs + g * TC_LD + d0 + 8);
      const uint32_t a3 = *reinterpret_cast<const uint32_t*>(qs + (g + 8) * TC_LD + d0 + 8);
      const uint32_t b0 = *reinterpret_cast<const uint32_t*>(kb + d0);
      const uint32_t b1 = *reinterpret_cast<const uint32_t*>(kb + d0 + 8);
      mma_bf16(acc, a0, a1, a2, a3, b0, b1);
    }
    if (kh == 1) {
      float* rp = red + nt * 128 + lane * 4;
      rp[0] = acc[0], rp[1] = acc[1], rp[2] = acc[2], rp[3] = acc[3];
    }
    __syncthreads();
    if (kh == 0) {
      const float* rp = red + nt * 128 + lane * 4;
      const int kc = nt * 8 + 2 * t;
      if (kc < kt) sco[g * AT_MAXK + k0 + kc] = (acc[0] + rp[0]) * scale, sco[(g + 8) * AT_MAXK + k0 + kc] = (acc[2] + rp[2]) * scale;
      if (kc + 1 < kt)
        sco[g * AT_MAXK + k0 + kc + 1] = (acc[1] + rp[1]) * scale, sco[(g + 8) * AT_MAXK + k0 + kc + 1] = (acc[3] + rp[3]) * scale;
    }
    __syncthreads();
  }
}

// (b) + (c) grid (M, Hl / AT_H, HD / AX_D): softmax with the sink for the CTA's 16 heads (k_attn_tc's loops), then
// O = P V for dims [AX_D z, AX_D z + AX_D): warp w owns the n8 tile w (k_attn_tc: warp w, j = its 8 tiles)
__global__ void __launch_bounds__(256) k_attn_x_pv(const bf16* __restrict__ kvw, const bf16* __restrict__ ring_l,
                                                   const bf16* __restrict__ pool, int rpp, const int* __restrict__ topk,
                                                   const float* __restrict__ sink, DsRows r,
                                                   const float* __restrict__ table, int Hl,
                                                   const float* __restrict__ scg, bf16* __restrict__ o) {
  extern __shared__ __align__(16) uint8_t smem[];
  float* sc = reinterpret_cast<float*>(smem);
  bf16* vs = reinterpret_cast<bf16*>(sc + AT_H * AT_MAXK);
  __shared__ int nk_s;
  const int row = blockIdx.x, h0 = blockIdx.y * AT_H, dz = blockIdx.z * AX_D, tid = threadIdx.x, lane = tid & 31,
            warp = tid >> 5;
  const int g = lane >> 2, t = lane & 3;
  const int s = r.rseq[row], slot = r.sslot[s], ctx0 = r.sctx0[s], row0 = r.srow0[s];
  const int p = r.rpos[row], lo = max(0, p - WIN + 1), nwin = p - lo + 1;
  const int* tk = topk ? topk + (size_t)row * ITOPK : nullptr;
  ax_count(nk_s, nwin, pool, tk);
  const int nk = nk_s, nkp = (nk + TC_KT - 1) / TC_KT * TC_KT;
  const float* sci = scg + ((size_t)row * Hl + h0) * AT_MAXK;
  for (int i = tid; i < AT_H * AT_MAXK; i += 256) sc[i] = (i % AT_MAXK) < nk ? sci[i] : 0.f;
  __syncthreads();
  for (int hh = warp * 2; hh < warp * 2 + 2; hh++) {  // k_attn_tc<false>'s softmax, unchanged
    float* sr = sc + hh * AT_MAXK;
    const float sk = sink[h0 + hh];
    float m = sk;
    for (int i = lane; i < nk; i += 32) m = fmaxf(m, sr[i]);
    m = warp_max(m);
    float z = 0.f;
    for (int i = lane; i < nk; i += 32) z += expf(sr[i] - m);
    z = warp_sum(z) + expf(sk - m);
    const float iz = 1.f / z;
    for (int i = lane; i < nk; i += 32) sr[i] = expf(sr[i] - m) * iz;
    for (int i = nk + lane; i < nkp; i += 32) sr[i] = 0.f;
  }
  __syncthreads();
  float acc[4] = {0.f, 0.f, 0.f, 0.f};
  for (int k0 = 0; k0 < nk; k0 += TC_KT) {
    const int kt = min(TC_KT, nk - k0);
    {  // this CTA's dims of 32 keys (zero rows past the end, as k_attn_tc's stage)
      const int kk = tid / (AX_D / 8), c = tid % (AX_D / 8);
      uint4 v = make_uint4(0, 0, 0, 0);
      if (kk < kt) v = kv_load(ax_key(k0 + kk, nwin, lo, ctx0, row0, slot, kvw, ring_l, pool, rpp, tk, r, s), c + dz / 8);
      *reinterpret_cast<uint4*>(vs + kk * AX_LD + c * 8) = v;
    }
    __syncthreads();
#pragma unroll
    for (int kb = 0; kb < TC_KT; kb += 16) {
      const float* p0 = sc + g * AT_MAXK + k0 + kb + 2 * t;
      const float* p1 = sc + (g + 8) * AT_MAXK + k0 + kb + 2 * t;
      uint32_t ah[4], al[4];
      split2(p0[0], p0[1], ah[0], al[0]);
      split2(p1[0], p1[1], ah[1], al[1]);
      split2(p0[8], p0[9], ah[2], al[2]);
      split2(p1[8], p1[9], ah[3], al[3]);
      const bf16* v0 = vs + (kb + 2 * t) * AX_LD;
      const int n = warp * 8 + g;
      const uint32_t b0 = pack_bf(v0[n], v0[AX_LD + n]);
      const uint32_t b1 = pack_bf(v0[8 * AX_LD + n], v0[9 * AX_LD + n]);
      mma_bf16(acc, ah[0], ah[1], ah[2], ah[3], b0, b1);
      mma_bf16(acc, al[0], al[1], al[2], al[3], b0, b1);
    }
    __syncthreads();
  }
  // bf16, inverse RoPE on the last 64 dims, store (k_attn_tc's epilogue)
  const int d = dz + warp * 8 + 2 * t, pr = (d - (HD - 64)) / 2;
#pragma unroll
  for (int half = 0; half < 2; half++) {
    const int hh = g + 8 * half;
    float a = bfr(acc[2 * half]), b = bfr(acc[2 * half + 1]);
    if (d >= HD - 64) {
      const float c = table[(size_t)p * 64 + pr], sn = -table[(size_t)p * 64 + 32 + pr];
      float oa, ob;
      rot(a, b, c, sn, oa, ob);
      a = oa, b = ob;
    }
    *reinterpret_cast<__nv_bfloat162*>(o + ((size_t)row * Hl + h0 + hh) * HD + d) = __floats2bfloat162_rn(a, b);
  }
}
constexpr size_t AX_SC_SMEM = (size_t)AT_H * TC_LD * 2 + (size_t)TC_KT * TC_LD * 2 + 4 * 128 * 4;
constexpr size_t AX_PV_SMEM = (size_t)AT_H * AT_MAXK * 4 + (size_t)TC_KT * AX_LD * 2;

// DS_ATTN_INV (1 Dec): batch-invariant split attention. A row's keys split into fixed ranges of DS_ATTN_TPS 32-key tiles
// (so a row's splits depend on its own key count only). Each split gives (m_j, z_j, O_j) as k_attn_tc<true>; the splits
// are folded in order j = 0, 1, .. with attn_fold (running max, explicit _rn ops) and finished with the sink by
// attn_finish. Small steps: one CTA per split writes its partial, k_attn_inv_comb folds them (gz = max splits). Large
// steps: one CTA per (row, 16 heads) walks the splits and folds in registers (gz = 1). Same partials, same folds in the
// same order: the same bits at any step size. Exact class (not bit-identical to k_attn_tc<false>).
__device__ __forceinline__ void attn_fold(float& m, float& z, float* o, int n, float mj, float zj, const float* oj) {
  if (zj == 0.f) return;
  const float mn = fmaxf(m, mj), a = expf(m - mn), b = expf(mj - mn);
  z = __fadd_rn(__fmul_rn(z, a), __fmul_rn(zj, b));
  for (int i = 0; i < n; i++) o[i] = __fadd_rn(__fmul_rn(o[i], a), __fmul_rn(oj[i], b));
  m = mn;
}
// sink, normalise, bf16, inverse RoPE on the last 64 dims (pair d, d + 1 at query position p)
__device__ __forceinline__ void attn_finish(float m, float z, float oa, float ob, float sk, int d, int p,
                                            const float* __restrict__ table, bf16* dst) {
  const float mn = fmaxf(m, sk), a = expf(m - mn);
  const float zz = __fadd_rn(__fmul_rn(z, a), expf(sk - mn));
  float x = bfr(__fdiv_rn(__fmul_rn(oa, a), zz)), y = bfr(__fdiv_rn(__fmul_rn(ob, a), zz));
  if (d >= HD - 64) {
    const int pr = (d - (HD - 64)) / 2;
    const float c = table[(size_t)p * 64 + pr], sn = -table[(size_t)p * 64 + 32 + pr];
    float ox, oy;
    rot(x, y, c, sn, ox, oy);
    x = ox, y = oy;
  }
  *reinterpret_cast<__nv_bfloat162*>(dst) = __floats2bfloat162_rn(x, y);
}
template <bool PART>  // PART: write this split's partial (gz CTAs); else walk every split and finish here
__global__ void __launch_bounds__(256) k_attn_inv(const bf16* __restrict__ q, const bf16* __restrict__ kvw,
                                                  const bf16* __restrict__ ring_l, const bf16* __restrict__ pool,
                                                  int rpp, const int* __restrict__ topk, const float* __restrict__ sink,
                                                  DsRows r, const float* __restrict__ table, int Hl,
                                                  bf16* __restrict__ o, float* __restrict__ part, int tps) {
  extern __shared__ __align__(16) uint8_t smem[];
  bf16* qs = reinterpret_cast<bf16*>(smem);
  bf16* ks = qs + AT_H * TC_LD;
  float* sc = reinterpret_cast<float*>(ks + TC_KT * TC_LD);
  const bf16** kp = reinterpret_cast<const bf16**>(sc + AT_H * AT_MAXK);
  float* red = reinterpret_cast<float*>(kp + AT_MAXK);
  __shared__ int nk_s;
  __shared__ float msp[AT_H], zsp[AT_H], mrun[AT_H], zrun[AT_H], fa[AT_H], fb[AT_H];
  const int row = blockIdx.x, h0 = blockIdx.y * AT_H, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int g = lane >> 2, t = lane & 3;
  const int s = r.rseq[row], slot = r.sslot[s], ctx0 = r.sctx0[s], row0 = r.srow0[s];
  const int p = r.rpos[row], lo = max(0, p - WIN + 1), nwin = p - lo + 1;
  for (int i = tid; i < nwin; i += 256) {
    const int pp = lo + i;
    kp[i] = pp >= ctx0 ? kvw + (size_t)(row0 + pp - ctx0) * HD : ring_l + ((size_t)slot * RING + pp % RING) * HD;
  }
  if (tid == 0) nk_s = nwin;
  if (tid < AT_H) mrun[tid] = -INFINITY, zrun[tid] = 0.f;
  __syncthreads();
  if (pool && topk) {
    const int* tk = topk + (size_t)row * ITOPK;
    for (int i = tid; i < ITOPK; i += 256) {
      const int tt = tk[i];
      if (tt >= 0) {
        kp[nwin + i] = pool_row(pool, r, s, tt, rpp);
        if (i == ITOPK - 1 || tk[i + 1] < 0) nk_s = nwin + i + 1;
      }
    }
  }
  for (int i = tid; i < AT_H * HD / 8; i += 256) {
    const int hh = i / (HD / 8), c = i % (HD / 8);
    *reinterpret_cast<uint4*>(qs + hh * TC_LD + c * 8) =
        reinterpret_cast<const uint4*>(q + ((size_t)row * Hl + h0 + hh) * HD)[c];
  }
  __syncthreads();
  const int nkr = nk_s, nsplit = (nkr + tps * TC_KT - 1) / (tps * TC_KT);
  const float scale = 0.04419417382415922f;  // 512^-0.5
  float orun[8][4];  // the folded O of this lane's elements (heads g, g + 8; dims of its 8 n-tiles)
#pragma unroll
  for (int j = 0; j < 8; j++) orun[j][0] = orun[j][1] = orun[j][2] = orun[j][3] = 0.f;
  const int nt = warp & 3, kh = warp >> 2;
  for (int sp = PART ? blockIdx.z : 0; sp < (PART ? (int)blockIdx.z + 1 : nsplit); sp++) {
    const int kb0 = min(nkr, sp * tps * TC_KT), kb1 = min(nkr, kb0 + tps * TC_KT);
    const int nk = kb1 - kb0, nkp = (nk + TC_KT - 1) / TC_KT * TC_KT;
    auto stage = [&](int k0, int kt) {
      for (int i = tid; i < TC_KT * HD / 8; i += 256) {
        const int kk = i / (HD / 8), c = i % (HD / 8);
        uint4 v = make_uint4(0, 0, 0, 0);
        if (kk < kt) v = kv_load(kp[kb0 + k0 + kk], c);
        *reinterpret_cast<uint4*>(ks + kk * TC_LD + c * 8) = v;
      }
    };
    for (int k0 = 0; k0 < nk; k0 += TC_KT) {  // scores (as k_attn_tc)
      const int kt = min(TC_KT, nk - k0);
      stage(k0, kt);
      __syncthreads();
      float acc[4] = {0.f, 0.f, 0.f, 0.f};
      const bf16* kb = ks + (nt * 8 + g) * TC_LD;
#pragma unroll 4
      for (int ks16 = kh * (HD / 32); ks16 < (kh + 1) * (HD / 32); ks16++) {
        const int d0 = ks16 * 16 + 2 * t;
        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(qs + g * TC_LD + d0);
        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(qs + (g + 8) * TC_LD + d0);
        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(qs + g * TC_LD + d0 + 8);
        const uint32_t a3 = *reinterpret_cast<const uint32_t*>(qs + (g + 8) * TC_LD + d0 + 8);
        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(kb + d0);
        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(kb + d0 + 8);
        mma_bf16(acc, a0, a1, a2, a3, b0, b1);
      }
      if (kh == 1) {
        float* rp = red + nt * 128 + lane * 4;
        rp[0] = acc[0], rp[1] = acc[1], rp[2] = acc[2], rp[3] = acc[3];
      }
      __syncthreads();
      if (kh == 0) {
        const float* rp = red + nt * 128 + lane * 4;
        const int kc = nt * 8 + 2 * t;
        if (kc < kt) sc[g * AT_MAXK + k0 + kc] = (acc[0] + rp[0]) * scale, sc[(g + 8) * AT_MAXK + k0 + kc] = (acc[2] + rp[2]) * scale;
        if (kc + 1 < kt)
          sc[g * AT_MAXK + k0 + kc + 1] = (acc[1] + rp[1]) * scale, sc[(g + 8) * AT_MAXK + k0 + kc + 1] = (acc[3] + rp[3]) * scale;
      }
      __syncthreads();
    }
    for (int hh = warp * 2; hh < warp * 2 + 2; hh++) {  // this split's max, sum and P = exp(s - m) (unnormalized)
      float* sr = sc + hh * AT_MAXK;
      float m = -INFINITY;
      for (int i = lane; i < nk; i += 32) m = fmaxf(m, sr[i]);
      m = warp_max(m);
      float z = 0.f;
      for (int i = lane; i < nk; i += 32) z += expf(sr[i] - m);
      z = warp_sum(z);
      for (int i = lane; i < nk; i += 32) sr[i] = expf(sr[i] - m);
      for (int i = nk + lane; i < nkp; i += 32) sr[i] = 0.f;
      if (lane == 0) msp[hh] = nk ? m : -INFINITY, zsp[hh] = nk ? z : 0.f;
    }
    __syncthreads();
    float acc[8][4];
#pragma unroll
    for (int j = 0; j < 8; j++) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;
    for (int k0 = 0; k0 < nk; k0 += TC_KT) {  // O_j = P V (as k_attn_tc)
      stage(k0, min(TC_KT, nk - k0));
      __syncthreads();
#pragma unroll
      for (int kb = 0; kb < TC_KT; kb += 16) {
        const float* p0 = sc + g * AT_MAXK + k0 + kb + 2 * t;
        const float* p1 = sc + (g + 8) * AT_MAXK + k0 + kb + 2 * t;
        uint32_t ah[4], al[4];
        split2(p0[0], p0[1], ah[0], al[0]);
        split2(p1[0], p1[1], ah[1], al[1]);
        split2(p0[8], p0[9], ah[2], al[2]);
        split2(p1[8], p1[9], ah[3], al[3]);
        const bf16* v0 = ks + (kb + 2 * t) * TC_LD;
#pragma unroll
        for (int j = 0; j < 8; j++) {
          const int n = warp * 64 + j * 8 + g;
          const uint32_t b0 = pack_bf(v0[n], v0[TC_LD + n]);
          const uint32_t b1 = pack_bf(v0[8 * TC_LD + n], v0[9 * TC_LD + n]);
          mma_bf16(acc[j], ah[0], ah[1], ah[2], ah[3], b0, b1);
          mma_bf16(acc[j], al[0], al[1], al[2], al[3], b0, b1);
        }
      }
      __syncthreads();
    }
    if (PART) {  // [row][head][split][m, z] then [row][head][split][512]
      float* pm = part + (((size_t)row * Hl + h0) * gridDim.z + blockIdx.z) * 2;
      if (tid < AT_H) pm[(size_t)tid * gridDim.z * 2] = msp[tid], pm[(size_t)tid * gridDim.z * 2 + 1] = zsp[tid];
      float* po = part + (size_t)gridDim.x * Hl * gridDim.z * 2;
#pragma unroll
      for (int j = 0; j < 8; j++) {
        const int d = warp * 64 + j * 8 + 2 * t;
#pragma unroll
        for (int half = 0; half < 2; half++) {
          const int hh = g + 8 * half;
          float* dst = po + ((((size_t)row * Hl + h0 + hh) * gridDim.z + blockIdx.z) * HD + d);
          dst[0] = acc[j][2 * half], dst[1] = acc[j][2 * half + 1];
        }
      }
      return;
    }
    // fold this split into the running state: the scale factors per head once, then every element
    if (tid < AT_H) {
      float m = mrun[tid], z = zrun[tid];
      const float mj = msp[tid], zj = zsp[tid];
      if (zj == 0.f) {
        fa[tid] = 1.f, fb[tid] = 0.f;
      } else {
        const float mn = fmaxf(m, mj);
        fa[tid] = expf(m - mn), fb[tid] = expf(mj - mn);
        zrun[tid] = __fadd_rn(__fmul_rn(z, fa[tid]), __fmul_rn(zj, fb[tid]));
        mrun[tid] = mn;
      }
    }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < 8; j++)
#pragma unroll
      for (int half = 0; half < 2; half++) {
        const int hh = g + 8 * half;
        if (fb[hh] == 0.f) continue;  // the split had no keys: attn_fold returns unchanged
#pragma unroll
        for (int e = 0; e < 2; e++)
          orun[j][2 * half + e] = __fadd_rn(__fmul_rn(orun[j][2 * half + e], fa[hh]), __fmul_rn(acc[j][2 * half + e], fb[hh]));
      }
    __syncthreads();
  }
  // finish: sink, normalise, bf16, inverse RoPE (as k_attn_inv_comb)
#pragma unroll
  for (int j = 0; j < 8; j++) {
    const int d = warp * 64 + j * 8 + 2 * t;
#pragma unroll
    for (int half = 0; half < 2; half++) {
      const int hh = g + 8 * half;
      attn_finish(mrun[hh], zrun[hh], orun[j][2 * half], orun[j][2 * half + 1], sink[h0 + hh], d, p, table,
                  o + ((size_t)row * Hl + h0 + hh) * HD + d);
    }
  }
}
// fold k_attn_inv<true>'s splits in order and finish: one CTA per (row, head), a thread per pair of dims
__global__ void __launch_bounds__(256) k_attn_inv_comb(const float* __restrict__ part, const float* __restrict__ sink,
                                                       DsRows r, const float* __restrict__ table, int Hl, int ns, int M,
                                                       bf16* __restrict__ o) {
  const int row = blockIdx.x, h = blockIdx.y, d = 2 * threadIdx.x;
  const float* pm = part + ((size_t)row * Hl + h) * ns * 2;
  const float* po = part + (size_t)M * Hl * ns * 2 + ((size_t)row * Hl + h) * ns * HD;
  float m = -INFINITY, z = 0.f, ov[2] = {0.f, 0.f};
  for (int j = 0; j < ns; j++) attn_fold(m, z, ov, 2, pm[2 * j], pm[2 * j + 1], po + (size_t)j * HD + d);
  attn_finish(m, z, ov[0], ov[1], sink[h], d, r.rpos[row], table, o + ((size_t)row * Hl + h) * HD + d);
}

// merge k_attn_tc<true>'s key ranges with the sink: one CTA per (row, head), a thread per pair of dims
__global__ void __launch_bounds__(256) k_attn_comb(const float* __restrict__ part, const float* __restrict__ sink,
                                                   DsRows r, const float* __restrict__ table, int Hl, int ns, int M,
                                                   bf16* __restrict__ o) {
  const int row = blockIdx.x, h = blockIdx.y, d = 2 * threadIdx.x;
  const float* pm = part + ((size_t)row * Hl + h) * ns * 2;
  const float* po = part + (size_t)M * Hl * ns * 2 + ((size_t)row * Hl + h) * ns * HD;
  const float sk = sink[h];
  float m = sk;
  for (int j = 0; j < ns; j++) m = fmaxf(m, pm[2 * j]);
  float z = expf(sk - m), a = 0.f, b = 0.f;
  for (int j = 0; j < ns; j++) {
    if (pm[2 * j + 1] == 0.f) continue;
    const float w = expf(pm[2 * j] - m);
    z += pm[2 * j + 1] * w;
    a += po[(size_t)j * HD + d] * w, b += po[(size_t)j * HD + d + 1] * w;
  }
  a = bfr(a / z), b = bfr(b / z);
  if (d >= HD - 64) {
    const int p = r.rpos[row], pr = (d - (HD - 64)) / 2;
    const float c = table[(size_t)p * 64 + pr], sn = -table[(size_t)p * 64 + 32 + pr];
    float oa, ob;
    rot(a, b, c, sn, oa, ob);
    a = oa, b = ob;
  }
  *reinterpret_cast<__nv_bfloat162*>(o + ((size_t)row * Hl + h) * HD + d) = __floats2bfloat162_rn(a, b);
}

// L2 prefetch (DS_L2PF): bulk prefetch of [p, p + bytes) into L2, 64 KB per instruction, from a side stream
__global__ void k_l2_prefetch(const uint8_t* p, size_t bytes) {
  constexpr size_t CH = 64 << 10;
  for (size_t o = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) * CH; o < bytes; o += (size_t)gridDim.x * blockDim.x * CH) {
    const unsigned n = (unsigned)min(CH, bytes - o) & ~15u;
    if (n) asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;\n" ::"l"(p + o), "r"(n) : "memory");
  }
}

__global__ void k_ring_store(const bf16* kvw, bf16* ring_l, DsRows r, int M) {
  const long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= (long)M * (HD / 8)) return;
  const int row = (int)(i / (HD / 8)), c = (int)(i % (HD / 8));
  const int s = r.rseq[row], p = r.rpos[row];
  if (p < r.send[s] - WIN) return;
  reinterpret_cast<uint4*>(ring_l + ((size_t)r.sslot[s] * RING + p % RING) * HD)[c] =
      reinterpret_cast<const uint4*>(kvw + (size_t)row * HD)[c];
}

// ---------------------------------------------------------------- MoE
// VL (ds-vision): image rows (vlf[row]) select with bias_vl; k_route<false> is the text kernel, unchanged.
template <bool VL>
__global__ void k_route(const float* rlog, const float* bias_t, int* sel, float* wts, int M, const float* bias_vl = nullptr,
                        const int* vlf = nullptr) {
  const int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
  if (row >= M) return;
  const float* bias = VL && vlf[row] ? bias_vl : bias_t;
  constexpr int PL = NE / 32;  // 12
  float sv[PL], key[PL];
#pragma unroll
  for (int j = 0; j < PL; j++) {
    const float x = rlog[(size_t)row * NE + lane + 32 * j];
    const float sp = x > 20.f ? x : log1pf(expf(x));
    sv[j] = sqrtf(sp);
    key[j] = sv[j] + bias[lane + 32 * j];
  }
  int ids[TOPK];
  float ws[TOPK];
  for (int k = 0; k < TOPK; k++) {
    float best = -INFINITY;
    int bi = 1 << 30;
#pragma unroll
    for (int j = 0; j < PL; j++)
      if (key[j] > best || (key[j] == best && lane + 32 * j < bi)) best = key[j], bi = lane + 32 * j;
#pragma unroll
    for (int m = 16; m; m >>= 1) {
      const float ob = __shfl_xor_sync(0xffffffffu, best, m);
      const int oi = __shfl_xor_sync(0xffffffffu, bi, m);
      if (ob > best || (ob == best && oi < bi)) best = ob, bi = oi;
    }
    ids[k] = bi;
    float mine = 0.f;  // the selected expert's unbiased score, from the lane that holds it
#pragma unroll
    for (int j = 0; j < PL; j++)
      if (lane + 32 * j == bi) {
        mine = sv[j];
        key[j] = -INFINITY;
      }
    ws[k] = __shfl_sync(0xffffffffu, mine, bi & 31);
  }
  if (lane == 0) {
    // ascending expert order (index_add order of the reference)
    for (int a = 0; a < TOPK; a++)
      for (int b = a + 1; b < TOPK; b++)
        if (ids[b] < ids[a]) {
          const int ti = ids[a];
          ids[a] = ids[b], ids[b] = ti;
          const float tw = ws[a];
          ws[a] = ws[b], ws[b] = tw;
        }
    float sum = 0.f;
    for (int k = 0; k < TOPK; k++) sum += ws[k];
    for (int k = 0; k < TOPK; k++) {
      sel[row * TOPK + k] = ids[k];
      wts[row * TOPK + k] = ws[k] / (sum + 1e-20f) * ROUTE_SCALE;
    }
  }
}
__global__ void k_moe_count(const int* sel, int P, int* cnt) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < P) atomicAdd(&cnt[sel[i]], 1);
}
__global__ void k_moe_scan(int* cnt, int* offs, X3Job* jobs, int* njobs) {
  // one block of NE threads: exclusive scan, job list, then cnt reused as the placement cursor
  __shared__ int c[NE], o[NE];
  const int e = threadIdx.x;
  c[e] = cnt[e];
  __syncthreads();
  if (e == 0) {
    int acc = 0, nj = 0;
    for (int i = 0; i < NE; i++) {
      o[i] = acc;
      acc += c[i];
      if (c[i]) jobs[nj++] = X3Job{i, o[i], c[i]};
    }
    *njobs = nj;
  }
  __syncthreads();
  offs[e] = o[e];
  cnt[e] = 0;
}
__global__ void k_moe_place(const int* sel, const float* wts, int P, int* cur, const int* offs, int* pair_row,
                            int* pair_e, float* pair_w, int* pos_of) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= P) return;
  const int e = sel[i];
  const int idx = offs[e] + atomicAdd(&cur[e], 1);
  pair_row[idx] = i / TOPK;
  pair_e[idx] = e;
  pair_w[idx] = wts[i];
  pos_of[i] = idx;
}
// DS_MOE_FUSE13: jobs [0, nj) as they are (w1), [nj, 2 nj) the same rows offset by P with experts + e_hi (w3)
__global__ void k_moe_dup_jobs(const X3Job* jobs, const int* njobs, X3Job* out, int* nout, int e_hi, int P) {
  const int nj = *njobs;
  for (int j = threadIdx.x; j < nj; j += blockDim.x) {
    const X3Job a = jobs[j];
    out[j] = a;
    out[nj + j] = X3Job{a.e + e_hi, a.row0 + P, a.rows};
  }
  if (threadIdx.x == 0) *nout = 2 * nj;
}

__global__ void k_swiglu(const bf16* g, const bf16* u, const float* w, bf16* act, int rows, int n) {
  const long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= (long)rows * n) return;
  const float gv = fminf(bf(g[i]), SWIGLU), uv = fminf(fmaxf(bf(u[i]), -SWIGLU), SWIGLU);
  const float a = gv / (1.f + expf(-gv)) * uv;
  act[i] = __float2bfloat16_rn(w ? a * w[i / n] : a);
}
__global__ void k_moe_combine(const float* y, const int* pos_of, float* out, int M, int round_terms) {
  const long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= (long)M * D) return;
  const int row = (int)(i / D), d = (int)(i % D);
  float acc = 0.f;
#pragma unroll
  for (int k = 0; k < TOPK; k++) {
    const float v = y[(size_t)pos_of[row * TOPK + k] * D + d];
    acc += round_terms ? bfr(v) : v;
  }
  out[i] = acc + out[i];
}
__global__ void k_round(float* y, size_t n) {
  const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) y[i] = bfr(y[i]);
}

// ---------------------------------------------------------------- Engram
__global__ void k_eng_deq(const uint8_t* rows, bf16* emb, int M) {
  const long i = (long)blockIdx.x * blockDim.x + threadIdx.x;  // one element
  if (i >= (long)M * ENG_K) return;
  const int row = (int)(i / ENG_K), c = (int)((i % ENG_K) / ENG_DIM), e = (int)(i % ENG_DIM);
  const uint8_t* rp = rows + ((size_t)row * ENG_COLS + c) * (ENG_DIM + 8);
  __nv_fp8_e4m3 q;
  q.__x = rp[e];
  const float sc = exp2f((float)rp[ENG_DIM + e / 32] - 127.f);
  emb[i] = __float2bfloat16_rn((float)q * sc);
}
__global__ void __launch_bounds__(256) k_eng_gate(bf16* hs, const bf16* kv, const float* qk) {
  __shared__ float red[32];
  __shared__ float gate[HC];
  const int row = blockIdx.x;
  bf16* h = hs + (size_t)row * HC * D;
  const bf16* kr = kv + (size_t)row * (HC + 1) * D;
  for (int s = 0; s < HC; s++) {
    float dot = 0.f, sh = 0.f, sk = 0.f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
      const float hv = bf(h[s * D + d]), kk = bf(kr[s * D + d]);
      dot += hv * qk[s * D + d] * kk;
      sh += hv * hv;
      sk += kk * kk;
    }
    dot = block_sum(dot, red);
    sh = block_sum(sh, red);
    sk = block_sum(sk, red);
    if (threadIdx.x == 0) {
      const float rstd = rsqrtf(sh / D + EPS) * rsqrtf(sk / D + EPS);
      const float dt = dot * rstd * 0.013975424859373685f;  // 5120^-0.5
      const float mag = sqrtf(fmaxf(fabsf(dt), 1e-6f));
      gate[s] = 1.f / (1.f + expf(-(dt >= 0.f ? mag : -mag)));
    }
  }
  __syncthreads();
  for (int d = threadIdx.x; d < D; d += blockDim.x) {
    const float v = bf(kr[HC * D + d]);
#pragma unroll
    for (int s = 0; s < HC; s++) h[s * D + d] = __float2bfloat16_rn(bf(h[s * D + d]) + gate[s] * v);
  }
}

__global__ void k_argmax(const float* lg, int V, int* out) {
  __shared__ float bv[32];
  __shared__ int bi[32];
  const float* r = lg + (size_t)blockIdx.x * V;
  float best = -INFINITY;
  int idx = 0;
  for (int i = threadIdx.x; i < V; i += blockDim.x)
    if (r[i] > best) best = r[i], idx = i;
  for (int m = 16; m; m >>= 1) {
    const float ob = __shfl_xor_sync(0xffffffffu, best, m);
    const int oi = __shfl_xor_sync(0xffffffffu, idx, m);
    if (ob > best || (ob == best && oi < idx)) best = ob, idx = oi;
  }
  if ((threadIdx.x & 31) == 0) bv[threadIdx.x >> 5] = best, bi[threadIdx.x >> 5] = idx;
  __syncthreads();
  if (threadIdx.x == 0) {
    for (int w = 1; w < (int)(blockDim.x >> 5); w++)
      if (bv[w] > best || (bv[w] == best && bi[w] < idx)) best = bv[w], idx = bi[w];
    if (bv[0] > best || (bv[0] == best && bi[0] < idx)) best = bv[0], idx = bi[0];
    out[blockIdx.x] = idx;
  }
}
__global__ void k_gather_rows(const bf16* x, int ld, const int* rows, bf16* y) {
  const int i = blockIdx.x;
  const uint4* s = reinterpret_cast<const uint4*>(x + (size_t)rows[i] * ld);
  uint4* d = reinterpret_cast<uint4*>(y + (size_t)i * D);
  for (int c = threadIdx.x; c < D / 8; c += blockDim.x) d[c] = s[c];
}

inline unsigned nb(long n, int t) { return (unsigned)((n + t - 1) / t); }

}  // namespace

void ds_embed(const int* tok, const bf16* embed, bf16* hs, int M, cudaStream_t st) {
  if (M) k_embed<<<M, 128, 0, st>>>(tok, embed, hs);
}
void ds_hc(const bf16* hs, int M, const float* fn, const float* scale, const float* base, const float* pre_in,
           const bf16* norm_w, bf16* x, float* mix_out, cudaStream_t st, float* mtmp) {
  static const int split_max = env_int("DS_HC_SPLIT", 64);  // default 64 (bit-identical, 30 Nov); 0 = one CTA a row; rows up to which the mixes run on 3 CTAs a row
  if (M && fn && mtmp && M <= split_max) {
    static_assert(NMIX == 3 * (HC_T / 32), "DS_HC_SPLIT: 3 CTAs of 8 warps = the 24 mixes");
    // CTAs a row (3 | 4 | 6 | 8 | 12 | 24; any is bit-identical): DS_HC_CTAS up to DS_HC_CTAS_ROWS rows (default 24 up to
    // 4 rows: B=1 49.4 -> 47.0 ms), 3 above (B=8: 24 was 1.2 ms slower)
    static const int ctas_lo = env_int("DS_HC_CTAS", 24), ctas_rows = env_int("DS_HC_CTAS_ROWS", 4);
    const int ctas = M <= ctas_rows ? ctas_lo : 3;
    if (NMIX % ctas || NMIX / ctas > HC_T / 32) DIE("DS_HC_CTAS %d: needs a divisor of 24 that is >= 3", ctas);
    k_hc<1><<<dim3(M, ctas), HC_T, 0, st>>>(hs, fn, scale, base, pre_in, norm_w, x, mix_out, mtmp);
    k_hc<2><<<M, HC_T, 0, st>>>(hs, fn, scale, base, pre_in, norm_w, x, mix_out, mtmp);
  } else if (M) {
    k_hc<0><<<M, HC_T, 0, st>>>(hs, fn, scale, base, pre_in, norm_w, x, mix_out, nullptr);
  }
  CK(cudaGetLastError());
}
// DS_HC_SIDE: the mixes of this sublayer (dots + Sinkhorn -> mix_out) on st_side, after `ready` (hs final on st);
// the collapse + norm (-> x, from pre_in) on st. Record `done` on st_side; st must wait for it before mix_out is read
// (ds_expand). Same kernels' arithmetic as ds_hc: bit-identical.
void ds_hc_side(const bf16* hs, int M, const float* fn, const float* scale, const float* base, const float* pre_in,
                const bf16* norm_w, bf16* x, float* mix_out, cudaStream_t st, float* mtmp, cudaStream_t st_side,
                cudaEvent_t ready, cudaEvent_t done) {
  if (!M) return;
  CK(cudaEventRecord(ready, st));
  CK(cudaStreamWaitEvent(st_side, ready, 0));
  static const int ctas_lo = env_int("DS_HC_CTAS", 24), ctas_rows = env_int("DS_HC_CTAS_ROWS", 4);
  const int ctas = M <= ctas_rows ? ctas_lo : 3;
  k_hc<1><<<dim3(M, ctas), HC_T, 0, st_side>>>(hs, fn, scale, base, pre_in, norm_w, x, mix_out, mtmp);
  k_hc<3><<<M, HC_T, 0, st_side>>>(hs, fn, scale, base, pre_in, norm_w, x, mix_out, mtmp);
  CK(cudaEventRecord(done, st_side));
  k_hc<4><<<M, HC_T, 0, st>>>(hs, fn, scale, base, pre_in, norm_w, x, mix_out, mtmp);
  CK(cudaGetLastError());
}
void ds_expand(bf16* hs, const float* y, const float* mix, int M, cudaStream_t st) {
  if (M) k_expand<<<nb((long)M * D, 256), 256, 0, st>>>(hs, y, mix, M);
}
void ds_rmsnorm(const bf16* x, int ldx, bf16* y, int ldy, const bf16* w, int M, int n, cudaStream_t st) {
  if (M) k_rmsnorm<<<M, n >= 1024 ? 256 : 128, 0, st>>>(x, ldx, y, ldy, w, n);
}
void ds_rope(bf16* x, int rows, int heads, int dim, const int* pos, const int* rowmap, int ratio, const float* table,
             bool inverse, cudaStream_t st) {
  if (rows) k_rope<<<nb((long)rows * heads * 32, 256), 256, 0, st>>>(x, rows, heads, dim, pos, rowmap, ratio, table, inverse);
}
void ds_rope_store(const bf16* src, int rows, int dim, const int* rowmap, const DsRows& r, int ratio,
                   const float* table, bool rope, bf16* dst, int rpp, cudaStream_t st) {
  if (rows) k_rope_store<<<nb((long)rows * dim / 2, 256), 256, 0, st>>>(src, rows, dim, rowmap, r, ratio, table, rope, dst, rpp);
}
// DS_KV8: one block of 256 threads a row (2 elements each): the values k_rope_store writes (RoPE on the last 64 dims,
// rounded to bf16), then the row's amax, scale = amax / 448 (1 for an all-zero row), codes = E4M3(v / scale), saturating.
__global__ void __launch_bounds__(256) k_rope_store8(const bf16* src, const int* rowmap, DsRows r, int ratio,
                                                     const float* table, uint8_t* dst, int rpp) {
  __shared__ float red[8];
  const int n = blockIdx.x, k = threadIdx.x;
  const int row = rowmap ? rowmap[n] : n;
  const int p = r.rpos[row], j = p / ratio;
  const bf16* e = src + (size_t)n * HD + 2 * k;
  float a = bf(e[0]), b = bf(e[1]);
  const int pr = k - (HD - 64) / 2;
  if (pr >= 0) {
    const int pp = j * ratio;
    float oa, ob;
    rot(a, b, table[(size_t)pp * 64 + pr], table[(size_t)pp * 64 + 32 + pr], oa, ob);
    a = oa, b = ob;
  }
  a = bf(__float2bfloat16_rn(a)), b = bf(__float2bfloat16_rn(b));
  float m = warp_max(fmaxf(fabsf(a), fabsf(b)));
  if ((k & 31) == 0) red[k >> 5] = m;
  __syncthreads();
  m = red[0];
#pragma unroll
  for (int i = 1; i < 8; i++) m = fmaxf(m, red[i]);
  const float sc = m > 0.f ? m / 448.f : 1.f, inv = 1.f / sc;
  uint8_t* o = dst + ds_prow(r, r.rseq[row], j, rpp, DS_KV8_ROW);
  o[2 * k] = (uint8_t)__nv_cvt_float_to_fp8(a * inv, __NV_SATFINITE, __NV_E4M3);
  o[2 * k + 1] = (uint8_t)__nv_cvt_float_to_fp8(b * inv, __NV_SATFINITE, __NV_E4M3);
  if (k == 0) *reinterpret_cast<float*>(o + HD) = sc;
}
void ds_rope_store8(const bf16* src, int rows, const int* rowmap, const DsRows& r, int ratio, const float* table,
                    uint8_t* dst, int rpp, cudaStream_t st) {
  if (rows) k_rope_store8<<<rows, 256, 0, st>>>(src, rowmap, r, ratio, table, dst, rpp);
}
void ds_compress2(const float* kv, const float* sc, const int* rows, int n, const DsRows& r, int S, float* pend_kv,
                  float* pend_sc, const bf16* norm_w, bf16* lat, cudaStream_t st) {
  if (n) k_compress2<<<n, 256, 0, st>>>(kv, sc, rows, r, pend_kv, pend_sc, norm_w, lat);
  if (S) k_pend2<<<S, 256, 0, st>>>(kv, sc, r, pend_kv, pend_sc);
}
void ds_gemv_f16(const bf16* x, int ldx, const half* W, float* y, int M, int N, int K, cudaStream_t st) {
  // DS_GEMV_TILE (default 16): steps of at least this many rows take the tiled kernel (bit-identical); 0 = never
  static const int tile_min = [] { const char* e = getenv("DS_GEMV_TILE"); return e ? atoi(e) : 16; }();
  if (!M) return;
  if (tile_min > 0 && M >= tile_min && K % 256 == 0) {
    const long warps = (long)((M + 3) / 4) * ((N + 3) / 4);
    k_gemv_f16_t<4, 4><<<nb(warps * 32, 256), 256, 0, st>>>(x, ldx, W, y, M, N, K);
  } else {
    k_gemv_f16<<<nb((long)M * N * 32, 256), 256, 0, st>>>(x, ldx, W, y, M, N, K);
  }
}
void ds_iscore(const bf16* qi, const float* wraw, const bf16* ikey, int rpp, const DsRows& r, int ratio,
               const uint32_t* cand, int cld, float* sc, int ld, int row0, int M, int max_keys, cudaStream_t st) {
  if (M) k_iscore<<<dim3(M, cdiv(max_keys, 256)), 256, 0, st>>>(qi, wraw, ikey, rpp, r, ratio, cand, cld, sc, ld, row0);
  CK(cudaGetLastError());
}
void ds_topk(const float* sc, int ld, const DsRows& r, int ratio, int* topk, int row0, int M, cudaStream_t st) {
  if (M) k_topk<<<M, TOPK_T, 0, st>>>(sc, ld, r, ratio, topk, row0);
}
void ds_cand(const float* sc, int ld, const DsRows& r, int ratio, uint32_t* cand, int cld, int row0, int M,
             cudaStream_t st) {
  if (M) k_cand<<<M, TOPK_T, 0, st>>>(sc, ld, r, ratio, cand, cld, row0);
}
void ds_attn(const bf16* q, const bf16* kvw, const bf16* ring_l, const bf16* pool, int rpp, const int* topk,
             const float* sink, const DsRows& r, const float* table, int Hl, int, bf16* o, int M, cudaStream_t st,
             float* part, size_t part_elems) {
  static bool init = false;
  if (!init) {
    CK(cudaFuncSetAttribute(k_attn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)AT_SMEM));
    init = true;
  }
  static const bool tc = env_int("DS_ATTN_TC", 1) != 0;  // default since 28 Nov (gated exact class); 0 = k_attn
  static bool init_tc = false;
  if (tc && !init_tc) {
    CK(cudaFuncSetAttribute(k_attn_tc<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)TC_SMEM));
    CK(cudaFuncSetAttribute(k_attn_tc<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)TC_SMEM));
    init_tc = true;
  }
  // DS_ATTN_INV=1 (batch-invariant split): DS_ATTN_TPS tiles of 32 keys a split (default 3); steps of at most
  // DS_ATTN_INV_ROWS rows (default 16) run a CTA per split + k_attn_inv_comb, larger steps fold in one CTA a row
  // DS_FAST=1 (the fast preset; 1 Dec) turns on the bit-changing kernels that passed their gates: DS_ATTN_INV. Exact
  // (the default) keeps the model's own numerics; DS_ATTN_INV=0 / 1 overrides either way.
  static int inv, tps, inv_rows, ax, ax_rows, ax_tpc, seen = -1;  // re-read on a new ds_knob_epoch (bench variants)
  if (seen != ds_knob_epoch) {
    inv = env_int("DS_ATTN_INV", env_int("DS_FAST", 0)), tps = env_int("DS_ATTN_TPS", 3), inv_rows = env_int("DS_ATTN_INV_ROWS", 16);
    ax = env_int("DS_ATTN_X", 1), ax_rows = env_int("DS_ATTN_X_ROWS", 16), ax_tpc = std::max(1, env_int("DS_ATTN_X_TPC", 2));
    seen = ds_knob_epoch;
  }
  static bool init_inv = false;
  if (inv && !init_inv) {
    CK(cudaFuncSetAttribute(k_attn_inv<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)TC_SMEM));
    CK(cudaFuncSetAttribute(k_attn_inv<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)TC_SMEM));
    init_inv = true;
  }
  if (M && inv) {
    const int gz = (AT_MAXK + tps * TC_KT - 1) / (tps * TC_KT);  // the most splits any row can have
    if (M <= inv_rows && part && (size_t)M * Hl * gz * (HD + 2) <= part_elems) {
      k_attn_inv<true><<<dim3(M, Hl / AT_H, gz), 256, TC_SMEM, st>>>(q, kvw, ring_l, pool, rpp, topk, sink, r, table, Hl,
                                                                      o, part, tps);
      k_attn_inv_comb<<<dim3(M, Hl), HD / 2, 0, st>>>(part, sink, r, table, Hl, gz, M, o);
    } else {
      k_attn_inv<false><<<dim3(M, Hl / AT_H), 256, TC_SMEM, st>>>(q, kvw, ring_l, pool, rpp, topk, sink, r, table, Hl, o,
                                                                   nullptr, tps);
    }
    CK(cudaGetLastError());
    return;
  }
  // DS_ATTN_X (default 1 since 1 Dec; exact, bit-identical, 4k / 16k / ragged gated; 0 = k_attn_tc only): steps of at most DS_ATTN_X_ROWS rows (16) run k_attn_x_sc (chunks of
  // DS_ATTN_X_TPC 32-key tiles, default 2) + k_attn_x_pv (64-dim slices); larger steps keep k_attn_tc (same bits)
  static bool init_ax = false;
  if (ax && !init_ax) {
    CK(cudaFuncSetAttribute(k_attn_x_sc, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)AX_SC_SMEM));
    CK(cudaFuncSetAttribute(k_attn_x_pv, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)AX_PV_SMEM));
    init_ax = true;
  }
  if (M && tc && ax && M <= ax_rows && part && (size_t)M * Hl * AT_MAXK <= part_elems) {
    const int gz = (AT_MAXK + ax_tpc * TC_KT - 1) / (ax_tpc * TC_KT);
    k_attn_x_sc<<<dim3(M, Hl / AT_H, gz), 256, AX_SC_SMEM, st>>>(q, kvw, ring_l, pool, rpp, topk, r, Hl, ax_tpc, part);
    k_attn_x_pv<<<dim3(M, Hl / AT_H, HD / AX_D), 256, AX_PV_SMEM, st>>>(kvw, ring_l, pool, rpp, topk, sink, r, table, Hl,
                                                                         part, o);
    CK(cudaGetLastError());
    return;
  }
  // DS_ATTN_SPLIT=n: steps of at most DS_ATTN_SPLIT_ROWS rows (default 8) split each row's keys over n CTAs
  static const int ns = env_int("DS_ATTN_SPLIT", 0), ns_rows = env_int("DS_ATTN_SPLIT_ROWS", 8);
  if (M && tc && ns > 1 && M <= ns_rows && part && (size_t)M * Hl * ns * (HD + 2) <= part_elems) {
    k_attn_tc<true><<<dim3(M, Hl / AT_H, ns), 256, TC_SMEM, st>>>(q, kvw, ring_l, pool, rpp, topk, sink, r, table, Hl, o,
                                                                    part);
    k_attn_comb<<<dim3(M, Hl), HD / 2, 0, st>>>(part, sink, r, table, Hl, ns, M, o);
  } else if (M && tc)
    k_attn_tc<false><<<dim3(M, Hl / AT_H), 256, TC_SMEM, st>>>(q, kvw, ring_l, pool, rpp, topk, sink, r, table, Hl, o,
                                                                 nullptr);
  else if (M) k_attn<<<dim3(M, Hl / AT_H), 256, AT_SMEM, st>>>(q, kvw, ring_l, pool, rpp, topk, sink, r, table, Hl, o);
  CK(cudaGetLastError());
}
void ds_ring_store(const bf16* kvw, bf16* ring_l, const DsRows& r, int M, cudaStream_t st) {
  if (M) k_ring_store<<<nb((long)M * HD / 8, 256), 256, 0, st>>>(kvw, ring_l, r, M);
}
void ds_route(const float* rlog, const float* bias, int* sel, float* wts, int M, cudaStream_t st) {
  if (M) k_route<false><<<nb((long)M * 32, 256), 256, 0, st>>>(rlog, bias, sel, wts, M);
}
void ds_route_vl(const float* rlog, const float* bias, const float* bias_vl, const int* vlf, int* sel, float* wts, int M,
                 cudaStream_t st) {
  if (M) k_route<true><<<nb((long)M * 32, 256), 256, 0, st>>>(rlog, bias, sel, wts, M, bias_vl, vlf);
}
void ds_moe_group(const int* sel, const float* wts, int M, int* cnt, int* offs, int* pair_row, int* pair_e,
                  float* pair_w, int* pos_of, X3Job* jobs, int* njobs, cudaStream_t st) {
  const int P = M * TOPK;
  CK(cudaMemsetAsync(cnt, 0, NE * sizeof(int), st));
  k_moe_count<<<nb(P, 256), 256, 0, st>>>(sel, P, cnt);
  k_moe_scan<<<1, NE, 0, st>>>(cnt, offs, jobs, njobs);
  k_moe_place<<<nb(P, 256), 256, 0, st>>>(sel, wts, P, cnt, offs, pair_row, pair_e, pair_w, pos_of);
}
void ds_swiglu(const bf16* g, const bf16* u, const float* w, bf16* act, int rows, int n, cudaStream_t st) {
  if (rows) k_swiglu<<<nb((long)rows * n, 256), 256, 0, st>>>(g, u, w, act, rows, n);
}
void ds_moe_combine(const float* y, const int* pos_of, float* out, int M, bool round_terms, cudaStream_t st) {
  if (M) k_moe_combine<<<nb((long)M * D, 256), 256, 0, st>>>(y, pos_of, out, M, round_terms);
}
void ds_round_bf16(float* y, size_t n, cudaStream_t st) {
  if (n) k_round<<<nb((long)n, 256), 256, 0, st>>>(y, n);
}
void ds_eng_dequant(const uint8_t* rows, bf16* emb, int M, cudaStream_t st) {
  if (M) k_eng_deq<<<nb((long)M * ENG_K, 256), 256, 0, st>>>(rows, emb, M);
}
void ds_eng_gate(bf16* hs, const bf16* kv, const float* qk, int M, cudaStream_t st) {
  if (M) k_eng_gate<<<M, 256, 0, st>>>(hs, kv, qk);
}
void ds_argmax(const float* logits, int V, int n, int* out, cudaStream_t st) {
  if (n) k_argmax<<<n, 256, 0, st>>>(logits, V, out);
}
void ds_gather_rows(const bf16* x, int ld, const int* rows, int n, bf16* y, cudaStream_t st) {
  if (n) k_gather_rows<<<n, 128, 0, st>>>(x, ld, rows, y);
}
void ds_l2_prefetch(const void* p, size_t bytes, cudaStream_t st) {
  if (p && bytes >= 16) k_l2_prefetch<<<4, 32, 0, st>>>((const uint8_t*)p, bytes);
}
void ds_moe_dup_jobs(const X3Job* jobs, const int* njobs, X3Job* out, int* nout, int e_hi, int P, cudaStream_t st) {
  k_moe_dup_jobs<<<1, 256, 0, st>>>(jobs, njobs, out, nout, e_hi, P);
  CK(cudaGetLastError());
}

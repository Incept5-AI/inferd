// Muse Glimmer 1.5 on GB10: kernels, loading and the step (see gl_model.h; lane glimspark, results/glimspark-2026-12-20).
#include "gl_model.h"

#include <climits>
#include <cstring>
#include <fstream>
#include <memory>
#include <sstream>

#include <cuda_fp8.h>

#include "gemv.h"
#include "gl_fp4x.h"
#include "quant.cuh"
#include "json.h"
#include "safetensors.h"

using namespace gl;

namespace {
__device__ __forceinline__ float b2f(bf16 x) { return __bfloat162float(x); }
__device__ __forceinline__ bf16 f2b(float x) { return __float2bfloat16(x); }
__device__ __forceinline__ float e4m3_f(uint32_t b) {
  return __half2float(__half(__nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t)b, __NV_E4M3)));
}
__constant__ float c_e2m1[16] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f, -0.f, -.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f};

// block sum over blockDim.x threads (a multiple of 32, <= 1024), every thread gets the total
__device__ float bsum(float v, float* red) {
#pragma unroll
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(~0u, v, o);
  const int w = threadIdx.x >> 5, nw = blockDim.x >> 5;
  __syncthreads();
  if ((threadIdx.x & 31) == 0) red[w] = v;
  __syncthreads();
  float t = 0;
  for (int i = 0; i < nw; i++) t += red[i];  // in order: the same total in every thread
  return t;
}

__device__ __forceinline__ size_t kvrow(const glk::KvMap& m, int sq, int slot, int key) {
  if (m.bt) return (size_t)m.bt[(size_t)sq * m.mp + key / KPAGE] * KPAGE + key % KPAGE;
  if (key >= m.thr[sq]) return m.scr0 + (size_t)(m.srow0[sq] + key - m.thr[sq]);
  return (size_t)slot * m.cap + key % m.cap;
}

// embedding rows: NVFP4 lookup (e2m1 x e4m3 x alpha), then the scaleless RMS norm (embed_norm); image rows take their
// input embedding as given (the front end's projected features: mlx_vlm merges them after embed_norm). X f32 [T][D].
__global__ void __launch_bounds__(256) k_embed(const int* tok, const uint8_t* q, const uint8_t* s, float alpha, float* X,
                                               const bf16* img, const int* imgrow, int nimg) {
  __shared__ float red[32];
  const int t = blockIdx.x;
  for (int i = 0; i < nimg; i++)
    if (imgrow[i] == t) {
      for (int d = threadIdx.x; d < D; d += 256) X[(size_t)t * D + d] = b2f(img[(size_t)i * D + d]);
      return;
    }
  const size_t r = (size_t)tok[t];
  float v[26], ss = 0;  // D / 256 = 26
#pragma unroll
  for (int j = 0; j < 26; j++) {
    const int d = threadIdx.x + j * 256;
    const uint8_t b = q[r * (D / 2) + d / 2];
    v[j] = c_e2m1[d & 1 ? b >> 4 : b & 15] * e4m3_f(s[r * (D / 16) + d / 16]) * alpha;
    ss += v[j] * v[j];
  }
  const float inv = rsqrtf(bsum(ss, red) / D + EPS);
#pragma unroll
  for (int j = 0; j < 26; j++) X[(size_t)t * D + threadIdx.x + j * 256] = v[j] * inv;
}

// Y = bf16(rmsnorm(X) * (1 + w))   (X f32 [T][D])
__global__ void __launch_bounds__(256) k_cnorm(const float* X, const bf16* w, bf16* Y, float eps) {
  __shared__ float red[32];
  const int t = blockIdx.x;
  const float* x = X + (size_t)t * D;
  float v[26], ss = 0;
#pragma unroll
  for (int j = 0; j < 26; j++) { v[j] = x[threadIdx.x + j * 256]; ss += v[j] * v[j]; }
  const float inv = rsqrtf(bsum(ss, red) / D + eps);
#pragma unroll
  for (int j = 0; j < 26; j++) {
    const int d = threadIdx.x + j * 256;
    Y[(size_t)t * D + d] = f2b(v[j] * inv * (1.f + b2f(w[d])));
  }
}
// X += rmsnorm(U) (1 + w1) (eps1); then (w2) Y = bf16(rmsnorm(X) (1 + w2)) (eps2)   (U bf16 [T][D])
__global__ void __launch_bounds__(256) k_sandwich(float* X, const bf16* U, const bf16* w1, float eps1, const bf16* w2,
                                                  float eps2, bf16* Y) {
  __shared__ float red[32];
  const int t = blockIdx.x;
  float u[26], ss = 0;
#pragma unroll
  for (int j = 0; j < 26; j++) { u[j] = b2f(U[(size_t)t * D + threadIdx.x + j * 256]); ss += u[j] * u[j]; }
  const float inv = rsqrtf(bsum(ss, red) / D + eps1);
  float ss2 = 0;
#pragma unroll
  for (int j = 0; j < 26; j++) {
    const int d = threadIdx.x + j * 256;
    const float x = X[(size_t)t * D + d] + u[j] * inv * (1.f + b2f(w1[d]));
    X[(size_t)t * D + d] = x;
    u[j] = x;
    ss2 += x * x;
  }
  if (!w2) return;
  const float inv2 = rsqrtf(bsum(ss2, red) / D + eps2);
#pragma unroll
  for (int j = 0; j < 26; j++) {
    const int d = threadIdx.x + j * 256;
    Y[(size_t)t * D + d] = f2b(u[j] * inv2 * (1.f + b2f(w2[d])));
  }
}
// the final norm (plain weight) of the logit rows: Y[i] = bf16(rmsnorm(X[rows[i]]) * w)
__global__ void __launch_bounds__(256) k_fnorm(const float* X, const int* rows, const bf16* w, bf16* Y) {
  __shared__ float red[32];
  const int i = blockIdx.x;
  const float* x = X + (size_t)rows[i] * D;
  float v[26], ss = 0;
#pragma unroll
  for (int j = 0; j < 26; j++) { v[j] = x[threadIdx.x + j * 256]; ss += v[j] * v[j]; }
  const float inv = rsqrtf(bsum(ss, red) / D + EPS);
#pragma unroll
  for (int j = 0; j < 26; j++) {
    const int d = threadIdx.x + j * 256;
    Y[(size_t)i * D + d] = f2b(v[j] * inv * b2f(w[d]));
  }
}
// drafter taps: bf16 copies of the residual rows (P2)
__global__ void k_tap(const float* X, bf16* taps, int j) {
  const int t = blockIdx.x;
  for (int d = threadIdx.x; d < D; d += blockDim.x) taps[((size_t)t * NTAP + j) * D + d] = f2b(X[(size_t)t * D + d]);
}

// q / k / v of a row: grid (T, H + 2 HKV), 128 threads (one per dim). q: scaleless RMS norm x QK_SCALE, RoPE on sliding
// layers -> Q f32 [T][H][DH]; k: norm, RoPE -> cache (bf16); v -> cache (bf16).
__global__ void __launch_bounds__(128) k_qkv(const bf16* G, const int* rpos, const int* rseq, const int* sslot, float* Q,
                                             uint8_t* kc, uint8_t* vc, glk::KvMap km, int rope, const int* tidx = nullptr,
                                             uint8_t* tk = nullptr, uint8_t* tv = nullptr) {
  __shared__ float red[32], xs[DH];
  const int t = blockIdx.x, j = blockIdx.y, d = threadIdx.x;
  const int sq = rseq[t], pos = rpos[t];
  const bool isq = j < H, isk = j >= H && j < H + HKV;
  const int col = isq ? j * DH : isk ? QC + (j - H) * DH : QC + KVC + (j - H - HKV) * DH;
  float x = b2f(G[(size_t)t * NQKV + col + d]);
  if (isq || isk) {
    const float inv = rsqrtf(bsum(x * x, red) / DH + EPS);
    x = x * inv;
    if (isq) x *= QK_SCALE;
    if (rope) {
      xs[d] = x;
      __syncthreads();
      const int i = d & 63;
      const float f = 1.f / powf(THETA, (float)(2 * i) / (float)DH);
      float sn, cs;
      sincosf((float)pos * f, &sn, &cs);
      x = d < 64 ? xs[i] * cs - xs[i + 64] * sn : xs[i + 64] * cs + xs[i] * sn;
    }
  }
  if (isq) {
    Q[((size_t)t * H + j) * DH + d] = x;
    return;
  }
  const int kh = isk ? j - H : j - H - HKV;
  if (tidx && tidx[t] >= 0) {  // a tree row: the tree scratch, by step row (k_tree_commit moves the accepted ones)
    ((bf16*)(isk ? tk : tv))[((size_t)t * HKV + kh) * DH + d] = f2b(x);
    return;
  }
  const size_t at = (kvrow(km, sq, sslot[sq], pos) * HKV + kh) * DH + d;
  ((bf16*)(isk ? kc : vc))[at] = f2b(x);
}

// Attention of a tile of up to TR rows of one sequence against one KV head: grid (tiles, HKV), TR x 16 heads x 4 lanes.
// Each query vector (row, head) is held by 4 lanes (32 dims each); keys stream through shared memory 32 at a time;
// online softmax in fp32. The output is gated: ob = bf16(attn * sigmoid(gate)). tiles: [first row, rows] pairs.
constexpr int KT = 32, GQ = H / HKV;  // 16
template <int TR>
__global__ void __launch_bounds__(TR * GQ * 4) k_attn(const float* Q, const bf16* G, const uint8_t* kc, const uint8_t* vc,
                                                      glk::KvMap km, int window, const int* tiles, const int* rpos,
                                                      const int* rseq, const int* sslot, bf16* ob, float* part = nullptr,
                                                      int chunk = 0) {
  __shared__ __align__(16) bf16 Ks[KT][DH], Vs[KT][DH];
  const int tile = blockIdx.x, kh = blockIdx.y, r0 = tiles[2 * tile], nr = tiles[2 * tile + 1];
  const int tid = threadIdx.x, pr = tid >> 2, sub = tid & 3, ri = pr / GQ, h = kh * GQ + pr % GQ;
  const bool live = ri < nr;
  const int row = r0 + (live ? ri : 0), sq = rseq[r0], slot = sslot[sq];
  const int p = rpos[row], p0 = rpos[r0], pl = rpos[r0 + nr - 1];
  const int smin = (window && km.swa_min) ? km.swa_min[slot] : 0;
  int lo = window ? max(smin, p0 - (window - 1)) : 0, hi = pl;
  if (part) {  // split-K (decode rows of long contexts): this block's slice of the keys, blockIdx.z of gridDim.z
    lo += blockIdx.z * chunk;
    hi = min(hi, lo + chunk - 1);
  }
  const int mylo = window ? max(smin, p - (window - 1)) : 0;
  float q[32], acc[32];
  const float sc = rsqrtf((float)DH);
#pragma unroll
  for (int i = 0; i < 32; i++) { q[i] = Q[((size_t)row * H + h) * DH + sub * 32 + i] * sc; acc[i] = 0.f; }
  float m = -INFINITY, l = 0.f;
  const int nthr = TR * GQ * 4;
  for (int k0 = lo; k0 <= hi; k0 += KT) {
    __syncthreads();
    for (int c = tid; c < KT * (DH / 8) * 2; c += nthr) {  // 16-byte chunks of K then V rows
      const int which = c / (KT * DH / 8), cc = c % (KT * DH / 8), kk = cc / (DH / 8), ch = cc % (DH / 8);
      const int key = min(k0 + kk, hi);
      const uint4* src = (const uint4*)((which ? vc : kc) + ((kvrow(km, sq, slot, key) * HKV + kh) * DH + ch * 8) * 2);
      ((uint4*)(which ? &Vs[kk][0] : &Ks[kk][0]))[ch] = *src;
    }
    __syncthreads();
    const int nk = min(KT, hi - k0 + 1);
    for (int kk = 0; kk < nk; kk++) {
      const int key = k0 + kk;
      float s = 0.f;
#pragma unroll
      for (int i = 0; i < 32; i += 2) {
        const float2 kv = __bfloat1622float2(*(const __nv_bfloat162*)&Ks[kk][sub * 32 + i]);
        s = fmaf(q[i], kv.x, s);
        s = fmaf(q[i + 1], kv.y, s);
      }
      s += __shfl_xor_sync(~0u, s, 1);
      s += __shfl_xor_sync(~0u, s, 2);
      if (!live || key > p || key < mylo) continue;  // the 4 lanes of a query agree
      const float mn = fmaxf(m, s), c = __expf(m - mn), e = __expf(s - mn);
      l = l * c + e;
#pragma unroll
      for (int i = 0; i < 32; i += 2) {
        const float2 vv = __bfloat1622float2(*(const __nv_bfloat162*)&Vs[kk][sub * 32 + i]);
        acc[i] = fmaf(e, vv.x, acc[i] * c);
        acc[i + 1] = fmaf(e, vv.y, acc[i + 1] * c);
      }
      m = mn;
    }
  }
  if (!live) return;
  if (part) {  // [tile][head][split][DH + 2]: acc, then m, l
    float* pp = part + (((size_t)tile * H + h) * gridDim.z + blockIdx.z) * (DH + 2);
#pragma unroll
    for (int i = 0; i < 32; i++) pp[sub * 32 + i] = acc[i];
    if (sub == 0) { pp[DH] = m; pp[DH + 1] = l; }
    return;
  }
  const float il = 1.f / l;
  const bf16* g = G + (size_t)row * NQKV + QC + 2 * KVC + h * DH + sub * 32;
  bf16* o = ob + (size_t)row * QC + h * DH + sub * 32;
#pragma unroll
  for (int i = 0; i < 32; i++) {
    const float gt = b2f(g[i]);
    o[i] = f2b(acc[i] * il * (1.f / (1.f + __expf(-gt))));
  }
}

// split-K partials of the one-row tiles -> gated output: grid (tiles, H), DH threads
__global__ void __launch_bounds__(DH) k_attn_comb(const float* part, int nsplit, const int* tiles, const bf16* G, bf16* ob) {
  const int tile = blockIdx.x, h = blockIdx.y, d = threadIdx.x, row = tiles[2 * tile];
  const float* pp = part + ((size_t)tile * H + h) * nsplit * (DH + 2);
  float M = -INFINITY;
  for (int z = 0; z < nsplit; z++) M = fmaxf(M, pp[z * (DH + 2) + DH]);
  float L = 0.f, a = 0.f;
  for (int z = 0; z < nsplit; z++) {
    const float m = pp[z * (DH + 2) + DH];
    if (m == -INFINITY) continue;
    const float c = __expf(m - M);
    L += pp[z * (DH + 2) + DH + 1] * c;
    a += pp[z * (DH + 2) + d] * c;
  }
  const float gt = b2f(G[(size_t)row * NQKV + QC + 2 * KVC + h * DH + d]);
  ob[(size_t)row * QC + h * DH + d] = f2b(a / L * (1.f / (1.f + __expf(-gt))));
}

#include "gl_attn_tc.cuh"  // pf082s: k_attn_tc and its helpers (moved verbatim)

// ------------------------------------------------------------------ token-tree verify (lane glim081s, 21 Dec 2026)
// A verify tree's rows (root = the committed bonus token at position P, a node at depth d at P + d) write their K / V to
// the tree scratch (tk / tv: [max_rows][KVC] per layer, indexed by step row) instead of the cache, so siblings at the same
// position never collide; after the verdict, commit() copies the accepted path into the cache (k_tree_commit).
// Attention (k_attn_tree): one warp per node (its 16 q heads as the 16 MMA rows), TOK nodes a block, as k_attn_tc; the
// context keys [lo, P - 1] come from the cache, split across gridDim.z (FA2 partials, base-2 m), and the last split also
// takes the tree keys (the sequence's tree rows, <= 64, one TC_KT tile) under the node's ancestor mask. Partials go to
// tpart[tree row index][head][split][DH + 2] and k_attn_comb_t combines them with the gate. tiles: [first row, rows,
// root row] triples. Same arithmetic class as k_attn_tc (bf16 Q K^T and P V on the tensor cores, fp32 accumulation).
template <int TOK>
__global__ void __launch_bounds__(TOK * 32) k_attn_tree(const float* Q, const uint8_t* kc, const uint8_t* vc,
                                                   const uint8_t* tk, const uint8_t* tv, glk::KvMap km, int window,
                                                   const int* tiles, const int* rpos, const int* rseq, const int* sslot,
                                                   const int* srow0, const unsigned long long* anc, const int* tidx,
                                                   float* tpart, int chunk) {
  extern __shared__ __align__(16) unsigned char tsm[];
  bf16* Qs = (bf16*)tsm;
  const int tile = blockIdx.x, kh = blockIdx.y, z = blockIdx.z, nz = gridDim.z;
  const int r0 = tiles[3 * tile], nr = tiles[3 * tile + 1], root = tiles[3 * tile + 2];
  const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, g = lane >> 2, t4 = lane & 3;
  const int sq = rseq[r0], slot = sslot[sq];
  const int ntree = srow0[sq + 1] - root;  // the sequence's tree rows
  const bool live = w < nr;
  const int row = r0 + (live ? w : nr - 1), p = rpos[row], proot = rpos[root];
  const unsigned long long am = anc[row];
  // context keys of this split: [lo, hi] within [lo0, proot - 1]
  const int smin = (window && km.swa_min) ? km.swa_min[slot] : 0;
  const int lo0 = window ? max(smin, proot - (window - 1)) : 0, hi0 = proot - 1;  // the root's window is the widest
  int lo = lo0 + z * chunk, hi = min(hi0, lo + chunk - 1);
  const int mylo = window ? max(smin, p - (window - 1)) : 0;
  const bool tree_here = z == nz - 1;
  const float qs = 1.4426950408889634f * rsqrtf((float)DH);
  uint32_t qa[8][4];
  for (int grp = 0; grp < TOK / 4; grp++) {
    for (int i = tid; i < TC_TOK * 16 * DH; i += TOK * 32) {
      const int rr = i / DH, d = i % DH, ww = grp * 4 + rr / 16, j = rr % 16;
      const int rw = r0 + min(ww, nr - 1);
      Qs[rr * TC_LD + d] = f2b(Q[((size_t)rw * H + kh * GQ + j) * DH + d] * qs);
    }
    __syncthreads();
    if ((w >> 2) == grp) {
      const uint32_t base = (uint32_t)__cvta_generic_to_shared(Qs + ((w & 3) * 16 + (lane & 15)) * TC_LD + (lane >> 4) * 8);
#pragma unroll
      for (int kk = 0; kk < 8; kk++) ldsm4(base + kk * 32, qa[kk][0], qa[kk][1], qa[kk][2], qa[kk][3]);
    }
    __syncthreads();
  }
  float o[16][4];
#pragma unroll
  for (int j = 0; j < 16; j++) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.f;
  float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.f, l1 = 0.f;
  // tiles of this block: context tiles k0 = lo, lo + 64, ... <= hi, then (last split) one tree tile (k0 = -1)
  const int nctx = hi >= lo ? (hi - lo) / TC_KT + 1 : 0, ntile = nctx + (tree_here ? 1 : 0);
  auto fetch = [&](int t, int b) {
    bf16* kb = (bf16*)tsm + (size_t)b * 2 * TC_KT * TC_LD;
    const bool tr = t >= nctx;
    const int k0 = lo + t * TC_KT;
    for (int c = tid; c < TC_KT * (DH / 8) * 2; c += TOK * 32) {
      const int which = c / (TC_KT * DH / 8), cc = c % (TC_KT * DH / 8), kk = cc / (DH / 8), ch = cc % (DH / 8);
      const uint8_t* src;
      if (tr) src = (which ? tv : tk) + (((size_t)(root + min(kk, ntree - 1)) * HKV + kh) * DH + ch * 8) * 2;
      else src = (which ? vc : kc) + ((kvrow(km, sq, slot, min(k0 + kk, hi)) * HKV + kh) * DH + ch * 8) * 2;
      cpa16(kb + (which ? TC_KT * TC_LD : 0) + kk * TC_LD + ch * 8, src);
    }
  };
  if (ntile) fetch(0, 0);
  cpa_commit();
  int buf = 0;
  for (int t = 0; t < ntile; t++, buf ^= 1) {
    __syncthreads();
    if (t + 1 < ntile) fetch(t + 1, buf ^ 1);
    cpa_commit();
    cpa_wait1();
    __syncthreads();
    const bf16* Ks = (const bf16*)tsm + (size_t)buf * 2 * TC_KT * TC_LD;
    const bf16* Vs = Ks + TC_KT * TC_LD;
    const bool tr = t >= nctx;
    const int k0 = lo + t * TC_KT;
    if (!tr && k0 + TC_KT - 1 < mylo) continue;
    float s[8][4];
#pragma unroll
    for (int nt = 0; nt < 8; nt++) s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.f;
#pragma unroll
    for (int np = 0; np < 4; np++) {
      const uint32_t kb = (uint32_t)__cvta_generic_to_shared(Ks + (np * 16 + (lane & 7) + ((lane >> 4) << 3)) * TC_LD + ((lane >> 3) & 1) * 8);
#pragma unroll
      for (int kk = 0; kk < 8; kk++) {
        uint32_t b0, b1, b2, b3;
        ldsm4(kb + kk * 32, b0, b1, b2, b3);
        mma16816(s[2 * np], qa[kk][0], qa[kk][1], qa[kk][2], qa[kk][3], b0, b1);
        mma16816(s[2 * np + 1], qa[kk][0], qa[kk][1], qa[kk][2], qa[kk][3], b2, b3);
      }
    }
    float mx0 = m0, mx1 = m1;
#pragma unroll
    for (int nt = 0; nt < 8; nt++)
#pragma unroll
      for (int e = 0; e < 4; e++) {
        const int kk = nt * 8 + 2 * t4 + (e & 1);
        const bool ok = tr ? (kk < ntree && ((am >> kk) & 1ull)) : (k0 + kk <= hi && k0 + kk >= mylo);
        s[nt][e] = ok ? s[nt][e] : -INFINITY;
        if (e < 2) mx0 = fmaxf(mx0, s[nt][e]); else mx1 = fmaxf(mx1, s[nt][e]);
      }
#pragma unroll
    for (int o2 = 1; o2 <= 2; o2 <<= 1) {
      mx0 = fmaxf(mx0, __shfl_xor_sync(~0u, mx0, o2));
      mx1 = fmaxf(mx1, __shfl_xor_sync(~0u, mx1, o2));
    }
    const float u0 = mx0 == -INFINITY ? 0.f : mx0, u1 = mx1 == -INFINITY ? 0.f : mx1;
    const float c0 = exp2f(m0 - u0), c1 = exp2f(m1 - u1);
    float sum0 = 0.f, sum1 = 0.f;
#pragma unroll
    for (int nt = 0; nt < 8; nt++) {
      s[nt][0] = exp2f(s[nt][0] - u0); s[nt][1] = exp2f(s[nt][1] - u0);
      s[nt][2] = exp2f(s[nt][2] - u1); s[nt][3] = exp2f(s[nt][3] - u1);
      sum0 += s[nt][0] + s[nt][1]; sum1 += s[nt][2] + s[nt][3];
    }
    l0 = l0 * c0 + sum0; l1 = l1 * c1 + sum1;
    m0 = mx0; m1 = mx1;
#pragma unroll
    for (int j = 0; j < 16; j++) { o[j][0] *= c0; o[j][1] *= c0; o[j][2] *= c1; o[j][3] *= c1; }
#pragma unroll
    for (int kp = 0; kp < 4; kp++) {
      const uint32_t a0 = pk(s[2 * kp][0], s[2 * kp][1]), a1 = pk(s[2 * kp][2], s[2 * kp][3]);
      const uint32_t a2 = pk(s[2 * kp + 1][0], s[2 * kp + 1][1]), a3 = pk(s[2 * kp + 1][2], s[2 * kp + 1][3]);
      const uint32_t vb = (uint32_t)__cvta_generic_to_shared(Vs + (kp * 16 + (lane & 7) + ((lane >> 3) & 1) * 8) * TC_LD + (lane >> 4) * 8);
#pragma unroll
      for (int dp = 0; dp < 8; dp++) {
        uint32_t b0, b1, b2, b3;
        ldsm4t(vb + dp * 32, b0, b1, b2, b3);
        mma16816(o[2 * dp], a0, a1, a2, a3, b0, b1);
        mma16816(o[2 * dp + 1], a0, a1, a2, a3, b2, b3);
      }
    }
  }
  if (!live) return;
#pragma unroll
  for (int o2 = 1; o2 <= 2; o2 <<= 1) { l0 += __shfl_xor_sync(~0u, l0, o2); l1 += __shfl_xor_sync(~0u, l1, o2); }
  const int ti = tidx[row], h0 = kh * GQ + g, h1 = h0 + 8;
  float* p0 = tpart + (((size_t)ti * H + h0) * nz + z) * (DH + 2);
  float* p1 = tpart + (((size_t)ti * H + h1) * nz + z) * (DH + 2);
#pragma unroll
  for (int j = 0; j < 16; j++) {
    const int d = j * 8 + 2 * t4;
    p0[d] = o[j][0]; p0[d + 1] = o[j][1]; p1[d] = o[j][2]; p1[d + 1] = o[j][3];
  }
  if (t4 == 0) { p0[DH] = m0; p0[DH + 1] = l0; p1[DH] = m1; p1[DH + 1] = l1; }
}

// tree partials -> gated output: grid (tree rows, H), DH threads; rows: the tree rows' step rows in tree-index order
__global__ void __launch_bounds__(DH) k_attn_comb_t(const float* part, int nsplit, const int* rows, const bf16* G, bf16* ob) {
  const int ti = blockIdx.x, h = blockIdx.y, d = threadIdx.x, row = rows[ti];
  const float* pp = part + ((size_t)ti * H + h) * nsplit * (DH + 2);
  float M = -INFINITY;
  for (int z = 0; z < nsplit; z++) M = fmaxf(M, pp[z * (DH + 2) + DH]);
  float L = 0.f, a = 0.f;
  for (int z = 0; z < nsplit; z++) {
    const float m = pp[z * (DH + 2) + DH];
    if (m == -INFINITY) continue;
    const float c = exp2f(m - M);
    L += pp[z * (DH + 2) + DH + 1] * c;
    a += pp[z * (DH + 2) + d] * c;
  }
  const float gt = b2f(G[(size_t)row * NQKV + QC + 2 * KVC + h * DH + d]);
  ob[(size_t)row * QC + h * DH + d] = f2b(a / L * (1.f / (1.f + __expf(-gt))));
}

// the accepted path's K / V rows from the tree scratch into the caches: grid (rows, NL), 64 threads (32 x 16 B each of K, V)
struct TreeLayers { uint8_t* kc[NL]; uint8_t* vc[NL]; uint8_t* tk[NL]; uint8_t* tv[NL]; };
__global__ void __launch_bounds__(64) k_tree_commit(TreeLayers tl, const int* crow, const int* bt, int mp, int cap,
                                                    const int* rpos, const int* rseq, const int* sslot) {
  const int i = blockIdx.x, l = blockIdx.y, c = threadIdx.x & 31, wv = threadIdx.x >> 5;
  const int row = crow[i], pos = rpos[row], sq = rseq[row];
  const size_t dst = is_global(l) ? (size_t)bt[(size_t)sq * mp + pos / KPAGE] * KPAGE + pos % KPAGE
                                  : (size_t)sslot[sq] * cap + pos % cap;
  const uint4* src = (const uint4*)((wv ? tl.tv[l] : tl.tk[l]) + (size_t)row * KVC * 2);
  ((uint4*)((wv ? tl.vc[l] : tl.kc[l]) + dst * KVC * 2))[c] = src[c];
}

// ------------------------------------------------------------------ FP4 prefill (glimspark item 2; GL_FP4_PREFILL, opt-in)
// Prefill steps (>= GL_FP4_MIN rows) run the layer linears as NVFP4 W4A4 on the CUTLASS block-scaled GEMM (gemm_fp4):
// activations quantised per 16-block (e4m3 scales) under a global scale gin, either per call from the input's amax
// (2688 / amax) or the package's static MLP input_scale (1 / s). Decode and verify (< GL_FP4_MIN rows) stay W4A16 exact.
// Modes: 1 every layer linear, dynamic; 2 every linear, MLP static; 3 MLP only, dynamic; 4 MLP only, static.
__global__ void k_sf_swz(const uint8_t* sfr, int N, int K, uint8_t* sf) {  // row-major e4m3 scales -> Sm1xx layout
  const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x, nb = K / 16;
  if (i >= (size_t)N * nb) return;
  const int r = (int)(i / nb), kb = (int)(i % nb);
  sf[sf_off(r, kb, cdiv(K, 64))] = sfr[i];
}
__global__ void k_gl_amax(const bf16* x, size_t n, float* out) {
  float a = 0.f;
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
    a = fmaxf(a, fabsf(b2f(x[i])));
  for (int o = 16; o; o >>= 1) a = fmaxf(a, __shfl_xor_sync(~0u, a, o));
  if ((threadIdx.x & 31) == 0) atomicMax((unsigned int*)out, __float_as_uint(a));
}
__global__ void k_gl_q4(const bf16* x, int rows, int K, float g, uint8_t* q, uint8_t* sf) {
  const int nb = K / 16;
  const size_t b = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (b >= (size_t)rows * nb) return;
  const int r = (int)(b / nb), kb = (int)(b % nb);
  float v[16];
  const bf16* xr = x + (size_t)r * K + kb * 16;
#pragma unroll
  for (int i = 0; i < 16; i++) v[i] = b2f(xr[i]);
  quant_fp4_block(v, g, q + (size_t)r * (K / 2) + kb * 8, sf + sf_off(r, kb, cdiv(K, 64)));
}

// ---- lane pf082s: per-row FP4 quantisation fused into the producers (GL_FP4_PREFILL 5 / 6). A row's values are the
// bf16-rounded outputs the exact kernels write; its global scale is 2688 / (row amax) and rs[row] = 1 / that scale.
__device__ __forceinline__ float rowscale_g(float am) { return am > 0.f ? 448.f * 6.f / am : 1.f; }
// quantise one row held in shared memory (bf16, n values) with nthreads threads; thread 0 writes rs
__device__ __forceinline__ void quant_row_smem(const bf16* rowv, int n, float g, int r, uint8_t* q, uint8_t* sf) {
  const int nb = n / 16, nkt = cdiv(n, 64);
  for (int kb = threadIdx.x; kb < nb; kb += blockDim.x) {
    float v[16];
#pragma unroll
    for (int i = 0; i < 16; i++) v[i] = b2f(rowv[kb * 16 + i]);
    quant_fp4_block(v, g, q + (size_t)r * (n / 2) + kb * 8, sf + sf_off(r, kb, nkt));
  }
}
__device__ float bmax(float v, float* red) {  // block max over blockDim.x threads, every thread gets it
#pragma unroll
  for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(~0u, v, o));
  const int w = threadIdx.x >> 5, nw = blockDim.x >> 5;
  __syncthreads();
  if ((threadIdx.x & 31) == 0) red[w] = v;
  __syncthreads();
  float t = 0.f;
  for (int i = 0; i < nw; i++) t = fmaxf(t, red[i]);
  return t;
}
// k_sandwich, then the per-row FP4 quantisation of Y (when q != null). Y stays written (bf16) for exact consumers.
__global__ void __launch_bounds__(256) k_sandwich_q(float* X, const bf16* U, const bf16* w1, float eps1, const bf16* w2,
                                                    float eps2, bf16* Y, uint8_t* q, uint8_t* sf, float* rs) {
  __shared__ float red[32];
  __shared__ __align__(16) bf16 rowv[D];
  const int t = blockIdx.x;
  float u[26], ss = 0;
#pragma unroll
  for (int j = 0; j < 26; j++) { u[j] = b2f(U[(size_t)t * D + threadIdx.x + j * 256]); ss += u[j] * u[j]; }
  const float inv = rsqrtf(bsum(ss, red) / D + eps1);
  float ss2 = 0;
#pragma unroll
  for (int j = 0; j < 26; j++) {
    const int d = threadIdx.x + j * 256;
    const float x = X[(size_t)t * D + d] + u[j] * inv * (1.f + b2f(w1[d]));
    X[(size_t)t * D + d] = x;
    u[j] = x;
    ss2 += x * x;
  }
  if (!w2) return;
  const float inv2 = rsqrtf(bsum(ss2, red) / D + eps2);
  float am = 0.f;
#pragma unroll
  for (int j = 0; j < 26; j++) {
    const int d = threadIdx.x + j * 256;
    const bf16 yv = f2b(u[j] * inv2 * (1.f + b2f(w2[d])));
    Y[(size_t)t * D + d] = yv;
    rowv[d] = yv;
    am = fmaxf(am, fabsf(b2f(yv)));
  }
  if (!q) return;
  am = bmax(am, red);  // (its __syncthreads also orders the rowv writes)
  const float g = rowscale_g(am);
  if (threadIdx.x == 0) rs[t] = 1.f / g;
  quant_row_smem(rowv, D, g, t, q, sf);
}
// SwiGLU (k_swiglu's arithmetic) with the per-row FP4 quantisation of its output; the bf16 output row is written only
// for logit rows (lflag), which the exact recompute reads. One row per block.
__global__ void __launch_bounds__(512) k_swiglu_q(const bf16* GU, bf16* Hh, const uint8_t* lflag, uint8_t* q, uint8_t* sf,
                                                  float* rs) {
  __shared__ float red[32];
  __shared__ __align__(16) bf16 rowv[I];
  const int t = blockIdx.x;
  const bool keep = lflag[t] != 0;
  float am = 0.f;
  for (int c = threadIdx.x; c < I; c += blockDim.x) {
    const float g = b2f(GU[(size_t)t * 2 * I + c]), u = b2f(GU[(size_t)t * 2 * I + I + c]);
    const bf16 h = f2b(g / (1.f + __expf(-g)) * u);
    rowv[c] = h;
    if (keep) Hh[(size_t)t * I + c] = h;
    am = fmaxf(am, fabsf(b2f(h)));
  }
  am = bmax(am, red);
  const float g = rowscale_g(am);
  if (threadIdx.x == 0) rs[t] = 1.f / g;
  quant_row_smem(rowv, I, g, t, q, sf);
}
// per-row FP4 quantisation of a bf16 matrix [T][n] (n <= 8192): the attention output before o_proj, layer 0's input
__global__ void __launch_bounds__(256) k_rowq(const bf16* A, int n, uint8_t* q, uint8_t* sf, float* rs) {
  __shared__ float red[32];
  __shared__ __align__(16) bf16 rowv[8192];
  const int t = blockIdx.x;
  float am = 0.f;
  for (int c = threadIdx.x; c < n; c += blockDim.x) { const bf16 v = A[(size_t)t * n + c]; rowv[c] = v; am = fmaxf(am, fabsf(b2f(v))); }
  am = bmax(am, red);
  const float g = rowscale_g(am);
  if (threadIdx.x == 0) rs[t] = 1.f / g;
  quant_row_smem(rowv, n, g, t, q, sf);
}

// a long chunk's newest WIN - 1 rows: step scratch -> the slot's ring (after the attention that read the older rows)
__global__ void __launch_bounds__(128) k_ring_store(uint8_t* cache, glk::KvMap km, const int* rseq, const int* rpos,
                                                    const int* sslot) {
  const int r = blockIdx.x, sq = rseq[r], pos = rpos[r], thr = km.thr[sq];
  if (pos < thr) return;
  const int n = km.srow0[sq + 1] - km.srow0[sq];
  if (pos < thr + n - (WIN - 1)) return;
  const int rowb = KVC * 2;
  const uint4* a = (const uint4*)(cache + (km.scr0 + (size_t)r) * rowb);
  uint4* b = (uint4*)(cache + ((size_t)sslot[sq] * km.cap + pos % km.cap) * rowb);
  for (int i = threadIdx.x; i < rowb / 16; i += 128) b[i] = a[i];
}
// sliding K/V rows [lo, lo + n) of one slot, all sliding layers: ring -> ring (possibly of another capacity)
__global__ void __launch_bounds__(128) k_ring_copy(const uint8_t* src, size_t s_app, int s_cap, int s_slot, uint8_t* dst,
                                                   size_t d_app, int d_cap, int d_slot, int lo) {
  const int pos = lo + blockIdx.x, rowb = KVC * 2;
  const uint4* a = (const uint4*)(src + blockIdx.y * s_app + ((size_t)s_slot * s_cap + pos % s_cap) * rowb);
  uint4* b = (uint4*)(dst + blockIdx.y * d_app + ((size_t)d_slot * d_cap + pos % d_cap) * rowb);
  for (int i = threadIdx.x; i < rowb / 16; i += 128) b[i] = a[i];
}
// SwiGLU: GU bf16 [T][2I] (gate | up) -> Hh bf16 [T][I]
__global__ void k_swiglu(const bf16* GU, bf16* Hh, int T) {
  const size_t n = (size_t)T * I;
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    const size_t t = i / I, c = i % I;
    const float g = b2f(GU[t * 2 * I + c]), u = b2f(GU[t * 2 * I + I + c]);
    Hh[i] = f2b(g / (1.f + __expf(-g)) * u);
  }
}
// logits: bf16 head output (x output_multiplier already in alpha) -> softcapped f32 [rows][VPAD]
__global__ void k_cap(const bf16* Lb, float* out, int rows) {
  const size_t n = (size_t)rows * VOC;
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    const size_t r = i / VOC, c = i % VOC;
    out[r * VPAD + c] = CAP * tanhf(b2f(Lb[i]) / CAP);
  }
}
__global__ void __launch_bounds__(1024) k_argmax(const float* L, int* out) {
  __shared__ float bv[32];
  __shared__ int bi[32];
  const float* x = L + (size_t)blockIdx.x * VPAD;
  float v = -INFINITY;
  int a = 0;
  for (int c = threadIdx.x; c < VOC; c += 1024)
    if (x[c] > v) { v = x[c]; a = c; }
#pragma unroll
  for (int o = 16; o; o >>= 1) {
    const float v2 = __shfl_xor_sync(~0u, v, o);
    const int a2 = __shfl_xor_sync(~0u, a, o);
    if (v2 > v || (v2 == v && a2 < a)) { v = v2; a = a2; }
  }
  if ((threadIdx.x & 31) == 0) { bv[threadIdx.x >> 5] = v; bi[threadIdx.x >> 5] = a; }
  __syncthreads();
  if (threadIdx.x == 0) {
    for (int w = 1; w < 32; w++)
      if (bv[w] > v || (bv[w] == v && bi[w] < a)) { v = bv[w]; a = bi[w]; }
    out[blockIdx.x] = a;
  }
}

// ------------------------------------------------------------------------------------------------- checkpoint
float bf2f_h(uint16_t b) { uint32_t u = (uint32_t)b << 16; float f; memcpy(&f, &u, 4); return f; }

struct Shards {  // an HF directory of sharded safetensors (model.safetensors.index.json), mmapped shard by shard
  std::string dir;
  std::map<std::string, std::string> where;
  std::map<std::string, std::unique_ptr<SafeTensors>> open;
  explicit Shards(const std::string& d) : dir(d) {
    std::ifstream f(d + "/model.safetensors.index.json");
    if (!f) DIE("%s: no model.safetensors.index.json", d.c_str());
    std::stringstream ss;
    ss << f.rdbuf();
    JVal root = JParse(ss.str()).parse();
    for (auto& kv : root["weight_map"].o) where[kv.first] = kv.second.s;
  }
  const STensor& get(const std::string& n) {
    auto it = where.find(n);
    if (it == where.end()) DIE("glimmer: tensor %s missing", n.c_str());
    auto& p = open[it->second];
    if (!p) { p.reset(new SafeTensors); p->open(dir + "/" + it->second); }
    return p->get(n);
  }
  void release(const std::string& n) { auto& t = get(n); open[where[n]]->release(t); }
  float scalar(const std::string& n) {
    const STensor& t = get(n);
    if (t.dtype == "F32") return *(const float*)t.data;
    if (t.dtype == "BF16") return bf2f_h(*(const uint16_t*)t.data);
    DIE("%s: dtype %s", n.c_str(), t.dtype.c_str());
  }
};
}  // namespace

// ------------------------------------------------------------------------------------------------- loading
void GlModel::load(const std::string& dir_, int max_rows_, int max_logits_, int max_slots_, size_t kv_bytes, int n_snap_) {
  max_rows = max_rows_; max_logits = max_logits_; max_slots = max_slots_; n_snap = n_snap_;
  max_ctx = cdiv(env_int("MAX_CTX", 131072), KPAGE) * KPAGE;
  max_chunk = max_rows;
  max_pages = max_ctx / KPAGE;
  n_pages = (int)(kv_bytes / ((size_t)KPAGE * NGLOB * KVC * 2 * 2));
  h_block_table.assign((size_t)max_slots * max_pages, 0);
  init(dir_);
}

void GlModel::load_linear(const std::string& dir_, int max_rows_, int max_logits_, int max_slots_, int max_ctx_,
                          int max_chunk_) {
  max_rows = max_rows_; max_logits = max_logits_; max_slots = max_slots_; n_snap = 0;
  max_ctx = cdiv(max_ctx_, KPAGE) * KPAGE;
  max_chunk = std::min(max_chunk_, max_rows);
  max_pages = max_ctx / KPAGE;
  n_pages = max_slots * max_pages;
  h_block_table.resize((size_t)n_pages);
  for (int i = 0; i < n_pages; i++) h_block_table[i] = i;
  init(dir_);
}

void GlModel::init(const std::string& dir_) {
  dir = dir_;
  max_logits = std::max(1, max_logits);
  ring_cap = (WIN - 1 + RING_DIRECT + 1 + 31) / 32 * 32;  // 2112: longer chunks go through the step scratch
  CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
  att_tc = env_int("GL_ATT_TC", 1) != 0;  // rows of multi-row sequences (prefill, verify) on the tensor-core attention
  // pf082s: default 8 (was 16). The global layers' tiles change no arithmetic (same bits, checked against 0.8.1 at c2048
  // and l8k); 16 tokens = 512 threads capped the kernel at 128 registers and spilled 200 B, 8 runs 1.46x faster at 128k
  // (gl_attnbench). The sliding layers keep 4-token tiles unless GL_TC_SLIDE.
  tc_tok = env_int("GL_TC_TOK", 8);
  if (tc_tok != 4 && tc_tok != 8 && tc_tok != 16) tc_tok = 8;
  // pf082s (21 Dec): defaults = "t8m2": the sliding layers on the 8-token tiles too, 32-key K / V tiles (half the shared
  // memory), k_attn_tc2<8, 32> at 2 blocks an SM. A reorder (key-tile partial sums), through the formal D10 gate: 8k leg
  // PASS (median ratio 1.002) and 1k leg PASS (0.994), runs 4215 / 4284. Attention 1.5-2.2x faster (gl_attnbench);
  // exact prefill 4k 1,311 / 32k 1,247 / 128k 1,057 tok/s against 0.8.1's 1,255 / 1,158 / 933.
  // GL_TC_SLIDE=0 GL_TC_KT=64 GL_TC_MINB=1 GL_TC_TOK=16 restore 0.8.1's attention exactly.
  tc_slide = env_int("GL_TC_SLIDE", 1) != 0;  // sliding layers on the global layers' tc_tok tiles
  tc_kt = env_int("GL_TC_KT", 32) == 64 ? 64 : 32;  // keys a K / V tile
  tc_st = env_int("GL_TC_ST", 2) == 4 ? 4 : 2;  // pf082s: 4-stage ring (with GL_TC_KT=32 only)
  tc_minb2 = env_int("GL_TC_MINB", 2) == 2;  // <8, 32> at 2 blocks an SM (128 registers)
  CK(cudaFuncSetAttribute(k_attn_tc<4>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)TC_SMEM));
  CK(cudaFuncSetAttribute(k_attn_tc<8>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)TC_SMEM));
  CK(cudaFuncSetAttribute(k_attn_tc<16>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)TC_SMEM));
  CK(cudaFuncSetAttribute(k_attn_tc<4, 32>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)TC_SMEM / 2));
  CK(cudaFuncSetAttribute(k_attn_tc<8, 32>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)TC_SMEM / 2));
  CK(cudaFuncSetAttribute(k_attn_tc<16, 32>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)TC_SMEM / 2));
  CK(cudaFuncSetAttribute(k_attn_tc<4, 32, 4>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)TC_SMEM));
  CK(cudaFuncSetAttribute(k_attn_tc<8, 32, 4>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)TC_SMEM));
  CK(cudaFuncSetAttribute(k_attn_tc<16, 32, 4>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)TC_SMEM));
  CK(cudaFuncSetAttribute(k_attn_tc2<8, 32>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)TC_SMEM / 2));
  CK(cudaFuncSetAttribute(k_attn_tree<TREE_TOK>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)TC_SMEM));
  gemm_init(64 << 20);
  gemv_init(256 << 20);
  {  // config: the architecture this build implements, checked field by field
    std::ifstream f(dir + "/config.json");
    if (!f) DIE("glimmer: %s/config.json", dir.c_str());
    std::stringstream ss;
    ss << f.rdbuf();
    JVal root = JParse(ss.str()).parse();
    if (root["model_type"].s.rfind("muse_glimmer", 0) != 0) DIE("glimmer: model_type %s", root["model_type"].s.c_str());
    const JVal& c = root.has("text_config") ? root["text_config"] : root;
    if (c["hidden_size"].i() != D || c["num_hidden_layers"].i() != NL || c["num_attention_heads"].i() != H ||
        c["num_key_value_heads"].i() != HKV || c["head_dim"].i() != DH || c["intermediate_size"].i() != I ||
        c["vocab_size"].i() != VOC || c["sliding_window"].i() != WIN || c["tie_word_embeddings"].b ||
        std::fabs(c["qk_scale_factor"].n - QK_SCALE) > 1e-6 || std::fabs(c["final_logit_softcapping"].n - CAP) > 1e-6 ||
        std::fabs(c["rms_norm_eps"].n - EPS) > 1e-12 || std::fabs(c["post_norm_eps"].n - PEPS) > 1e-15)
      DIE("glimmer: unexpected text_config in %s", dir.c_str());
    out_mult = (float)c["output_multiplier"].n;
    for (int l = 0; l < NL; l++) {
      const bool g = c["layer_types"].a[l].s == "full_attention";
      const double th = c["layer_rope_theta"].a[l].n;
      if (g != is_global(l) || (g ? th != 0 : std::fabs(th - THETA) > 1e-3)) DIE("glimmer: layer %d type / rope theta", l);
    }
    const JVal& q = root["quantization_config"];
    if (q["quant_method"].s != "modelopt") DIE("glimmer: quant_method %s (this build reads ModelOpt NVFP4)", q["quant_method"].s.c_str());
  }
  Shards sf(dir);
  // NVFP4 linear(s): rows of the named tensors stacked, one shared weight_scale_2 (the package shares it across the
  // fused [q, k, v, gate] and [gate, up] groups; refused otherwise)
  auto fp4 = [&](const std::vector<std::string>& names, float mult = 1.f) {
    Fp4W w;
    size_t rows = 0;
    int K = -1;
    float a = 0;
    for (auto& n : names) {
      const STensor& t = sf.get(n + ".weight");
      const STensor& s = sf.get(n + ".weight_scale");
      if (t.dtype != "U8" || s.dtype != "F8_E4M3") DIE("%s: dtypes %s / %s", n.c_str(), t.dtype.c_str(), s.dtype.c_str());
      if (K < 0) K = (int)t.shape[1] * 2;
      if ((int)t.shape[1] * 2 != K || s.shape[0] != t.shape[0] || (int)s.shape[1] * 16 != K) DIE("%s: shapes", n.c_str());
      const float g = sf.scalar(n + ".weight_scale_2");
      if (rows && g != a) DIE("%s: weight_scale_2 %g differs from its group's %g", n.c_str(), g, a);
      a = g;
      rows += t.shape[0];
    }
    w.N = (int)rows; w.K = K; w.alpha_w = a * mult;
    w.q = dalloc<uint8_t>(rows * K / 2);
    w.sfr = dalloc<uint8_t>(rows * K / 16);
    size_t r = 0;
    for (auto& n : names) {
      const STensor& t = sf.get(n + ".weight");
      const STensor& s = sf.get(n + ".weight_scale");
      CK(cudaMemcpy(w.q + r * K / 2, t.data, t.bytes, cudaMemcpyHostToDevice));
      CK(cudaMemcpy(w.sfr + r * K / 16, s.data, s.bytes, cudaMemcpyHostToDevice));
      weight_bytes += t.bytes + s.bytes;
      r += t.shape[0];
      sf.release(n + ".weight");
      sf.release(n + ".weight_scale");
    }
    return w;
  };
  auto b16 = [&](const std::string& n) {
    const STensor& t = sf.get(n);
    if (t.dtype != "BF16" || t.numel() != D) DIE("%s: dtype %s", n.c_str(), t.dtype.c_str());
    bf16* p = dalloc<bf16>(D);
    CK(cudaMemcpy(p, t.data, t.bytes, cudaMemcpyHostToDevice));
    return p;
  };
  const std::string P = "model.language_model.";
  {
    const STensor& q = sf.get(P + "embed_tokens.weight");
    const STensor& s = sf.get(P + "embed_tokens.weight_scale");
    if (q.dtype != "U8" || q.shape[0] != VOC || q.shape[1] * 2 != D || s.dtype != "F8_E4M3") DIE("embed_tokens");
    emb_q = dalloc<uint8_t>(q.bytes); emb_s = dalloc<uint8_t>(s.bytes);
    CK(cudaMemcpy(emb_q, q.data, q.bytes, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(emb_s, s.data, s.bytes, cudaMemcpyHostToDevice));
    emb_a = sf.scalar(P + "embed_tokens.weight_scale_2");
    weight_bytes += q.bytes + s.bytes;
  }
  fnorm = b16(P + "norm.weight");
  head = fp4({"lm_head"}, out_mult);
  if (head.N != VOC || head.K != D) DIE("lm_head shape");
  L.resize(NL);
  for (int l = 0; l < NL; l++) {
    GlLayer& y = L[l];
    const std::string p = P + "layers." + std::to_string(l) + ".", a = p + "self_attn.", m = p + "mlp.";
    y.global = is_global(l);
    y.n_in = b16(p + "input_layernorm.weight");
    y.n_pa = b16(p + "post_attention_layernorm.weight");
    y.n_pf = b16(p + "pre_feedforward_layernorm.weight");
    y.n_pff = b16(p + "post_feedforward_layernorm.weight");
    y.qkvg = fp4({a + "q_proj", a + "k_proj", a + "v_proj", a + "gate_proj"});
    y.o = fp4({a + "o_proj"});
    y.gu = fp4({m + "gate_proj", m + "up_proj"});
    y.down = fp4({m + "down_proj"});
    if (y.qkvg.N != NQKV || y.qkvg.K != D || y.o.N != D || y.o.K != QC || y.gu.N != 2 * I || y.gu.K != D ||
        y.down.N != D || y.down.K != I)
      DIE("layer %d shapes", l);
    y.s_in = std::max(sf.scalar(m + "gate_proj.input_scale"), sf.scalar(m + "up_proj.input_scale"));
    y.s_dn = sf.scalar(m + "down_proj.input_scale");
  }
  if (env_int("GL_TILED", 1)) {  // lane glim081s: decode / verify GEMMs read a tiled copy (gl_gemm.cu); GL_TILED=0 saves ~15.7 GB
    size_t tb = gl_tile(head);
    for (auto& y : L) tb += gl_tile(y.qkvg) + gl_tile(y.o) + gl_tile(y.gu) + gl_tile(y.down);
    fprintf(stderr, "glimmer: tiled weight copies for decode / verify, %.2f GB\n", tb / 1e9);
  }
  fp4pf = env_int("GL_FP4_PREFILL", 0);
  fp4_min = env_int("GL_FP4_MIN", 64);
  // pf082s GL_FP4_NLR=0: logit rows of an FP4 step stay on the FP4 path (no exact recompute, which streams every weight
  // once per prefill chunk with logit rows: ~70 ms on the Spark). Changes the served first token's numerics: D10 first.
  fp4_nlr = env_int("GL_FP4_NLR", 1) != 0;
  // pf082s GL_FP4_KEEP (mode 5 only): attention linears kept on the exact W4A16 path: bit 1 = qkv, bit 2 = o_proj
  fp4_keep = env_int("GL_FP4_KEEP", 0);
  // GL_FP4_PREFILL=7 (pf082s, 21 Dec): Glimmer's fast prefill = mode 5 (per-row FP4) with o_proj kept exact (KEEP=2).
  // D10 (bf16 R0, R1 = exact, band tc0; pfR): 1k median ratio 1.063 (hi 1.116), D 0.0026, 4 material flips (cap
  // 9); 8k 1.093 (hi 1.119), D 0.0023, 3 (cap 8): PASS both. Mode 2 (0.8.1's fast): 8k 1.157 (hi 1.221). Paired speed
  // level with mode 2 (pfV: 4k 3,057 / 32k 2,889 / 128k 2,053-2,089 tok/s vs 3,100 / 2,832 / 2,037).
  if (fp4pf == 7) { fp4pf = 5; fp4_keep |= 2; }
  if (fp4pf) {  // the layer weights' scales also in the CUTLASS layout (q is shared with the exact path)
    for (GlLayer& y : L)
      for (Fp4W* w : {&y.qkvg, &y.o, &y.gu, &y.down}) {
        if (!(w == &y.gu || w == &y.down) && fp4_mlp_only()) continue;
        const size_t sb = sf_bytes(w->N, w->K), n = (size_t)w->N * (w->K / 16);
        w->sf = dalloc<uint8_t>(sb);
        CK(cudaMemset(w->sf, 0, sb));
        k_sf_swz<<<(unsigned)((n + 255) / 256), 256>>>(w->sfr, w->N, w->K, w->sf);
      }
    const int rp = (max_rows + 127) / 128 * 128, kmax = std::max(I, std::max(D, QC));
    aq4 = dalloc<uint8_t>((size_t)rp * kmax / 2);
    asf4 = dalloc<uint8_t>(sf_bytes(rp, kmax));
    CK(cudaMemset(asf4, 0, sf_bytes(rp, kmax)));
    d_amax = dalloc<float>(1);
    d_rs = dalloc<float>(rp);
    d_lflag = dalloc<uint8_t>(rp);
    CK(cudaMallocHost(&h_lflag, rp));
    xg = dalloc<bf16>((size_t)max_logits * kmax);
    yg = dalloc<bf16>((size_t)max_logits * std::max(2 * I, NQKV));
    CK(cudaDeviceSynchronize());
    fprintf(stderr, "glimmer: FP4 prefill mode %d (>= %d rows; 1 all dynamic, 2 MLP static, 3 MLP dynamic, 4 MLP static, 5 all per-row, 6 MLP per-row, 7 = 5 with o_proj exact; kept exact: %s%s; tile cfg %d)\n", fp4pf, fp4_min,
            fp4_keep & 1 ? "qkv " : "", fp4_keep & 2 ? "o_proj" : "-", gl_fp4x_cfg());
  }
  // caches: per sliding layer the slots' rings, then max_rows rows of step scratch; per global layer the page pool
  kc.assign(NL, nullptr); vc.assign(NL, nullptr); sidx.assign(NL, -1);
  const size_t rowb = (size_t)KVC * 2, ring_app = ((size_t)max_slots * ring_cap + max_rows) * rowb;
  const size_t snap_app = (size_t)n_snap * SNAP_RING * rowb, page_app = (size_t)n_pages * KPAGE * rowb;
  ringk = dalloc<uint8_t>(NSLIDE * ring_app); ringv = dalloc<uint8_t>(NSLIDE * ring_app);
  if (n_snap) { srk = dalloc<uint8_t>(NSLIDE * snap_app); srv = dalloc<uint8_t>(NSLIDE * snap_app); }
  int ns = 0;
  for (int l = 0; l < NL; l++) {
    if (is_global(l)) { kc[l] = dalloc<uint8_t>(page_app); vc[l] = dalloc<uint8_t>(page_app); }
    else { sidx[l] = ns; kc[l] = ringk + ns * ring_app; vc[l] = ringv + ns * ring_app; ns++; }
  }
  slot_len.assign(max_slots + n_snap, 0);
  h_swa_min.assign(max_slots, 0);
  d_swa_min = dalloc<int>(max_slots);
  CK(cudaMemset(d_swa_min, 0, (size_t)max_slots * sizeof(int)));
  // token trees: per layer K / V scratch by step row, the partials of the tree rows, the ancestor masks
  max_tree = std::min(max_rows, std::max(1, env_int("GL_TREE_ROWS", 256)));
  tk.assign(NL, nullptr); tv.assign(NL, nullptr);
  for (int l = 0; l < NL; l++) { tk[l] = dalloc<uint8_t>((size_t)max_rows * KVC * 2); tv[l] = dalloc<uint8_t>((size_t)max_rows * KVC * 2); }
  tpart = dalloc<float>((size_t)max_tree * H * TSPLIT_MAX * (DH + 2));
  d_anc = dalloc<unsigned long long>(max_rows);
  CK(cudaMallocHost(&h_anc, (size_t)max_rows * 8));
  d_crow = dalloc<int>(max_rows);
  CK(cudaMallocHost(&h_crow, (size_t)max_rows * 4));
  // scratch
  const size_t T = max_rows;
  X = dalloc<float>(T * D); qf = dalloc<float>(T * QC);
  xn = dalloc<bf16>(T * D); G = dalloc<bf16>(T * NQKV); ob = dalloc<bf16>(T * QC); Y = dalloc<bf16>(T * D);
  GU = dalloc<bf16>(T * 2 * I); Hh = dalloc<bf16>(T * I);
  fin = dalloc<bf16>((size_t)max_logits * D); Lb = dalloc<bf16>((size_t)max_logits * VOC);
  apart = dalloc<float>((size_t)std::max(1, env_int("GL_SPLIT_ROWS", 32)) * H * SPLIT_MAX * (DH + 2));
  logits = dalloc<float>((size_t)max_logits * VPAD);
  d_argmax = dalloc<int>(max_logits);
  h_argmax.resize(max_logits);
  const size_t tab = 3 * T + 3 * (size_t)max_slots + 2 + 6 * T + max_logits + 64 + (size_t)max_slots * max_pages + 5 * T;
  d_tab = dalloc<int>(tab);
  CK(cudaMallocHost(&h_tab, tab * 4));
  CK(cudaDeviceSynchronize());
  fprintf(stderr, "glimmer: weights %.2f GB; K/V bf16: %d global pages of %d (%.2f GB, %d positions), rings %.2f GB "
          "(%d slots x %d rows), %d snapshot rings %.2f GB; max_ctx %d, chunk %d; device total %.2f GB\n",
          weight_bytes / 1e9, n_pages, KPAGE, 2.0 * NGLOB * page_app / 1e9, n_pages * KPAGE, 2.0 * NSLIDE * ring_app / 1e9,
          max_slots, ring_cap, n_snap, 2.0 * NSLIDE * snap_app / 1e9, max_ctx, max_chunk, DevMem::total() / 1e9);
}

void GlModel::enable_spec() {
  if (spec_on) return;
  spec_on = true;
  taps = dalloc<bf16>((size_t)max_rows * NTAP * D);
}

// ------------------------------------------------------------------------------------------------- slots
void GlModel::copy_slot(int src, int dst) {
  const int Ls = slot_len[src], lo = std::max(0, Ls - (WIN - 1));
  slot_len[dst] = Ls;
  if (dst >= 0 && dst < max_slots && h_swa_min[dst] != 0) set_mongrel_kv_swa_min(dst, 0);
  const size_t rowb = (size_t)KVC * 2;
  const size_t ring_app = ((size_t)max_slots * ring_cap + max_rows) * rowb, snap_app = (size_t)n_snap * SNAP_RING * rowb;
  const bool ssnap = src >= max_slots, dsnap = dst >= max_slots;
  if (Ls - lo <= 0) return;
  for (int w = 0; w < 2; w++) {
    const uint8_t* sp = ssnap ? (w ? srv : srk) : (w ? ringv : ringk);
    uint8_t* dp = dsnap ? (w ? srv : srk) : (w ? ringv : ringk);
    k_ring_copy<<<dim3(Ls - lo, NSLIDE), 128, 0, st>>>(sp, ssnap ? snap_app : ring_app, ssnap ? SNAP_RING : ring_cap,
                                                     ssnap ? src - max_slots : src, dp, dsnap ? snap_app : ring_app,
                                                     dsnap ? SNAP_RING : ring_cap, dsnap ? dst - max_slots : dst, lo);
  }
}

void GlModel::copy_page(int src, int dst) {
  const size_t pb = (size_t)KPAGE * KVC * 2;
  for (int l = 0; l < NL; l++) {
    if (sidx[l] >= 0) continue;
    CK(cudaMemcpyAsync(kc[l] + dst * pb, kc[l] + src * pb, pb, cudaMemcpyDeviceToDevice, st));
    CK(cudaMemcpyAsync(vc[l] + dst * pb, vc[l] + src * pb, pb, cudaMemcpyDeviceToDevice, st));
  }
}

void GlModel::set_mongrel_kv_swa_min(int s, int min_pos) {
  if (s < 0 || s >= max_slots) return;
  if (h_swa_min[s] == min_pos) return;
  h_swa_min[s] = min_pos;
  CK(cudaMemcpyAsync(d_swa_min + s, &h_swa_min[s], sizeof(int), cudaMemcpyHostToDevice, st));
}

void GlModel::reset_slot(int s) {
  slot_len[s] = 0;
  if (s >= 0 && s < max_slots && h_swa_min[s] != 0) set_mongrel_kv_swa_min(s, 0);
}  // attention only: nothing to clear (positions are overwritten)

// ------------------------------------------------------------------------------------------------- the step
void GlModel::set_step(const StepHost& h) {
  T = (int)h.tokens.size();
  S = (int)h.seq_slot.size();
  NLR = (int)h.logit_rows.size();
  if (T > max_rows || T == 0) DIE("glimmer: step rows %d (max %d)", T, max_rows);
  if (NLR > max_logits) DIE("glimmer: logit rows %d > %d", NLR, max_logits);
  std::vector<int> t1, t8, t16, thr(S), tt, tl, tix(T, -1);
  int tmaxk = 0;
  any_long = false;
  for (int s = 0; s < S; s++) {
    const int r0 = h.seq_row0[s], n = h.seq_row0[s + 1] - r0;
    if (n > max_chunk) DIE("glimmer: %d rows of one sequence in a step (max_chunk %d)", n, max_chunk);
    if (h.seq_ctx0[s] + n > max_ctx) DIE("glimmer: context %d > max_ctx %d", h.seq_ctx0[s] + n, max_ctx);
    const bool spec = h.seq_spec[s] != 0;
    slot_len[h.seq_slot[s]] = h.seq_ctx0[s] + (spec ? 0 : n);  // a verify block commits nothing until its verdict
    if (s < (int)h.seq_tree.size() && h.seq_tree[s]) {  // a verify tree (k_attn_tree)
      if (n > 64) DIE("glimmer: a verify tree of %d rows (max 64)", n);
      for (int i = 0; i < n; i += TREE_TOK) { tt.push_back(r0 + i); tt.push_back(std::min(TREE_TOK, n - i)); tt.push_back(r0); }
      for (int i = 0; i < n; i++) { tix[r0 + i] = (int)tl.size(); tl.push_back(r0 + i); h_anc[r0 + i] = h.row_anc[r0 + i]; }
      tmaxk = std::max(tmaxk, h.seq_ctx0[s]);
      thr[s] = INT_MAX;
      continue;
    }
    if (n == 1) { t1.push_back(r0); t1.push_back(1); }
    else if (att_tc) {  // sliding layers keep 4-token tiles (their key range starts per tile: same bits as before);
                        // global layers (keys from 0) take tc_tok-token tiles, which change no arithmetic
      for (int i = 0; i < n; i += TC_TOK) { t8.push_back(r0 + i); t8.push_back(std::min(TC_TOK, n - i)); }
      for (int i = 0; i < n; i += tc_tok) { t16.push_back(r0 + i); t16.push_back(std::min(tc_tok, n - i)); }
    }
    else for (int i = 0; i < n; i += 8) { t8.push_back(r0 + i); t8.push_back(std::min(8, n - i)); }
    const bool lng = n > RING_DIRECT;
    thr[s] = lng ? h.seq_ctx0[s] : INT_MAX;
    any_long |= lng;
  }
  n_t1 = (int)t1.size() / 2; n_t8 = (int)t8.size() / 2; n_t16 = (int)t16.size() / 2;
  n_tt = (int)tt.size() / 3; n_tl = (int)tl.size();
  if (n_tl > max_tree) DIE("glimmer: %d tree rows in a step (max %d, GL_TREE_ROWS)", n_tl, max_tree);
  if (n_tt) {  // context splits: about 2 waves of blocks over both KV heads; chunks of whole 64-key tiles
    static const int want = env_int("GL_TREE_CTAS", 96);
    auto plan = [&](int range, int& nz, int& ch) {
      nz = std::max(1, std::min(TSPLIT_MAX, cdiv(want, n_tt * HKV)));
      nz = std::max(1, std::min(nz, cdiv(std::max(range, 1), 256)));
      ch = cdiv(cdiv(std::max(range, 1), nz), TC_KT) * TC_KT;
      nz = cdiv(std::max(range, 1), ch);
    };
    plan(tmaxk, nz_tg, ch_tg);
    plan(std::min(tmaxk, WIN), nz_ts, ch_ts);
  }
  {  // split-K for the one-row tiles (decode): chunks of GL_SPLIT keys (256), at most SPLIT_MAX splits, for steps of at
     // most GL_SPLIT_ROWS one-row tiles; global layers split their whole context, sliding layers their window
    static const int sk = env_int("GL_SPLIT", 256), maxrows = env_int("GL_SPLIT_ROWS", 32);
    int maxk = 0;
    for (int i = 0; i < n_t1; i++) maxk = std::max(maxk, h.row_pos[t1[2 * i]] + 1);
    const bool on = n_t1 && n_t1 <= maxrows && sk > 0;
    split_chunk = std::max(sk, cdiv(maxk, SPLIT_MAX));
    ns_glob = on ? std::min(SPLIT_MAX, cdiv(maxk, split_chunk)) : 1;
    const int ks = std::min(WIN, maxk);
    split_chunk_s = std::max(sk, cdiv(ks, SPLIT_MAX));
    ns_slide = on ? std::min(SPLIT_MAX, cdiv(ks, split_chunk_s)) : 1;
  }
  int* p = h_tab;
  auto put = [&](const int* src, int n) { int* at = p; if (n) memcpy(p, src, n * 4); p += n; return (int)(at - h_tab); };
  const int o_tok = put(h.tokens.data(), T), o_rseq = put(h.row_seq.data(), T), o_rpos = put(h.row_pos.data(), T);
  const int o_slot = put(h.seq_slot.data(), S), o_row0 = put(h.seq_row0.data(), S + 1), o_thr = put(thr.data(), S);
  const int o_l = put(h.logit_rows.data(), NLR), o_t1 = put(t1.data(), (int)t1.size()), o_t8 = put(t8.data(), (int)t8.size());
  const int o_t16 = put(t16.data(), (int)t16.size());
  const int o_tt = put(tt.data(), (int)tt.size()), o_tl = put(tl.data(), n_tl), o_tix = put(tix.data(), n_tl ? T : 0);
  const int o_bt = (int)(p - h_tab);
  for (int s = 0; s < S; s++) {
    const int np = cdiv(h.seq_ctx0[s] + h.seq_row0[s + 1] - h.seq_row0[s], KPAGE);
    memcpy(p + (size_t)s * max_pages, h_block_table.data() + (size_t)h.seq_slot[s] * max_pages, (size_t)np * 4);
  }
  p += (size_t)S * max_pages;
  CK(cudaMemcpyAsync(d_tab, h_tab, (size_t)(p - h_tab) * 4, cudaMemcpyHostToDevice, st));
  d_tok = d_tab + o_tok; d_rseq = d_tab + o_rseq; d_rpos = d_tab + o_rpos; d_sslot = d_tab + o_slot;
  d_srow0 = d_tab + o_row0; d_thr = d_tab + o_thr; d_lrows = d_tab + o_l; d_tiles1 = d_tab + o_t1; d_tiles8 = d_tab + o_t8; d_tiles16 = d_tab + o_t16;
  d_bt = d_tab + o_bt;
  d_tt = d_tab + o_tt; d_tl = d_tab + o_tl; d_tix = n_tl ? d_tab + o_tix : nullptr;
  if (n_tl) CK(cudaMemcpyAsync(d_anc, h_anc, (size_t)T * 8, cudaMemcpyHostToDevice, st));
  n_img = 0;
  for (const EmbRun& e : h.emb) n_img += e.n;
  if (n_img) {
    if (!h_img) {
      CK(cudaMallocHost(&h_img, (size_t)max_rows * D * 2));
      CK(cudaMallocHost(&h_imgrow, (size_t)max_rows * 4));
      d_img = dalloc<bf16>((size_t)max_rows * D);
      d_imgrow = dalloc<int>(max_rows);
    }
    int k = 0;
    for (const EmbRun& e : h.emb) {
      if (e.row < 0 || e.row + e.n > T) DIE("glimmer: image run rows %d+%d outside the step (%d rows)", e.row, e.n, T);
      memcpy(h_img + (size_t)k * D, e.src, (size_t)e.n * D * 2);
      for (int i = 0; i < e.n; i++) h_imgrow[k + i] = e.row + i;
      k += e.n;
    }
    CK(cudaMemcpyAsync(d_img, h_img, (size_t)n_img * D * 2, cudaMemcpyHostToDevice, st));
    CK(cudaMemcpyAsync(d_imgrow, h_imgrow, (size_t)n_img * 4, cudaMemcpyHostToDevice, st));
  }
}

glk::KvMap GlModel::kvmap(bool global) const {
  glk::KvMap km;
  if (global) { km.bt = d_bt; km.mp = max_pages; }
  else { km.cap = ring_cap; km.thr = d_thr; km.srow0 = d_srow0; km.scr0 = (size_t)max_slots * ring_cap; km.swa_min = d_swa_min; }
  return km;
}

__global__ void k_gl_gather(const bf16* src, const int* rows, int K, bf16* dst) {  // dst[i] = src[rows[i]]
  const int i = blockIdx.x;
  for (int k = threadIdx.x; k < K; k += blockDim.x) dst[(size_t)i * K + k] = src[(size_t)rows[i] * K + k];
}
__global__ void k_gl_scatter(const bf16* src, const int* rows, int N, bf16* dst) {  // dst[rows[i]] = src[i]
  const int i = blockIdx.x;
  for (int k = threadIdx.x; k < N; k += blockDim.x) dst[(size_t)rows[i] * N + k] = src[(size_t)i * N + k];
}
// FP4 prefill touches only rows that produce no logits: every logit row (decode, verify, and a prompt's last row, whose
// logits give the first reply token) is recomputed through the exact W4A16 path from its own input, so those rows (and
// the K/V they write) are what an exact 1-row step over the FP4-prefilled cache would compute.
void GlModel::lin(const bf16* A, const Fp4W& w, bf16* C, int M, bool mlp, float s_static) {
  const bool on = fp4pf && M - NLR >= fp4_min && w.sf && (mlp || !fp4_mlp_only()) && !lin_keep;
  if (!on) { gl_exact_fp4(A, w, C, nullptr, M, st); return; }
  if (fp4pf >= 5) {  // per-row: the producer already quantised A into aq4 / asf4 / d_rs
    if (!fq) DIE("glimmer: per-row FP4 GEMM without a quantised step");
    gl_gemm_fp4_rows(aq4, asf4, d_rs, w, C, M, st);
  } else {
  float g;
  if (mlp && (fp4pf == 2 || fp4pf == 4) && s_static > 0.f) g = 1.f / s_static;
  else {
    CK(cudaMemsetAsync(d_amax, 0, 4, st));
    const size_t n = (size_t)M * w.K;
    k_gl_amax<<<(unsigned)std::min<size_t>(1024, (n + 255) / 256), 256, 0, st>>>(A, n, d_amax);
    float am = 0.f;
    CK(cudaMemcpyAsync(&am, d_amax, 4, cudaMemcpyDeviceToHost, st));
    CK(cudaStreamSynchronize(st));
    g = am > 0.f ? 448.f * 6.f / am : 1.f;
  }
  const size_t nb = (size_t)M * (w.K / 16);
  k_gl_q4<<<(unsigned)((nb + 255) / 256), 256, 0, st>>>(A, M, w.K, g, aq4, asf4);
  Fp4Act a;
  a.q = aq4; a.sf = asf4; a.gin = g;
  gemm_fp4(a, w, C, nullptr, M, st);
  }
  if (NLR > 0 && fp4_nlr) {
    k_gl_gather<<<NLR, 256, 0, st>>>(A, d_lrows, w.K, xg);
    gl_exact_fp4(xg, w, yg, nullptr, NLR, st);
    k_gl_scatter<<<NLR, 256, 0, st>>>(yg, d_lrows, w.N, C);
  }
}

void GlModel::layer(int l) {
  const GlLayer& y = L[l];
  const glk::KvMap km = kvmap(y.global);
  const bool fq_all = fq && !fp4_mlp_only();  // pf082s mode 5: attention linears per-row FP4 too
  const bool fq_qkv = fq_all && !(fp4_keep & 1), fq_o = fq_all && !(fp4_keep & 2);  // GL_FP4_KEEP
  if (l == 0) {
    k_cnorm<<<T, 256, 0, st>>>(X, y.n_in, xn, EPS);  // later layers: the previous k_sandwich wrote xn
    if (fq_qkv) k_rowq<<<T, 256, 0, st>>>(xn, D, aq4, asf4, d_rs);
  }
  lin_keep = fq_all && !fq_qkv;
  lin(xn, y.qkvg, G, T);
  lin_keep = false;
  k_qkv<<<dim3(T, H + 2 * HKV), DH, 0, st>>>(G, d_rpos, d_rseq, d_sslot, qf, kc[l], vc[l], km, y.global ? 0 : 1, d_tix,
                                             tk[l], tv[l]);
  if (n_tt) {
    const int nz = y.global ? nz_tg : nz_ts, ch = y.global ? ch_tg : ch_ts;
    k_attn_tree<TREE_TOK><<<dim3(n_tt, HKV, nz), TREE_TOK * 32, TC_SMEM, st>>>(qf, kc[l], vc[l], tk[l], tv[l], km, y.global ? 0 : WIN,
        d_tt, d_rpos, d_rseq, d_sslot, d_srow0, d_anc, d_tix, tpart, ch);
    k_attn_comb_t<<<dim3(n_tl, H), DH, 0, st>>>(tpart, nz, d_tl, G, ob);
  }
  const int window = y.global ? 0 : WIN;
  const int ns = y.global ? ns_glob : ns_slide;
  if (n_t1 && ns > 1) {
    k_attn<1><<<dim3(n_t1, HKV, ns), 1 * GQ * 4, 0, st>>>(qf, G, kc[l], vc[l], km, window, d_tiles1, d_rpos, d_rseq, d_sslot, ob, apart,
                                                         y.global ? split_chunk : split_chunk_s);
    k_attn_comb<<<dim3(n_t1, H), DH, 0, st>>>(apart, ns, d_tiles1, G, ob);
  } else if (n_t1) k_attn<1><<<dim3(n_t1, HKV), 1 * GQ * 4, 0, st>>>(qf, G, kc[l], vc[l], km, window, d_tiles1, d_rpos, d_rseq, d_sslot, ob);
  if (n_t8 && att_tc) {
    const bool t4 = (window && !tc_slide) || tc_tok == 4;
    const int* tl = t4 ? d_tiles8 : d_tiles16;
    const int nt = t4 ? n_t8 : n_t16, tk = t4 ? 4 : tc_tok;
    if (tc_kt == 32 && tc_st == 4) {  // pf082s GL_TC_ST=4: 32-key tiles in a 4-stage ring (the 64-key tiles' smem)
      if (tk == 4) k_attn_tc<4, 32, 4><<<dim3(nt, HKV), 128, TC_SMEM, st>>>(qf, G, kc[l], vc[l], km, window, tl, d_rpos, d_rseq, d_sslot, ob);
      else if (tk == 16) k_attn_tc<16, 32, 4><<<dim3(nt, HKV), 512, TC_SMEM, st>>>(qf, G, kc[l], vc[l], km, window, tl, d_rpos, d_rseq, d_sslot, ob);
      else k_attn_tc<8, 32, 4><<<dim3(nt, HKV), 256, TC_SMEM, st>>>(qf, G, kc[l], vc[l], km, window, tl, d_rpos, d_rseq, d_sslot, ob);
    } else if (tc_kt == 64) {
      if (tk == 4) k_attn_tc<4><<<dim3(nt, HKV), 128, TC_SMEM, st>>>(qf, G, kc[l], vc[l], km, window, tl, d_rpos, d_rseq, d_sslot, ob);
      else if (tk == 16) k_attn_tc<16><<<dim3(nt, HKV), 512, TC_SMEM, st>>>(qf, G, kc[l], vc[l], km, window, tl, d_rpos, d_rseq, d_sslot, ob);
      else k_attn_tc<8><<<dim3(nt, HKV), 256, TC_SMEM, st>>>(qf, G, kc[l], vc[l], km, window, tl, d_rpos, d_rseq, d_sslot, ob);
    } else {
      if (tk == 4) k_attn_tc<4, 32><<<dim3(nt, HKV), 128, TC_SMEM / 2, st>>>(qf, G, kc[l], vc[l], km, window, tl, d_rpos, d_rseq, d_sslot, ob);
      else if (tk == 16) k_attn_tc<16, 32><<<dim3(nt, HKV), 512, TC_SMEM / 2, st>>>(qf, G, kc[l], vc[l], km, window, tl, d_rpos, d_rseq, d_sslot, ob);
      else if (tc_minb2) k_attn_tc2<8, 32><<<dim3(nt, HKV), 256, TC_SMEM / 2, st>>>(qf, G, kc[l], vc[l], km, window, tl, d_rpos, d_rseq, d_sslot, ob);
      else k_attn_tc<8, 32><<<dim3(nt, HKV), 256, TC_SMEM / 2, st>>>(qf, G, kc[l], vc[l], km, window, tl, d_rpos, d_rseq, d_sslot, ob);
    }
  }
  else if (n_t8) k_attn<8><<<dim3(n_t8, HKV), 8 * GQ * 4, 0, st>>>(qf, G, kc[l], vc[l], km, window, d_tiles8, d_rpos, d_rseq, d_sslot, ob);
  if (!y.global && any_long) {
    k_ring_store<<<T, 128, 0, st>>>(kc[l], km, d_rseq, d_rpos, d_sslot);
    k_ring_store<<<T, 128, 0, st>>>(vc[l], km, d_rseq, d_rpos, d_sslot);
  }
  if (fq_o) k_rowq<<<T, 256, 0, st>>>(ob, QC, aq4, asf4, d_rs);
  lin_keep = fq_all && !fq_o;
  lin(ob, y.o, Y, T);
  lin_keep = false;
  const GlLayer* nx = l + 1 < NL ? &L[l + 1] : nullptr;
  if (fq) {  // pf082s: the producers quantise per row (modes 5 / 6)
    k_sandwich_q<<<T, 256, 0, st>>>(X, Y, y.n_pa, PEPS, y.n_pf, EPS, xn, aq4, asf4, d_rs);
    lin(xn, y.gu, GU, T, true, y.s_in);
    k_swiglu_q<<<T, 512, 0, st>>>(GU, Hh, d_lflag, aq4, asf4, d_rs);
    lin(Hh, y.down, Y, T, true, y.s_dn);
    k_sandwich_q<<<T, 256, 0, st>>>(X, Y, y.n_pff, PEPS, nx ? nx->n_in : nullptr, EPS, xn, fq_qkv && nx ? aq4 : nullptr,
                                    asf4, d_rs);
  } else {
  k_sandwich<<<T, 256, 0, st>>>(X, Y, y.n_pa, PEPS, y.n_pf, EPS, xn);
  lin(xn, y.gu, GU, T, true, y.s_in);
  k_swiglu<<<std::min(4096, cdiv(T * I, 256)), 256, 0, st>>>(GU, Hh, T);
  lin(Hh, y.down, Y, T, true, y.s_dn);
  k_sandwich<<<T, 256, 0, st>>>(X, Y, y.n_pff, PEPS, nx ? nx->n_in : nullptr, EPS, xn);
  }
  if (spec_on)
    for (int j = 0; j < NTAP; j++)
      if (TAP_LAYERS[j] == l) k_tap<<<T, 256, 0, st>>>(X, taps, j);
}

// the accepted rows of this step's verify trees (step rows: a tree's root, then the accepted nodes in path order) into
// the caches; call after forward() and before anything else touches the caches (stream-ordered)
void GlModel::commit(const int* rows, int n) {
  if (n <= 0) return;
  TreeLayers tlay;
  for (int l = 0; l < NL; l++) tlay.kc[l] = kc[l], tlay.vc[l] = vc[l], tlay.tk[l] = tk[l], tlay.tv[l] = tv[l];
  memcpy(h_crow, rows, (size_t)n * 4);
  CK(cudaMemcpyAsync(d_crow, h_crow, (size_t)n * 4, cudaMemcpyHostToDevice, st));
  k_tree_commit<<<dim3(n, NL), 64, 0, st>>>(tlay, d_crow, d_bt, max_pages, ring_cap, d_rpos, d_rseq, d_sslot);
  CK(cudaStreamSynchronize(st));  // h_crow is reused by the next call
}

int GlModel::forward(const StepHost& h) {
  set_step(h);
  fq = fp4pf >= 5 && T - NLR >= fp4_min;
  if (fq) {
    memset(h_lflag, 0, T);
    if (fp4_nlr) for (int r : h.logit_rows) h_lflag[r] = 1;
    CK(cudaMemcpyAsync(d_lflag, h_lflag, T, cudaMemcpyHostToDevice, st));
  }
  k_embed<<<T, 256, 0, st>>>(d_tok, emb_q, emb_s, emb_a, X, d_img, d_imgrow, n_img);
  for (int l = 0; l < NL; l++) layer(l);
  if (NLR) {
    k_fnorm<<<NLR, 256, 0, st>>>(X, d_lrows, fnorm, fin);
    lin(fin, head, Lb, NLR);
    k_cap<<<std::min(4096, cdiv(NLR * VOC, 256)), 256, 0, st>>>(Lb, logits, NLR);
    k_argmax<<<NLR, 1024, 0, st>>>(logits, d_argmax);
    CK(cudaMemcpyAsync(h_argmax.data(), d_argmax, NLR * 4, cudaMemcpyDeviceToHost, st));
  }
  CK(cudaStreamSynchronize(st));
  CK(cudaGetLastError());
  return NLR;
}

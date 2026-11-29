// Text embedding models (see emb_model.h).
#include <dirent.h>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <sstream>

#include "emb_model.h"
#include "json.h"
#include "quant.cuh"
#include "safetensors.h"

namespace emb {

__device__ __forceinline__ float bf(bf16 v) { return __bfloat162float(v); }

template <int NT>
__device__ __forceinline__ float block_sum(float v, float* red) {
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(~0u, v, o);
  const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
  __syncthreads();
  if (l == 0) red[w] = v;
  __syncthreads();
  float s = 0.f;
  for (int i = 0; i < NT / 32; i++) s += red[i];
  return s;
}
template <int NT>
__device__ __forceinline__ float block_max(float v, float* red) {
  for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(~0u, v, o));
  const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
  __syncthreads();
  if (l == 0) red[w] = v;
  __syncthreads();
  float s = 0.f;
  for (int i = 0; i < NT / 32; i++) s = fmaxf(s, red[i]);
  return s;
}

__global__ void k_embed(const int* tok, const bf16* E, int H, float* x) {
  const int r = blockIdx.x;
  const bf16* e = E + (size_t)tok[r] * H;
  for (int i = threadIdx.x; i < H; i += blockDim.x) x[(size_t)r * H + i] = bf(e[i]);
}

// y = bf16(x * rsqrt(mean(x^2) + eps) * w)   (Qwen3 RMSNorm: plain weight)
__global__ void __launch_bounds__(256) k_rmsnorm(const float* x, const bf16* w, int H, float eps, bf16* y) {
  __shared__ float red[8];
  const int r = blockIdx.x;
  const float* xr = x + (size_t)r * H;
  float ss = 0.f;
  for (int i = threadIdx.x; i < H; i += 256) ss += xr[i] * xr[i];
  const float inv = rsqrtf(block_sum<256>(ss, red) / H + eps);
  for (int i = threadIdx.x; i < H; i += 256) y[(size_t)r * H + i] = __float2bfloat16(xr[i] * inv * bf(w[i]));
}

__global__ void k_add(float* x, const bf16* y, size_t n) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) x[i] += bf(y[i]);
}

// per (row, head): RMSNorm over the head's 128 dims (q_norm / k_norm), then RoPE (neox halves, i and i + 64)
__global__ void __launch_bounds__(128) k_qknorm_rope(bf16* qkv, int ld, int hq, int hkv, const bf16* qn, const bf16* kn,
                                                     const int* pos, float theta, float eps) {
  __shared__ float red[4], buf[128];
  const int r = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
  const bool isq = h < hq;
  bf16* p = qkv + (size_t)r * ld + (size_t)h * 128;  // k heads follow the q heads, so h indexes both
  const float x = bf(p[d]);
  const float inv = rsqrtf(block_sum<128>(x * x, red) / 128.f + eps);
  const float y = x * inv * bf((isq ? qn : kn)[d]);
  buf[d] = y;
  __syncthreads();
  const int i = d & 63;
  const float inv_freq = powf(theta, -2.f * i / 128.f);
  float sn, cs;
  sincosf((float)pos[r] * inv_freq, &sn, &cs);
  const float rot = d < 64 ? -buf[d + 64] : buf[d - 64];
  p[d] = __float2bfloat16(y * cs + rot * sn);
}

__global__ void k_silu_mul(const bf16* gu, int I, bf16* out, size_t n) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const size_t r = i / I, c = i % I;
  const float g = bf(gu[r * 2 * I + c]), u = bf(gu[r * 2 * I + I + c]);
  out[i] = __float2bfloat16(g / (1.f + __expf(-g)) * u);
}

// Causal attention within each sequence, CUDA cores (v0, correctness first). Block = (32-query tile, q head);
// thread (i = t / 8, c = t % 8): query row i of the tile; scores for keys c, c+8, c+16, c+24 of each 32-key tile; output
// dims 16c .. 16c+15. tiles[k] = {first query row, rows in tile, first row of its sequence}.
constexpr int AT = 32, QS = 132, KS = 136;
__global__ void __launch_bounds__(256) k_attn(const bf16* qkv, int ld, int hq, int hkv, const int* tiles, bf16* out,
                                              int ldo) {
  __shared__ float Qs[AT][QS];
  __shared__ bf16 Ks[AT][KS], Vs[AT][KS];
  __shared__ float P[AT][AT + 1];
  const int t = threadIdx.x, i = t >> 3, c = t & 7, h = blockIdx.y, kvh = h / (hq / hkv);
  const int row0 = tiles[blockIdx.x * 3], nq = tiles[blockIdx.x * 3 + 1], s0 = tiles[blockIdx.x * 3 + 2];
  const float scale = rsqrtf(128.f);
  for (int e = t; e < AT * 128; e += 256) {
    const int qi = e >> 7, d = e & 127;
    Qs[qi][d] = qi < nq ? bf(qkv[(size_t)(row0 + qi) * ld + (size_t)h * 128 + d]) * scale : 0.f;
  }
  float acc[16];
#pragma unroll
  for (int k = 0; k < 16; k++) acc[k] = 0.f;
  float m = -INFINITY, l = 0.f;
  const int kend = row0 + nq;  // exclusive
  const int qrow = row0 + i;
  for (int k0 = s0; k0 < kend; k0 += AT) {
    __syncthreads();
    {  // 32 keys x 128 dims of K and V: 256 threads x 16 dims each
      const int kj = t >> 3, d0 = (t & 7) * 16, kr = k0 + kj;
      const bf16* ks = qkv + (size_t)kr * ld + (size_t)(hq + kvh) * 128 + d0;
      const bf16* vs = qkv + (size_t)kr * ld + (size_t)(hq + hkv + kvh) * 128 + d0;
      if (kr < kend) {
        *(int4*)&Ks[kj][d0] = *(const int4*)ks;
        *(int4*)&Ks[kj][d0 + 8] = *(const int4*)(ks + 8);
        *(int4*)&Vs[kj][d0] = *(const int4*)vs;
        *(int4*)&Vs[kj][d0 + 8] = *(const int4*)(vs + 8);
      } else {
        *(int4*)&Ks[kj][d0] = make_int4(0, 0, 0, 0);
        *(int4*)&Ks[kj][d0 + 8] = make_int4(0, 0, 0, 0);
        *(int4*)&Vs[kj][d0] = make_int4(0, 0, 0, 0);
        *(int4*)&Vs[kj][d0 + 8] = make_int4(0, 0, 0, 0);
      }
    }
    __syncthreads();
    float s[4];
    float mx = -INFINITY;
#pragma unroll
    for (int u = 0; u < 4; u++) {
      const int j = c + 8 * u, kr = k0 + j;
      float dot = 0.f;
#pragma unroll 16
      for (int d = 0; d < 128; d++) dot += Qs[i][d] * bf(Ks[j][d]);
      s[u] = (i < nq && kr <= qrow && kr < kend) ? dot : -INFINITY;
      mx = fmaxf(mx, s[u]);
    }
    for (int o = 1; o < 8; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(~0u, mx, o));
    const float mn = fmaxf(m, mx);
    const float so = (m == -INFINITY) ? 0.f : __expf(m - mn);
    float ps = 0.f;
#pragma unroll
    for (int u = 0; u < 4; u++) {
      const float p = (s[u] == -INFINITY) ? 0.f : __expf(s[u] - mn);
      P[i][c + 8 * u] = p;
      ps += p;
    }
    for (int o = 1; o < 8; o <<= 1) ps += __shfl_xor_sync(~0u, ps, o);
    l = l * so + ps;
    m = mn;
    __syncthreads();
#pragma unroll
    for (int k = 0; k < 16; k++) acc[k] *= so;
    for (int j = 0; j < AT; j++) {
      const float p = P[i][j];
#pragma unroll
      for (int k = 0; k < 16; k++) acc[k] += p * bf(Vs[j][c * 16 + k]);
    }
  }
  if (i < nq) {
    const float il = l > 0.f ? 1.f / l : 0.f;
    bf16* o = out + (size_t)qrow * ldo + (size_t)h * 128 + c * 16;
#pragma unroll
    for (int k = 0; k < 16; k++) o[k] = __float2bfloat16(acc[k] * il);
  }
}

// final RMSNorm of each sequence's last row, then L2 normalisation -> out [S][H] fp32
__global__ void __launch_bounds__(256) k_pool(const float* x, const int* last, const bf16* w, int H, float eps, float* out) {
  __shared__ float red[8];
  const int s = blockIdx.x;
  const float* xr = x + (size_t)last[s] * H;
  float ss = 0.f;
  for (int i = threadIdx.x; i < H; i += 256) ss += xr[i] * xr[i];
  const float inv = rsqrtf(block_sum<256>(ss, red) / H + eps);
  float n2 = 0.f;
  for (int i = threadIdx.x; i < H; i += 256) {
    const float y = bf(__float2bfloat16(xr[i] * inv * bf(w[i])));  // the reference's bf16 hidden state
    out[(size_t)s * H + i] = y;
    n2 += y * y;
  }
  const float in = rsqrtf(fmaxf(block_sum<256>(n2, red), 1e-24f));
  for (int i = threadIdx.x; i < H; i += 256) out[(size_t)s * H + i] *= in;
}

// FP8 per-row quantization (activations per token, weights per output channel): scale = amax / 448
__global__ void __launch_bounds__(256) k_quant8_rows(const bf16* x, int K, fp8* q, float* scale) {
  __shared__ float red[8];
  const int r = blockIdx.x;
  const bf16* xr = x + (size_t)r * K;
  float a = 0.f;
  for (int i = threadIdx.x; i < K; i += 256) a = fmaxf(a, fabsf(bf(xr[i])));
  const float amax = block_max<256>(a, red);
  const float sc = amax > 0.f ? amax / 448.f : 1.f;
  const float is = 1.f / sc;
  for (int i = threadIdx.x; i < K; i += 256) q[(size_t)r * K + i] = fp8(bf(xr[i]) * is);
  if (threadIdx.x == 0) scale[r] = sc;
}

__global__ void k_amax(const bf16* x, size_t n, float* out) {
  float a = 0.f;
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
    a = fmaxf(a, fabsf(bf(x[i])));
  for (int o = 16; o; o >>= 1) a = fmaxf(a, __shfl_xor_sync(~0u, a, o));
  if ((threadIdx.x & 31) == 0) atomicMax((unsigned int*)out, __float_as_uint(a));  // a >= 0: uint order = float order
}

// NVFP4: one thread per 16-wide block; g = global scale (value = q * s / g)
__global__ void k_quant4(const bf16* x, int rows, int K, float g, uint8_t* q, uint8_t* sf) {
  const int nb = K / 16;
  const size_t b = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (b >= (size_t)rows * nb) return;
  const int r = (int)(b / nb), kb = (int)(b % nb);
  float v[16];
  const bf16* xr = x + (size_t)r * K + kb * 16;
#pragma unroll
  for (int i = 0; i < 16; i++) v[i] = bf(xr[i]);
  quant_fp4_block(v, g, q + (size_t)r * (K / 2) + kb * 8, sf + sf_off(r, kb, cdiv(K, 64)));
}


// ---------------------------------------------------------------------------------------- tensor-core attention
// FA2-style causal attention within each sequence, bf16 mma.m16n8k16 (fp32 accumulate), head dim 128. Block = 4 warps =
// 64 query rows of one sequence x one q head; K / V tiles of 64 keys in shared memory (row stride 136 bf16: ldmatrix
// rows land in different banks). tiles[k] = {first query row, rows (<= 64), first row of the sequence, end row}.
constexpr int TQ = 64, TK = 64, SS = 136;
__device__ __forceinline__ void ldsm4(uint32_t a, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}
__device__ __forceinline__ void ldsm4t(uint32_t a, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}
__device__ __forceinline__ void mma16816(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t pack2(float a, float b) {
  __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
  return *(uint32_t*)&v;
}
__global__ void __launch_bounds__(128) k_attn_tc(const bf16* qkv, int ld, int hq, int hkv, const int* tiles, bf16* out, int ldo) {
  extern __shared__ __align__(16) bf16 sm[];
  bf16* Qs = sm;
  bf16* Ks = sm + TQ * SS;
  bf16* Vs = Ks + TK * SS;
  const int tid = threadIdx.x, w = tid >> 5, l = tid & 31, g = l >> 2, t = l & 3;
  const int h = blockIdx.y, kvh = h / (hq / hkv);
  const int* T = tiles + blockIdx.x * 4;
  const int q0 = T[0], nq = T[1], s0 = T[2], se = T[3];
  for (int e = tid; e < TQ * 16; e += 128) {  // Q tile: 64 rows x 16 chunks of 8 bf16
    const int r = e >> 4, c = (e & 15) * 8;
    int4 v = make_int4(0, 0, 0, 0);
    if (r < nq) v = *(const int4*)(qkv + (size_t)(q0 + r) * ld + (size_t)h * 128 + c);
    *(int4*)(Qs + r * SS + c) = v;
  }
  __syncthreads();
  const uint32_t sQ = (uint32_t)__cvta_generic_to_shared(Qs), sK = (uint32_t)__cvta_generic_to_shared(Ks),
                 sV = (uint32_t)__cvta_generic_to_shared(Vs);
  uint32_t qa[8][4];
#pragma unroll
  for (int kk = 0; kk < 8; kk++) {
    const int r = w * 16 + (l & 7) + 8 * ((l >> 3) & 1), c = kk * 16 + 8 * (l >> 4);
    ldsm4(sQ + (r * SS + c) * 2, qa[kk][0], qa[kk][1], qa[kk][2], qa[kk][3]);
  }
  float o[16][4];
#pragma unroll
  for (int i = 0; i < 16; i++) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;
  float ma = -INFINITY, mb = -INFINITY, la = 0.f, lb = 0.f;
  // masking uses query indices clamped into the sequence (rows past it are computed but never stored)
  const int qa_i = min(q0 + w * 16 + g, se - 1), qb_i = min(q0 + w * 16 + g + 8, se - 1);
  const float sl2 = rsqrtf(128.f) * 1.44269504f;
  const int kmax = min(q0 + nq, se);  // exclusive
  for (int k0 = s0; k0 < kmax; k0 += TK) {
    __syncthreads();
    for (int e = tid; e < TK * 16; e += 128) {
      const int r = e >> 4, c = (e & 15) * 8, kr = k0 + r;
      int4 kv = make_int4(0, 0, 0, 0), vv = make_int4(0, 0, 0, 0);
      if (kr < kmax) {
        kv = *(const int4*)(qkv + (size_t)kr * ld + (size_t)(hq + kvh) * 128 + c);
        vv = *(const int4*)(qkv + (size_t)kr * ld + (size_t)(hq + hkv + kvh) * 128 + c);
      }
      *(int4*)(Ks + r * SS + c) = kv;
      *(int4*)(Vs + r * SS + c) = vv;
    }
    __syncthreads();
    float s[8][4];
#pragma unroll
    for (int nb = 0; nb < 8; nb++) s[nb][0] = s[nb][1] = s[nb][2] = s[nb][3] = 0.f;
#pragma unroll
    for (int kk = 0; kk < 8; kk++) {
#pragma unroll
      for (int nb = 0; nb < 8; nb += 2) {
        uint32_t b0, b1, b2, b3;
        const int kr = nb * 8 + (l & 7) + 8 * (l >> 4), c = kk * 16 + 8 * ((l >> 3) & 1);
        ldsm4(sK + (kr * SS + c) * 2, b0, b1, b2, b3);
        mma16816(s[nb], qa[kk][0], qa[kk][1], qa[kk][2], qa[kk][3], b0, b1);
        mma16816(s[nb + 1], qa[kk][0], qa[kk][1], qa[kk][2], qa[kk][3], b2, b3);
      }
    }
    float mxa = -INFINITY, mxb = -INFINITY;
#pragma unroll
    for (int nb = 0; nb < 8; nb++) {
#pragma unroll
      for (int u = 0; u < 2; u++) {
        const int kidx = k0 + nb * 8 + 2 * t + u;
        s[nb][u] = (kidx <= qa_i && kidx < kmax) ? s[nb][u] * sl2 : -INFINITY;
        s[nb][2 + u] = (kidx <= qb_i && kidx < kmax) ? s[nb][2 + u] * sl2 : -INFINITY;
        mxa = fmaxf(mxa, s[nb][u]);
        mxb = fmaxf(mxb, s[nb][2 + u]);
      }
    }
    mxa = fmaxf(mxa, __shfl_xor_sync(~0u, mxa, 1)), mxa = fmaxf(mxa, __shfl_xor_sync(~0u, mxa, 2));
    mxb = fmaxf(mxb, __shfl_xor_sync(~0u, mxb, 1)), mxb = fmaxf(mxb, __shfl_xor_sync(~0u, mxb, 2));
    const float na = fmaxf(ma, mxa), nb_ = fmaxf(mb, mxb);
    const float ca = na == -INFINITY ? 1.f : exp2f(ma - na), cb = nb_ == -INFINITY ? 1.f : exp2f(mb - nb_);
    ma = na, mb = nb_;
    float sa = 0.f, sb = 0.f;
#pragma unroll
    for (int nb = 0; nb < 8; nb++) {
#pragma unroll
      for (int u = 0; u < 2; u++) {
        s[nb][u] = s[nb][u] == -INFINITY ? 0.f : exp2f(s[nb][u] - na);
        s[nb][2 + u] = s[nb][2 + u] == -INFINITY ? 0.f : exp2f(s[nb][2 + u] - nb_);
        sa += s[nb][u], sb += s[nb][2 + u];
      }
    }
    sa += __shfl_xor_sync(~0u, sa, 1), sa += __shfl_xor_sync(~0u, sa, 2);
    sb += __shfl_xor_sync(~0u, sb, 1), sb += __shfl_xor_sync(~0u, sb, 2);
    la = la * ca + sa, lb = lb * cb + sb;
#pragma unroll
    for (int nd = 0; nd < 16; nd++) o[nd][0] *= ca, o[nd][1] *= ca, o[nd][2] *= cb, o[nd][3] *= cb;
#pragma unroll
    for (int j = 0; j < 4; j++) {  // 16 keys per k-step: score n-blocks 2j, 2j+1 are the A fragment
      const uint32_t a0 = pack2(s[2 * j][0], s[2 * j][1]), a1 = pack2(s[2 * j][2], s[2 * j][3]);
      const uint32_t a2 = pack2(s[2 * j + 1][0], s[2 * j + 1][1]), a3 = pack2(s[2 * j + 1][2], s[2 * j + 1][3]);
#pragma unroll
      for (int nd = 0; nd < 16; nd += 2) {
        uint32_t b0, b1, b2, b3;
        const int kr = 16 * j + (l & 7) + 8 * ((l >> 3) & 1), c = nd * 8 + 8 * (l >> 4);
        ldsm4t(sV + (kr * SS + c) * 2, b0, b1, b2, b3);
        mma16816(o[nd], a0, a1, a2, a3, b0, b1);
        mma16816(o[nd + 1], a0, a1, a2, a3, b2, b3);
      }
    }
  }
  const int ra = w * 16 + g, rb = ra + 8;
  const float ia = la > 0.f ? 1.f / la : 0.f, ib = lb > 0.f ? 1.f / lb : 0.f;
#pragma unroll
  for (int nd = 0; nd < 16; nd++) {
    const int c = h * 128 + nd * 8 + 2 * t;
    if (ra < nq) *(__nv_bfloat162*)(out + (size_t)(q0 + ra) * ldo + c) = __floats2bfloat162_rn(o[nd][0] * ia, o[nd][1] * ia);
    if (rb < nq) *(__nv_bfloat162*)(out + (size_t)(q0 + rb) * ldo + c) = __floats2bfloat162_rn(o[nd][2] * ib, o[nd][3] * ib);
  }
}

// ------------------------------------------------------------------------------------------- fused bf16-residual path
__global__ void k_embed16(const int* tok, const bf16* E, int H, bf16* x) {
  const int r = blockIdx.x;
  const int4* e = (const int4*)(E + (size_t)tok[r] * H);
  int4* o = (int4*)(x + (size_t)r * H);
  for (int i = threadIdx.x; i < H / 8; i += blockDim.x) o[i] = e[i];
}
// RMSNorm of a bf16 row -> bf16 (bf16 path) or FP8 + per-row scale (q8 path, fused quantisation). H <= 8192.
template <bool Q8>
__global__ void __launch_bounds__(256) k_rmsnorm16(const bf16* x, const bf16* w, int H, float eps, bf16* y, fp8* q, float* qs) {
  __shared__ float red[8];
  __shared__ float buf[8192];
  const int r = blockIdx.x;
  const bf16* xr = x + (size_t)r * H;
  float ss = 0.f;
  for (int i = threadIdx.x; i < H; i += 256) {
    const float v = bf(xr[i]);
    buf[i] = v;
    ss += v * v;
  }
  const float inv = rsqrtf(block_sum<256>(ss, red) / H + eps);
  float a = 0.f;
  for (int i = threadIdx.x; i < H; i += 256) {
    const float v = bf(__float2bfloat16(buf[i] * inv * bf(w[i])));  // the reference's bf16 norm output
    buf[i] = v;
    a = fmaxf(a, fabsf(v));
  }
  if (!Q8) {
    for (int i = threadIdx.x; i < H; i += 256) y[(size_t)r * H + i] = __float2bfloat16(buf[i]);
    return;
  }
  const float amax = block_max<256>(a, red);
  const float sc = amax > 0.f ? amax / 448.f : 1.f, is = 1.f / sc;
  for (int i = threadIdx.x; i < H; i += 256) q[(size_t)r * H + i] = fp8(buf[i] * is);
  if (threadIdx.x == 0) qs[r] = sc;
}
// silu(gate) * up -> bf16 row in shared memory -> FP8 + per-row scale. Dynamic smem: I bf16.
__global__ void __launch_bounds__(256) k_silu_q8(const bf16* gu, int I, fp8* q, float* qs) {
  extern __shared__ __align__(16) bf16 sb[];
  __shared__ float red[8];
  const int r = blockIdx.x;
  const bf16* gr = gu + (size_t)r * 2 * I;
  float a = 0.f;
  for (int i = threadIdx.x; i < I; i += 256) {
    const float gv = bf(gr[i]), uv = bf(gr[I + i]);
    const bf16 v = __float2bfloat16(bf(__float2bfloat16(gv / (1.f + __expf(-gv)))) * uv);
    sb[i] = v;
    a = fmaxf(a, fabsf(bf(v)));
  }
  const float amax = block_max<256>(a, red);
  const float sc = amax > 0.f ? amax / 448.f : 1.f, is = 1.f / sc;
  for (int i = threadIdx.x; i < I; i += 256) q[(size_t)r * I + i] = fp8(bf(sb[i]) * is);
  if (threadIdx.x == 0) qs[r] = sc;
}
__global__ void k_add16(bf16* x, const bf16* y, size_t n) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) x[i] = __float2bfloat16(bf(x[i]) + bf(y[i]));
}
__global__ void __launch_bounds__(256) k_pool16(const bf16* x, const int* last, const bf16* w, int H, float eps, float* out) {
  __shared__ float red[8];
  const int s = blockIdx.x;
  const bf16* xr = x + (size_t)last[s] * H;
  float ss = 0.f;
  for (int i = threadIdx.x; i < H; i += 256) ss += bf(xr[i]) * bf(xr[i]);
  const float inv = rsqrtf(block_sum<256>(ss, red) / H + eps);
  float n2 = 0.f;
  for (int i = threadIdx.x; i < H; i += 256) {
    const float y = bf(__float2bfloat16(bf(xr[i]) * inv * bf(w[i])));
    out[(size_t)s * H + i] = y;
    n2 += y * y;
  }
  const float in = rsqrtf(fmaxf(block_sum<256>(n2, red), 1e-24f));
  for (int i = threadIdx.x; i < H; i += 256) out[(size_t)s * H + i] *= in;
}
}  // namespace emb
using namespace emb;

static std::string slurp(const std::string& p) {
  std::ifstream f(p);
  if (!f) DIE("cannot read %s", p.c_str());
  std::stringstream ss;
  ss << f.rdbuf();
  return ss.str();
}

static float amax_dev(const bf16* x, size_t n, float* scratch, cudaStream_t st) {
  CK(cudaMemsetAsync(scratch, 0, 4, st));
  k_amax<<<std::min<size_t>(1024, cdiv((int)std::min<size_t>(n, 1u << 30), 256)), 256, 0, st>>>(x, n, scratch);
  float h = 0.f;
  CK(cudaMemcpyAsync(&h, scratch, 4, cudaMemcpyDeviceToHost, st));
  CK(cudaStreamSynchronize(st));
  return h;
}

void EmbModel::make_linear(EmbLinear& l, const std::vector<const STensor*>& parts) {
  l.K = (int)parts[0]->shape[1];
  l.N = 0;
  for (auto* p : parts) {
    if (p->dtype != "BF16" || p->shape[1] != l.K) DIE("linear part: dtype %s K %lld", p->dtype.c_str(), (long long)p->shape[1]);
    l.N += (int)p->shape[0];
  }
  bf16* w = dalloc<bf16>((size_t)l.N * l.K);
  size_t off = 0;
  for (auto* p : parts) {
    CK(cudaMemcpy((uint8_t*)w + off, p->data, p->bytes, cudaMemcpyHostToDevice));  // stream 0 (CLAUDE.md: load on stream 0)
    off += p->bytes;
  }
  l.mode = quant == "q8" ? 1 : quant == "q4" ? 2 : 0;
  if (l.mode == 0) {
    l.w = w;
    l.bytes = (size_t)l.N * l.K * 2;
    return;
  }
  if (l.mode == 1) {
    l.f8.N = l.N, l.f8.K = l.K;
    l.f8.q = dalloc<fp8>((size_t)l.N * l.K);
    l.f8.scale = dalloc<float>(l.N);
    k_quant8_rows<<<l.N, 256>>>(w, l.K, l.f8.q, l.f8.scale);
    l.bytes = (size_t)l.N * l.K + (size_t)l.N * 4;
  } else {
    const float a = amax_dev(w, (size_t)l.N * l.K, amax_, 0);
    const float g = a > 0.f ? 448.f * 6.f / a : 1.f;
    l.f4.N = l.N, l.f4.K = l.K;
    l.f4.q = dalloc<uint8_t>((size_t)l.N * l.K / 2);
    const size_t sfb = sf_bytes(l.N, l.K);
    l.f4.sf = dalloc<uint8_t>(sfb);
    CK(cudaMemset(l.f4.sf, 0, sfb));
    l.f4.alpha_w = 1.f / g;
    const size_t nb = (size_t)l.N * (l.K / 16);
    k_quant4<<<(unsigned)((nb + 255) / 256), 256>>>(w, l.N, l.K, g, l.f4.q, l.f4.sf);
    l.bytes = (size_t)l.N * l.K / 2 + sfb + 4;
  }
  CK(cudaDeviceSynchronize());
  CK(cudaFree(w));
}

void EmbModel::load(const std::string& dir, const std::string& q, int max_rows) {
  quant = q;
  if (q != "bf16" && q != "q8" && q != "q4") DIE("quant must be bf16, q8 or q4 (got %s)", q.c_str());
  max_rows_ = max_rows;
  CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
  JVal cfg = JParse(slurp(dir + "/config.json")).parse();
  const JVal& tc = cfg.has("text_config") ? cfg["text_config"] : cfg;
  hidden = (int)tc["hidden_size"].i();
  layers = (int)tc["num_hidden_layers"].i();
  hq = (int)tc["num_attention_heads"].i();
  hkv = (int)tc["num_key_value_heads"].i();
  hd = (int)tc["head_dim"].i(hidden / hq);
  inter = (int)tc["intermediate_size"].i();
  vocab = (int)tc["vocab_size"].i();
  max_pos = (int)tc["max_position_embeddings"].i();
  eps = (float)tc["rms_norm_eps"].f(1e-6);
  theta = (float)tc["rope_theta"].f(0);
  if (theta == 0.f && tc.has("rope_scaling")) theta = (float)tc["rope_scaling"]["rope_theta"].f(0);
  if (theta == 0.f && tc.has("rope_parameters")) theta = (float)tc["rope_parameters"]["rope_theta"].f(0);
  if (theta == 0.f) theta = 1e6f;
  if (hd != 128) DIE("head_dim %d: only 128 is implemented", hd);
  // safetensors: every *.safetensors in the directory
  SafeTensors sts;
  {
    DIR* d = opendir(dir.c_str());
    if (!d) DIE("opendir %s", dir.c_str());
    std::vector<std::string> files;
    while (dirent* e = readdir(d)) {
      std::string n = e->d_name;
      if (n.size() > 12 && n.substr(n.size() - 12) == ".safetensors") files.push_back(dir + "/" + n);
    }
    closedir(d);
    std::sort(files.begin(), files.end());
    for (auto& f : files) sts.open(f);
  }
  std::string pre;
  for (const char* p : {"", "model.", "model.language_model.", "language_model.model."})
    if (sts.has(std::string(p) + "embed_tokens.weight")) { pre = p; break; }
  if (!sts.has(pre + "embed_tokens.weight")) DIE("no embed_tokens.weight in %s", dir.c_str());
  amax_ = dalloc<float>(1);
  auto up = [&](const std::string& k) {
    const STensor& s = sts.get(pre + k);
    if (s.dtype != "BF16") DIE("%s: dtype %s", k.c_str(), s.dtype.c_str());
    bf16* p = dalloc<bf16>(s.bytes / 2);
    CK(cudaMemcpy(p, s.data, s.bytes, cudaMemcpyHostToDevice));
    weight_bytes += s.bytes;
    return p;
  };
  embed_ = up("embed_tokens.weight");
  norm_ = up("norm.weight");
  L.resize(layers);
  for (int i = 0; i < layers; i++) {
    const std::string p = "layers." + std::to_string(i) + ".";
    EmbLayer& y = L[i];
    y.ln1 = up(p + "input_layernorm.weight");
    y.ln2 = up(p + "post_attention_layernorm.weight");
    y.qn = up(p + "self_attn.q_norm.weight");
    y.kn = up(p + "self_attn.k_norm.weight");
    auto g = [&](const std::string& k) { return &sts.get(pre + p + k); };
    make_linear(y.qkv, {g("self_attn.q_proj.weight"), g("self_attn.k_proj.weight"), g("self_attn.v_proj.weight")});
    make_linear(y.o, {g("self_attn.o_proj.weight")});
    make_linear(y.gu, {g("mlp.gate_proj.weight"), g("mlp.up_proj.weight")});
    make_linear(y.down, {g("mlp.down_proj.weight")});
    for (EmbLinear* l : {&y.qkv, &y.o, &y.gu, &y.down}) linear_bytes += l->bytes;
  }
  weight_bytes += linear_bytes;
  // scratch
  const int R = max_rows, Rp = cdiv(R, 128) * 128;
  const int wqkv = (hq + 2 * hkv) * hd, maxk = std::max({hidden, hq * hd, inter});
  x16_ = dalloc<bf16>((size_t)R * hidden);
  if (quant != "q8") h_ = dalloc<bf16>((size_t)R * std::max(hidden, hq * hd));  // q8: the norms write FP8 directly
  att_ = dalloc<bf16>((size_t)R * hq * hd);
  big_ = dalloc<bf16>((size_t)R * std::max(wqkv, 2 * inter));
  if (quant != "q8") act_ = dalloc<bf16>((size_t)R * inter);  // q8: silu writes FP8 directly
  y_ = dalloc<bf16>((size_t)R * hidden);
  if (quant == "q8") {
    q8_ = dalloc<fp8>((size_t)R * maxk);
    s8_ = dalloc<float>(R);
  }
  if (quant == "q4") {
    q4_ = dalloc<uint8_t>((size_t)Rp * maxk / 2);
    sf4_ = dalloc<uint8_t>(sf_bytes(Rp, maxk));
    CK(cudaMemset(sf4_, 0, sf_bytes(Rp, maxk)));
  }
  d_tok_ = dalloc<int>(R);
  d_pos_ = dalloc<int>(R);
  d_tiles_ = dalloc<int>((size_t)4 * (R / TQ + R));
  d_last_ = dalloc<int>(R);
  d_out_ = dalloc<float>((size_t)R * hidden);
  gemm_init(64 << 20);
  CK(cudaDeviceSynchronize());
  fprintf(stderr, "emb: %s quant %s: %d layers, hidden %d, heads %d/%d, inter %d, rope %.0f, max_pos %d; weights %.2f GB "
                  "(linear %.2f GB); device total %.2f GB; max_rows %d\n",
          dir.c_str(), quant.c_str(), layers, hidden, hq, hkv, inter, theta, max_pos, weight_bytes / 1e9,
          linear_bytes / 1e9, DevMem::total() / 1e9, max_rows);
}

// GEMMs run in slices of at most EMB_GEMM_ROWS rows (2048): at 16k rows the gate|up GEMM (N 19456) fell to 51 TFLOPS
// (fp8) against 149 at 2048 rows (gemm_test, 2026-11-26). C (optional) is a residual added in the epilogue (may alias D).
void EmbModel::linear(const EmbLinear& l, const bf16* x, int M, bf16* out, const bf16* C, bool x_is_q8) {
  static const int CH = std::max(128, env_int("EMB_GEMM_ROWS", 2048) / 128 * 128);
  if (l.mode == 0) {
    for (int m0 = 0; m0 < M; m0 += CH)
      gemm_bf16(x + (size_t)m0 * l.K, l.w, out + (size_t)m0 * l.N, std::min(CH, M - m0), l.N, l.K, st);
    if (C) {
      const size_t n = (size_t)M * l.N;
      k_add16<<<(unsigned)((n + 255) / 256), 256, 0, st>>>((bf16*)C, out, n);  // bf16 path: out is scratch, C the residual
    }
  } else if (l.mode == 1) {
    if (!x_is_q8) k_quant8_rows<<<M, 256, 0, st>>>(x, l.K, q8_, s8_);
    for (int m0 = 0; m0 < M; m0 += CH) {
      Fp8Act a;
      a.q = q8_ + (size_t)m0 * l.K, a.scale = s8_ + m0;
      bf16* D = C ? (bf16*)C + (size_t)m0 * l.N : out + (size_t)m0 * l.N;
      gemm_fp8(a, l.f8, D, C ? C + (size_t)m0 * l.N : nullptr, std::min(CH, M - m0), st);
    }
  } else {
    const float am = amax_dev(x, (size_t)M * l.K, amax_, st);  // dynamic per-call global scale (one sync per linear)
    const float g = am > 0.f ? 448.f * 6.f / am : 1.f;
    const size_t nb = (size_t)M * (l.K / 16);
    k_quant4<<<(unsigned)((nb + 255) / 256), 256, 0, st>>>(x, M, l.K, g, q4_, sf4_);
    for (int m0 = 0; m0 < M; m0 += CH) {
      Fp4Act a;
      a.q = q4_ + (size_t)m0 * l.K / 2, a.sf = sf4_ + (size_t)(m0 / 128) * cdiv(l.K, 64) * 512, a.gin = g;
      gemm_fp4(a, l.f4, out + (size_t)m0 * l.N, nullptr, std::min(CH, M - m0), st);
    }
    if (C) {
      const size_t n = (size_t)M * l.N;
      k_add16<<<(unsigned)((n + 255) / 256), 256, 0, st>>>((bf16*)C, out, n);
    }
  }
}

void EmbModel::embed(const std::vector<std::vector<int>>& seqs, std::vector<float>& out) {
  const int S = (int)seqs.size();
  out.assign((size_t)S * hidden, 0.f);
  std::vector<int> tok, pos, tiles, last;
  static bool attr = false;
  const int smem = 3 * TQ * SS * 2;
  if (!attr) {
    CK(cudaFuncSetAttribute(k_attn_tc, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    attr = true;
  }
  const bool q8 = quant == "q8";
  int done = 0;
  while (done < S) {  // passes of whole sequences up to max_rows rows
    tok.clear(), pos.clear(), tiles.clear(), last.clear();
    int s1 = done;
    while (s1 < S) {
      const int n = std::min((int)seqs[s1].size(), max_rows_);
      if (!tok.empty() && (int)tok.size() + n > max_rows_) break;
      const int r0 = (int)tok.size();
      for (int i = 0; i < n; i++) {
        tok.push_back(std::min(std::max(seqs[s1][i], 0), vocab - 1));
        pos.push_back(i);
      }
      for (int q0 = 0; q0 < n; q0 += TQ) tiles.insert(tiles.end(), {r0 + q0, std::min(TQ, n - q0), r0, r0 + n});
      last.push_back(r0 + std::max(n, 1) - 1);
      s1++;
    }
    const int M = (int)tok.size(), nt = (int)tiles.size() / 4, ns = s1 - done;
    if (M == 0) {
      done = s1;
      continue;
    }
    CK(cudaMemcpyAsync(d_tok_, tok.data(), M * 4, cudaMemcpyHostToDevice, st));
    CK(cudaMemcpyAsync(d_pos_, pos.data(), M * 4, cudaMemcpyHostToDevice, st));
    CK(cudaMemcpyAsync(d_tiles_, tiles.data(), tiles.size() * 4, cudaMemcpyHostToDevice, st));
    CK(cudaMemcpyAsync(d_last_, last.data(), ns * 4, cudaMemcpyHostToDevice, st));
    k_embed16<<<M, 256, 0, st>>>(d_tok_, embed_, hidden, x16_);
    const int wqkv = (hq + 2 * hkv) * hd;
    for (int i = 0; i < layers; i++) {
      EmbLayer& y = L[i];
      if (q8) k_rmsnorm16<true><<<M, 256, 0, st>>>(x16_, y.ln1, hidden, eps, nullptr, q8_, s8_);
      else k_rmsnorm16<false><<<M, 256, 0, st>>>(x16_, y.ln1, hidden, eps, h_, nullptr, nullptr);
      linear(y.qkv, h_, M, big_, nullptr, q8);
      k_qknorm_rope<<<dim3(M, hq + hkv), 128, 0, st>>>(big_, wqkv, hq, hkv, y.qn, y.kn, d_pos_, theta, eps);
      k_attn_tc<<<dim3(nt, hq), 128, smem, st>>>(big_, wqkv, hq, hkv, d_tiles_, att_, hq * hd);
      linear(y.o, att_, M, y_, x16_, false);  // x += o_proj(att)
      if (q8) k_rmsnorm16<true><<<M, 256, 0, st>>>(x16_, y.ln2, hidden, eps, nullptr, q8_, s8_);
      else k_rmsnorm16<false><<<M, 256, 0, st>>>(x16_, y.ln2, hidden, eps, h_, nullptr, nullptr);
      linear(y.gu, h_, M, big_, nullptr, q8);
      if (q8) {
        k_silu_q8<<<M, 256, inter * 2, st>>>(big_, inter, q8_, s8_);
      } else {
        const size_t ni = (size_t)M * inter;
        k_silu_mul<<<(unsigned)((ni + 255) / 256), 256, 0, st>>>(big_, inter, act_, ni);
      }
      linear(y.down, act_, M, y_, x16_, q8);  // x += down(act)
    }
    k_pool16<<<ns, 256, 0, st>>>(x16_, d_last_, norm_, hidden, eps, d_out_);
    CK(cudaMemcpyAsync(out.data() + (size_t)done * hidden, d_out_, (size_t)ns * hidden * 4, cudaMemcpyDeviceToHost, st));
    CK(cudaStreamSynchronize(st));
    CK(cudaGetLastError());
    done = s1;
  }
}

// Qwen3.8-Flash-Next kernels (see fn_kernels.h). Rounding follows the bf16 reference op by op (rbf = round via bf16).
#include "fn_kernels.h"

#include "quant.cuh"

namespace {
__device__ __forceinline__ float bf(bf16 v) { return __bfloat162float(v); }
__device__ __forceinline__ float rbf(float v) { return __bfloat162float(__float2bfloat16(v)); }
__device__ __forceinline__ float silu(float x) { return x / (1.f + __expf(-x)); }
__device__ __forceinline__ float sigm(float x) { return 1.f / (1.f + __expf(-x)); }

template <int NT>
__device__ __forceinline__ float bsum(float v, float* red) {
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(~0u, v, o);
  if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
  __syncthreads();
  float r = 0.f;
#pragma unroll
  for (int i = 0; i < NT / 32; i++) r += red[i];
  __syncthreads();
  return r;
}

// ------------------------------------------------------------------------------------------------ embed / HC
__global__ void fn_embed_kernel(const int* tok, const bf16* E, bf16* hs) {
  int r = blockIdx.x;
  int t = tok[r];
  if (t < 0 || t >= VOCAB) t = 0;  // image rows (ids >= vocab): overwritten from the request's embeddings
  const int4* src = (const int4*)(E + (size_t)t * HID);
  int4* dst = (int4*)(hs + (size_t)r * HCW);
  for (int i = threadIdx.x; i < HID / 8; i += blockDim.x) {
    int4 v = src[i];
#pragma unroll
    for (int s = 0; s < HC; s++) dst[s * (HID / 8) + i] = v;
  }
}

constexpr int NT = 256, PER = HID / NT;  // 10 elements per thread per stream
__global__ void __launch_bounds__(NT) hc_norm_kernel(const bf16* hs, const float* w, bf16* nrm) {
  __shared__ float red[NT / 32];
  int r = blockIdx.x, s = blockIdx.y, t = threadIdx.x;  // one CTA per (row, stream)
  const bf16* x = hs + (size_t)r * HCW + s * HID;
  bf16* y = nrm + (size_t)r * HCW + s * HID;
  float v[PER], ss = 0.f;
#pragma unroll
  for (int i = 0; i < PER; i++) {
    v[i] = bf(x[t + i * NT]);
    ss += v[i] * v[i];
  }
  float inv = rsqrtf(bsum<NT>(ss, red) / HID + 1e-6f);
#pragma unroll
  for (int i = 0; i < PER; i++) {
    int c = t + i * NT;
    y[c] = __float2bfloat16(v[i] * inv * (1.f + w[s * HID + c]));
  }
}

__global__ void hc_mid_kernel(const bf16* dn, int M, bf16* u) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= M * HC_LR) return;
  int r = i / HC_LR, j = i % HC_LR;
  u[i] = __float2bfloat16(silu(rbf(bf(dn[(size_t)r * HC_DN + j]) * 0.25f)));
}

// grid (row, 10 column chunks of 256): thread = column; warp w quantizes the 32-block w of its chunk
__global__ void __launch_bounds__(NT) hc_mix_kernel(const bf16* nrm, const bf16* up, const bf16* dn, bf16* mixed,
                                                    fp8* q, uint8_t* sf, float* inj, int nkt) {
  int r = blockIdx.x, c = blockIdx.y * NT + threadIdx.x, t = threadIdx.x;
  const bf16* n = nrm + (size_t)r * HCW;
  const bf16* u = up + (size_t)r * HCW;
  float acc = 0.f;
#pragma unroll
  for (int s = 0; s < HC; s++) acc += rbf(rbf(sigm(bf(u[s * HID + c]))) * bf(n[s * HID + c]));
  float m = rbf(acc * 0.25f);
  mixed[(size_t)r * HID + c] = __float2bfloat16(m);
  if (inj && blockIdx.y == 0 && t < HC) inj[r * HC + t] = 2.f * rbf(sigm(rbf(bf(dn[(size_t)r * HC_DN + HC_LR + t]) * 0.25f)));
  if (!q) return;
  float a = fabsf(m);
  for (int o = 16; o; o >>= 1) a = fmaxf(a, __shfl_xor_sync(~0u, a, o));
  uint8_t b = mx_exp_byte(a);
  q[(size_t)r * HID + c] = fp8(m * mx_inv_scale(b));
  if ((t & 31) == 0) sf[sf32_off(r, c >> 5, nkt)] = b;
}

__global__ void __launch_bounds__(NT) hc_inject_kernel(bf16* hs, const bf16* out, const float* inj) {
  int r = blockIdx.x, c = blockIdx.y * NT + threadIdx.x;
  bf16* h = hs + (size_t)r * HCW;
  float ov = bf(out[(size_t)r * HID + c]);
#pragma unroll
  for (int s = 0; s < HC; s++) h[s * HID + c] = __float2bfloat16(bf(h[s * HID + c]) + rbf(ov * inj[r * HC + s]));
}

// pf082s (22 Dec; HC_FUSE): hc_inject followed by the next sublayer's hc_norm in one pass. One CTA per (row, stream) as
// hc_norm; thread t owns columns t + i * NT as hc_norm does, adds the injection exactly as hc_inject (bf16 store), then
// squares the stored bf16 value in the same order: hs and nrm come out bit-identical to the two kernels, and hs is read
// once instead of twice.
__global__ void __launch_bounds__(NT) hc_inject_norm_kernel(bf16* hs, const bf16* out, const float* inj, const float* w,
                                                            bf16* nrm) {
  __shared__ float red[NT / 32];
  int r = blockIdx.x, s = blockIdx.y, t = threadIdx.x;
  bf16* x = hs + (size_t)r * HCW + s * HID;
  bf16* y = nrm + (size_t)r * HCW + s * HID;
  const bf16* o = out + (size_t)r * HID;
  const float g = inj[r * HC + s];
  float v[PER], ss = 0.f;
#pragma unroll
  for (int i = 0; i < PER; i++) {
    const int c = t + i * NT;
    const bf16 h = __float2bfloat16(bf(x[c]) + rbf(bf(o[c]) * g));
    x[c] = h;
    v[i] = bf(h);
    ss += v[i] * v[i];
  }
  float inv = rsqrtf(bsum<NT>(ss, red) / HID + 1e-6f);
#pragma unroll
  for (int i = 0; i < PER; i++) {
    int c = t + i * NT;
    y[c] = __float2bfloat16(v[i] * inv * (1.f + w[s * HID + c]));
  }
}

// warp per 32-block
__global__ void quant_mx8_kernel(const bf16* x, int ldx, int K, fp8* q, uint8_t* sf, int nkt) {
  int r = blockIdx.y, kb = blockIdx.x * (blockDim.x / 32) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  if (kb >= K / 32) return;
  float v = bf(x[(size_t)r * ldx + kb * 32 + lane]), a = fabsf(v);
  for (int o = 16; o; o >>= 1) a = fmaxf(a, __shfl_xor_sync(~0u, a, o));
  uint8_t b = mx_exp_byte(a);
  q[(size_t)r * K + kb * 32 + lane] = fp8(v * mx_inv_scale(b));
  if (lane == 0) sf[sf32_off(r, kb, nkt)] = b;
}
__global__ void silu_mul_mx8_kernel(const bf16* gu, int I, fp8* q, uint8_t* sf, int nkt) {
  int r = blockIdx.y, kb = blockIdx.x * (blockDim.x / 32) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  if (kb >= I / 32) return;
  int c = kb * 32 + lane;
  float v = rbf(rbf(silu(bf(gu[(size_t)r * 2 * I + c]))) * bf(gu[(size_t)r * 2 * I + I + c])), a = fabsf(v);
  for (int o = 16; o; o >>= 1) a = fmaxf(a, __shfl_xor_sync(~0u, a, o));
  uint8_t b = mx_exp_byte(a);
  q[(size_t)r * I + c] = fp8(v * mx_inv_scale(b));
  if (lane == 0) sf[sf32_off(r, kb, nkt)] = b;
}

// ------------------------------------------------------------------------------------------------ MoE
__global__ void __launch_bounds__(128) moe_route_kernel(const bf16* logits, int* ids, float* w, float* sg, int* cnt) {
  __shared__ float rv[4];
  __shared__ int ri[4];
  __shared__ float red[4];
  int r = blockIdx.x, t = threadIdx.x;
  const bf16* lg = logits + (size_t)r * ROUTER_N;
  constexpr int NV = NEXP / 128;
  float v[NV];
  float mx = -INFINITY;
#pragma unroll
  for (int i = 0; i < NV; i++) v[i] = bf(lg[t + i * 128]), mx = fmaxf(mx, v[i]);
  for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(~0u, mx, o));
  if ((t & 31) == 0) red[t >> 5] = mx;
  __syncthreads();
  mx = fmaxf(fmaxf(red[0], red[1]), fmaxf(red[2], red[3]));
  __syncthreads();
  float se = 0.f;
#pragma unroll
  for (int i = 0; i < NV; i++) v[i] = __expf(v[i] - mx), se += v[i];
  se = bsum<128>(se, red);
#pragma unroll
  for (int i = 0; i < NV; i++) v[i] /= se;
  float tv[TOPK];
  int ti[TOPK];
  float tsum = 0.f;
  for (int k = 0; k < TOPK; k++) {
    float bv = -1.f;
    int bi = 1 << 30;
#pragma unroll
    for (int i = 0; i < NV; i++)
      if (v[i] > bv) bv = v[i], bi = t + i * 128;
    for (int o = 16; o; o >>= 1) {
      float ov = __shfl_xor_sync(~0u, bv, o);
      int oi = __shfl_xor_sync(~0u, bi, o);
      if (ov > bv || (ov == bv && oi < bi)) bv = ov, bi = oi;
    }
    if ((t & 31) == 0) rv[t >> 5] = bv, ri[t >> 5] = bi;
    __syncthreads();
    bv = rv[0], bi = ri[0];
    for (int j = 1; j < 4; j++)
      if (rv[j] > bv || (rv[j] == bv && ri[j] < bi)) bv = rv[j], bi = ri[j];
    __syncthreads();
    tv[k] = bv;
    ti[k] = bi;
    tsum += bv;
    if ((bi & 127) == t) v[bi >> 7] = -2.f;
  }
  if (t < TOPK) {
    ids[r * TOPK + t] = ti[t];
    w[r * TOPK + t] = rbf(tv[t] / tsum);
    atomicAdd(&cnt[ti[t]], 1);
  }
  if (t == 0) sg[r] = rbf(sigm(bf(lg[NEXP])));
}

__global__ void __launch_bounds__(NEXP) moe_offsets_kernel(const int* cnt, int* offs, long long* sfo13, long long* sfo2,
                                                          int* cur) {
  __shared__ int sc[NEXP], sa[NEXP];
  int e = threadIdx.x;
  int c = cnt[e];
  sc[e] = c;
  sa[e] = cdiv(c, 128);
  cur[e] = 0;
  __syncthreads();
  // Hillis-Steele inclusive scans (512 is small)
  for (int o = 1; o < NEXP; o <<= 1) {
    int a = e >= o ? sc[e - o] : 0, b = e >= o ? sa[e - o] : 0;
    __syncthreads();
    sc[e] += a;
    sa[e] += b;
    __syncthreads();
  }
  int ex = sc[e] - c, ea = sa[e] - cdiv(c, 128);
  offs[e] = ex;
  sfo13[e] = (long long)ea * cdiv(HID / 16, 4) * 512;
  sfo2[e] = (long long)ea * cdiv(MOE_I / 16, 4) * 512;
  if (e == NEXP - 1) {
    offs[NEXP] = sc[e];
    sfo13[NEXP] = (long long)sa[e] * cdiv(HID / 16, 4) * 512;
    sfo2[NEXP] = (long long)sa[e] * cdiv(MOE_I / 16, 4) * 512;
  }
}

__global__ void __launch_bounds__(HID / 16) moe_gather_kernel(const bf16* x, const int* ids, const int* offs, int* cur,
                                                             const float* gin13, uint8_t* aq, uint8_t* sfa,
                                                             const long long* sfo13, int* perm, int* rowexp, int e0,
                                                             int e1) {
  __shared__ int s_local;
  int a = blockIdx.x, tok = a / TOPK, t = threadIdx.x;
  int e = ids[a];
  if (e < e0 || e >= e1) return;
  if (t == 0) s_local = atomicAdd(&cur[e], 1);
  __syncthreads();
  int local = s_local, row = offs[e] + local;
  if (t == 0) {
    perm[a] = row;
    rowexp[row] = e;
  }
  float v[16];
  const bf16* xr = x + (size_t)tok * HID + t * 16;
#pragma unroll
  for (int i = 0; i < 16; i++) v[i] = bf(xr[i]);
  quant_fp4_block(v, gin13[e], aq + (size_t)row * (HID / 2) + t * 8, sfa + sfo13[e] + sf_off(local, t, cdiv(HID / 16, 4)));
}

__global__ void __launch_bounds__(MOE_I / 16) moe_act_kernel(const bf16* g1, const int* rowexp, const int* offs,
                                                            const float* gin2, uint8_t* aq, uint8_t* sfa,
                                                            const long long* sfo2, int e0, int e1) {
  int row = blockIdx.x, t = threadIdx.x;
  if (row < offs[e0] || row >= offs[e1]) return;
  int e = rowexp[row], local = row - offs[e];
  const bf16* g = g1 + (size_t)row * 2 * MOE_I;
  float v[16];
#pragma unroll
  for (int i = 0; i < 16; i++) {
    int c = t * 16 + i;
    v[i] = rbf(rbf(silu(bf(g[c]))) * bf(g[MOE_I + c]));
  }
  quant_fp4_block(v, gin2[e], aq + (size_t)row * (MOE_I / 2) + t * 8, sfa + sfo2[e] + sf_off(local, t, cdiv(MOE_I / 16, 4)));
}

__global__ void __launch_bounds__(NT) moe_combine_kernel(const bf16* Y, const int* perm, const float* w, const bf16* S,
                                                        const float* sg, const int* ids, int e0, int e1, bf16* out) {
  int r = blockIdx.x;
  __shared__ int p[TOPK];
  __shared__ float ww[TOPK];
  if (threadIdx.x < TOPK) {
    int e = ids[r * TOPK + threadIdx.x];
    bool loc = e >= e0 && e < e1;
    p[threadIdx.x] = loc ? perm[r * TOPK + threadIdx.x] : 0;
    ww[threadIdx.x] = loc ? w[r * TOPK + threadIdx.x] : 0.f;
  }
  __syncthreads();
  float g = sg[r];
  for (int c = threadIdx.x; c < HID; c += NT) {
    float acc = 0.f;
#pragma unroll
    for (int k = 0; k < TOPK; k++)
      if (ww[k] != 0.f) acc += ww[k] * bf(Y[(size_t)p[k] * HID + c]);
    float sh = S ? rbf(g * bf(S[(size_t)r * HID + c])) : 0.f;
    out[(size_t)r * HID + c] = __float2bfloat16(rbf(acc) + sh);
  }
}

// ------------------------------------------------------------------------------------------------ W4A16 experts (MTP)
// One warp per output row, 8 rows per block; x row (or act(g1) row) staged in shared memory as fp32.
template <int K, bool ACT>
__global__ void __launch_bounds__(256) w4a16_expert_kernel(const bf16* x, int ldx, const int* ids, const uint8_t* w,
                                                          const uint8_t* sf, const float* ws, int N, bf16* y) {
  __shared__ float xs[K];
  __shared__ float lut[16];
  const int a = blockIdx.y, e = ids[a];
  if (threadIdx.x < 16) {
    const float L[16] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f, -0.f, -.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f};
    lut[threadIdx.x] = L[threadIdx.x];
  }
  const bf16* xr = ACT ? x + (size_t)a * ldx : x + (size_t)(a / TOPK) * ldx;
  for (int i = threadIdx.x; i < K; i += 256) xs[i] = ACT ? rbf(rbf(silu(bf(xr[i]))) * bf(xr[K + i])) : bf(xr[i]);
  __syncthreads();
  const int n = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  if (n >= N) return;
  const uint8_t* wr = w + ((size_t)e * N + n) * (K / 2);
  const uint8_t* sr = sf + ((size_t)e * N + n) * (K / 16);
  float acc = 0.f;
  for (int c = lane; c < K / 32; c += 32) {
    uint4 q = *(const uint4*)(wr + (size_t)c * 16);
    const uint8_t* b = (const uint8_t*)&q;
#pragma unroll
    for (int h = 0; h < 2; h++) {
      float s = 0.f;
      const float* xv = xs + c * 32 + h * 16;
#pragma unroll
      for (int j = 0; j < 8; j++) {
        uint8_t v = b[h * 8 + j];
        s = fmaf(xv[2 * j], lut[v & 15], s);
        s = fmaf(xv[2 * j + 1], lut[v >> 4], s);
      }
      acc = fmaf(s, float(*(const __nv_fp8_e4m3*)(sr + c * 2 + h)), acc);
    }
  }
  for (int o = 16; o; o >>= 1) acc += __shfl_xor_sync(~0u, acc, o);
  if (lane == 0) y[(size_t)a * N + n] = __float2bfloat16(acc * ws[e]);
}

// Expert-grouped W4A16 (MW4_GROUP=1): pairs bucketed by expert (offs from k_moe_offsets, list = pair ids), active experts
// compacted; one block per (8 output rows, active expert) reads the expert's weights once for up to 8 pairs at a time.
__global__ void w4a16_bucket_kernel(const int* ids, int n, const int* offs, int* cur, int* list, int* active, int* nact) {
  int a = blockIdx.x * blockDim.x + threadIdx.x;
  if (a >= n) return;
  int e = ids[a];
  int s = atomicAdd(&cur[e], 1);
  list[offs[e] + s] = a;
  if (s == 0) active[atomicAdd(nact, 1)] = e;
}
template <int K, bool ACT>
__global__ void __launch_bounds__(256) w4a16_group_kernel(const bf16* x, int ldx, const int* offs, const int* list,
                                                         const int* active, const int* nact, const uint8_t* w,
                                                         const uint8_t* sf, const float* ws, int N, bf16* y) {
  constexpr int R = 8;
  __shared__ __align__(16) bf16 xs[R][K];
  __shared__ float lut[16];
  if ((int)blockIdx.y >= *nact) return;
  const int e = active[blockIdx.y], b0 = offs[e], cnt = offs[e + 1] - b0;
  if (threadIdx.x < 16) {
    const float L[16] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f, -0.f, -.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f};
    lut[threadIdx.x] = L[threadIdx.x];
  }
  const int n = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  const uint32_t* wr = (const uint32_t*)(w + ((size_t)e * N + n) * (K / 2));
  const uint8_t* sr = sf + ((size_t)e * N + n) * (K / 16);
  for (int r0 = 0; r0 < cnt; r0 += R) {
    const int nr = min(R, cnt - r0);
    __syncthreads();
    for (int i = threadIdx.x; i < nr * K; i += 256) {
      int r = i / K, k = i - r * K, a = list[b0 + r0 + r];
      float v = ACT ? rbf(rbf(silu(bf(x[(size_t)a * ldx + k]))) * bf(x[(size_t)a * ldx + K + k]))
                    : bf(x[(size_t)(a / TOPK) * ldx + k]);
      xs[r][k] = __float2bfloat16(v);
    }
    __syncthreads();
    if (n >= N) continue;
    float acc[R];
#pragma unroll
    for (int r = 0; r < R; r++) acc[r] = 0.f;
    for (int k0 = lane * 8; k0 < K; k0 += 256) {
      uint32_t q = wr[k0 / 8];
      float sc = float(*(const __nv_fp8_e4m3*)(sr + k0 / 16));
      float wv[8];
#pragma unroll
      for (int j = 0; j < 8; j++) wv[j] = lut[(q >> (4 * j)) & 15];
#pragma unroll
      for (int r = 0; r < R; r++) {
        if (r < nr) {
          const __nv_bfloat162* xr = (const __nv_bfloat162*)&xs[r][k0];
          float sum = 0.f;
#pragma unroll
          for (int j = 0; j < 4; j++) {
            float2 f = __bfloat1622float2(xr[j]);
            sum = fmaf(f.x, wv[2 * j], sum);
            sum = fmaf(f.y, wv[2 * j + 1], sum);
          }
          acc[r] = fmaf(sum, sc, acc[r]);
        }
      }
    }
#pragma unroll
    for (int r = 0; r < R; r++) {
      float v = acc[r];
      for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(~0u, v, o);
      if (lane == 0 && r < nr) y[(size_t)list[b0 + r0 + r] * N + n] = __float2bfloat16(v * ws[e]);
    }
  }
}

// ------------------------------------------------------------------------------------------------ PLE
#ifdef Q4
// FP8 PLE rows: 128 e4m3 values per head x the table's one global scale
__global__ void ple_dequant_kernel(const uint8_t* raw, float g, bf16* emb) {
  const int r = blockIdx.x;
  for (int i = threadIdx.x; i < PLE_H * PLE_DH; i += blockDim.x)
    emb[(size_t)r * HID + i] = __float2bfloat16(float(*(const __nv_fp8_e4m3*)(raw + (size_t)r * PLE_H * PLE_RAW + i)) * g);
}
#else
__global__ void ple_dequant_kernel(const uint8_t* raw, float g, bf16* emb) {
  int r = blockIdx.x, i = threadIdx.x;  // 160 threads: (head, 16-block)
  int head = i / 10, blk = i % 10;
  const uint8_t* p = raw + ((size_t)r * PLE_H + head) * 96;
  float sc = float(*(const __nv_fp8_e4m3*)(p + 80 + blk)) * g;
  const float L[16] = {0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6};
  bf16* o = emb + (size_t)r * HID + head * PLE_DH + blk * 16;
#pragma unroll
  for (int j = 0; j < 8; j++) {
    uint8_t b = p[blk * 8 + j];
    o[2 * j] = __float2bfloat16(L[b & 15] * sc);
    o[2 * j + 1] = __float2bfloat16(L[b >> 4] * sc);
  }
}
#endif

__global__ void __launch_bounds__(NT) ple_gate_kernel(const bf16* kv, const bf16* hs, const float* wk, const float* wq,
                                                     const float* wc, bf16* gv, bf16* gvn) {
  __shared__ float red[NT / 32];
  int r = blockIdx.x, t = threadIdx.x;
  const bf16* key = kv + (size_t)r * (HCW + HID);
  const bf16* val = key + HCW;
  const bf16* h = hs + (size_t)r * HCW;
  float vv[PER];
#pragma unroll
  for (int i = 0; i < PER; i++) vv[i] = bf(val[t + i * NT]);
#pragma unroll 1
  for (int s = 0; s < HC; s++) {
    float kx[PER], qx[PER], sk = 0.f, sq = 0.f;
#pragma unroll
    for (int i = 0; i < PER; i++) {
      kx[i] = bf(key[s * HID + t + i * NT]);
      qx[i] = bf(h[s * HID + t + i * NT]);
      sk += kx[i] * kx[i];
      sq += qx[i] * qx[i];
    }
    float ik = rsqrtf(bsum<NT>(sk, red) / HID + 1e-6f), iq = rsqrtf(bsum<NT>(sq, red) / HID + 1e-6f);
    float dot = 0.f;
#pragma unroll
    for (int i = 0; i < PER; i++) {
      int c = s * HID + t + i * NT;
      dot += rbf(rbf(kx[i] * ik * (1.f + wk[c])) * rbf(qx[i] * iq * (1.f + wq[c])));
    }
    float gt = rbf(rbf(bsum<NT>(dot, red)) * rsqrtf((float)HID));
    float gs = rbf(sqrtf(fmaxf(fabsf(gt), 1e-6f))) * (gt > 0.f ? 1.f : gt < 0.f ? -1.f : 0.f);
    float sig = rbf(sigm(gs));
    float g[PER], sg2 = 0.f;
#pragma unroll
    for (int i = 0; i < PER; i++) g[i] = rbf(sig * vv[i]), sg2 += g[i] * g[i];
    float ig = rsqrtf(bsum<NT>(sg2, red) / HID + 1e-6f);
#pragma unroll
    for (int i = 0; i < PER; i++) {
      int c = s * HID + t + i * NT;
      gv[(size_t)r * HCW + c] = __float2bfloat16(g[i]);
      gvn[(size_t)r * HCW + c] = __float2bfloat16(g[i] * ig * (1.f + wc[c]));
    }
  }
}

// conv state cs[slot][9][HCW]; pconv[slot][MAXP][HCW] raw inputs of the last verify (first npend now accepted)
__global__ void ple_hist_kernel(StepDev sd, bf16* cs, const bf16* pconv, bf16* hist) {
  int c = blockIdx.x * blockDim.x + threadIdx.x, s = blockIdx.y;
  if (c >= HCW) return;
  int slot = sd.seq_slot[s], spec = sd.seq_spec[s], npend = sd.seq_npend[s];
  bf16* st = cs + (size_t)slot * PLE_HIST * HCW;
  bf16 h[PLE_HIST];
#pragma unroll
  for (int j = 0; j < PLE_HIST; j++) h[j] = st[(size_t)j * HCW + c];
  for (int i = 0; i < npend; i++) {
#pragma unroll
    for (int j = 0; j < PLE_HIST - 1; j++) h[j] = h[j + 1];
    h[PLE_HIST - 1] = pconv[((size_t)slot * MAXP + i) * HCW + c];
  }
  if (spec && npend)
#pragma unroll
    for (int j = 0; j < PLE_HIST; j++) st[(size_t)j * HCW + c] = h[j];
#pragma unroll
  for (int j = 0; j < PLE_HIST; j++) hist[((size_t)s * PLE_HIST + j) * HCW + c] = h[j];
}
__global__ void ple_rows_kernel(StepDev sd, const bf16* gvn, const bf16* gv, const bf16* w, const bf16* hist,
                                bf16* pconv, bf16* hs) {
  int c = blockIdx.x * blockDim.x + threadIdx.x, r = blockIdx.y;
  if (c >= HCW) return;
  int s = sd.row_seq[r], r0 = sd.seq_row0[s], t = r - r0;
  float acc = 0.f;
#pragma unroll
  for (int j = 0; j < 4; j++) {
    int tt = t - 9 + 3 * j;
    float x = tt >= 0 ? bf(gvn[(size_t)(r0 + tt) * HCW + c]) : bf(hist[((size_t)s * PLE_HIST + PLE_HIST + tt) * HCW + c]);
    acc += bf(w[c * 4 + j]) * x;
  }
  float conv = rbf(silu(rbf(acc)));
  size_t o = (size_t)r * HCW + c;
  hs[o] = __float2bfloat16(bf(hs[o]) + rbf(bf(gv[o]) + conv));
  if (sd.seq_spec[s]) pconv[((size_t)sd.seq_slot[s] * MAXP + t) * HCW + c] = gvn[o];
}
__global__ void ple_state_kernel(StepDev sd, const bf16* gvn, const bf16* hist, bf16* cs) {
  int c = blockIdx.x * blockDim.x + threadIdx.x, s = blockIdx.y;
  if (c >= HCW || sd.seq_spec[s]) return;
  int r0 = sd.seq_row0[s], T = sd.seq_row0[s + 1] - r0;
  bf16* st = cs + (size_t)sd.seq_slot[s] * PLE_HIST * HCW;
#pragma unroll
  for (int j = 0; j < PLE_HIST; j++) {
    int tt = T - PLE_HIST + j;
    st[(size_t)j * HCW + c] =
        tt >= 0 ? gvn[(size_t)(r0 + tt) * HCW + c] : hist[((size_t)s * PLE_HIST + PLE_HIST + tt) * HCW + c];
  }
}

// ------------------------------------------------------------------------------------------------ load-time scales
__global__ void csf_fixed_kernel(const uint8_t* fixed, int rows, int cols, int row0, uint8_t* out, int nkt) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= rows * cols) return;
  int r = i / cols, c = i % cols, stride = 16 * (1 + cols / 2);
  const uint8_t* tile = fixed + (size_t)(r / 16) * stride;
  int base = tile[r % 16];
  uint8_t b = tile[16 + (r % 16) * (cols / 2) + c / 2];
  int nib = (c & 1) ? (b >> 4) : (b & 15);
  out[sf_off(r + row0, c, nkt)] = (uint8_t)(base + nib);
}
__global__ void csf_exc_kernel(const uint32_t* exc, int n, int cols, int row0, uint8_t* out, int nkt) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  uint32_t w = exc[i], pos = w & 0xFFFFFF;
  int r = pos / cols, c = pos % cols;
  out[sf_off(r + row0, c, nkt)] = (uint8_t)(w >> 24);
}
__global__ void sf_reorder_kernel(const uint8_t* src, int rows, int cols, int row0, uint8_t* out, int nkt) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= rows * cols) return;
  out[sf_off(i / cols + row0, i % cols, nkt)] = src[i];
}
__global__ void sf32_reorder_kernel(const uint8_t* src, int rows, int nkb, int row0, uint8_t* out, int nkt) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= rows * nkb) return;
  out[sf32_off(i / nkb + row0, i % nkb, nkt)] = src[i];
}

// ------------------------------------------------------------------------------------------------ QSA indexer
__device__ __forceinline__ void rope64(float* buf, int d, int pos, float y, float& o, const int* p3 = nullptr) {
  // rotate the first 64 dims (pairs i, i+32) of a head held in buf (already written, synced by the caller);
  // p3: (t, h, w) interleaved M-RoPE positions (image requests; section [11, 11, 10] as in attn_prep_kernel)
  o = y;
  if (d < ATT_ROT) {
    int i = d % (ATT_ROT / 2);
    float inv_freq = 1.f / powf(10000000.f, (2.f * i) / ATT_ROT);
    if (p3) pos = p3[i % 3 == 1 && i < 33 ? 1 : i % 3 == 2 && i < 30 ? 2 : 0];
    float ang = (float)pos * inv_freq;
    float cs = rbf(cosf(ang)), sn = rbf(sinf(ang));
    float rot = d < ATT_ROT / 2 ? -buf[d + ATT_ROT / 2] : buf[d - ATT_ROT / 2];
    o = rbf(y * cs) + rbf(rot * sn);
  }
}

__global__ void __launch_bounds__(IDX_D) idx_prep_kernel(StepDev sd, const bf16* qkv, const bf16* iqn, bf16* iq,
                                                        bf16* idxk) {
  __shared__ float red[IDX_D / 32], buf[IDX_D];
  int r = blockIdx.x, d = threadIdx.x;
  int pos = sd.row_pos[r], slot = sd.seq_slot[sd.row_seq[r]];
  int page = sd.block_table[(size_t)slot * sd.max_pages + pos / PAGE], off = pos % PAGE;
  const bf16* src = qkv + (size_t)r * ATT_RW + ATT_QH * 2 * ATT_D + 2 * ATT_KVH * ATT_D;
  for (int h = 0; h < IDX_H; h++) {
    float x = bf(src[h * IDX_D + d]);
    float inv = rsqrtf(bsum<IDX_D>(x * x, red) / IDX_D + 1e-6f);
    float y = rbf(x * inv * (1.f + bf(iqn[d])));
    buf[d] = y;
    __syncthreads();
    float o;
    rope64(buf, d, pos, y, o, sd.row_rope3 ? sd.row_rope3 + (size_t)r * 3 : nullptr);
    iq[((size_t)r * IDX_H + h) * IDX_D + d] = __float2bfloat16(o);
    __syncthreads();
  }
  idxk[((size_t)page * PAGE + off) * IDX_D + d] = src[IDX_H * IDX_D + d];
}

__global__ void __launch_bounds__(IDX_D) idx_compress_kernel(StepDev sd, const bf16* idxk, const bf16* ikn, bf16* cbk) {
  __shared__ float red[IDX_D / 32], buf[IDX_D];
  int r = blockIdx.x, d = threadIdx.x;
  int pos = sd.row_pos[r];
  if ((pos & 3) != 3) return;
  int start = pos - 3, slot = sd.seq_slot[sd.row_seq[r]];
  int page = sd.block_table[(size_t)slot * sd.max_pages + start / PAGE], off = start % PAGE;
  float m = 0.f;
#pragma unroll
  for (int i = 0; i < 4; i++) m += bf(idxk[((size_t)page * PAGE + off + i) * IDX_D + d]);
  float x = rbf(m * 0.25f);
  float inv = rsqrtf(bsum<IDX_D>(x * x, red) / IDX_D + 1e-6f);
  float y = rbf(x * inv * (1.f + bf(ikn[d])));
  buf[d] = y;
  __syncthreads();
  float o;
  rope64(buf, d, start, y, o, sd.row_rope3s ? sd.row_rope3s + (size_t)r * 3 : nullptr);
  cbk[((size_t)page * (PAGE / 4) + off / 4) * IDX_D + d] = __float2bfloat16(o);
}

constexpr int SEL_T = 256;
// One complete block's indexer score (ReLU over the IDX_H heads, x 1/sqrt(IDX_D)). Shared by both selection paths so a
// score has the same bits whichever kernel computes it.
__device__ __forceinline__ float idx_score(const float* q, const bf16* kb, float rs) {
  float acc[IDX_H] = {0.f, 0.f, 0.f, 0.f};
  for (int c = 0; c < IDX_D; c += 8) {
    int4 raw = *(const int4*)(kb + c);
    const bf16* kv = (const bf16*)&raw;
#pragma unroll
    for (int e = 0; e < 8; e++) {
      float kf = bf(kv[e]);
#pragma unroll
      for (int h = 0; h < IDX_H; h++) acc[h] += q[h * IDX_D + c + e] * kf;
    }
  }
  float s = 0.f;
#pragma unroll
  for (int h = 0; h < IDX_H; h++) s += fmaxf(acc[h], 0.f);
  return s * rs;
}
// QSA_SPLIT (default on, 19 Dec): the scores of a row's complete blocks are computed by grid.y CTAs of SEL_T blocks each
// (one block per thread) instead of by the row's single selection CTA, which walked a 16k context's 4,096 blocks alone
// on one SM while the others idled. Same arithmetic per score (idx_score), so the selection is byte-identical.
__global__ void __launch_bounds__(SEL_T) idx_score_kernel(StepDev sd, const bf16* iq, const bf16* cbk, float* scores,
                                                        int maxb) {
  __shared__ float q[IDX_H * IDX_D];
  int r = blockIdx.x, t = threadIdx.x;
  int pos = sd.row_pos[r], nb = (pos + 1) / QSA_RATIO;
  if (nb <= QSA_TOPB) return;
  if (nb > maxb) nb = maxb;
  const int j0 = blockIdx.y * SEL_T;
  if (j0 >= nb) return;
  for (int i = t; i < IDX_H * IDX_D; i += SEL_T) q[i] = bf(iq[(size_t)r * IDX_H * IDX_D + i]);
  __syncthreads();
  const int j = j0 + t;
  if (j >= nb) return;
  int slot = sd.seq_slot[sd.row_seq[r]];
  const int* bt = sd.block_table + (size_t)slot * sd.max_pages;
  int p0 = j * QSA_RATIO;
  const bf16* kb = cbk + ((size_t)bt[p0 / PAGE] * (PAGE / 4) + (p0 % PAGE) / 4) * IDX_D;
  const float rs = rsqrtf((float)IDX_D);
  scores[(size_t)r * maxb + j] = idx_score(q, kb, rs);
}
// pf082s QSA_TILE=RT (prefill): one CTA scores RT rows x SEL_T blocks; each thread keeps its block's compressed key in
// registers and scores it against every row of the tile (q rows in smem), so a chunk's rows share one read of the keys
// instead of each row re-reading all ctx/4 of them. Per score the arithmetic is idx_score's, in the same order
// (c ascending, e ascending, heads, then the ReLU sum), so every score has the same bits.
__device__ __forceinline__ float idx_score_r(const float* q, const uint4* kr, float rs) {
  float acc[IDX_H] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int c8 = 0; c8 < IDX_D / 8; c8++) {
    const uint4 raw = kr[c8];
    const bf16* kv = (const bf16*)&raw;
#pragma unroll
    for (int e = 0; e < 8; e++) {
      float kf = bf(kv[e]);
#pragma unroll
      for (int h = 0; h < IDX_H; h++) acc[h] += q[h * IDX_D + c8 * 8 + e] * kf;
    }
  }
  float s = 0.f;
#pragma unroll
  for (int h = 0; h < IDX_H; h++) s += fmaxf(acc[h], 0.f);
  return s * rs;
}
template <int RT>
__global__ void __launch_bounds__(SEL_T) idx_score_rows_kernel(StepDev sd, const bf16* iq, const bf16* cbk,
                                                             float* scores, int maxb, int M) {
  __shared__ float q[RT][IDX_H * IDX_D];
  __shared__ int s_nb[RT], s_slot[RT];
  const int ra = blockIdx.x * RT, t = threadIdx.x, j = blockIdx.y * SEL_T + t;
  if (t < RT) {
    const int r = ra + t;
    int nb = 0, slot = -1;
    if (r < M) {
      nb = (sd.row_pos[r] + 1) / QSA_RATIO;
      nb = nb <= QSA_TOPB ? 0 : min(nb, maxb);
      slot = sd.seq_slot[sd.row_seq[r]];
    }
    s_nb[t] = nb, s_slot[t] = slot;
  }
  for (int i = t; i < RT * IDX_H * IDX_D; i += SEL_T) {
    const int rr = i / (IDX_H * IDX_D), c = i % (IDX_H * IDX_D);
    q[rr][c] = ra + rr < M ? bf(iq[(size_t)(ra + rr) * IDX_H * IDX_D + c]) : 0.f;
  }
  __syncthreads();
  const float rs = rsqrtf((float)IDX_D);
  uint4 kr[IDX_D / 8];
  int kslot = -1;
  for (int rr = 0; rr < RT; rr++) {
    if (j >= s_nb[rr]) continue;
    const int slot = s_slot[rr];
    if (slot != kslot) {
      const int* bt = sd.block_table + (size_t)slot * sd.max_pages;
      const int p0 = j * QSA_RATIO;
      const uint4* kb = (const uint4*)(cbk + ((size_t)bt[p0 / PAGE] * (PAGE / 4) + (p0 % PAGE) / 4) * IDX_D);
#pragma unroll
      for (int c8 = 0; c8 < IDX_D / 8; c8++) kr[c8] = kb[c8];
      kslot = slot;
    }
    scores[(size_t)(ra + rr) * maxb + j] = idx_score_r(q[rr], kr, rs);
  }
}
template <bool SCORE>
__global__ void __launch_bounds__(SEL_T) idx_select_kernel(StepDev sd, const bf16* iq, const bf16* cbk, float* scores,
                                                         int maxb, uint32_t* sel, int selw, int* nbr, int wagg = 0) {
  extern __shared__ uint32_t sbits[];  // selw words
  __shared__ float q[IDX_H * IDX_D];
  __shared__ int hist[256];
  __shared__ int s_k, s_pref, s_wtot[SEL_T / 32];
  int r = blockIdx.x, t = threadIdx.x;
  int pos = sd.row_pos[r], nb = (pos + 1) / QSA_RATIO;
  if (nb <= QSA_TOPB) {
    if (t == 0) nbr[r] = -1;
    return;
  }
  if (nb > maxb) nb = maxb;  // (guarded on the host)
  if (t == 0) nbr[r] = nb;
  int slot = sd.seq_slot[sd.row_seq[r]];
  const int* bt = sd.block_table + (size_t)slot * sd.max_pages;
  if (SCORE)
    for (int i = t; i < IDX_H * IDX_D; i += SEL_T) q[i] = bf(iq[(size_t)r * IDX_H * IDX_D + i]);
  for (int i = t; i < selw; i += SEL_T) sbits[i] = 0;
  __syncthreads();
  float* sc = scores + (size_t)r * maxb;
  const float rs = rsqrtf((float)IDX_D);
  if (SCORE)
    for (int j = t; j < nb; j += SEL_T) {
      int p0 = j * QSA_RATIO;
      const bf16* kb = cbk + ((size_t)bt[p0 / PAGE] * (PAGE / 4) + (p0 % PAGE) / 4) * IDX_D;
      sc[j] = idx_score(q, kb, rs);
    }
  __syncthreads();
  // radix select of the QSA_TOPB-th largest (scores >= 0: float bits order like unsigned ints)
  if (t == 0) s_k = QSA_TOPB, s_pref = 0;
  for (int pass = 0; pass < 4; pass++) {
    int shift = 24 - 8 * pass;
    uint32_t hmask = pass ? (0xFFFFFFFFu << (shift + 8)) : 0u;
    hist[t] = 0;
    __syncthreads();
    uint32_t pref = (uint32_t)s_pref;
    if (wagg) {  // pf082s QSA_SEL_WAGG: one atomic per distinct bin per warp (same counts, same selection)
      for (int base = 0; base < nb; base += SEL_T) {
        const int j = base + t;
        const uint32_t ub = j < nb ? __float_as_uint(sc[j]) : 0u;
        const int bin = (j < nb && (ub & hmask) == pref) ? (int)((ub >> shift) & 255) : -1;
        const unsigned grp = __match_any_sync(~0u, bin);
        if (bin >= 0 && (t & 31) == __ffs(grp) - 1) atomicAdd(&hist[bin], __popc(grp));
      }
    } else
    for (int j = t; j < nb; j += SEL_T) {
      uint32_t ub = __float_as_uint(sc[j]);
      if ((ub & hmask) == pref) atomicAdd(&hist[(ub >> shift) & 255], 1);
    }
    __syncthreads();
    if (t == 0) {
      int k = s_k, cum = 0, b = 255;
      for (; b > 0; b--) {
        if (cum + hist[b] >= k) break;
        cum += hist[b];
      }
      s_k = k - cum;
      s_pref = (int)(pref | ((uint32_t)b << shift));
    }
    __syncthreads();
  }
  uint32_t T = (uint32_t)s_pref;
  int need = s_k;  // ties at T to take, lowest indices first
  int lane = t & 31, warp = t >> 5;
  for (int base = 0; base < nb; base += SEL_T) {
    int j = base + t;
    uint32_t ub = j < nb ? __float_as_uint(sc[j]) : 0u;
    bool gt = j < nb && ub > T, eq = j < nb && ub == T;
    unsigned m = __ballot_sync(~0u, eq);
    if (lane == 0) s_wtot[warp] = __popc(m);
    __syncthreads();
    int before = 0;
    for (int w = 0; w < warp; w++) before += s_wtot[w];
    int rank = before + __popc(m & ((1u << lane) - 1));
    int tot = 0;
    for (int w = 0; w < SEL_T / 32; w++) tot += s_wtot[w];
    bool take = gt || (eq && rank < need);
    if (take) atomicOr(&sbits[j >> 5], 1u << (j & 31));
    need = max(need - tot, 0);
    __syncthreads();
  }
  __syncthreads();
  for (int i = t; i < selw; i += SEL_T) sel[(size_t)r * selw + i] = sbits[i];
}
}  // namespace

void k_fn_embed(const int* tok, const bf16* E, bf16* hs, int M, cudaStream_t st) {
  fn_embed_kernel<<<M, 128, 0, st>>>(tok, E, hs);
}
void k_hc_norm(const bf16* hs, const float* w, int M, bf16* nrm, cudaStream_t st) {
  hc_norm_kernel<<<dim3(M, HC), NT, 0, st>>>(hs, w, nrm);
}
void k_hc_mid(const bf16* dn, int M, bf16* u, cudaStream_t st) {
  hc_mid_kernel<<<cdiv(M * HC_LR, 256), 256, 0, st>>>(dn, M, u);
}
void k_hc_mix(const bf16* nrm, const bf16* up, const bf16* dn, int M, bf16* mixed, fp8* q, uint8_t* sf, float* inj,
              cudaStream_t st) {
  hc_mix_kernel<<<dim3(M, HID / NT), NT, 0, st>>>(nrm, up, dn, mixed, q, sf, inj, cdiv(HID, 128));
}
void k_hc_inject(bf16* hs, const bf16* out, const float* inj, int M, cudaStream_t st) {
  hc_inject_kernel<<<dim3(M, HID / NT), NT, 0, st>>>(hs, out, inj);
}
void k_hc_inject_norm(bf16* hs, const bf16* out, const float* inj, const float* w, int M, bf16* nrm, cudaStream_t st) {
  hc_inject_norm_kernel<<<dim3(M, HC), NT, 0, st>>>(hs, out, inj, w, nrm);
}
void k_quant_mx8(const bf16* x, int ldx, int M, int K, fp8* q, uint8_t* sf, cudaStream_t st) {
  quant_mx8_kernel<<<dim3(cdiv(K / 32, 8), M), 256, 0, st>>>(x, ldx, K, q, sf, cdiv(K, 128));
}
void k_silu_mul_mx8(const bf16* gu, int M, int I, fp8* q, uint8_t* sf, cudaStream_t st) {
  silu_mul_mx8_kernel<<<dim3(cdiv(I / 32, 8), M), 256, 0, st>>>(gu, I, q, sf, cdiv(I, 128));
}
void k_moe_route(const bf16* logits, int M, int* ids, float* w, float* sg, int* cnt, cudaStream_t st) {
  moe_route_kernel<<<M, 128, 0, st>>>(logits, ids, w, sg, cnt);
}
void k_moe_offsets(const int* cnt, int* offs, long long* sfo13, long long* sfo2, int* cur, cudaStream_t st) {
  moe_offsets_kernel<<<1, NEXP, 0, st>>>(cnt, offs, sfo13, sfo2, cur);
}
void k_moe_gather(const bf16* x, const int* ids, const int* offs, int* cur, const float* gin13, int M, uint8_t* aq,
                  uint8_t* sfa, const long long* sfo13, int* perm, int* rowexp, int e0, int e1, cudaStream_t st) {
  moe_gather_kernel<<<M * TOPK, HID / 16, 0, st>>>(x, ids, offs, cur, gin13, aq, sfa, sfo13, perm, rowexp, e0, e1);
}
void k_moe_act(const bf16* g1, const int* rowexp, const int* offs, const float* gin2, int maxrows, uint8_t* aq,
               uint8_t* sfa, const long long* sfo2, int e0, int e1, cudaStream_t st) {
  moe_act_kernel<<<maxrows, MOE_I / 16, 0, st>>>(g1, rowexp, offs, gin2, aq, sfa, sfo2, e0, e1);
}
void k_moe_combine(const bf16* Y, const int* perm, const float* w, const bf16* S, const float* sg, const int* ids,
                   int e0, int e1, int M, bf16* out, cudaStream_t st) {
  moe_combine_kernel<<<M, NT, 0, st>>>(Y, perm, w, S, sg, ids, e0, e1, out);
}
void k_ple_dequant(const uint8_t* raw, float g, int M, bf16* emb, cudaStream_t st) {
  ple_dequant_kernel<<<M, 160, 0, st>>>(raw, g, emb);
}
void k_ple_gate(const bf16* kv, const bf16* hs, const float* wk, const float* wq, const float* wc, int M, bf16* gv,
                bf16* gvn, cudaStream_t st) {
  ple_gate_kernel<<<M, NT, 0, st>>>(kv, hs, wk, wq, wc, gv, gvn);
}
void k_ple_conv_add(const StepDev& sd, const bf16* gvn, const bf16* gv, const bf16* w, bf16* cs, bf16* pconv,
                    bf16* hist, bf16* hs, cudaStream_t st) {
  int nb = cdiv(HCW, 256);
  ple_hist_kernel<<<dim3(nb, sd.nseq), 256, 0, st>>>(sd, cs, pconv, hist);
  ple_rows_kernel<<<dim3(nb, sd.M), 256, 0, st>>>(sd, gvn, gv, w, hist, pconv, hs);
  ple_state_kernel<<<dim3(nb, sd.nseq), 256, 0, st>>>(sd, gvn, hist, cs);
}
void k_csf_decode(const uint8_t* fixed, const uint32_t* exc, int nexc, int rows, int cols, int row0, uint8_t* out,
                  cudaStream_t st) {
  int nkt = cdiv(cols, 4);
  csf_fixed_kernel<<<cdiv(rows * cols, 256), 256, 0, st>>>(fixed, rows, cols, row0, out, nkt);
  if (nexc) csf_exc_kernel<<<cdiv(nexc, 256), 256, 0, st>>>(exc, nexc, cols, row0, out, nkt);
}
void k_sf_reorder(const uint8_t* src, int rows, int cols, int row0, uint8_t* out, cudaStream_t st) {
  sf_reorder_kernel<<<cdiv(rows * cols, 256), 256, 0, st>>>(src, rows, cols, row0, out, cdiv(cols, 4));
}
void k_sf32_reorder(const uint8_t* src, int rows, int K, int row0, uint8_t* out, cudaStream_t st) {
  sf32_reorder_kernel<<<cdiv(rows * (K / 32), 256), 256, 0, st>>>(src, rows, K / 32, row0, out, cdiv(K, 128));
}

void k_idx_prep(const StepDev& sd, const bf16* qkv, const bf16* iqn, bf16* iq, bf16* idxk, cudaStream_t st) {
  idx_prep_kernel<<<sd.M, IDX_D, 0, st>>>(sd, qkv, iqn, iq, idxk);
}
void k_idx_compress(const StepDev& sd, const bf16* idxk, const bf16* ikn, bf16* cbk, cudaStream_t st) {
  idx_compress_kernel<<<sd.M, IDX_D, 0, st>>>(sd, idxk, ikn, cbk);
}
void k_idx_select(const StepDev& sd, const bf16* iq, const bf16* cbk, float* scores, int maxb, uint32_t* sel, int selw,
                  int* nbr, cudaStream_t st) {
  static const int split = env_int("QSA_SPLIT", 1);
  // pf082s (21 Dec): both on by default: byte-identical to 0.8.1 (q4_check logits, 34,816 tokens, both sequences,
  // pfB2); Qwen4 128k prefill 2,838 -> 2,972 tok/s. QSA_TILE=0 QSA_SEL_WAGG=0 restore 0.8.1's kernels.
  static const int tile = env_int("QSA_TILE", 16);  // 0 off, else rows per score CTA (8 or 16), steps of >= 32 rows
  static const int wagg = env_int("QSA_SEL_WAGG", 1);  // warp-aggregated radix histogram (same selection)
  if (split && tile && sd.M >= 32) {
    if (tile >= 16)
      idx_score_rows_kernel<16><<<dim3(cdiv(sd.M, 16), cdiv(maxb, SEL_T)), SEL_T, 0, st>>>(sd, iq, cbk, scores, maxb, sd.M);
    else
      idx_score_rows_kernel<8><<<dim3(cdiv(sd.M, 8), cdiv(maxb, SEL_T)), SEL_T, 0, st>>>(sd, iq, cbk, scores, maxb, sd.M);
    idx_select_kernel<false><<<sd.M, SEL_T, selw * 4, st>>>(sd, iq, cbk, scores, maxb, sel, selw, nbr, wagg);
  } else if (split) {
    idx_score_kernel<<<dim3(sd.M, cdiv(maxb, SEL_T)), SEL_T, 0, st>>>(sd, iq, cbk, scores, maxb);
    idx_select_kernel<false><<<sd.M, SEL_T, selw * 4, st>>>(sd, iq, cbk, scores, maxb, sel, selw, nbr, wagg);
  } else {
    idx_select_kernel<true><<<sd.M, SEL_T, selw * 4, st>>>(sd, iq, cbk, scores, maxb, sel, selw, nbr, wagg);
  }
}

namespace {
__global__ void __launch_bounds__(256) rms_full_kernel(const bf16* x, const bf16* w, int N, bf16* y) {
  __shared__ float red[8];
  int r = blockIdx.x;
  const bf16* xr = x + (size_t)r * N;
  float ss = 0.f;
  for (int c = threadIdx.x; c < N; c += 256) {
    float v = bf(xr[c]);
    ss += v * v;
  }
  float inv = rsqrtf(bsum<256>(ss, red) / N + 1e-6f);
  for (int c = threadIdx.x; c < N; c += 256)
    y[(size_t)r * N + c] = __float2bfloat16(bf(xr[c]) * inv * (1.f + bf(w[c])));
}
__global__ void mtp_combine_kernel(const bf16* ph, const bf16* pe, int M, bf16* out) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= (size_t)M * HCW) return;
  size_t r = i / HCW, c = i % HID;
  out[i] = __float2bfloat16(bf(ph[i]) + bf(pe[r * HID + c]));
}
__global__ void gather_hid_kernel(const int* src, const bf16* hs, const bf16* prev, bf16* hid) {
  int j = blockIdx.x, s = src[j];
  const int4* a = (const int4*)(s >= 0 ? hs + (size_t)s * HCW : prev + (size_t)(-1 - s) * HCW);
  int4* b = (int4*)(hid + (size_t)j * HCW);
  for (int i = threadIdx.x; i < HCW / 8; i += blockDim.x) b[i] = a[i];
}
__global__ void scatter_prev_kernel(const int* slot, const int* row, const bf16* hs, bf16* prev) {
  int j = blockIdx.x;
  const int4* a = (const int4*)(hs + (size_t)row[j] * HCW);
  int4* b = (int4*)(prev + (size_t)slot[j] * HCW);
  for (int i = threadIdx.x; i < HCW / 8; i += blockDim.x) b[i] = a[i];
}
}  // namespace
void k_rms_full(const bf16* x, const bf16* w, int M, int N, bf16* y, cudaStream_t st) {
  rms_full_kernel<<<M, 256, 0, st>>>(x, w, N, y);
}
void k_mtp_combine(const bf16* ph, const bf16* pe, int M, bf16* out, cudaStream_t st) {
  mtp_combine_kernel<<<cdiv(M * HCW, 256), 256, 0, st>>>(ph, pe, M, out);
}
void k_gather_hid(const int* src, const bf16* hs, const bf16* prev, int M, bf16* hid, cudaStream_t st) {
  if (M) gather_hid_kernel<<<M, 256, 0, st>>>(src, hs, prev, hid);
}
void k_scatter_prev(const int* slot, const int* row, const bf16* hs, int n, bf16* prev, cudaStream_t st) {
  if (n) scatter_prev_kernel<<<n, 256, 0, st>>>(slot, row, hs, prev);
}

namespace {
// Argmax (same tie rule as k_argmax) plus the softmax probability of the winner, for the draft chain's stop rule.
__global__ void __launch_bounds__(1024) argmax_prob_kernel(const bf16* lg, int V, int* out, float* prob) {
  __shared__ float sv[32];
  __shared__ int si[32];
  const bf16* row = lg + (size_t)blockIdx.x * V;
  int t = threadIdx.x;
  float best = -1e30f;
  int bi = 0;
  for (int i = t; i < V; i += 1024) {
    float v = bf(row[i]);
    if (v > best) best = v, bi = i;
  }
  for (int o = 16; o; o >>= 1) {
    float ov = __shfl_xor_sync(~0u, best, o);
    int oi = __shfl_xor_sync(~0u, bi, o);
    if (ov > best || (ov == best && oi < bi)) best = ov, bi = oi;
  }
  if ((t & 31) == 0) sv[t >> 5] = best, si[t >> 5] = bi;
  __syncthreads();
  if (t < 32) {
    best = sv[t];
    bi = si[t];
    for (int o = 16; o; o >>= 1) {
      float ov = __shfl_xor_sync(~0u, best, o);
      int oi = __shfl_xor_sync(~0u, bi, o);
      if (ov > best || (ov == best && oi < bi)) best = ov, bi = oi;
    }
    if (t == 0) out[blockIdx.x] = bi, sv[0] = best;
  }
  __syncthreads();
  best = sv[0];
  float s = 0.f;
  for (int i = t; i < V; i += 1024) {
    float d = bf(row[i]) - best;
    if (d > -16.f) s += __expf(d);
  }
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
  if ((t & 31) == 0) sv[t >> 5] = s;
  __syncthreads();
  if (t < 32) {
    s = sv[t];
    for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
    if (t == 0) prob[blockIdx.x] = 1.f / s;
  }
}
}  // namespace
void k_argmax_prob(const bf16* logits, int n, int V, int* am, float* prob, cudaStream_t st) {
  if (n) argmax_prob_kernel<<<n, 1024, 0, st>>>(logits, V, am, prob);
}
void k_w4a16_experts(const bf16* x, int M, const int* ids, const uint8_t* w13, const uint8_t* sf13, const float* ws13,
                     const uint8_t* w2, const uint8_t* sf2, const float* ws2, bf16* g1, bf16* y, cudaStream_t st) {
  if (!M) return;
  if ((long)M * TOPK > 65535) DIE("w4a16 experts: %d rows x %d experts > the 65,535 grid.y limit", M, TOPK);
  w4a16_expert_kernel<HID, false><<<dim3(2 * MOE_I / 8, M * TOPK), 256, 0, st>>>(x, HID, ids, w13, sf13, ws13, 2 * MOE_I, g1);
  w4a16_expert_kernel<MOE_I, true><<<dim3(HID / 8, M * TOPK), 256, 0, st>>>(g1, 2 * MOE_I, ids, w2, sf2, ws2, HID, y);
}
void k_w4a16_experts_grouped(const bf16* x, int M, const int* ids, const int* offs, int* cur, int* list, int* active,
                             int* nact, const uint8_t* w13, const uint8_t* sf13, const float* ws13, const uint8_t* w2,
                             const uint8_t* sf2, const float* ws2, bf16* g1, bf16* y, cudaStream_t st) {
  if (!M) return;
  const int n = M * TOPK, ny = n < NEXP ? n : NEXP;
  CK(cudaMemsetAsync(nact, 0, 4, st));
  w4a16_bucket_kernel<<<cdiv(n, 256), 256, 0, st>>>(ids, n, offs, cur, list, active, nact);
  w4a16_group_kernel<HID, false><<<dim3(2 * MOE_I / 8, ny), 256, 0, st>>>(x, HID, offs, list, active, nact, w13, sf13, ws13,
                                                                        2 * MOE_I, g1);
  w4a16_group_kernel<MOE_I, true><<<dim3(HID / 8, ny), 256, 0, st>>>(g1, 2 * MOE_I, offs, list, active, nact, w2, sf2, ws2,
                                                                    HID, y);
}

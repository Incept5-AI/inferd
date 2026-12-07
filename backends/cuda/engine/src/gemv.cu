// Skinny-M GEMV for decode and verify steps (M <= 8): D = A W^T (+ C), weights streamed once at memory bandwidth.
// Same math as the CUTLASS wrappers in gemm.cu: NVFP4 W4A4 (block-16 e4m3 scales, swizzled SF layout, alpha_w / gin)
// and FP8 W8A8 (per-row weight scale x per-token activation scale), fp32 accumulation. Products of e2m1 x e4m3 (and e4m3
// x e4m3) values are exact in fp32, so only the summation order differs from CUTLASS.
//
// Layout of the work: a CTA (8 warps) owns 64 output rows (8 per warp) and one K split. Per K chunk, every lane loads
// 16 contiguous bytes of each of its warp's 8 rows (a warp reads 512 contiguous bytes per row: coalesced), the
// activation chunk is dequantized once into shared memory (padded per lane segment: conflict-free float4 reads), and the
// next chunk's weights are prefetched into registers while this chunk computes. Split-K partials go to a workspace and
// a second kernel sums them in split order (deterministic; no atomics).
#include "gemm.h"
#include "gemv.h"
#include <algorithm>
#include <cuda_fp4.h>
#include <cuda_fp8.h>

namespace {
constexpr int WARPS = 8;
template <int MT> constexpr int rows_per_warp() { return MT >= 8 ? 4 : 8; }  // M=8: 4 rows (8 spilled)
float* g_part = nullptr;
size_t g_part_bytes = 0;
int g_sms = 0;

__device__ __forceinline__ int sfo(int r, int kb, int nkt) {  // = sf_offset_host / sf_off
  return ((r >> 7) * nkt + (kb >> 2)) * 512 + (r & 31) * 16 + ((r & 127) >> 5) * 4 + (kb & 3);
}
__device__ __forceinline__ uint4 ldw(const void* p) {
  uint4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p));
  return v;
}
// 8 e2m1 values (4 bytes, low nibble first) -> floats
__device__ __forceinline__ void fp4x8(uint32_t b, float* o) {
#pragma unroll
  for (int i = 0; i < 4; i++) {
    __half2_raw h = __nv_cvt_fp4x2_to_halfraw2((__nv_fp4x2_storage_t)((b >> (8 * i)) & 0xff), __NV_E2M1);
    float2 f = __half22float2(*reinterpret_cast<__half2*>(&h));
    o[2 * i] = f.x, o[2 * i + 1] = f.y;
  }
}
// 4 e4m3 values -> floats
__device__ __forceinline__ void fp8x4(uint32_t b, float* o) {
#pragma unroll
  for (int i = 0; i < 2; i++) {
    __half2_raw h = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)((b >> (16 * i)) & 0xffff), __NV_E4M3);
    float2 f = __half22float2(*reinterpret_cast<__half2*>(&h));
    o[2 * i] = f.x, o[2 * i + 1] = f.y;
  }
}
__device__ __forceinline__ float e4m3f(uint8_t b) {
  __half_raw h = __nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t)b, __NV_E4M3);
  return __half2float(*reinterpret_cast<__half*>(&h));
}

// FP4: lane segment = 32 values (16 B), chunk = 1024 values; FP8: lane segment = 16 values, chunk = 512 values.
// Shared x: [MT][32 lanes][SEG + 4] floats (pad 4: conflict-free float4 reads across a quarter warp).
template <bool FP4, int MT, bool XBF = false>
__global__ void __launch_bounds__(WARPS * 32) gemv_kernel(const uint8_t* __restrict__ aq, const uint8_t* __restrict__ asf,
                                                         const uint8_t* __restrict__ wq, const uint8_t* __restrict__ wsf,
                                                         int M, int N, int K, int cper, float* __restrict__ part,
                                                         const float* __restrict__ ascale, const float* __restrict__ wscale,
                                                         float alpha, const bf16* C, bf16* D) {
  constexpr int SEG = FP4 ? 32 : 16, CH = 32 * SEG, PADS = SEG + 4, GROUPS = SEG / 8;
  constexpr int R = rows_per_warp<MT>(), ROWS = WARPS * R;
  extern __shared__ __align__(16) float xs[];  // [MT][32][PADS]
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int n0 = blockIdx.x * ROWS + warp * R;
  const int nch = K / CH, c0 = blockIdx.y * cper, c1 = min(nch, c0 + cper);
  const int nkt = (K / 16 + 3) / 4;
  const size_t rowb = FP4 ? K / 2 : K;  // weight bytes per row
  float acc[R][MT];
#pragma unroll
  for (int r = 0; r < R; r++)
#pragma unroll
    for (int m = 0; m < MT; m++) acc[r][m] = 0.f;

  auto load = [&](int c, uint4* w, uint16_t* s) {
#pragma unroll
    for (int r = 0; r < R; r++) {
      int n = min(n0 + r, N - 1);
      w[r] = ldw(wq + (size_t)n * rowb + (size_t)c * (FP4 ? CH / 2 : CH) + lane * 16);
      if (FP4) {
        int kb = (c * CH + lane * SEG) / 16;  // even: the pair (kb, kb+1) is 2 adjacent bytes
        s[r] = *reinterpret_cast<const uint16_t*>(wsf + (size_t)n * (K / 16) + kb);  // row-major (sfr)
      }
    }
  };
  uint4 wc[R], wn[R];
  uint16_t sc[R], sn[R];
  if (c0 < c1) load(c0, wc, sc);
  for (int c = c0; c < c1; c++) {
    if (c + 1 < c1) load(c + 1, wn, sn);
    // stage this chunk's activations (dequantized, scales folded in for FP4; raw e4m3 for FP8)
    __syncthreads();
    for (int i = tid; i < MT * CH / 4; i += WARPS * 32) {
      int m = i / (CH / 4), k4 = (i % (CH / 4)) * 4, ln = k4 / SEG, o = k4 % SEG;
      float v[4] = {0.f, 0.f, 0.f, 0.f};
      if (m < M) {
        int k = c * CH + k4;
        if (XBF) {  // exact: bf16 activations as they are
          const uint2 u = *reinterpret_cast<const uint2*>(aq + ((size_t)m * K + k) * 2);
          const float2 lo = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
          const float2 hi = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
          v[0] = lo.x, v[1] = lo.y, v[2] = hi.x, v[3] = hi.y;
        } else if (FP4) {
          uint16_t b = *reinterpret_cast<const uint16_t*>(aq + (size_t)m * (K / 2) + k / 2);
          float s = e4m3f(asf[sfo(m, k / 16, nkt)]);
          float t[8];
          fp4x8(b, t);
#pragma unroll
          for (int j = 0; j < 4; j++) v[j] = t[j] * s;
        } else {
          uint32_t b = *reinterpret_cast<const uint32_t*>(aq + (size_t)m * K + k);
          fp8x4(b, v);
        }
      }
      *reinterpret_cast<float4*>(xs + (m * 32 + ln) * PADS + o) = make_float4(v[0], v[1], v[2], v[3]);
    }
    __syncthreads();
    const float* xl = xs + lane * PADS;
#pragma unroll
    for (int g = 0; g < GROUPS; g++) {
      float w[R][8];
#pragma unroll
      for (int r = 0; r < R; r++) {
        uint32_t word = g == 0 ? wc[r].x : g == 1 ? wc[r].y : g == 2 ? wc[r].z : wc[r].w;
        if (FP4) {
          fp4x8(word, w[r]);
          float s = e4m3f((uint8_t)(sc[r] >> (g >= 2 ? 8 : 0)));
#pragma unroll
          for (int j = 0; j < 8; j++) w[r][j] *= s;
        } else {
          uint32_t word2 = g == 0 ? wc[r].y : wc[r].w;
          word = g == 0 ? wc[r].x : wc[r].z;
          fp8x4(word, w[r]);
          fp8x4(word2, w[r] + 4);
        }
      }
#pragma unroll
      for (int m = 0; m < MT; m++) {
        float4 a = *reinterpret_cast<const float4*>(xl + m * 32 * PADS + g * 8);
        float4 b = *reinterpret_cast<const float4*>(xl + m * 32 * PADS + g * 8 + 4);
        const float x[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
        for (int r = 0; r < R; r++)
#pragma unroll
          for (int j = 0; j < 8; j++) acc[r][m] = fmaf(w[r][j], x[j], acc[r][m]);
      }
    }
#pragma unroll
    for (int r = 0; r < R; r++) wc[r] = wn[r], sc[r] = sn[r];
  }
  // warp reduction over lanes, then store
#pragma unroll
  for (int r = 0; r < R; r++)
#pragma unroll
    for (int m = 0; m < MT; m++) {
      float v = acc[r][m];
#pragma unroll
      for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(~0u, v, o);
      acc[r][m] = v;
    }
  // every lane holds every reduced value: lane (idx % 32) stores pair idx = r * MT + m
#pragma unroll
  for (int r = 0; r < R; r++)
#pragma unroll
    for (int m = 0; m < MT; m++) {
      const int idx = r * MT + m, n = n0 + r;
      if ((idx & 31) != lane || n >= N || m >= M) continue;
      const float v = acc[r][m];
      if (part) {
        part[((size_t)blockIdx.y * M + m) * N + n] = v;
      } else {
        float y = FP4 ? v * alpha : (XBF ? v * wscale[n] : v * ascale[m] * wscale[n]);
        if (C) y += __bfloat162float(C[(size_t)m * N + n]);
        D[(size_t)m * N + n] = __float2bfloat16(y);
      }
    }
}
// split-K: sum the partials in split order, then the epilogue
template <bool FP4, int MT>
__global__ void gemv_reduce(const float* __restrict__ part, int S, int M, int N, const float* ascale,
                            const float* wscale, float alpha, const bf16* C, bf16* D) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= M * N) return;
  int m = i / N, n = i % N;
  float v = 0.f;
  for (int s = 0; s < S; s++) v += part[((size_t)s * M + m) * N + n];
  float y = FP4 ? v * alpha : (ascale ? v * ascale[m] : v) * wscale[n];
  if (C) y += __bfloat162float(C[i]);
  D[i] = __float2bfloat16(y);
}

// Split-K count that fills whole waves: resident = CTAs the GPU holds at once; pick S (<= nch / 2) maximising
// gx*S / (waves * resident) with at least one full wave when possible; ties keep the smaller S.
int pick_splits(int gx, int nch, int resident) {
  int best = 1;
  double be = -1;
  const int smax = std::max(1, std::min(16, nch / 2));
  for (int S = 1; S <= smax; S++) {
    const long ctas = (long)gx * S, waves = (ctas + resident - 1) / resident;
    double e = (double)ctas / (waves * resident);
    if (ctas < resident) e *= 0.5;  // under one wave: idle SMs
    if (e > be + 1e-3) be = e, best = S;
  }
  return best;
}
template <class K>
int resident_ctas(K kernel, int threads, size_t smem) {
  int per = 0;
  cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per, kernel, threads, smem);
  return std::max(1, per) * g_sms;
}
template <bool FP4, int MT, bool XBF = false>
void launch(const uint8_t* aq, const uint8_t* asf, const uint8_t* wq, const uint8_t* wsf, int M, int N, int K,
            const float* ascale, const float* wscale, float alpha, const bf16* C, bf16* D, cudaStream_t st) {
  constexpr int SEG = FP4 ? 32 : 16, CH = 32 * SEG, ROWS = WARPS * rows_per_warp<MT>();
  const size_t smem = (size_t)MT * 32 * (SEG + 4) * sizeof(float);
  static bool attr = false;
  if (!attr) {
    cudaFuncSetAttribute(gemv_kernel<FP4, MT, XBF>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    attr = true;
  }
  const int gx = (N + ROWS - 1) / ROWS, nch = K / CH;
  // splits: enough CTAs for ~4 per SM, at least 2 chunks per split
  int S = 1;
  while (gx * S < 4 * g_sms && nch / (S * 2) >= 2) S *= 2;
  const int cper = (nch + S - 1) / S;
  S = (nch + cper - 1) / cper;
  float* part = nullptr;
  if (S > 1) {
    size_t need = (size_t)S * M * N * sizeof(float);
    if (need > g_part_bytes) DIE("gemv: split workspace %zu > %zu", need, g_part_bytes);
    part = g_part;
  }
  gemv_kernel<FP4, MT, XBF><<<dim3(gx, S), WARPS * 32, smem, st>>>(aq, asf, wq, wsf, M, N, K, cper, part, ascale, wscale,
                                                             alpha, C, D);
  if (S > 1) gemv_reduce<FP4, MT><<<(M * N + 255) / 256, 256, 0, st>>>(part, S, M, N, ascale, wscale, alpha, C, D);
}
template <bool FP4, bool XBF = false>
void dispatch(const uint8_t* aq, const uint8_t* asf, const uint8_t* wq, const uint8_t* wsf, int M, int N, int K,
              const float* ascale, const float* wscale, float alpha, const bf16* C, bf16* D, cudaStream_t st) {
  if (M <= 1) launch<FP4, 1, XBF>(aq, asf, wq, wsf, M, N, K, ascale, wscale, alpha, C, D, st);
  else if (M <= 2) launch<FP4, 2, XBF>(aq, asf, wq, wsf, M, N, K, ascale, wscale, alpha, C, D, st);
  else if (M <= 4) launch<FP4, 4, XBF>(aq, asf, wq, wsf, M, N, K, ascale, wscale, alpha, C, D, st);
  else launch<FP4, 8, XBF>(aq, asf, wq, wsf, M, N, K, ascale, wscale, alpha, C, D, st);
}

// ---------------------------------------------------------------------------------------------------------------- MMA
#ifndef MMA_NSB
#define MMA_NSB 8  // 128-k superblocks per chunk (bytes in flight per thread: 32 x NSB)
#endif
#ifndef MMA_WARPS
#define MMA_WARPS 4  // 64 rows per CTA (8: 128 rows; fewer CTAs, partial last wave)
#endif
// NVFP4 for M in 3..8 on fp16 tensor cores (mma.m16n8k16, fp32 accumulate). e2m1 x e4m3 is exact in fp16, so every
// product is exact and only the summation order differs. A warp owns 16 weight rows (g, g+8 per thread); tokens are the
// n8 side. Per 128-k superblock, thread t of a quad owns 32 contiguous k (16 B of each of its two rows: coalesced 64 B
// per row per quad) and presents them as the logical k slots of the 8 mma k16 steps; the activations use the same
// permutation; a thread's 32 k of token g are 8 consecutive 8-byte reads of x16 (act4_f16).
constexpr int MWARPS = MMA_WARPS, MROWS = MWARPS * 16, SB = 128, NSB = MMA_NSB, MCH = SB * NSB;  // 512 or 1024 k per chunk
__device__ __forceinline__ uint32_t h2mul(uint32_t a, uint32_t b) {
  uint32_t r;
  asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
  return r;
}
__device__ __forceinline__ uint32_t cvt4(uint32_t byte) {  // 2 e2m1 -> f16x2 (low nibble -> low half)
  __half2_raw h = __nv_cvt_fp4x2_to_halfraw2((__nv_fp4x2_storage_t)(byte & 0xff), __NV_E2M1);
  return *reinterpret_cast<uint32_t*>(&h);
}
__device__ __forceinline__ uint32_t sc2(uint8_t e4m3) {  // e4m3 scale -> f16x2 broadcast
  __half_raw h = __nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t)e4m3, __NV_E4M3);
  return (uint32_t)h.x | ((uint32_t)h.x << 16);
}
__device__ __forceinline__ void mma16816(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                         uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
// The activations, dequantized once per GEMM (not once per CTA): x16[m][k] = e2m1 * e4m3 as f16 (exact), rows M..7
// zero (the n8 side of the MMA). The main kernel reads its B fragments straight from L2/L1: no shared memory, no
// barriers.
__device__ __forceinline__ uint32_t h2bf(uint32_t h) {
  const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&h));
  const __nv_bfloat162 b = __float22bfloat162_rn(f);
  return *reinterpret_cast<const uint32_t*>(&b);
}
__device__ __forceinline__ void mma16816bf(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                           uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
// exact: bf16 activations copied into the 8-row buffer (rows M..7 zero)
__global__ void act_bf16_rows(const bf16* __restrict__ x, int M, int K, uint32_t* __restrict__ x16) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < 8 * K / 4; i += gridDim.x * blockDim.x) {
    const int m = i / (K / 4), k = (i % (K / 4)) * 4;
    const uint2 v = m < M ? *reinterpret_cast<const uint2*>(x + (size_t)m * K + k) : make_uint2(0u, 0u);
    *reinterpret_cast<uint2*>(x16 + ((size_t)m * K + k) / 2) = v;
  }
}
__global__ void act4_f16(const uint8_t* __restrict__ aq, const uint8_t* __restrict__ asf, int M, int K,
                         uint32_t* __restrict__ x16) {
  const int nkt = (K / 16 + 3) / 4, per = K / 4;  // 4 k per item
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < 8 * per; i += gridDim.x * blockDim.x) {
    const int m = i / per, k = (i % per) * 4;
    uint2 v = make_uint2(0u, 0u);
    if (m < M) {
      const uint16_t q = *reinterpret_cast<const uint16_t*>(aq + (size_t)m * (K / 2) + k / 2);
      const uint32_t sc = sc2(asf[sfo(m, k / 16, nkt)]);
      v.x = h2mul(cvt4(q & 0xff), sc), v.y = h2mul(cvt4(q >> 8), sc);
    }
    *reinterpret_cast<uint2*>(x16 + ((size_t)m * K + k) / 2) = v;
  }
}
uint32_t* g_x16 = nullptr;
size_t g_x16_k = 0;
template <bool BF>
__global__ void __launch_bounds__(MWARPS * 32) gemv4_mma(const uint32_t* __restrict__ x16,
                                                         const uint8_t* __restrict__ wq, const uint8_t* __restrict__ wsf,
                                                         int M, int N, int K, int cper, float* __restrict__ part,
                                                         float alpha, const bf16* C, bf16* D) {
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int r0 = blockIdx.x * MROWS + warp * 16 + g, r1 = r0 + 8;
  const int ra = min(r0, N - 1), rb = min(r1, N - 1);
  const int nch = K / MCH, c0 = blockIdx.y * cper, c1 = min(nch, c0 + cper);
  const uint8_t* wa = wq + (size_t)ra * (K / 2);
  const uint8_t* wb = wq + (size_t)rb * (K / 2);
  const uint2* xg = reinterpret_cast<const uint2*>(x16) + (size_t)g * (K / 4);  // token g, 4 halves per uint2
  float acc[4] = {0.f, 0.f, 0.f, 0.f};
  uint4 A0[NSB], A1[NSB], N0[NSB], N1[NSB];
  uint16_t S0[NSB], S1[NSB], T0[NSB], T1[NSB];
  auto load = [&](int c, uint4* x0, uint4* x1, uint16_t* s0, uint16_t* s1) {
#pragma unroll
    for (int b = 0; b < NSB; b++) {
      const int k = c * MCH + b * SB + t * 32;  // this thread's 32 k
      x0[b] = ldw(wa + k / 2), x1[b] = ldw(wb + k / 2);
      s0[b] = *reinterpret_cast<const uint16_t*>(wsf + (size_t)ra * (K / 16) + k / 16);  // row-major (sfr)
      s1[b] = *reinterpret_cast<const uint16_t*>(wsf + (size_t)rb * (K / 16) + k / 16);
    }
  };
  if (c0 < c1) load(c0, A0, A1, S0, S1);
  for (int c = c0; c < c1; c++) {
    if (c + 1 < c1) load(c + 1, N0, N1, T0, T1);
#pragma unroll
    for (int b = 0; b < NSB; b++) {
      const uint2* xr = xg + (c * MCH + b * SB + t * 32) / 4;  // token g, this thread's 32 k: 8 x uint2
      uint2 xv[8];
#pragma unroll
      for (int s = 0; s < 8; s++) xv[s] = __ldg(xr + s);
      const uint32_t sa_lo = sc2(S0[b] & 0xff), sa_hi = sc2(S0[b] >> 8), sb_lo = sc2(S1[b] & 0xff), sb_hi = sc2(S1[b] >> 8);
      const uint32_t wa4[4] = {A0[b].x, A0[b].y, A0[b].z, A0[b].w}, wb4[4] = {A1[b].x, A1[b].y, A1[b].z, A1[b].w};
#pragma unroll
      for (int s = 0; s < 8; s++) {  // k16 step: this thread's k 4s..4s+3 (bytes 2s, 2s+1 of its 16)
        const uint32_t wa_ = wa4[s / 2] >> ((s & 1) * 16), wb_ = wb4[s / 2] >> ((s & 1) * 16);
        const uint32_t sa = s < 4 ? sa_lo : sa_hi, sb = s < 4 ? sb_lo : sb_hi;
        uint32_t a0 = h2mul(cvt4(wa_), sa), a2 = h2mul(cvt4(wa_ >> 8), sa);
        uint32_t a1 = h2mul(cvt4(wb_), sb), a3 = h2mul(cvt4(wb_ >> 8), sb);
        if (BF) {  // exact f16 weight values -> bf16 (e2m1 x e4m3 fits bf16 exactly), bf16 MMA with bf16 activations
          a0 = h2bf(a0), a1 = h2bf(a1), a2 = h2bf(a2), a3 = h2bf(a3);
          mma16816bf(acc, a0, a1, a2, a3, xv[s].x, xv[s].y);
        } else {
          mma16816(acc, a0, a1, a2, a3, xv[s].x, xv[s].y);
        }
      }
    }
#pragma unroll
    for (int b = 0; b < NSB; b++) A0[b] = N0[b], A1[b] = N1[b], S0[b] = T0[b], S1[b] = T1[b];
  }
  // C fragment: acc[0..1] = (row r0, tokens 2t, 2t+1), acc[2..3] = (row r1, tokens 2t, 2t+1)
#pragma unroll
  for (int i = 0; i < 4; i++) {
    const int n = i < 2 ? r0 : r1, m = 2 * t + (i & 1);
    if (n >= N || m >= M) continue;
    if (part) {
      part[((size_t)blockIdx.y * M + m) * N + n] = acc[i];
    } else {
      float y = acc[i] * alpha;
      if (C) y += __bfloat162float(C[(size_t)m * N + n]);
      D[(size_t)m * N + n] = __float2bfloat16(y);
    }
  }
}
template <bool BF>
void launch_mma_impl(const uint8_t* aq, const uint8_t* asf, const bf16* xb, const Fp4W& w, float alpha, bf16* D,
                     const bf16* C, int M, cudaStream_t st) {
  const int N = w.N, K = w.K, gx = (N + MROWS - 1) / MROWS, nch = K / MCH;
  int S = 1;
  while (gx * S < 4 * g_sms && nch / (S * 2) >= 2) S *= 2;
  const int cper = (nch + S - 1) / S;
  S = (nch + cper - 1) / cper;
  float* part = nullptr;
  if (S > 1) {
    if ((size_t)S * M * N * 4 > g_part_bytes) DIE("gemv: split workspace");
    part = g_part;
  }
  if ((size_t)K > g_x16_k) {
    if (g_x16) cudaFree(g_x16);
    g_x16_k = std::max<size_t>(K, 32768);
    CK(cudaMalloc(&g_x16, g_x16_k * 8 * 2));  // first use outside a capture; later GEMMs reuse it
  }
  if (BF) act_bf16_rows<<<(8 * K / 4 + 255) / 256, 256, 0, st>>>(xb, M, K, g_x16);
  else act4_f16<<<(8 * K / 4 + 255) / 256, 256, 0, st>>>(aq, asf, M, K, g_x16);
  gemv4_mma<BF><<<dim3(gx, S), MWARPS * 32, 0, st>>>(g_x16, w.q, w.sfr, M, N, K, cper, part, alpha, C, D);
  if (S > 1) gemv_reduce<true, 8><<<(M * N + 255) / 256, 256, 0, st>>>(part, S, M, N, nullptr, nullptr, alpha, C, D);
}
void launch_mma(const Fp4Act& a, const Fp4W& w, bf16* D, const bf16* C, int M, cudaStream_t st) {
  launch_mma_impl<false>(a.q, a.sf, nullptr, w, w.alpha_w / a.gin, D, C, M, st);
}
}  // namespace

extern int g_gemv4_mma_min, g_bmma_max, g_tc_min, g_tc_var, g_gemm2, g_gemm2_min, g_gemm2_max, g_gemm2_split, g_gemm2_var;
void gemv_init(size_t ws_bytes) {
  if (const char* e = getenv("EXACT_GEMM2")) g_gemm2 = atoi(e);
  if (const char* e = getenv("EXACT_GEMM2_MIN")) g_gemm2_min = atoi(e);
  if (const char* e = getenv("EXACT_GEMM2_MAX")) g_gemm2_max = atoi(e);
  if (const char* e = getenv("EXACT_GEMM2_SPLIT")) g_gemm2_split = atoi(e);
  if (const char* e = getenv("EXACT_GEMM2_VAR")) g_gemm2_var = atoi(e);
  if (const char* e = getenv("GEMV4_MMA_MIN")) g_gemv4_mma_min = atoi(e);
  if (const char* e = getenv("EXACT_BMMA_MAX")) g_bmma_max = atoi(e);
  if (const char* e = getenv("EXACT_TC_MIN")) g_tc_min = atoi(e);
  if (const char* e = getenv("EXACT_TC_VAR")) g_tc_var = atoi(e);
  cudaDeviceGetAttribute(&g_sms, cudaDevAttrMultiProcessorCount, 0);
  if (ws_bytes > g_part_bytes) {
    if (g_part) cudaFree(g_part);
    CK(cudaMalloc(&g_part, ws_bytes));
    g_part_bytes = ws_bytes;
  }
}
namespace {
__global__ void unswizzle_sf(const uint8_t* sf, uint8_t* out, int N, int K) {
  const int nkb = K / 16, nkt = (nkb + 3) / 4;
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < (size_t)N * nkb; i += (size_t)gridDim.x * blockDim.x)
    out[i] = sf[sfo((int)(i / nkb), (int)(i % nkb), nkt)];
}
}  // namespace
void gemv_prepare_fp4(Fp4W& w) {
  if (w.sfr) return;
  CK(cudaMalloc(&w.sfr, (size_t)w.N * (w.K / 16)));
  unswizzle_sf<<<1024, 256>>>(w.sf, w.sfr, w.N, w.K);  // legacy stream 0, like the loader
  CK(cudaDeviceSynchronize());
}
bool gemv_ok(int M, int K, bool fp4) { return M >= 1 && M <= GEMV_MAX && K % (fp4 ? 1024 : 512) == 0; }  // fp4 MMA chunk <= 1024
int g_bmma_max = 384;     // EXACT_BMMA_MAX: exact steps of up to this many rows take the in-register bf16 MMA passes
int g_gemv4_mma_min = 3;  // GEMV4_MMA_MIN: M at or above this takes the tensor-core kernel
void gemv_fp4(const Fp4Act& a, const Fp4W& w, bf16* D, const bf16* C, int M, cudaStream_t st) {
  if (M >= g_gemv4_mma_min) return launch_mma(a, w, D, C, M, st);
  dispatch<true>(a.q, a.sf, w.q, w.sfr, M, w.N, w.K, nullptr, nullptr, w.alpha_w / a.gin, C, D, st);
}
void gemv_fp8(const Fp8Act& a, const Fp8W& w, bf16* D, const bf16* C, int M, cudaStream_t st) {
  dispatch<false>((const uint8_t*)a.q, nullptr, (const uint8_t*)w.q, nullptr, M, w.N, w.K, a.scale, w.scale, 1.f, C, D,
                  st);
}

// ---------------------------------------------------------------------------------------------------------- exact
// bf16 activations (the `exact` preset): decode rows through the GEMV, larger steps through exact bf16 weight copies.
void gemv_fp4_x(const bf16* x, const Fp4W& w, bf16* D, const bf16* C, int M, cudaStream_t st) {
  if (M >= g_gemv4_mma_min) return launch_mma_impl<true>(nullptr, nullptr, x, w, w.alpha_w, D, C, M, st);
  dispatch<true, true>((const uint8_t*)x, nullptr, w.q, w.sfr, M, w.N, w.K, nullptr, nullptr, w.alpha_w, C, D, st);
}
void gemv_fp8_x(const bf16* x, const Fp8W& w, bf16* D, const bf16* C, int M, cudaStream_t st) {
  dispatch<false, true>((const uint8_t*)x, nullptr, (const uint8_t*)w.q, nullptr, M, w.N, w.K, nullptr, w.scale, 1.f, C,
                        D, st);
}
namespace {
// rows [n0, n0 + n) of a weight as exact bf16 (scales factored out: NVFP4 keeps e2m1 x e4m3, FP8 keeps e4m3)
__global__ void deq4_bf16(const uint8_t* __restrict__ q, const uint8_t* __restrict__ sfr, int K, int n0, int n,
                          bf16* __restrict__ out) {
  const size_t tot = (size_t)n * K / 2;
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < tot; i += (size_t)gridDim.x * blockDim.x) {
    const size_t r = i / (K / 2), kb = i % (K / 2), row = n0 + r;
    const uint8_t b = q[row * (K / 2) + kb];
    const float s = e4m3f(sfr[row * (K / 16) + kb * 2 / 16]);
    __half2_raw h = __nv_cvt_fp4x2_to_halfraw2((__nv_fp4x2_storage_t)b, __NV_E2M1);
    const float2 f = __half22float2(*reinterpret_cast<__half2*>(&h));
    *reinterpret_cast<__nv_bfloat162*>(out + r * K + kb * 2) = __float22bfloat162_rn(make_float2(f.x * s, f.y * s));
  }
}
__global__ void deq8_bf16(const uint8_t* __restrict__ q, int K, int n0, int n, bf16* __restrict__ out) {
  const size_t tot = (size_t)n * K / 2;
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < tot; i += (size_t)gridDim.x * blockDim.x) {
    const uint16_t b = *reinterpret_cast<const uint16_t*>(q + (size_t)n0 * K + i * 2);
    __half2_raw h = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)b, __NV_E4M3);
    const float2 f = __half22float2(*reinterpret_cast<__half2*>(&h));
    *reinterpret_cast<__nv_bfloat162*>(out + i * 2) = __float22bfloat162_rn(f);
  }
}
// D[m][n0 + j] = acc[m][j] * (alpha or alpha * nscale[n0 + j]) (+ C), one rounding to bf16
__global__ void epi_scale(const float* __restrict__ acc, int M, int n, int N, int n0, const float* nscale, float alpha,
                          const bf16* C, bf16* D) {
  const size_t tot = (size_t)M * n;
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < tot; i += (size_t)gridDim.x * blockDim.x) {
    const size_t m = i / n, j = i % n, o = m * N + n0 + j;
    float y = acc[i] * alpha * (nscale ? nscale[n0 + j] : 1.f);
    if (C) y += __bfloat162float(C[o]);
    D[o] = __float2bfloat16(y);
  }
}
bf16* g_wx = nullptr;   // exact weight slice scratch
float* g_acc = nullptr; // fp32 GEMM output slice
size_t g_wx_elems = 0, g_acc_elems = 0;
void exact_gemm(const bf16* x, bool fp4, const uint8_t* q, const uint8_t* sfr, const float* nscale, float alpha, int N,
                int K, bf16* D, const bf16* C, int M, cudaStream_t st) {
  const size_t cap = (size_t)256 << 20;  // weight elements per slice (512 MB of bf16)
  int nc = (int)std::min<size_t>(N, cap / K) / 128 * 128;
  if (nc <= 0) nc = std::min(N, 128);
  if ((size_t)nc * K > g_wx_elems) {
    if (g_wx) cudaFree(g_wx);
    g_wx_elems = (size_t)nc * K;
    CK(cudaMalloc(&g_wx, g_wx_elems * 2));
  }
  if ((size_t)M * nc > g_acc_elems) {
    if (g_acc) cudaFree(g_acc);
    g_acc_elems = (size_t)M * nc;
    CK(cudaMalloc(&g_acc, g_acc_elems * 4));
  }
  for (int n0 = 0; n0 < N; n0 += nc) {
    const int n = std::min(nc, N - n0);
    if (fp4) deq4_bf16<<<1024, 256, 0, st>>>(q, sfr, K, n0, n, g_wx);
    else deq8_bf16<<<1024, 256, 0, st>>>(q, K, n0, n, g_wx);
    gemm_bf16_f32(x, g_wx, g_acc, M, n, K, st);
    epi_scale<<<1024, 256, 0, st>>>(g_acc, M, n, N, n0, nscale, alpha, C, D);
  }
}

// ------------------------------------------------------------------------------------------- exact, 9..64 rows (bmma)
// The exact preset's verify batches (a few agents x 8 rows): bf16 activations x exact bf16 weight values on bf16 tensor
// cores, weights read once from the packed checkpoint bytes and converted in registers (no bf16 weight copy). Same
// layout as gemv4_mma: a warp owns 16 weight rows, a thread a contiguous run of k per superblock, and the activations
// use the same k permutation. NB n8 blocks of tokens (rows padded to 8 * NB with zeros in xrows).
// FP4: 32 k per thread per 128-k superblock (16 B per row); FP8: 16 k per thread per 64-k superblock (16 B per row).
constexpr int BNSB = 4;  // superblocks per chunk (weights in flight per thread: 2 rows x BNSB x 16 B + prefetch)
__device__ __forceinline__ uint32_t e8x2bf(uint32_t two) {  // 2 e4m3 bytes -> bf16x2 (exact)
  __half2_raw h = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(two & 0xffff), __NV_E4M3);
  return h2bf(*reinterpret_cast<uint32_t*>(&h));
}
uint32_t* g_xrows = nullptr;  // [64 rows][K] bf16
size_t g_xrows_k = 0;
__global__ void act_bf16_pad(const bf16* __restrict__ x, int M, int rows, int K, uint32_t* __restrict__ out) {
  const size_t tot = (size_t)rows * K / 4;
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < tot; i += (size_t)gridDim.x * blockDim.x) {
    const size_t m = i / (K / 4), k = (i % (K / 4)) * 4;
    const uint2 v = (int)m < M ? *reinterpret_cast<const uint2*>(x + m * K + k) : make_uint2(0u, 0u);
    *reinterpret_cast<uint2*>(out + (m * K + k) / 2) = v;
  }
}
template <bool FP4, int NB>
__global__ void __launch_bounds__(MWARPS * 32) exact_bmma(const uint32_t* __restrict__ xrows,
                                                          const uint8_t* __restrict__ wq, const uint8_t* __restrict__ wsf,
                                                          int M, int N, int K, int cper, float* __restrict__ part,
                                                          const float* __restrict__ wscale, float alpha, const bf16* C,
                                                          bf16* D) {
  constexpr int KT = FP4 ? 32 : 16, SBK = 4 * KT, CHK = SBK * BNSB, STEPS = KT / 4;  // k per thread, superblock, chunk
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int r0 = blockIdx.x * MROWS + warp * 16 + g, r1 = r0 + 8;
  const int ra = min(r0, N - 1), rb = min(r1, N - 1);
  const int nch = K / CHK, c0 = blockIdx.y * cper, c1 = min(nch, c0 + cper);
  const size_t rowb = FP4 ? K / 2 : K;
  const uint8_t* wa = wq + (size_t)ra * rowb;
  const uint8_t* wb = wq + (size_t)rb * rowb;
  float acc[NB][4];
#pragma unroll
  for (int b = 0; b < NB; b++) acc[b][0] = acc[b][1] = acc[b][2] = acc[b][3] = 0.f;
  uint4 A0[BNSB], A1[BNSB], N0[BNSB], N1[BNSB];
  uint16_t S0[BNSB], S1[BNSB], T0[BNSB], T1[BNSB];
  auto load = [&](int c, uint4* x0, uint4* x1, uint16_t* s0, uint16_t* s1) {
#pragma unroll
    for (int b = 0; b < BNSB; b++) {
      const int k = c * CHK + b * SBK + t * KT;
      x0[b] = ldw(wa + (FP4 ? k / 2 : k)), x1[b] = ldw(wb + (FP4 ? k / 2 : k));
      if (FP4) {
        s0[b] = *reinterpret_cast<const uint16_t*>(wsf + (size_t)ra * (K / 16) + k / 16);
        s1[b] = *reinterpret_cast<const uint16_t*>(wsf + (size_t)rb * (K / 16) + k / 16);
      }
    }
  };
  if (c0 < c1) load(c0, A0, A1, S0, S1);
  for (int c = c0; c < c1; c++) {
    if (c + 1 < c1) load(c + 1, N0, N1, T0, T1);
#pragma unroll
    for (int sb = 0; sb < BNSB; sb++) {
      const int k0 = c * CHK + sb * SBK + t * KT;  // this thread's KT k
      uint32_t a[STEPS][4];                        // A fragments per k16 step, exact bf16
      const uint32_t wa4[4] = {A0[sb].x, A0[sb].y, A0[sb].z, A0[sb].w}, wb4[4] = {A1[sb].x, A1[sb].y, A1[sb].z, A1[sb].w};
      if (FP4) {
        const uint32_t sa_lo = sc2(S0[sb] & 0xff), sa_hi = sc2(S0[sb] >> 8), sb_lo = sc2(S1[sb] & 0xff), sb_hi = sc2(S1[sb] >> 8);
#pragma unroll
        for (int s = 0; s < STEPS; s++) {
          const uint32_t wa_ = wa4[s / 2] >> ((s & 1) * 16), wb_ = wb4[s / 2] >> ((s & 1) * 16);
          const uint32_t sa = s < 4 ? sa_lo : sa_hi, sbb = s < 4 ? sb_lo : sb_hi;
          a[s][0] = h2bf(h2mul(cvt4(wa_), sa)), a[s][2] = h2bf(h2mul(cvt4(wa_ >> 8), sa));
          a[s][1] = h2bf(h2mul(cvt4(wb_), sbb)), a[s][3] = h2bf(h2mul(cvt4(wb_ >> 8), sbb));
        }
      } else {
#pragma unroll
        for (int s = 0; s < STEPS; s++) {  // 4 bytes of each row per step
          a[s][0] = e8x2bf(wa4[s]), a[s][2] = e8x2bf(wa4[s] >> 16);
          a[s][1] = e8x2bf(wb4[s]), a[s][3] = e8x2bf(wb4[s] >> 16);
        }
      }
#pragma unroll
      for (int b = 0; b < NB; b++) {
        const uint2* xr = reinterpret_cast<const uint2*>(xrows) + ((size_t)(8 * b + g) * K + k0) / 4;
#pragma unroll
        for (int s = 0; s < STEPS; s++) {
          const uint2 x = __ldg(xr + s);
          mma16816bf(acc[b], a[s][0], a[s][1], a[s][2], a[s][3], x.x, x.y);
        }
      }
    }
#pragma unroll
    for (int b = 0; b < BNSB; b++) A0[b] = N0[b], A1[b] = N1[b], S0[b] = T0[b], S1[b] = T1[b];
  }
#pragma unroll
  for (int b = 0; b < NB; b++)
#pragma unroll
    for (int i = 0; i < 4; i++) {
      const int n = i < 2 ? r0 : r1, m = 8 * b + 2 * t + (i & 1);
      if (n >= N || m >= M) continue;
      if (part) {
        part[((size_t)blockIdx.y * M + m) * N + n] = acc[b][i];
      } else {
        float y = FP4 ? acc[b][i] * alpha : acc[b][i] * wscale[n];
        if (C) y += __bfloat162float(C[(size_t)m * N + n]);
        D[(size_t)m * N + n] = __float2bfloat16(y);
      }
    }
}
template <bool FP4, int NB>
void launch_bmma(const bf16* x, const uint8_t* q, const uint8_t* sfr, const float* wscale, float alpha, int N, int K,
                 bf16* D, const bf16* C, int M, cudaStream_t st) {
  constexpr int CHK = (FP4 ? 128 : 64) * BNSB;
  const int rows = 8 * NB, gx = (N + MROWS - 1) / MROWS, nch = K / CHK;
  int S = 1;
  while (gx * S < 4 * g_sms && nch / (S * 2) >= 2) S *= 2;
  const int cper = (nch + S - 1) / S;
  S = (nch + cper - 1) / cper;
  float* part = nullptr;
  if (S > 1) {
    if ((size_t)S * M * N * 4 > g_part_bytes) DIE("exact_bmma: split workspace");
    part = g_part;
  }
  if ((size_t)K > g_xrows_k) {
    if (g_xrows) cudaFree(g_xrows);
    g_xrows_k = std::max<size_t>(K, 34816);
    CK(cudaMalloc(&g_xrows, g_xrows_k * 64 * 2));
  }
  act_bf16_pad<<<(rows * K / 4 + 255) / 256, 256, 0, st>>>(x, M, rows, K, g_xrows);
  exact_bmma<FP4, NB><<<dim3(gx, S), MWARPS * 32, 0, st>>>(g_xrows, q, sfr, M, N, K, cper, part, wscale, alpha, C, D);
  if (S > 1) gemv_reduce<FP4, 8><<<(M * N + 255) / 256, 256, 0, st>>>(part, S, M, N, nullptr, wscale, alpha, C, D);
}
// M rows in passes of <= 64 (C and D advance with the rows; in place C == D is fine: a pass writes only its rows)
template <bool FP4>
void bmma_rows(const bf16* x, const uint8_t* q, const uint8_t* sfr, const float* wscale, float alpha, int N, int K,
               bf16* D, const bf16* C, int M, cudaStream_t st) {
  for (int m0 = 0; m0 < M; m0 += 64) {
    const int m = std::min(64, M - m0);
    const bf16* xc = x + (size_t)m0 * K;
    bf16* Dc = D + (size_t)m0 * N;
    const bf16* Cc = C ? C + (size_t)m0 * N : nullptr;
    if (m <= 16) launch_bmma<FP4, 2>(xc, q, sfr, wscale, alpha, N, K, Dc, Cc, m, st);
    else if (m <= 32) launch_bmma<FP4, 4>(xc, q, sfr, wscale, alpha, N, K, Dc, Cc, m, st);
    else launch_bmma<FP4, 8>(xc, q, sfr, wscale, alpha, N, K, Dc, Cc, m, st);
  }
}
// ------------------------------------------------------------------------------- exact, large M (tiled, exact_tc)
// Prefill-sized exact steps: a cp.async-pipelined 128 (weight rows) x 128 (tokens) x 64 (k) tile GEMM on bf16 tensor
// cores that reads the packed checkpoint bytes into shared memory and converts each weight fragment to exact bf16 in
// registers (e2m1 x e4m3 scale in f16, exact; e4m3 as is), so there is no bf16 weight copy in global memory. 8 warps:
// WN along the weight rows x 8/WN along the tokens (default WN=8, 2 stages, 2 CTAs per SM: 41 / 48 KB smem). Thread t of a quad owns 16 contiguous k of each 64-k stage (one
// NVFP4 scale block) and presents them as the logical k slots of the 4 k16 steps; the activations use the same
// permutation (two 16-B shared reads per token per stage, XOR-swizzled rows). fp32 accumulation over the whole K in one CTA, then
// acc * alpha (NVFP4) or acc * wscale[n] (FP8) (+ C), one rounding to bf16.
constexpr int TBN = 128, TBM = 128, TBK = 64, TGM = 8;  // tile rows, tokens, k (max); M tiles per raster group
// smem: token rows of BK*2 bytes; for BK=64 the 16-B chunk c of row r is stored at c ^ (r & 7) (conflict-free reads)
template <bool FP4, int ST_, int BK, int BM = TBM, int BN = TBN> struct Tc {
  static constexpr int ST = ST_;                      // pipeline stages
  static constexpr int XP = BK * 2;                   // smem bytes per token row
  static constexpr int WB = FP4 ? BK / 2 : BK;        // weight bytes per row per stage
  static constexpr int SSB = BK > 64 ? BK / 16 : 4;  // scale bytes per row per stage (BK <= 64: the aligned 4 bytes)
  static constexpr int XS = BM * XP, WS = BN * WB, SS = FP4 ? BN * SSB : 0;
  static constexpr int STAGE = XS + WS + SS, SMEM = STAGE * ST;
};
__device__ __forceinline__ void cpa16(void* s, const void* g, int bytes) {  // bytes 16, or 0 = zero fill
  const uint32_t sa = (uint32_t)__cvta_generic_to_shared(s);
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(sa), "l"(g), "r"(bytes));
}
__device__ __forceinline__ void cpa8(void* s, const void* g) {
  const uint32_t sa = (uint32_t)__cvta_generic_to_shared(s);
  asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"(sa), "l"(g));
}
__device__ __forceinline__ void cpa4(void* s, const void* g) {
  const uint32_t sa = (uint32_t)__cvta_generic_to_shared(s);
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(sa), "l"(g));
}
__device__ __forceinline__ void bulk_pf(const void* g, int bytes) {  // L2 prefetch of [g, g + bytes): 16-B aligned
  asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;\n" ::"l"(g), "r"(bytes) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }
// f16x2 -> bf16x2 on the integer pipe (the conversion pipe is the scarce one). Exact for normal f16 values with at most 7
// mantissa bits and for zeros: every e2m1 x e4m3 product and every e4m3 value is one (min 2^-10, normal in f16).
__device__ __forceinline__ uint32_t h2bf_i(uint32_t h) {
  const uint32_t mag = (h >> 3) & 0x0fff0fffu;  // exponent + top 7 mantissa bits of each half
  return ((mag + 0x38003800u) & __vcmpne2(mag, 0u)) | (h & 0x80008000u);  // rebias 15 -> 127; zero stays zero
}
__device__ __forceinline__ uint32_t e8x2bf_i(uint32_t two) {  // 2 e4m3 bytes -> bf16x2 (exact)
  __half2_raw h = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(two & 0xffff), __NV_E4M3);
  return h2bf_i(*reinterpret_cast<uint32_t*>(&h));
}
template <int BYTES> __device__ __forceinline__ void lds_words(const uint8_t* p, uint32_t* w) {
  if constexpr (BYTES == 32) {
    const uint4 v = *reinterpret_cast<const uint4*>(p), u = *reinterpret_cast<const uint4*>(p + 16);
    w[0] = v.x, w[1] = v.y, w[2] = v.z, w[3] = v.w, w[4] = u.x, w[5] = u.y, w[6] = u.z, w[7] = u.w;
  } else if constexpr (BYTES == 16) { const uint4 v = *reinterpret_cast<const uint4*>(p); w[0] = v.x, w[1] = v.y, w[2] = v.z, w[3] = v.w; }
  else if constexpr (BYTES == 8) { const uint2 v = *reinterpret_cast<const uint2*>(p); w[0] = v.x, w[1] = v.y; }
  else w[0] = *reinterpret_cast<const uint32_t*>(p);
}

// PF (EXACT_GEMM2 only): prefetch the weight (and NVFP4 scale) bytes PF k tiles ahead into L2, so the cp.async of a
// weight stage hits L2 instead of waiting on DRAM with only ST - 1 stages in flight.
// SPLIT (EXACT_GEMM2 only): blockIdx.y takes k tiles [y * cper, (y + 1) * cper) and writes fp32 partials to part
// (reduced by gemv_reduce); SPLIT=false is the original kernel.
template <bool FP4, int WN, int ST, int MINB, int BK, bool IC, int BM, bool SPLIT = false, int BN = TBN, int PF = 0, int DIAG = 0, bool WP = false>
__global__ void __launch_bounds__(256, MINB) exact_tc(const bf16* __restrict__ x, const uint8_t* __restrict__ wq,
                                                      const uint8_t* __restrict__ wsf, const int M, const int N, const int K,
                                                      const float* __restrict__ wscale, float alpha, const bf16* C,
                                                      bf16* D, int cper = 0, float* __restrict__ part = nullptr) {
  using G = Tc<FP4, ST, BK, BM, BN>;
  // WP (EXACT_GEMM2, NVFP4 BK=128 only): the weights of two k tiles (128 B per row) are loaded together on even k tiles into
  // a 2-slot ring after the activation stages, so a weight row is read 128 B at a time without a bigger activation tile
  static_assert(!WP || (FP4 && BK == 128 && ST <= 3), "WP: NVFP4, BK=128, <= 3 stages (2 weight slots)");
  constexpr int WS_ = WP ? 0 : G::WS, STG = WP ? G::XS + G::SS : G::STAGE, WRING = ST * STG, WRS = WP ? 2 * G::WB : G::WB;
  constexpr int WM = 8 / WN, MT = BN / WN / 16, NB = BM / WM / 8;  // m16 tiles and n8 blocks per warp
  constexpr int KT = BK / 4, STEPS = KT / 4, WBT = FP4 ? KT / 2 : KT;  // k, k16 steps and weight bytes per thread
  constexpr int CH = BK / 8;                                           // 16-B activation chunks per token row
  extern __shared__ __align__(16) uint8_t sm[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int wn = warp % WN, wm = warp / WN;
  // grouped raster: TGM M tiles share each weight tile while it is in L2
  const int tm_all = (M + BM - 1) / BM, tn_all = N / BN, per_group = TGM * tn_all;
  const int bid = blockIdx.x, grp = bid / per_group, first = grp * TGM, gm = min(TGM, tm_all - first);
  const int tm = first + (bid % per_group) % gm, tn = (bid % per_group) / gm;
  const int n0 = tn * BN, m0 = tm * BM;
  int nk = K / BK;  // k tiles of this CTA
  static_assert(!SPLIT || BK >= 64, "split k offsets assume whole aligned scale words per k tile");
  if constexpr (SPLIT) {  // k tiles [kt0, kt0 + cper): offset the operand pointers, the row strides stay K
    const int kt0 = blockIdx.y * cper;
    nk = min(nk - kt0, cper);
    x += kt0 * BK, wq += (size_t)kt0 * Tc<FP4, ST, BK, BM, BN>::WB, wsf += FP4 ? kt0 * (BK / 16) : 0;
  }
  const size_t rowb = FP4 ? K / 2 : K;
  // BK=128 (16 chunks per row, a thread reads 4): bit 1 also flips in the upper half so the quarter-warp phases stay
  // conflict-free
  auto swz = [](int r, int c) { return BK == 64 ? c ^ (r & 7) : BK >= 128 ? c ^ (r & 7) ^ (((c >> 3) << 1) & 7) : c; };
  auto load = [&](int kt, int s) {
    if constexpr (DIAG == 2) return;  // diagnostics (exact_test only): 2 = no global loads
    uint8_t* b = sm + s * STG;
#pragma unroll
    for (int i = tid; i < BM * CH; i += 256) {
      if constexpr (DIAG == 3) break;  // 3 = weight loads only
      const int r = i / CH, c = i % CH, m = m0 + r;
      cpa16(b + r * G::XP + swz(r, c) * 16, x + (size_t)min(m, M - 1) * K + kt * BK + c * 8, m < M ? 16 : 0);
    }
    constexpr int CPR = G::WB / 16;
    if constexpr (DIAG == 4) return;  // 4 = activation loads only
    if constexpr (WP) {
      if (kt % 2 == 0) {  // tiles kt and kt + 1 (K % 256 == 0)
        uint8_t* wd = sm + WRING + ((kt >> 1) & 1) * BN * WRS;
#pragma unroll
        for (int i = tid; i < BN * 2 * CPR; i += 256) {
          const int r = i / (2 * CPR), c = i % (2 * CPR);
          cpa16(wd + r * WRS + c * 16, wq + (size_t)(n0 + r) * rowb + (size_t)kt * G::WB + c * 16, 16);
        }
      }
    } else {
#pragma unroll
    for (int i = tid; i < BN * CPR; i += 256) {
      const int r = i / CPR, c = i % CPR;
      cpa16(b + G::XS + r * G::WB + c * 16, wq + (size_t)(n0 + r) * rowb + (size_t)kt * G::WB + c * 16, 16);
    }
    }
    if constexpr (PF > 0) {  // every PFC tiles: bulk-prefetch this row's weight (and scale) bytes of tiles [kt + PFD, + PFC)
      constexpr int PFD = PF % 100, PFC = PF / 100 ? PF / 100 : 8;  // PF = distance + 100 * chunk (tiles)
      if (tid < BN && kt % PFC == 0 && kt + PFD < nk) {
        const int n = min(PFC, nk - kt - PFD);
        bulk_pf(wq + (size_t)(n0 + tid) * rowb + (size_t)(kt + PFD) * G::WB, n * G::WB);
        if (FP4) {  // scale bytes [(kt + PFD) * 4, + n * 4) widened to 16-B alignment (K / 16 is a multiple of 16 here)
          const int b0 = (kt + PFD) * (BK / 16) & ~15, b1 = min(K / 16, ((kt + PFD + n) * (BK / 16) + 15) & ~15);
          bulk_pf(wsf + (size_t)(n0 + tid) * (K / 16) + b0, b1 - b0);
        }
      }
    }
    // scales: the aligned 4 bytes holding this stage's BK/16 blocks
    if constexpr (BK == 256) {
      if (FP4 && tid < BN) cpa16(b + G::XS + G::WS + tid * 16, wsf + (size_t)(n0 + tid) * (K / 16) + kt * 16, 16);
    } else if constexpr (BK == 128) {
      if (FP4 && tid < BN) cpa8(b + G::XS + WS_ + tid * 8, wsf + (size_t)(n0 + tid) * (K / 16) + kt * 8);
    } else {
      if (FP4 && tid < BN) cpa4(b + G::XS + G::WS + tid * 4, wsf + (size_t)(n0 + tid) * (K / 16) + (kt * BK / 16 & ~3));
    }
  };
  float acc[MT][NB][4];
#pragma unroll
  for (int i = 0; i < MT; i++)
#pragma unroll
    for (int j = 0; j < NB; j++) acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.f;
  if constexpr (PF > 0) {  // tiles [0, PF): the loop's prefetches start at PF
    if (tid < BN) {
      const int n = min(PF % 100, nk);
      bulk_pf(wq + (size_t)(n0 + tid) * rowb, n * G::WB);
      if (FP4) bulk_pf(wsf + (size_t)(n0 + tid) * (K / 16), min(K / 16, (n * (BK / 16) + 15) & ~15));
    }
  }
#pragma unroll
  for (int s = 0; s < ST - 1; s++) {
    if (s < nk) load(s, s);
    cp_commit();
  }
  for (int kt = 0; kt < nk; kt++) {
    cp_wait<ST - 2>();
    __syncthreads();
    if (kt + ST - 1 < nk) load(kt + ST - 1, (kt + ST - 1) % ST);
    cp_commit();
    if constexpr (DIAG == 1 || DIAG >= 3) continue;  // diagnostics: 1 = loads and barriers only
    const uint8_t* b = sm + (kt % ST) * STG;
    const uint8_t* wbase = WP ? sm + WRING + ((kt >> 1) & 1) * BN * WRS + (kt & 1) * G::WB : b + G::XS;
    // this thread's first scale block within the stage's scale bytes (BK <= 64: the loaded aligned 4 bytes)
    const int sbyte = BK >= 128 ? t * (KT / 16) : (kt * BK / 16 & 3) + t * KT / 16;
    uint32_t a[MT][STEPS][4];  // [m16][k16 step][fragment reg], exact bf16
#pragma unroll
    for (int mt = 0; mt < MT; mt++) {
      const int ra = wn * MT * 16 + mt * 16 + g, rb = ra + 8;
      uint32_t wa[WBT / 4], wb[WBT / 4];
      lds_words<WBT>(wbase + ra * WRS + t * WBT, wa);
      lds_words<WBT>(wbase + rb * WRS + t * WBT, wb);
      if (FP4) {
        const uint8_t* sp = b + G::XS + WS_;
        constexpr int NSB = KT >= 16 ? KT / 16 : 1;  // scale blocks per thread (BK >= 128: 2 or 4)
        uint32_t sas[NSB], sbs[NSB];
#pragma unroll
        for (int j = 0; j < NSB; j++) sas[j] = sc2(sp[ra * G::SSB + sbyte + j]), sbs[j] = sc2(sp[rb * G::SSB + sbyte + j]);
#pragma unroll
        for (int s = 0; s < STEPS; s++) {
          const uint32_t sa = sas[s / 4 < NSB ? s / 4 : 0], sb = sbs[s / 4 < NSB ? s / 4 : 0];  // 4 k per step
          const uint32_t wa_ = wa[s / 2] >> ((s & 1) * 16), wb_ = wb[s / 2] >> ((s & 1) * 16);
          if (IC) {
            a[mt][s][0] = h2bf_i(h2mul(cvt4(wa_), sa)), a[mt][s][2] = h2bf_i(h2mul(cvt4(wa_ >> 8), sa));
            a[mt][s][1] = h2bf_i(h2mul(cvt4(wb_), sb)), a[mt][s][3] = h2bf_i(h2mul(cvt4(wb_ >> 8), sb));
          } else {
            a[mt][s][0] = h2bf(h2mul(cvt4(wa_), sa)), a[mt][s][2] = h2bf(h2mul(cvt4(wa_ >> 8), sa));
            a[mt][s][1] = h2bf(h2mul(cvt4(wb_), sb)), a[mt][s][3] = h2bf(h2mul(cvt4(wb_ >> 8), sb));
          }
        }
      } else {
#pragma unroll
        for (int s = 0; s < STEPS; s++) {
          if (IC) {
            a[mt][s][0] = e8x2bf_i(wa[s]), a[mt][s][2] = e8x2bf_i(wa[s] >> 16);
            a[mt][s][1] = e8x2bf_i(wb[s]), a[mt][s][3] = e8x2bf_i(wb[s] >> 16);
          } else {
            a[mt][s][0] = e8x2bf(wa[s]), a[mt][s][2] = e8x2bf(wa[s] >> 16);
            a[mt][s][1] = e8x2bf(wb[s]), a[mt][s][3] = e8x2bf(wb[s] >> 16);
          }
        }
      }
    }
#pragma unroll
    for (int nb = 0; nb < NB; nb++) {
      const int r = wm * NB * 8 + nb * 8 + g;
      const uint8_t* xr = b + r * G::XP;
      uint32_t xb[2 * STEPS];
#pragma unroll
      for (int h = 0; h < KT / 8; h++) lds_words<16>(xr + swz(r, t * (KT / 8) + h) * 16, xb + 4 * h);
#pragma unroll
      for (int s = 0; s < STEPS; s++)
#pragma unroll
        for (int mt = 0; mt < MT; mt++)
          mma16816bf(acc[mt][nb], a[mt][s][0], a[mt][s][1], a[mt][s][2], a[mt][s][3], xb[2 * s], xb[2 * s + 1]);
    }
  }
  cp_wait<0>();
#pragma unroll
  for (int mt = 0; mt < MT; mt++)
#pragma unroll
    for (int nb = 0; nb < NB; nb++)
#pragma unroll
      for (int i = 0; i < 4; i++) {
        const int n = n0 + wn * MT * 16 + mt * 16 + g + (i < 2 ? 0 : 8), m = m0 + wm * NB * 8 + nb * 8 + 2 * t + (i & 1);
        if (m >= M) continue;
        if constexpr (SPLIT) {
          if (part) { part[((size_t)blockIdx.y * M + m) * N + n] = acc[mt][nb][i]; continue; }
        }
        float y = FP4 ? acc[mt][nb][i] * alpha : acc[mt][nb][i] * wscale[n];
        if (C) y += __bfloat162float(C[(size_t)m * N + n]);
        D[(size_t)m * N + n] = __float2bfloat16(y);
      }
}
template <bool FP4, int WN, int ST, int MINB, int BK = 64, bool IC = false, int BM = TBM>
void launch_tc_v(const bf16* x, const uint8_t* q, const uint8_t* sfr, const float* wscale, float alpha, int N, int K,
                 bf16* D, const bf16* C, int M, cudaStream_t st) {
  static bool attr = false;
  auto kf = exact_tc<FP4, WN, ST, MINB, BK, IC, BM>;
  constexpr int SM = Tc<FP4, ST, BK, BM>::SMEM;
  if (!attr) {
    CK(cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, SM));
    attr = true;
  }
  const int tiles = (M + BM - 1) / BM * (N / TBN);
  kf<<<tiles, 256, SM, st>>>(x, q, sfr, M, N, K, wscale, alpha, C, D, 0, nullptr);
}
}  // namespace
int g_tc_var = 0;  // EXACT_TC_VAR: exact_tc variant (tuning; 0 = default)
namespace {
template <bool FP4>
void launch_tc(const bf16* x, const uint8_t* q, const uint8_t* sfr, const float* wscale, float alpha, int N, int K,
               bf16* D, const bf16* C, int M, cudaStream_t st) {
  switch (g_tc_var) {  // tuning record (exact_test var, 2026-11-24): all variants are bit-identical except BK=32
    case 9: return launch_tc_v<FP4, 4, FP4 ? 4 : 3, 1>(x, q, sfr, wscale, alpha, N, K, D, C, M, st);  // first version's tiling (now swizzled)
    case 7: return launch_tc_v<FP4, 8, 4, 2, 32>(x, q, sfr, wscale, alpha, N, K, D, C, M, st);      // BK=32: 0.70x
    case 11: return launch_tc_v<FP4, 8, 2, 1, 64, FP4, 256>(x, q, sfr, wscale, alpha, N, K, D, C, M, st);  // 256 tokens: 0.91x
    default: return launch_tc_v<FP4, 8, 2, 2, 64, FP4>(x, q, sfr, wscale, alpha, N, K, D, C, M, st);  // 2 CTAs per SM
  }
}
}  // namespace
// ------------------------------------------------------------------ exact, opt-in verify-sized tile GEMM (EXACT_GEMM2)
// EXACT_GEMM2=1: exact steps of EXACT_GEMM2_MIN..EXACT_GEMM2_MAX rows (default 16..128: verify batches of 2-16 agents x 8
// rows) take exact_tc with a 128-k tile (BK=128) instead of exact_bmma (< 128 rows) or exact_tc's 64-k tile. At these row
// counts the GEMM is bound by the weight stream: one stage of exact_tc reads 32 B (NVFP4) / 64 B (FP8) per weight row,
// and the scattered DRAM accesses ran at ~140-185 GB/s; 64 / 128 B per row per stage stream faster. Tiles: <= 64 rows:
// 64 tokens, 3 stages, 1 CTA/SM; 65..128 rows: NVFP4 128 tokens x 2 stages, FP8 64 tokens x 2 stages (1 CTA/SM).
// Same math as exact_tc (exact bf16 weight values, fp32 accumulation, one rounding of acc * scale (+ C)); the k16 groups
// and the summation order change, so bits change (no extra rounding). EXACT_GEMM2_VAR picks a tuning variant;
// EXACT_GEMM2_SPLIT > 1 splits k over gridDim.y (fp32 partials summed in order by gemv_reduce; 0 = pick by waves; it never
// helped here, so the default is 1).
int g_gemm2 = 0, g_gemm2_min = 16, g_gemm2_max = 128, g_gemm2_split = 1, g_gemm2_var = 0;
namespace {
template <bool FP4, int WN, int ST, int MINB, int BM, bool IC, int BN = TBN, int PF = 0, int DIAG = 0, int BK = 64,
          bool WP = false>
void launch_tc2_v(const bf16* x, const uint8_t* q, const uint8_t* sfr, const float* wscale, float alpha, int N, int K,
                  bf16* D, const bf16* C, int M, cudaStream_t st) {
  if (K % (WP ? 2 * BK : BK)) return launch_tc_v<FP4, 8, 2, 2, 64, FP4>(x, q, sfr, wscale, alpha, N, K, D, C, M, st);
  static bool attr = false;
  static int resident = 0;
  auto kf = exact_tc<FP4, WN, ST, MINB, BK, IC, BM, true, BN, PF, DIAG, WP>;
  auto k1 = exact_tc<FP4, WN, ST, MINB, BK, IC, BM, false, BN, PF, DIAG, WP>;  // S = 1: no split bookkeeping (fewer registers)
  using G = Tc<FP4, ST, BK, BM, BN>;
  constexpr int SM = WP ? ST * (G::XS + G::SS) + 2 * BN * 2 * G::WB : G::SMEM;
  if (N % BN) return launch_tc_v<FP4, 8, 2, 2, 64, FP4>(x, q, sfr, wscale, alpha, N, K, D, C, M, st);
  if (!attr) {
    CK(cudaFuncSetAttribute(k1, cudaFuncAttributeMaxDynamicSharedMemorySize, SM));
    CK(cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, SM));
    resident = resident_ctas(kf, 256, SM);
    attr = true;
  }
  const int tiles = (M + BM - 1) / BM * (N / BN), nk = K / BK;
  int S = WP ? 1 : g_gemm2_split;  // WP: k tiles in pairs, no split
  if (S <= 0) {  // fewest splits that reach the best wave efficiency, each split at least 16 k tiles (1024 k)
    S = 1;
    double best = -1;
    for (int s = 1; s <= 8 && nk / s >= 16; s++) {
      const long ctas = (long)tiles * s, waves = (ctas + resident - 1) / resident;
      const double e = (double)ctas / (waves * resident) / (1.0 + 0.04 * (s - 1));  // partial traffic + reduce
      if (e > best + 1e-3) best = e, S = s;
    }
  }
  while (S > 1 && (size_t)S * M * N * 4 > g_part_bytes) S--;
  S = std::max(1, std::min(S, nk));
  const int cper = (nk + S - 1) / S;
  S = (nk + cper - 1) / cper;
  if (S == 1) return k1<<<tiles, 256, SM, st>>>(x, q, sfr, M, N, K, wscale, alpha, C, D, 0, nullptr);
  float* part = g_part;
  kf<<<dim3(tiles, S), 256, SM, st>>>(x, q, sfr, M, N, K, wscale, alpha, C, D, cper, part);
  if (S > 1) gemv_reduce<FP4, 8><<<(M * N + 255) / 256, 256, 0, st>>>(part, S, M, N, nullptr, wscale, alpha, C, D);
}
template <bool FP4>
void launch_tc2(const bf16* x, const uint8_t* q, const uint8_t* sfr, const float* wscale, float alpha, int N, int K,
                bf16* D, const bf16* C, int M, cudaStream_t st) {
  // variants: tuning record in the development notes "S-c2" (exact_test c2 and check bench, a DGX Spark 2026-11-28); 0 = the chosen policy
  switch (g_gemm2_var) {
    case 0:
      if (M <= 64) return launch_tc2_v<FP4, 8, 3, 1, 64, FP4, 128, 0, 0, 128>(x, q, sfr, wscale, alpha, N, K, D, C, M, st);
      if constexpr (FP4) return launch_tc2_v<FP4, 8, 2, 1, 128, FP4, 128, 0, 0, 128>(x, q, sfr, wscale, alpha, N, K, D, C, M, st);
      else return launch_tc2_v<FP4, 8, 2, 1, 64, FP4, 128, 0, 0, 128>(x, q, sfr, wscale, alpha, N, K, D, C, M, st);
    // BK=64 (exact_tc's k tile): 1 = 64 tokens 4 stages, 3 = exact_tc's tiling through the split kernel, 4 = 256 weight
    // rows, 40 = 4 stages at 1 CTA per SM, 11 = per-row prefetch.global.L2 8 tiles ahead, 31 = bulk L2 prefetch
    case 1: return launch_tc2_v<FP4, 8, 4, 2, 64, FP4>(x, q, sfr, wscale, alpha, N, K, D, C, M, st);
    case 3: return launch_tc2_v<FP4, 8, 2, 2, 128, FP4>(x, q, sfr, wscale, alpha, N, K, D, C, M, st);
    case 4: return launch_tc2_v<FP4, 8, 3, 1, 128, FP4, 256>(x, q, sfr, wscale, alpha, N, K, D, C, M, st);
    case 40: return launch_tc2_v<FP4, 8, 4, 1, 128, FP4>(x, q, sfr, wscale, alpha, N, K, D, C, M, st);
    case 11: return launch_tc2_v<FP4, 8, 2, 2, 128, FP4, 128, 8>(x, q, sfr, wscale, alpha, N, K, D, C, M, st);
    case 31: return launch_tc2_v<FP4, 8, 2, 2, 128, FP4, 128, 404>(x, q, sfr, wscale, alpha, N, K, D, C, M, st);
    // diagnostics (exact_tc's tiling; wrong results): 21 = loads only, 22 = MMA/convert only, 23 = weight loads only,
    // 24 = activation loads only
    case 21: return launch_tc2_v<FP4, 8, 2, 2, 128, FP4, 128, 0, 1>(x, q, sfr, wscale, alpha, N, K, D, C, M, st);
    case 22: return launch_tc2_v<FP4, 8, 2, 2, 128, FP4, 128, 0, 2>(x, q, sfr, wscale, alpha, N, K, D, C, M, st);
    case 23: return launch_tc2_v<FP4, 8, 2, 2, 128, FP4, 128, 0, 3>(x, q, sfr, wscale, alpha, N, K, D, C, M, st);
    case 24: return launch_tc2_v<FP4, 8, 2, 2, 128, FP4, 128, 0, 4>(x, q, sfr, wscale, alpha, N, K, D, C, M, st);
    // BK=128 (64 B of NVFP4 / 128 B of FP8 per weight row per stage), NVFP4 | FP8 tilings (tokens x stages x CTAs/SM):
    // 50 = 64x3x1 | 64x4x2 (BK=64), 52 = 128x2x1 | 128x3x1 (BK=64), 60 = 64x3x1 | 64x3x1, 61 = 128x2x1 | 64x2x1,
    // 62 = 64x3x1 | 32x4x1, 63 = 64x3x1 | 128x2x1; 70 = NVFP4 BK=256 32x2x1 | as 60
    case 50: if constexpr (FP4) return launch_tc2_v<FP4, 8, 3, 1, 64, FP4, 128, 0, 0, 128>(x, q, sfr, wscale, alpha, N, K, D, C, M, st);
             else return launch_tc2_v<FP4, 8, 4, 2, 64, FP4>(x, q, sfr, wscale, alpha, N, K, D, C, M, st);
    case 52: if constexpr (FP4) return launch_tc2_v<FP4, 8, 2, 1, 128, FP4, 128, 0, 0, 128>(x, q, sfr, wscale, alpha, N, K, D, C, M, st);
             else return launch_tc2_v<FP4, 8, 3, 1, 128, FP4>(x, q, sfr, wscale, alpha, N, K, D, C, M, st);
    case 60: return launch_tc2_v<FP4, 8, 3, 1, 64, FP4, 128, 0, 0, 128>(x, q, sfr, wscale, alpha, N, K, D, C, M, st);
    case 61: if constexpr (FP4) return launch_tc2_v<FP4, 8, 2, 1, 128, FP4, 128, 0, 0, 128>(x, q, sfr, wscale, alpha, N, K, D, C, M, st);
             else return launch_tc2_v<FP4, 8, 2, 1, 64, FP4, 128, 0, 0, 128>(x, q, sfr, wscale, alpha, N, K, D, C, M, st);
    case 62: if constexpr (FP4) return launch_tc2_v<FP4, 8, 3, 1, 64, FP4, 128, 0, 0, 128>(x, q, sfr, wscale, alpha, N, K, D, C, M, st);
             else return launch_tc2_v<FP4, 8, 4, 1, 32, FP4, 128, 0, 0, 128>(x, q, sfr, wscale, alpha, N, K, D, C, M, st);
    case 63: if constexpr (FP4) return launch_tc2_v<FP4, 8, 3, 1, 64, FP4, 128, 0, 0, 128>(x, q, sfr, wscale, alpha, N, K, D, C, M, st);
             else return launch_tc2_v<FP4, 8, 2, 1, 128, FP4, 128, 0, 0, 128>(x, q, sfr, wscale, alpha, N, K, D, C, M, st);
    case 70: if constexpr (FP4) return launch_tc2_v<FP4, 8, 2, 1, 32, FP4, 128, 0, 0, 256>(x, q, sfr, wscale, alpha, N, K, D, C, M, st);
             else return launch_tc2_v<FP4, 8, 3, 1, 64, FP4, 128, 0, 0, 128>(x, q, sfr, wscale, alpha, N, K, D, C, M, st);
    // 86 = candidate policy 2: <= 64 rows as 80, 65..128 as 0, 129..256 as 84 (with EXACT_GEMM2_MAX=256)
    case 86:
      if (M <= 64) {
        if constexpr (FP4) return launch_tc2_v<FP4, 8, 3, 1, 64, FP4, 128, 0, 0, 128, true>(x, q, sfr, wscale, alpha, N, K, D, C, M, st);
        else return launch_tc2_v<FP4, 8, 3, 1, 64, FP4, 128, 0, 0, 128>(x, q, sfr, wscale, alpha, N, K, D, C, M, st);
      }
      if (M <= 128) {
        if constexpr (FP4) return launch_tc2_v<FP4, 8, 2, 1, 128, FP4, 128, 0, 0, 128>(x, q, sfr, wscale, alpha, N, K, D, C, M, st);
        else return launch_tc2_v<FP4, 8, 2, 1, 64, FP4, 128, 0, 0, 128>(x, q, sfr, wscale, alpha, N, K, D, C, M, st);
      }
      if constexpr (FP4) return launch_tc_v<FP4, 8, 2, 2, 64, FP4>(x, q, sfr, wscale, alpha, N, K, D, C, M, st);
      else return launch_tc2_v<FP4, 8, 2, 1, 128, FP4, 128, 0, 0, 128>(x, q, sfr, wscale, alpha, N, K, D, C, M, st);
    // 87 = 256 tokens per CTA (one M tile at 256 rows: each weight tile read and converted once), BK=64, 2 stages
    case 87: return launch_tc2_v<FP4, 8, 2, 1, 256, FP4>(x, q, sfr, wscale, alpha, N, K, D, C, M, st);
    // WP (NVFP4 weights 2 k tiles = 128 B per row at a time, own 2-slot ring): NVFP4 tokens x stages | FP8
    // 80 = 64x3 | 64x3 BK=128, 81 = 128x2 | 64x2 BK=128, 82 = 32x3 | 64x3, 83 = 64x2 | 64x3;
    // 256-row candidates: 84 = exact_tc (NVFP4) | 128x2 BK=128, 85 = WP 128x2 | 128x2 BK=128
    case 80: if constexpr (FP4) return launch_tc2_v<FP4, 8, 3, 1, 64, FP4, 128, 0, 0, 128, true>(x, q, sfr, wscale, alpha, N, K, D, C, M, st);
             else return launch_tc2_v<FP4, 8, 3, 1, 64, FP4, 128, 0, 0, 128>(x, q, sfr, wscale, alpha, N, K, D, C, M, st);
    case 81: if constexpr (FP4) return launch_tc2_v<FP4, 8, 2, 1, 128, FP4, 128, 0, 0, 128, true>(x, q, sfr, wscale, alpha, N, K, D, C, M, st);
             else return launch_tc2_v<FP4, 8, 2, 1, 64, FP4, 128, 0, 0, 128>(x, q, sfr, wscale, alpha, N, K, D, C, M, st);
    case 82: if constexpr (FP4) return launch_tc2_v<FP4, 8, 3, 1, 32, FP4, 128, 0, 0, 128, true>(x, q, sfr, wscale, alpha, N, K, D, C, M, st);
             else return launch_tc2_v<FP4, 8, 3, 1, 64, FP4, 128, 0, 0, 128>(x, q, sfr, wscale, alpha, N, K, D, C, M, st);
    case 83: if constexpr (FP4) return launch_tc2_v<FP4, 8, 2, 1, 64, FP4, 128, 0, 0, 128, true>(x, q, sfr, wscale, alpha, N, K, D, C, M, st);
             else return launch_tc2_v<FP4, 8, 3, 1, 64, FP4, 128, 0, 0, 128>(x, q, sfr, wscale, alpha, N, K, D, C, M, st);
    case 84: if constexpr (FP4) return launch_tc_v<FP4, 8, 2, 2, 64, FP4>(x, q, sfr, wscale, alpha, N, K, D, C, M, st);
             else return launch_tc2_v<FP4, 8, 2, 1, 128, FP4, 128, 0, 0, 128>(x, q, sfr, wscale, alpha, N, K, D, C, M, st);
    case 85: if constexpr (FP4) return launch_tc2_v<FP4, 8, 2, 1, 128, FP4, 128, 0, 0, 128, true>(x, q, sfr, wscale, alpha, N, K, D, C, M, st);
             else return launch_tc2_v<FP4, 8, 2, 1, 128, FP4, 128, 0, 0, 128>(x, q, sfr, wscale, alpha, N, K, D, C, M, st);
    default: DIE("EXACT_GEMM2_VAR=%d: no such variant", g_gemm2_var);
  }
}
}  // namespace
static bool tc2_ok(int M, int N, int K) {
  return g_gemm2 && M >= g_gemm2_min && M <= g_gemm2_max && N % TBN == 0 && K % 128 == 0;
}
int g_tc_min = 128;  // EXACT_TC_MIN: exact steps of at least this many rows take exact_tc (shapes permitting)
static bool tc_ok(int M, int N, int K) { return M >= g_tc_min && N % TBN == 0 && K % TBK == 0; }  // K % 64: scale words
void exact_fp4(const bf16* x, const Fp4W& w, bf16* D, const bf16* C, int M, cudaStream_t st) {
  if (tc2_ok(M, w.N, w.K)) return launch_tc2<true>(x, w.q, w.sfr, nullptr, w.alpha_w, w.N, w.K, D, C, M, st);
  if (tc_ok(M, w.N, w.K)) return launch_tc<true>(x, w.q, w.sfr, nullptr, w.alpha_w, w.N, w.K, D, C, M, st);
  if (M <= g_bmma_max && w.K % 512 == 0) return bmma_rows<true>(x, w.q, w.sfr, nullptr, w.alpha_w, w.N, w.K, D, C, M, st);
  exact_gemm(x, true, w.q, w.sfr, nullptr, w.alpha_w, w.N, w.K, D, C, M, st);
}
void exact_fp8(const bf16* x, const Fp8W& w, bf16* D, const bf16* C, int M, cudaStream_t st) {
  if (tc2_ok(M, w.N, w.K)) return launch_tc2<false>(x, (const uint8_t*)w.q, nullptr, w.scale, 1.f, w.N, w.K, D, C, M, st);
  if (tc_ok(M, w.N, w.K)) return launch_tc<false>(x, (const uint8_t*)w.q, nullptr, w.scale, 1.f, w.N, w.K, D, C, M, st);
  if (M <= g_bmma_max && w.K % 256 == 0) return bmma_rows<false>((const bf16*)x, (const uint8_t*)w.q, nullptr, w.scale, 1.f, w.N, w.K, D, C, M, st);
  exact_gemm(x, false, (const uint8_t*)w.q, nullptr, w.scale, 1.f, w.N, w.K, D, C, M, st);
}

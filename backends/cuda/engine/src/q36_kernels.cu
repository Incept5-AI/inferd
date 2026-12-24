// Qwen3.6-35B-A3B kernels for GB10 (sm_121a), -DQ36 builds only. The routed-expert GEMMs are ink_kernels.cu's exact
// grouped kernels (k_moe_gemm / k_moe_gemm2 / k_moe_gemv: weights dequantized exactly to bf16, bf16 tensor cores or CUDA
// cores, fp32 accumulation, one rounding) with two changes: the scale applied in the epilogue is per output row (rs:
// NVFP4 1 / weight_global_scale, FP8 the per-channel weight scale), and the FP8 weights have no block scales (the
// checkpoint's layers 32-39 experts are FP8 per channel, the rest NVFP4). SwiGLU is plain silu (no softcaps), on gate /
// up rows interleaved at load (row 2i = gate i, 2i + 1 = up i).
#include "q36_kernels.h"
#include "quant.cuh"
#include <cuda_fp4.h>
#include <cuda_fp16.h>

using namespace q36;

namespace {
__device__ __forceinline__ float bf(bf16 x) { return __bfloat162float(x); }
__device__ __forceinline__ float rbf(float v) { return __bfloat162float(__float2bfloat16(v)); }
__device__ __forceinline__ float warp_sum(float v) {
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(~0u, v, o);
  return v;
}
__device__ __forceinline__ float warp_max(float v) {
  for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(~0u, v, o));
  return v;
}
// h = bf16(bf16(silu(g)) * u) with g, u the bf16 GEMM outputs (the Metal moe_silu_mul / kernels.cu silu_mul_bf16)
__device__ __forceinline__ float swiglu1(float g, float u) { return rbf(rbf(g / (1.f + __expf(-g))) * u); }

// ---------------------------------------------------------------------------------------------------------- routing
// one block per token, thread = expert
__global__ __launch_bounds__(NE) void k_route(const bf16* lg, int* idx, float* wt, float* sg) {
  __shared__ float p[NE], red[NE / 32];
  __shared__ int sel[TOPK];
  const int r = blockIdx.x, e = threadIdx.x, lane = e & 31, w = e >> 5;
  const float l = bf(lg[(size_t)r * RN + e]);
  float m = warp_max(l);
  if (lane == 0) red[w] = m;
  __syncthreads();
  m = red[0];
  for (int i = 1; i < NE / 32; i++) m = fmaxf(m, red[i]);
  __syncthreads();
  const float x = expf(l - m);
  float s = warp_sum(x);
  if (lane == 0) red[w] = s;
  __syncthreads();
  s = 0.f;
  for (int i = 0; i < NE / 32; i++) s += red[i];
  const float me = x / s;
  p[e] = me;
  __syncthreads();
  int rank = 0;
  for (int j = 0; j < NE; j++) rank += (p[j] > me || (p[j] == me && j < e)) ? 1 : 0;
  if (rank < TOPK) sel[rank] = e;
  __syncthreads();
  if (e != 0) return;
  float tot = 0.f;
  for (int j = 0; j < TOPK; j++) tot += p[sel[j]];
  for (int j = 0; j < TOPK; j++) {
    idx[r * TOPK + j] = sel[j];
    wt[r * TOPK + j] = p[sel[j]] / tot;
  }
  sg[r] = 1.f / (1.f + expf(-bf(lg[(size_t)r * RN + NE])));
}

// inclusive scan over the NE threads of a block (Hillis-Steele in shared memory)
__device__ __forceinline__ int block_scan_incl(int v, int* sh) {
  const int e = threadIdx.x;
  sh[e] = v;
  __syncthreads();
  for (int o = 1; o < NE; o <<= 1) {
    const int t = e >= o ? sh[e - o] : 0;
    __syncthreads();
    sh[e] += t;
    __syncthreads();
  }
  const int r = sh[e];
  __syncthreads();
  return r;
}
// expert e's offsets and its tiles of <= TM pairs (parallel over experts; the serial lists of ink_kernels.cu cost
// ~13 us per layer at decode)
__device__ __forceinline__ int offs_tiles(int c, int TM, int* offs, int* tiles, int* ntiles, int* sh) {
  const int e = threadIdx.x;
  const int ci = block_scan_incl(c, sh), o = ci - c;
  offs[e] = o;
  if (e == NE - 1) offs[NE] = ci;
  const int nt = (c + TM - 1) / TM, ti = block_scan_incl(nt, sh), t0 = ti - nt;
  for (int i = 0; i < nt; i++) {
    tiles[3 * (t0 + i)] = e;
    tiles[3 * (t0 + i) + 1] = o + i * TM;
    tiles[3 * (t0 + i) + 2] = min(TM, c - i * TM);
  }
  if (e == NE - 1) *ntiles = ti;
  return o;
}
// ---- stable counting sort of the pairs by expert (ink_kernels.cu, NE = 256)
__global__ __launch_bounds__(NE) void k_sort_hist(const int* idx, int R, int* hist) {
  __shared__ int sidx[1024];
  const int e = threadIdx.x, b = blockIdx.x * 1024, n = min(1024, R - b);
  for (int i = e; i < n; i += NE) sidx[i] = idx[b + i];
  __syncthreads();
  int c = 0;
  for (int i = 0; i < n; i++) c += sidx[i] == e;
  hist[blockIdx.x * NE + e] = c;
}
__global__ __launch_bounds__(NE) void k_sort_base(int* hist, int nch, int TM, int* offs, int* tiles, int* ntiles) {
  __shared__ int sh[NE];
  const int e = threadIdx.x;
  int c = 0;
  for (int k = 0; k < nch; k++) c += hist[k * NE + e];
  int run = offs_tiles(c, TM, offs, tiles, ntiles, sh);
  for (int k = 0; k < nch; k++) { const int t = hist[k * NE + e]; hist[k * NE + e] = run; run += t; }
}
__global__ __launch_bounds__(NE) void k_sort_scatter(const int* idx, int R, const int* base, int* perm, int* inv) {
  __shared__ int sidx[1024];
  const int e = threadIdx.x, b = blockIdx.x * 1024, n = min(1024, R - b);
  for (int i = e; i < n; i += NE) sidx[i] = idx[b + i];
  __syncthreads();
  int p = base[blockIdx.x * NE + e];
  for (int i = 0; i < n; i++)
    if (sidx[i] == e) { perm[p] = b + i; inv[b + i] = p; p++; }
}
__global__ __launch_bounds__(NE) void k_moe_sort(const int* idx, int R, int TM, int* offs, int* perm, int* inv,
                                                int* tiles, int* ntiles) {
  __shared__ int cnt[NE + 1];
  __shared__ int sidx[1024];
  const int e = threadIdx.x;
  int c = 0;
  for (int b = 0; b < R; b += 1024) {
    const int n = min(1024, R - b);
    __syncthreads();
    for (int i = e; i < n; i += NE) sidx[i] = idx[b + i];
    __syncthreads();
    for (int i = 0; i < n; i++) c += sidx[i] == e;
  }
  int p = offs_tiles(c, TM, offs, tiles, ntiles, cnt);
  for (int b = 0; b < R; b += 1024) {
    const int n = min(1024, R - b);
    __syncthreads();
    for (int i = e; i < n; i += NE) sidx[i] = idx[b + i];
    __syncthreads();
    for (int i = 0; i < n; i++)
      if (sidx[i] == e) { perm[p] = b + i; inv[b + i] = p; p++; }
  }
}

// ---------------------------------------------------------------------------------------------------------- MoE GEMM
constexpr int ROWB = 128;  // 64 bf16 per smem row
__device__ __forceinline__ uint32_t swz(int row, int chunk) { return row * ROWB + ((chunk ^ (row & 7)) << 4); }
__device__ __forceinline__ void ldsm_x4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
               : "r"(addr));
}
__device__ __forceinline__ void ldsm_x2(uint32_t addr, uint32_t& r0, uint32_t& r1) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(r0), "=r"(r1) : "r"(addr));
}
__device__ __forceinline__ void mma16816(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                         uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void cp16(uint32_t dst, const void* src, bool ok) {
  const int sz = ok ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(sz));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }
__device__ __forceinline__ float e4m3f(uint8_t b) {
  return __half2float(__half(__nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t)b, __NV_E4M3)));
}
__constant__ float c_e2m1[16] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f, -0.f, -0.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f};
__device__ __forceinline__ uint32_t bfpair(float a, float b) {
  __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
  return *(uint32_t*)&v;
}
__device__ __forceinline__ uint32_t fp4pair(uint32_t byte, float s) {
  const __half2_raw h = __nv_cvt_fp4x2_to_halfraw2((__nv_fp4x2_storage_t)byte, __NV_E2M1);
  const float2 f = __half22float2(*(const __half2*)&h);
  return bfpair(f.x * s, f.y * s);
}
__device__ __forceinline__ uint32_t fp8pair(uint32_t two) {  // two e4m3 bytes (low first) -> bf16 pair, exact
  const __half2_raw h = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)two, __NV_E4M3);
  const float2 f = __half22float2(*(const __half2*)&h);
  return bfpair(f.x, f.y);
}
__device__ __forceinline__ void dq_fp4_32(uint4 u, float s0, float s1, const float* lut, uint32_t (&o)[16]) {
  const uint32_t w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
  for (int m = 0; m < 16; m++) {
    const uint32_t x = w[m >> 2] >> ((m & 3) * 8);
    const float s = m < 8 ? s0 : s1;
    o[m] = bfpair(lut[x & 15] * s, lut[(x >> 4) & 15] * s);
  }
}
__device__ __forceinline__ void dq_fp8_32(uint4 u0, uint4 u1, uint32_t (&o)[16]) {
  const uint32_t w[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
#pragma unroll
  for (int m = 0; m < 16; m++) o[m] = fp8pair(w[m >> 1] >> ((m & 1) * 16));
}

constexpr int MG_TN = 64, MG_TK = 64, MG_ST = 3, KMAX = 2048;
template <bool FP4, int NB>
constexpr size_t mg_smem(int K) {
  return (size_t)MG_ST * (8 * NB) * ROWB + (size_t)MG_ST * MG_TN * (FP4 ? 32 : 64) + (size_t)MG_TN * ROWB +
         (FP4 ? (size_t)MG_TN * (K / 16) : 0);
}
// grid (N / 64, maxtiles), 128 threads (4 warps x 16 output features). Weights are the MMA "A" operand (features),
// the tile's tokens the "B" operand (n8 blocks).
template <bool FP4, int NB>
__global__ __launch_bounds__(128) void k_moe_gemm(q36k::MoeGemm a) {
  constexpr int MR = 8 * NB, WB = FP4 ? 32 : 64;
  const int t = blockIdx.y;
  if (t >= *a.ntiles) return;
  extern __shared__ __align__(128) uint8_t smem[];
  const int K = a.K, N = a.N;
  const int nsc = FP4 ? K / 16 : 0;  // scale bytes per weight row
  uint8_t* xs_p = smem;
  uint8_t* wr_p = xs_p + MG_ST * MR * ROWB;
  uint8_t* wd_p = wr_p + MG_ST * MG_TN * WB;
  uint8_t* sc_p = wd_p + MG_TN * ROWB;
  const uint32_t xs0 = (uint32_t)__cvta_generic_to_shared(xs_p), wr0 = (uint32_t)__cvta_generic_to_shared(wr_p),
                 wd0 = (uint32_t)__cvta_generic_to_shared(wd_p);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t4 = lane & 3;
  const int e = a.tiles[3 * t], row0 = a.tiles[3 * t + 1], n = a.tiles[3 * t + 2];
  const int n0 = blockIdx.x * MG_TN;
  const uint8_t* Wg = a.W + (size_t)e * a.w_stride + (size_t)n0 * (FP4 ? K / 2 : K);
  if (FP4) {
    const uint8_t* Sg = a.S + (size_t)e * a.s_stride + (size_t)n0 * nsc;
    for (int i = tid; i < MG_TN * nsc / 4; i += 128) ((uint32_t*)sc_p)[i] = ((const uint32_t*)Sg)[i];
  }
  __shared__ float lut[16];
  if (tid < 16) lut[tid] = c_e2m1[tid];
  __shared__ int xrow[MR];  // input row of each tile token (the last real one for padding rows)
  if (tid < MR) {
    const int pos = row0 + min(tid, n - 1);
    xrow[tid] = a.rowmap ? a.rowmap[pos] / a.rowdiv : pos;
  }
  __syncthreads();
  const int nk = K / MG_TK;
  auto stage = [&](int s, int k0) {
    const uint32_t xs = xs0 + s * MR * ROWB, wr = wr0 + s * MG_TN * WB;
#pragma unroll
    for (int c = tid; c < MR * 8; c += 128) {
      const int i = c >> 3, ch = c & 7;
      cp16(xs + swz(i, ch), a.X + (size_t)xrow[i] * a.ldx + k0 + ch * 8, i < n);
    }
    if (FP4) {
      const int row = tid >> 1, part = tid & 1;
      cp16(wr + row * 32 + part * 16, Wg + (size_t)row * (K / 2) + k0 / 2 + part * 16, true);
    } else {
#pragma unroll
      for (int c = tid; c < MG_TN * 4; c += 128) {
        const int row = c >> 2, part = c & 3;
        cp16(wr + row * 64 + part * 16, Wg + (size_t)row * K + k0 + part * 16, true);
      }
    }
  };
  float acc[NB][4];
#pragma unroll
  for (int b = 0; b < NB; b++) acc[b][0] = acc[b][1] = acc[b][2] = acc[b][3] = 0.f;
#pragma unroll
  for (int s = 0; s < MG_ST - 1; s++) {
    if (s < nk) stage(s, s * MG_TK);
    cp_commit();
  }
  for (int it = 0; it < nk; it++) {
    if (it + MG_ST - 1 < nk) stage((it + MG_ST - 1) % MG_ST, (it + MG_ST - 1) * MG_TK);
    cp_commit();
    cp_wait<MG_ST - 1>();
    __syncthreads();
    {  // dequantize this stage's weights: thread = (row, half of the 64 k)
      const int s = it % MG_ST, row = tid >> 1, half = tid & 1, k0 = it * MG_TK;
      const uint8_t* raw = wr_p + s * MG_TN * WB + row * WB + half * (WB / 2);
      uint32_t v[16];
      if (FP4) {
        const float s0 = e4m3f(sc_p[row * nsc + k0 / 16 + half * 2]), s1 = e4m3f(sc_p[row * nsc + k0 / 16 + half * 2 + 1]);
        dq_fp4_32(*(const uint4*)raw, s0, s1, lut, v);
      } else {
        dq_fp8_32(*(const uint4*)raw, *(const uint4*)(raw + 16), v);
      }
#pragma unroll
      for (int c = 0; c < 4; c++)
        *(uint4*)(wd_p + swz(row, half * 4 + c)) = make_uint4(v[4 * c], v[4 * c + 1], v[4 * c + 2], v[4 * c + 3]);
    }
    __syncthreads();
    const uint32_t xs = xs0 + (it % MG_ST) * MR * ROWB;
#pragma unroll
    for (int kk = 0; kk < MG_TK / 16; kk++) {
      uint32_t a0, a1, a2, a3;
      ldsm_x4(wd0 + swz(warp * 16 + (lane & 15), kk * 2 + (lane >> 4)), a0, a1, a2, a3);
#pragma unroll
      for (int b = 0; b < NB; b++) {
        if (b * 8 >= n) break;
        uint32_t b0, b1;
        ldsm_x2(xs + swz(b * 8 + (lane & 7), kk * 2 + ((lane >> 3) & 1)), b0, b1);
        mma16816(acc[b], a0, a1, a2, a3, b0, b1);
      }
    }
    __syncthreads();
  }
  cp_wait<0>();
  const float* rs = a.rs + (size_t)e * N;
  const int fa = n0 + warp * 16 + g;
#pragma unroll
  for (int b = 0; b < NB; b++) {
#pragma unroll
    for (int j = 0; j < 4; j++) {
      const int f = fa + (j >= 2 ? 8 : 0), tok = b * 8 + 2 * t4 + (j & 1);
      if (tok < n) a.Y[(size_t)(row0 + tok) * N + f] = __float2bfloat16(acc[b][j] * rs[f]);
    }
  }
}

// Prefill tile: 128 output features x 128 tokens per block, 8 warps along the features (16 each), every warp over all
// 128 tokens (16 n8 blocks); each lane builds its MMA A fragments straight from the raw weight bytes (ink_kernels.cu).
// SWI: the gate/up GEMM's epilogue applies SwiGLU (gate = even feature, up = odd, partner via shfl; g and u rounded
// to bf16 first, as the unfused path) and writes [R][N / 2].
constexpr int M2_TN = 128, M2_TM = 128, M2_ST = 2;
template <bool FP4>
constexpr size_t m2_smem() {
  return (size_t)M2_ST * M2_TM * ROWB + (size_t)M2_ST * M2_TN * (FP4 ? 32 : 64) + (FP4 ? (size_t)M2_ST * M2_TN * 4 : 0);
}
template <bool FP4, bool SWI>
__global__ __launch_bounds__(256) void k_moe_gemm2(q36k::MoeGemm a) {
  constexpr int WB = FP4 ? 32 : 64;
  const int t = blockIdx.y;
  if (t >= *a.ntiles) return;
  extern __shared__ __align__(128) uint8_t smem[];
  const int K = a.K, N = a.N;
  const int nsc = FP4 ? K / 16 : 0;
  uint8_t* xs_p = smem;
  uint8_t* wr_p = xs_p + M2_ST * M2_TM * ROWB;
  uint8_t* sc_p = wr_p + M2_ST * M2_TN * WB;  // FP4: [stage][128 rows][4]
  const uint32_t xs0 = (uint32_t)__cvta_generic_to_shared(xs_p), wr0 = (uint32_t)__cvta_generic_to_shared(wr_p),
                 sc0 = (uint32_t)__cvta_generic_to_shared(sc_p);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t4 = lane & 3;
  const int e = a.tiles[3 * t], row0 = a.tiles[3 * t + 1], n = a.tiles[3 * t + 2];
  const int n0 = blockIdx.x * M2_TN;
  const uint8_t* Wg = a.W + (size_t)e * a.w_stride + (size_t)n0 * (FP4 ? K / 2 : K);
  const uint8_t* Sg = FP4 ? a.S + (size_t)e * a.s_stride + (size_t)n0 * nsc : nullptr;
  __shared__ int xrow[M2_TM];
  if (tid < M2_TM) {
    const int pos = row0 + min(tid, n - 1);
    xrow[tid] = a.rowmap ? a.rowmap[pos] / a.rowdiv : pos;
  }
  __syncthreads();
  const int nk = K / MG_TK;
  auto stage = [&](int s, int k0) {
    const uint32_t xs = xs0 + s * M2_TM * ROWB, wr = wr0 + s * M2_TN * WB;
#pragma unroll
    for (int c = tid; c < M2_TM * 8; c += 256) {
      const int i = c >> 3, ch = c & 7;
      cp16(xs + swz(i, ch), a.X + (size_t)xrow[i] * a.ldx + k0 + ch * 8, i < n);
    }
#pragma unroll
    for (int c = tid; c < M2_TN * (WB / 16); c += 256) {
      const int row = c / (WB / 16), part = c % (WB / 16);
      cp16(wr + row * WB + part * 16, Wg + (size_t)row * (FP4 ? K / 2 : K) + (FP4 ? k0 / 2 : k0) + part * 16, true);
    }
    if (FP4 && tid < M2_TN) {
      const uint32_t dst = sc0 + s * M2_TN * 4 + tid * 4;
      const void* src = Sg + (size_t)tid * nsc + k0 / 16;
      asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(dst), "l"(src));
    }
  };
  float acc[16][4];
#pragma unroll
  for (int b = 0; b < 16; b++) acc[b][0] = acc[b][1] = acc[b][2] = acc[b][3] = 0.f;
#pragma unroll
  for (int s0 = 0; s0 < M2_ST - 1; s0++) {
    if (s0 < nk) stage(s0, s0 * MG_TK);
    cp_commit();
  }
  const int nbp = (n + 15) / 16;  // live pairs of n8 token blocks
  const int ra = warp * 16 + g, rb = ra + 8;
  for (int it = 0; it < nk; it++) {
    if (it + M2_ST - 1 < nk) stage((it + M2_ST - 1) % M2_ST, (it + M2_ST - 1) * MG_TK);
    cp_commit();
    cp_wait<M2_ST - 1>();
    __syncthreads();
    const int s = it % M2_ST;
    const uint8_t* wr = wr_p + s * M2_TN * WB;
    const uint32_t xs = xs0 + s * M2_TM * ROWB;
#pragma unroll
    for (int kk = 0; kk < MG_TK / 16; kk++) {
      uint32_t af[4];
      if (FP4) {
        const float sa = e4m3f(sc_p[s * M2_TN * 4 + ra * 4 + kk]), sb = e4m3f(sc_p[s * M2_TN * 4 + rb * 4 + kk]);
        const uint32_t a0 = wr[ra * 32 + kk * 8 + t4], a2 = wr[ra * 32 + kk * 8 + 4 + t4];
        const uint32_t b0 = wr[rb * 32 + kk * 8 + t4], b2 = wr[rb * 32 + kk * 8 + 4 + t4];
        af[0] = fp4pair(a0, sa);
        af[1] = fp4pair(b0, sb);
        af[2] = fp4pair(a2, sa);
        af[3] = fp4pair(b2, sb);
      } else {
        const uint16_t* wa = (const uint16_t*)(wr + ra * 64 + kk * 16);
        const uint16_t* wb = (const uint16_t*)(wr + rb * 64 + kk * 16);
        af[0] = fp8pair(wa[t4]);
        af[1] = fp8pair(wb[t4]);
        af[2] = fp8pair(wa[4 + t4]);
        af[3] = fp8pair(wb[4 + t4]);
      }
#pragma unroll
      for (int p = 0; p < 8; p++) {
        if (p >= nbp) break;
        uint32_t b0, b1, b2, b3;
        ldsm_x4(xs + swz(p * 16 + (lane & 7) + ((lane >> 4) & 1) * 8, kk * 2 + ((lane >> 3) & 1)), b0, b1, b2, b3);
        mma16816(acc[2 * p], af[0], af[1], af[2], af[3], b0, b1);
        mma16816(acc[2 * p + 1], af[0], af[1], af[2], af[3], b2, b3);
      }
    }
    __syncthreads();
  }
  cp_wait<0>();
  const float* rs = a.rs + (size_t)e * N;
#pragma unroll
  for (int b = 0; b < 16; b++)
#pragma unroll
    for (int j = 0; j < 4; j++) {
      const int f = n0 + warp * 16 + g + (j >= 2 ? 8 : 0), tok = b * 8 + 2 * t4 + (j & 1);
      const float v = rbf(acc[b][j] * rs[f]);
      if (SWI) {
        const float other = __shfl_xor_sync(~0u, v, 4);  // lane with g ^ 1: feature f ^ 1, same tokens
        if ((g & 1) == 0 && tok < n) a.Y[(size_t)(row0 + tok) * (N / 2) + f / 2] = __float2bfloat16(swiglu1(v, other));
      } else if (tok < n) {
        a.Y[(size_t)(row0 + tok) * N + f] = __float2bfloat16(v);
      }
    }
}

// Grouped expert GEMV for decode-sized steps (CUDA cores): one block of 8 warps per (32 output rows, tile of <= PM
// pairs of one expert); a warp owns 4 rows; per step a lane takes 16 weights of each row (NVFP4: one scale block), sums
// value x input in fp32 and adds part x block scale. A pair's result does not depend on PM (same order per pair).
constexpr int GV_RW = 4, GV_ROWS = 8 * GV_RW;
template <bool FP4, int PM>
__global__ __launch_bounds__(256) void k_moe_gemv(q36k::MoeGemm a) {
  const int t = blockIdx.y;
  if (t >= *a.ntiles) return;
  extern __shared__ __align__(16) float xsf[];  // [PM][K]
  __shared__ float lut[16];
  const int K = a.K, N = a.N, tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
  const int e = a.tiles[3 * t], row0 = a.tiles[3 * t + 1], n = a.tiles[3 * t + 2];
  if (tid < 16) lut[tid] = c_e2m1[tid];
  for (int p = 0; p < PM; p++) {
    const int pos = row0 + min(p, n - 1);
    const bf16* x = a.X + (size_t)(a.rowmap ? a.rowmap[pos] / a.rowdiv : pos) * a.ldx;
    for (int k = tid * 8; k < K; k += 256 * 8) {
      const uint4 u = *(const uint4*)(x + k);
      const bf16* b = (const bf16*)&u;
#pragma unroll
      for (int i = 0; i < 8; i++) xsf[p * K + k + i] = p < n ? bf(b[i]) : 0.f;
    }
  }
  __syncthreads();
  const int nb = K / 16;
  const int f0 = blockIdx.x * GV_ROWS + w * GV_RW;
  const uint8_t* W = a.W + (size_t)e * a.w_stride;
  const uint8_t* S = FP4 ? a.S + (size_t)e * a.s_stride : nullptr;
  float acc[GV_RW][PM];
#pragma unroll
  for (int r = 0; r < GV_RW; r++)
#pragma unroll
    for (int p = 0; p < PM; p++) acc[r][p] = 0.f;
  for (int b = lane; b < nb; b += 32) {
    float sc[GV_RW];
    float wv[GV_RW][16];
#pragma unroll
    for (int r = 0; r < GV_RW; r++) {
      const size_t row = (size_t)(f0 + r);
      if (FP4) {
        const uint2 u = __ldg((const uint2*)(W + row * (K / 2)) + b);
#pragma unroll
        for (int j = 0; j < 16; j++) wv[r][j] = lut[((j < 8 ? u.x : u.y) >> ((j & 7) * 4)) & 15];
        sc[r] = e4m3f(S[row * nb + b]);
      } else {
        const uint4 u = __ldg((const uint4*)(W + row * K) + b);
        const uint32_t ww[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
        for (int j = 0; j < 16; j += 2) {
          const __half2_raw h = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(ww[j >> 2] >> ((j & 2) * 8)), __NV_E4M3);
          const float2 f = __half22float2(*(const __half2*)&h);
          wv[r][j] = f.x;
          wv[r][j + 1] = f.y;
        }
        sc[r] = 1.f;
      }
    }
#pragma unroll
    for (int p = 0; p < PM; p++) {
      if (p >= n) break;
      const float4* xp = (const float4*)(xsf + p * K + b * 16);
      float xv[16];
#pragma unroll
      for (int q = 0; q < 4; q++) {
        const float4 v = xp[q];
        xv[4 * q] = v.x; xv[4 * q + 1] = v.y; xv[4 * q + 2] = v.z; xv[4 * q + 3] = v.w;
      }
#pragma unroll
      for (int r = 0; r < GV_RW; r++) {
        float part = 0.f;
#pragma unroll
        for (int j = 0; j < 16; j++) part = fmaf(wv[r][j], xv[j], part);
        acc[r][p] = fmaf(part, sc[r], acc[r][p]);
      }
    }
  }
  const float* rs = a.rs + (size_t)e * N;
#pragma unroll
  for (int p = 0; p < PM; p++) {
    float v[GV_RW];
#pragma unroll
    for (int r = 0; r < GV_RW; r++) v[r] = rbf(warp_sum(acc[r][p]) * rs[f0 + r]);
    if (lane != 0 || p >= n) continue;
    if (a.swi) {
#pragma unroll
      for (int r = 0; r < GV_RW; r += 2)
        a.Y[(size_t)(row0 + p) * (N / 2) + (f0 + r) / 2] = __float2bfloat16(swiglu1(v[r], v[r + 1]));
    } else {
#pragma unroll
      for (int r = 0; r < GV_RW; r++) a.Y[(size_t)(row0 + p) * N + f0 + r] = __float2bfloat16(v[r]);
    }
  }
}

// ---------------------------------------------------------------------------------------------------------- misc
__global__ void k_swiglu(const bf16* GU, bf16* H) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x, r = blockIdx.y;
  if (i >= MI) return;
  const float g = bf(GU[(size_t)r * 2 * MI + 2 * i]), u = bf(GU[(size_t)r * 2 * MI + 2 * i + 1]);
  H[(size_t)r * MI + i] = __float2bfloat16(swiglu1(g, u));
}
__global__ void k_combine(const bf16* Y, const float* wt, const int* inv, const bf16* S, const float* sg, bf16* x) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
  if (c >= HID) return;
  float acc = 0.f;
#pragma unroll
  for (int j = 0; j < TOPK; j++) acc += wt[t * TOPK + j] * bf(Y[(size_t)inv[t * TOPK + j] * HID + c]);
  acc += sg[t] * bf(S[(size_t)t * HID + c]);
  const size_t o = (size_t)t * HID + c;
  x[o] = __float2bfloat16(bf(x[o]) + rbf(acc));
}
constexpr int RN_T = 256, RN_V = HID / RN_T;
static_assert(HID % RN_T == 0, "rmsnorm: HID");
__global__ __launch_bounds__(RN_T) void k_rmsnorm(const bf16* x, int ldx, const bf16* w, bf16* y, int ldy) {
  __shared__ float red[RN_T / 32];
  const int r = blockIdx.x, tid = threadIdx.x;
  const bf16* xr = x + (size_t)r * ldx;
  float v[RN_V], ss = 0.f;
#pragma unroll
  for (int i = 0; i < RN_V; i++) {
    v[i] = bf(xr[tid + i * RN_T]);
    ss += v[i] * v[i];
  }
  ss = warp_sum(ss);
  if ((tid & 31) == 0) red[tid >> 5] = ss;
  __syncthreads();
  ss = 0.f;
  for (int i = 0; i < RN_T / 32; i++) ss += red[i];
  const float inv = rsqrtf(ss / HID + 1e-6f);
#pragma unroll
  for (int i = 0; i < RN_V; i++)
    y[(size_t)r * ldy + tid + i * RN_T] = __float2bfloat16(v[i] * inv * (1.f + bf(w[tid + i * RN_T])));
}
__global__ void k_quant_fp4(const bf16* x, int K, float gin, uint8_t* q, uint8_t* sf) {
  const int r = blockIdx.x, t = threadIdx.x;
  const bf16* xr = x + (size_t)r * K + t * 16;
  float v[16];
#pragma unroll
  for (int i = 0; i < 16; i++) v[i] = bf(xr[i]);
  quant_fp4_block(v, gin, q + (size_t)r * (K / 2) + t * 8, sf + sf_off(r, t, cdiv(K / 16, 4)));
}
__global__ __launch_bounds__(256) void k_w8_quant(const bf16* W, int K, fp8* Q, float* S) {
  __shared__ float red[8];
  const size_t row = blockIdx.x;
  const bf16* wr = W + row * K;
  float mx = 0.f;
  for (int k = threadIdx.x; k < K; k += 256) mx = fmaxf(mx, fabsf(bf(wr[k])));
  mx = warp_max(mx);
  if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = mx;
  __syncthreads();
  mx = 0.f;
  for (int i = 0; i < 8; i++) mx = fmaxf(mx, red[i]);
  const float sc = mx > 0.f ? mx / 448.f : 1.f;
  if (threadIdx.x == 0) S[row] = sc;
  for (int k = threadIdx.x; k < K; k += 256) Q[row * K + k] = fp8(bf(wr[k]) / sc);
}
__global__ void k_sf_reorder(const uint8_t* src, int N, int K16, int nkt, uint8_t* out) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= N * K16) return;
  const int r = i / K16, kb = i % K16;
  out[sf_off(r, kb, nkt)] = src[i];
}
__global__ __launch_bounds__(NE) void k_fast_setup(const int* offs, int nkt, long long* sfoff, int* cnt) {
  __shared__ int sa[NE];
  const int e = threadIdx.x;
  const int c = offs[e + 1] - offs[e];
  cnt[e] = c;
  sa[e] = cdiv(c, 128);
  __syncthreads();
  if (e == 0) {
    int acc = 0;
    for (int i = 0; i < NE; i++) { const int t = sa[i]; sa[i] = acc; acc += t; }
  }
  __syncthreads();
  sfoff[e] = (long long)sa[e] * nkt * 512;
}
__global__ void k_fast_quant(const bf16* X, int ldx, const int* rowmap, int rowdiv, const int* idx, const int* perm,
                             const int* offs, const long long* sfoff, const float* gin, int K, uint8_t* aq, uint8_t* sfa) {
  const int pos = blockIdx.x, t = threadIdx.x;
  const int e = idx[perm[pos]], local = pos - offs[e];
  const bf16* x = X + (size_t)(rowmap ? rowmap[pos] / rowdiv : pos) * ldx + t * 16;
  float v[16];
#pragma unroll
  for (int i = 0; i < 16; i++) v[i] = bf(x[i]);
  quant_fp4_block(v, gin[e], aq + (size_t)pos * (K / 2) + t * 8, sfa + sfoff[e] + sf_off(local, t, cdiv(K / 16, 4)));
}
__global__ void k_gather_hid(const int* src, const bf16* h, const bf16* prev, bf16* out) {
  const int r = blockIdx.x, s = src[r];
  const int4* a = (const int4*)(s >= 0 ? h + (size_t)s * HID : prev + (size_t)(-1 - s) * HID);
  int4* o = (int4*)(out + (size_t)r * HID);
  for (int i = threadIdx.x; i < HID / 8; i += blockDim.x) o[i] = a[i];
}
__global__ void k_scatter_prev(const int* slots, const int* rows, const bf16* h, bf16* prev) {
  const int i = blockIdx.x;
  const int4* a = (const int4*)(h + (size_t)rows[i] * HID);
  int4* o = (int4*)(prev + (size_t)slots[i] * HID);
  for (int j = threadIdx.x; j < HID / 8; j += blockDim.x) o[j] = a[j];
}
__global__ __launch_bounds__(1024) void k_argmax_n(const bf16* lg, int N, int* out) {
  const bf16* row = lg + (size_t)blockIdx.x * N;
  float best = -1e30f;
  int bi = 0;
  for (int i = threadIdx.x; i < N; i += 1024) {
    const float v = bf(row[i]);
    if (v > best) best = v, bi = i;
  }
  for (int o = 16; o; o >>= 1) {
    const float ov = __shfl_xor_sync(~0u, best, o);
    const int oi = __shfl_xor_sync(~0u, bi, o);
    if (ov > best || (ov == best && oi < bi)) best = ov, bi = oi;
  }
  __shared__ float sv[32];
  __shared__ int si[32];
  if ((threadIdx.x & 31) == 0) sv[threadIdx.x >> 5] = best, si[threadIdx.x >> 5] = bi;
  __syncthreads();
  if (threadIdx.x < 32) {
    best = sv[threadIdx.x];
    bi = si[threadIdx.x];
    for (int o = 16; o; o >>= 1) {
      const float ov = __shfl_xor_sync(~0u, best, o);
      const int oi = __shfl_xor_sync(~0u, bi, o);
      if (ov > best || (ov == best && oi < bi)) best = ov, bi = oi;
    }
    if (threadIdx.x == 0) out[blockIdx.x] = bi;
  }
}
}  // namespace

namespace q36k {
void argmax_n(const bf16* lg, int M, int N, int* out, cudaStream_t st) {
  if (M) k_argmax_n<<<M, 1024, 0, st>>>(lg, N, out);
}
void init() {
  CK(cudaFuncSetAttribute(k_moe_gemm<true, 8>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)mg_smem<true, 8>(KMAX)));
  CK(cudaFuncSetAttribute(k_moe_gemm<true, 4>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)mg_smem<true, 4>(KMAX)));
  CK(cudaFuncSetAttribute(k_moe_gemm<true, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)mg_smem<true, 2>(KMAX)));
  CK(cudaFuncSetAttribute(k_moe_gemm<true, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)mg_smem<true, 1>(KMAX)));
  CK(cudaFuncSetAttribute(k_moe_gemm<false, 8>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)mg_smem<false, 8>(KMAX)));
  CK(cudaFuncSetAttribute(k_moe_gemm<false, 4>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)mg_smem<false, 4>(KMAX)));
  CK(cudaFuncSetAttribute(k_moe_gemm<false, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)mg_smem<false, 2>(KMAX)));
  CK(cudaFuncSetAttribute(k_moe_gemm<false, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)mg_smem<false, 1>(KMAX)));
  CK(cudaFuncSetAttribute(k_moe_gemm2<true, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)m2_smem<true>()));
  CK(cudaFuncSetAttribute(k_moe_gemm2<true, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)m2_smem<true>()));
  CK(cudaFuncSetAttribute(k_moe_gemm2<false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)m2_smem<false>()));
  CK(cudaFuncSetAttribute(k_moe_gemm2<false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)m2_smem<false>()));
  const int gv = 8 * KMAX * 4;
  CK(cudaFuncSetAttribute(k_moe_gemv<true, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, gv));
  CK(cudaFuncSetAttribute(k_moe_gemv<true, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, gv));
  CK(cudaFuncSetAttribute(k_moe_gemv<true, 4>, cudaFuncAttributeMaxDynamicSharedMemorySize, gv));
  CK(cudaFuncSetAttribute(k_moe_gemv<true, 8>, cudaFuncAttributeMaxDynamicSharedMemorySize, gv));
  CK(cudaFuncSetAttribute(k_moe_gemv<false, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, gv));
  CK(cudaFuncSetAttribute(k_moe_gemv<false, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, gv));
  CK(cudaFuncSetAttribute(k_moe_gemv<false, 4>, cudaFuncAttributeMaxDynamicSharedMemorySize, gv));
  CK(cudaFuncSetAttribute(k_moe_gemv<false, 8>, cudaFuncAttributeMaxDynamicSharedMemorySize, gv));
}
void route(const bf16* lg, int T, int* idx, float* wt, float* sg, cudaStream_t st) {
  if (T) k_route<<<T, NE, 0, st>>>(lg, idx, wt, sg);
}
void moe_sort(const int* idx, int R, int TM, int* offs, int* perm, int* inv, int* tiles, int* ntiles, cudaStream_t st) {
  static int* hist = nullptr;
  static int hist_n = 0;
  if (R > 2048) {  // prefill-sized: per-chunk histograms, bases, scatter (the same permutation)
    const int nch = cdiv(R, 1024);
    if (nch > hist_n) { hist_n = std::max(nch, 64); hist = dalloc<int>((size_t)hist_n * NE); }
    k_sort_hist<<<nch, NE, 0, st>>>(idx, R, hist);
    k_sort_base<<<1, NE, 0, st>>>(hist, nch, TM, offs, tiles, ntiles);
    k_sort_scatter<<<nch, NE, 0, st>>>(idx, R, hist, perm, inv);
    return;
  }
  k_moe_sort<<<1, NE, 0, st>>>(idx, R, TM, offs, perm, inv, tiles, ntiles);
}
template <bool FP4, int NB>
static void mg_launch(const MoeGemm& a, int maxtiles, cudaStream_t st) {
  k_moe_gemm<FP4, NB><<<dim3(a.N / MG_TN, maxtiles), 128, mg_smem<FP4, NB>(a.K), st>>>(a);
}
void moe_gemm(const MoeGemm& a, int NB, int maxtiles, cudaStream_t st) {
  if (a.N % MG_TN || a.K % MG_TK || a.K > KMAX) DIE("q36 moe_gemm N=%d K=%d", a.N, a.K);
  if (a.fp4) {
    switch (NB) {
      case 1: mg_launch<true, 1>(a, maxtiles, st); break;
      case 2: mg_launch<true, 2>(a, maxtiles, st); break;
      case 4: mg_launch<true, 4>(a, maxtiles, st); break;
      default: mg_launch<true, 8>(a, maxtiles, st); break;
    }
  } else {
    switch (NB) {
      case 1: mg_launch<false, 1>(a, maxtiles, st); break;
      case 2: mg_launch<false, 2>(a, maxtiles, st); break;
      case 4: mg_launch<false, 4>(a, maxtiles, st); break;
      default: mg_launch<false, 8>(a, maxtiles, st); break;
    }
  }
}
template <bool FP4, int PM>
static void gv_launch(const MoeGemm& a, int maxtiles, cudaStream_t st) {
  k_moe_gemv<FP4, PM><<<dim3(a.N / GV_ROWS, maxtiles), 256, (size_t)PM * a.K * 4, st>>>(a);
}
void moe_gemv(const MoeGemm& a, int PM, int maxtiles, cudaStream_t st) {
  if (a.N % GV_ROWS || a.K % 32 || a.K > KMAX) DIE("q36 moe_gemv N=%d K=%d", a.N, a.K);
  if (a.fp4) {
    switch (PM) {
      case 1: gv_launch<true, 1>(a, maxtiles, st); break;
      case 2: gv_launch<true, 2>(a, maxtiles, st); break;
      case 4: gv_launch<true, 4>(a, maxtiles, st); break;
      default: gv_launch<true, 8>(a, maxtiles, st); break;
    }
  } else {
    switch (PM) {
      case 1: gv_launch<false, 1>(a, maxtiles, st); break;
      case 2: gv_launch<false, 2>(a, maxtiles, st); break;
      case 4: gv_launch<false, 4>(a, maxtiles, st); break;
      default: gv_launch<false, 8>(a, maxtiles, st); break;
    }
  }
}
template <bool FP4, bool SWI>
static void m2_launch(const MoeGemm& a, int maxtiles, cudaStream_t st) {
  k_moe_gemm2<FP4, SWI><<<dim3(a.N / M2_TN, maxtiles), 256, m2_smem<FP4>(), st>>>(a);
}
void moe_gemm2(const MoeGemm& a, bool swi, int maxtiles, cudaStream_t st) {
  if (a.N % M2_TN || a.K % MG_TK) DIE("q36 moe_gemm2 N=%d K=%d", a.N, a.K);
  if (a.fp4) { if (swi) m2_launch<true, true>(a, maxtiles, st); else m2_launch<true, false>(a, maxtiles, st); }
  else { if (swi) m2_launch<false, true>(a, maxtiles, st); else m2_launch<false, false>(a, maxtiles, st); }
}
void swiglu(const bf16* GU, bf16* H, int R, cudaStream_t st) {
  if (R > 65535) DIE("q36 swiglu: %d expert rows > the 65,535 grid.y limit (pf082s)", R);
  if (R) k_swiglu<<<dim3(cdiv(MI, 256), R), 256, 0, st>>>(GU, H);
}
void combine(const bf16* Y, const float* wt, const int* inv, const bf16* S, const float* sg, bf16* x, int T,
             cudaStream_t st) {
  if (T) k_combine<<<dim3(cdiv(HID, 256), T), 256, 0, st>>>(Y, wt, inv, S, sg, x);
}
void rmsnorm(const bf16* x, int ldx, const bf16* w, int M, bf16* y, int ldy, cudaStream_t st) {
  if (M) k_rmsnorm<<<M, RN_T, 0, st>>>(x, ldx, w, y, ldy);
}
void quant_fp4(const bf16* x, int M, int K, float gin, uint8_t* q, uint8_t* sf, cudaStream_t st) {
  if (K % 16 || K / 16 > 1024) DIE("q36 quant_fp4 K=%d", K);
  if (M) k_quant_fp4<<<M, K / 16, 0, st>>>(x, K, gin, q, sf);
}
void w8_quant(const bf16* W, int N, int K, fp8* Q, float* S, cudaStream_t st) { k_w8_quant<<<N, 256, 0, st>>>(W, K, Q, S); }
void sf_reorder(const uint8_t* src, int N, int K, uint8_t* out, cudaStream_t st) {
  const int K16 = K / 16;
  k_sf_reorder<<<cdiv(N * K16, 256), 256, 0, st>>>(src, N, K16, cdiv(K16, 4), out);
}
void fast_setup(const int* offs, int K, long long* sfoff, int* cnt, cudaStream_t st) {
  k_fast_setup<<<1, NE, 0, st>>>(offs, cdiv(K / 16, 4), sfoff, cnt);
}
void fast_quant(const bf16* X, int ldx, const int* rowmap, int rowdiv, const int* idx, const int* perm, const int* offs,
                const long long* sfoff, const float* gin, int R, int K, uint8_t* aq, uint8_t* sfa, cudaStream_t st) {
  if (R) k_fast_quant<<<R, K / 16, 0, st>>>(X, ldx, rowmap, rowdiv, idx, perm, offs, sfoff, gin, K, aq, sfa);
}
void gather_hid(const int* src, const bf16* h, const bf16* prev, int M, bf16* out, cudaStream_t st) {
  if (M) k_gather_hid<<<M, 256, 0, st>>>(src, h, prev, out);
}
void scatter_prev(const int* slots, const int* rows, const bf16* h, int n, bf16* prev, cudaStream_t st) {
  if (n) k_scatter_prev<<<n, 256, 0, st>>>(slots, rows, h, prev);
}
}  // namespace q36k

// Muse Glimmer 1.5: the exact W4A16 GEMM for decode and verify steps (lane glim081s, 21 Dec 2026).
//
// gl_exact_fp4 computes the same values, bit for bit, as exact_fp4's in-register bf16 MMA path (exact_bmma in gemv.cu):
// the same weight tiling, the same k chunks and split-K, the same mma.m16n8k16 sequence per output and the same
// split-order reduction and epilogue. What changes is how the activations reach the tensor cores. exact_bmma reads each
// thread's B fragment (4 bf16 of one token row) straight from a row-major copy: per load instruction a warp touches 8
// rows x 4 threads at a 64-byte stride, 32 sectors for 256 useful bytes, and with 8 n8 blocks (33..64 rows) those
// activation loads, not the weight stream, set the time (a 48-row step took 1.8x a 32-row one). Here the copy is stored
// in fragment order: within each 128-k superblock, k = 32 t + 4 s + j (thread t of a quad, k16 step s, element j) sits
// at 32 (s / 2) + 8 t + 4 (s & 1) + j, so one 16-byte load gives a thread the fragments of two steps and a warp reads 8
// rows x 64 contiguous bytes. Row blocks of 2 / 4 / 6 / 8 n8 tiles (6 is new: 41..48 rows no longer pad to 64).
// GL-only: the other models keep gemv.cu's kernels untouched.
#include "gemm.h"
#include "gemv.h"
#include <algorithm>
#include <unordered_map>
#include <cuda_fp4.h>
#include <cuda_fp8.h>

namespace {
constexpr int GW = 4, GROWS = GW * 16;  // warps per CTA, weight rows per CTA (= gemv.cu MMA_WARPS / MROWS)
constexpr int SBK = 128, NSBC = 4, CHK = SBK * NSBC;  // k per superblock, superblocks per chunk (BNSB), k per chunk
float* g_ws = nullptr;
size_t g_ws_bytes = 0;
uint32_t* g_xp = nullptr;  // the fragment-ordered activations, [rows padded to 8 NB][K] bf16
size_t g_xp_elems = 0;
int g_nsm = 0;

__device__ __forceinline__ uint4 ldw(const void* p) {
  uint4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p));
  return v;
}
__device__ __forceinline__ uint4 ldw256(const void* p) {  // the same load with a 256-byte L2 fetch hint
  uint4 v;
  asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p));
  return v;
}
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
// Programmatic dependent launch (GL_PDL, default 1): each kernel here lets the next one launch at once and waits for its
// predecessor (griddepcontrol.wait: completion and memory) before touching anything but the weights, so a GEMM streams
// its first weight chunk while the kernel before it finishes. Same arithmetic, so the same bits.
__device__ __forceinline__ void pdl_open(int pdl) {
  if (pdl) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}
__device__ __forceinline__ void pdl_wait(int pdl) {
  if (pdl) asm volatile("griddepcontrol.wait;" ::: "memory");
}
// x [M][K] bf16 -> fragment order, rows M..rows-1 zero. One thread per 4 k (8 bytes).
__global__ void act_perm(const bf16* __restrict__ x, int M, int rows, int K, uint32_t* __restrict__ out, int pdl) {
  pdl_open(pdl);
  pdl_wait(pdl);
  const size_t tot = (size_t)rows * K / 4;
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < tot; i += (size_t)gridDim.x * blockDim.x) {
    const size_t m = i / (K / 4);
    const int k = (int)(i % (K / 4)) * 4, kb = k & ~(SBK - 1), kk = k & (SBK - 1), t = kk >> 5, s = (kk & 31) >> 2;
    const uint2 v = (int)m < M ? *reinterpret_cast<const uint2*>(x + m * K + k) : make_uint2(0u, 0u);
    const int d = kb + (s >> 1) * 32 + t * 8 + (s & 1) * 4;
    *reinterpret_cast<uint2*>(out + (m * K + d) / 2) = v;
  }
}
// TL: the weights in the tiled layout (gl_tile): [N / 16][K / 128][16 rows][64 B], scales [N / 16][K / 128][16][8 B],
// so a warp's 16 rows of one superblock are 1 KiB contiguous (bwtest: 231 GB/s against 200 for the row-major
// [N][K / 2] reads). The same bytes reach the same registers: the same bits.
// GL_MINB: CTAs an SM the register allocator must fit (compile-time, -DGL_MINB4=n for 4-warp CTAs of <= 4 n8 blocks)
#ifndef GL_MINB4
#define GL_MINB4 3  // r22: 3 CTAs an SM, -1.5 ms at 32 rows, same bits
#endif
#define GL_MINB(NB, W) ((W) == 4 && (NB) <= 4 ? GL_MINB4 : 1)
// DX: read the activations straight from the row-major x [M][K] (no act_perm launch): thread t's two steps 2 sp, 2 sp + 1
// are the 8 contiguous bf16 at k = kb + 32 t + 8 sp, the same values act_perm would have placed (rows >= M read row
// M - 1: their outputs are never stored).
template <int NB, int W = GW, int PF = 0, bool TL = false, bool DX = false>
__global__ void __launch_bounds__(W * 32, GL_MINB(NB, W)) gl_bmma(const uint32_t* __restrict__ xp, const uint8_t* __restrict__ wq,
                                                   const uint8_t* __restrict__ wsf, int M, int N, int K, int cper,
                                                   float* __restrict__ part, float alpha, const bf16* C, bf16* D,
                                                   int pdl, unsigned* cnt) {
  constexpr int KT = 32, STEPS = 8;
  pdl_open(pdl);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int r0 = blockIdx.x * (W * 16) + warp * 16 + g, r1 = r0 + 8;
  const int ra = min(r0, N - 1), rb = min(r1, N - 1);
  const int nch = K / CHK, c0 = blockIdx.y * cper, c1 = min(nch, c0 + cper);
  const size_t rowb = K / 2;
  const int nsbk = K / SBK;
  const uint8_t* wa = TL ? wq + ((size_t)(ra >> 4) * nsbk * 16 + (ra & 15)) * 64 + t * 16 : wq + (size_t)ra * rowb;
  const uint8_t* wb = TL ? wq + ((size_t)(rb >> 4) * nsbk * 16 + (rb & 15)) * 64 + t * 16 : wq + (size_t)rb * rowb;
  const uint8_t* fa = TL ? wsf + ((size_t)(ra >> 4) * nsbk * 16 + (ra & 15)) * 8 + t * 2 : nullptr;
  const uint8_t* fb = TL ? wsf + ((size_t)(rb >> 4) * nsbk * 16 + (rb & 15)) * 8 + t * 2 : nullptr;
  float acc[NB][4];
#pragma unroll
  for (int b = 0; b < NB; b++) acc[b][0] = acc[b][1] = acc[b][2] = acc[b][3] = 0.f;
  uint4 A0[NSBC], A1[NSBC], N0[NSBC], N1[NSBC];
  uint16_t S0[NSBC], S1[NSBC], T0[NSBC], T1[NSBC];
  auto load = [&](int c, uint4* x0, uint4* x1, uint16_t* s0, uint16_t* s1) {
#pragma unroll
    for (int b = 0; b < NSBC; b++) {
      if constexpr (TL) {
        const size_t o = (size_t)(c * NSBC + b) * 16;  // superblock index x 16 rows
        x0[b] = ldw(wa + o * 64), x1[b] = ldw(wb + o * 64);
        s0[b] = *reinterpret_cast<const uint16_t*>(fa + o * 8);
        s1[b] = *reinterpret_cast<const uint16_t*>(fb + o * 8);
      } else {
        const int k = c * CHK + b * SBK + t * KT;
        if (PF == 8) x0[b] = ldw256(wa + k / 2), x1[b] = ldw256(wb + k / 2);
        else x0[b] = ldw(wa + k / 2), x1[b] = ldw(wb + k / 2);
        s0[b] = *reinterpret_cast<const uint16_t*>(wsf + (size_t)ra * (K / 16) + k / 16);
        s1[b] = *reinterpret_cast<const uint16_t*>(wsf + (size_t)rb * (K / 16) + k / 16);
      }
    }
  };
  if (c0 < c1) load(c0, A0, A1, S0, S1);  // weights: constant, so before the wait
  pdl_wait(pdl);
  if (!TL && PF && PF < 8)  // L2 prefetch of the chunks PF ahead (this thread's 2 rows, 64 B each per superblock: one line per row)
    for (int c = c0 + 1; c < min(c1, c0 + 1 + PF); c++)
      for (int b = 0; b < NSBC; b++) {
        const int k = c * CHK + b * SBK;
        if (t == 0) {
          asm volatile("prefetch.global.L2 [%0];" ::"l"(wa + k / 2));
          asm volatile("prefetch.global.L2 [%0];" ::"l"(wb + k / 2));
        }
      }
  for (int c = c0; c < c1; c++) {
    if (c + 1 < c1) load(c + 1, N0, N1, T0, T1);
    if (!TL && PF && PF < 8 && c + 1 + PF < c1 && t == 0)
#pragma unroll
      for (int b = 0; b < NSBC; b++) {
        const int k = (c + 1 + PF) * CHK + b * SBK;
        asm volatile("prefetch.global.L2 [%0];" ::"l"(wa + k / 2));
        asm volatile("prefetch.global.L2 [%0];" ::"l"(wb + k / 2));
      }
#pragma unroll
    for (int sb = 0; sb < NSBC; sb++) {
      const int kb = c * CHK + sb * SBK;
      uint32_t a[STEPS][4];
      const uint32_t wa4[4] = {A0[sb].x, A0[sb].y, A0[sb].z, A0[sb].w}, wb4[4] = {A1[sb].x, A1[sb].y, A1[sb].z, A1[sb].w};
      const uint32_t sa_lo = sc2(S0[sb] & 0xff), sa_hi = sc2(S0[sb] >> 8), sb_lo = sc2(S1[sb] & 0xff), sb_hi = sc2(S1[sb] >> 8);
#pragma unroll
      for (int s = 0; s < STEPS; s++) {
        const uint32_t wa_ = wa4[s / 2] >> ((s & 1) * 16), wb_ = wb4[s / 2] >> ((s & 1) * 16);
        const uint32_t sa = s < 4 ? sa_lo : sa_hi, sbb = s < 4 ? sb_lo : sb_hi;
        a[s][0] = h2bf(h2mul(cvt4(wa_), sa)), a[s][2] = h2bf(h2mul(cvt4(wa_ >> 8), sa));
        a[s][1] = h2bf(h2mul(cvt4(wb_), sbb)), a[s][3] = h2bf(h2mul(cvt4(wb_ >> 8), sbb));
      }
#pragma unroll
      for (int b = 0; b < NB; b++) {
        const uint4* xr = DX ? reinterpret_cast<const uint4*>(xp + ((size_t)min(8 * b + g, M - 1) * K + kb + t * 32) / 2)
                             : reinterpret_cast<const uint4*>(xp + ((size_t)(8 * b + g) * K + kb + t * 8) / 2);
#pragma unroll
        for (int sp = 0; sp < STEPS / 2; sp++) {
          const uint4 x = __ldg(xr + (DX ? sp : sp * 4));  // act_perm order: 32 bf16 = 4 uint4 per step pair
          mma16816bf(acc[b], a[2 * sp][0], a[2 * sp][1], a[2 * sp][2], a[2 * sp][3], x.x, x.y);
          mma16816bf(acc[b], a[2 * sp + 1][0], a[2 * sp + 1][1], a[2 * sp + 1][2], a[2 * sp + 1][3], x.z, x.w);
        }
      }
    }
#pragma unroll
    for (int b = 0; b < NSBC; b++) A0[b] = N0[b], A1[b] = N1[b], S0[b] = T0[b], S1[b] = T1[b];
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
        float y = acc[b][i] * alpha;
        if (C) y += __bfloat162float(C[(size_t)m * N + n]);
        D[(size_t)m * N + n] = __float2bfloat16(y);
      }
    }
  // GL_FUSE_RED (cnt set): the last of a column's S split CTAs sums the partials as gl_reduce does (same order, same
  // ops), which saves a launch per GEMM (gl_reduce ran ~8 us x 1,248 calls a step at B = 1)
  if (part && cnt) {
    __shared__ int last;
    __threadfence();
    __syncthreads();
    if (tid == 0) {
      last = atomicAdd(&cnt[blockIdx.x], 1u) == gridDim.y - 1;
      if (last) cnt[blockIdx.x] = 0;  // ready for the next GEMM (which waits for this grid before its atomics)
    }
    __syncthreads();
    if (!last) return;
    __threadfence();
    const int n0 = blockIdx.x * (W * 16), S = gridDim.y;
    for (int i = tid; i < W * 16 * M; i += W * 32) {
      const int n = n0 + i % (W * 16), m = i / (W * 16);
      if (n >= N) continue;
      float v = 0.f;
      for (int s = 0; s < S; s++) v += __ldcg(part + ((size_t)s * M + m) * N + n);
      float y = v * alpha;
      if (C) y += __bfloat162float(C[(size_t)m * N + n]);
      D[(size_t)m * N + n] = __float2bfloat16(y);
    }
  }
}
// The same arithmetic with the weights staged through shared memory (GL_GEMM_KIND=1): each thread cp.async-copies its
// own 2 rows x 16 B (+ the 4-byte scale words) of every superblock into a private ring of ST superblock stages, so the
// weights in flight cost no registers (gl_bmma's double-buffered register prefetch holds 174 / 255 registers at 4 / 8
// n8 blocks: 2 CTAs, 8 warps an SM). No barrier: a thread reads only what it copied.
__device__ __forceinline__ void cpa16(void* s, const void* g) {
  const uint32_t sa = (uint32_t)__cvta_generic_to_shared(s);
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(sa), "l"(g));
}
__device__ __forceinline__ void cpa4(void* s, const void* g) {
  const uint32_t sa = (uint32_t)__cvta_generic_to_shared(s);
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(sa), "l"(g));
}
template <int NB, int W, int ST>
__global__ void __launch_bounds__(W * 32) gl_bmma_s(const uint32_t* __restrict__ xp, const uint8_t* __restrict__ wq,
                                                     const uint8_t* __restrict__ wsf, int M, int N, int K, int cper,
                                                     float* __restrict__ part, float alpha, const bf16* C, bf16* D,
                                                     int pdl) {
  constexpr int KT = 32, STEPS = 8, NT = W * 32;
  __shared__ uint4 sw0[ST][NT], sw1[ST][NT];
  __shared__ uint32_t ss0[ST][NT], ss1[ST][NT];
  pdl_open(pdl);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int r0 = blockIdx.x * (W * 16) + warp * 16 + g, r1 = r0 + 8;
  const int ra = min(r0, N - 1), rb = min(r1, N - 1);
  const int nch = K / CHK, c0 = blockIdx.y * cper, c1 = min(nch, c0 + cper);
  const int nsb = max(0, c1 - c0) * NSBC, kb0 = c0 * CHK;
  const uint8_t* wa = wq + (size_t)ra * (K / 2);
  const uint8_t* wb = wq + (size_t)rb * (K / 2);
  const uint8_t* fa = wsf + (size_t)ra * (K / 16) + ((2 * t) & ~3);  // the aligned 4-byte word holding this thread's 2
  const uint8_t* fb = wsf + (size_t)rb * (K / 16) + ((2 * t) & ~3);  // scale bytes (K / 16 is a multiple of 4)
  const int sh = (t & 1) * 16;
  auto issue = [&](int i) {
    if (i < nsb) {
      const int kb = kb0 + i * SBK, k = kb + t * KT, st_ = i % ST;
      cpa16(&sw0[st_][tid], wa + k / 2);
      cpa16(&sw1[st_][tid], wb + k / 2);
      cpa4(&ss0[st_][tid], fa + kb / 16);
      cpa4(&ss1[st_][tid], fb + kb / 16);
    }
    asm volatile("cp.async.commit_group;\n" ::);
  };
  float acc[NB][4];
#pragma unroll
  for (int b = 0; b < NB; b++) acc[b][0] = acc[b][1] = acc[b][2] = acc[b][3] = 0.f;
#pragma unroll
  for (int i = 0; i < ST - 1; i++) issue(i);  // weights: constant, so before the wait
  pdl_wait(pdl);
  for (int i = 0; i < nsb; i++) {
    issue(i + ST - 1);
    asm volatile("cp.async.wait_group %0;\n" ::"n"(ST - 1));
    const int st_ = i % ST, kb = kb0 + i * SBK;
    const uint4 A0 = sw0[st_][tid], A1 = sw1[st_][tid];
    const uint32_t S0 = ss0[st_][tid] >> sh, S1 = ss1[st_][tid] >> sh;
    uint32_t a[STEPS][4];
    const uint32_t wa4[4] = {A0.x, A0.y, A0.z, A0.w}, wb4[4] = {A1.x, A1.y, A1.z, A1.w};
    const uint32_t sa_lo = sc2(S0 & 0xff), sa_hi = sc2((S0 >> 8) & 0xff), sb_lo = sc2(S1 & 0xff), sb_hi = sc2((S1 >> 8) & 0xff);
#pragma unroll
    for (int s = 0; s < STEPS; s++) {
      const uint32_t wa_ = wa4[s / 2] >> ((s & 1) * 16), wb_ = wb4[s / 2] >> ((s & 1) * 16);
      const uint32_t sa = s < 4 ? sa_lo : sa_hi, sbb = s < 4 ? sb_lo : sb_hi;
      a[s][0] = h2bf(h2mul(cvt4(wa_), sa)), a[s][2] = h2bf(h2mul(cvt4(wa_ >> 8), sa));
      a[s][1] = h2bf(h2mul(cvt4(wb_), sbb)), a[s][3] = h2bf(h2mul(cvt4(wb_ >> 8), sbb));
    }
#pragma unroll
    for (int b = 0; b < NB; b++) {
      const uint4* xr = reinterpret_cast<const uint4*>(xp + ((size_t)(8 * b + g) * K + kb + t * 8) / 2);
#pragma unroll
      for (int sp = 0; sp < STEPS / 2; sp++) {
        const uint4 x = __ldg(xr + sp * 4);
        mma16816bf(acc[b], a[2 * sp][0], a[2 * sp][1], a[2 * sp][2], a[2 * sp][3], x.x, x.y);
        mma16816bf(acc[b], a[2 * sp + 1][0], a[2 * sp + 1][1], a[2 * sp + 1][2], a[2 * sp + 1][3], x.z, x.w);
      }
    }
  }
  asm volatile("cp.async.wait_group 0;\n" ::);
#pragma unroll
  for (int b = 0; b < NB; b++)
#pragma unroll
    for (int i = 0; i < 4; i++) {
      const int n = i < 2 ? r0 : r1, m = 8 * b + 2 * t + (i & 1);
      if (n >= N || m >= M) continue;
      if (part) {
        part[((size_t)blockIdx.y * M + m) * N + n] = acc[b][i];
      } else {
        float y = acc[b][i] * alpha;
        if (C) y += __bfloat162float(C[(size_t)m * N + n]);
        D[(size_t)m * N + n] = __float2bfloat16(y);
      }
    }
}
__global__ void gl_reduce(const float* __restrict__ part, int S, int M, int N, float alpha, const bf16* C, bf16* D,
                          int pdl) {
  pdl_open(pdl);
  pdl_wait(pdl);
  int i = blockIdx.x * blockDim.x + threadIdx.x;  // = gemv_reduce<true, 8> (ascale, wscale null)
  if (i >= M * N) return;
  float v = 0.f;
  for (int s = 0; s < S; s++) v += part[(size_t)s * M * N + i];
  float y = v * alpha;
  if (C) y += __bfloat162float(C[i]);
  D[i] = __float2bfloat16(y);
}
int g_gw = 4, g_pf = 0, g_pdl = 1, g_kind = 0, g_st = 4, g_fuse = 0;  // GL_FUSE_RED: off (r16: no gain at B1, 116 -> 131 ms at B64)
int g_dx = 2;  // GL_DX: tiled steps with <= g_dx n8 blocks read x row-major, no act_perm (r17: -1.9 ms at B1; 4 and 8 no gain)
unsigned* g_cnt = nullptr;  // GL_FUSE_RED split counters, one per column CTA (zero between GEMMs)
struct Tiled { uint8_t* q; uint8_t* s; };
std::unordered_map<const void*, Tiled> g_tiled;  // w.q -> its tiled copy
__global__ void k_tile_q(const uint8_t* __restrict__ q, int N, int K, uint8_t* __restrict__ out) {
  const int nsbk = K / SBK;
  const size_t tot = (size_t)N * K / 32;  // 16-byte pieces
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < tot; i += (size_t)gridDim.x * blockDim.x) {
    const int t = (int)(i & 3), rowin = (int)((i >> 2) & 15);
    const size_t ts = i >> 6;  // (tile, superblock)
    const int sb = (int)(ts % nsbk), rt = (int)(ts / nsbk);
    const size_t src = (size_t)(rt * 16 + rowin) * (K / 2) + sb * 64 + t * 16;
    reinterpret_cast<uint4*>(out)[i] = *reinterpret_cast<const uint4*>(q + src);
  }
}
__global__ void k_tile_s(const uint8_t* __restrict__ s, int N, int K, uint8_t* __restrict__ out) {
  const int nsbk = K / SBK;
  const size_t tot = (size_t)N * nsbk;  // 8-byte pieces
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < tot; i += (size_t)gridDim.x * blockDim.x) {
    const int rowin = (int)(i & 15);
    const size_t ts = i >> 4;
    const int sb = (int)(ts % nsbk), rt = (int)(ts / nsbk);
    reinterpret_cast<uint2*>(out)[i] = *reinterpret_cast<const uint2*>(s + (size_t)(rt * 16 + rowin) * (K / 16) + sb * 8);
  }
}
template <class... KA, class... A>
void lx(void (*k)(KA...), dim3 grid, dim3 block, cudaStream_t st, A... a) {  // launch, with the PDL attribute when on
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = grid, cfg.blockDim = block, cfg.dynamicSmemBytes = 0, cfg.stream = st;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at, cfg.numAttrs = g_pdl ? 1 : 0;
  CK(cudaLaunchKernelEx(&cfg, k, (KA)a...));
}  // GL_GEMM_WARPS (4 / 8), GL_GEMM_PF (L2 prefetch distance in chunks: 0, 1, 2, 4)
template <int NB, int W, int PF>
void go(dim3 grid, const uint32_t* xp, const Fp4W& w, int M, int cper, float* part, const bf16* C, bf16* D, cudaStream_t st) {
  auto it = g_tiled.find(w.q);
  if (it != g_tiled.end() && NB <= g_dx)
    return lx(gl_bmma<NB, W, 0, true, true>, grid, dim3(W * 32), st, xp, (const uint8_t*)it->second.q,
              (const uint8_t*)it->second.s, M, w.N, w.K, cper, part, w.alpha_w, C, D, g_pdl, g_fuse ? g_cnt : nullptr);
  if (it != g_tiled.end())
    return lx(gl_bmma<NB, W, 0, true>, grid, dim3(W * 32), st, xp, (const uint8_t*)it->second.q,
              (const uint8_t*)it->second.s, M, w.N, w.K, cper, part, w.alpha_w, C, D, g_pdl, g_fuse ? g_cnt : nullptr);
  lx(gl_bmma<NB, W, PF>, grid, dim3(W * 32), st, xp, (const uint8_t*)w.q, (const uint8_t*)w.sfr, M, w.N, w.K, cper, part,
     w.alpha_w, C, D, g_pdl, g_fuse ? g_cnt : nullptr);
}
template <int NB, int W, int ST>
void go_s(dim3 grid, const uint32_t* xp, const Fp4W& w, int M, int cper, float* part, const bf16* C, bf16* D, cudaStream_t st) {
  lx(gl_bmma_s<NB, W, ST>, grid, dim3(W * 32), st, xp, (const uint8_t*)w.q, (const uint8_t*)w.sfr, M, w.N, w.K, cper,
     part, w.alpha_w, C, D, g_pdl);
}
template <int NB, int W>
void go_pf(dim3 grid, const uint32_t* xp, const Fp4W& w, int M, int cper, float* part, const bf16* C, bf16* D, cudaStream_t st) {
  if (g_kind == 1) {  // static shared memory: 40 B x ST x 32 W (<= 48 KiB)
    if constexpr (W <= 4) {
      if (g_st == 8) return go_s<NB, W, 8>(grid, xp, w, M, cper, part, C, D, st);
      if (g_st == 6) return go_s<NB, W, 6>(grid, xp, w, M, cper, part, C, D, st);
    }
    return go_s<NB, W, 4>(grid, xp, w, M, cper, part, C, D, st);
  }
  switch (g_pf) {
    case 0: return go<NB, W, 0>(grid, xp, w, M, cper, part, C, D, st);
    case 1: return go<NB, W, 1>(grid, xp, w, M, cper, part, C, D, st);
    case 2: return go<NB, W, 2>(grid, xp, w, M, cper, part, C, D, st);
    case 8: return go<NB, W, 8>(grid, xp, w, M, cper, part, C, D, st);  // L2::256B loads
    default: return go<NB, W, 4>(grid, xp, w, M, cper, part, C, D, st);
  }
}
template <int NB>
void launch(const bf16* x, const Fp4W& w, bf16* D, const bf16* C, int M, cudaStream_t st) {
  const int N = w.N, K = w.K, rows = 8 * NB, gx = (N + GROWS - 1) / GROWS, nch = K / CHK;
  int S = 1;  // = launch_bmma's split rule (depends on N and K only)
  while (gx * S < 4 * g_nsm && nch / (S * 2) >= 2) S *= 2;
  const int cper = (nch + S - 1) / S;
  S = (nch + cper - 1) / cper;
  float* part = nullptr;
  if (S > 1) {
    const size_t need = (size_t)S * M * N * 4;
    if (need > g_ws_bytes) {
      if (g_ws) CK(cudaFree(g_ws));
      g_ws_bytes = std::max(need, (size_t)64 << 20);
      CK(cudaMalloc(&g_ws, g_ws_bytes));
    }
    part = g_ws;
  }
  if ((size_t)rows * K > g_xp_elems) {
    if (g_xp) CK(cudaFree(g_xp));
    g_xp_elems = (size_t)64 * std::max(K, 34816);
    CK(cudaMalloc(&g_xp, g_xp_elems * 2));
  }
  const bool dx = NB <= g_dx && g_kind == 0 && g_tiled.count(w.q);
  if (!dx) lx(act_perm, dim3((rows * K / 4 + 255) / 256), dim3(256), st, x, M, rows, K, g_xp, g_pdl);
  const uint32_t* xs = dx ? reinterpret_cast<const uint32_t*>(x) : g_xp;
  // the split (S, cper) is exact_bmma's (64-row CTAs); the CTA shape is free: every output's k order stays the same
  if (g_gw == 8) go_pf<NB, 8>(dim3((N + 127) / 128, S), xs, w, M, cper, part, C, D, st);
  else if (g_gw == 2) go_pf<NB, 2>(dim3((N + 31) / 32, S), xs, w, M, cper, part, C, D, st);
  else go_pf<NB, 4>(dim3(gx, S), xs, w, M, cper, part, C, D, st);
  if (S > 1 && !(g_fuse && g_kind == 0))
    lx(gl_reduce, dim3((M * N + 255) / 256), dim3(256), st, (const float*)part, S, M, N, w.alpha_w, C, D, g_pdl);
}
int g_gl_gemm = -1;  // GL_GEMM: 1 (default) this kernel for exact steps of <= g_gl_max rows, 0 = exact_fp4 everywhere
int g_gl_max = 127;  // exact_fp4 sends >= EXACT_TC_MIN (128) rows to exact_tc: those stay there
}  // namespace

void gl_exact_fp4(const bf16* x, const Fp4W& w, bf16* D, const bf16* C, int M, cudaStream_t st) {
  if (g_gl_gemm < 0) {
    const char* e = getenv("GL_GEMM");
    g_gl_gemm = e ? atoi(e) : 1;
    // exact_fp4's own routing, so that every step lands on the same arithmetic: bmma below EXACT_TC_MIN and up to
    // EXACT_BMMA_MAX rows, its tile GEMMs otherwise (EXACT_GEMM2 sends bmma-sized steps to its tile GEMM: off here)
    int tmin = 128, bmax = 384;
    if (const char* m = getenv("EXACT_TC_MIN")) tmin = atoi(m);
    if (const char* m = getenv("EXACT_BMMA_MAX")) bmax = atoi(m);
    g_gl_max = std::min(tmin - 1, bmax);
    if (const char* m = getenv("EXACT_GEMM2"); m && atoi(m)) g_gl_gemm = 0;
    CK(cudaDeviceGetAttribute(&g_nsm, cudaDevAttrMultiProcessorCount, 0));
    if (const char* e = getenv("GL_GEMM_WARPS")) g_gw = atoi(e);
    if (const char* e = getenv("GL_GEMM_PF")) g_pf = atoi(e);
    if (const char* e = getenv("GL_PDL")) g_pdl = atoi(e);
    if (const char* e = getenv("GL_GEMM_KIND")) g_kind = atoi(e);
    if (const char* e = getenv("GL_GEMM_ST")) g_st = atoi(e);
    if (const char* e = getenv("GL_FUSE_RED")) g_fuse = atoi(e);
    if (const char* e = getenv("GL_DX")) g_dx = atoi(e);
    if (g_kind != 0) g_fuse = 0;
    if (g_fuse) {  // column CTAs: N / 32 at most (2-warp CTAs) for N <= 2^20
      CK(cudaMalloc(&g_cnt, (1 << 15) * sizeof(unsigned)));
      CK(cudaMemset(g_cnt, 0, (1 << 15) * sizeof(unsigned)));
    }
  }
  if (!g_gl_gemm || M > g_gl_max || w.K % CHK || !w.sfr) return exact_fp4(x, w, D, C, M, st);
  for (int m0 = 0; m0 < M; m0 += 64) {  // passes of <= 64 rows, as bmma_rows
    const int m = std::min(64, M - m0);
    const bf16* xc = x + (size_t)m0 * w.K;
    bf16* Dc = D + (size_t)m0 * w.N;
    const bf16* Cc = C ? C + (size_t)m0 * w.N : nullptr;
    if (m <= 16) launch<2>(xc, w, Dc, Cc, m, st);
    else if (m <= 32) launch<4>(xc, w, Dc, Cc, m, st);
    else if (m <= 48) launch<6>(xc, w, Dc, Cc, m, st);
    else launch<8>(xc, w, Dc, Cc, m, st);
  }
}

// a tiled copy of w's NVFP4 bytes and scales for gl_exact_fp4 (GL_TILED; the row-major ones stay for the prefill
// GEMMs). Returns the bytes added on the device.
size_t gl_tile(const Fp4W& w) {
  if (!w.q || !w.sfr || w.N % 16 || w.K % CHK || g_tiled.count(w.q)) return 0;
  Tiled t;
  const size_t qb = (size_t)w.N * w.K / 2, sb = (size_t)w.N * w.K / 16;
  CK(cudaMalloc(&t.q, qb));
  CK(cudaMalloc(&t.s, sb));
  k_tile_q<<<2048, 256>>>(w.q, w.N, w.K, t.q);
  k_tile_s<<<1024, 256>>>(w.sfr, w.N, w.K, t.s);
  CK(cudaDeviceSynchronize());
  g_tiled[w.q] = t;
  return qb + sb;
}

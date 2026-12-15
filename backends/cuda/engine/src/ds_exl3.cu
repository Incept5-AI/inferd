// EXL3 linears (see ds_exl3.h for the format). Kernels:
//   x3_had_in_k   x * suh -> H128 -> fp16 (one warp per 128-block of a row)
//   x3_mm_k       skinny / grouped GEMM: each warp one 16-column tile strip, per 16x16 tile every lane decodes its 8
//                 values into its two m16n8k16 B fragments; A (xh rows) staged through smem 4 k-tiles at a time;
//                 split-K partials in fp32 (reduced in fixed order by x3_had_out_k: deterministic)
//   x3_had_out_k  sum of split partials -> H128 -> * svh -> * alpha -> bf16 / fp32 (store or accumulate)
//   x3_recon_k    Wq tiles -> fp16 [K][N] (the wide path then runs a CUTLASS fp16 tensor-core GEMM)
#include <cmath>
#include <cstring>
#include <vector>

#include "cutlass/gemm/device/gemm.h"
#include "ds_exl3.h"

namespace {

constexpr float HAD_SCALE = 0.08838834764831845f;  // 1/sqrt(128)

// Bits [d, d+16) of the 128-bit big-endian value hi:lo, 0 <= d <= 112.
__device__ __forceinline__ uint32_t win16(uint64_t hi, uint64_t lo, int d) {
  const int s = 112 - d;
  const uint64_t v = s >= 64 ? (hi >> (s - 64)) : ((hi << (64 - s)) | (lo >> s));
  return (uint32_t)v & 0xffffu;
}

// Two mul1 codebook values from two 16-bit states, as a half2 (first state in the low half).
__device__ __forceinline__ uint32_t cb_mul1(uint32_t s0, uint32_t s1) {
  const uint32_t x0 = s0 * 0x83DCD12Du, x1 = s1 * 0x83DCD12Du;
  const uint32_t h0 = __dp4a(x0, 0x01010101u, 0x6400u);
  const uint32_t h1 = __dp4a(x1, 0x01010101u, 0x6400u);
  const uint32_t hh = (h0 & 0xffffu) | (h1 << 16);
  const half2 r = __hfma2(*reinterpret_cast<const half2*>(&hh), __half2half2(__ushort_as_half(0x1eee)),
                          __half2half2(__ushort_as_half(0xc931)));
  return *reinterpret_cast<const uint32_t*>(&r);
}

// Two mcg codebook values (exllamav3 codebook.cuh cb 1, decode_mcg_product_2): x = (s * 0xCBAC1FED & 0x8fff8fff) ^
// 0x3b603b60 read as two fp16, summed (one fp16 add).
__device__ __forceinline__ uint32_t cb_mcg(uint32_t s0, uint32_t s1) {
  uint32_t x0 = s0 * 0xCBAC1FEDu, x1 = s1 * 0xCBAC1FEDu;
  asm("lop3.b32 %0, %0, 0x8fff8fff, 0x3b603b60, 0x6a;" : "+r"(x0));
  asm("lop3.b32 %0, %0, 0x8fff8fff, 0x3b603b60, 0x6a;" : "+r"(x1));
  const uint32_t lo = __byte_perm(x0, x1, 0x5410), hi = __byte_perm(x0, x1, 0x7632);
  const half2 r = __hadd2(*reinterpret_cast<const half2*>(&lo), *reinterpret_cast<const half2*>(&hi));
  return *reinterpret_cast<const uint32_t*>(&r);
}
template <int CB>
__device__ __forceinline__ uint32_t cb_pair(uint32_t s0, uint32_t s1) {
  if constexpr (CB == 1) return cb_mcg(s0, s1);
  else return cb_mul1(s0, s1);
}

// Half-bit rates (HB = 2 x bits; 15 Dec, the 1214 EXL3 packs): an integer rate K has HB = 2K; a half-integer rate KA + 0.5
// (exllamav3 1.7.1 frac_k, mul1 only) has HB = 2KA + 1 and alternates KA- and (KA + 1)-bit steps (odd positions carry
// the extra bit, MASK 0xAAAA), so 8 consecutive positions from an even one take 4 HB bits in both cases. Value j of a
// lane's 8 ends (j >> 1) HB + (j & 1) ceil(HB / 2) bits after value 0's window end, and value 0 ends HB / 2 bits into
// the lane's 4 HB-bit block. Integer HB gives exactly the old j * bits offsets (same code, same bytes).
template <int HB>
__device__ __forceinline__ constexpr int x3_off(int j) { return (j >> 1) * HB + (j & 1) * ((HB + 1) / 2); }

// This lane's 8 values of a tile: b0 = B fragment of columns 0-7, b1 = columns 8-15 (k rows 2t,2t+1 | 2t+8,2t+9).
template <int HB, int CB = 2>
__device__ __forceinline__ void decode_lane(const uint32_t* __restrict__ tile, int lane, uint32_t (&b0)[2],
                                            uint32_t (&b1)[2]) {
  constexpr int W32 = 4 * HB, RING = 128 * HB;
  const int first = (4 * HB * lane + HB / 2 - 16 + RING) % RING;
  const int w0 = first >> 5, off = first & 31;
  const uint32_t a = __ldg(tile + w0), b = __ldg(tile + (w0 + 1) % W32);
  uint32_t c = 0, d = 0;
  if (HB >= 5) c = __ldg(tile + (w0 + 2) % W32);
  if (HB >= 12) d = __ldg(tile + (w0 + 3) % W32);
  const uint64_t hi = ((uint64_t)a << 32) | b, lo = ((uint64_t)c << 32) | d;
  uint32_t s[8];
#pragma unroll
  for (int j = 0; j < 8; j++) s[j] = win16(hi, lo, off + x3_off<HB>(j));
  b0[0] = cb_pair<CB>(s[0], s[1]);
  b0[1] = cb_pair<CB>(s[2], s[3]);
  b1[0] = cb_pair<CB>(s[4], s[5]);
  b1[1] = cb_pair<CB>(s[6], s[7]);
}

__device__ __forceinline__ void mma16816(float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

// Unnormalised Walsh-Hadamard of 128 values, 4 consecutive per lane (Sylvester / natural order).
__device__ __forceinline__ void fwht128(float (&v)[4], int lane) {
  const float a = v[0] + v[1], b = v[0] - v[1], c = v[2] + v[3], d = v[2] - v[3];
  v[0] = a + c;
  v[1] = b + d;
  v[2] = a - c;
  v[3] = b - d;
#pragma unroll
  for (int m = 1; m < 32; m <<= 1) {
#pragma unroll
    for (int j = 0; j < 4; j++) {
      const float o = __shfl_xor_sync(0xffffffffu, v[j], m);
      v[j] = (lane & m) ? o - v[j] : v[j] + o;
    }
  }
}

__global__ void x3_had_in_k(const void* __restrict__ x, int xf32, int ldx, int M, int K, const half* __restrict__ suh,
                            half* __restrict__ xh, const int* __restrict__ rowmap, const int* __restrict__ row_e,
                            const int* __restrict__ nrows) {
  const int lane = threadIdx.x & 31;
  const int nb = K / 128;
  const long gw = ((long)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int row = (int)(gw / nb), blk = (int)(gw % nb);
  if (row >= M || (nrows && row >= *nrows)) return;
  const int src = rowmap ? rowmap[row] : row;
  const half* su = suh + (size_t)(row_e ? row_e[row] : 0) * K;
  const int col = blk * 128 + lane * 4;
  float v[4];
  if (xf32) {
    const float4 f = *reinterpret_cast<const float4*>((const float*)x + (size_t)src * ldx + col);
    v[0] = f.x, v[1] = f.y, v[2] = f.z, v[3] = f.w;
  } else {
    const uint2 u = *reinterpret_cast<const uint2*>((const bf16*)x + (size_t)src * ldx + col);
    const bf16* p = reinterpret_cast<const bf16*>(&u);
#pragma unroll
    for (int j = 0; j < 4; j++) v[j] = __bfloat162float(p[j]);
  }
  const uint2 su2 = *reinterpret_cast<const uint2*>(su + col);
  const half* sp = reinterpret_cast<const half*>(&su2);
#pragma unroll
  for (int j = 0; j < 4; j++) v[j] *= __half2float(sp[j]);
  fwht128(v, lane);
  half o[4];
#pragma unroll
  for (int j = 0; j < 4; j++) o[j] = __float2half_rn(v[j] * HAD_SCALE);
  *reinterpret_cast<uint2*>(xh + (size_t)row * K + col) = *reinterpret_cast<const uint2*>(o);
}

__global__ void x3_had_out_k(const float* __restrict__ part, size_t pss, int ksplit, int M, int N,
                             const half* __restrict__ svh, void* __restrict__ out, int of32, int ldo, int acc,
                             const float* __restrict__ alpha, const int* __restrict__ row_e,
                             const int* __restrict__ nrows) {
  const int lane = threadIdx.x & 31;
  const int nb = N / 128;
  const long gw = ((long)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int row = (int)(gw / nb), blk = (int)(gw % nb);
  if (row >= M || (nrows && row >= *nrows)) return;
  const int col = blk * 128 + lane * 4;
  float v[4] = {0.f, 0.f, 0.f, 0.f};
  for (int s = 0; s < ksplit; s++) {
    const float4 f = *reinterpret_cast<const float4*>(part + s * pss + (size_t)row * N + col);
    v[0] += f.x, v[1] += f.y, v[2] += f.z, v[3] += f.w;
  }
  fwht128(v, lane);
  const half* sv = svh + (size_t)(row_e ? row_e[row] : 0) * N + col;
  const float al = (alpha ? alpha[row] : 1.f) * HAD_SCALE;
#pragma unroll
  for (int j = 0; j < 4; j++) v[j] = v[j] * al * __half2float(sv[j]);
  if (of32) {
    float* o = (float*)out + (size_t)row * ldo + col;
    if (acc) {
      const float4 f = *reinterpret_cast<const float4*>(o);
      v[0] += f.x, v[1] += f.y, v[2] += f.z, v[3] += f.w;
    }
    *reinterpret_cast<float4*>(o) = make_float4(v[0], v[1], v[2], v[3]);
  } else {
    bf16* o = (bf16*)out + (size_t)row * ldo + col;
    bf16 r[4];
    if (acc) {
#pragma unroll
      for (int j = 0; j < 4; j++) v[j] += __bfloat162float(o[j]);
    }
#pragma unroll
    for (int j = 0; j < 4; j++) r[j] = __float2bfloat16_rn(v[j]);
    *reinterpret_cast<uint2*>(o) = *reinterpret_cast<const uint2*>(r);
  }
}

// v2 (DS_X3_V2=1, 2026-11-28): the warp loads a tile's 4*HB words with one coalesced load (lane i: words i,
// i + 32) and every lane takes its window by shuffles, instead of 2-4 scattered 32-bit loads per lane. Same decoded
// values, same mma order, so results are byte-identical to v1.
template <int HB>
struct TileRegs {
  static constexpr int W32 = 4 * HB, WPL = (W32 + 31) / 32;
  uint32_t w[WPL];
  __device__ __forceinline__ void load(const uint32_t* __restrict__ tile, int lane) {
#pragma unroll
    for (int r = 0; r < WPL; r++) {
      const int i = r * 32 + lane;
      w[r] = i < W32 ? __ldg(tile + i) : 0u;
    }
  }
  __device__ __forceinline__ uint32_t get(int i) const {  // word i (0 <= i < W32) of the tile, any lane
    uint32_t v = 0;
#pragma unroll
    for (int r = 0; r < WPL; r++) {
      const uint32_t o = __shfl_sync(0xffffffffu, w[r], i & 31);
      if ((i >> 5) == r) v = o;
    }
    return v;
  }
};
template <int HB, int CB = 2>
__device__ __forceinline__ void decode_regs(const TileRegs<HB>& t, int lane, uint32_t (&b0)[2], uint32_t (&b1)[2]) {
  constexpr int W32 = 4 * HB, RING = 128 * HB;
  const int first = (4 * HB * lane + HB / 2 - 16 + RING) % RING;
  const int w0 = first >> 5, off = first & 31;
  const uint32_t a = t.get(w0), b = t.get((w0 + 1) % W32);
  const uint32_t c = HB >= 5 ? t.get((w0 + 2) % W32) : 0u;
  const uint32_t d = HB >= 12 ? t.get((w0 + 3) % W32) : 0u;
  const uint64_t hi = ((uint64_t)a << 32) | b, lo = ((uint64_t)c << 32) | d;
  uint32_t s[8];
#pragma unroll
  for (int j = 0; j < 8; j++) s[j] = win16(hi, lo, off + x3_off<HB>(j));
  b0[0] = cb_pair<CB>(s[0], s[1]);
  b0[1] = cb_pair<CB>(s[2], s[3]);
  b1[0] = cb_pair<CB>(s[4], s[5]);
  b1[1] = cb_pair<CB>(s[6], s[7]);
}

constexpr int MM_WARPS = 8;   // n-tiles (16 columns each) per CTA: one 128-column Hadamard block
constexpr int MM_KCH = 4;     // k-tiles staged per smem round
constexpr int MM_LDA = 72;    // smem row stride (halves): 64 + 8 pad (conflict-free fragment loads)

template <int HB, int MT, bool V2, int CB>
__global__ void __launch_bounds__(MM_WARPS * 32) x3_mm_k(const half* __restrict__ xh, int K, int N,
                                                         const uint32_t* __restrict__ tr, size_t tr_stride,
                                                         const X3Job* __restrict__ jobs, const int* __restrict__ njobs,
                                                         float* __restrict__ part, size_t pss, int kps,
                                                         const uint32_t* __restrict__ tr_hi, int e_hi) {
  __shared__ __align__(16) half As[MT * 16 * MM_LDA];
  if (njobs && (int)blockIdx.z >= *njobs) return;
  const X3Job job = jobs[blockIdx.z];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int KT = K / 16, NT = N / 16;
  const int tn = blockIdx.x * MM_WARPS + warp;
  const int k_lo = blockIdx.y * kps, k_hi = min(KT, k_lo + kps);
  if (k_lo >= k_hi) return;
  constexpr int W32 = 4 * HB;
  const uint32_t* base = job.e >= e_hi ? tr_hi + (size_t)(job.e - e_hi) * tr_stride : tr + (size_t)job.e * tr_stride;
  float* pout = part + (size_t)blockIdx.y * pss;
  const int g = lane >> 2, t = lane & 3;
  for (int r0 = 0; r0 < job.rows; r0 += 16 * MT) {
    const int nr = min(16 * MT, job.rows - r0);
    float acc[MT][2][4];
#pragma unroll
    for (int m = 0; m < MT; m++)
#pragma unroll
      for (int h = 0; h < 2; h++)
#pragma unroll
        for (int i = 0; i < 4; i++) acc[m][h][i] = 0.f;
    TileRegs<HB> nxt[MM_KCH];  // v2: the next chunk's tiles, loaded before this chunk's math (register prefetch)
    if (V2 && tn < NT)
#pragma unroll
      for (int kk = 0; kk < MM_KCH; kk++)
        if (k_lo + kk < k_hi) nxt[kk].load(base + ((size_t)(k_lo + kk) * NT + tn) * W32, lane);
    for (int kc = k_lo; kc < k_hi; kc += MM_KCH) {
      const int nk = min(MM_KCH, k_hi - kc);
      TileRegs<HB> cur[MM_KCH];
      if (V2) {
#pragma unroll
        for (int kk = 0; kk < MM_KCH; kk++) cur[kk] = nxt[kk];
        if (tn < NT)
#pragma unroll
          for (int kk = 0; kk < MM_KCH; kk++)
            if (kc + MM_KCH + kk < k_hi) nxt[kk].load(base + ((size_t)(kc + MM_KCH + kk) * NT + tn) * W32, lane);
      }
      // stage A: rows [r0, r0 + 16 MT) x 64 columns from k-tile kc, as uint4 (8 halves)
      for (int i = threadIdx.x; i < MT * 16 * 8; i += MM_WARPS * 32) {
        const int r = i >> 3, c8 = i & 7;
        uint4 v = make_uint4(0, 0, 0, 0);
        if (r < nr && c8 < nk * 2)
          v = *reinterpret_cast<const uint4*>(xh + (size_t)(job.row0 + r0 + r) * K + kc * 16 + c8 * 8);
        *reinterpret_cast<uint4*>(As + r * MM_LDA + c8 * 8) = v;
      }
      __syncthreads();
      if (tn < NT) {
#pragma unroll
        for (int kk = 0; kk < MM_KCH; kk++) {
          if (kk < nk) {
            uint32_t b0[2], b1[2];
            if (V2) decode_regs<HB, CB>(cur[kk], lane, b0, b1);
            else decode_lane<HB, CB>(base + ((size_t)(kc + kk) * NT + tn) * W32, lane, b0, b1);
#pragma unroll
            for (int m = 0; m < MT; m++) {
              if (m * 16 < nr) {
                const half* ap = As + (m * 16 + g) * MM_LDA + kk * 16 + 2 * t;
                uint32_t a[4];
                a[0] = *reinterpret_cast<const uint32_t*>(ap);
                a[1] = *reinterpret_cast<const uint32_t*>(ap + 8 * MM_LDA);
                a[2] = *reinterpret_cast<const uint32_t*>(ap + 8);
                a[3] = *reinterpret_cast<const uint32_t*>(ap + 8 * MM_LDA + 8);
                mma16816(acc[m][0], a, b0);
                mma16816(acc[m][1], a, b1);
              }
            }
          }
        }
      }
      __syncthreads();
    }
    if (tn < NT) {
#pragma unroll
      for (int m = 0; m < MT; m++)
#pragma unroll
        for (int h = 0; h < 2; h++) {
          const int col = tn * 16 + h * 8 + 2 * t;
          const int ra = m * 16 + g, rb = ra + 8;
          if (ra < nr)
            *reinterpret_cast<float2*>(pout + (size_t)(job.row0 + r0 + ra) * N + col) =
                make_float2(acc[m][h][0], acc[m][h][1]);
          if (rb < nr)
            *reinterpret_cast<float2*>(pout + (size_t)(job.row0 + r0 + rb) * N + col) =
                make_float2(acc[m][h][2], acc[m][h][3]);
        }
    }
  }
}

// DS_X3_STG (30 Nov / 1 Dec): the trellis of the CTA's 8 adjacent tiles per k-tile (8 x 16 HB bytes, contiguous) is
// staged into shared memory with cp.async 16-byte copies, STG_N stages deep (STG_N - 1 chunks of MM_KCH k-tiles in
// flight); each warp then fills the same TileRegs from shared memory and decodes as x3_mm_k v2. Same values and mma
// order: bit-identical to x3_mm_k. (The v2 kernel issues one 64-96-byte load per warp and tile.)
constexpr int STG_N = 4;
__device__ __forceinline__ void cp_async16(void* smem, const void* g) {
  const unsigned sa = (unsigned)__cvta_generic_to_shared(smem);
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(sa), "l"(g));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void cp_async_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }

// decode_lane's arithmetic on a tile in shared memory (plain loads instead of __ldg): the same 8 values
template <int HB, int CB>
__device__ __forceinline__ void decode_smem(const uint32_t* tile, int lane, uint32_t (&b0)[2], uint32_t (&b1)[2]) {
  constexpr int W32 = 4 * HB, RING = 128 * HB;
  const int first = (4 * HB * lane + HB / 2 - 16 + RING) % RING;
  const int w0 = first >> 5, off = first & 31;
  const uint32_t a = tile[w0], b = tile[(w0 + 1) % W32];
  uint32_t c = 0, d = 0;
  if (HB >= 5) c = tile[(w0 + 2) % W32];
  if (HB >= 12) d = tile[(w0 + 3) % W32];
  const uint64_t hi = ((uint64_t)a << 32) | b, lo = ((uint64_t)c << 32) | d;
  uint32_t s[8];
#pragma unroll
  for (int j = 0; j < 8; j++) s[j] = win16(hi, lo, off + x3_off<HB>(j));
  b0[0] = cb_pair<CB>(s[0], s[1]);
  b0[1] = cb_pair<CB>(s[2], s[3]);
  b1[0] = cb_pair<CB>(s[4], s[5]);
  b1[1] = cb_pair<CB>(s[6], s[7]);
}

template <int HB, int MT, int CB, bool DIRECT = false>
__global__ void __launch_bounds__(MM_WARPS * 32) x3_mm_stg_k(const half* __restrict__ xh, int K, int N,
                                                             const uint32_t* __restrict__ tr, size_t tr_stride,
                                                             const X3Job* __restrict__ jobs, const int* __restrict__ njobs,
                                                             float* __restrict__ part, size_t pss, int kps,
                                                             const uint32_t* __restrict__ tr_hi, int e_hi) {
  constexpr int W32 = 4 * HB, ROW = MM_WARPS * W32;  // u32 words of one k-tile row of the CTA's 8 tiles
  __shared__ __align__(16) half As[MT * 16 * MM_LDA];
  __shared__ __align__(16) uint32_t Ts[STG_N][MM_KCH][ROW];
  if (njobs && (int)blockIdx.z >= *njobs) return;
  const X3Job job = jobs[blockIdx.z];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int KT = K / 16, NT = N / 16;
  const int tn0 = blockIdx.x * MM_WARPS, tn = tn0 + warp;
  const int ntile = min(MM_WARPS, NT - tn0);  // tiles of this CTA (the last CTA may have fewer)
  const int k_lo = blockIdx.y * kps, k_hi = min(KT, k_lo + kps);
  if (k_lo >= k_hi) return;
  const uint32_t* base = job.e >= e_hi ? tr_hi + (size_t)(job.e - e_hi) * tr_stride : tr + (size_t)job.e * tr_stride;
  float* pout = part + (size_t)blockIdx.y * pss;
  const int g = lane >> 2, t = lane & 3;
  const int vec_row = ntile * W32 / 4;  // 16-byte vectors in one k-tile row
  auto issue = [&](int kc, int stage) {  // chunk starting at k-tile kc -> Ts[stage]
    for (int i = threadIdx.x; i < MM_KCH * vec_row; i += MM_WARPS * 32) {
      const int kk = i / vec_row, v = i % vec_row;
      if (kc + kk < k_hi)
        cp_async16(&Ts[stage][kk][v * 4], base + ((size_t)(kc + kk) * NT + tn0) * W32 + v * 4);
    }
  };
  for (int r0 = 0; r0 < job.rows; r0 += 16 * MT) {
    const int nr = min(16 * MT, job.rows - r0);
    float acc[MT][2][4];
#pragma unroll
    for (int m = 0; m < MT; m++)
#pragma unroll
      for (int h = 0; h < 2; h++)
#pragma unroll
        for (int i = 0; i < 4; i++) acc[m][h][i] = 0.f;
    __syncthreads();  // a previous row pass may still read Ts
#pragma unroll
    for (int p = 0; p < STG_N - 1; p++) {
      issue(k_lo + p * MM_KCH, p);
      cp_async_commit();
    }
    int stage = 0;
    for (int kc = k_lo; kc < k_hi; kc += MM_KCH) {
      const int nk = min(MM_KCH, k_hi - kc);
      for (int i = threadIdx.x; i < MT * 16 * 8; i += MM_WARPS * 32) {
        const int r = i >> 3, c8 = i & 7;
        uint4 v = make_uint4(0, 0, 0, 0);
        if (r < nr && c8 < nk * 2)
          v = *reinterpret_cast<const uint4*>(xh + (size_t)(job.row0 + r0 + r) * K + kc * 16 + c8 * 8);
        *reinterpret_cast<uint4*>(As + r * MM_LDA + c8 * 8) = v;
      }
      cp_async_wait<STG_N - 2>();  // this chunk's group has landed (the later STG_N - 2 may be in flight)
      __syncthreads();
      if (DIRECT) {  // decode straight from shared memory; the stage is refilled after this chunk's math
        if (tn < NT) {
#pragma unroll
          for (int kk = 0; kk < MM_KCH; kk++) {
            if (kk < nk) {
              uint32_t b0[2], b1[2];
              decode_smem<HB, CB>(&Ts[stage][kk][warp * W32], lane, b0, b1);
#pragma unroll
              for (int m = 0; m < MT; m++) {
                if (m * 16 < nr) {
                  const half* ap = As + (m * 16 + g) * MM_LDA + kk * 16 + 2 * t;
                  uint32_t a[4];
                  a[0] = *reinterpret_cast<const uint32_t*>(ap);
                  a[1] = *reinterpret_cast<const uint32_t*>(ap + 8 * MM_LDA);
                  a[2] = *reinterpret_cast<const uint32_t*>(ap + 8);
                  a[3] = *reinterpret_cast<const uint32_t*>(ap + 8 * MM_LDA + 8);
                  mma16816(acc[m][0], a, b0);
                  mma16816(acc[m][1], a, b1);
                }
              }
            }
          }
        }
        __syncthreads();  // the stage and As are free
        issue(kc + (STG_N - 1) * MM_KCH, (stage + STG_N - 1) % STG_N);  // the stage read last iteration
        cp_async_commit();
        stage = (stage + 1) % STG_N;
        continue;
      }
      TileRegs<HB> cur[MM_KCH];
      if (tn < NT)
#pragma unroll
        for (int kk = 0; kk < MM_KCH; kk++)
#pragma unroll
          for (int r = 0; r < TileRegs<HB>::WPL; r++) {
            const int i = r * 32 + lane;
            cur[kk].w[r] = i < W32 ? Ts[stage][kk][warp * W32 + i] : 0u;
          }
      __syncthreads();  // every warp has its words: the stage can be refilled
      issue(kc + (STG_N - 1) * MM_KCH, (stage + STG_N - 1) % STG_N);  // the stage read last iteration
      cp_async_commit();
      stage = (stage + 1) % STG_N;
      if (tn < NT) {
#pragma unroll
        for (int kk = 0; kk < MM_KCH; kk++) {
          if (kk < nk) {
            uint32_t b0[2], b1[2];
            decode_regs<HB, CB>(cur[kk], lane, b0, b1);
#pragma unroll
            for (int m = 0; m < MT; m++) {
              if (m * 16 < nr) {
                const half* ap = As + (m * 16 + g) * MM_LDA + kk * 16 + 2 * t;
                uint32_t a[4];
                a[0] = *reinterpret_cast<const uint32_t*>(ap);
                a[1] = *reinterpret_cast<const uint32_t*>(ap + 8 * MM_LDA);
                a[2] = *reinterpret_cast<const uint32_t*>(ap + 8);
                a[3] = *reinterpret_cast<const uint32_t*>(ap + 8 * MM_LDA + 8);
                mma16816(acc[m][0], a, b0);
                mma16816(acc[m][1], a, b1);
              }
            }
          }
        }
      }
      __syncthreads();  // As is rewritten by the next chunk
    }
    cp_async_wait<0>();
    if (tn < NT) {
#pragma unroll
      for (int m = 0; m < MT; m++)
#pragma unroll
        for (int h = 0; h < 2; h++) {
          const int col = tn * 16 + h * 8 + 2 * t;
          const int ra = m * 16 + g, rb = ra + 8;
          if (ra < nr)
            *reinterpret_cast<float2*>(pout + (size_t)(job.row0 + r0 + ra) * N + col) =
                make_float2(acc[m][h][0], acc[m][h][1]);
          if (rb < nr)
            *reinterpret_cast<float2*>(pout + (size_t)(job.row0 + r0 + rb) * N + col) =
                make_float2(acc[m][h][2], acc[m][h][3]);
        }
    }
  }
}

template <int HB, int CB>
__global__ void x3_recon_k(const uint32_t* __restrict__ tr, int K, int N, half* __restrict__ out) {
  const int lane = threadIdx.x & 31;
  const long tile = ((long)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int NT = N / 16;
  if (tile >= (long)(K / 16) * NT) return;
  const int tk = (int)(tile / NT), tn = (int)(tile % NT);
  uint32_t b0[2], b1[2];
  decode_lane<HB, CB>(tr + (size_t)tile * 4 * HB, lane, b0, b1);
  const int g = lane >> 2, t = lane & 3;
  const half* h0 = reinterpret_cast<const half*>(b0);
  const half* h1 = reinterpret_cast<const half*>(b1);
  half* o = out + (size_t)(tk * 16) * N + tn * 16;
  // b0[0] = (k 2t, n g), (k 2t+1, n g); b0[1] = (k 2t+8, g), (2t+9, g); b1 the same at column g+8
  o[(2 * t) * N + g] = h0[0];
  o[(2 * t + 1) * N + g] = h0[1];
  o[(2 * t + 8) * N + g] = h0[2];
  o[(2 * t + 9) * N + g] = h0[3];
  o[(2 * t) * N + g + 8] = h1[0];
  o[(2 * t + 1) * N + g + 8] = h1[1];
  o[(2 * t + 8) * N + g + 8] = h1[2];
  o[(2 * t + 9) * N + g + 8] = h1[3];
}

// Dense F16 linears (X3W::dw, 15 Dec): x (bf16 / fp32) -> fp16 rows, and the fp32 GEMM result -> out (op)= alpha * y
__global__ void x3_dense_in_k(const void* __restrict__ x, int xf32, int ldx, int M, int K, half* __restrict__ xh) {
  const long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= (long)M * K) return;
  const int row = (int)(i / K), col = (int)(i % K);
  const float v = xf32 ? ((const float*)x)[(size_t)row * ldx + col] : __bfloat162float(((const bf16*)x)[(size_t)row * ldx + col]);
  xh[i] = __float2half_rn(v);
}
__global__ void x3_dense_out_k(const float* __restrict__ part, int M, int N, void* __restrict__ out, int of32, int ldo,
                               int acc, const float* __restrict__ alpha) {
  const long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= (long)M * N) return;
  const int row = (int)(i / N), col = (int)(i % N);
  float v = part[i] * (alpha ? alpha[row] : 1.f);
  if (of32) {
    float* o = (float*)out + (size_t)row * ldo + col;
    *o = acc ? *o + v : v;
  } else {
    bf16* o = (bf16*)out + (size_t)row * ldo + col;
    *o = __float2bfloat16_rn(acc ? __bfloat162float(*o) + v : v);
  }
}

}  // namespace
int ds_knob_epoch = 0;
namespace {
template <int HB, bool V2, int CB>
void launch_mm3(int MT, dim3 grid, const half* xh, const X3W& w, const X3Job* jobs, const int* nj, float* part,
                size_t pss, int kps, cudaStream_t st) {
  // DS_X3_STG (bit-identical): 1 | 2 = grouped (expert) one-row launches through x3_mm_stg_k (2: decode from shared
  // memory); 11 | 12 = every one-row launch. Dense GEMVs with large K splits got slower staged (short K ranges).
  static int stg_env, stg_dense, seen = -1;  // DS_X3_STG default 2 (1 Dec: B=1 47.24 -> 46.55, B=8 54.02 -> 52.77 ms)
  // DS_X3_STG_DENSE (bit-identical: mode 2 is v2's arithmetic; default 1 since 6 Dec): dense one-row launches whose K
  // range per split is at least this many 16-row k-tiles go staged too (1 = 64): wq_b (80), wo_b (128), head (320),
  // Engram wkv (384). The short ranges of the large-split dense launches stay unstaged (they got slower staged).
  // 6 Dec, TP=2 at 16k, alternating order, 4 runs each: B=1 38.65 -> 38.26 ms, B=8 50.27 -> 49.72 ms. 0 = off.
  if (seen != ds_knob_epoch) {
    const int v = env_int("DS_X3_STG_DENSE", 1);
    stg_env = env_int("DS_X3_STG", 2), stg_dense = v == 1 ? 64 : v, seen = ds_knob_epoch;
  }
  const int stg = stg_env > 10 ? stg_env - 10 : nj ? stg_env : (stg_dense > 0 && kps >= stg_dense ? 2 : 0);
  if (MT == 1 && V2 && stg == 2)
    x3_mm_stg_k<HB, 1, CB, true><<<grid, MM_WARPS * 32, 0, st>>>(xh, w.K, w.N, w.tr, w.tr_stride(), jobs, nj, part, pss, kps, w.tr_hi, w.e_hi);
  else if (MT == 1 && V2 && stg)
    x3_mm_stg_k<HB, 1, CB><<<grid, MM_WARPS * 32, 0, st>>>(xh, w.K, w.N, w.tr, w.tr_stride(), jobs, nj, part, pss, kps, w.tr_hi, w.e_hi);
  else if (MT == 1)
    x3_mm_k<HB, 1, V2, CB><<<grid, MM_WARPS * 32, 0, st>>>(xh, w.K, w.N, w.tr, w.tr_stride(), jobs, nj, part, pss, kps, w.tr_hi, w.e_hi);
  else if (MT == 2)
    x3_mm_k<HB, 2, V2, CB><<<grid, MM_WARPS * 32, 0, st>>>(xh, w.K, w.N, w.tr, w.tr_stride(), jobs, nj, part, pss, kps, w.tr_hi, w.e_hi);
  else
    x3_mm_k<HB, 4, V2, CB><<<grid, MM_WARPS * 32, 0, st>>>(xh, w.K, w.N, w.tr, w.tr_stride(), jobs, nj, part, pss, kps, w.tr_hi, w.e_hi);
}
// mul1 (cb 2) keeps v1 and v2; mcg (cb 1, GLM) only v2, and only 4 bits (the GLM pack): fewer instantiations
template <int HB, bool V2>
void launch_mm2(int MT, dim3 grid, const half* xh, const X3W& w, const X3Job* jobs, const int* nj, float* part,
                size_t pss, int kps, cudaStream_t st) {
  if (w.cb == 2) launch_mm3<HB, V2, 2>(MT, grid, xh, w, jobs, nj, part, pss, kps, st);
  else if constexpr (V2 && HB == 8) {
    if (w.cb == 1) launch_mm3<HB, V2, 1>(MT, grid, xh, w, jobs, nj, part, pss, kps, st);
    else DIE("EXL3: codebook %d not supported", w.cb);
  } else DIE("EXL3: codebook %d with %d half-bits%s not built", w.cb, HB, V2 ? "" : " (v1)");
}
template <int HB>
void launch_mm(int MT, dim3 grid, const half* xh, const X3W& w, const X3Job* jobs, const int* nj, float* part,
               size_t pss, int kps, cudaStream_t st) {
  static const bool v2 = !getenv("DS_X3_V2") || atoi(getenv("DS_X3_V2")) != 0;  // default on (byte-identical, 28 Nov); 0 = v1
  if (v2) launch_mm2<HB, true>(MT, grid, xh, w, jobs, nj, part, pss, kps, st);
  else launch_mm2<HB, false>(MT, grid, xh, w, jobs, nj, part, pss, kps, st);
}

}  // namespace

void x3_had_in(const void* x, bool xf32, int ldx, int M, const X3W& w, half* xh, cudaStream_t st, const int* rowmap,
               const int* row_e, const int* nrows_dev) {
  if (M <= 0) return;
  if (w.dw) DIE("x3_had_in: dense F16 linear (use x3_linear)");
  const long warps = (long)M * (w.K / 128);
  x3_had_in_k<<<(unsigned)cdiv((int)warps, 4), 128, 0, st>>>(x, xf32, ldx, M, w.K, w.suh, xh, rowmap, row_e, nrows_dev);
  CK(cudaGetLastError());
}

void x3_had_out(const float* part, size_t pss, int ksplit, int M, const X3W& w, void* out, bool of32, int ldo,
                bool accumulate, cudaStream_t st, const float* alpha, const int* row_e, const int* nrows_dev) {
  if (M <= 0) return;
  const long warps = (long)M * (w.N / 128);
  x3_had_out_k<<<(unsigned)cdiv((int)warps, 4), 128, 0, st>>>(part, pss, ksplit, M, w.N, w.svh, out, of32, ldo,
                                                               accumulate, alpha, row_e, nrows_dev);
  CK(cudaGetLastError());
}

int x3_mm(const half* xh, const X3W& w, const X3Job* jobs, const int* njobs_dev, int njobs_max, int max_rows,
          float* part, size_t pss, int ksplit, cudaStream_t st) {
  if (njobs_max <= 0) return 0;
  const int KT = w.K / 16, NT = w.N / 16;
  int kps = cdiv(KT, ksplit);
  kps = cdiv(kps, MM_KCH) * MM_KCH;
  const int ks = cdiv(KT, kps);
  dim3 grid(cdiv(NT, MM_WARPS), ks, njobs_max);
  const int MT = max_rows <= 16 ? 1 : max_rows <= 32 ? 2 : 4;
  if (w.dw) DIE("x3_mm: dense F16 linear (use x3_linear)");
  switch (w.hb) {  // half-bits: 5 = 2.5 bits (half-integer, mul1)
    case 4: launch_mm<4>(MT, grid, xh, w, jobs, njobs_dev, part, pss, kps, st); break;
    case 5: launch_mm<5>(MT, grid, xh, w, jobs, njobs_dev, part, pss, kps, st); break;
    case 6: launch_mm<6>(MT, grid, xh, w, jobs, njobs_dev, part, pss, kps, st); break;
    case 8: launch_mm<8>(MT, grid, xh, w, jobs, njobs_dev, part, pss, kps, st); break;
    case 10: launch_mm<10>(MT, grid, xh, w, jobs, njobs_dev, part, pss, kps, st); break;
    case 12: launch_mm<12>(MT, grid, xh, w, jobs, njobs_dev, part, pss, kps, st); break;
    case 16: launch_mm<16>(MT, grid, xh, w, jobs, njobs_dev, part, pss, kps, st); break;
    default: DIE("EXL3: %d half-bits not supported", w.hb);
  }
  CK(cudaGetLastError());
  return ks;
}

int x3_pick_ksplit(int M, const X3W& w) {
  const int KT = w.K / 16, ctas = cdiv(w.N / 16, MM_WARPS);
  if (M > 64) return 1;
  int ks = std::max(1, 96 / std::max(1, ctas));
  ks = std::min(ks, std::max(1, KT / 8));
  int kps = cdiv(cdiv(KT, ks), MM_KCH) * MM_KCH;  // the split actually launched (x3_mm rounds the same way)
  return cdiv(KT, kps);
}

int x3_mm_dense(const half* xh, const X3W& w, int M, float* part, int ksplit, X3Job* job, cudaStream_t st,
                const X3Job* dense_jobs) {
  if (dense_jobs && M <= 64) {
    job = const_cast<X3Job*>(dense_jobs + M);
  } else {
    X3Job j{0, 0, M};
    CK(cudaMemcpyAsync(job, &j, sizeof j, cudaMemcpyHostToDevice, st));
  }
  return x3_mm(xh, w, job, nullptr, 1, M, part, (size_t)M * w.N, ksplit, st);
}

void x3_reconstruct(const X3W& w, int e, half* out, cudaStream_t st) {
  const long tiles = (long)(w.K / 16) * (w.N / 16);
  const uint32_t* tr = w.tr + (size_t)e * w.tr_stride();
  const unsigned grid = (unsigned)cdiv((int)tiles, 8);
  if (w.dw) DIE("x3_reconstruct: dense F16 linear");
  if (w.cb == 1) {
    if (w.hb != 8) DIE("EXL3: mcg with %d half-bits not built", w.hb);
    x3_recon_k<8, 1><<<grid, 256, 0, st>>>(tr, w.K, w.N, out);
  } else if (w.cb != 2) {
    DIE("EXL3: codebook %d not supported", w.cb);
  } else switch (w.hb) {
    case 4: x3_recon_k<4, 2><<<grid, 256, 0, st>>>(tr, w.K, w.N, out); break;
    case 5: x3_recon_k<5, 2><<<grid, 256, 0, st>>>(tr, w.K, w.N, out); break;
    case 6: x3_recon_k<6, 2><<<grid, 256, 0, st>>>(tr, w.K, w.N, out); break;
    case 8: x3_recon_k<8, 2><<<grid, 256, 0, st>>>(tr, w.K, w.N, out); break;
    case 10: x3_recon_k<10, 2><<<grid, 256, 0, st>>>(tr, w.K, w.N, out); break;
    case 12: x3_recon_k<12, 2><<<grid, 256, 0, st>>>(tr, w.K, w.N, out); break;
    case 16: x3_recon_k<16, 2><<<grid, 256, 0, st>>>(tr, w.K, w.N, out); break;
    default: DIE("EXL3: %d half-bits not supported", w.hb);
  }
  CK(cudaGetLastError());
}

void x3_gemm_f16(const half* A, const half* B, float* D, int M, int N, int K, cudaStream_t st) {
  using namespace cutlass;
  using G = gemm::device::Gemm<half_t, layout::RowMajor, half_t, layout::RowMajor, float, layout::RowMajor, float,
                               arch::OpClassTensorOp, arch::Sm80, gemm::GemmShape<128, 128, 32>,
                               gemm::GemmShape<64, 64, 32>, gemm::GemmShape<16, 8, 16>,
                               epilogue::thread::LinearCombination<float, 4, float, float>,
                               gemm::threadblock::GemmIdentityThreadblockSwizzle<>, 3>;
  G op;
  typename G::Arguments args({M, N, K}, {(const half_t*)A, K}, {(const half_t*)B, N}, {D, N}, {D, N}, {1.f, 0.f});
  if (op.can_implement(args) != Status::kSuccess) DIE("x3_gemm_f16: cannot implement M %d N %d K %d", M, N, K);
  if (op(args, nullptr, st) != Status::kSuccess) DIE("x3_gemm_f16 failed");
}

void x3_linear(const void* x, bool xf32, int ldx, int M, const X3W& w, void* out, bool of32, int ldo, bool accumulate,
               const X3Scratch& s, cudaStream_t st, const float* alpha) {
  if (M <= 0) return;
  if (w.dw) {  // dense F16 W^T [K][N]: fp16 x @ W (CUTLASS, fp32 accumulate), in row blocks that fit the scratch
    const int rb = (int)std::min<size_t>({(size_t)M, s.part_elems / w.N, s.xh_elems / w.K});
    if (rb < 1) DIE("x3_linear: scratch too small for dense %d x %d", w.K, w.N);
    for (int r0 = 0; r0 < M; r0 += rb) {
      const int m = std::min(rb, M - r0);
      const void* xr = xf32 ? (const void*)((const float*)x + (size_t)r0 * ldx) : (const void*)((const bf16*)x + (size_t)r0 * ldx);
      x3_dense_in_k<<<(unsigned)cdiv((int)((long)m * w.K), 256), 256, 0, st>>>(xr, xf32, ldx, m, w.K, s.xh);
      x3_gemm_f16(s.xh, w.dw, s.part, m, w.N, w.K, st);
      void* orow = of32 ? (void*)((float*)out + (size_t)r0 * ldo) : (void*)((bf16*)out + (size_t)r0 * ldo);
      x3_dense_out_k<<<(unsigned)cdiv((int)((long)m * w.N), 256), 256, 0, st>>>(s.part, m, w.N, orow, of32, ldo,
                                                                                accumulate, alpha ? alpha + r0 : nullptr);
      CK(cudaGetLastError());
    }
    return;
  }
  if ((size_t)M * w.K > s.xh_elems) DIE("x3_linear: xh scratch too small (%d x %d)", M, w.K);
  x3_had_in(x, xf32, ldx, M, w, s.xh, st);
  if (M <= 64 || !s.wq) {
    int ks = x3_pick_ksplit(M, w);
    if ((size_t)ks * M * w.N > s.part_elems) {  // fewer K splits rather than a bigger scratch (x3_mm rounds ks down)
      ks = (int)(s.part_elems / ((size_t)M * w.N));
      if (ks < 1) DIE("x3_linear: part scratch too small (%d x %d)", M, w.N);
    }
    if (M <= 64) {
      ks = x3_mm_dense(s.xh, w, M, s.part, ks, s.job, st, s.dense_jobs);
    } else {  // no wq scratch: the skinny kernel loops over 64-row passes
      X3Job j{0, 0, M};
      CK(cudaMemcpyAsync(s.job, &j, sizeof j, cudaMemcpyHostToDevice, st));
      ks = x3_mm(s.xh, w, s.job, nullptr, 1, 64, s.part, (size_t)M * w.N, ks, st);
    }
    x3_had_out(s.part, (size_t)M * w.N, ks, M, w, out, of32, ldo, accumulate, st, alpha);
  } else {
    if ((size_t)w.K * w.N > s.wq_elems || (size_t)M * w.N > s.part_elems) DIE("x3_linear: wide scratch too small");
    x3_reconstruct(w, 0, s.wq, st);
    x3_gemm_f16(s.xh, s.wq, s.part, M, w.N, w.K, st);
    x3_had_out(s.part, 0, 1, M, w, out, of32, ldo, accumulate, st, alpha);
  }
}

// ---------------------------------------------------------------- host reference
static float h2f(uint16_t b) {
  __half_raw r;
  r.x = b;
  return __half2float(__half(r));
}
static uint16_t f2h_bits(double v) {
  __half h = __float2half_rn((float)v);  // v is exactly representable in fp32 here (see below)
  return __half_raw(h).x;
}

void x3_host_decode_tile(const uint32_t* tile, int hb, uint16_t out[256], int cb) {
  const int ring = 128 * hb;
  // window ends written as exllamav3 1.7.1 quant/frac.cu defines them (prefix sums of per-position step widths
  // D(i) = KA + bit (i mod 16) of MASK 0xAAAA for half-integer rates, K for integer ones): an independent statement
  // of the GPU kernels' closed form (x3_off)
  std::vector<int> ends(256);
  for (int p = 0, s = 0; p < 256; p++) ends[p] = s += (hb & 1) ? hb / 2 + ((0xAAAA >> (p & 15)) & 1) : hb / 2;
  if (ends[255] != ring) DIE("x3_host_decode_tile: %d half-bits: ring %d != %d", hb, ends[255], ring);
  auto bit = [&](int i) -> uint32_t { return (tile[i / 32] >> (31 - (i % 32))) & 1u; };
  const double scale = h2f(0x1eee), bias = h2f(0xc931);
  for (int p = 0; p < 256; p++) {
    const int end = ends[p];
    const int start = (end - 16 + ring) % ring;
    uint32_t s = 0;
    for (int b = 0; b < 16; b++) s = (s << 1) | bit((start + b) % ring);
    double v;
    if (cb == 1) {  // mcg: two fp16 halves summed, one rounding (the sum of two fp16 is exact in fp64)
      const uint32_t x = ((s * 0xCBAC1FEDu) & 0x8fff8fffu) ^ 0x3b603b60u;
      v = (double)h2f((uint16_t)(x & 0xffff)) + (double)h2f((uint16_t)(x >> 16));
    } else {
      const uint32_t x = s * 0x83DCD12Du;
      const double h = 1024 + (x & 255) + ((x >> 8) & 255) + ((x >> 16) & 255) + ((x >> 24) & 255);
      // fp64 multiply-add then one rounding to fp16 (the format's definition). h*scale+bias is exact in fp64 and,
      // with h <= 2044 and an 11-bit scale, exact in fp32 too, so rounding through float is the same single rounding.
      v = h * scale + bias;
    }
    const int lane = p / 8, j = p % 8;
    const int row = 2 * (lane % 4) + (j & 1) + 8 * ((j >> 1) & 1), col = lane / 4 + 8 * (j >> 2);
    out[row * 16 + col] = f2h_bits(v);
  }
}

void x3_host_dequant(const uint32_t* tr, const half* suh, const half* svh, int K, int N, int hb, double* W, int cb) {
  const int KT = K / 16, NT = N / 16;
  uint16_t t[256];
  for (int tk = 0; tk < KT; tk++)
    for (int tn = 0; tn < NT; tn++) {
      x3_host_decode_tile(tr + ((size_t)tk * NT + tn) * 4 * hb, hb, t, cb);
      for (int r = 0; r < 16; r++)
        for (int c = 0; c < 16; c++) W[(size_t)(tk * 16 + r) * N + tn * 16 + c] = h2f(t[r * 16 + c]);
    }
  // W = diag(suh) H_K Wq H_N diag(svh): rows (axis 0) in 128-blocks, then columns
  std::vector<double> tmp(128);
  const double inv = 1.0 / std::sqrt(128.0);
  auto H = [&](int i, int j) { return (__builtin_popcount(i & j) & 1) ? -inv : inv; };
  for (int c = 0; c < N; c++)
    for (int b = 0; b < K / 128; b++) {
      for (int i = 0; i < 128; i++) {
        double s = 0;
        for (int j = 0; j < 128; j++) s += H(i, j) * W[(size_t)(b * 128 + j) * N + c];
        tmp[i] = s;
      }
      for (int i = 0; i < 128; i++) W[(size_t)(b * 128 + i) * N + c] = tmp[i];
    }
  for (int r = 0; r < K; r++) {
    const double su = __half2float(suh[r]);
    for (int b = 0; b < N / 128; b++) {
      double* row = W + (size_t)r * N + b * 128;
      for (int i = 0; i < 128; i++) {
        double s = 0;
        for (int j = 0; j < 128; j++) s += H(i, j) * row[j];
        tmp[i] = s;
      }
      for (int i = 0; i < 128; i++) row[i] = tmp[i] * su * __half2float(svh[b * 128 + i]);
    }
  }
}

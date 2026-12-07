// Skinny bf16 GEMM for decode-sized M (<= 128 per launch, static smem at its 48 KB cap): y[M][N] = x[M][K] W[N][K]^T, bf16 in/out, fp32 accumulate.
// Weights are streamed once (memory bound): a CTA (4 warps) owns 64 output features x one K split; tensor cores with
// the weight tile as the MMA "A" operand (16 features per warp) and the tokens as "B" (n8 blocks). Split-K partials
// are reduced by a second kernel so short-N / long-K shapes (hyper-connection down, N = 328, K = 10240) fill the GPU.
#include "skinny.h"

namespace {
constexpr int TN = 64, TK = 64, NWS = 4, ROWB = TK * 2;  // features per CTA, K per stage, warps, bytes per smem row

__device__ __forceinline__ uint32_t swz(int row, int chunk) { return row * ROWB + ((chunk ^ (row & 7)) << 4); }
__device__ __forceinline__ void ldsm_x4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
               : "r"(addr));
}
__device__ __forceinline__ void ldsm_x2(uint32_t addr, uint32_t& r0, uint32_t& r1) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(r0), "=r"(r1) : "r"(addr));
}
__device__ __forceinline__ void mma(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                    uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void cp16(uint32_t dst, const void* src, bool ok) {
  int sz = ok ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(sz));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void cp_wait() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
}

// NB = n8 blocks of tokens (M <= 8*NB). grid (cdiv(N, 64), ksplit); kper = K elements per split (multiple of 64).
template <int NB>
__global__ void __launch_bounds__(NWS * 32) skinny_kernel(const bf16* __restrict__ x, const bf16* __restrict__ W,
                                                         bf16* __restrict__ y, float* __restrict__ part, int M, int N,
                                                         int K, int kper) {
  constexpr int MR = 8 * NB;  // token rows staged
  __shared__ __align__(128) uint8_t smem[2 * (TN + MR) * ROWB];
  const uint32_t s0 = (uint32_t)__cvta_generic_to_shared(smem);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t4 = lane & 3;
  const int n0 = blockIdx.x * TN, kb = blockIdx.y * kper, ke = min(K, kb + kper);
  auto stage = [&](int s, int k0) {
    uint32_t sw = s0 + s * (TN + MR) * ROWB, sx = sw + TN * ROWB;
    for (int i = tid; i < TN * 8; i += NWS * 32) {
      int r = i >> 3, c = i & 7, n = n0 + r;
      cp16(sw + swz(r, c), W + (size_t)min(n, N - 1) * K + k0 + c * 8, n < N);
    }
    for (int i = tid; i < MR * 8; i += NWS * 32) {
      int r = i >> 3, c = i & 7;
      cp16(sx + swz(r, c), x + (size_t)min(r, M - 1) * K + k0 + c * 8, r < M);
    }
  };
  float acc[NB][4];
#pragma unroll
  for (int b = 0; b < NB; b++) acc[b][0] = acc[b][1] = acc[b][2] = acc[b][3] = 0.f;
  int nst = (ke - kb) / TK;
  stage(0, kb);
  cp_commit();
  for (int it = 0; it < nst; it++) {
    if (it + 1 < nst) stage((it + 1) & 1, kb + (it + 1) * TK);
    cp_commit();
    cp_wait<1>();
    __syncthreads();
    uint32_t sw = s0 + (it & 1) * (TN + MR) * ROWB, sx = sw + TN * ROWB;
#pragma unroll
    for (int kk = 0; kk < TK / 16; kk++) {
      uint32_t a0, a1, a2, a3;
      ldsm_x4(sw + swz(warp * 16 + (lane & 15), kk * 2 + (lane >> 4)), a0, a1, a2, a3);
#pragma unroll
      for (int b = 0; b < NB; b++) {
        uint32_t b0, b1;
        ldsm_x2(sx + swz(b * 8 + (lane & 7), kk * 2 + ((lane >> 3) & 1)), b0, b1);
        mma(acc[b], a0, a1, a2, a3, b0, b1);
      }
    }
    __syncthreads();
  }
  // acc[b]: c0,c1 = (feature g, tokens 2t, 2t+1), c2,c3 = (feature g+8, ...)
  const int fa = n0 + warp * 16 + g, fb = fa + 8;
#pragma unroll
  for (int b = 0; b < NB; b++) {
    int m0 = b * 8 + 2 * t4;
#pragma unroll
    for (int j = 0; j < 4; j++) {
      int f = j < 2 ? fa : fb, m = m0 + (j & 1);
      if (f >= N || m >= M) continue;
      if (part) part[((size_t)blockIdx.y * M + m) * N + f] = acc[b][j];
      else y[(size_t)m * N + f] = __float2bfloat16(acc[b][j]);
    }
  }
}

// HC8 (2026-11-28): the same GEMM with fp8 e4m3 weights and one fp32 scale per weight row (y = x (W8 * ws)^T). The fp8
// tile is staged with cp.async and widened to bf16 (exact) into the MMA layout; the row scale is applied to the fp32 sum.
// SUB: the CTA walks nsub consecutive K sub-ranges (gridDim.y == 1), scales and adds their partial sums in registers in order,
// which is exactly what the fp32 partial buffer plus skinny_reduce computes (s = 0; s += part[k]), without the buffer, the reduce launch
// and their traffic (the up projection's 2 splits moved 8 MB of partials for a 2 MB weight matrix).
template <int NB, bool SUB>
__global__ void __launch_bounds__(NWS * 32) skinny8_kernel(const bf16* __restrict__ x, const uint8_t* __restrict__ W,
                                                          const float* __restrict__ ws, bf16* __restrict__ y,
                                                          float* __restrict__ part, int M, int N, int K, int kper, int nsub) {
  constexpr int MR = 8 * NB;
  extern __shared__ __align__(128) uint8_t smem[];  // [2][(TN + MR) * ROWB] bf16 tiles, then [2][TN][TK] fp8
  const uint32_t s0 = (uint32_t)__cvta_generic_to_shared(smem);
  uint8_t* w8 = smem + 2 * (TN + MR) * ROWB;
  const uint32_t s8 = s0 + 2 * (TN + MR) * ROWB;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t4 = lane & 3;
  const int n0 = blockIdx.x * TN, kb = blockIdx.y * kper, ke = min(K, kb + kper);
  auto stage = [&](int s, int k0) {
    uint32_t sx = s0 + s * (TN + MR) * ROWB + TN * ROWB, sw8 = s8 + s * TN * TK;
    for (int i = tid; i < TN * (TK / 16); i += NWS * 32) {
      int r = i / (TK / 16), c = i % (TK / 16), n = n0 + r;
      cp16(sw8 + r * TK + c * 16, W + (size_t)min(n, N - 1) * K + k0 + c * 16, n < N);
    }
    for (int i = tid; i < MR * 8; i += NWS * 32) {
      int r = i >> 3, c = i & 7;
      cp16(sx + swz(r, c), x + (size_t)min(r, M - 1) * K + k0 + c * 8, r < M);
    }
  };
  float acc[NB][4];
#pragma unroll
  for (int b = 0; b < NB; b++) acc[b][0] = acc[b][1] = acc[b][2] = acc[b][3] = 0.f;
  const int fa = n0 + warp * 16 + g, fb = fa + 8;
  const float sa = fa < N ? ws[fa] : 0.f, sb = fb < N ? ws[fb] : 0.f;
  float run[SUB ? NB : 1][4];
  if constexpr (SUB) {
#pragma unroll
    for (int b = 0; b < NB; b++) run[b][0] = run[b][1] = run[b][2] = run[b][3] = 0.f;
  }
  const int nst = (ke - kb) / TK;
  const int per = SUB ? nst / nsub : nst;  // stages per sub-range
  stage(0, kb);
  cp_commit();
  for (int it = 0; it < nst; it++) {
    if (it + 1 < nst) stage((it + 1) & 1, kb + (it + 1) * TK);
    cp_commit();
    cp_wait<1>();
    __syncthreads();
    uint32_t sw = s0 + (it & 1) * (TN + MR) * ROWB, sx = sw + TN * ROWB;
    {  // widen this stage's fp8 tile into the bf16 MMA tile (8 values = one 16-byte swizzled chunk per item)
      uint8_t* swp = smem + (it & 1) * (TN + MR) * ROWB;
      const uint8_t* src = w8 + (it & 1) * TN * TK;
      for (int i = tid; i < TN * 8; i += NWS * 32) {
        int r = i >> 3, c = i & 7;
        uint2 v = *(const uint2*)(src + r * TK + c * 8);
        __align__(16) __nv_bfloat162 o[4];
        const uint32_t wv[2] = {v.x, v.y};
#pragma unroll
        for (int h = 0; h < 2; h++)
#pragma unroll
          for (int q = 0; q < 2; q++) {
            __half2_raw hr = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)((wv[h] >> (16 * q)) & 0xffff), __NV_E4M3);
            o[h * 2 + q] = __float22bfloat162_rn(__half22float2(*reinterpret_cast<__half2*>(&hr)));
          }
        *(uint4*)(swp + swz(r, c)) = *(const uint4*)o;
      }
    }
    __syncthreads();
#pragma unroll
    for (int kk = 0; kk < TK / 16; kk++) {
      uint32_t a0, a1, a2, a3;
      ldsm_x4(sw + swz(warp * 16 + (lane & 15), kk * 2 + (lane >> 4)), a0, a1, a2, a3);
#pragma unroll
      for (int b = 0; b < NB; b++) {
        uint32_t b0, b1;
        ldsm_x2(sx + swz(b * 8 + (lane & 7), kk * 2 + ((lane >> 3) & 1)), b0, b1);
        mma(acc[b], a0, a1, a2, a3, b0, b1);
      }
    }
    __syncthreads();
    if constexpr (SUB) {
      if ((it + 1) % per == 0) {  // this sub-range's scaled partial joins the running sum, in split order
#pragma unroll
        for (int b = 0; b < NB; b++)
#pragma unroll
          for (int j = 0; j < 4; j++) {
            run[b][j] = __fadd_rn(run[b][j], __fmul_rn(acc[b][j], j < 2 ? sa : sb));  // two roundings, as partial buffer + reduce
            acc[b][j] = 0.f;
          }
      }
    }
  }
#pragma unroll
  for (int b = 0; b < NB; b++) {
    int m0 = b * 8 + 2 * t4;
#pragma unroll
    for (int j = 0; j < 4; j++) {
      int f = j < 2 ? fa : fb, m = m0 + (j & 1);
      if (f >= N || m >= M) continue;
      float v;
      if constexpr (SUB) v = run[b][j];
      else v = acc[b][j] * (j < 2 ? sa : sb);
      if (part) part[((size_t)blockIdx.y * M + m) * N + f] = v;
      else y[(size_t)m * N + f] = __float2bfloat16(v);
    }
  }
}

__global__ void skinny_reduce(const float* part, int ks, int MN, bf16* y) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= MN) return;
  float s = 0.f;
  for (int k = 0; k < ks; k++) s += part[(size_t)k * MN + i];
  y[i] = __float2bfloat16(s);
}

float* g_part = nullptr;
size_t g_part_n = 0;
int g_part_gen = 0;
int g_nsm = 0;
}  // namespace

void gemm_bf16_skinny(const bf16* x, const bf16* W, bf16* y, int M, int N, int K, cudaStream_t st) {
  if (M > 128 || K % TK) DIE("skinny gemm: M=%d K=%d", M, K);
  if (!g_nsm) CK(cudaDeviceGetAttribute(&g_nsm, cudaDevAttrMultiProcessorCount, 0));
  int nt = cdiv(N, TN), kt = K / TK;
  int ks = std::max(1, std::min(kt, cdiv(3 * g_nsm, nt)));  // aim for ~3 CTAs per SM
  int kper = cdiv(kt, ks) * TK;
  ks = cdiv(K, kper);
  float* part = nullptr;
  if (ks > 1) {
    size_t need = (size_t)ks * M * N;
    if (need > g_part_n) {
      if (g_part) CK(cudaFree(g_part));
      g_part_n = std::max(need, (size_t)4 << 20);
      g_part = dalloc<float>(g_part_n);
      g_part_gen++;
    }
    part = g_part;
  }
  dim3 grid(nt, ks);
  int nb = cdiv(M, 8);
  switch (nb) {
    case 1: skinny_kernel<1><<<grid, NWS * 32, 0, st>>>(x, W, y, part, M, N, K, kper); break;
    case 2: skinny_kernel<2><<<grid, NWS * 32, 0, st>>>(x, W, y, part, M, N, K, kper); break;
    case 3: case 4: skinny_kernel<4><<<grid, NWS * 32, 0, st>>>(x, W, y, part, M, N, K, kper); break;
    case 5: case 6: case 7: case 8: skinny_kernel<8><<<grid, NWS * 32, 0, st>>>(x, W, y, part, M, N, K, kper); break;
    default: skinny_kernel<16><<<grid, NWS * 32, 0, st>>>(x, W, y, part, M, N, K, kper); break;
  }
  if (ks > 1) skinny_reduce<<<cdiv(M * N, 256), 256, 0, st>>>(part, ks, M * N, y);
}

void gemm_fp8w_skinny(const bf16* x, const uint8_t* W, const float* ws, bf16* y, int M, int N, int K, cudaStream_t st) {
  if (M > 128 || K % TK) DIE("skinny8 gemm: M=%d K=%d", M, K);
  if (!g_nsm) CK(cudaDeviceGetAttribute(&g_nsm, cudaDevAttrMultiProcessorCount, 0));
  int nt = cdiv(N, TN), kt = K / TK;
  int ks = std::max(1, std::min(kt, cdiv(3 * g_nsm, nt)));
  int kper = cdiv(kt, ks) * TK;
  ks = cdiv(K, kper);
  // Few splits and plenty of N tiles (the up projection: 128 tiles, 2 splits): one CTA walks the splits and adds the scaled partials
  // in order in registers (bit-identical to the partial buffer + skinny_reduce, minus the buffer, the reduce launch and their traffic).
  // SKINNY_SUB=0 turns it off.
  static const bool sub_on = !getenv("SKINNY_SUB") || atoi(getenv("SKINNY_SUB")) != 0;
  const bool sub = sub_on && ks > 1 && ks <= 4 && nt >= g_nsm && kt % ks == 0 && kper == K / ks;
  float* part = nullptr;
  if (ks > 1 && !sub) {
    size_t need = (size_t)ks * M * N;
    if (need > g_part_n) {
      if (g_part) CK(cudaFree(g_part));
      g_part_n = std::max(need, (size_t)4 << 20);
      g_part = dalloc<float>(g_part_n);
      g_part_gen++;
    }
    part = g_part;
  }
  dim3 grid(nt, sub ? 1 : ks);
  const int nsub = sub ? ks : 1, kpl = sub ? K : kper;
  auto launch = [&](auto kern, int nb, bool is_sub) {
    const int smem = 2 * (TN + 8 * nb) * ROWB + 2 * TN * TK;
    static bool attr[2][17] = {};
    if (!attr[is_sub][nb]) {
      CK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
      attr[is_sub][nb] = true;
    }
    kern<<<grid, NWS * 32, smem, st>>>(x, W, ws, y, part, M, N, K, kpl, nsub);
  };
  int nb = cdiv(M, 8);
#define SK8(NBV) (sub ? launch(skinny8_kernel<NBV, true>, NBV, true) : launch(skinny8_kernel<NBV, false>, NBV, false))
  if (nb == 1) SK8(1);
  else if (nb == 2) SK8(2);
  else if (nb <= 4) SK8(4);
  else if (nb <= 8) SK8(8);
  else SK8(16);
#undef SK8
  if (ks > 1 && !sub) skinny_reduce<<<cdiv(M * N, 256), 256, 0, st>>>(part, ks, M * N, y);
}

int skinny_scratch_gen() { return g_part_gen; }

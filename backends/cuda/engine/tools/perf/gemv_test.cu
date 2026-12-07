// gemv_test: skinny GEMV (src/gemv.cu) vs the CUTLASS wrappers (src/gemm.cu) on the 27B's decode shapes.
// Same quantized operands into both; reports max |diff| / max |ref|, time and weight GB/s for each. usage: gemv_test [iters]
#include <cstdio>
#include <random>
#include <vector>
#include "../../src/common.h"
#include "../../src/gemm.h"
#include "../../src/gemv.h"
#include "../../src/quant.cuh"

__global__ void k_quant_fp4(const bf16* x, int M, int K, float gin, uint8_t* q, uint8_t* sf) {
  int nkb = K / 16, nkt = (nkb + 3) / 4;
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= M * nkb) return;
  int r = idx / nkb, kb = idx % nkb;
  float v[16];
  for (int i = 0; i < 16; i++) v[i] = __bfloat162float(x[(size_t)r * K + kb * 16 + i]);
  quant_fp4_block(v, gin, q + (size_t)r * K / 2 + kb * 8, sf + sf_off(r, kb, nkt));
}
__global__ void k_quant_fp8(const bf16* x, int K, fp8* q, float* s) {
  int r = blockIdx.x;
  float amax = 0;
  for (int k = threadIdx.x; k < K; k += blockDim.x) amax = fmaxf(amax, fabsf(__bfloat162float(x[(size_t)r * K + k])));
  __shared__ float red[32];
  for (int o = 16; o; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(~0u, amax, o));
  if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = amax;
  __syncthreads();
  if (threadIdx.x < 32) {
    amax = threadIdx.x < blockDim.x / 32 ? red[threadIdx.x] : 0;
    for (int o = 16; o; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(~0u, amax, o));
    if (threadIdx.x == 0) red[0] = fmaxf(amax, 1e-12f) / 448.f;
  }
  __syncthreads();
  float sc = red[0];
  if (threadIdx.x == 0) s[r] = sc;
  for (int k = threadIdx.x; k < K; k += blockDim.x) q[(size_t)r * K + k] = fp8(__bfloat162float(x[(size_t)r * K + k]) / sc);
}
static bf16* rnd(size_t n, float scale, unsigned seed) {
  std::vector<bf16> h(n);
  std::mt19937 g(seed);
  std::normal_distribution<float> d(0.f, scale);
  for (auto& v : h) v = __float2bfloat16(d(g));
  bf16* p;
  CK(cudaMalloc(&p, n * 2));
  CK(cudaMemcpy(p, h.data(), n * 2, cudaMemcpyHostToDevice));
  return p;
}
static double cmp(const bf16* a, const bf16* b, size_t n) {
  std::vector<bf16> ha(n), hb(n);
  cudaMemcpy(ha.data(), a, n * 2, cudaMemcpyDeviceToHost);
  cudaMemcpy(hb.data(), b, n * 2, cudaMemcpyDeviceToHost);
  double md = 0, mr = 0;
  for (size_t i = 0; i < n; i++) {
    double x = __bfloat162float(ha[i]), y = __bfloat162float(hb[i]);
    md = fmax(md, fabs(x - y)), mr = fmax(mr, fabs(y));
  }
  return md / fmax(mr, 1e-30);
}
template <class F>
static float timeit(F f, int it, cudaStream_t st) {
  cudaEvent_t a, b;
  cudaEventCreate(&a), cudaEventCreate(&b);
  f();
  cudaEventRecord(a, st);
  for (int i = 0; i < it; i++) f();
  cudaEventRecord(b, st);
  cudaEventSynchronize(b);
  float ms;
  cudaEventElapsedTime(&ms, a, b);
  return ms * 1e3f / it;  // us
}
int main(int argc, char** argv) {
  int it = argc > 1 ? atoi(argv[1]) : 50;
  gemm_init(256 << 20);
  gemv_init(64 << 20);
  cudaStream_t st;
  cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking);
  struct Sh { const char* name; bool fp4; int N, K; };
  const Sh shapes[] = {{"fp8 gdn qkvz", 0, 16384, 5120}, {"fp8 gdn out", 0, 5120, 6144}, {"fp8 attn qkv", 0, 14336, 5120},
                       {"fp8 attn o", 0, 5120, 6144},    {"fp8 mlp gu (56-63)", 0, 34816, 5120},
                       {"fp8 mlp down (56-63)", 0, 5120, 17408}, {"fp8 lm_head", 0, 248320, 5120},
                       {"fp4 mlp gate/up", 1, 17408, 5120},     {"fp4 mlp down", 1, 5120, 17408}};
  printf("%-22s %2s %9s %9s %8s %8s %8s %10s\n", "shape", "M", "cutl us", "gemv us", "cutl GB/s", "gemv GB/s", "speedup", "rel diff");
  for (auto& s : shapes) {
    const int N = s.N, K = s.K;
    bf16* W = rnd((size_t)N * K, 0.02f, 1);
    bf16* X = rnd((size_t)8 * K, 1.f, 2);
    bf16* C = rnd((size_t)8 * N, 1.f, 3);
    bf16 *D1, *D2;
    CK(cudaMalloc(&D1, (size_t)128 * N * 2));
    CK(cudaMalloc(&D2, (size_t)8 * N * 2));
    double wbytes;
    for (int M : {1, 2, 4, 8}) {
      float tc, tg;
      double rel;
      if (s.fp4) {
        Fp4W w; w.N = N, w.K = K, w.alpha_w = 1.f / 3.f, w.gin = 3.f;
        CK(cudaMalloc(&w.q, (size_t)N * K / 2)); CK(cudaMalloc(&w.sf, sf_bytes(N, K)));
        cudaMemset(w.sf, 0, sf_bytes(N, K));
        k_quant_fp4<<<(N * (K / 16) + 255) / 256, 256, 0, st>>>(W, N, K, w.gin, w.q, w.sf);
        CK(cudaStreamSynchronize(st));
        gemv_prepare_fp4(w);
        Fp4Act a; a.gin = 5.f;
        CK(cudaMalloc(&a.q, (size_t)128 * K / 2)); CK(cudaMalloc(&a.sf, sf_bytes(128, K)));
        cudaMemset(a.q, 0, (size_t)128 * K / 2); cudaMemset(a.sf, 0, sf_bytes(128, K));
        k_quant_fp4<<<(M * (K / 16) + 255) / 256, 256, 0, st>>>(X, M, K, a.gin, a.q, a.sf);
        wbytes = (double)N * K / 2 + (double)N * K / 16;
        tc = timeit([&] { gemm_fp4(a, w, D1, C, M, st); }, it, st);
        tg = timeit([&] { gemv_fp4(a, w, D2, C, M, st); }, it, st);
        rel = cmp(D2, D1, (size_t)M * N);
        cudaFree(w.q), cudaFree(w.sf), cudaFree(w.sfr), cudaFree(a.q), cudaFree(a.sf);
      } else {
        Fp8W w; w.N = N, w.K = K;
        CK(cudaMalloc(&w.q, (size_t)N * K)); CK(cudaMalloc(&w.scale, N * 4));
        k_quant_fp8<<<N, 256, 0, st>>>(W, K, w.q, w.scale);
        Fp8Act a;
        CK(cudaMalloc(&a.q, (size_t)128 * K)); CK(cudaMalloc(&a.scale, 128 * 4));
        cudaMemset(a.q, 0, (size_t)128 * K);
        k_quant_fp8<<<M, 256, 0, st>>>(X, K, a.q, a.scale);
        wbytes = (double)N * K;
        tc = timeit([&] { gemm_fp8(a, w, D1, C, M, st); }, it, st);
        tg = timeit([&] { gemv_fp8(a, w, D2, C, M, st); }, it, st);
        rel = cmp(D2, D1, (size_t)M * N);
        cudaFree(w.q), cudaFree(w.scale), cudaFree(a.q), cudaFree(a.scale);
      }
      CK(cudaStreamSynchronize(st));
      CK(cudaGetLastError());
      printf("%-22s %2d %9.1f %9.1f %8.1f %8.1f %7.2fx %10.2e\n", s.name, M, tc, tg, wbytes / tc / 1e3, wbytes / tg / 1e3,
             tc / tg, rel);
    }
    cudaFree(W), cudaFree(X), cudaFree(C), cudaFree(D1), cudaFree(D2);
  }
  return 0;
}

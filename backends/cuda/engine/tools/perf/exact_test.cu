// exact_test: the exact preset's 9..128-row path (exact_bmma, in-register bf16 MMA) vs the slice path (bf16 weight
// slices + CUTLASS bf16 GEMM), same operands. Reports rel diff and time for the 27B shapes. usage: exact_test [iters]
#include <cstdio>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <vector>
#include "../../src/common.h"
#include "../../src/gemm.h"
#include "../../src/gemv.h"
#include "../../src/quant.cuh"
extern int g_bmma_max, g_tc_min, g_tc_var, g_gemm2, g_gemm2_min, g_gemm2_max, g_gemm2_split, g_gemm2_var;
// exact_test <iters> c2 <M,M> [var,var] [split,split] : EXACT_GEMM2 (split-K exact_tc) vs the default exact dispatch on the
// 27B verify shapes; per-step totals weighted by the calls of one 27B step (48 GDN, 16 attention, 56 NVFP4 + 8 FP8 MLPs).
static int c2_main(int it, int argc, char** argv);
__global__ void k_q4(const bf16* x, int M, int K, float gin, uint8_t* q, uint8_t* sf) {
  int nkb = K / 16, nkt = (nkb + 3) / 4, idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= M * nkb) return;
  int r = idx / nkb, kb = idx % nkb;
  float v[16];
  for (int i = 0; i < 16; i++) v[i] = __bfloat162float(x[(size_t)r * K + kb * 16 + i]);
  quant_fp4_block(v, gin, q + (size_t)r * K / 2 + kb * 8, sf + sf_off(r, kb, nkt));
}
__global__ void k_q8(const bf16* x, int N, int K, fp8* q, float* s) {  // crude per-row fp8 (scale = 1/64)
  size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  if (i >= (size_t)N * K) return;
  q[i] = fp8(__bfloat162float(x[i]) * 64.f);
  if (i % K == 0) s[i / K] = 1.f / 64.f * (1.f + (i / K) % 7 * 0.125f);
}
static bf16* rnd(size_t n, float sc, unsigned seed) {
  std::vector<bf16> h(n);
  std::mt19937 g(seed);
  std::normal_distribution<float> d(0.f, sc);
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
  return ms * 1e3f / it;
}
int main(int argc, char** argv) {
  int it = argc > 1 ? atoi(argv[1]) : 10;
  if (argc > 2 && !strcmp(argv[2], "c2")) return c2_main(it, argc, argv);
  const bool tc = argc > 2 && argv[2][0] == 't';  // exact_test <iters> tc : large-M tile path
  const bool var = argc > 3 && argv[2][0] == 'v';  // exact_test <iters> var 0,1,2 [M,M] : exact_tc variants vs variant 0
  std::vector<int> vars, Ms = {512, 2048};
  if (var) {
    for (char* p = strtok(argv[3], ","); p; p = strtok(nullptr, ",")) vars.push_back(atoi(p));
    if (argc > 4) { Ms.clear(); for (char* p = strtok(argv[4], ","); p; p = strtok(nullptr, ",")) Ms.push_back(atoi(p)); }
  }
  double tot_base = 0, tot_v[16] = {};
  g_tc_min = 1 << 30;
  gemm_init(256 << 20);
  gemv_init(256 << 20);
  cudaStream_t st;
  cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking);
  struct Sh { const char* name; bool fp4; int N, K; };
  const Sh shapes[] = {{"fp8 gdn qkvz", 0, 16384, 5120}, {"fp8 attn o", 0, 5120, 6144}, {"fp8 mlp down", 0, 5120, 17408},
                       {"fp4 mlp gate", 1, 17408, 5120}, {"fp4 mlp down", 1, 5120, 17408}};
  printf("%-14s %4s %10s %10s %8s %10s\n", "shape", "M", "slice us", "bmma us", "speedup", "rel diff");
  for (auto& s : shapes) {
    const int N = s.N, K = s.K;
    bf16* W = rnd((size_t)N * K, 0.02f, 1);
    const int MX = 4096;
    bf16* X = rnd((size_t)MX * K, 1.f, 2);
    bf16* C = rnd((size_t)MX * N, 1.f, 3);
    bf16 *D1, *D2;
    CK(cudaMalloc(&D1, (size_t)MX * N * 2));
    CK(cudaMalloc(&D2, (size_t)MX * N * 2));
    Fp4W w4; Fp8W w8;
    if (s.fp4) {
      w4.N = N, w4.K = K, w4.alpha_w = 1.f / 3.f, w4.gin = 3.f;
      CK(cudaMalloc(&w4.q, (size_t)N * K / 2)); CK(cudaMalloc(&w4.sf, sf_bytes(N, K)));
      cudaMemset(w4.sf, 0, sf_bytes(N, K));
      k_q4<<<(N * (K / 16) + 255) / 256, 256>>>(W, N, K, w4.gin, w4.q, w4.sf);
      CK(cudaDeviceSynchronize());
      gemv_prepare_fp4(w4);
    } else {
      w8.N = N, w8.K = K;
      CK(cudaMalloc(&w8.q, (size_t)N * K)); CK(cudaMalloc(&w8.scale, N * 4));
      k_q8<<<((size_t)N * K + 255) / 256, 256>>>(W, N, K, w8.q, w8.scale);
      CK(cudaDeviceSynchronize());
    }
    auto run = [&](bf16* D, int M) { if (s.fp4) exact_fp4(X, w4, D, C, M, st); else exact_fp8(X, w8, D, C, M, st); };
    if (var) {
      bf16* D3;
      CK(cudaMalloc(&D3, (size_t)MX * N * 2));
      for (int M : Ms) {
        g_tc_min = 1 << 30, g_bmma_max = 0;
        run(D1, M);  // slice path reference
        g_tc_min = 0, g_tc_var = 0;
        float t0 = timeit([&] { run(D2, M); }, it, st);
        tot_base += t0;
        printf("%-14s %4d v0 %8.1f us %5.1f TF (rel vs slice %.2e)", s.name, M, t0, 2.0 * M * N * K / t0 * 1e-6, cmp(D2, D1, (size_t)M * N));
        for (size_t v = 0; v < vars.size(); v++) {
          g_tc_var = vars[v];
          float tv = timeit([&] { run(D3, M); }, it, st);
          CK(cudaStreamSynchronize(st));
          CK(cudaGetLastError());
          tot_v[v] += tv;
          printf(" | v%d %8.1f us %5.1f TF %.3fx d0 %.1e", vars[v], tv, 2.0 * M * N * K / tv * 1e-6, t0 / tv, cmp(D3, D2, (size_t)M * N));
        }
        printf("\n");
        g_tc_var = 0, g_tc_min = 1 << 30;
      }
      cudaFree(D3);
    } else if (tc) {  // large M: slice path vs exact_tc (and bmma up to 384 rows); TFLOPS of the tile path
      float* F;
      CK(cudaMalloc(&F, (size_t)MX * N * 4));
      for (int M : {64, 128, 192, 256, 384, 512, 1024, 2048, 4096}) {
        g_tc_min = 1 << 30, g_bmma_max = 0;
        float ts = timeit([&] { run(D1, M); }, it, st);
        float tg = timeit([&] { gemm_bf16_f32(X, W, F, M, N, K, st); }, it, st);  // bf16 GEMM alone (ceiling of the slice path)
        float tb = 0;
        if (M <= 384) { g_bmma_max = 384; tb = timeit([&] { run(D2, M); }, it, st); g_bmma_max = 0; }
        g_tc_min = 0;
        float tt = timeit([&] { run(D2, M); }, it, st);
        CK(cudaStreamSynchronize(st));
        CK(cudaGetLastError());
        printf("%-14s %4d slice %9.1f  bf16gemm %9.1f  bmma %9.1f  tc %9.1f us (%.1f TFLOPS)  tc/slice %.2fx  rel %.2e\n",
               s.name, M, ts, tg, tb, tt, 2.0 * M * N * K / tt * 1e-6, ts / tt, cmp(D2, D1, (size_t)M * N));
      }
      cudaFree(F);
      g_tc_min = 1 << 30;
    } else
    for (int M : {9, 16, 24, 64, 100, 128}) {
      auto run1 = [&](bf16* D) { run(D, M); };
      g_bmma_max = 0;
      float ts = timeit([&] { run1(D1); }, it, st);
      g_bmma_max = 128;
      float tb = timeit([&] { run1(D2); }, it, st);
      CK(cudaStreamSynchronize(st));
      CK(cudaGetLastError());
      printf("%-14s %4d %10.1f %10.1f %7.2fx %10.2e\n", s.name, M, ts, tb, ts / tb, cmp(D2, D1, (size_t)M * N));
    }
    cudaFree(W), cudaFree(X), cudaFree(C), cudaFree(D1), cudaFree(D2);
  }
  if (var) {
    printf("TOTAL v0 %.1f us", tot_base);
    for (size_t v = 0; v < vars.size(); v++) printf(" | v%d %.1f us (%.3fx)", vars[v], tot_v[v], tot_base / tot_v[v]);
    printf("\n");
  }
  return 0;
}

static std::vector<int> ints(const char* a) {
  std::vector<int> v;
  std::string s(a);
  for (char* p = strtok(&s[0], ","); p; p = strtok(nullptr, ",")) v.push_back(atoi(p));
  return v;
}
// time of f() with L2 flushed before each call (a 96 MB memset between calls, its own time subtracted), as in a model step
// where the other layers' weights have evicted this one. C2_FLUSH=0: back-to-back calls (weights partly L2-resident).
static float timeit_cold(std::function<void()> f, int it, cudaStream_t st) {
  static void* fl = nullptr;
  const size_t fb = 96 << 20;
  if (!fl) CK(cudaMalloc(&fl, fb));
  static const bool on = !getenv("C2_FLUSH") || atoi(getenv("C2_FLUSH"));
  if (!on) return timeit(f, it, st);
  auto flush = [&] { cudaMemsetAsync(fl, 0, fb, st); };
  const float tf = timeit(flush, it, st);
  return timeit([&] { flush(); f(); }, it, st) - tf;
}
static int c2_main(int it, int argc, char** argv) {
  std::vector<int> Ms = argc > 3 ? ints(argv[3]) : std::vector<int>{64, 128, 256};
  std::vector<int> vars = argc > 4 ? ints(argv[4]) : std::vector<int>{0};
  std::vector<int> splits = argc > 5 ? ints(argv[5]) : std::vector<int>{0};
  gemm_init(256 << 20);
  gemv_init(64 << 20);  // the model's workspace
  { int l2 = 0, pl = 0; cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, 0); cudaDeviceGetAttribute(&pl, cudaDevAttrMaxPersistingL2CacheSize, 0);
    printf("L2 %d KB (persisting max %d KB)\n", l2 >> 10, pl >> 10); }
  cudaStream_t st;
  cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking);
  struct Sh { const char* name; bool fp4; int N, K, calls; };
  const Sh shapes[] = {{"fp8 gdn qkvz", 0, 16384, 5120, 48}, {"fp8 gdn out", 0, 5120, 6144, 48},
                       {"fp8 attn qkv", 0, 14336, 5120, 16}, {"fp8 attn o", 0, 5120, 6144, 16},
                       {"fp4 mlp gate", 1, 17408, 5120, 112}, {"fp4 mlp down", 1, 5120, 17408, 56},
                       {"fp8 mlp gateup", 0, 34816, 5120, 8}, {"fp8 mlp down", 0, 5120, 17408, 8},
                       {"fp8 lm_head", 0, 248320, 5120, 1}};
  const int NV = (int)(vars.size() * splits.size());
  std::vector<double> tot_old(Ms.size()), tot_new(Ms.size() * NV), fl(Ms.size());
  for (auto& s : shapes) {
    const int N = s.N, K = s.K;
    bf16* W = rnd((size_t)N * K, 0.02f, 1);
    const int MX = 512;
    bf16* X = rnd((size_t)MX * K, 1.f, 2);
    bf16* C = rnd((size_t)MX * N, 1.f, 3);
    bf16 *D1, *D2;
    CK(cudaMalloc(&D1, (size_t)MX * N * 2));
    CK(cudaMalloc(&D2, (size_t)MX * N * 2));
    Fp4W w4; Fp8W w8;
    if (s.fp4) {
      w4.N = N, w4.K = K, w4.alpha_w = 1.f / 3.f, w4.gin = 3.f;
      CK(cudaMalloc(&w4.q, (size_t)N * K / 2)); CK(cudaMalloc(&w4.sf, sf_bytes(N, K)));
      cudaMemset(w4.sf, 0, sf_bytes(N, K));
      k_q4<<<(N * (K / 16) + 255) / 256, 256>>>(W, N, K, w4.gin, w4.q, w4.sf);
      CK(cudaDeviceSynchronize());
      gemv_prepare_fp4(w4);
    } else {
      w8.N = N, w8.K = K;
      CK(cudaMalloc(&w8.q, (size_t)N * K)); CK(cudaMalloc(&w8.scale, N * 4));
      k_q8<<<((size_t)N * K + 255) / 256, 256>>>(W, N, K, w8.q, w8.scale);
      CK(cudaDeviceSynchronize());
    }
    cudaFree(W);
    const bool resid = s.N == 5120;  // o / out / down add the residual (C)
    auto run = [&](bf16* D, int M) {
      if (s.fp4) exact_fp4(X, w4, D, resid ? C : nullptr, M, st);
      else exact_fp8(X, w8, D, resid ? C : nullptr, M, st);
    };
    for (size_t mi = 0; mi < Ms.size(); mi++) {
      const int M = Ms[mi];
      g_gemm2 = 0;
      float t0 = timeit_cold([&] { run(D1, M); }, it, st);
      CK(cudaStreamSynchronize(st));
      tot_old[mi] += t0 * s.calls, fl[mi] += 2.0 * M * N * K * s.calls;
      printf("%-15s M %4d old %8.1f us %5.1f TF |", s.name, M, t0, 2.0 * M * N * K / t0 * 1e-6);
      int vi = 0;
      for (int v : vars)
        for (int sp : splits) {
          g_gemm2 = 1, g_gemm2_min = 1, g_gemm2_max = 1 << 30, g_gemm2_var = v, g_gemm2_split = sp;
          float t = timeit_cold([&] { run(D2, M); }, it, st);
          CK(cudaStreamSynchronize(st));
          CK(cudaGetLastError());
          tot_new[mi * NV + vi++] += t * s.calls;
          printf(" v%d s%d %7.1f %5.1f TF %.2fx %.0e |", v, sp, t, 2.0 * M * N * K / t * 1e-6, t0 / t, cmp(D2, D1, (size_t)M * N));
        }
      printf("\n");
      fflush(stdout);
      g_gemm2 = 0;
    }
    if (s.fp4) cudaFree(w4.q), cudaFree(w4.sf), cudaFree(w4.sfr);
    else cudaFree(w8.q), cudaFree(w8.scale);
    cudaFree(X), cudaFree(C), cudaFree(D1), cudaFree(D2);
  }
  for (size_t mi = 0; mi < Ms.size(); mi++) {
    printf("STEP M %4d old %7.2f ms (%5.1f TF)", Ms[mi], tot_old[mi] / 1e3, fl[mi] / tot_old[mi] * 1e-6);
    int vi = 0;
    for (int v : vars)
      for (int sp : splits) {
        const double t = tot_new[mi * NV + vi++];
        printf(" | v%d s%d %7.2f ms (%5.1f TF) %.2fx", v, sp, t / 1e3, fl[mi] / t * 1e-6, tot_old[mi] / t);
      }
    printf("\n");
  }
  return 0;
}

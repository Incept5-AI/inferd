// GEMM correctness + speed: CUTLASS NVFP4 / FP8 wrappers vs a naive dequant reference.
// usage: gemm_test [M N K ...]
#include <random>

#include "../src/common.h"
#include "../src/gemm.h"
#include "../src/quant.cuh"

__global__ void k_quant_fp4(const bf16* x, int M, int K, float gin, uint8_t* q, uint8_t* sf) {
  int nkb = K / 16, nkt = (nkb + 3) / 4;
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= M * nkb) return;
  int r = idx / nkb, kb = idx % nkb;
  float v[16];
  for (int i = 0; i < 16; i++) v[i] = __bfloat162float(x[(size_t)r * K + kb * 16 + i]);
  quant_fp4_block(v, gin, q + (size_t)r * K / 2 + kb * 8, sf + sf_off(r, kb, nkt));
}
__global__ void k_quant_fp8(const bf16* x, int M, int K, fp8* q, float* s) {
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
__device__ float fp4v(uint8_t b, int hi) {
  const float L[16] = {0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6};
  return L[hi ? (b >> 4) : (b & 15)];
}
// reference: dequantize both operands from their quantized forms (so we test the GEMM, not the quantizer)
__global__ void k_ref_fp4(const uint8_t* aq, const uint8_t* asf, const uint8_t* wq, const uint8_t* wsf, int M, int N, int K,
                          float alpha, float* out) {
  int n = blockIdx.x * blockDim.x + threadIdx.x, m = blockIdx.y;
  if (n >= N) return;
  int nkt = (K / 16 + 3) / 4;
  float acc = 0;
  for (int kb = 0; kb < K / 16; kb++) {
    float sa = float(*(const __nv_fp8_e4m3*)(asf + sf_off(m, kb, nkt)));
    float sw = float(*(const __nv_fp8_e4m3*)(wsf + sf_off(n, kb, nkt)));
    float p = 0;
    for (int i = 0; i < 16; i++) {
      int k = kb * 16 + i;
      p += fp4v(aq[(size_t)m * K / 2 + k / 2], k & 1) * fp4v(wq[(size_t)n * K / 2 + k / 2], k & 1);
    }
    acc += p * sa * sw;
  }
  out[(size_t)m * N + n] = acc * alpha;
}
__global__ void k_ref_fp8(const fp8* a, const float* sa, const fp8* w, const float* sw, int M, int N, int K, float* out) {
  int n = blockIdx.x * blockDim.x + threadIdx.x, m = blockIdx.y;
  if (n >= N) return;
  float acc = 0;
  for (int k = 0; k < K; k++) acc += float(a[(size_t)m * K + k]) * float(w[(size_t)n * K + k]);
  out[(size_t)m * N + n] = acc * sa[m] * sw[n];
}

static void compare(const char* tag, const bf16* d_out, const float* d_ref, const bf16* d_res, int M, int N) {
  std::vector<bf16> o((size_t)M * N), res;
  std::vector<float> r((size_t)M * N);
  CK(cudaMemcpy(o.data(), d_out, o.size() * 2, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(r.data(), d_ref, r.size() * 4, cudaMemcpyDeviceToHost));
  if (d_res) {
    res.resize(o.size());
    CK(cudaMemcpy(res.data(), d_res, res.size() * 2, cudaMemcpyDeviceToHost));
  }
  double num = 0, den = 0, maxe = 0;
  for (size_t i = 0; i < o.size(); i++) {
    double ref = r[i] + (d_res ? (double)__bfloat162float(res[i]) : 0.0);
    double e = __bfloat162float(o[i]) - ref;
    num += e * e;
    den += ref * ref;
    maxe = std::max(maxe, fabs(e));
  }
  printf("  %-14s rel_rms=%.2e max_abs=%.3e %s\n", tag, sqrt(num / std::max(den, 1e-30)), maxe,
         sqrt(num / std::max(den, 1e-30)) < 1e-2 ? "OK" : "FAIL");
}

int main(int argc, char** argv) {
  gemm_init(64 << 20);
  // SF layout check against cute
  {
    int bad = 0;
    for (int t = 0; t < 2000; t++) {
      int M = 1 + rand() % 600, K = 64 * (1 + rand() % 100), r = rand() % M, kb = rand() % (K / 16);
      if (sf_offset_host(r, kb, K) != sf_offset_cute(r, kb, M, 256, K, true)) bad++;
      if (sf_offset_host(r, kb, K) != sf_offset_cute(r, kb, 1, M, K, false))
        bad++;
    }
    printf("SF layout formula vs cute: %s (%d mismatches)\n", bad ? "FAIL" : "OK", bad);
  }
  std::vector<int> shapes = {8, 17408, 5120, 64, 5120, 17408, 256, 10240, 5120, 33, 6144, 5120};
  if (argc > 3) {
    shapes.clear();
    for (int i = 1; i + 2 < argc; i += 3) shapes.insert(shapes.end(), {atoi(argv[i]), atoi(argv[i + 1]), atoi(argv[i + 2])});
  }
  std::mt19937 rng(1);
  cudaStream_t st;
  CK(cudaStreamCreate(&st));
  cudaEvent_t e0, e1;
  cudaEventCreate(&e0);
  cudaEventCreate(&e1);
  for (size_t si = 0; si < shapes.size(); si += 3) {
    int M = shapes[si], N = shapes[si + 1], K = shapes[si + 2];
    int Mp = (M + 127) / 128 * 128;
    printf("M=%d N=%d K=%d\n", M, N, K);
    std::vector<bf16> hx((size_t)M * K), hres((size_t)M * N);
    std::normal_distribution<float> nd(0, 1);
    for (auto& v : hx) v = __float2bfloat16(nd(rng));
    for (auto& v : hres) v = __float2bfloat16(nd(rng));
    bf16* x = dalloc<bf16>(hx.size());
    bf16* res = dalloc<bf16>(hres.size());
    bf16* out = dalloc<bf16>((size_t)M * N);
    float* ref = dalloc<float>((size_t)M * N);
    CK(cudaMemcpy(x, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
    // ---- fp4
    {
      std::vector<uint8_t> wq((size_t)N * K / 2), wsf(sf_bytes(N, K));
      for (auto& b : wq) b = rng() & 0xff;
      for (int n = 0; n < N; n++)
        for (int kb = 0; kb < K / 16; kb++) wsf[sf_offset_host(n, kb, K)] = __nv_fp8_e4m3(0.25f + (rng() % 100) / 100.f).__x;
      Fp4W w;
      w.N = N; w.K = K; w.alpha_w = 1.f / 3.f; w.gin = 7.f;
      w.q = dalloc<uint8_t>(wq.size());
      w.sf = dalloc<uint8_t>(wsf.size());
      CK(cudaMemcpy(w.q, wq.data(), wq.size(), cudaMemcpyHostToDevice));
      CK(cudaMemcpy(w.sf, wsf.data(), wsf.size(), cudaMemcpyHostToDevice));
      Fp4Act a;
      a.gin = w.gin;
      a.q = dalloc<uint8_t>((size_t)Mp * K / 2);
      a.sf = dalloc<uint8_t>(sf_bytes(Mp, K));
      CK(cudaMemset(a.sf, 0, sf_bytes(Mp, K)));
      k_quant_fp4<<<cdiv(M * K / 16, 256), 256>>>(x, M, K, a.gin, a.q, a.sf);
      k_ref_fp4<<<dim3(cdiv(N, 128), M), 128>>>(a.q, a.sf, w.q, w.sf, M, N, K, w.alpha_w / a.gin, ref);
      gemm_fp4(a, w, out, nullptr, M, st);
      CK(cudaStreamSynchronize(st));
      compare("fp4", out, ref, nullptr, M, N);
      CK(cudaMemcpy(out, res, (size_t)M * N * 2, cudaMemcpyDeviceToDevice));
      gemm_fp4(a, w, out, out, M, st);  // in-place residual
      CK(cudaStreamSynchronize(st));
      compare("fp4+res(alias)", out, ref, res, M, N);
      for (int it = 0; it < 3; it++) gemm_fp4(a, w, out, nullptr, M, st);
      cudaEventRecord(e0, st);
      for (int it = 0; it < 20; it++) gemm_fp4(a, w, out, nullptr, M, st);
      cudaEventRecord(e1, st);
      cudaEventSynchronize(e1);
      float ms;
      cudaEventElapsedTime(&ms, e0, e1);
      ms /= 20;
      double bytes = (double)N * K / 2 + sf_bytes(N, K);
      printf("  fp4 %.3f ms  %.0f GB/s weights  %.1f TFLOPS\n", ms, bytes / ms / 1e6, 2.0 * M * N * K / ms / 1e9);
    }
    // ---- fp8
    {
      std::vector<fp8> wq((size_t)N * K);
      std::vector<float> ws(N);
      for (auto& b : wq) b = fp8(nd(rng));
      for (auto& s : ws) s = 0.01f + (rng() % 100) / 1000.f;
      Fp8W w;
      w.N = N; w.K = K;
      w.q = dalloc<fp8>(wq.size());
      w.scale = dalloc<float>(N);
      CK(cudaMemcpy(w.q, wq.data(), wq.size(), cudaMemcpyHostToDevice));
      CK(cudaMemcpy(w.scale, ws.data(), N * 4, cudaMemcpyHostToDevice));
      Fp8Act a;
      a.q = dalloc<fp8>((size_t)M * K);
      a.scale = dalloc<float>(M);
      k_quant_fp8<<<M, 256>>>(x, M, K, a.q, a.scale);
      k_ref_fp8<<<dim3(cdiv(N, 128), M), 128>>>(a.q, a.scale, w.q, w.scale, M, N, K, ref);
      gemm_fp8(a, w, out, nullptr, M, st);
      CK(cudaStreamSynchronize(st));
      compare("fp8", out, ref, nullptr, M, N);
      CK(cudaMemcpy(out, res, (size_t)M * N * 2, cudaMemcpyDeviceToDevice));
      gemm_fp8(a, w, out, out, M, st);
      CK(cudaStreamSynchronize(st));
      compare("fp8+res(alias)", out, ref, res, M, N);
      for (int it = 0; it < 3; it++) gemm_fp8(a, w, out, nullptr, M, st);
      cudaEventRecord(e0, st);
      for (int it = 0; it < 20; it++) gemm_fp8(a, w, out, nullptr, M, st);
      cudaEventRecord(e1, st);
      cudaEventSynchronize(e1);
      float ms;
      cudaEventElapsedTime(&ms, e0, e1);
      ms /= 20;
      printf("  fp8 %.3f ms  %.0f GB/s weights  %.1f TFLOPS\n", ms, (double)N * K / ms / 1e6, 2.0 * M * N * K / ms / 1e9);
    }
  }
  return 0;
}

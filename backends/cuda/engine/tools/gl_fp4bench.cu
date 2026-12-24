// gl_fp4bench (lane pf082s): Glimmer prefill NVFP4 GEMM sweep. For each shape: gemm_fp4 (the reference config), then
// gl_gemm_fp4_cfg for each tile config (bits compared to gemm_fp4) and the per-row-scale GEMM (rs = 1/gin for every row,
// so it must agree with gemm_fp4 to bf16 rounding). usage: gl_fp4bench [cfg list, default 0,1,2] [M N K ...]
#include <random>
#include <sstream>

#include "../src/common.h"
#include "../src/gemm.h"
#include "../src/gl_fp4x.h"
#include "../src/quant.cuh"

__global__ void k_q(const bf16* x, int M, int K, float gin, uint8_t* q, uint8_t* sf) {
  const int nkb = K / 16, idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= M * nkb) return;
  const int r = idx / nkb, kb = idx % nkb;
  float v[16];
  for (int i = 0; i < 16; i++) v[i] = __bfloat162float(x[(size_t)r * K + kb * 16 + i]);
  quant_fp4_block(v, gin, q + (size_t)r * K / 2 + kb * 8, sf + sf_off(r, kb, cdiv(K, 64)));
}
static void cmp(const char* tag, const bf16* a, const bf16* b, size_t n) {
  std::vector<uint16_t> ha(n), hb(n);
  CK(cudaMemcpy(ha.data(), a, n * 2, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(hb.data(), b, n * 2, cudaMemcpyDeviceToHost));
  size_t diff = 0;
  double md = 0, mx = 0;
  for (size_t i = 0; i < n; i++) {
    if (ha[i] != hb[i]) diff++;
    uint32_t ua = (uint32_t)ha[i] << 16, ub = (uint32_t)hb[i] << 16;
    float fa, fb;
    memcpy(&fa, &ua, 4); memcpy(&fb, &ub, 4);
    md = std::max(md, (double)fabsf(fa - fb)); mx = std::max(mx, (double)fabsf(fb));
  }
  printf("    %s: %zu / %zu differ, max |d| %.3g (max |ref| %.3g)\n", tag, diff, n, md, mx);
}
int main(int argc, char** argv) {
  std::vector<int> cfgs = {0, 1, 2};
  int ai = 1;
  if (argc > 1 && strchr(argv[1], ',')) {
    cfgs.clear();
    std::stringstream ss(argv[1]);
    std::string t;
    while (std::getline(ss, t, ',')) cfgs.push_back(atoi(t.c_str()));
    ai = 2;
  }
  // Glimmer: qkvg, o, gate|up, down at 2048 and 4096 rows
  std::vector<int> shapes = {2048, 8704, 6656, 2048, 6656, 4096, 2048, 39936, 6656, 2048, 6656, 19968, 4096, 39936, 6656};
  if (argc - ai >= 3) {
    shapes.clear();
    for (int i = ai; i + 2 < argc; i += 3) shapes.insert(shapes.end(), {atoi(argv[i]), atoi(argv[i + 1]), atoi(argv[i + 2])});
  }
  gemm_init(64u << 20);
  printf("cfg 0 stages: scalar %d, row-scale %d\n", gl_fp4x_stages(0, false), gl_fp4x_stages(0, true));
  std::mt19937 rng(1);
  cudaStream_t st;
  CK(cudaStreamCreate(&st));
  cudaEvent_t e0, e1;
  cudaEventCreate(&e0); cudaEventCreate(&e1);
  for (size_t si = 0; si < shapes.size(); si += 3) {
    const int M = shapes[si], N = shapes[si + 1], K = shapes[si + 2], Mp = (M + 127) / 128 * 128;
    printf("M=%d N=%d K=%d\n", M, N, K);
    std::vector<bf16> hx((size_t)M * K);
    std::normal_distribution<float> nd(0, 1);
    for (auto& v : hx) v = __float2bfloat16(nd(rng));
    bf16* x = dalloc<bf16>(hx.size());
    CK(cudaMemcpy(x, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
    bf16* ref = dalloc<bf16>((size_t)M * N);
    bf16* out = dalloc<bf16>((size_t)M * N);
    std::vector<uint8_t> wq((size_t)N * K / 2), wsf(sf_bytes(N, K));
    for (auto& b : wq) b = rng() & 0xff;
    for (int n = 0; n < N; n++)
      for (int kb = 0; kb < K / 16; kb++) wsf[sf_offset_host(n, kb, K)] = __nv_fp8_e4m3(0.25f + (rng() % 100) / 100.f).__x;
    Fp4W w;
    w.N = N; w.K = K; w.alpha_w = 1.f / 3.f;
    w.q = dalloc<uint8_t>(wq.size()); w.sf = dalloc<uint8_t>(wsf.size());
    CK(cudaMemcpy(w.q, wq.data(), wq.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(w.sf, wsf.data(), wsf.size(), cudaMemcpyHostToDevice));
    Fp4Act a;
    a.gin = 7.f;
    a.q = dalloc<uint8_t>((size_t)Mp * K / 2);
    a.sf = dalloc<uint8_t>(sf_bytes(Mp, K));
    CK(cudaMemset(a.sf, 0, sf_bytes(Mp, K)));
    k_q<<<cdiv(M * K / 16, 256), 256>>>(x, M, K, a.gin, a.q, a.sf);
    std::vector<float> hrs(M, 1.f / a.gin);
    float* rs = dalloc<float>(M);
    CK(cudaMemcpy(rs, hrs.data(), M * 4, cudaMemcpyHostToDevice));
    auto timeit = [&](auto fn) {
      for (int i = 0; i < 3; i++) fn();
      cudaEventRecord(e0, st);
      for (int i = 0; i < 20; i++) fn();
      cudaEventRecord(e1, st);
      cudaEventSynchronize(e1);
      float ms;
      cudaEventElapsedTime(&ms, e0, e1);
      return ms / 20;
    };
    const double fl = 2.0 * M * N * K;
    float ms = timeit([&] { gemm_fp4(a, w, ref, nullptr, M, st); });
    printf("  gemm_fp4            %.3f ms  %.1f TFLOPS\n", ms, fl / ms / 1e9);
    for (int c : cfgs) {
      ms = timeit([&] { gl_gemm_fp4_cfg(a, w, out, M, st, c); });
      printf("  cfg %d scalar        %.3f ms  %.1f TFLOPS\n", c, ms, fl / ms / 1e9);
      cmp("vs gemm_fp4", out, ref, (size_t)M * N);
      ms = timeit([&] { gl_gemm_fp4_rows(a.q, a.sf, rs, w, out, M, st, c); });
      printf("  cfg %d row-scale     %.3f ms  %.1f TFLOPS\n", c, ms, fl / ms / 1e9);
      cmp("vs gemm_fp4", out, ref, (size_t)M * N);
    }
    CK(cudaFree(x)); CK(cudaFree(ref)); CK(cudaFree(out)); CK(cudaFree(w.q)); CK(cudaFree(w.sf));
    CK(cudaFree(a.q)); CK(cudaFree(a.sf)); CK(cudaFree(rs));
  }
  return 0;
}

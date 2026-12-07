// Flash-Next GEMMs: MXFP8 x MXFP8 and grouped NVFP4 (MoE) vs naive references.
#include <random>

#include "../src/common.h"
#include "../src/gemm.h"
#include "../src/quant.cuh"
#include "../src/skinny.h"

__global__ void k_quant_mx8(const bf16* x, int M, int K, fp8* q, uint8_t* sf) {
  int nkb = K / 32, idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= M * nkb) return;
  int r = idx / nkb, kb = idx % nkb;
  float amax = 0;
  for (int i = 0; i < 32; i++) amax = fmaxf(amax, fabsf(__bfloat162float(x[(size_t)r * K + kb * 32 + i])));
  uint8_t b = mx_exp_byte(amax);
  float inv = mx_inv_scale(b);
  for (int i = 0; i < 32; i++) q[(size_t)r * K + kb * 32 + i] = fp8(__bfloat162float(x[(size_t)r * K + kb * 32 + i]) * inv);
  sf[sf32_off(r, kb, cdiv(K, 128))] = b;
}
__global__ void k_ref_mx8(const fp8* a, const uint8_t* asf, const fp8* w, const uint8_t* wsf, int M, int N, int K, float* out) {
  int n = blockIdx.x * blockDim.x + threadIdx.x, m = blockIdx.y;
  if (n >= N) return;
  int nkt = cdiv(K, 128);
  float acc = 0;
  for (int kb = 0; kb < K / 32; kb++) {
    float p = 0;
    for (int i = 0; i < 32; i++) p += float(a[(size_t)m * K + kb * 32 + i]) * float(w[(size_t)n * K + kb * 32 + i]);
    float sa = 1.f / mx_inv_scale(asf[sf32_off(m, kb, nkt)]), sw = 1.f / mx_inv_scale(wsf[sf32_off(n, kb, nkt)]);
    acc += p * sa * sw;
  }
  out[(size_t)m * N + n] = acc;
}
__device__ float fp4v(uint8_t b, int hi) {
  const float L[16] = {0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6};
  return L[hi ? (b >> 4) : (b & 15)];
}
__global__ void k_quant_fp4_rows(const bf16* x, int M, int K, float gin, uint8_t* q, uint8_t* sf_base, const long long* sfoff,
                                 const int* row_grp, const int* row_local) {
  int nkb = K / 16, nkt = (nkb + 3) / 4, idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= M * nkb) return;
  int r = idx / nkb, kb = idx % nkb;
  float v[16];
  for (int i = 0; i < 16; i++) v[i] = __bfloat162float(x[(size_t)r * K + kb * 16 + i]);
  quant_fp4_block(v, gin, q + (size_t)r * K / 2 + kb * 8, sf_base + sfoff[row_grp[r]] + sf_off(row_local[r], kb, nkt));
}
__global__ void k_ref_grp(const uint8_t* aq, const uint8_t* sfa, const long long* sfoff, const int* row_grp, const int* row_local,
                          const uint8_t* W, const uint8_t* SFW, size_t ws, size_t sfws, const float* alpha, int M, int N, int K,
                          float* out) {
  int n = blockIdx.x * blockDim.x + threadIdx.x, m = blockIdx.y;
  if (n >= N) return;
  int e = row_grp[m], nkt = (K / 16 + 3) / 4;
  const uint8_t* wq = W + e * ws;
  const uint8_t* wsf = SFW + e * sfws;
  float acc = 0;
  for (int kb = 0; kb < K / 16; kb++) {
    float sa = float(*(const __nv_fp8_e4m3*)(sfa + sfoff[e] + sf_off(row_local[m], kb, nkt)));
    float sw = float(*(const __nv_fp8_e4m3*)(wsf + sf_off(n, kb, nkt)));
    float p = 0;
    for (int i = 0; i < 16; i++) {
      int k = kb * 16 + i;
      p += fp4v(aq[(size_t)m * K / 2 + k / 2], k & 1) * fp4v(wq[(size_t)n * K / 2 + k / 2], k & 1);
    }
    acc += p * sa * sw;
  }
  out[(size_t)m * N + n] = acc * alpha[e];
}

static void compare(const char* tag, const bf16* d_out, const float* d_ref, int M, int N) {
  std::vector<bf16> o((size_t)M * N);
  std::vector<float> r((size_t)M * N);
  CK(cudaMemcpy(o.data(), d_out, o.size() * 2, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(r.data(), d_ref, r.size() * 4, cudaMemcpyDeviceToHost));
  double num = 0, den = 0, maxe = 0;
  for (size_t i = 0; i < o.size(); i++) {
    double e = __bfloat162float(o[i]) - r[i];
    num += e * e;
    den += (double)r[i] * r[i];
    maxe = std::max(maxe, fabs(e));
  }
  double rr = sqrt(num / std::max(den, 1e-30));
  printf("  %-10s rel_rms=%.2e max_abs=%.3e %s\n", tag, rr, maxe, rr < 1e-2 ? "OK" : "FAIL");
}

int main(int argc, char** argv) {
  gemm_init(256 << 20);
  {
    int bad = 0;
    for (int t = 0; t < 2000; t++) {
      int M = 1 + rand() % 600, K = 128 * (1 + rand() % 50), r = rand() % M, kb = rand() % (K / 32);
      if (sf32_offset_host(r, kb, K) != sf32_offset_cute(r, kb, M, 256, K, true)) bad++;
      if (sf32_offset_host(r, kb, K) != sf32_offset_cute(r, kb, 1, M, K, false)) bad++;
    }
    printf("MX SF layout formula vs cute: %s (%d mismatches)\n", bad ? "FAIL" : "OK", bad);
  }
  std::mt19937 rng(1);
  std::normal_distribution<float> nd(0, 1);
  cudaStream_t st;
  CK(cudaStreamCreate(&st));
  cudaEvent_t e0, e1;
  cudaEventCreate(&e0);
  cudaEventCreate(&e1);
  // ---------------- MXFP8
  int shapes[] = {8, 13952, 2560, 64, 16384, 2560, 256, 2560, 6144, 33, 1280, 2560, 2048, 16384, 2560};
  for (int si = 0; si < (int)(sizeof(shapes) / sizeof(int)); si += 3) {
    int M = shapes[si], N = shapes[si + 1], K = shapes[si + 2], Mp = (M + 127) / 128 * 128;
    printf("mx8 M=%d N=%d K=%d\n", M, N, K);
    std::vector<bf16> hx((size_t)M * K);
    for (auto& v : hx) v = __float2bfloat16(nd(rng) * (1 + (rng() % 8)));
    bf16* x = dalloc<bf16>(hx.size());
    CK(cudaMemcpy(x, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
    std::vector<fp8> wq((size_t)N * K);
    std::vector<uint8_t> wsf(sf32_bytes(N, K), 127);
    for (auto& b : wq) b = fp8(nd(rng) * 50);
    for (int n = 0; n < N; n++)
      for (int kb = 0; kb < K / 32; kb++) wsf[sf32_offset_host(n, kb, K)] = 120 + rng() % 6;
    Mx8W w;
    w.N = N; w.K = K;
    w.q = dalloc<fp8>(wq.size());
    w.sf = dalloc<uint8_t>(wsf.size());
    CK(cudaMemcpy(w.q, wq.data(), wq.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(w.sf, wsf.data(), wsf.size(), cudaMemcpyHostToDevice));
    Mx8Act a;
    a.q = dalloc<fp8>((size_t)Mp * K);
    a.sf = dalloc<uint8_t>(sf32_bytes(Mp, K));
    CK(cudaMemset(a.sf, 0, sf32_bytes(Mp, K)));
    k_quant_mx8<<<cdiv(M * K / 32, 256), 256>>>(x, M, K, a.q, a.sf);
    bf16* out = dalloc<bf16>((size_t)M * N);
    float* ref = dalloc<float>((size_t)M * N);
    k_ref_mx8<<<dim3(cdiv(N, 128), M), 128>>>(a.q, a.sf, w.q, w.sf, M, N, K, ref);
    gemm_mx8(a, w, out, M, st);
    CK(cudaStreamSynchronize(st));
    compare("mx8", out, ref, M, N);
    for (int it = 0; it < 3; it++) gemm_mx8(a, w, out, M, st);
    cudaEventRecord(e0, st);
    for (int it = 0; it < 20; it++) gemm_mx8(a, w, out, M, st);
    cudaEventRecord(e1, st);
    cudaEventSynchronize(e1);
    float ms;
    cudaEventElapsedTime(&ms, e0, e1);
    ms /= 20;
    printf("  mx8 %.3f ms  %.0f GB/s weights  %.1f TFLOPS\n", ms, ((double)N * K + wsf.size()) / ms / 1e6, 2.0 * M * N * K / ms / 1e9);
  }
  // ---------------- grouped NVFP4: E experts, tokens routed top-k
  int cases[][4] = {{512, 8, 10, 1280}, {512, 256, 10, 1280}, {512, 256, 10, 2560}, {512, 2048, 10, 1280}, {512, 1, 10, 1280}};
  for (auto& cs : cases) {
    int E = cs[0], T = cs[1], topk = cs[2], N = cs[3], K = N == 2560 ? 640 : 2560;
    std::vector<int> cnt(E, 0);
    std::vector<int> asg;
    for (int t = 0; t < T; t++) {
      std::vector<int> ch;
      while ((int)ch.size() < topk) {
        int e = (int)(std::min(1.0, fabs(nd(rng)) / 3.0) * (E - 1));  // skewed popularity
        if (std::find(ch.begin(), ch.end(), e) == ch.end()) ch.push_back(e);
      }
      for (int e : ch) asg.push_back(e), cnt[e]++;
    }
    int M = (int)asg.size();
    std::vector<int> offs(E + 1, 0);
    std::vector<long long> sfoff(E + 1, 0);
    int nkt = cdiv(K / 16, 4);
    for (int e = 0; e < E; e++) {
      offs[e + 1] = offs[e] + cnt[e];
      sfoff[e + 1] = sfoff[e] + (long long)cdiv(cnt[e], 128) * nkt * 512;
    }
    std::vector<int> row_grp(M), row_local(M), cur(E, 0);
    std::vector<int> order(M);
    for (int i = 0; i < M; i++) {
      int e = asg[i], r = offs[e] + cur[e]++;
      row_grp[r] = e;
      row_local[r] = r - offs[e];
    }
    printf("grouped E=%d tokens=%d topk=%d N=%d K=%d  rows=%d active=%d\n", E, T, topk, N, K, M,
           (int)std::count_if(cnt.begin(), cnt.end(), [](int c) { return c > 0; }));
    size_t ws = (size_t)N * K / 2, sfws = sf_bytes(N, K);
    std::vector<uint8_t> wq(ws * E), wsf(sfws * E);
    for (auto& b : wq) b = rng() & 0xff;
    for (auto& b : wsf) b = __nv_fp8_e4m3(0.25f + (rng() % 100) / 100.f).__x;
    std::vector<float> alpha(E);
    for (auto& a : alpha) a = 0.01f + (rng() % 100) / 1000.f;
    uint8_t* dW = dalloc<uint8_t>(wq.size());
    uint8_t* dSFW = dalloc<uint8_t>(wsf.size());
    float* dal = dalloc<float>(E);
    CK(cudaMemcpy(dW, wq.data(), wq.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dSFW, wsf.data(), wsf.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dal, alpha.data(), E * 4, cudaMemcpyHostToDevice));
    std::vector<bf16> hx((size_t)M * K);
    for (auto& v : hx) v = __float2bfloat16(nd(rng));
    bf16* x = dalloc<bf16>(hx.size());
    CK(cudaMemcpy(x, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
    int *dcnt = dalloc<int>(E), *doffs = dalloc<int>(E + 1), *drg = dalloc<int>(M), *drl = dalloc<int>(M);
    long long* dsfo = dalloc<long long>(E + 1);
    CK(cudaMemcpy(dcnt, cnt.data(), E * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(doffs, offs.data(), (E + 1) * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dsfo, sfoff.data(), (E + 1) * 8, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(drg, row_grp.data(), M * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(drl, row_local.data(), M * 4, cudaMemcpyHostToDevice));
    uint8_t* aq = dalloc<uint8_t>((size_t)M * K / 2);
    uint8_t* asf = dalloc<uint8_t>(sfoff[E] + 512);
    CK(cudaMemset(asf, 0, sfoff[E] + 512));
    k_quant_fp4_rows<<<cdiv(M * K / 16, 256), 256>>>(x, M, K, 5.f, aq, asf, dsfo, drg, drl);
    bf16* out = dalloc<bf16>((size_t)M * N);
    float* ref = dalloc<float>((size_t)M * N);
    k_ref_grp<<<dim3(cdiv(N, 128), M), 128>>>(aq, asf, dsfo, drg, drl, dW, dSFW, ws, sfws, dal, M, N, K, ref);
    MoeGemmArgs ga;
    ga.E = E; ga.N = N; ga.K = K; ga.cnt = dcnt; ga.offs = doffs; ga.sfoff = dsfo; ga.A = aq; ga.SFA = asf;
    ga.W = dW; ga.SFW = dSFW; ga.w_stride = ws; ga.sfw_stride = sfws; ga.alpha = dal; ga.D = out;
    gemm_fp4_grouped(ga, st);
    CK(cudaStreamSynchronize(st));
    compare("grouped", out, ref, M, N);
    for (int it = 0; it < 3; it++) gemm_fp4_grouped(ga, st);
    cudaEventRecord(e0, st);
    for (int it = 0; it < 20; it++) gemm_fp4_grouped(ga, st);
    cudaEventRecord(e1, st);
    cudaEventSynchronize(e1);
    float ms;
    cudaEventElapsedTime(&ms, e0, e1);
    ms /= 20;
    int act = (int)std::count_if(cnt.begin(), cnt.end(), [](int c) { return c > 0; });
    printf("  grouped %.3f ms  %.0f GB/s (active weights)\n", ms, (double)act * (ws + sfws) / ms / 1e6);
  }
  // ---------------- skinny bf16 vs CUTLASS bf16
  {
    int sh[] = {1, 328, 10240, 8, 328, 10240, 32, 328, 10240, 1, 10240, 320, 32, 10240, 320, 1, 520, 2560, 32, 520, 2560,
                1, 248320, 2560, 32, 248320, 2560, 64, 12800, 2560, 17, 328, 10240};
    for (int si = 0; si < (int)(sizeof(sh) / sizeof(int)); si += 3) {
      int M = sh[si], N = sh[si + 1], K = sh[si + 2];
      std::vector<bf16> hx((size_t)M * K), hw((size_t)N * K);
      for (auto& v : hx) v = __float2bfloat16(nd(rng));
      for (auto& v : hw) v = __float2bfloat16(nd(rng) * 0.05f);
      bf16 *x = dalloc<bf16>(hx.size()), *w = dalloc<bf16>(hw.size()), *o1 = dalloc<bf16>((size_t)M * N),
           *o2 = dalloc<bf16>((size_t)M * N);
      CK(cudaMemcpy(x, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
      CK(cudaMemcpy(w, hw.data(), hw.size() * 2, cudaMemcpyHostToDevice));
      gemm_bf16(x, w, o1, M, N, K, st);
      gemm_bf16_skinny(x, w, o2, M, N, K, st);
      CK(cudaStreamSynchronize(st));
      std::vector<bf16> a((size_t)M * N), b((size_t)M * N);
      CK(cudaMemcpy(a.data(), o1, a.size() * 2, cudaMemcpyDeviceToHost));
      CK(cudaMemcpy(b.data(), o2, b.size() * 2, cudaMemcpyDeviceToHost));
      double num = 0, den = 0;
      for (size_t i = 0; i < a.size(); i++) {
        double d = (double)__bfloat162float(a[i]) - __bfloat162float(b[i]);
        num += d * d;
        den += (double)__bfloat162float(a[i]) * __bfloat162float(a[i]);
      }
      float t1, t2;
      for (int pass = 0; pass < 2; pass++) {
        for (int it = 0; it < 3; it++) pass ? gemm_bf16_skinny(x, w, o2, M, N, K, st) : gemm_bf16(x, w, o1, M, N, K, st);
        cudaEventRecord(e0, st);
        for (int it = 0; it < 20; it++) pass ? gemm_bf16_skinny(x, w, o2, M, N, K, st) : gemm_bf16(x, w, o1, M, N, K, st);
        cudaEventRecord(e1, st);
        cudaEventSynchronize(e1);
        cudaEventElapsedTime(pass ? &t2 : &t1, e0, e1);
      }
      double gb = (double)N * K * 2 / 1e9;
      printf("skinny M=%d N=%d K=%d rel=%.2e  cutlass %.1f us (%.0f GB/s)  skinny %.1f us (%.0f GB/s)\n", M, N, K,
             sqrt(num / std::max(den, 1e-30)), t1 / 20 * 1e3, gb / (t1 / 20 / 1e3), t2 / 20 * 1e3, gb / (t2 / 20 / 1e3));
    }
  }
  return 0;
}

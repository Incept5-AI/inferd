// attn_test: paged attention kernel on a synthetic step (B sequences x T rows at ctx cached tokens, fp8 or bf16 KV),
// timing per call and, with NEW=1, the new kernel against the old one (same plan, same operands): fp8 KV (kv8=1)
// attn_fa8 vs the widening kernel, bf16 KV (kv8=0) attn_fa16 vs attn_fa_kernel<false> (expected bit-identical).
// K16F=1 (with kv8=0): attn_fa16f vs attn_fa_kernel<false> instead (page-aligned plan for both; not bit-identical:
// different summation order, so compare max |diff| against the bf16 output ulp).
// usage: [NEW=1] [K16F=1] attn_test <B> <T> <ctx> [iters] [kv8=1]
#include <chrono>
#include <cstdio>
#include <random>
#include <vector>
#include <cstring>
#include <string>
#include "../../src/attn.h"
#include "../../src/step.h"
#include "../../src/common.h"

extern int g_attn8;   // attn.cu: 0 = old fp8 kernel, 1 = register-converting fp8 kernel
extern int g_attn16;  // attn.cu: 0 = old bf16 kernel, 1 = page-aware bf16 kernel
extern int g_attn16f; // attn.cu: 1 = fa8-shaped bf16 kernel (8 warps, 64-key tiles)

int main(int argc, char** argv) {
  if (argc < 4) return fprintf(stderr, "usage: attn_test B T ctx [iters] [kv8]\n"), 1;
  int B = atoi(argv[1]), T = atoi(argv[2]), ctx = atoi(argv[3]), iters = argc > 4 ? atoi(argv[4]) : 20;
  int kv8 = argc > 5 ? atoi(argv[5]) : 1;
  int n_sm;
  CK(cudaDeviceGetAttribute(&n_sm, cudaDevAttrMultiProcessorCount, 0));
  const int D = ATT_D, maxp = (ctx + T + PAGE) / PAGE + 1;
  const int npages = B * maxp, M = B * T;
  size_t kvn = (size_t)npages * ATT_KVH * PAGE * D, esz = kv8 ? 1 : 2;
  std::mt19937 rng(11);
  // KV: random values in a realistic range (fp8: codes of N(0, 1) * 16, kscale folds the rest)
  std::vector<uint8_t> hk(kvn * esz), hv(kvn * esz);
  std::normal_distribution<float> nd(0.f, 1.f);
  std::vector<float> tab(1 << 16);
  for (auto& x : tab) x = nd(rng);
  uint64_t xs = 88172645463325252ull;
  auto nx = [&]() { xs ^= xs << 13; xs ^= xs >> 7; xs ^= xs << 17; return tab[xs & 0xFFFF]; };
  for (size_t i = 0; i < kvn; i++) {
    float a = nx(), b = nx();
    if (kv8) {
      hk[i] = __nv_fp8_e4m3(a * 16.f).__x;
      hv[i] = __nv_fp8_e4m3(b * 16.f).__x;
    } else {
      ((bf16*)hk.data())[i] = __float2bfloat16(a);
      ((bf16*)hv.data())[i] = __float2bfloat16(b);
    }
  }
  void *kc = dalloc<uint8_t>(kvn * esz), *vc = dalloc<uint8_t>(kvn * esz), *vct = dalloc<uint8_t>(kvn * esz);
  CK(cudaMemcpy(kc, hk.data(), kvn * esz, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(vc, hv.data(), kvn * esz, cudaMemcpyHostToDevice));
  if (kv8) {  // the same V, transposed per (page, kv head) for attn_fa8: [D][PAGE]
    std::vector<uint8_t> ht(kvn);
    for (size_t blk = 0; blk < kvn / (PAGE * D); blk++)
      for (int t = 0; t < PAGE; t++)
        for (int d = 0; d < D; d++) ht[blk * PAGE * D + (size_t)d * PAGE + t] = hv[blk * PAGE * D + (size_t)t * D + d];
    CK(cudaMemcpy(vct, ht.data(), kvn, cudaMemcpyHostToDevice));
  }
  std::vector<bf16> hq((size_t)M * ATT_QH * D), hqkv((size_t)M * ATT_RW);
  const float qsc = getenv("QS") ? atof(getenv("QS")) : 2.f;
  for (auto& x : hq) x = __float2bfloat16(nd(rng) * qsc);
  for (auto& x : hqkv) x = __float2bfloat16(nd(rng));
  bf16* q = dalloc<bf16>(hq.size());
  bf16* qkv = dalloc<bf16>(hqkv.size());
  CK(cudaMemcpy(q, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(qkv, hqkv.data(), hqkv.size() * 2, cudaMemcpyHostToDevice));
  bf16* out0 = dalloc<bf16>((size_t)M * ATT_QH * D);
  bf16* out1 = dalloc<bf16>((size_t)M * ATT_QH * D);
  // pages: a shuffled permutation, so tiles do not read contiguous memory
  std::vector<int> perm(npages);
  for (int i = 0; i < npages; i++) perm[i] = i;
  std::shuffle(perm.begin(), perm.end(), rng);
  StepHost hs;
  std::vector<int> toks(T, 0);
  for (int b = 0; b < B; b++) hs.add(b, ctx, toks.data(), T, 2, T > 1, 0);
  auto up = [](const std::vector<int>& v) {
    int* p = dalloc<int>(v.size());
    CK(cudaMemcpy(p, v.data(), v.size() * 4, cudaMemcpyHostToDevice));
    return p;
  };
  StepDev sd;
  sd.M = M;
  sd.nseq = B;
  sd.row_seq = up(hs.row_seq);
  sd.row_pos = up(hs.row_pos);
  sd.seq_slot = up(hs.seq_slot);
  sd.seq_row0 = up(hs.seq_row0);
  sd.seq_ctx0 = up(hs.seq_ctx0);
  sd.block_table = up(perm);
  sd.max_pages = maxp;
  cudaStream_t st;
  CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
  const int use_new = getenv("NEW") && atoi(getenv("NEW"));
  g_attn8 = kv8 && use_new;  // plan: page-aligned splits (the old kernel runs them too)
  g_attn16 = 0;              // the plan does not depend on it
  const int k16f = !kv8 && getenv("K16F") && atoi(getenv("K16F"));
  g_attn16f = k16f;  // plan: page-aligned splits (the old kernel runs them too)
  Attention at;
  at.init(1 << 16, 1 << 13);
  at.plan(hs, n_sm);
  at.upload(st);
  const float ks = kv8 ? 0.02f : 1.f, vs = kv8 ? 0.03f : 1.f;
  double keys = 0;
  for (int b = 0; b < B; b++) keys += (double)ctx + T;  // keys read per (seq, kv head), approx.
  const double bytes = keys * ATT_KVH * D * 2 * esz;
  const double flops = (double)B * T * ATT_QH * ((double)ctx + T / 2.0) * D * 4;
  auto timeit = [&](int which, bf16* out) {
    if (kv8) g_attn8 = which;
    else if (k16f) g_attn16f = which;
    else g_attn16 = which;
    void* v = kv8 && which ? vct : vc;  // bf16: both kernels read the same key-major V
    at.run(sd, q, qkv, kc, v, out, kv8, ks, vs, st);
    CK(cudaStreamSynchronize(st));
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    cudaEventRecord(e0, st);
    for (int i = 0; i < iters; i++) at.run(sd, q, qkv, kc, v, out, kv8, ks, vs, st);
    cudaEventRecord(e1, st);
    CK(cudaEventSynchronize(e1));
    float ms;
    cudaEventElapsedTime(&ms, e0, e1);
    ms /= iters;
    printf("kernel %d  B=%d T=%d ctx=%d kv8=%d items %d comb %d: %.3f ms  %.0f GB/s  %.1f TFLOPS\n", which, B, T, ctx,
           kv8, at.n_items, at.n_comb, ms, bytes / ms / 1e6, flops / ms / 1e9);
    return ms;
  };
  timeit(0, out0);
  // DUMP=<prefix>: raw bf16 outputs to <prefix>.k0 (and .k1 with NEW=1), to cmp across two builds (development notes S-c3)
  auto dump = [&](const bf16* d, const char* suf) {
    const char* pre = getenv("DUMP");
    if (!pre) return;
    size_t n = (size_t)M * ATT_QH * D;
    std::vector<bf16> h(n);
    CK(cudaMemcpy(h.data(), d, n * 2, cudaMemcpyDeviceToHost));
    std::string fn = std::string(pre) + suf;
    FILE* f = fopen(fn.c_str(), "wb");
    if (f) fwrite(h.data(), 2, n, f), fclose(f);
  };
  dump(out0, ".k0");
  if (use_new) {
    timeit(1, out1);
    dump(out1, ".k1");
    size_t n = (size_t)M * ATT_QH * D;
    std::vector<bf16> a(n), b(n);
    CK(cudaMemcpy(a.data(), out0, n * 2, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(b.data(), out1, n * 2, cudaMemcpyDeviceToHost));
    double md = 0, ma = 0;
    size_t neq = 0, nnan = 0, n2 = 0;  // n2: values more than 2 bf16 ulps (of |old|) apart
    for (size_t i = 0; i < n; i++) {
      float x = __bfloat162float(a[i]), y = __bfloat162float(b[i]);
      if (std::isnan(y) != std::isnan(x)) nnan++;
      md = std::max(md, (double)fabsf(x - y));
      ma = std::max(ma, (double)fabsf(x));
      neq += memcmp(&a[i], &b[i], 2) != 0;
      n2 += fabsf(x - y) > 2.f * ldexpf(1.f, ilogbf(fmaxf(fabsf(x), 1e-30f)) - 7);
    }
    printf("new vs old: max |diff| %.3g (max |out| %.3g), %zu of %zu bf16 values differ, %zu by > 2 ulp, nan mismatches %zu\n",
           md, ma, neq, n, n2, nnan);
  }
  return 0;
}

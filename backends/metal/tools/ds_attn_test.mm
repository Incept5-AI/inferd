// ds_attn_test [metallib]: DeepSeek prefill sparse attention kernels against ds_attn3 (fp32 scores, P and P.V, the
// exact path) on random data at DeepSeek's shape (64 heads x 512, window 128, top-512 pooled rows, sinks): ds_attn_nax
// (fp16 P, oMLX's), ds_attn_nax_plo (P as fp16 hi + lo), ds_attn_nax_hl (P as bf16 hi + lo). Prints the error of each
// against ds_attn3 (max and mean |diff| over |ref| + 1e-2, and bf16 ulps) and the time per call.
#include <cmath>
#include <random>
#include "../src/backend/metal/gpu.h"
static float bf(uint16_t u) { uint32_t x = (uint32_t)u << 16; float f; memcpy(&f, &x, 4); return f; }
static uint16_t tobf(float f) { uint32_t x; memcpy(&x, &f, 4); return (uint16_t)((x + 0x7FFF + ((x >> 16) & 1)) >> 16); }
int main(int argc, char** argv) {
  @autoreleasepool {
    Gpu g(argc > 1 ? argv[1] : "build/core.metallib");
    std::mt19937 rng(5);
    const int H = 64, D = 512, W = 128, K = 512, L = 256, offset = 6000, NP = offset + L, NS = 127 + L;
    for (float qs : {1.f, 4.f, 12.f}) {
      BufRef q = g.alloc((size_t)L * H * D * 2), kv = g.alloc((size_t)NS * D * 2), pool = g.alloc((size_t)NP * D * 2),
             sel = g.alloc((size_t)L * K * 4), sinks = g.alloc(H * 4), ref = g.alloc((size_t)L * H * D * 2), out = g.alloc((size_t)L * H * D * 2);
      for (size_t i = 0; i < (size_t)L * H * D; i++) q.ptr<uint16_t>()[i] = tobf(std::normal_distribution<float>(0, qs)(rng));
      for (size_t i = 0; i < (size_t)NS * D; i++) kv.ptr<uint16_t>()[i] = tobf(std::normal_distribution<float>(0, 1)(rng));
      for (size_t i = 0; i < (size_t)NP * D; i++) pool.ptr<uint16_t>()[i] = tobf(std::normal_distribution<float>(0, 1)(rng));
      for (int h = 0; h < H; h++) sinks.ptr<float>()[h] = std::normal_distribution<float>(0, 1)(rng);
      for (int t = 0; t < L; t++) {  // ascending distinct visible rows
        const int nv = std::min(NP, offset + t + 1);
        std::vector<int> v(nv);
        for (int j = 0; j < nv; j++) v[j] = j;
        std::shuffle(v.begin(), v.end(), rng);
        std::sort(v.begin(), v.begin() + K);
        for (int k = 0; k < K; k++) sel.ptr<int>()[(size_t)t * K + k] = v[k];
      }
      const float scale = 1.f / std::sqrt((float)D);
      auto run = [&](const char* name, BufRef& o) {
        id<MTLCommandBuffer> cb = [g.queue commandBuffer];
        Enc e(g, cb);
        for (int it = 0; it < 5; it++) {
          if (!strcmp(name, "ds_attn3")) {
            struct { int heads, D, W, K, pos0, wbase; float scale; } a{H, D, W, K, offset, offset + L - NS, scale};
            e.k(name).buf(0, q).buf(1, kv).buf(2, pool).buf(3, sinks).buf(4, o).buf(5, sel).args(6, a);
            e.groups(MTLSizeMake(H / 8, L, 1), MTLSizeMake(256, 1, 1));
          } else {
            struct { int offset, W, ratio, NP, NS, L, K, H; float scale; } a{offset, W, 1, NP, NS, L, K, H, scale};
            e.k(name).buf(0, q).buf(1, kv).buf(2, pool).buf(3, sel).buf(4, sinks).buf(5, o).args(6, a);
            e.groups(MTLSizeMake(L, H / 32, 1), MTLSizeMake(256, 1, 1));
          }
        }
        e.end(); [cb commit]; [cb waitUntilCompleted];
        return (cb.GPUEndTime - cb.GPUStartTime) * 1e3 / 5;
      };
      const double t3 = run("ds_attn3", ref);
      printf("q scale %g: ds_attn3 %.2f ms per %d rows\n", qs, t3, L);
      for (const char* k : {"ds_attn_nax", "ds_attn_nax_plo", "ds_attn_nax_hl"}) {
        const double tk = run(k, out);
        double mx = 0, mean = 0, ulp = 0;
        size_t diff = 0, n = (size_t)L * H * D;
        for (size_t i = 0; i < n; i++) {
          const float a = bf(ref.ptr<uint16_t>()[i]), b = bf(out.ptr<uint16_t>()[i]);
          const double d = std::fabs(a - b) / (std::fabs(a) + 1e-2);
          mx = std::max(mx, d); mean += d;
          diff += ref.ptr<uint16_t>()[i] != out.ptr<uint16_t>()[i];
          ulp = std::max(ulp, (double)std::abs((int)ref.ptr<uint16_t>()[i] - (int)out.ptr<uint16_t>()[i]));
        }
        printf("  %-16s %.2f ms: rel err max %.2e mean %.2e; bf16 outputs differing %.2f%%, max %g ulp\n", k, tk, mx, mean / n,
               100.0 * diff / n, ulp);
      }
    }
  }
  return 0;
}

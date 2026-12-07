// ds_fq_test [metallib]: ds_fq8 / ds_fq4 (kernels/model/dsv41_dec.metal) against a host restatement of fakequant.py
// (fp8 round trip with ue8m0 scales; fp4 with ue8m0 / e4m3 scales) on random rows; also the size of the rounding.
#include <cmath>
#include <random>
#include "../src/backend/metal/gpu.h"
static float bf(uint16_t u) { uint32_t x = (uint32_t)u << 16; float f; memcpy(&f, &x, 4); return f; }
static uint16_t tobf(float f) { uint32_t x; memcpy(&x, &f, 4); return (uint16_t)((x + 0x7FFF + ((x >> 16) & 1)) >> 16); }
static float e4m3r(float v) { uint32_t b; float a = std::fabs(v); memcpy(&b, &a, 4); int qe = std::max((int)(b >> 23) - 3, 118);
  uint32_t sb = (uint32_t)qe << 23; float step; memcpy(&step, &sb, 4); return std::nearbyint(v / step) * step; }
static float pow2ceil(float x) { uint32_t b; memcpy(&b, &x, 4); int e = (int)((b >> 23) & 0xFF) - 127 + ((b & 0x7fffff) != 0);
  uint32_t r = (uint32_t)(e + 127) << 23; float f; memcpy(&f, &r, 4); return f; }
static float e2m1(float v) { float m = std::fabs(v); int i = (m > .25f) + (m > 1.25f) + (m > 2.5f) + (m > 5.f) + (m >= .75f) + (m >= 1.75f) + (m >= 3.5f);
  const float l[8] = {0, .5f, 1, 1.5f, 2, 3, 4, 6}; return v > 0 ? l[i] : v < 0 ? -l[i] : 0.f; }
int main(int argc, char** argv) {
  @autoreleasepool {
    Gpu g(argc > 1 ? argv[1] : "build/core.metallib");
    std::mt19937 rng(11);
    const int n = 1 << 16;
    int bad = 0;
    for (int mode = 0; mode < 3; mode++) {  // 0 fp8, 1 fp4 ue8m0 (32), 2 fp4 e4m3 (16)
      BufRef x = g.alloc(n * 2), y = g.alloc(n * 2);
      std::vector<float> xs(n);
      for (int i = 0; i < n; i++) { xs[i] = bf(tobf(std::normal_distribution<float>(0, 1)(rng) * std::exp(std::normal_distribution<float>(0, 2)(rng)))); x.ptr<uint16_t>()[i] = tobf(xs[i]); }
      id<MTLCommandBuffer> cb = [g.queue commandBuffer];
      Enc e(g, cb);
      struct { int n, mode; } a{n, mode == 2 ? 1 : 0};
      e.k(mode == 0 ? "ds_fq8" : "ds_fq4").buf(0, x).buf(1, y).args(2, a);
      e.threads(MTLSizeMake(n, 1, 1), MTLSizeMake(256, 1, 1));
      e.end(); [cb commit]; [cb waitUntilCompleted];
      const int B = mode == 2 ? 16 : 32;
      int diff = 0; double rel = 0, nrm = 0;
      for (int b0 = 0; b0 < n; b0 += B) {
        float am = 0; for (int i = 0; i < B; i++) am = std::max(am, std::fabs(xs[b0 + i]));
        float sc = mode == 0 ? pow2ceil(std::max(am, 1e-4f) * (1.f / 448.f)) : mode == 1 ? pow2ceil(std::max(am, 6.f * 0x1p-126f) * (1.f / 6.f))
                             : e4m3r(std::max(am, 6.f * 0x1p-9f) / 6.f);
        for (int i = 0; i < B; i++) {
          const float v = xs[b0 + i];
          const float q = mode == 0 ? e4m3r(std::min(448.f, std::max(-448.f, v / sc))) * sc : e2m1(std::min(6.f, std::max(-6.f, v / sc))) * sc;
          const float gq = bf(y.ptr<uint16_t>()[b0 + i]);
          diff += tobf(q) != y.ptr<uint16_t>()[b0 + i];
          rel += (gq - v) * (gq - v); nrm += v * v;
        }
      }
      bad += diff > 0;
      printf("mode %d: %d of %d differ from the host rule; rounding size ||q - x|| / ||x|| = %.3f\n", mode, diff, n, std::sqrt(rel / nrm));
    }
    return bad;
  }
}

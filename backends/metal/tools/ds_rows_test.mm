// ds_rows_test [metallib]: kernels/model/dsv41_dec.metal ds_rows (MXFP8 and bf16 weights, 1..8 rows, z batches) against
// an fp64 host product on random data, at DeepSeek's shapes; plus batch invariance (row r's bits with T rows == with 1).
#include <cmath>
#include <random>
#include "../src/dsv41_model.h"

static float bf(uint16_t u) { uint32_t x = (uint32_t)u << 16; float f; memcpy(&f, &x, 4); return f; }
static uint16_t tobf(float f) { uint32_t x; memcpy(&x, &f, 4); return (uint16_t)((x + 0x7FFF + ((x >> 16) & 1)) >> 16); }
static double e4m3(uint8_t b) {
  const int s = b >> 7, e = (b >> 3) & 15, m = b & 7;
  const double v = e == 0 ? m / 8.0 * std::ldexp(1.0, -6) : (1 + m / 8.0) * std::ldexp(1.0, e - 7);
  return s ? -v : v;
}

int main(int argc, char** argv) {
  @autoreleasepool {
    Gpu g(argc > 1 ? argv[1] : "build/core.metallib");
    std::mt19937 rng(7);
    struct Sh { int wt, N, K, T, Z; bool f32; };
    std::vector<Sh> shapes = {{0, 1280, 5120, 1, 1, false}, {0, 32768, 1280, 3, 1, false}, {0, 5120, 8192, 8, 1, false},
                              {0, 2304, 5120, 5, 1, false}, {0, 5120, 2304, 2, 1, false}, {1, 1024, 4096, 1, 8, false},
                              {1, 1024, 4096, 7, 8, false}, {1, 384, 5120, 4, 1, true}, {1, 129280, 5120, 1, 1, true},
                              {1, 512, 1280, 8, 1, false}};
    int bad = 0;
    for (auto& sh : shapes) {
      const int N = sh.N, K = sh.K, T = sh.T, Z = sh.Z;
      const size_t wn = (size_t)Z * N * K;
      BufRef W = g.alloc(sh.wt == 0 ? wn : wn * 2), S = g.alloc(std::max<size_t>(16, (size_t)Z * N * K / 32)),
             X = g.alloc((size_t)Z * T * K * 2), Y = g.alloc((size_t)Z * T * N * 4), Y1 = g.alloc((size_t)Z * N * 4);
      std::vector<double> wd(wn);
      for (size_t i = 0; i < wn; i++) {
        if (sh.wt == 0) {
          uint8_t b = rng() & 0xFF;
          if ((b & 0x7F) == 0x7F) b ^= 1;  // no NaN codes
          W.ptr<uint8_t>()[i] = b;
          wd[i] = e4m3(b);
        } else {
          const uint16_t h = tobf(std::normal_distribution<float>(0, 0.05f)(rng));
          W.ptr<uint16_t>()[i] = h;
          wd[i] = bf(h);
        }
      }
      if (sh.wt == 0)
        for (size_t i = 0; i < wn / 32; i++) {
          const uint8_t s = 110 + rng() % 20;
          S.ptr<uint8_t>()[i] = s;
          for (int k = 0; k < 32; k++) wd[i * 32 + k] *= std::ldexp(1.0, s - 127);
        }
      for (size_t i = 0; i < (size_t)Z * T * K; i++) X.ptr<uint16_t>()[i] = tobf(std::normal_distribution<float>(0, 1)(rng));
      id<MTLCommandBuffer> cb = [g.queue commandBuffer];
      Enc e(g, cb);
      ds_rows_run(g, e, sh.wt, W, S, X, K, Y, N, N, K, T, sh.f32, Z, (long)T * K, (long)N * K, (long)N * K / 32, (long)T * N);
      ds_rows_run(g, e, sh.wt, W, S, X, K, Y1, N, N, K, 1, sh.f32, Z, (long)T * K, (long)N * K, (long)N * K / 32, (long)N);
      e.end();
      [cb commit];
      [cb waitUntilCompleted];
      double maxrel = 0;
      bool inv = true;
      for (int z = 0; z < Z; z++)
        for (int r = 0; r < T; r++)
          for (int n = 0; n < N; n++) {
            double ref = 0, mag = 0;
            for (int k = 0; k < K; k++) {
              const double p = wd[((size_t)z * N + n) * K + k] * bf(X.ptr<uint16_t>()[((size_t)z * T + r) * K + k]);
              ref += p; mag += std::fabs(p);
            }
            const size_t o = ((size_t)z * T + r) * N + n;
            const double got = sh.f32 ? Y.ptr<float>()[o] : bf(Y.ptr<uint16_t>()[o]);
            maxrel = std::max(maxrel, std::fabs(got - ref) / (mag + 1e-30));
            if (r == 0) {
              const size_t o1 = (size_t)z * N + n;
              inv = inv && (sh.f32 ? Y.ptr<float>()[o] == Y1.ptr<float>()[o1] : Y.ptr<uint16_t>()[o] == Y1.ptr<uint16_t>()[o1]);
            }
          }
      double gbs = 0;
      {  // bandwidth: 20 back-to-back calls in one command buffer
        id<MTLCommandBuffer> cb2 = [g.queue commandBuffer];
        Enc e2(g, cb2);
        for (int it = 0; it < 20; it++)
          ds_rows_run(g, e2, sh.wt, W, S, X, K, Y, N, N, K, T, sh.f32, Z, (long)T * K, (long)N * K, (long)N * K / 32, (long)T * N);
        e2.end(); [cb2 commit]; [cb2 waitUntilCompleted];
        const double s = (cb2.GPUEndTime - cb2.GPUStartTime) / 20;
        gbs = (double)wn * (sh.wt == 0 ? 1.03125 : 2.0) / s / 1e9;
        printf("     %.1f us a call, %.0f GB/s of weights\n", s * 1e6, gbs);
      }
      const double tol = sh.f32 ? 1e-5 : 8e-3;
      const bool ok = maxrel < tol && inv;
      bad += !ok;
      printf("%s wt %d N %d K %d T %d Z %d %s: max |err| / sum|products| %.2e, row 0 with T rows == alone: %s\n", ok ? "ok  " : "FAIL",
             sh.wt, N, K, T, Z, sh.f32 ? "f32" : "bf16", maxrel, inv ? "yes" : "NO");
    }
    printf("ds_rows_test: %d failures\n", bad);
    return bad ? 1 : 0;
  }
}

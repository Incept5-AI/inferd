// ds_woa8_test [metallib]: DS_WOA8, wo_a's bf16 values re-encoded at load as MXFP8 (ds_mx8_from_bf16) and read by the
// row kernels' wt 2 ("m8b": the codes decoded to the same fp32 values, wt 1's fma order). Weights are drawn the way the
// release checkpoint stores wo_a (E4M3 codes x one E8M0 scale per 32 x 32 block, then widened to bf16), so the
// re-encode must succeed; every T in 1..8 must then give the bf16 kernel's bytes. Also times both at T = 1 and 4
// (4 weight copies cycled so the SLC does not serve them). No model needed; built by hand while build.sh is frozen:
//   clang++ -std=c++20 -O2 -fobjc-arc -framework Metal -framework Foundation -framework IOKit -framework IOSurface \
//     tools/ds_woa8_test.mm -o build/ds_woa8_test
#include <random>
#include "../src/dsv41_model.h"

static uint16_t tobf(float f) { uint32_t x; memcpy(&x, &f, 4); return (uint16_t)(x >> 16); }  // exact inputs only
static float e4m3(uint8_t c) {
  const int e = (c >> 3) & 15, m = c & 7;
  const float v = e == 0 ? std::ldexp((float)m, -9) : std::ldexp(1.f + m / 8.f, e - 7);
  return c & 0x80 ? -v : v;
}

int main(int argc, char** argv) {
  knob::init(argc, argv, "ds_woa8_test");
  @autoreleasepool {
    Gpu g(argc > 1 ? argv[1] : "build/core.metallib");
    std::mt19937 rng(7);
    const int Z = 8, N = 1024, K = 4096, Tm = 8, copies = 4;
    const size_t wn = (size_t)Z * N * K;
    std::vector<BufRef> Wb, W8, S8;
    for (int c = 0; c < copies; c++) {
      BufRef w = g.alloc(wn * 2);
      uint16_t* p = w.ptr<uint16_t>();
      for (int rb = 0; rb < Z * N / 32; rb++)
        for (int cb = 0; cb < K / 32; cb++) {
          const int k = -14 + (int)(rng() % 8);  // block scale 2^k
          for (int r = 0; r < 32; r++)
            for (int j = 0; j < 32; j++) {
              uint8_t q = rng() & 0xFF;
              if ((q & 0x7F) == 0x7F) q ^= 1;   // no NaN
              if (rng() % 7 == 0) q &= 0x87;    // some zeros / subnormals
              p[((size_t)rb * 32 + r) * K + cb * 32 + j] = tobf(std::ldexp(e4m3(q), k));
            }
        }
      BufRef c8, s8;
      if (!ds_mx8_from_bf16(g, w, wn, c8, s8)) { printf("ds_woa8_test: re-encode FAILED on copy %d\n", c); return 1; }
      Wb.push_back(w); W8.push_back(c8); S8.push_back(s8);
    }
    BufRef X = g.alloc((size_t)Z * Tm * K * 2), Ya = g.alloc((size_t)Z * Tm * N * 2), Yb = g.alloc((size_t)Z * Tm * N * 2);
    std::normal_distribution<float> xd(0, 1);
    for (size_t i = 0; i < (size_t)Z * Tm * K; i++) {
      float f = xd(rng);
      uint32_t u; memcpy(&u, &f, 4); X.ptr<uint16_t>()[i] = (uint16_t)(u >> 16);
    }
    auto run = [&](int wt, int c, BufRef Y, int T, Enc& e) {
      if (wt == 1) ds_rows_run(g, e, 1, Wb[c], Wb[c], X, K, Y, N, N, K, T, false, Z, (long)Tm * K, (long)N * K, 0, (long)Tm * N);
      else ds_rows_run(g, e, 2, W8[c], S8[c], X, K, Y, N, N, K, T, false, Z, (long)Tm * K, (long)N * K, (long)N * K / 32, (long)Tm * N);
    };
    int bad = 0;
    for (int T = 1; T <= 8; T++) {
      memset(Ya.ptr<uint8_t>(), 0xAA, (size_t)Z * Tm * N * 2);
      memset(Yb.ptr<uint8_t>(), 0x55, (size_t)Z * Tm * N * 2);
      id<MTLCommandBuffer> cb = [g.queue commandBuffer];
      Enc e(g, cb);
      run(1, 0, Ya, T, e);
      run(2, 0, Yb, T, e);
      e.end(); [cb commit]; [cb waitUntilCompleted];
      size_t diff = 0;
      for (int z = 0; z < Z; z++)
        diff += memcmp(Ya.ptr<uint8_t>() + (size_t)z * Tm * N * 2, Yb.ptr<uint8_t>() + (size_t)z * Tm * N * 2, (size_t)T * N * 2) != 0;
      printf("T %d: %s\n", T, diff ? "DIFF" : "equal");
      bad += diff != 0;
    }
    for (int T : {1, 4}) {
      double t[3] = {0, 1e9, 1e9};
      for (int wt = 1; wt <= 2; wt++)
        for (int rep = 0; rep < 5; rep++) {
          id<MTLCommandBuffer> cb = [g.queue commandBuffer];
          Enc e(g, cb);
          for (int i = 0; i < 20; i++) run(wt, i % copies, Ya, T, e);
          e.end(); [cb commit]; [cb waitUntilCompleted];
          t[wt] = std::min(t[wt], (cb.GPUEndTime - cb.GPUStartTime) / 20);
        }
      printf("T %d: bf16 %.1f us (%.0f GB/s), m8b %.1f us (%.0f GB/s)\n", T, t[1] * 1e6, wn * 2 / t[1] / 1e9, t[2] * 1e6,
             wn * 1.03125 / t[2] / 1e9);
    }
    printf("ds_woa8_test: %d T values differ\n", bad);
    return bad ? 1 : 0;
  }
}

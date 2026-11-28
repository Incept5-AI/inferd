// ds_rowsc_test [metallib]: the multi-row row kernels (DS_ROWS_MC: ds_rowsc, NC columns a lane group; else ds_rows)
// against one-row calls, at DeepSeek V4.1's dense shapes. For every T in 2..32 every row's output must equal, bit for
// bit, a one-row call on that row alone (the decode path; DS_ROWS_NC picks its kernel). Then times each T (20 calls in
// one command buffer, weights larger than the SLC cycled over 4 copies) and prints GB/s of weights and the ratio to
// one row. Run it once per DS_ROWS_MC value to compare kernels; no model needed.
#include <random>
#include "../src/dsv41_model.h"

static uint16_t tobf(float f) { uint32_t x; memcpy(&x, &f, 4); return (uint16_t)((x + 0x7FFF + ((x >> 16) & 1)) >> 16); }

int main(int argc, char** argv) {
  knob::init(argc, argv, "ds_rowsc_test");
  @autoreleasepool {
    Gpu g(argc > 1 ? argv[1] : "build/core.metallib");
    std::mt19937 rng(11);
    struct Sh { const char* name; int wt, N, K, Z; bool f32; };
    const std::vector<Sh> shapes = {
        {"wq_a", 0, 1280, 5120, 1, false},  {"wkv", 0, 512, 5120, 1, false},     {"wq_b", 0, 32768, 1280, 1, false},
        {"wo_b", 0, 5120, 8192, 1, false},  {"sh_w13", 0, 4608, 5120, 1, false}, {"sh_w2", 0, 5120, 2304, 1, false},
        {"wo_a", 1, 1024, 4096, 8, false},  {"head", 1, 129280, 5120, 1, true},  {"cmp", 1, 1024, 5120, 1, false}};
    const std::vector<int> Ts = {1, 2, 3, 4, 5, 6, 8, 12, 16, 24, 32};  // > 8: tiles of the 8-row instance (DS_ROWS up to 32)
    int bad = 0;
    double tot1 = 0, totT[33] = {0};
    for (auto& sh : shapes) {
      const int N = sh.N, K = sh.K, Z = sh.Z, Tm = 32;
      const size_t wn = (size_t)Z * N * K, wb = sh.wt == 0 ? wn : wn * 2, sb = std::max<size_t>(16, wn / 32);
      const int copies = wb > (64u << 20) ? 1 : 4;  // small matrices: cycle copies so the SLC does not serve them
      std::vector<BufRef> Ws, Ss;
      for (int c = 0; c < copies; c++) { Ws.push_back(g.alloc(wb)); Ss.push_back(g.alloc(sb)); }
      for (int c = 0; c < copies; c++) {
        if (sh.wt == 0) {
          uint8_t* w = Ws[c].ptr<uint8_t>();
          for (size_t i = 0; i < wn; i++) { uint8_t b = rng() & 0xFF; if ((b & 0x7F) == 0x7F) b ^= 1; w[i] = b; }
          uint8_t* s = Ss[c].ptr<uint8_t>();
          for (size_t i = 0; i < wn / 32; i++) s[i] = 110 + rng() % 20;
        } else {
          uint16_t* w = Ws[c].ptr<uint16_t>();
          std::normal_distribution<float> nd(0, 0.05f);
          for (size_t i = 0; i < wn; i++) w[i] = tobf(nd(rng));
        }
      }
      BufRef X = g.alloc((size_t)Z * Tm * K * 2), Y = g.alloc((size_t)Z * Tm * N * 4), Y1 = g.alloc((size_t)Z * Tm * N * 4);
      std::normal_distribution<float> xd(0, 1);
      for (size_t i = 0; i < (size_t)Z * Tm * K; i++) X.ptr<uint16_t>()[i] = tobf(xd(rng));
      const size_t es = sh.f32 ? 4 : 2;
      // one-row reference: each row r of z alone (x row stride K, y row stride N; z strides Tm rows)
      {
        id<MTLCommandBuffer> cb = [g.queue commandBuffer];
        Enc e(g, cb);
        for (int r = 0; r < Tm; r++)
          ds_rows_run(g, e, sh.wt, Ws[0], Ss[0], X.at((size_t)r * K * 2), K, Y1.at((size_t)r * N * es), N, N, K, 1, sh.f32, Z,
                      (long)Tm * K, (long)N * K, (long)N * K / 32, (long)Tm * N);
        e.end(); [cb commit]; [cb waitUntilCompleted];
      }
      uint64_t h1 = 1469598103934665603ull;  // one-row outputs: equal across DS_ROWS_U / DS_ROWS_NC runs = same bits
      for (size_t i = 0; i < (size_t)Z * Tm * N * es; i++) { h1 ^= Y1.ptr<uint8_t>()[i]; h1 *= 1099511628211ull; }
      printf("%-7s N %6d K %5d Z %d %s [%016llx]:", sh.name, N, K, Z, sh.wt == 0 ? "mx8 " : "bf16", (unsigned long long)h1);
      double t1 = 0;
      for (int T : Ts) {
        memset(Y.ptr<uint8_t>(), 0xFF, (size_t)Z * Tm * N * 4);
        id<MTLCommandBuffer> cb = [g.queue commandBuffer];
        Enc e(g, cb);
        ds_rows_run(g, e, sh.wt, Ws[0], Ss[0], X, K, Y, N, N, K, T, sh.f32, Z, (long)Tm * K, (long)N * K, (long)N * K / 32,
                    (long)Tm * N);
        e.end(); [cb commit]; [cb waitUntilCompleted];
        size_t diff = 0;
        for (int z = 0; z < Z; z++)
          for (int r = 0; r < T; r++) {
            const size_t o = ((size_t)z * Tm + r) * N * es;
            diff += memcmp(Y.ptr<uint8_t>() + o, Y1.ptr<uint8_t>() + o, (size_t)N * es) != 0;
          }
        bad += diff != 0;
        const int it = 20;
        double s = 1e9;
        for (int rep = 0; rep < 5; rep++) {  // min of 5 command buffers of 20 calls
          id<MTLCommandBuffer> cb2 = [g.queue commandBuffer];
          Enc e2(g, cb2);
          for (int i = 0; i < it; i++)
            ds_rows_run(g, e2, sh.wt, Ws[i % copies], Ss[i % copies], X, K, Y, N, N, K, T, sh.f32, Z, (long)Tm * K, (long)N * K,
                        (long)N * K / 32, (long)Tm * N);
          e2.end(); [cb2 commit]; [cb2 waitUntilCompleted];
          s = std::min(s, (cb2.GPUEndTime - cb2.GPUStartTime) / it);
        }
        const double gbs = (double)wn * (sh.wt == 0 ? 1.03125 : 2.0) / s / 1e9;
        if (T == 1) { t1 = s; tot1 += s; }
        totT[T] += s;
        printf("  T%d %.0fus %.0fGB/s x%.2f%s", T, s * 1e6, gbs, s / t1, diff ? " DIFF" : "");
      }
      printf("\n");
    }
    printf("sum over shapes (one layer's dense rows, head once): T1 %.0f us", tot1 * 1e6);
    for (int T : Ts) if (T > 1) printf("  T%d %.0f us (x%.2f)", T, totT[T] * 1e6, totT[T] / tot1);
    printf("\nds_rowsc_test: DS_ROWS_MC=%s DS_ROWS_NC=%s DS_ROWS_U=%s, %d shape/T cells with rows != one-row calls\n",
           knob::raw(KN::DS_ROWS_MC) ? knob::raw(KN::DS_ROWS_MC) : "0", knob::raw(KN::DS_ROWS_NC) ? knob::raw(KN::DS_ROWS_NC) : "0",
           knob::raw(KN::DS_ROWS_U) ? knob::raw(KN::DS_ROWS_U) : "0", bad);
    return bad ? 1 : 0;
  }
}

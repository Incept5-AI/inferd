// ds_rowst_test [metallib] [walk GiB = 3]: DS_ROWS_T (kernels/model/dsv41_rowst.metal, 8x8 simdgroup tiles) against
// the one-row kernels at DeepSeek V4.1's dense shapes. Bits: for T in 2..8, 12, 16, every row of a tile call must equal,
// byte for byte, a one-row call on that row alone (the decode path), over three activation sets (normal, wide
// exponents, sparse with exact zeros / signed zeros). Then timing out of cache: each shape's weights are copied until
// the copies hold `walk` GiB and every timed call reads the next copy (the in-situ reading: the SLC cannot serve them),
// tile against ds_rowsc (DS_ROWS_MC) at the same T. No model needed. Exit 1 on any differing row.
#include <random>
#include "../src/dsv41_model.h"

static uint16_t tobf(float f) { uint32_t x; memcpy(&x, &f, 4); return (uint16_t)((x + 0x7FFF + ((x >> 16) & 1)) >> 16); }

int main(int argc, char** argv) {
  knob::init(argc, argv, "ds_rowst_test");
  @autoreleasepool {
    Gpu g(argc > 1 ? argv[1] : "build/core.metallib");
    const double walk_gib = argc > 2 ? atof(argv[2]) : 3.0;
    std::mt19937 rng(23);
    struct Sh { const char* name; int wt, N, K, Z; bool f32; };
    const std::vector<Sh> shapes = {
        {"wq_a", 0, 1280, 5120, 1, false},  {"wkv", 0, 512, 5120, 1, false},     {"wq_b", 0, 32768, 1280, 1, false},
        {"wo_b", 0, 5120, 8192, 1, false},  {"sh_w13", 0, 4608, 5120, 1, false}, {"sh_w2", 0, 5120, 2304, 1, false},
        {"wo_a8", 2, 1024, 4096, 8, false}, {"wo_a", 1, 1024, 4096, 8, false},   {"head", 1, 129280, 5120, 1, true},
        {"gate", 1, 256, 5120, 1, true},    {"cmp", 1, 1024, 5120, 1, false}};
    const std::vector<int> Ts = {2, 3, 4, 5, 6, 7, 8, 12, 16};
    int bad = 0;
    double sum_t[17] = {0}, sum_c[17] = {0}, sum_1 = 0;
    for (auto& sh : shapes) {
      const int N = sh.N, K = sh.K, Z = sh.Z, Tm = 16;
      const size_t wn = (size_t)Z * N * K, wb = sh.wt == 1 ? wn * 2 : wn, sb = std::max<size_t>(16, wn / 32);
      const int copies = std::max(1, (int)std::min<double>(256, walk_gib * 1073741824.0 / (double)(wb + sb)));
      BufRef W0 = g.alloc(wb), S0 = g.alloc(sb);
      if (sh.wt != 1) {
        uint8_t* w = W0.ptr<uint8_t>();
        for (size_t i = 0; i < wn; i++) { uint8_t b = rng() & 0xFF; if ((b & 0x7F) == 0x7F) b ^= 1; w[i] = b; }
        uint8_t* s = S0.ptr<uint8_t>();
        for (size_t i = 0; i < wn / 32; i++) s[i] = (i % 97 == 0) ? 0 : 110 + rng() % 20;  // a few E8M0 0 (2^-127)
      } else {
        uint16_t* w = W0.ptr<uint16_t>();
        std::normal_distribution<float> nd(0, 0.05f);
        for (size_t i = 0; i < wn; i++) w[i] = tobf(nd(rng));
      }
      BufRef X = g.alloc((size_t)Z * Tm * K * 2), Y = g.alloc((size_t)Z * Tm * N * 4), Y1 = g.alloc((size_t)Z * Tm * N * 4);
      const size_t es = sh.f32 ? 4 : 2;
      int shbad = 0;
      for (int dist = 0; dist < 3; dist++) {
        std::normal_distribution<float> xd(0, 1);
        std::uniform_int_distribution<int> ex(-24, 24);
        uint16_t* xp = X.ptr<uint16_t>();
        for (size_t i = 0; i < (size_t)Z * Tm * K; i++) {
          float v = xd(rng);
          if (dist == 1) v = ldexpf(v, ex(rng));
          if (dist == 2) v = (rng() % 3 == 0) ? ((rng() & 1) ? -0.f : 0.f) : v * 8;
          xp[i] = tobf(v);
        }
        ds_rowst_on = 0;
        {
          id<MTLCommandBuffer> cb = [g.queue commandBuffer];
          Enc e(g, cb);
          for (int r = 0; r < Tm; r++)
            ds_rows_run(g, e, sh.wt, W0, S0, X.at((size_t)r * K * 2), K, Y1.at((size_t)r * N * es), N, N, K, 1, sh.f32, Z,
                        (long)Tm * K, (long)N * K, (long)N * K / 32, (long)Tm * N);
          e.end(); [cb commit]; [cb waitUntilCompleted];
        }
        ds_rowst_on = 7;
        for (int T : Ts) {
          memset(Y.ptr<uint8_t>(), 0xA5, (size_t)Z * Tm * N * 4);
          id<MTLCommandBuffer> cb = [g.queue commandBuffer];
          Enc e(g, cb);
          ds_rows_run(g, e, sh.wt, W0, S0, X, K, Y, N, N, K, T, sh.f32, Z, (long)Tm * K, (long)N * K, (long)N * K / 32, (long)Tm * N);
          e.end(); [cb commit]; [cb waitUntilCompleted];
          for (int z = 0; z < Z; z++)
            for (int r = 0; r < T; r++) {
              const size_t o = ((size_t)z * Tm + r) * N * es;
              shbad += memcmp(Y.ptr<uint8_t>() + o, Y1.ptr<uint8_t>() + o, (size_t)N * es) != 0;
            }
          // rows past T untouched
          for (int z = 0; z < Z && T < Tm; z++) {
            const uint8_t* p = Y.ptr<uint8_t>() + ((size_t)z * Tm + T) * N * es;
            for (size_t i = 0; i < (size_t)N * es; i++) if (p[i] != 0xA5) { shbad++; break; }
          }
        }
      }
      bad += shbad;
      // timing out of cache: copies of W / S walked call by call
      std::vector<BufRef> Ws{W0}, Ss{S0};
      for (int c = 1; c < copies; c++) {
        Ws.push_back(g.alloc(wb)); Ss.push_back(g.alloc(sb));
        memcpy(Ws.back().ptr<uint8_t>(), W0.ptr<uint8_t>(), wb); memcpy(Ss.back().ptr<uint8_t>(), S0.ptr<uint8_t>(), sb);
      }
      auto timeit = [&](int T, int mode) {  // mode 0 rowsc / one-row, 1 tile NT 1, 2 tile NT 2
        ds_rowst_on = mode ? 7 : 0;
        double best = 1e9;
        for (int rep = 0; rep < 3; rep++) {
          id<MTLCommandBuffer> cb = [g.queue commandBuffer];
          Enc e(g, cb);
          for (int i = 0; i < copies; i++)
            ds_rows_run(g, e, sh.wt, Ws[i], Ss[i], X, K, Y, N, N, K, T, sh.f32, Z, (long)Tm * K, (long)N * K, (long)N * K / 32,
                        (long)Tm * N);
          e.end(); [cb commit]; [cb waitUntilCompleted];
          best = std::min(best, (cb.GPUEndTime - cb.GPUStartTime) / copies);
        }
        return best;
      };
      const double t1 = timeit(1, 0);
      sum_1 += t1;
      printf("%-6s N %6d K %5d Z %d %s copies %3d: %s  T1 %.1fus (%.0f GB/s)", sh.name, N, K, Z,
             sh.wt == 0 ? "mx8 " : sh.wt == 1 ? "bf16" : "m8b ", copies, shbad ? "DIFF" : "bits ok", t1 * 1e6,
             (double)(wb + (sh.wt == 1 ? 0 : sb)) / t1 / 1e9);
      for (int T : {2, 3, 4, 5, 6, 8}) {
        const double tc = timeit(T, 0), tt = timeit(T, 1);
        sum_c[T] += tc; sum_t[T] += tt;
        printf("  T%d rowsc %.1f tile %.1f (x%.2f)", T, tc * 1e6, tt * 1e6, tt / tc);
      }
      printf("\n");
      fflush(stdout);
      for (int c = 1; c < copies; c++) { Ws[c] = BufRef{}; Ss[c] = BufRef{}; }
    }
    printf("sum over shapes, us (one layer's dense rows, head and gate once): T1 %.0f\n", sum_1 * 1e6);
    for (int T : {2, 3, 4, 5, 6, 8})
      printf("  T%d: rowsc %.0f (+%.0f a row over T1)  tile %.0f (+%.0f a row)  tile/rowsc x%.3f\n", T, sum_c[T] * 1e6,
             (sum_c[T] - sum_1) / (T - 1) * 1e6, sum_t[T] * 1e6, (sum_t[T] - sum_1) / (T - 1) * 1e6, sum_t[T] / sum_c[T]);
    printf("ds_rowst_test: %d rows differ from one-row calls (DS_ROWS_MC=%s)\n", bad, knob::raw(KN::DS_ROWS_MC) ? knob::raw(KN::DS_ROWS_MC) : "2");
    return bad ? 1 : 0;
  }
}

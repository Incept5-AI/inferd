// ds_mm_test [metallib]: the matmul2d row tiles (ds_mm8 / ds_mm16, kernels/model/dsv41_mma.metal) against the scalar
// row kernels (ds_rows_run, every row == a one-row call) at DeepSeek V4.1's dense shapes (drafter and target). Prints,
// per shape and configuration, the error against the scalar rows (max |d| / max |ref|) and the time of 20 calls at T
// rows (min of 5 command buffers; small matrices cycled over 4 copies so the SLC does not serve them), with the scalar
// time beside it. Checks too that a row's bits do not depend on T (row r at T rows == row r at 1 row). No model needed.
// DS_MM_T (rows, default 5), DS_MM_ONLY (shape name).
#include <random>
#include "../src/dsv41_model.h"

static uint16_t tobf(float f) { uint32_t x; memcpy(&x, &f, 4); return (uint16_t)((x + 0x7FFF + ((x >> 16) & 1)) >> 16); }
static float frombf(uint16_t b) { uint32_t x = (uint32_t)b << 16; float f; memcpy(&f, &x, 4); return f; }

int main(int argc, char** argv) {
  knob::init(argc, argv, "ds_mm_test");
  @autoreleasepool {
    Gpu g(argc > 1 ? argv[1] : "build/core.metallib");
    std::mt19937 rng(11);
    struct Sh { const char* name; int wt, N, K, Z; bool f32; };
    const std::vector<Sh> shapes = {
        {"wq_a", 0, 1280, 5120, 1, false},  {"wkv", 0, 512, 5120, 1, false},    {"wq_b", 0, 32768, 1280, 1, false},
        {"wo_b", 0, 5120, 8192, 1, false},  {"sh_w1", 0, 2304, 5120, 1, false}, {"sh_w2", 0, 5120, 2304, 1, false},
        {"wo_a", 1, 1024, 4096, 8, false},  {"gate", 1, 128, 5120, 1, true},    {"head8", 0, 98304, 5120, 1, true},
        {"head", 1, 129280, 5120, 1, true},  {"gate_t", 1, 384, 5120, 1, true},  {"iwq_b", 0, 4096, 1280, 1, false},
        {"cwkv", 1, 512, 5120, 1, false},   {"egwkv", 0, 25600, 6144, 1, false}};
    const int T = getenv("DS_MM_T") ? atoi(getenv("DS_MM_T")) : 5;
    const char* only = getenv("DS_MM_ONLY");
    std::vector<DsMmCfg> cfgs;
    const bool all = getenv("DS_MM_ALL") != nullptr;
    for (int tn : {0, 32, 64})
      for (int tm : {8, 16})
        for (int ksg : {1, 2, 4, 8})
          if (all || tn == 32) cfgs.push_back({tm, ksg, 2, tn});
    for (int ksg : {2, 4, 8, 16}) cfgs.push_back({8, ksg, 2, 32, true, 1});
    for (int ws : {2, 4})
      for (int ksg : {2, 4, 8, 16})
        if (ws == 2 || ksg < 16) cfgs.push_back({8, ksg, 2, 32, true, 1, ws});
    double tot_s = 0, tot_best = 0;
    for (auto& sh : shapes) {
      if (only && strcmp(only, sh.name)) continue;
      const int N = sh.N, K = sh.K, Z = sh.Z, Tm = 16;
      const size_t wn = (size_t)Z * N * K, wb = sh.wt == 0 ? wn : wn * 2, sb = std::max<size_t>(16, wn / 32);
      const int copies = wb > (64u << 20) ? 1 : 4;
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
      std::map<int, std::vector<BufRef>> WT, ST;  // tile-major copies (tn 32 / 64)
      for (int tn : {32, 64}) {
        if (sh.wt == 1 && tn == 64) continue;
        for (int c = 0; c < copies; c++) {
          BufRef w = g.alloc(wb), s = g.alloc(sb);
          memcpy(w.ptr<uint8_t>(), Ws[c].ptr<uint8_t>(), wb);
          memcpy(s.ptr<uint8_t>(), Ss[c].ptr<uint8_t>(), sb);
          if (sh.wt == 0) ds_tile_mx8(w, s, Z, N, K, tn);
          else ds_tile_bf16(w, Z, N, K);
          WT[tn].push_back(w); ST[tn].push_back(s);
        }
      }
      BufRef X = g.alloc((size_t)Z * Tm * K * 2), Y = g.alloc((size_t)Z * Tm * N * 4), R = g.alloc((size_t)Z * Tm * N * 4),
             Y1 = g.alloc((size_t)Z * Tm * N * 4);
      std::normal_distribution<float> xd(0, 1);
      for (size_t i = 0; i < (size_t)Z * Tm * K; i++) X.ptr<uint16_t>()[i] = tobf(xd(rng));
      BufRef Xh = g.alloc((size_t)Z * Tm * K * 2);
      for (size_t i = 0; i < (size_t)Z * Tm * K; i++) Xh.ptr<__fp16>()[i] = (__fp16)frombf(X.ptr<uint16_t>()[i]);
      const size_t es = sh.f32 ? 4 : 2;
      auto val = [&](const BufRef& b, size_t i) { return sh.f32 ? b.ptr<float>()[i] : frombf(b.ptr<uint16_t>()[i]); };
      const long xz = (long)Tm * K, wz = (long)N * K, sz = (long)N * K / 32, yz = (long)Tm * N;
      auto timeit = [&](auto&& enc) {
        double s = 1e9;
        for (int rep = 0; rep < 5; rep++) {
          id<MTLCommandBuffer> cb = [g.queue commandBuffer];
          Enc e(g, cb);
          for (int i = 0; i < 20; i++) enc(e, i % copies);
          e.end(); [cb commit]; [cb waitUntilCompleted];
          s = std::min(s, (cb.GPUEndTime - cb.GPUStartTime) / 20);
        }
        return s;
      };
      {  // scalar reference rows
        id<MTLCommandBuffer> cb = [g.queue commandBuffer];
        Enc e(g, cb);
        ds_rows_run(g, e, sh.wt, Ws[0], Ss[0], X, K, R, N, N, K, T, sh.f32, Z, xz, wz, sz, yz);
        e.end(); [cb commit]; [cb waitUntilCompleted];
      }
      const double ts = timeit([&](Enc& e, int c) { ds_rows_run(g, e, sh.wt, Ws[c], Ss[c], X, K, Y, N, N, K, T, sh.f32, Z, xz, wz, sz, yz); });
      const double ts1 = timeit([&](Enc& e, int c) { ds_rows_run(g, e, sh.wt, Ws[c], Ss[c], X, K, Y, N, N, K, 1, sh.f32, Z, xz, wz, sz, yz); });
      double rmax = 0;
      for (int z = 0; z < Z; z++)
        for (int r = 0; r < T; r++)
          for (int n = 0; n < N; n++) rmax = std::max(rmax, (double)std::fabs(val(R, ((size_t)z * Tm + r) * N + n)));
      printf("%-6s N %6d K %5d Z %d %s T%d: scalar %.0f us (%.0f GB/s), T1 %.0f us\n", sh.name, N, K, Z, sh.wt == 0 ? "mx8 " : "bf16", T,
             ts * 1e6, wb / ts / 1e9, ts1 * 1e6);
      double best = 1e9;
      for (auto c : cfgs) {
        if (sh.wt == 1 && c.tn == 64) continue;
        if (sh.wt == 1 && c.ah) { if (c.ksg != 16) continue; c.ah = false; }  // bf16: ksg 16 of ds_mm16t
        const BufRef& XA = c.ah ? Xh : X;
        if (T > c.tm) continue;
        auto& Wv = c.tn ? WT[c.tn] : Ws;
        auto& Sv = c.tn ? ST[c.tn] : Ss;
        memset(Y.ptr<uint8_t>(), 0, (size_t)Z * Tm * N * 4);
        memset(Y1.ptr<uint8_t>(), 0, (size_t)Z * Tm * N * 4);
        id<MTLCommandBuffer> cb = [g.queue commandBuffer];
        Enc e(g, cb);
        ds_mm_run(g, e, sh.wt, Wv[0], Sv[0], XA, K, Y, N, N, K, T, sh.f32, Z, xz, wz, sz, yz, c);
        for (int r = 0; r < T; r++)  // each row alone (T = 1)
          ds_mm_run(g, e, sh.wt, Wv[0], Sv[0], XA.at((size_t)r * K * 2), K, Y1.at((size_t)r * N * es), N, N, K, 1, sh.f32, Z, xz, wz,
                    sz, yz, c);
        e.end(); [cb commit]; [cb waitUntilCompleted];
        double dmax = 0;
        size_t tdiff = 0;
        for (int z = 0; z < Z; z++)
          for (int r = 0; r < T; r++) {
            const size_t o = ((size_t)z * Tm + r) * N;
            for (int n = 0; n < N; n++) dmax = std::max(dmax, (double)std::fabs(val(Y, o + n) - val(R, o + n)));
            tdiff += memcmp(Y.ptr<uint8_t>() + o * es, Y1.ptr<uint8_t>() + o * es, (size_t)N * es) != 0;
          }
        const double t = timeit([&](Enc& e, int cc) { ds_mm_run(g, e, sh.wt, Wv[cc], Sv[cc], XA, K, Y, N, N, K, T, sh.f32, Z, xz, wz, sz, yz, c); });
        const double t1 = timeit([&](Enc& e, int cc) { ds_mm_run(g, e, sh.wt, Wv[cc], Sv[cc], XA, K, Y, N, N, K, 1, sh.f32, Z, xz, wz, sz, yz, c); });
        best = std::min(best, t);
        printf("   %s%-2d m%-2d s%-2d w%d: T%d %6.0f us (%4.0f GB/s, x%.2f of scalar)  T1 %6.0f us  err %.2e%s\n", c.ah ? "h" : "t", c.tn, c.tm, c.ksg, c.ws, T, t * 1e6,
               wb / t / 1e9, t / ts, t1 * 1e6, dmax / std::max(rmax, 1e-30), tdiff ? "  ROWS DEPEND ON T" : "");
      }
      if (T <= 8) {  // a row's bits must not depend on the tile height (8 vs 16 rows): one variant per max rows (#59)
        for (int ksg : {1, 2, 4, 8}) {
          BufRef Ya = Y, Yb = Y1;
          id<MTLCommandBuffer> cb = [g.queue commandBuffer];
          Enc e(g, cb);
          ds_mm_run(g, e, sh.wt, WT[32][0], ST[32][0], X, K, Ya, N, N, K, T, sh.f32, Z, xz, wz, sz, yz, DsMmCfg{8, ksg, 2, 32});
          ds_mm_run(g, e, sh.wt, WT[32][0], ST[32][0], X, K, Yb, N, N, K, T, sh.f32, Z, xz, wz, sz, yz, DsMmCfg{16, ksg, 2, 32});
          e.end(); [cb commit]; [cb waitUntilCompleted];
          size_t d = 0;
          for (int z = 0; z < Z; z++)
            for (int r = 0; r < T; r++) {
              const size_t o = ((size_t)z * Tm + r) * N * es;
              d += memcmp(Ya.ptr<uint8_t>() + o, Yb.ptr<uint8_t>() + o, (size_t)N * es) != 0;
            }
          printf("   tm8 vs tm16 at s%d: %s\n", ksg, d ? "ROWS DIFFER" : "same bits");
        }
      }
      tot_s += ts;
      tot_best += best;
    }
    printf("sum: scalar %.0f us, best mma %.0f us\n", tot_s * 1e6, tot_best * 1e6);
  }
}

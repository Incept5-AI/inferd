// ds_gqmv_test [metallib]: ds_gqmv (kernels/linear/mlx_fpq.metal: MLX's mxfp4 gather GEMV arithmetic with a lane's loads
// issued first) against MLX's mxfp4_gather_qmv[_fast] on random MXFP4 experts at DeepSeek V4.1's routed shapes: gate/up
// (N 2304, K 5120, the fast kernel) and down (N 5120, K 2304). 64 experts (beyond the SLC), 1 / 2 / 6 / 9 rows of 6
// distinct picks. Every output must be bit-identical for every (RPS, NSG) instance. Times each (GPU, min of 5 command
// buffers of 20 calls, picks re-drawn per call so the cache does not serve them).
#include <random>
#include "../src/dsv41_model.h"

int main(int argc, char** argv) {
  @autoreleasepool {
    Gpu g(argc > 1 ? argv[1] : "build/core.metallib");
    std::mt19937 rng(5);
    int fails = 0;
    const int vars[][2] = {{4, 2}, {2, 4}, {4, 4}, {8, 2}, {2, 2}};
    struct Sh { int N, K; bool fast; };
    for (Sh sh : {Sh{2304, 5120, true}, Sh{5120, 2304, false}}) {
      const int E = 64, N = sh.N, K = sh.K, NC = 20;
      BufRef w = g.alloc((size_t)E * N * K / 2), s = g.alloc((size_t)E * N * K / 32);
      for (size_t i = 0; i < (size_t)E * N * K / 8; i++) w.ptr<uint32_t>()[i] = rng();
      for (size_t i = 0; i < (size_t)E * N * K / 32; i++) s.ptr<uint8_t>()[i] = 118 + rng() % 12;
      for (int R : {1, 2, 6, 9}) {
        const int np = R * 6;
        BufRef x = g.alloc((size_t)np * K * 2), lhs = g.alloc(np * 4), y0 = g.alloc((size_t)np * N * 2), y1 = g.alloc((size_t)np * N * 2);
        std::vector<BufRef> rh(NC);
        for (size_t i = 0; i < (size_t)np * K; i++) x.ptr<uint16_t>()[i] = (uint16_t)(0x3c00 + (rng() & 0x3ff)) ^ (rng() & 0x8000) ^ ((rng() & 3) << 7);
        for (int p = 0; p < np; p++) lhs.ptr<uint32_t>()[p] = p;  // one x row per pair (the down projection's form)
        for (int c = 0; c < NC; c++) {
          rh[c] = g.alloc(np * 4);
          for (int r = 0; r < R; r++) {
            std::vector<int> ex(E); for (int i = 0; i < E; i++) ex[i] = i;
            std::shuffle(ex.begin(), ex.end(), rng);
            for (int j = 0; j < 6; j++) rh[c].ptr<uint32_t>()[r * 6 + j] = ex[j];
          }
        }
        auto mlx = [&](Enc& e, const BufRef& rhs, const BufRef& y) {
          char name[96];
          snprintf(name, sizeof name, "mxfp4_gather_qmv%s_bfloat16_t_gs_32_b_4", sh.fast ? "_fast" : "");
          const int one = 1, xshape[3] = {np, 1, K}, wshape[3] = {E, N, K}, bshape[1] = {np};
          const int64_t xstr[1] = {K}, wstr[1] = {(int64_t)N * K * 4 / 32}, sstr[1] = {(int64_t)N * K / 32}, l1[1] = {1};
          e.k(name).buf(0, w).buf(1, s).buf(2, x).buf(3, x).buf(4, lhs).buf(5, rhs).buf(6, y).args(7, K).args(8, N).args(9, one)
              .args(10, xshape).args(11, xstr).args(12, one).args(13, wshape).args(14, wstr).args(15, sstr).args(16, one)
              .args(17, bshape).args(18, l1).args(19, l1);
          e.groups(MTLSizeMake(1, (N + 7) / 8, np), MTLSizeMake(32, 2, 1));
        };
        auto mine = [&](Enc& e, const BufRef& rhs, const BufRef& y, int rps, int nsg) {
          char name[64];
          snprintf(name, sizeof name, "ds_gqmv_k%d_r%d_s%d", K, rps, nsg);
          e.k(name).buf(0, w).buf(1, s).buf(2, x).buf(3, lhs).buf(4, rhs).buf(5, y).args(6, N).args(7, K);
          e.groups(MTLSizeMake(1, N / (rps * nsg), np), MTLSizeMake(32, nsg, 1));
        };
        auto timeit = [&](auto&& f) {
          double best = 1e9;
          for (int rep = 0; rep < 5; rep++) {
            id<MTLCommandBuffer> cb = [g.queue commandBuffer];
            Enc e(g, cb);
            for (int c = 0; c < NC; c++) f(e, rh[c]);
            e.end(); [cb commit]; [cb waitUntilCompleted];
            best = std::min(best, (cb.GPUEndTime - cb.GPUStartTime) / NC);
          }
          return best * 1e6;
        };
        {
          id<MTLCommandBuffer> cb = [g.queue commandBuffer];
          Enc e(g, cb);
          mlx(e, rh[0], y0);
          e.end(); [cb commit]; [cb waitUntilCompleted];
        }
        const double tm = timeit([&](Enc& e, const BufRef& r) { mlx(e, r, y1); });
        const double mb = (double)np * N * K * (0.5 + 1.0 / 32) / 1e6;  // bytes a call if no pair shares an expert
        printf("N %d K %d rows %d (%d pairs): mlx %.1f us (%.0f GB/s)", N, K, R, np, tm, mb / tm * 1e3);
        for (auto& v : vars) {
          memset(y1.ptr<uint8_t>(), 0xFF, (size_t)np * N * 2);
          {
            id<MTLCommandBuffer> cb = [g.queue commandBuffer];
            Enc e(g, cb);
            mine(e, rh[0], y1, v[0], v[1]);
            e.end(); [cb commit]; [cb waitUntilCompleted];
          }
          size_t diff = 0;
          for (size_t i = 0; i < (size_t)np * N; i++) diff += y0.ptr<uint16_t>()[i] != y1.ptr<uint16_t>()[i];
          fails += diff != 0;
          const double t = timeit([&](Enc& e, const BufRef& r) { mine(e, r, y1, v[0], v[1]); });
          printf(" | r%d s%d %.1f us (%.0f GB/s)%s", v[0], v[1], t, mb / t * 1e3, diff ? " DIFF" : "");
          if (diff) printf(" [%zu differ]", diff);
        }
        {  // ds_gq1 (whole groups a lane; not MLX's bits): max |diff| relative to max |y|, and time
          const int gv[][2] = {{1, 4}, {2, 4}, {4, 2}, {2, 8}, {1, 8}};
          for (auto& v : gv) {
            auto gq = [&](Enc& e, const BufRef& rhs, const BufRef& y) {
              char name[64];
              snprintf(name, sizeof name, "ds_gq1_k%d_r%d_s%d", K, v[0], v[1]);
              e.k(name).buf(0, w).buf(1, s).buf(2, x).buf(3, lhs).buf(4, rhs).buf(5, y).args(6, N).args(7, K);
              e.groups(MTLSizeMake(N / (v[0] * v[1]), 1, np), MTLSizeMake(32, v[1], 1));
            };
            {
              id<MTLCommandBuffer> cb = [g.queue commandBuffer];
              Enc e(g, cb);
              gq(e, rh[0], y1);
              e.end(); [cb commit]; [cb waitUntilCompleted];
            }
            auto bf = [](uint16_t b) { uint32_t u = (uint32_t)b << 16; float f; memcpy(&f, &u, 4); return f; };
            double dm = 0, ym = 0;
            for (size_t i = 0; i < (size_t)np * N; i++) {
              dm = std::max(dm, (double)std::fabs(bf(y0.ptr<uint16_t>()[i]) - bf(y1.ptr<uint16_t>()[i])));
              ym = std::max(ym, (double)std::fabs(bf(y0.ptr<uint16_t>()[i])));
            }
            const double t = timeit([&](Enc& e, const BufRef& r) { gq(e, r, y1); });
            printf(" | gq1 r%d s%d %.1f us (%.0f GB/s, err %.1e)", v[0], v[1], t, mb / t * 1e3, dm / ym);
          }
        }
        printf("\n");
      }
    }
    printf("ds_gqmv_test: %d variant/shape cells differ from MLX\n", fails);
    return fails ? 1 : 0;
  }
}

// ds_xqmv_test [metallib]: ds_xqmv (each expert's weights once for all its pairs) against mxfp4_gather_qmv[_fast] (one
// GEMV per pair) on random MXFP4 experts: every pair's output must be bit-identical. Shapes: DeepSeek's gate/up
// (N 2304, K 5120: the fast kernel) and down (N 5120, K 2304: the tail path), with 1, 2, 6 and 9 rows of 6 picks from
// 16 experts (duplicates across rows). Also times both (GPU, 20 calls back to back).
#include <random>
#include "../src/dsv41_model.h"
int main(int argc, char** argv) {
  @autoreleasepool {
    Gpu g(argc > 1 ? argv[1] : "build/core.metallib");
    std::mt19937 rng(7);
    int fails = 0;
    struct Sh { int N, K, xdiv; };
    for (Sh sh : {Sh{2304, 5120, 6}, Sh{5120, 2304, 1}}) {
      const int E = 16, N = sh.N, K = sh.K;
      MxExperts W; W.E = E; W.N = N; W.K = K; W.bits = 4;
      W.w = g.alloc((size_t)E * N * K / 2); W.s = g.alloc((size_t)E * N * K / 32);
      for (size_t i = 0; i < (size_t)E * N * K / 8; i++) W.w.ptr<uint32_t>()[i] = rng();
      for (size_t i = 0; i < (size_t)E * N * K / 32; i++) W.s.ptr<uint8_t>()[i] = 120 + rng() % 8;
      for (int R : {1, 2, 6, 9}) {
        const int np = R * 6, xr = sh.xdiv == 1 ? np : R;
        BufRef x = g.alloc((size_t)xr * K * 2), ridx = g.alloc(np * 4), lhs = g.alloc(np * 4), y0 = g.alloc((size_t)np * N * 2),
               y1 = g.alloc((size_t)np * N * 2), plan = g.alloc(ds_xplan_ints(np) * 4), dummy = g.alloc(16);
        for (size_t i = 0; i < (size_t)xr * K; i++) x.ptr<uint16_t>()[i] = (uint16_t)(0x3c00 + (rng() & 0x3ff)) ^ (rng() & 0x8000);
        for (int r = 0; r < R; r++) {  // 6 distinct picks a row; rows share experts
          std::vector<int> ex(E); for (int i = 0; i < E; i++) ex[i] = i;
          std::shuffle(ex.begin(), ex.end(), rng);
          for (int j = 0; j < 6; j++) ridx.ptr<int>()[r * 6 + j] = ex[j];
        }
        for (int p = 0; p < np; p++) lhs.ptr<uint32_t>()[p] = p / sh.xdiv;
        BufRef y2 = g.alloc((size_t)np * N * 2), y3 = g.alloc((size_t)np * N * 2);
        double t[3] = {};
        for (int v = 0; v < 3; v++) {
          for (int rep = 0; rep < 2; rep++) {
            const int n = rep ? 20 : 1;
            id<MTLCommandBuffer> cb = [g.queue commandBuffer];
            Enc e(g, cb);
            for (int it = 0; it < n; it++) {
              if (v == 0) mx_gather_qmv(g, e, x, K, W, lhs, ridx, y0, np, dummy);
              else if (v == 1) { ds_xplan_run(e, ridx, plan, np); ds_xqmv_run(e, x, W, plan, y1, np, sh.xdiv); }
              else { ds_xplan_run(e, ridx, plan, np); ds_xqmv2_run(e, x, W, W, plan, y2, y3, np, sh.xdiv); }
            }
            e.end(); [cb commit]; [cb waitUntilCompleted];
            if (rep) t[v] = (cb.GPUEndTime - cb.GPUStartTime) / n * 1e6;
          }
        }
        size_t diff = 0;
        for (size_t i = 0; i < (size_t)np * N; i++)
          diff += (y0.ptr<uint16_t>()[i] != y1.ptr<uint16_t>()[i]) + (y0.ptr<uint16_t>()[i] != y2.ptr<uint16_t>()[i]) +
                  (y0.ptr<uint16_t>()[i] != y3.ptr<uint16_t>()[i]);
        fails += diff != 0;
        printf("%s N %d K %d rows %d (%d pairs): %zu outputs differ; gather %.1f us, xqmv %.1f us, xqmv2 (both halves) %.1f us\n",
               diff ? "FAIL" : "ok  ", N, K, R, np, diff, t[0], t[1], t[2]);
      }
    }
    printf("ds_xqmv_test: %d failures\n", fails);
    return fails != 0;
  }
}

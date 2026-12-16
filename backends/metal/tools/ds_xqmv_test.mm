// ds_xqmv_test [metallib]: ds_xqmv (each expert's weights once for all its pairs) against mxfp4_gather_qmv[_fast] (one
// GEMV per pair) on random MXFP4 experts: every pair's output must be bit-identical. Shapes: DeepSeek's gate/up
// (N 2304, K 5120: the fast kernel) and down (N 5120, K 2304: the tail path), with 1, 2, 6 and 9 rows of 6 picks from
// 16 experts (duplicates across rows). Also times both (GPU, 20 calls back to back).
// p20-ds (22 Nov): DS_XT_E experts (default 16), DS_XT_SHARE = the chance a pick repeats one of the previous row's (default:
// uniform picks), rows 1..9; ds_xqmv at the accumulator size ds_xmr(rows) (MR) and at 8 (old), both checked.
// ds-mac (15 Dec): argv[2] = a row list (e.g. 16,32,64) instead of 1..9; then also ds_xqmv at MR 2 and 4 (the plan caps a
// group at MR pairs, so an expert with more pairs takes several groups) and ds_xplan alone are timed.
#include <random>
#include "../src/dsv41_model.h"
int main(int argc, char** argv) {
  @autoreleasepool {
    Gpu g(argc > 1 ? argv[1] : "build/core.metallib");
    std::mt19937 rng(7);
    int fails = 0;
    struct Sh { int N, K, xdiv; };
    for (Sh sh : {Sh{2304, 5120, 6}, Sh{5120, 2304, 1}}) {
      const int E = knob::i(KN::DS_XT_E, 16), N = sh.N, K = sh.K;
      MxExperts W; W.E = E; W.N = N; W.K = K; W.bits = 4;
      W.w = g.alloc((size_t)E * N * K / 2); W.s = g.alloc((size_t)E * N * K / 32);
      for (size_t i = 0; i < (size_t)E * N * K / 8; i++) W.w.ptr<uint32_t>()[i] = rng();
      for (size_t i = 0; i < (size_t)E * N * K / 32; i++) W.s.ptr<uint8_t>()[i] = 120 + rng() % 8;
      const double share = knob::f(KN::DS_XT_SHARE, -1);
      std::vector<int> rows_list{1, 2, 3, 4, 5, 6, 9};
      if (argc > 2) { rows_list.clear(); for (const char* p = argv[2]; *p;) { rows_list.push_back(atoi(p)); while (*p && *p != ',') p++; if (*p) p++; } }
      for (int R : rows_list) {
        const int np = R * 6, xr = sh.xdiv == 1 ? np : R;
        BufRef x = g.alloc((size_t)xr * K * 2), ridx = g.alloc(np * 4), lhs = g.alloc(np * 4), y0 = g.alloc((size_t)np * N * 2),
               y1 = g.alloc((size_t)np * N * 2), plan = g.alloc(ds_xplan_ints(np) * 4), dummy = g.alloc(16);
        for (size_t i = 0; i < (size_t)xr * K; i++) x.ptr<uint16_t>()[i] = (uint16_t)(0x3c00 + (rng() & 0x3ff)) ^ (rng() & 0x8000);
        int uniq = 0;
        for (int r = 0; r < R; r++) {  // 6 distinct picks a row; rows share experts
          std::vector<int> ex(E); for (int i = 0; i < E; i++) ex[i] = i;
          std::shuffle(ex.begin(), ex.end(), rng);
          std::vector<int> row;
          for (int j = 0; j < 6; j++) {
            int c = -1;
            if (share >= 0 && r > 0 && std::uniform_real_distribution<double>(0, 1)(rng) < share) {
              const int q = ridx.ptr<int>()[(r - 1) * 6 + rng() % 6];
              if (std::find(row.begin(), row.end(), q) == row.end()) c = q;
            }
            for (int k = 0; c < 0; k++) if (std::find(row.begin(), row.end(), ex[k]) == row.end()) c = ex[k];
            row.push_back(c);
          }
          for (int j = 0; j < 6; j++) ridx.ptr<int>()[r * 6 + j] = row[j];
        }
        { std::vector<int> all(ridx.ptr<int>(), ridx.ptr<int>() + np); std::sort(all.begin(), all.end());
          uniq = (int)(std::unique(all.begin(), all.end()) - all.begin()); }
        const int mr = ds_xmr(R);
        for (int p = 0; p < np; p++) lhs.ptr<uint32_t>()[p] = p / sh.xdiv;
        BufRef y2 = g.alloc((size_t)np * N * 2), y3 = g.alloc((size_t)np * N * 2);
        BufRef y4 = g.alloc((size_t)np * N * 2), y5 = g.alloc((size_t)np * N * 2);
        double t[14] = {};
        BufRef y12 = g.alloc((size_t)np * N * 2), y13 = g.alloc((size_t)np * N * 2);
        BufRef y6 = g.alloc((size_t)np * N * 2), y7 = g.alloc((size_t)np * N * 2), y8 = g.alloc((size_t)np * N * 2),
               y9 = g.alloc((size_t)np * N * 2), y10 = g.alloc((size_t)np * N * 2), y11 = g.alloc((size_t)np * N * 2);
        for (int v = 0; v < 14; v++) {
          for (int rep = 0; rep < 2; rep++) {
            const int n = rep ? 20 : 1;
            id<MTLCommandBuffer> cb = [g.queue commandBuffer];
            Enc e(g, cb);
            for (int it = 0; it < n; it++) {
              if (v == 0) mx_gather_qmv(g, e, x, K, W, lhs, ridx, y0, np, dummy);
              else if (v == 1) { ds_xplan_run(e, ridx, plan, np, mr); ds_xqmv_run(e, x, W, plan, y1, np, sh.xdiv, mr); }
              else if (v == 2) { ds_xplan_run(e, ridx, plan, np, mr); ds_xqmv2_run(e, x, W, W, plan, y2, y3, np, sh.xdiv, mr); }
              else if (v == 3) { ds_xplan_run(e, ridx, plan, np); ds_xqmv_run(e, x, W, plan, y4, np, sh.xdiv); }
              else if (v == 4) { ds_xplan_run(e, ridx, plan, np); ds_xqmv2_run(e, x, W, W, plan, y5, y5, np, sh.xdiv); }
              else if (v == 5) { ds_xplan_run(e, ridx, plan, np, 2); ds_xqmv_run(e, x, W, plan, y6, np, sh.xdiv, 2); }
              else if (v == 6) { ds_xplan_run(e, ridx, plan, np, 4); ds_xqmv_run(e, x, W, plan, y7, np, sh.xdiv, 4); }
              else if (v == 7) ds_xplan_run(e, ridx, plan, np, mr);
              else if (v == 8) { ds_xplan_run(e, ridx, plan, np, mr); ds_xqmv_run(e, x, W, plan, y8, np, sh.xdiv, mr, 1); }
              else if (v == 9) { ds_xplan_run(e, ridx, plan, np, mr); ds_xqmv2_run(e, x, W, W, plan, y9, y10, np, sh.xdiv, mr, 1); }
              else if (v == 10) { ds_xplan_run(e, ridx, plan, np, 4); ds_xqmv_run(e, x, W, plan, y11, np, sh.xdiv, 4, 1); }
              else if (v == 11) { ds_xplan_run(e, ridx, plan, np, 2); ds_xqmv2_run(e, x, W, W, plan, y12, y13, np, sh.xdiv, 2, 1); }
              else if (v == 12) { ds_xplan_run(e, ridx, plan, np, 4); ds_xqmv2_run(e, x, W, W, plan, y12, y13, np, sh.xdiv, 4, 1); }
              else { ds_xplan_run(e, ridx, plan, np, 2); ds_xqmv2_run(e, x, W, W, plan, y12, y13, np, sh.xdiv, 2, 0); }
            }
            e.end(); [cb commit]; [cb waitUntilCompleted];
            if (rep) t[v] = (cb.GPUEndTime - cb.GPUStartTime) / n * 1e6;
          }
        }
        size_t diff = 0;
        for (size_t i = 0; i < (size_t)np * N; i++)
          diff += (y0.ptr<uint16_t>()[i] != y1.ptr<uint16_t>()[i]) + (y0.ptr<uint16_t>()[i] != y2.ptr<uint16_t>()[i]) +
                  (y0.ptr<uint16_t>()[i] != y3.ptr<uint16_t>()[i]) + (y0.ptr<uint16_t>()[i] != y4.ptr<uint16_t>()[i]) +
                  (y0.ptr<uint16_t>()[i] != y6.ptr<uint16_t>()[i]) + (y0.ptr<uint16_t>()[i] != y7.ptr<uint16_t>()[i]) +
                  (y0.ptr<uint16_t>()[i] != y8.ptr<uint16_t>()[i]) + (y0.ptr<uint16_t>()[i] != y9.ptr<uint16_t>()[i]) +
                  (y0.ptr<uint16_t>()[i] != y10.ptr<uint16_t>()[i]) + (y0.ptr<uint16_t>()[i] != y11.ptr<uint16_t>()[i]) +
                  (y0.ptr<uint16_t>()[i] != y12.ptr<uint16_t>()[i]) + (y0.ptr<uint16_t>()[i] != y13.ptr<uint16_t>()[i]);
        fails += diff != 0;
        printf("%s N %d K %d rows %d (%d pairs, %d experts): %zu outputs differ; gather %.1f us, xqmv m%d %.1f us (m8 %.1f), "
               "xqmv2 (both halves) %.1f us (m8 %.1f); xqmv m2 %.1f, m4 %.1f; xplan alone %.1f us; swapped grid: xqmv %.1f, xqmv2 %.1f, xqmv m4 %.1f, xqmv2 m2 %.1f, xqmv2 m4 %.1f; xqmv2 m2 unswapped %.1f\n",
               diff ? "FAIL" : "ok  ", N, K, R, np, uniq, diff, t[0], mr, t[1], t[3], t[2], t[4], t[5], t[6], t[7], t[8], t[9], t[10], t[11], t[12], t[13]);
      }
    }
    printf("ds_xqmv_test: %d failures\n", fails);
    return fails != 0;
  }
}

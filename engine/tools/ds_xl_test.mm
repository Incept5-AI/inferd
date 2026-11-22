// ds_xl_test [metallib]: ds_xl (kernels/model/dsv41_gqmv.metal: MLX's mxfp4 gather GEMV bodies, with only the
// threadgroup shape NSG and the weight / scale layout free) against MLX's mxfp4_gather_qmv[_fast] at DeepSeek V4.1's
// routed shapes: gate/up (N 2304, K 5120, fast) and down (N 5120, K 2304). E experts (DS_XL_E, default 64; use enough
// that the call's experts do not come from cache), R rows of 6 distinct picks. Every output must be bit-identical to
// MLX for every variant. Times each: GPU time of NC calls in one command buffer (each with fresh picks), best of 5.
// PF 1: the next k-block's weights and scales loaded before this block's arithmetic (MLX's runtime k loop kept).
// Tile-major copies (WT / ST) are made on the CPU here; the model would repack at load.
#include <random>
#include "../src/dsv41_model.h"

int main(int argc, char** argv) {
  @autoreleasepool {
    Gpu g(argc > 1 ? argv[1] : "build/core.metallib");
    std::mt19937 rng(11);
    int fails = 0;
    const int E = getenv("DS_XL_E") ? atoi(getenv("DS_XL_E")) : 64, NC = getenv("DS_XL_NC") ? atoi(getenv("DS_XL_NC")) : 40;
    struct Sh { int N, K; bool fast; };
    for (Sh sh : {Sh{2304, 5120, true}, Sh{5120, 2304, false}}) {
      const int N = sh.N, K = sh.K, BS = sh.fast ? 512 : 256, Kw = K / 2, Kg = K / 32;
      const size_t wb = (size_t)E * N * Kw, sb = (size_t)E * N * Kg;
      BufRef w = g.alloc(wb), s = g.alloc(sb), wt = g.alloc(wb), st = g.alloc(sb);
      for (size_t i = 0; i < wb / 4; i++) w.ptr<uint32_t>()[i] = rng();
      for (size_t i = 0; i < sb; i++) s.ptr<uint8_t>()[i] = 116 + rng() % 14;
      {  // tile-major per 4 rows: row 4t + r, block b -> the 4 rows' chunks of block b adjacent
        const int cw = BS / 2, cs = BS / 32, nb = K / BS;
        for (size_t e = 0; e < (size_t)E; e++)
          for (int t = 0; t < N / 4; t++)
            for (int r = 0; r < 4; r++)
              for (int b = 0; b < nb; b++) {
                const size_t row = e * N + 4 * t + r;
                memcpy(wt.ptr<uint8_t>() + (e * N + 4 * t) * Kw + (size_t)b * 4 * cw + r * cw, w.ptr<uint8_t>() + row * Kw + (size_t)b * cw, cw);
                memcpy(st.ptr<uint8_t>() + (e * N + 4 * t) * Kg + (size_t)b * 4 * cs + r * cs, s.ptr<uint8_t>() + row * Kg + (size_t)b * cs, cs);
              }
      }
      for (int R : {1, 4}) {
        const int np = R * 6, xr = sh.fast ? R : np;
        BufRef x = g.alloc((size_t)xr * K * 2), lhs = g.alloc(np * 4), y0 = g.alloc((size_t)np * N * 2), y1 = g.alloc((size_t)np * N * 2);
        std::vector<BufRef> rh(NC);
        for (size_t i = 0; i < (size_t)xr * K; i++) x.ptr<uint16_t>()[i] = (uint16_t)(0x3c00 + (rng() & 0x3ff)) ^ (rng() & 0x8000) ^ ((rng() & 7) << 7);
        for (int p = 0; p < np; p++) lhs.ptr<uint32_t>()[p] = sh.fast ? p / 6 : p;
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
          const int one = 1, xshape[3] = {xr, 1, K}, wshape[3] = {E, N, K}, bshape[1] = {np};
          const int64_t xstr[1] = {K}, wstr[1] = {(int64_t)N * K * 4 / 32}, sstr[1] = {(int64_t)N * K / 32}, l1[1] = {1};
          e.k(name).buf(0, w).buf(1, s).buf(2, x).buf(3, x).buf(4, lhs).buf(5, rhs).buf(6, y).args(7, K).args(8, N).args(9, one)
              .args(10, xshape).args(11, xstr).args(12, one).args(13, wshape).args(14, wstr).args(15, sstr).args(16, one)
              .args(17, bshape).args(18, l1).args(19, l1);
          e.groups(MTLSizeMake(1, (N + 7) / 8, np), MTLSizeMake(32, 2, 1));
        };
        auto mine = [&](Enc& e, const BufRef& rhs, const BufRef& y, int nsg, int wtl, int stl, int pf) {
          char name[64];
          snprintf(name, sizeof name, "ds_xl_s%d_w%d_s%d_f%d_p%d", nsg, wtl, stl, sh.fast ? 1 : 0, pf);
          const int64_t ldx = K;
          e.k(name).buf(0, wtl ? wt : w).buf(1, stl ? st : s).buf(2, x).buf(3, lhs).buf(4, rhs).buf(5, y).args(6, K).args(7, N).args(8, ldx);
          e.groups(MTLSizeMake(1, N / (4 * nsg), np), MTLSizeMake(32, nsg, 1));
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
        auto run1 = [&](auto&& f) {
          id<MTLCommandBuffer> cb = [g.queue commandBuffer];
          Enc e(g, cb);
          f(e);
          e.end(); [cb commit]; [cb waitUntilCompleted];
        };
        run1([&](Enc& e) { mlx(e, rh[0], y0); });
        const double tm = timeit([&](Enc& e, const BufRef& r) { mlx(e, r, y1); });
        const double mb = (double)np * N * K * (0.5 + 1.0 / 32) / 1e6;  // bytes a call (distinct picks within a row)
        printf("E %d N %d K %d rows %d: mlx %.1f us (%.0f GB/s)\n", E, N, K, R, tm, mb / tm * 1e3);
        for (int pf : {0, 1})
        for (int nsg : {2, 4, 8})
          for (int wtl : {0, 1})
            for (int stl : {0, 1}) {
              size_t diff = 0;
              for (int c : {0, 1, 2}) {
                run1([&](Enc& e) { mlx(e, rh[c], y0); });
                memset(y1.ptr<uint8_t>(), 0xFF, (size_t)np * N * 2);
                run1([&](Enc& e) { mine(e, rh[c], y1, nsg, wtl, stl, pf); });
                for (size_t i = 0; i < (size_t)np * N; i++) diff += y0.ptr<uint16_t>()[i] != y1.ptr<uint16_t>()[i];
              }
              fails += diff != 0;
              const double t = timeit([&](Enc& e, const BufRef& r) { mine(e, r, y1, nsg, wtl, stl, pf); });
              printf("  p%d s%d w%d s%d: %.1f us (%.0f GB/s, x%.3f)%s\n", pf, nsg, wtl, stl, t, mb / t * 1e3, tm / t, diff ? " DIFF" : "");
              if (diff) printf("    [%zu outputs differ]\n", diff);
            }
      }
    }
    printf("ds_xl_test: %d variant/shape cells differ from MLX\n", fails);
    return fails ? 1 : 0;
  }
}

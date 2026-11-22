// P19t scratch: g5b_part2 + g5b_fin1k2 vs g5b_part + g5b_fin1k, bytes (X, xn, post, comb) on wide-range random
// inputs (modes 0/1/2, fn fp32 and bf16, R = 1 and 8), then timing of 90-boundary chains in one command buffer and an
// empty-dispatch floor (g5b_part2 at grid 0 is not allowed, so a 1-thread g5_rmsnorm stands in: see output).
//   build/zz_g5b_v2 [trials=40]
#include <random>
#include "../src/glm5f_eng.h"
static uint16_t tobf(float f) { uint32_t v; memcpy(&v, &f, 4); return (uint16_t)((v + 0x7fff + ((v >> 16) & 1)) >> 16); }
int main(int argc, char** argv) {
  @autoreleasepool {
    const int trials = argc > 1 ? atoi(argv[1]) : 40, D = 4096, W = 4 * D, K = 8, NB = 90;
    Gpu g("build/core.metallib");
    std::mt19937 rng(23);
    std::normal_distribution<float> nd(0.f, 1.f);
    auto al = [&](size_t b) { BufRef x(g.alloc(b)); memset(x.ptr<char>(), 0, b); return x; };
    auto run = [&](const std::function<void(Enc&)>& f) {
      id<MTLCommandBuffer> cb = [g.queue commandBuffer]; Enc e(g, cb); f(e); e.end(); [cb commit]; [cb waitUntilCompleted];
      return (cb.GPUEndTime - cb.GPUStartTime) * 1e3; };
    const int RM = 8;
    BufRef X[2] = {al((size_t)RM * W * 2), al((size_t)RM * W * 2)}, Xs = al((size_t)RM * W * 2);
    BufRef r = al((size_t)RM * D * 2), y = al((size_t)RM * K * D * 2), ysh = al((size_t)RM * D * 2), nw = al(D * 2);
    BufRef fn = al((size_t)24 * W * 4), fnh = al((size_t)24 * W * 2), base = al(24 * 4), scale = al(16), rw = al(RM * K * 4);
    BufRef post[2] = {al(RM * 16), al(RM * 16)}, comb[2] = {al(RM * 64), al(RM * 64)}, ps = al(RM * 16), cmb = al(RM * 64);
    BufRef part[2] = {al((size_t)RM * 16 * 25 * 4), al((size_t)RM * 128 * 25 * 4)}, xn[2] = {al((size_t)RM * D * 2), al((size_t)RM * D * 2)};
    auto bfill = [&](BufRef& b, size_t n, float sc) { for (size_t i = 0; i < n; i++) b.ptr<uint16_t>()[i] = tobf(nd(rng) * sc); };
    size_t diff = 0, cases = 0;
    for (int tr = 0; tr < trials; tr++) {
      const float sc = std::pow(10.f, std::uniform_real_distribution<float>(-2, 2)(rng));
      bfill(Xs, (size_t)RM * W, sc); bfill(r, (size_t)RM * D, sc); bfill(y, (size_t)RM * K * D, sc); bfill(ysh, (size_t)RM * D, sc);
      bfill(nw, D, 0.3f);
      for (size_t i = 0; i < (size_t)24 * W; i++) { uint16_t h = tobf(nd(rng) * 0.01f); fnh.ptr<uint16_t>()[i] = h; uint32_t u = (uint32_t)h << 16; memcpy(fn.ptr<float>() + i, &u, 4); }
      for (int i = 0; i < 24; i++) base.ptr<float>()[i] = nd(rng);
      for (int i = 0; i < 3; i++) scale.ptr<float>()[i] = 1.f + 0.3f * nd(rng);
      for (int i = 0; i < RM * K; i++) rw.ptr<float>()[i] = 0.3f + 0.1f * nd(rng);
      for (int i = 0; i < RM * 4; i++) ps.ptr<float>()[i] = 1.f + 0.3f * nd(rng);
      for (int i = 0; i < RM * 16; i++) cmb.ptr<float>()[i] = 0.25f + 0.05f * nd(rng);
      for (int mode = 0; mode < 3; mode++) for (int h = 0; h < 2; h++) for (int R : {1, 8}) {
        for (int v = 0; v < 2; v++) {
          memcpy(X[v].ptr<char>(), Xs.ptr<char>(), (size_t)RM * W * 2);
          memcpy(post[v].ptr<char>(), ps.ptr<char>(), RM * 16); memcpy(comb[v].ptr<char>(), cmb.ptr<char>(), RM * 64);
          run([&](Enc& e) {
            struct { int R, D, n; float eps, neps; int pad; } a{R, D, 20, 1e-6f, 1e-5f, 0};
            char nm[24]; snprintf(nm, sizeof nm, "g5b_part%s%d%s", v ? "2" : "", mode, h ? "h" : "");
            e.k(nm).buf(0, X[v]).buf(1, h ? fnh : fn).buf(2, part[v]).buf(3, r).buf(4, y).buf(5, ysh).buf(6, rw).buf(7, post[v]).buf(8, comb[v]).args(9, a);
            e.groups(S3(v ? 128 : 16, R), S3(v ? 128 : 256));
            e.k(v ? "g5b_fin1k2" : "g5b_fin1k").buf(0, X[v]).buf(1, part[v]).buf(2, base).buf(3, scale).buf(4, nw).buf(5, xn[v]).buf(6, post[v]).buf(7, comb[v]).args(8, a);
            e.groups(S3(R), S3(1024));
          });
        }
        cases++;
        const bool d = memcmp(X[0].ptr<char>(), X[1].ptr<char>(), (size_t)R * W * 2) || memcmp(xn[0].ptr<char>(), xn[1].ptr<char>(), (size_t)R * D * 2) ||
                       memcmp(post[0].ptr<char>(), post[1].ptr<char>(), R * 16) || memcmp(comb[0].ptr<char>(), comb[1].ptr<char>(), R * 64);
        if (d && diff < 5) printf("DIFF trial %d mode %d h %d R %d\n", tr, mode, h, R);
        diff += d;
      }
    }
    printf("g5b_part2 + g5b_fin1k2 vs g5b_part + g5b_fin1k: %zu cases, %zu differ\n", cases, diff);
    std::vector<BufRef> fns; for (int b = 0; b < NB; b++) { BufRef f = al((size_t)24 * W * 2); memcpy(f.ptr<char>(), fnh.ptr<char>(), (size_t)24 * W * 2); fns.push_back(f); }
    for (int R : {1, 8}) for (int mode : {1, 2}) {
      double best[6] = {1e9, 1e9, 1e9, 1e9, 1e9, 1e9};
      for (int rep = 0; rep < 7; rep++) for (int v = 0; v < 6; v++) {
        // v: 0 part+fin1k, 1 part2+fin1k2, 2 part alone, 3 part2 alone, 4 fin1k2 alone, 5 a tiny dispatch (floor)
        best[v] = std::min(best[v], run([&](Enc& e) { for (int b = 0; b < NB; b++) {
          struct { int R, D, n; float eps, neps; int pad; } a{R, D, 20, 1e-6f, 1e-5f, 0};
          const bool two = v == 1 || v == 3 || v == 4;
          char nm[24]; snprintf(nm, sizeof nm, "g5b_part%s%dh", two ? "2" : "", mode);
          if (v <= 3) {
            e.k(nm).buf(0, X[two]).buf(1, fns[b]).buf(2, part[two]).buf(3, r).buf(4, y).buf(5, ysh).buf(6, rw).buf(7, post[two]).buf(8, comb[two]).args(9, a);
            e.groups(S3(two ? 128 : 16, R), S3(two ? 128 : 256));
          }
          if (v == 0 || v == 1 || v == 4) {
            e.k(two ? "g5b_fin1k2" : "g5b_fin1k").buf(0, X[two]).buf(1, part[two]).buf(2, base).buf(3, scale).buf(4, nw).buf(5, xn[two]).buf(6, post[two]).buf(7, comb[two]).args(8, a);
            e.groups(S3(R), S3(1024));
          }
          if (v == 5) { G5Args na{1, 32, 0, 0, 32, 1e-6f}; e.k("g5_rmsnorm").buf(0, xn[0]).buf(1, nw).buf(2, xn[1]).args(3, na); e.groups(S3(1), S3(32)); }
        } }));
      }
      printf("R=%d mode %d (us a boundary, best of 7 x %d): part+fin1k %.1f | part2+fin1k2 %.1f | part %.1f part2 %.1f fin1k2 %.1f | tiny dispatch %.1f\n",
             R, mode, NB, best[0] * 1e3 / NB, best[1] * 1e3 / NB, best[2] * 1e3 / NB, best[3] * 1e3 / NB, best[4] * 1e3 / NB, best[5] * 1e3 / NB);
    }
    return diff ? 1 : 0;
  }
}

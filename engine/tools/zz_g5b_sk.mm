// P19u scratch: g5b_part2 + g5b_fin1k4 (one launch, a Sinkhorn threadgroup a row; serial) and g5b_part2 + g5b_fin1k3 +
// g5b_sk2 (sk2 without a barrier, overlapping the next dispatch on a concurrent encoder) vs g5b_part2 + g5b_fin1k2, bytes (X, xn, post, comb) on wide-range random inputs (modes
// 0/1/2, fn fp32 and bf16, R = 1 and 8); then 90-boundary chains, each followed by a stand-in "next kernel" (g5_rmsnorm
// over NX rows), timed serial vs concurrent (and the concurrent encoder without the split, to price the encoder).
//   build/zz_g5b_sk [trials=40]
#include <random>
#include "../src/glm5f_eng.h"
static uint16_t tobf(float f) { uint32_t v; memcpy(&v, &f, 4); return (uint16_t)((v + 0x7fff + ((v >> 16) & 1)) >> 16); }
int main(int argc, char** argv) {
  @autoreleasepool {
    const int trials = argc > 1 ? atoi(argv[1]) : 40, D = 4096, W = 4 * D, K = 8, NB = 90, NXM = 2048;
    Gpu g("build/core.metallib");
    std::mt19937 rng(29);
    std::normal_distribution<float> nd(0.f, 1.f);
    auto al = [&](size_t b) { BufRef x(g.alloc(b)); memset(x.ptr<char>(), 0, b); return x; };
    auto run = [&](bool conc, const std::function<void(Enc&)>& f) {
      id<MTLCommandBuffer> cb = [g.queue commandBuffer]; Enc e(g, cb, conc); f(e); e.end(); [cb commit]; [cb waitUntilCompleted];
      return (cb.GPUEndTime - cb.GPUStartTime) * 1e3; };
    const int RM = 8;
    BufRef X[3] = {al((size_t)RM * W * 2), al((size_t)RM * W * 2), al((size_t)RM * W * 2)}, Xs = al((size_t)RM * W * 2);
    BufRef r = al((size_t)RM * D * 2), y = al((size_t)RM * K * D * 2), ysh = al((size_t)RM * D * 2), nw = al(D * 2);
    BufRef fn = al((size_t)24 * W * 4), fnh = al((size_t)24 * W * 2), base = al(24 * 4), scale = al(16), rw = al(RM * K * 4);
    BufRef post[3] = {al(RM * 16), al(RM * 16), al(RM * 16)}, comb[3] = {al(RM * 64), al(RM * 64), al(RM * 64)}, ps = al(RM * 16), cmb = al(RM * 64);
    BufRef part[3] = {al((size_t)RM * 128 * 25 * 4), al((size_t)RM * 128 * 25 * 4), al((size_t)RM * 128 * 25 * 4)}, xn[3] = {al((size_t)RM * D * 2), al((size_t)RM * D * 2), al((size_t)RM * D * 2)};
    BufRef nxi = al((size_t)NXM * D * 2), nxo = al((size_t)NXM * D * 2);
    auto bfill = [&](BufRef& b, size_t n, float sc) { for (size_t i = 0; i < n; i++) b.ptr<uint16_t>()[i] = tobf(nd(rng) * sc); };
    bfill(nxi, (size_t)NXM * D, 1.f);
    struct A { int R, D, n; float eps, neps; int pad; };
    // one boundary; v = 0: fin1k2; v = 1: fin1k3 + sk2 (no barrier); v = 2: fin1k4 (grid R x 2); then the stand-in next kernel over nx rows
    auto bd = [&](Enc& e, int v, int mode, bool h, int R, const BufRef& f, int nx) {
      const A a{R, D, 20, 1e-6f, 1e-5f, 0};
      char nm[24]; snprintf(nm, sizeof nm, "g5b_part2%d%s", mode, h ? "h" : "");
      e.k(nm).buf(0, X[v]).buf(1, f).buf(2, part[v]).buf(3, r).buf(4, y).buf(5, ysh).buf(6, rw).buf(7, post[v]).buf(8, comb[v]).args(9, a);
      e.groups(S3(128, R), S3(128));
      e.k(v == 2 ? "g5b_fin1k4" : v ? "g5b_fin1k3" : "g5b_fin1k2").buf(0, X[v]).buf(1, part[v]).buf(2, base).buf(3, scale).buf(4, nw).buf(5, xn[v]).buf(6, post[v]).buf(7, comb[v]).args(8, a);
      e.groups(S3(R, v == 2 ? 2 : 1), S3(1024));
      if (v == 1) {
        e.autobar = false;
        e.k("g5b_sk2").buf(1, part[v]).buf(2, base).buf(3, scale).buf(7, comb[v]).args(8, a);
        e.groups(S3(R), S3(416));
        e.autobar = true;
      }
      if (nx) { G5Args na{nx, D, 0, 0, D, 1e-6f}; e.k("g5_rmsnorm").buf(0, nxi).buf(1, nw).buf(2, nxo).args(3, na); e.groups(S3(nx), S3(256)); }
    };
    size_t diff = 0, cases = 0;
    for (int tr = 0; tr < trials; tr++) {
      const float sc = std::pow(10.f, std::uniform_real_distribution<float>(-2, 2)(rng));
      bfill(Xs, (size_t)RM * W, sc); bfill(r, (size_t)RM * D, sc); bfill(y, (size_t)RM * K * D, sc); bfill(ysh, (size_t)RM * D, sc);
      bfill(nw, D, 0.3f);
      for (size_t i = 0; i < (size_t)24 * W; i++) { uint16_t h = tobf(nd(rng) * 0.01f); fnh.ptr<uint16_t>()[i] = h; uint32_t u = (uint32_t)h << 16; memcpy(fn.ptr<float>() + i, &u, 4); }
      for (int i = 0; i < 24; i++) base.ptr<float>()[i] = nd(rng) * (tr % 4 == 3 ? 6.f : 1.f);  // some peaked Sinkhorn inputs
      for (int i = 0; i < 3; i++) scale.ptr<float>()[i] = 1.f + 0.3f * nd(rng);
      for (int i = 0; i < RM * K; i++) rw.ptr<float>()[i] = 0.3f + 0.1f * nd(rng);
      for (int i = 0; i < RM * 4; i++) ps.ptr<float>()[i] = 1.f + 0.3f * nd(rng);
      for (int i = 0; i < RM * 16; i++) cmb.ptr<float>()[i] = 0.25f + 0.05f * nd(rng);
      for (int mode = 0; mode < 3; mode++) for (int h = 0; h < 2; h++) for (int R : {1, 8}) {
        for (int v = 0; v < 3; v++) {
          memcpy(X[v].ptr<char>(), Xs.ptr<char>(), (size_t)RM * W * 2);
          memcpy(post[v].ptr<char>(), ps.ptr<char>(), RM * 16); memcpy(comb[v].ptr<char>(), cmb.ptr<char>(), RM * 64);
          run(v == 1, [&](Enc& e) { bd(e, v, mode, h, R, h ? fnh : fn, 64); });
        }
        cases++;
        bool d = false;
        for (int v = 1; v < 3; v++)
          d = d || memcmp(X[0].ptr<char>(), X[v].ptr<char>(), (size_t)R * W * 2) || memcmp(xn[0].ptr<char>(), xn[v].ptr<char>(), (size_t)R * D * 2) ||
              memcmp(post[0].ptr<char>(), post[v].ptr<char>(), R * 16) || memcmp(comb[0].ptr<char>(), comb[v].ptr<char>(), R * 64);
        if (d && diff < 5) printf("DIFF trial %d mode %d h %d R %d\n", tr, mode, h, R);
        diff += d;
      }
    }
    printf("g5b_fin1k4 (serial) and g5b_fin1k3 + g5b_sk2 (concurrent) vs g5b_fin1k2 (serial): %zu cases, %zu differ\n", cases, diff);
    std::vector<BufRef> fns; for (int b = 0; b < NB; b++) { BufRef f = al((size_t)24 * W * 2); memcpy(f.ptr<char>(), fnh.ptr<char>(), (size_t)24 * W * 2); fns.push_back(f); }
    for (int R : {1, 8}) for (int nx : {0, 64, 512, 2048}) {
      double best[5] = {1e9, 1e9, 1e9, 1e9, 1e9};
      // v: 0 serial fin1k2, 1 concurrent fin1k2 (encoder price), 2 concurrent fin1k3 + sk2, 3 next kernel alone (serial),
      // 4 serial fin1k4
      for (int rep = 0; rep < 7; rep++) for (int v = 0; v < 5; v++)
        best[v] = std::min(best[v], run(v == 1 || v == 2, [&](Enc& e) { for (int b = 0; b < NB; b++) {
          if (v == 3) { if (nx) { G5Args na{nx, D, 0, 0, D, 1e-6f}; e.k("g5_rmsnorm").buf(0, nxi).buf(1, nw).buf(2, nxo).args(3, na); e.groups(S3(nx), S3(256)); } }
          else bd(e, v == 4 ? 2 : v == 2 ? 1 : 0, 2, true, R, fns[b], nx);
        } }));
      printf("R=%d next=rmsnorm x %4d rows (us a boundary + next, best of 7 x %d): serial %.2f | fin1k4 %.2f | conc %.2f | conc+sk2 %.2f | next alone %.2f\n",
             R, nx, NB, best[0] * 1e3 / NB, best[4] * 1e3 / NB, best[1] * 1e3 / NB, best[2] * 1e3 / NB, best[3] * 1e3 / NB);
    }
    return diff ? 1 : 0;
  }
}

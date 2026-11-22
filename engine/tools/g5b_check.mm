// g5b_check: the P19e mHC boundary kernels (kernels/model/g5_mhc.metal) against the chain they replace, on synthetic
// values: g5_hc_expand (MODE 1) or m1_comb_hcx_g5 (MODE 2) -> g5_hcp_part -> g5_hcp_fin -> g5_rmsnorm. Reports the
// largest bf16 ulp distance of X and xn, the largest abs difference of post / comb, and a two-run byte check.
//   build/g5b_check [R=8]
#include <random>
#include "../src/glm5f_eng.h"

static float bf(uint16_t u) { uint32_t v = (uint32_t)u << 16; float f; memcpy(&f, &v, 4); return f; }
static uint16_t tobf(float f) { uint32_t v; memcpy(&v, &f, 4); return (uint16_t)((v + 0x7fff + ((v >> 16) & 1)) >> 16); }
static int ulp(uint16_t a, uint16_t b) {
  auto key = [](uint16_t u) { return (u & 0x8000) ? -(int)(u & 0x7fff) : (int)u; };
  return std::abs(key(a) - key(b));
}

int main(int argc, char** argv) {
  @autoreleasepool {
    const int R = argc > 1 ? atoi(argv[1]) : 8, D = 4096, W = 4 * D, K = 8, n = 20;
    const float eps = 1e-6f;
    Gpu g("build/core.metallib");
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.f, 1.f);
    auto bfbuf = [&](size_t cnt, float sc) {
      BufRef b(g.alloc(cnt * 2));
      for (size_t i = 0; i < cnt; i++) b.ptr<uint16_t>()[i] = tobf(nd(rng) * sc);
      return b;
    };
    auto fbuf = [&](size_t cnt, float sc, float off = 0.f) {
      BufRef b(g.alloc(cnt * 4));
      for (size_t i = 0; i < cnt; i++) b.ptr<float>()[i] = off + nd(rng) * sc;
      return b;
    };
    BufRef X0 = bfbuf((size_t)R * W, 1.f), r = bfbuf((size_t)R * D, 1.f), y = bfbuf((size_t)R * K * D, 0.5f),
           ysh = bfbuf((size_t)R * D, 0.5f), nw = bfbuf(D, 0.3f);
    BufRef fn = fbuf((size_t)24 * W, 0.01f), base = fbuf(24, 0.5f), scale = fbuf(3, 0.2f, 1.f), rw = fbuf((size_t)R * K, 0.1f, 0.3f);
    BufRef post0 = fbuf((size_t)R * 4, 0.3f, 1.f), comb0(g.alloc((size_t)R * 64));
    for (int t = 0; t < R; t++)
      for (int i = 0; i < 16; i++) comb0.ptr<float>()[t * 16 + i] = 0.25f + 0.05f * nd(rng);
    auto copy = [&](const BufRef& s, size_t bytes) { BufRef d(g.alloc(bytes)); memcpy(d.ptr<char>(), s.ptr<char>(), bytes); return d; };
    auto run = [&](const std::function<void(Enc&)>& f) {
      id<MTLCommandBuffer> cb = [g.queue commandBuffer];
      Enc e(g, cb);
      f(e);
      e.end();
      [cb commit];
      [cb waitUntilCompleted];
      if (cb.error) { fprintf(stderr, "GPU error\n"); exit(1); }
    };
    int fails = 0;
    for (int mode = 0; mode <= 2; mode++) {
      // old chain
      BufRef Xa = copy(X0, (size_t)R * W * 2), pa = copy(post0, R * 16), ca = copy(comb0, R * 64);
      BufRef part(g.alloc((size_t)R * 16 * 25 * 4)), xc(g.alloc((size_t)R * D * 2)), xna(g.alloc((size_t)R * D * 2));
      run([&](Enc& e) {
        if (mode == 1) {
          G5Args a{R, D, 0, 0, 0, 0};
          e.k("g5_hc_expand").buf(0, Xa).buf(1, r).buf(2, pa).buf(3, ca).args(4, a);
          e.threads(S3(D, R), S3(256));
        } else if (mode == 2) {
          struct { int R, D; } a{R, D};
          e.k("m1_comb_hcx_g5").buf(0, Xa).buf(1, y).buf(2, ysh).buf(3, rw).buf(4, pa).buf(5, ca).args(6, a);
          e.threads(S3(D, R), S3(256));
        }
        G5Args a{R, D, 0, n, 0, eps};
        e.k("g5_hcp_part").buf(0, Xa).buf(1, fn).buf(2, part).args(3, a);
        e.groups(S3(16, R), S3(256));
        e.k("g5_hcp_fin").buf(0, Xa).buf(1, part).buf(2, base).buf(3, scale).buf(4, xc).buf(5, pa).buf(6, ca).args(7, a);
        e.groups(S3(R), S3(256));
        G5Args na{R, D, 0, 0, D, eps};
        e.k("g5_rmsnorm").buf(0, xc).buf(1, nw).buf(2, xna).args(3, na);
        e.groups(S3(R), S3(256));
      });
      // new, twice
      BufRef xnb[2], Xb[2], pb[2], cbb[2];
      for (int k = 0; k < 2; k++) {
        Xb[k] = copy(X0, (size_t)R * W * 2), pb[k] = copy(post0, R * 16), cbb[k] = copy(comb0, R * 64);
        xnb[k] = BufRef(g.alloc((size_t)R * D * 2));
        BufRef part2(g.alloc((size_t)R * 16 * 25 * 4));
        run([&](Enc& e) {
          struct { int R, D, n; float eps, neps; int pad; } a{R, D, n, eps, eps, 0};
          char nm[16];
          snprintf(nm, sizeof nm, "g5b_part%d", mode);
          e.k(nm).buf(0, Xb[k]).buf(1, fn).buf(2, part2).buf(3, r).buf(4, y).buf(5, ysh).buf(6, rw).buf(7, pb[k])
              .buf(8, cbb[k]).args(9, a);
          e.groups(S3(16, R), S3(256));
          e.k("g5b_fin").buf(0, Xb[k]).buf(1, part2).buf(2, base).buf(3, scale).buf(4, nw).buf(5, xnb[k]).buf(6, pb[k])
              .buf(7, cbb[k]).args(8, a);
          e.groups(S3(R), S3(256));
        });
      }
      int ux = 0, un = 0;
      size_t nx = 0, nn = 0;
      for (size_t i = 0; i < (size_t)R * W; i++) { const int u = ulp(Xa.ptr<uint16_t>()[i], Xb[0].ptr<uint16_t>()[i]); ux = std::max(ux, u); nx += u > 0; }
      for (size_t i = 0; i < (size_t)R * D; i++) { const int u = ulp(xna.ptr<uint16_t>()[i], xnb[0].ptr<uint16_t>()[i]); un = std::max(un, u); nn += u > 0; }
      float dp = 0, dc = 0;
      for (int i = 0; i < R * 4; i++) dp = std::max(dp, std::fabs(pa.ptr<float>()[i] - pb[0].ptr<float>()[i]));
      for (int i = 0; i < R * 16; i++) dc = std::max(dc, std::fabs(ca.ptr<float>()[i] - cbb[0].ptr<float>()[i]));
      const bool det = !memcmp(Xb[0].ptr<char>(), Xb[1].ptr<char>(), (size_t)R * W * 2) &&
                       !memcmp(xnb[0].ptr<char>(), xnb[1].ptr<char>(), (size_t)R * D * 2) &&
                       !memcmp(pb[0].ptr<char>(), pb[1].ptr<char>(), R * 16) && !memcmp(cbb[0].ptr<char>(), cbb[1].ptr<char>(), R * 64);
      // batch invariance: row 0 alone
      BufRef X1 = copy(X0, (size_t)W * 2), p1 = copy(post0, 16), c1 = copy(comb0, 64), xn1(g.alloc((size_t)D * 2)),
             part1(g.alloc(16 * 25 * 4));
      run([&](Enc& e) {
        struct { int R, D, n; float eps, neps; int pad; } a{1, D, n, eps, eps, 0};
        char nm[16];
        snprintf(nm, sizeof nm, "g5b_part%d", mode);
        e.k(nm).buf(0, X1).buf(1, fn).buf(2, part1).buf(3, r).buf(4, y).buf(5, ysh).buf(6, rw).buf(7, p1).buf(8, c1).args(9, a);
        e.groups(S3(16, 1), S3(256));
        e.k("g5b_fin").buf(0, X1).buf(1, part1).buf(2, base).buf(3, scale).buf(4, nw).buf(5, xn1).buf(6, p1).buf(7, c1).args(8, a);
        e.groups(S3(1), S3(256));
      });
      const bool inv = !memcmp(xn1.ptr<char>(), xnb[0].ptr<char>(), (size_t)D * 2) && !memcmp(X1.ptr<char>(), Xb[0].ptr<char>(), (size_t)W * 2);
      const bool ok = ux <= 1 && un <= 2 && dp < 1e-4f && dc < 1e-4f && det && inv;
      fails += !ok;
      printf("mode %d R %d: X max ulp %d (%zu differ) | xn max ulp %d (%zu differ) | post max abs %.2e | comb max abs %.2e | det %s | inv %s | %s\n",
             mode, R, ux, nx, un, nn, dp, dc, det ? "yes" : "NO", inv ? "yes" : "NO", ok ? "ok" : "FAIL");
    }
    return fails ? 1 : 0;
  }
}

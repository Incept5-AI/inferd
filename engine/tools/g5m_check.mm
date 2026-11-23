// g5m_check: the indexer pool gate GEMV (g5_mm_raw, [R][D] x [128][D]^T) against its lane-major forms on synthetic
// values: g5_mm_raw_lm (G5_IGATE_LM=1) and g5_mm_raw_lm2 / lm4 (2 / 4 gate rows a simdgroup). Every output must have
// g5_mm_raw's bits. Timing: each kernel x 45 launches a command buffer (one per layer), R = 1 / 8 / 16 / 64 rows
// (laptop numbers: relative only).   build/g5m_check [D=4096]
#include <chrono>
#include <random>
#include "../src/glm5f_eng.h"

static uint16_t tobf(float f) { uint32_t v; memcpy(&v, &f, 4); return (uint16_t)((v + 0x7fff + ((v >> 16) & 1)) >> 16); }

int main(int argc, char** argv) {
  @autoreleasepool {
    const int D = argc > 1 ? atoi(argv[1]) : 4096, H = 128, L = 45, Rmax = 64;
    Gpu g("build/core.metallib");
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.f, 1.f);
    BufRef x(g.alloc((size_t)Rmax * D * 2)), out0(g.alloc((size_t)Rmax * H * 2)), out1(g.alloc((size_t)Rmax * H * 2));
    for (size_t i = 0; i < (size_t)Rmax * D; i++) x.ptr<uint16_t>()[i] = tobf(nd(rng) * 1.5f);
    std::vector<BufRef> W, Wl;  // one gate a layer (timing walks distinct weights, like the engine)
    for (int l = 0; l < L; l++) {
      W.emplace_back(g.alloc((size_t)H * D * 2));
      for (size_t i = 0; i < (size_t)H * D; i++) W.back().ptr<uint16_t>()[i] = tobf(nd(rng) * 0.02f);
      Wl.emplace_back(g.alloc((size_t)H * D * 2));
      memcpy(Wl.back().ptr<char>(), W.back().ptr<char>(), (size_t)H * D * 2);
      g5_lane_major(Wl.back(), H, D);
    }
    auto run = [&](const char* k, int nj, bool lm, int R, BufRef& out, int layers) {
      id<MTLCommandBuffer> cb = [g.queue commandBuffer];
      Enc e(g, cb);
      for (int l = 0; l < layers; l++) {
        G5Args a{R, D, H, 0, 0, 0};
        e.k(k).buf(0, x).buf(1, lm ? Wl[l] : W[l]).buf(2, out).args(3, a);
        e.groups(S3(H / nj, R), S3(32));
      }
      e.end();
      const auto t0 = std::chrono::steady_clock::now();
      [cb commit];
      [cb waitUntilCompleted];
      if (cb.error) { fprintf(stderr, "GPU error: %s\n", cb.error.localizedDescription.UTF8String); exit(1); }
      return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    };
    struct K { const char* n; int nj; bool lm; };
    const K ks[] = {{"g5_mm_raw", 1, false}, {"g5_mm_raw_lm", 1, true}, {"g5_mm_raw_lm2", 2, true}, {"g5_mm_raw_lm4", 4, true}};
    int fails = 0;
    for (int R : {1, 2, 3, 8, 16, 63, 64}) {
      run("g5_mm_raw", 1, false, R, out0, 1);
      for (int i = 1; i < 4; i++) {
        memset(out1.ptr<char>(), 0xff, (size_t)Rmax * H * 2);
        run(ks[i].n, ks[i].nj, ks[i].lm, R, out1, 1);
        const bool same = !memcmp(out0.ptr<char>(), out1.ptr<char>(), (size_t)R * H * 2);
        fails += !same;
        printf("R %2d %-14s %s\n", R, ks[i].n, same ? "same bits" : "DIFFERS");
      }
    }
    for (int R : {1, 8, 16, 64}) {
      printf("R %2d:", R);
      for (auto& k : ks) {
        std::vector<double> t;
        for (int rep = 0; rep < 30; rep++) t.push_back(run(k.n, k.nj, k.lm, R, out1, L));
        std::sort(t.begin(), t.end());
        printf("  %s %.1f us/layer", k.n, t[t.size() / 2] * 1e3 / L);
      }
      printf("\n");
    }
    // g5_mla_norms (+ the gate GEMV + its cache rows) vs g5_mla_norms_g (gate folded in): every output buffer equal.
    {
      const int QL = 1024, KV = 512, cap = 256, NSL = 4;
      auto bf = [&](size_t n, float sc) { BufRef b(g.alloc(n * 2)); for (size_t i = 0; i < n; i++) b.ptr<uint16_t>()[i] = tobf(nd(rng) * sc); return b; };
      BufRef qa = bf((size_t)Rmax * QL, 1.f), wqa = bf(QL, 1.f), kva = bf((size_t)Rmax * KV, 1.f), wkv = bf(KV, 1.f),
             ikr = bf((size_t)Rmax * 128, 1.f), ikw = bf(128, 1.f), ikb = bf(128, 0.1f), igs(g.alloc((size_t)Rmax * 128 * 2)),
             rs(g.alloc(Rmax * 4)), rp(g.alloc(Rmax * 4)), sq(g.alloc(Rmax * sizeof(G5Seq)));
      for (int r = 0; r < Rmax; r++) { rs.ptr<int>()[r] = r; rp.ptr<int>()[r] = (r * 37) % cap; sq.ptr<G5Seq>()[r] = {r % NSL, 0, r, 1}; }
      const size_t nq = (size_t)Rmax * QL * 2, nl = (size_t)NSL * cap * KV * 2, nc = (size_t)NSL * cap * 128 * 2;
      BufRef o[2][4];
      for (auto& oo : o) for (int k = 0; k < 4; k++) { oo[k] = BufRef(g.alloc(k == 0 ? nq : k == 1 ? nl : nc)); memset(oo[k].ptr<char>(), 0, k == 0 ? nq : k == 1 ? nl : nc); }
      for (int R : {1, 2, 8, 16, 32}) {
        const G5Mn na{QL, KV, cap, 1e-6f};
        for (int v = 0; v < 2; v++) {
          id<MTLCommandBuffer> cb = [g.queue commandBuffer];
          Enc e(g, cb);
          if (v == 0) {
            G5Args a{R, D, H, 0, 0, 0};
            e.k("g5_mm_raw_lm").buf(0, x).buf(1, Wl[0]).buf(2, igs).args(3, a);
            e.groups(S3(H, R), S3(32));
          }
          e.k(v ? "g5_mla_norms_g" : "g5_mla_norms").buf(0, qa).buf(1, wqa).buf(2, o[v][0]).buf(3, kva).buf(4, wkv)
              .buf(5, o[v][1]).buf(6, ikr).buf(7, ikw).buf(8, ikb).buf(9, o[v][2]).buf(10, v ? x : igs).buf(11, o[v][3])
              .buf(12, rs).buf(13, rp).buf(14, sq).args(15, na);
          if (v) e.buf(16, Wl[0]).args(17, D);
          e.groups(S3(R, v ? 19 : 4), S3(256));
          e.end();
          [cb commit];
          [cb waitUntilCompleted];
        }
        bool same = true;
        for (int k = 0; k < 4; k++) same = same && !memcmp(o[0][k].ptr<char>(), o[1][k].ptr<char>(), k == 0 ? nq : k == 1 ? nl : nc);
        fails += !same;
        printf("R %2d g5_mla_norms_g vs g5_mm_raw_lm + g5_mla_norms: %s\n", R, same ? "same bits (all 4 outputs)" : "DIFFERS");
      }
      // timing: 11 layers (the MLA layers) of [gate launch + norms] vs [norms_g], R = 1
      for (int R : {1, 8}) {
        const G5Mn na{QL, KV, cap, 1e-6f};
        double tt[2];
        for (int v = 0; v < 2; v++) {
          std::vector<double> t;
          for (int rep = 0; rep < 40; rep++) {
            id<MTLCommandBuffer> cb = [g.queue commandBuffer];
            Enc e(g, cb);
            for (int l = 0; l < 11; l++) {
              if (v == 0) {
                G5Args a{R, D, H, 0, 0, 0};
                e.k("g5_mm_raw_lm").buf(0, x).buf(1, Wl[l]).buf(2, igs).args(3, a);
                e.groups(S3(H, R), S3(32));
              }
              e.k(v ? "g5_mla_norms_g" : "g5_mla_norms").buf(0, qa).buf(1, wqa).buf(2, o[v][0]).buf(3, kva).buf(4, wkv)
                  .buf(5, o[v][1]).buf(6, ikr).buf(7, ikw).buf(8, ikb).buf(9, o[v][2]).buf(10, v ? x : igs).buf(11, o[v][3])
                  .buf(12, rs).buf(13, rp).buf(14, sq).args(15, na);
              if (v) e.buf(16, Wl[l]).args(17, D);
              e.groups(S3(R, v ? 19 : 4), S3(256));
            }
            e.end();
            const auto t0 = std::chrono::steady_clock::now();
            [cb commit];
            [cb waitUntilCompleted];
            t.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
          }
          std::sort(t.begin(), t.end());
          tt[v] = t[t.size() / 2] * 1e3;
        }
        printf("R %2d, 11 layers: gate launch + norms %.1f us, norms_g %.1f us\n", R, tt[0], tt[1]);
      }
    }
    printf("%s\n", fails ? "FAIL" : "PASS: every variant has g5_mm_raw's bits");
    return fails ? 1 : 0;
  }
}

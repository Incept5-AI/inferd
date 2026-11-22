// g5i_check: the P19i decode indexer kernels against the chain they replace, on synthetic values.
//  scores: g5s_idx_mma (with its scalar fallback) vs g5s_idx_dec (+ g5s_idx_mma_nofb when a 4-row group of one slot
//          exists): every live (row, pool) score must have the same bits.
//  select: g5s_idx_top2 + g5_lmqa_keys vs g5_tk_hi + g5_tk_lo + g5_tk_emit: count, row slot and list must be equal.
//          Run on the scores above and on scores quantized to a few values (many ties at the threshold).
//  timing: both chains, B = 1 and 8 rows, at the given context (laptop numbers: relative only).
//   build/g5i_check [ctx=131072]
#include <chrono>
#include <random>
#include "../src/glm5f_eng.h"

static uint16_t tobf(float f) { uint32_t v; memcpy(&v, &f, 4); return (uint16_t)((v + 0x7fff + ((v >> 16) & 1)) >> 16); }

int main(int argc, char** argv) {
  @autoreleasepool {
    const int ctx = argc > 1 ? atoi(argv[1]) : 131072, cap = ctx + 64, capP = cap / 4, NSL = 8, LS = 520;
    const int nchP = (capP + 1023) / 1024;
    Gpu g("build/core.metallib");
    std::mt19937 rng(11);
    std::normal_distribution<float> nd(0.f, 1.f);
    auto bfbuf = [&](size_t cnt, float sc) {
      BufRef b(g.alloc(cnt * 2));
      for (size_t i = 0; i < cnt; i++) b.ptr<uint16_t>()[i] = tobf(nd(rng) * sc);
      return b;
    };
    const int Rmax = 8;
    BufRef pool = bfbuf((size_t)NSL * capP * 128, 1.f), q = bfbuf((size_t)Rmax * 4096, 0.2f), w = bfbuf((size_t)Rmax * 32, 1.f);
    auto run = [&](const std::function<void(Enc&)>& f) {
      id<MTLCommandBuffer> cb = [g.queue commandBuffer];
      Enc e(g, cb);
      f(e);
      e.end();
      [cb commit];
      [cb waitUntilCompleted];
      if (cb.error) { fprintf(stderr, "GPU error: %s\n", cb.error.localizedDescription.UTF8String); exit(1); }
    };
    struct Case { const char* name; std::vector<int> slot, pos; };
    std::vector<Case> cases = {
        {"B1", {0}, {ctx - 1}},
        {"B8 distinct", {0, 1, 2, 3, 4, 5, 6, 7}, {ctx - 1, ctx - 2, ctx - 3, ctx - 4, 70000, 9000, 2050, 1000}},
        {"2x4 same", {0, 0, 0, 0, 3, 3, 3, 3}, {ctx - 4, ctx - 3, ctx - 2, ctx - 1, 5000, 5001, 5002, 5003}},
        {"3+3+2", {1, 1, 1, 2, 2, 2, 5, 5}, {4093, 4094, 4095, 2046, 2047, 2048, 33333, 33334}},
        {"edges", {0, 1, 2, 3, 4, 5}, {2047, 2048, 2049, 2050, 2051, 2052}},
    };
    int fails = 0;
    for (auto& cs : cases)
      for (int& p : cs.pos) p = std::min(p, ctx - 1 - (int)(&p - cs.pos.data()));  // positions inside the cache
    for (auto& cs : cases) {
      const int R = (int)cs.slot.size(), NS = R;
      BufRef rs(g.alloc(R * 4)), rp(g.alloc(R * 4)), sq(g.alloc(NS * sizeof(G5Seq)));
      // one work item per row (a ragged step's rows of one sequence are contiguous; slots repeat for the "same" cases)
      for (int r = 0; r < R; r++) {
        rs.ptr<int>()[r] = r;
        rp.ptr<int>()[r] = cs.pos[r];
        sq.ptr<G5Seq>()[r] = {cs.slot[r], cs.pos[r], r, 1};
      }
      // g5s_idx_mma's tile rule compares rs (sequence ids): make rows of one slot one sequence, as the engine does
      for (int r = 1; r < R; r++)
        if (cs.slot[r] == cs.slot[r - 1] && cs.pos[r] == cs.pos[r - 1] + 1) rs.ptr<int>()[r] = rs.ptr<int>()[r - 1];
      int maxpos = 0;
      for (int p : cs.pos) maxpos = std::max(maxpos, p);
      const int livP = std::max(1, std::min((maxpos + 1) / 4, capP)), livCh = (livP + 1023) / 1024;
      G5Step st{R, NS, 0, 0, cap, capP, 0};
      G5Step ss = st;
      ss.eps = 1.f / std::sqrt(32.f) / std::sqrt(128.f);
      BufRef sa(g.alloc((size_t)R * capP * 4)), sbuf(g.alloc((size_t)R * capP * 4));
      memset(sa.ptr<char>(), 0, (size_t)R * capP * 4);
      memset(sbuf.ptr<char>(), 0x5a, (size_t)R * capP * 4);
      bool any_mma = false;
      for (int g0 = 0; g0 + 4 <= R && !any_mma; g0 += 4) {
        const int* v = rs.ptr<int>();
        any_mma = v[g0] == v[g0 + 1] && v[g0] == v[g0 + 2] && v[g0] == v[g0 + 3];
      }
      auto old_score = [&](Enc& e, BufRef& out) {
        e.k("g5s_idx_mma").buf(0, q).buf(1, pool).buf(2, w).buf(3, out).buf(4, rs).buf(5, rp).buf(6, sq).args(7, ss);
        e.groups(S3((capP + 31) / 32, (R + 3) / 4), S3(128));
      };
      int npl = 1;
      auto new_score = [&](Enc& e, BufRef& out) {
        if (any_mma) {
          e.k("g5s_idx_mma_nofb").buf(0, q).buf(1, pool).buf(2, w).buf(3, out).buf(4, rs).buf(5, rp).buf(6, sq).args(7, ss);
          e.groups(S3((livP + 31) / 32, (R + 3) / 4), S3(128));
        }
        const int skip = any_mma ? 1 : 0;
        char nm[16];
        snprintf(nm, sizeof nm, "g5s_idx_dec%d", npl);
        e.k(nm).buf(0, q).buf(1, pool).buf(2, w).buf(3, out).buf(4, rs).buf(5, rp).buf(6, sq).args(7, ss).args(8, skip);
        e.groups(S3((livP + 32 * npl - 1) / (32 * npl), R), S3(1024));
      };
      run([&](Enc& e) { old_score(e, sa); });
      for (npl = 4; npl >= 1; npl /= 2) {
      memset(sbuf.ptr<char>(), 0x5a, (size_t)R * capP * 4);
      run([&](Enc& e) { new_score(e, sbuf); });
      long diff = 0, tot = 0;
      for (int r = 0; r < R; r++) {
        const int lim = std::min((cs.pos[r] + 1) / 4, capP);
        for (int p = 0; p < lim; p++, tot++)
          if (memcmp(sa.ptr<float>() + (size_t)r * capP + p, sbuf.ptr<float>() + (size_t)r * capP + p, 4)) diff++;
      }
      printf("%-12s scores npl %d: %ld / %ld differ (any_mma %d)\n", cs.name, npl, diff, tot, (int)any_mma);
      fails += diff != 0;
      }
      npl = 4;
      // select on the scores, then on quantized scores (ties)
      for (int quant = 0; quant < 2; quant++) {
        BufRef sc(g.alloc((size_t)R * capP * 4));
        memcpy(sc.ptr<char>(), sa.ptr<char>(), (size_t)R * capP * 4);
        if (quant)
          for (size_t i = 0; i < (size_t)R * capP; i++) sc.ptr<float>()[i] = std::floor(sc.ptr<float>()[i] * 4.f) / 4.f;
        BufRef sel(g.alloc((size_t)R * capP)), la(g.alloc((size_t)R * LS * 4)), ca(g.alloc(R * 4)), qa(g.alloc(R * 4));
        BufRef lb(g.alloc((size_t)R * LS * 4)), cb(g.alloc(R * 4)), qb(g.alloc(R * 4));
        BufRef h1(g.alloc((size_t)R * nchP * 1024)), h2(g.alloc((size_t)R * nchP * 1024));
        memset(la.ptr<char>(), 0xff, (size_t)R * LS * 4);
        memset(lb.ptr<char>(), 0xff, (size_t)R * LS * 4);
        struct { int nch, lstride; } tk{nchP, LS};
        run([&](Enc& e) {
          e.k("g5s_idx_top2").buf(0, sc).buf(1, sel).buf(2, rp).args(3, st);
          e.groups(S3(R), S3(256));
          e.k("g5_lmqa_keys").buf(0, sel).buf(1, rs).buf(2, rp).buf(3, sq).args(4, st).buf(5, la).buf(6, ca).buf(7, qa).args(8, LS);
          e.groups(S3(R), S3(256));
        });
        run([&](Enc& e) {
          e.k("g5_tk_hi").buf(0, sc).buf(1, h1).buf(2, rp).args(3, st).args(4, tk);
          e.groups(S3(livCh, R), S3(256));
          e.k("g5_tk_lo").buf(0, sc).buf(1, h1).buf(2, h2).buf(3, rp).args(4, st).args(5, tk);
          e.groups(S3(livCh, R), S3(256));
          e.k("g5_tk_emit").buf(0, sc).buf(1, h1).buf(2, h2).buf(3, rs).buf(4, rp).buf(5, sq).args(6, st).args(7, tk)
              .buf(8, lb).buf(9, cb).buf(10, qb);
          e.groups(S3(livCh, R), S3(256));
        });
        int bad = 0;
        for (int r = 0; r < R; r++) {
          const int c0 = ca.ptr<int>()[r], c1 = cb.ptr<int>()[r];
          bool ok = c0 == c1 && qa.ptr<int>()[r] == qb.ptr<int>()[r];
          const int nw = c0 < 0 ? 0 : (c0 + 3) / 4;
          for (int i = 0; ok && i < nw; i++) ok = la.ptr<int>()[r * LS + i] == lb.ptr<int>()[r * LS + i];
          if (!ok) {
            bad++;
            printf("   row %d pos %d: count %d vs %d, slot %d vs %d\n", r, cs.pos[r], c0, c1, qa.ptr<int>()[r], qb.ptr<int>()[r]);
          }
        }
        printf("%-12s select%s: %d / %d rows differ\n", cs.name, quant ? " (ties)" : "", bad, R);
        fails += bad != 0;
        if (quant == 0 && (cs.slot.size() == 1 || cs.slot.size() == 8) && std::string(cs.name) != "2x4 same") {
          auto timeit = [&](const std::function<void(Enc&)>& f) {
            run(f);
            const int n = 50;
            auto t0 = std::chrono::steady_clock::now();
            run([&](Enc& e) { for (int i = 0; i < n; i++) f(e); });
            return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / n;
          };
          const double tso = timeit([&](Enc& e) { old_score(e, sa); });
          double tsn = 1e30;
          for (npl = 1; npl <= 4; npl *= 2) {
            const double t = timeit([&](Enc& e) { new_score(e, sbuf); });
            printf("%-12s   score npl %d: %.1f us\n", cs.name, npl, t);
            tsn = std::min(tsn, t);
          }
          const double tko = timeit([&](Enc& e) {
            e.k("g5s_idx_top2").buf(0, sa).buf(1, sel).buf(2, rp).args(3, st);
            e.groups(S3(R), S3(256));
            e.k("g5_lmqa_keys").buf(0, sel).buf(1, rs).buf(2, rp).buf(3, sq).args(4, st).buf(5, la).buf(6, ca).buf(7, qa).args(8, LS);
            e.groups(S3(R), S3(256));
          });
          const double tkn = timeit([&](Enc& e) {
            e.k("g5_tk_hi").buf(0, sbuf).buf(1, h1).buf(2, rp).args(3, st).args(4, tk);
            e.groups(S3(livCh, R), S3(256));
            e.k("g5_tk_lo").buf(0, sbuf).buf(1, h1).buf(2, h2).buf(3, rp).args(4, st).args(5, tk);
            e.groups(S3(livCh, R), S3(256));
            e.k("g5_tk_emit").buf(0, sbuf).buf(1, h1).buf(2, h2).buf(3, rs).buf(4, rp).buf(5, sq).args(6, st).args(7, tk)
                .buf(8, lb).buf(9, cb).buf(10, qb);
            e.groups(S3(livCh, R), S3(256));
          });
          const double to = tso + tko, tn = tsn + tkn;
          printf("%-12s score old %.1f new %.1f us | select old %.1f new %.1f us\n", cs.name, tso, tsn, tko, tkn);
          printf("%-12s time per layer: old %.1f us, new %.1f us (ctx %d)\n", cs.name, to, tn, ctx);
        }
      }
    }
    {  // P19k: g5_mla_norms vs g5_rmsnorm x2 + g5_layernorm128 + 3 g5s_cache_put (bytes)
      const int R = 8, ql = 768, kv = 512, mcap = 4096;
      const float eps = 1e-6f;
      BufRef qa = bfbuf((size_t)R * ql, 2.f), wqa = bfbuf(ql, 0.5f), kva = bfbuf((size_t)R * kv, 3.f), wkv = bfbuf(kv, 0.5f);
      BufRef ikr = bfbuf((size_t)R * 128, 1.5f), ikw = bfbuf(128, 0.5f), ikb = bfbuf(128, 0.2f), igs = bfbuf((size_t)R * 128, 1.f);
      BufRef rs(g.alloc(R * 4)), rp(g.alloc(R * 4)), sq(g.alloc(R * sizeof(G5Seq)));
      for (int r = 0; r < R; r++) { rs.ptr<int>()[r] = r; rp.ptr<int>()[r] = 100 + 37 * r; sq.ptr<G5Seq>()[r] = {(r * 3) % 8, 100 + 37 * r, r, 1}; }
      auto zb = [&](size_t n) { BufRef b(g.alloc(n)); memset(b.ptr<char>(), 0, n); return b; };
      BufRef qan0 = zb((size_t)R * ql * 2), lat0 = zb((size_t)8 * mcap * kv * 2), ikc0 = zb((size_t)8 * mcap * 256), igc0 = zb((size_t)8 * mcap * 256);
      BufRef qan1 = zb((size_t)R * ql * 2), lat1 = zb((size_t)8 * mcap * kv * 2), ikc1 = zb((size_t)8 * mcap * 256), igc1 = zb((size_t)8 * mcap * 256);
      BufRef lr = zb((size_t)R * kv * 2), ikn = zb((size_t)R * 256);
      G5Step st{R, R, 0, 0, mcap, mcap / 4, 0};
      int W512 = 512, W128 = 128;
      run([&](Enc& e) {
        G5Args a1{R, ql, 0, 0, ql, eps};
        e.k("g5_rmsnorm").buf(0, qa).buf(1, wqa).buf(2, qan0).args(3, a1);
        e.groups(S3(R), S3(256));
        G5Args a2{R, kv, 0, 0, kv, eps};
        e.k("g5_rmsnorm").buf(0, kva).buf(1, wkv).buf(2, lr).args(3, a2);
        e.groups(S3(R), S3(256));
        e.k("g5s_cache_put").buf(0, lr).buf(1, lat0).buf(2, rs).buf(3, rp).buf(4, sq).args(5, st).args(6, W512);
        e.threads(S3(512, R), S3(256));
        e.k("g5_layernorm128").buf(0, ikr).buf(1, ikw).buf(2, ikb).buf(3, ikn);
        e.groups(S3(R), S3(32));
        e.k("g5s_cache_put").buf(0, ikn).buf(1, ikc0).buf(2, rs).buf(3, rp).buf(4, sq).args(5, st).args(6, W128);
        e.threads(S3(128, R), S3(128));
        e.k("g5s_cache_put").buf(0, igs).buf(1, igc0).buf(2, rs).buf(3, rp).buf(4, sq).args(5, st).args(6, W128);
        e.threads(S3(128, R), S3(128));
      });
      run([&](Enc& e) {
        struct { int qlora, kv, cap; float eps; } na{ql, kv, mcap, eps};
        e.k("g5_mla_norms").buf(0, qa).buf(1, wqa).buf(2, qan1).buf(3, kva).buf(4, wkv).buf(5, lat1).buf(6, ikr).buf(7, ikw)
            .buf(8, ikb).buf(9, ikc1).buf(10, igs).buf(11, igc1).buf(12, rs).buf(13, rp).buf(14, sq).args(15, na);
        e.groups(S3(R, 4), S3(256));
      });
      const bool ok = !memcmp(qan0.ptr<char>(), qan1.ptr<char>(), (size_t)R * ql * 2) &&
                      !memcmp(lat0.ptr<char>(), lat1.ptr<char>(), (size_t)8 * mcap * kv * 2) &&
                      !memcmp(ikc0.ptr<char>(), ikc1.ptr<char>(), (size_t)8 * mcap * 256) &&
                      !memcmp(igc0.ptr<char>(), igc1.ptr<char>(), (size_t)8 * mcap * 256);
      printf("mla_norms (P19k): %s\n", ok ? "identical bytes" : "DIFFER");
      fails += !ok;
    }
    printf(fails ? "FAIL (%d)\n" : "PASS\n", fails);
    return fails ? 1 : 0;
  }
}

// ds_sel_test [metallib]: kernels/model/dsv41_dec.metal against the host selection of src/dsv41_model.h (Dsv41::select,
// restated here without a model) on synthetic score rows built to stress the tie rules: heavy ties (scores rounded to
// a few values), -0 / +0, -inf runs, rows with nv <= K, and candidate masks with NB > Kb. Prints the rows that differ.
#include <algorithm>
#include <cmath>
#include <random>
#include "../src/backend/metal/gpu.h"

struct DsSelArgs { int G, K, ratio, pos0, cb, cnb, cstride, use_cand; };

int main(int argc, char** argv) {
  @autoreleasepool {
    Gpu g(argc > 1 ? argv[1] : "build/core.metallib");
    std::mt19937 rng(1234);
    const int K = 512, cb = 8, Kb = 64;  // a small Kb so short rows exercise the mask
    size_t rows = 0, bad = 0, mrows = 0, mbad = 0;
    for (int trial = 0; trial < 48; trial++) {
      const int G = std::vector<int>{100, 512, 513, 700, 1100, 4096, 16384, 16391, 20000}[trial % 9] + (int)(rng() % 3);
      const int T = 1 + (int)(rng() % 6), pos0 = std::max(0, G - T - (int)(rng() % 40)), ratio = 1;
      const int kind = trial % 4;  // 0 continuous, 1 few distinct values, 2 zeros with signs, 3 -inf runs
      std::vector<float> S((size_t)T * G);
      for (auto& v : S) {
        const float u = std::uniform_real_distribution<float>(-4.f, 4.f)(rng);
        if (kind == 0) v = u;
        else if (kind == 1) v = std::round(u);
        else if (kind == 2) v = (rng() % 3 == 0) ? u : ((rng() & 1) ? -0.f : 0.f);
        else v = (rng() % 5 == 0) ? -INFINITY : std::round(u * 2) / 2;
      }
      const int NB = (G + cb - 1) / cb, cstride = (NB + 15) & ~15;
      BufRef sc = g.alloc(S.size() * 4), cm = g.alloc((size_t)T * cstride + 16), ls = g.alloc((size_t)T * K * 4),
             cn = g.alloc((size_t)T * 4);
      memcpy(sc.ptr<float>(), S.data(), S.size() * 4);
      const bool use_cand = NB > Kb;
      id<MTLCommandBuffer> cb_ = [g.queue commandBuffer];
      Enc e(g, cb_);
      if (use_cand) {
        DsSelArgs a{G, K, ratio, pos0, cb, NB, cstride, Kb};
        e.k("ds_cand_blocks").buf(0, sc).buf(1, cm).args(2, a);
        e.groups(MTLSizeMake(T, 1, 1), MTLSizeMake(1024, 1, 1));
      }
      DsSelArgs a{G, K, ratio, pos0, cb, use_cand ? NB : 0, cstride, use_cand ? 1 : 0};
      e.k("ds_topk_sel").buf(0, sc).buf(1, cm).buf(2, ls).buf(3, cn).args(4, a);
      e.groups(MTLSizeMake(T, 1, 1), MTLSizeMake(1024, 1, 1));
      e.end();
      [cb_ commit];
      [cb_ waitUntilCompleted];
      for (int t = 0; t < T; t++) {  // host: Dsv41::select
        std::vector<float> row(S.begin() + (size_t)t * G, S.begin() + (size_t)(t + 1) * G);
        const int nv = std::min(G, (pos0 + t + 1) / ratio);
        std::vector<char> cand(NB, 1);
        if (use_cand) {
          std::vector<float> bs(NB, -INFINITY);
          for (int j = 0; j < nv; j++) bs[j / cb] = std::max(bs[j / cb], row[j]);
          const int last = nv > 0 ? (nv - 1) / cb : -1;
          std::vector<int> ord(NB);
          for (int b = 0; b < NB; b++) ord[b] = b;
          std::stable_sort(ord.begin(), ord.end(), [&](int x, int y) {
            const float vx = x == last ? INFINITY : bs[x], vy = y == last ? INFINITY : bs[y];
            return vx > vy; });
          for (int r = 0; r < NB; r++) cand[ord[r]] = r < Kb && bs[ord[r]] > -INFINITY;
          const unsigned char* gm = cm.ptr<unsigned char>() + (size_t)t * cstride;
          bool ok = true;
          for (int b = 0; b < NB; b++) ok = ok && (gm[b] != 0) == (cand[b] != 0);
          mrows++; mbad += !ok;
          for (int j = 0; j < nv; j++) if (!cand[j / cb]) row[j] = -INFINITY;
        }
        std::vector<int> want;
        if (nv <= K) for (int k = 0; k < nv; k++) want.push_back(k);
        else {
          std::vector<int> ord(nv);
          for (int j = 0; j < nv; j++) ord[j] = j;
          std::partial_sort(ord.begin(), ord.begin() + K, ord.end(), [&](int x, int y) {
            return row[x] > row[y] || (row[x] == row[y] && x < y); });
          std::sort(ord.begin(), ord.begin() + K);
          for (int k = 0; k < K; k++) if (row[ord[k]] > -INFINITY) want.push_back(ord[k]);
        }
        const int* gl = ls.ptr<int>() + (size_t)t * K;
        const int gc = cn.ptr<int>()[t];
        std::vector<int> got(gl, gl + gc);
        bool ok = got == want;
        for (int k = gc; k < K; k++) ok = ok && gl[k] == -1;
        rows++;
        if (!ok) {
          bad++;
          printf("DIFF trial %d kind %d G %d t %d nv %d: host %zu keys, gpu %d\n", trial, kind, G, t, nv, want.size(), gc);
        }
      }
    }
    printf("ds_sel_test: top-k %zu rows, %zu differ; candidate masks %zu rows, %zu differ\n", rows, bad, mrows, mbad);
    return bad || mbad ? 1 : 0;
  }
}

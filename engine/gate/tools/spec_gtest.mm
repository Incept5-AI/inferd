// spec_gtest: raw counts for the gate's speculative-sampling distribution test (refactor step P4; 04-quality.md
// section 2.1: "spec_sample_test at 10^5 draws per (T, top_k, top_p) cell, G-test p > 0.01"). Harness only, no model.
// The same rows, cases, kernels and seeds as tools/spec_sample_test.mm part 2 (spec_accept_s's first emitted token for
// N sequences sharing one verify block with draft d), but N is a parameter and nothing is judged here: it writes, per
// case, one JSON line with the contract's probabilities (src/core/sampling.h, double) and the observed counts of every token
// in the support or observed, and gate.py invariance computes the G-test.
//   build/spec_gtest [N=100000] > counts.jsonl        (from engine/; no model, any Mac with the build)
#include <random>
#include "../../src/backend/metal/gpu.h"
#include "../../src/core/sampling.h"

static uint16_t tobf(float f) { uint32_t x; memcpy(&x, &f, 4); return (uint16_t)((x + 0x7fff + ((x >> 16) & 1)) >> 16); }
struct Top16Args { int V, SH, PS, P0, LO; };
struct SampParams { float t, top_p; int top_k; uint32_t seed; };
constexpr int V = 248320, SH = 64, MAXB = 16;

static std::vector<double> contract(const std::vector<float>& l, float t, float top_p, int top_k) {
  std::vector<std::pair<float, int>> c;
  for (int i = 0; i < V; i++) c.push_back({l[i], i});
  std::sort(c.begin(), c.end(), sampling::desc);
  if (top_k > 0) c.resize(top_k);
  std::vector<double> w(c.size());
  double Z = 0;
  for (size_t i = 0; i < c.size(); i++) Z += w[i] = std::exp((double)(c[i].first - c[0].first) / t);
  double acc = 0;
  size_t n = 0;
  while (n < c.size()) { acc += w[n++]; if (acc >= top_p * Z) break; }
  std::vector<double> p(V, 0);
  for (size_t i = 0; i < n; i++) p[c[i].second] = w[i] / acc;
  return p;
}

int main(int argc, char** argv) {
  knob::init(argc, argv, "spec_gtest");  // the preset layer (exact by default; --preset fast | legacy), like decode_test
  const int N = argc > 1 ? atoi(argv[1]) : 100000;
  const uint32_t salt = argc > 2 ? (uint32_t)atoi(argv[2]) : 0;  // a different seed stream (repeat the test independently)
  @autoreleasepool {
    Gpu g("build/core.metallib");
    std::mt19937 rng(5);
    std::normal_distribution<float> nd(0, 1);
    const int R = 4;
    std::vector<std::vector<float>> rows(R, std::vector<float>(V));
    for (int r = 0; r < R; r++)
      for (int i = 0; i < V; i++) {
        float v = nd(rng) * 2.0f;
        if (r == 0 && i % 997 == 0) v += 9.0f - 0.01f * (i / 997);
        if (r == 1 && i < 40) v = 18.0f - 0.6f * i;
        if (r == 2) v = i < 30 ? 12.0f : nd(rng) * 1.5f;
        if (r == 3) v = nd(rng) * 0.3f;
        rows[r][i] = sampling::bf16(tobf(v));
      }
    const int K = 64;
    struct Case { const char* name; int row; float t, top_p; int top_k; int draft_rank; };
    const Case cases[] = {{"broad, t1 top_k 20", 0, 1.0f, 1.0f, 20, 0},
                          {"broad, t0.7 top_k 20 top_p 0.95, unlikely draft", 0, 0.7f, 0.95f, 20, 30},
                          {"broad, t1 top_k 64", 0, 1.0f, 1.0f, 64, 5},
                          {"broad, t1 top_k 16", 0, 1.0f, 1.0f, 16, 2},
                          {"peaked, t1 top_k off top_p 0.95", 1, 1.0f, 0.95f, 0, 1},
                          {"peaked, t0.6 top_k off top_p 0.8, draft off-nucleus", 1, 0.6f, 0.8f, 0, 50},
                          {"flat 30, t1 top_k 20 (ties)", 2, 1.0f, 1.0f, 20, 3},
                          {"flat 30, t1 top_k off top_p 0.5", 2, 1.0f, 0.5f, 0, 0}};
    for (const Case& c : cases) {
      BufRef cp = g.alloc((size_t)2 * SH * K * 4), vp = g.alloc((size_t)2 * SH * K * 4), cand = g.alloc(2 * K * 4),
             un = g.alloc(2 * K * 4), zp = g.alloc((size_t)2 * SH * 8), samp = g.alloc((size_t)N * 16),
             ob = g.alloc((size_t)N * 4), spec = g.alloc((size_t)N * 4), tok = g.alloc(8), pred = g.alloc(8),
             sst = g.alloc((size_t)N * 4), sl = g.alloc((size_t)N * 4), commit = g.alloc((size_t)N * 4),
             emit = g.alloc((size_t)N * MAXB * 4), host = g.alloc((size_t)N * 4);
      BufRef lg = g.alloc((size_t)2 * V * 2);
      for (int k = 0; k < 2; k++)
        for (int i = 0; i < V; i++) lg.ptr<uint16_t>()[(size_t)k * V + i] = tobf(rows[c.row][i]);
      std::vector<std::pair<float, int>> srt;
      for (int i = 0; i < V; i++) srt.push_back({rows[c.row][i], i});
      std::sort(srt.begin(), srt.end(), sampling::desc);
      const int d = srt[c.draft_rank].second;
      tok.ptr<int>()[0] = 1, tok.ptr<int>()[1] = d;
      for (int b = 0; b < N; b++) {
        SampParams sp{c.t, c.top_p, c.top_k, (uint32_t)(b * 2654435761u + 17 + salt * 0x9e3779b9u)};
        memcpy(samp.ptr<char>() + (size_t)b * 16, &sp, 16);
        ob.ptr<int>()[b] = 0, spec.ptr<int>()[b] = 1, sst.ptr<int>()[b] = 0, sl.ptr<int>()[b] = 2;
      }
      Top16Args ta{V, SH, SH, 0, 0};
      int S = N, S1 = 1;
      struct { int K, SH; } kz{K, SH};
      id<MTLCommandBuffer> cb = [g.queue commandBuffer];
      Enc e(g, cb);
      e.k("row_top64_shard_v").buf(0, lg).buf(1, cp).buf(2, vp).args(3, ta);
      e.groups(S3(SH, 2), S3(256));
      e.k("top64_merge_v").buf(0, cp).buf(1, vp).buf(2, cand).buf(3, un).args(4, ta);
      e.groups(S3(2), S3(256));
      e.k("verify_zpart").buf(0, lg).buf(1, zp).args(2, ta).buf(3, samp).buf(4, ob).args(5, S1).buf(6, spec);
      e.groups(S3(SH, 2), S3(256));
      e.k("spec_accept_s").buf(0, tok).buf(1, pred).buf(2, sst).buf(3, sl).buf(4, ob).buf(5, spec).buf(6, commit)
          .buf(7, emit).args(8, S).buf(9, samp).buf(10, cand).buf(11, un).args(12, kz).buf(13, zp).buf(14, host);
      e.threads(S3(N), S3(64));
      e.end();
      [cb commit];
      [cb waitUntilCompleted];
      if (cb.error) { fprintf(stderr, "%s: %s\n", c.name, cb.error.localizedDescription.UTF8String); return 1; }
      int nhost = 0, out = 0;
      std::vector<int> cnt(V, 0);
      for (int b = 0; b < N; b++) {
        nhost += host.ptr<int>()[b] == 0;
        int t = emit.ptr<int>()[(size_t)b * MAXB];
        if (t >= 0 && t < V) cnt[t]++; else out++;
      }
      auto p = contract(rows[c.row], c.t, c.top_p, c.top_k);
      printf("{\"case\": \"%s\", \"N\": %d, \"salt\": %u, \"host\": %d, \"invalid\": %d, \"draft\": %d, \"p\": {", c.name, N,
             salt, nhost, out, d);
      bool first = true;
      for (int t = 0; t < V; t++)
        if (p[t] > 0) { printf("%s\"%d\": %.17g", first ? "" : ", ", t, p[t]); first = false; }
      printf("}, \"count\": {");
      first = true;
      for (int t = 0; t < V; t++)
        if (cnt[t] > 0) { printf("%s\"%d\": %d", first ? "" : ", ", t, cnt[t]); first = false; }
      printf("}}\n");
    }
  }
  return 0;
}

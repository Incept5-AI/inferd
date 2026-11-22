// ds_gen MODEL_DIR TOKENS TABLES_JSON OUT_PREFIX [--chunk C] [--gen N] [--pair] [--T n]
// DeepSeek-V4.1 serving path check (src/dsv41_model.h, the whole model resident): prefill the first sequence of TOKENS
// ("B T" then rows of ids) in chunks of C rows (odd C exercises the ratio-2 pending row), write the last prompt
// position's logits (f32 [V]) to OUT_PREFIX.logits.bin, then greedy-decode N tokens. --pair runs two copies of the
// sequence in the same steps and reports whether the two agree bit for bit (batching must not change a sequence).
// Compare the logits with tools/ds_compare.py-style checks against dsv41_ref.py / ds_fwd at the same T.
// --tail N (p20-ds): prefill the first T-N tokens, then feed the last N prompt tokens one row per step (the decode path,
// teacher-forced) and write their logits (f32 [N, V]) to OUT_PREFIX.tail.bin: positions T-N .. T-1, comparable with a
// reference that stores every position. The last one is also OUT_PREFIX.logits.bin.
#include <algorithm>
#include <fstream>
#include "../src/dsv41_model.h"

int main(int argc, char** argv) {
  knob::init(argc, argv, "ds_gen");  // the preset layer (exact by default; --preset fast | legacy), like decode_test
  if (argc < 5) { fprintf(stderr, "usage: ds_gen MODEL TOKENS TABLES OUT [--chunk C] [--gen N] [--pair] [--T n]\n"); return 1; }
  setenv("RESIDENCY", "1", 0);  // 279 GiB of weights: without a residency set every command buffer re-wires its layer
  @autoreleasepool {
    int C = 512, N = 16, Tmax = 0, nseq = 1, tail = 0;
    bool pair = false;
    for (int i = 5; i < argc; i++) {
      std::string a = argv[i];
      if (a == "--chunk" && i + 1 < argc) C = atoi(argv[++i]);
      else if (a == "--gen" && i + 1 < argc) N = atoi(argv[++i]);
      else if (a == "--T" && i + 1 < argc) Tmax = atoi(argv[++i]);
      else if (a == "--pair") { pair = true; nseq = 2; }
      else if (a == "--tail" && i + 1 < argc) tail = atoi(argv[++i]);
      else if (a == "--nseq" && i + 1 < argc) nseq = atoi(argv[++i]);
    }
    std::ifstream tf(argv[2]);
    int B, T;
    tf >> B >> T;
    std::vector<int> toks(T);
    for (auto& v : toks) tf >> v;
    if (Tmax > 0 && Tmax < T) { toks.resize(Tmax); T = Tmax; }
    Gpu g("build/core.metallib");
    Checkpoint ck(argv[1]);
    Dsv41 m(g, ck);
    const double t0 = CFAbsoluteTimeGetCurrent();
    m.load(argv[3], nseq * std::max(C, 1));
    fprintf(stderr, "loaded in %.1f s\n", CFAbsoluteTimeGetCurrent() - t0);
    std::vector<DsSeq> seqs(nseq);
    for (auto& s : seqs) m.init_seq(s, T + N + 16);
    std::vector<float> logits((size_t)nseq * m.V);
    const double t1 = CFAbsoluteTimeGetCurrent();
    std::vector<float> tl;
    for (int p = 0; p < T;) {
      const int e = p >= T - tail ? p + 1 : std::min(T - tail, p + C);
      std::vector<Dsv41::Item> items;
      for (auto& s : seqs) items.push_back({&s, std::vector<int>(toks.begin() + p, toks.begin() + e)});
      m.step(items, logits.data());
      if (p >= T - tail) tl.insert(tl.end(), logits.begin(), logits.begin() + m.V);
      p = e;
    }
    if (tail > 0) std::ofstream(std::string(argv[4]) + ".tail.bin", std::ios::binary).write((char*)tl.data(), tl.size() * 4);
    const double tp = CFAbsoluteTimeGetCurrent() - t1;
    std::ofstream(std::string(argv[4]) + ".logits.bin", std::ios::binary).write((char*)logits.data(), (size_t)m.V * 4);
    auto argmax = [&](const float* r) { int b = 0; for (int v = 1; v < m.V; v++) if (r[v] > r[b]) b = v; return b; };
    printf("prefill %d tokens in chunks of %d: %.2f s (%.0f tok/s); last position top-1 %d\n", T, C, tp, T * nseq / tp,
           argmax(logits.data()));
    if (pair) printf("pair: prompt logits identical across the two sequences: %s\n",
                     memcmp(logits.data(), logits.data() + m.V, (size_t)m.V * 4) ? "NO" : "yes");
    std::vector<std::vector<int>> out(nseq);
    const double t2 = CFAbsoluteTimeGetCurrent();
    for (int k = 0; k < N; k++) {
      std::vector<Dsv41::Item> items;
      for (int s = 0; s < nseq; s++) {
        const int nt = argmax(logits.data() + (size_t)s * m.V);
        out[s].push_back(nt);
        items.push_back({&seqs[s], {nt}});
      }
      m.step(items, logits.data());
    }
    const double td = CFAbsoluteTimeGetCurrent() - t2;
    printf("decode %d steps x %d sequences: %.2f s (%.1f tok/s per sequence, %.1f tok/s total)\n", N, nseq, td, N / td, N * nseq / td);
    for (int s = 0; s < nseq; s++) {
      printf("seq %d:", s);
      for (int v : out[s]) printf(" %d", v);
      printf("\n");
    }
    if (pair) printf("pair: generated tokens identical: %s\n", out[0] == out[1] ? "yes" : "NO");
    if (knob::on(KN::DS_TOPK_CHECK)) printf("topk check: %zu rows compared, %zu differ\n", m.chk_rows, m.chk_bad);
    if (Enc::prof) {  // PROF_KERNELS=1: GPU ms per kernel over the whole run, largest first
      std::vector<std::pair<double, std::string>> v;
      double tot = 0;
      for (auto& [k, ms] : *Enc::prof) { v.push_back({ms, k}); tot += ms; }
      std::sort(v.rbegin(), v.rend());
      printf("kernels: %.0f ms GPU total\n", tot);
      for (size_t i = 0; i < v.size() && i < 25; i++) printf("  %9.1f ms  %5.1f%%  %s\n", v[i].first, 100 * v[i].first / tot, v[i].second.c_str());
    }
  }
  return 0;
}

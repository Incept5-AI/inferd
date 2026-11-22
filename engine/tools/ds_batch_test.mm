// ds_batch_test MODEL TOKS TABLES [--nseq B] [--T n] [--gen N] [--chunk C]: batch invariance of the DeepSeek decode
// path with DIFFERENT sequences (p20-ds; catches a sequence reading another's cache, e.g. a batch stride left at 0).
// Prefills the first B prompts of TOKS ("B T" then rows), snapshots each, decodes all B together for N greedy steps,
// then restores each sequence and decodes it alone on the same tokens: every step's logits must be bit-identical.
#include <fstream>
#include "../src/dsv41_model.h"
int main(int argc, char** argv) {
  knob::init(argc, argv, "ds_batch_test");
  if (argc < 4) { fprintf(stderr, "usage: ds_batch_test MODEL TOKS TABLES [--nseq B] [--T n] [--gen N] [--chunk C]\n"); return 1; }
  setenv("RESIDENCY", "1", 0);
  @autoreleasepool {
    int B = 8, Tm = 2048, N = 16, C = 2048;
    for (int i = 4; i < argc; i++) {
      std::string a = argv[i];
      if (a == "--nseq" && i + 1 < argc) B = atoi(argv[++i]);
      else if (a == "--T" && i + 1 < argc) Tm = atoi(argv[++i]);
      else if (a == "--gen" && i + 1 < argc) N = atoi(argv[++i]);
      else if (a == "--chunk" && i + 1 < argc) C = atoi(argv[++i]);
    }
    std::ifstream tf(argv[2]);
    int nb, T;
    tf >> nb >> T;
    std::vector<std::vector<int>> toks(nb, std::vector<int>(T));
    for (auto& r : toks) for (auto& v : r) tf >> v;
    if (nb < B) { fprintf(stderr, "need %d prompts\n", B); return 1; }
    T = std::min(T, Tm);
    Gpu g("build/core.metallib");
    Checkpoint ck(argv[1]);
    Dsv41 m(g, ck);
    m.load(argv[3], std::max(C, B));
    const int V = m.V;
    std::vector<DsSeq> s(B);
    std::vector<DsSnap> sn(B);
    std::vector<float> lg((size_t)B * V);
    std::vector<int> first(B);
    auto amax = [&](const float* r) { int b = 0; for (int v = 1; v < V; v++) if (r[v] > r[b]) b = v; return b; };
    for (int b = 0; b < B; b++) {
      m.init_seq(s[b], T + N + 16);
      for (int p = 0; p < T; p += C) {
        std::vector<Dsv41::Item> it{{&s[b], std::vector<int>(toks[b].begin() + p, toks[b].begin() + std::min(T, p + C))}};
        m.step(it, lg.data());
      }
      first[b] = amax(lg.data());
      m.snapshot(s[b], sn[b]);
    }
    std::vector<std::vector<int>> in(B);
    std::vector<std::vector<std::vector<float>>> L(B);
    std::vector<int> cur = first;
    for (int k = 0; k < N; k++) {  // all together
      std::vector<Dsv41::Item> it;
      for (int b = 0; b < B; b++) { it.push_back({&s[b], {cur[b]}}); in[b].push_back(cur[b]); }
      m.step(it, lg.data());
      for (int b = 0; b < B; b++) { L[b].emplace_back(lg.begin() + (size_t)b * V, lg.begin() + (size_t)(b + 1) * V); cur[b] = amax(lg.data() + (size_t)b * V); }
    }
    int bad = 0;
    for (int b = 0; b < B; b++) {  // each alone, same inputs
      m.restore(s[b], sn[b]);
      int diff = 0;
      for (int k = 0; k < N; k++) {
        std::vector<Dsv41::Item> it{{&s[b], {in[b][k]}}};
        m.step(it, lg.data());
        diff += memcmp(lg.data(), L[b][k].data(), (size_t)V * 4) != 0;
      }
      bad += diff > 0;
      printf("seq %d: %d of %d decode steps differ alone vs in a batch of %d\n", b, diff, N, B);
    }
    printf("ds_batch_test: %s\n", bad ? "BATCH-DEPENDENT" : "every sequence bit-identical alone and batched");
    return bad ? 1 : 0;
  }
}

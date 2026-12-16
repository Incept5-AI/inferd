// ds_batch_test MODEL TOKS TABLES [--nseq B] [--T n] [--gen N] [--chunk C]: batch invariance of the DeepSeek decode
// path with DIFFERENT sequences (p20-ds; catches a sequence reading another's cache, e.g. a batch stride left at 0).
// Prefills the first B prompts of TOKS ("B T" then rows), snapshots each, decodes all B together for N greedy steps,
// then restores each sequence and decodes it alone on the same tokens: every step's logits must be bit-identical.
// --mixed (L4b, mu1's n = 2 failure): the server's mixed steps. Sequence 0 is prefilled and snapshotted; then each of
// N steps holds sequence 0's decode row first and, while sequence 1's prompt lasts, its next chunk of C - 1 rows (as
// ds_server: decode rows first, prefill up to the step budget; prompt_end on the last chunk); then sequence 0 is
// restored and decoded alone on the same tokens: its N logits rows must be bit-identical and finite.
// --mixed --split (IDEAS #76, ds_server's DS_CLASS): the same schedule with one class a step: sequence 0's decode row
// in a step of its own, then sequence 1's next chunk of C rows in a step of its own. 0 steps may differ from alone.
#include <cmath>
#include <fstream>
#include "tokfile.h"  // checked token-file reads (IDEAS #103)
#include "../src/dsv41_model.h"
int main(int argc, char** argv) {
  knob::init(argc, argv, "ds_batch_test");
  if (argc < 4) { fprintf(stderr, "usage: ds_batch_test MODEL TOKS TABLES [--nseq B] [--T n] [--gen N] [--chunk C]\n"); return 1; }
  setenv("RESIDENCY", "1", 0);
  @autoreleasepool {
    int B = 8, Tm = 2048, N = 16, C = 2048;
    std::vector<int> rl;  // --lens a,b,...: --ragged's follow-up lengths (default 300 / 450 / 600 / 650 / 37 / 9 / 5 / 1)
    bool mixed = false, two_ends = false, split = false, ragged = false, ragged_big = false;
    for (int i = 4; i < argc; i++) {
      std::string a = argv[i];
      if (a == "--nseq" && i + 1 < argc) B = atoi(argv[++i]);
      else if (a == "--T" && i + 1 < argc) Tm = atoi(argv[++i]);
      else if (a == "--gen" && i + 1 < argc) N = atoi(argv[++i]);
      else if (a == "--chunk" && i + 1 < argc) C = atoi(argv[++i]);
      else if (a == "--mixed") mixed = true;
      else if (a == "--two-ends") two_ends = true;
      else if (a == "--split") split = true;
      else if (a == "--ragged") ragged = true;
      else if (a == "--ragged-big") ragged_big = true;
      else if (a == "--lens" && i + 1 < argc) { for (char* t = strtok(argv[++i], ","); t; t = strtok(nullptr, ",")) rl.push_back(atoi(t)); }
    }
    std::ifstream tf(argv[2]);
    int nb, T;
    if (!tok_header(tf, argv[2], nb, T)) return 1;
    std::vector<std::vector<int>> toks(nb, std::vector<int>(T));
    for (auto& r : toks) if (!tok_ids(tf, argv[2], r)) return 1;
    if (nb < B) { fprintf(stderr, "need %d prompts\n", B); return 1; }
    T = std::min(T, Tm);
    Gpu g("build/core.metallib");
    Checkpoint ck(argv[1], ds_names(argv[1]));  // EXL3 packs: release names (models/dsv41/exl3.h)
    Dsv41 m(g, ck);
    m.load(argv[3], two_ends || ragged_big ? 2 * C : std::max(C, B));
    const int V = m.V;
    std::vector<DsSeq> s(B);
    std::vector<DsSnap> sn(B);
    std::vector<float> lg((size_t)B * V);
    std::vector<int> first(B);
    auto amax = [&](const float* r) { int b = 0; for (int v = 1; v < V; v++) if (r[v] > r[b]) b = v; return b; };
    if (ragged_big) {
      // A 600-row follow-up beside another request's full chunk, and beside its cone tail. f0 / f1: sequences prefilled
      // to T0 and snapshotted (resumed turns); L: a fresh prompt of C + C / 2 rows.
      //   step 1: {f0: 600 rows, prompt end} + {L: its first C rows, not the end}
      //   step 2: {f1: 600 rows, prompt end} + {L: its last C / 2 rows, prompt end: stale, so the cone's tail rows}
      // Alone: f0 and f1 restored, each its 600 rows in a step of its own; L2 = L's prompt in the same two chunks alone.
      // The three prompt-end logits rows must be bit-identical.
      const int T0 = std::min(T / 2, C), F = 600, TL = C + C / 2;
      if (T < T0 + F || T < TL || nb < 3) { fprintf(stderr, "--ragged-big needs 3 prompts of %d tokens\n", std::max(T0 + F, TL)); return 1; }
      std::vector<DsSeq> s(4);
      DsSnap sn[2];
      std::vector<float> l2((size_t)2 * V), la((size_t)V), lf[2], lL;
      for (int b = 0; b < 2; b++) {
        m.init_seq(s[b], T0 + F + 16);
        std::vector<Dsv41::Item> it{{&s[b], std::vector<int>(toks[b].begin(), toks[b].begin() + T0), false, true}};
        m.step(it, la.data());
        m.snapshot(s[b], sn[b]);
      }
      m.init_seq(s[2], TL + 16); m.init_seq(s[3], TL + 16);
      auto fol = [&](int b) { return Dsv41::Item{&s[b], std::vector<int>(toks[b].begin() + T0, toks[b].begin() + T0 + F), false, true}; };
      {
        std::vector<Dsv41::Item> it{fol(0), {&s[2], std::vector<int>(toks[2].begin(), toks[2].begin() + C), false, false}};
        printf("step 1: %d rows in, %d after the cone\n", F + C, m.rows_after(it));
        m.step(it, l2.data());
        lf[0].assign(l2.begin(), l2.begin() + V);
      }
      {
        std::vector<Dsv41::Item> it{fol(1), {&s[2], std::vector<int>(toks[2].begin() + C, toks[2].begin() + TL), false, true}};
        printf("step 2: %d rows in, %d after the cone\n", F + TL - C, m.rows_after(it));
        m.step(it, l2.data());
        lf[1].assign(l2.begin(), l2.begin() + V);
        lL.assign(l2.begin() + V, l2.end());
      }
      int diff = 0, nonfin = 0;
      auto cmpl = [&](const char* name, const std::vector<float>& packed) {
        const bool d = memcmp(packed.data(), la.data(), (size_t)V * 4) != 0;
        float md = 0;
        for (int v = 0; v < V; v++) { nonfin += !std::isfinite(packed[v]); md = std::max(md, std::fabs(packed[v] - la[v])); }
        diff += d;
        printf("%s: packed %s alone (max |d| %.4g, pick %d / %d)\n", name, d ? "DIFFERS from" : "equals", md, amax(packed.data()), amax(la.data()));
      };
      for (int b = 0; b < 2; b++) {
        m.restore(s[b], sn[b]);
        std::vector<Dsv41::Item> it{fol(b)};
        m.step(it, la.data());
        cmpl(b == 0 ? "follow-up beside a full chunk" : "follow-up beside a cone tail", lf[b]);
      }
      {
        std::vector<Dsv41::Item> a1{{&s[3], std::vector<int>(toks[2].begin(), toks[2].begin() + C), false, false}};
        m.step(a1, la.data());
        std::vector<Dsv41::Item> a2{{&s[3], std::vector<int>(toks[2].begin() + C, toks[2].begin() + TL), false, true}};
        m.step(a2, la.data());
        cmpl("long prompt (chunk beside a follow-up, then its end beside one)", lL);
      }
      printf("ds_batch_test --ragged-big: %d of 3 prompt-end rows differ packed vs alone; %d non-finite logits\n", diff, nonfin);
      return diff || nonfin ? 1 : 0;
    }
    if (ragged) {
      // Follow-up turns packed into one chunk step (a DS_CLASS lever): B sequences are prefilled to T0 = T / 2 and
      // snapshotted at that prompt end; then each gets a whole "next turn" of a different length (--nseq 4: 300 /
      // 450 / 600 / 650 rows, prompt_end) in ONE step, and after a restore the same chunk alone. Every sequence's
      // prompt-end logits must be bit-identical: a prefill row's bits may not depend on the other chunks of its step.
      const int T0 = T / 2;
      if (rl.empty()) rl = {300, 450, 600, 650, 37, 9, 5, 1};
      auto lens = [&](int b) { return rl[b % rl.size()]; };
      std::vector<DsSeq> s(B);
      std::vector<DsSnap> sn(B);
      std::vector<float> lgp((size_t)B * V), la((size_t)V);
      int tot = 0;
      for (int b = 0; b < B; b++) {
        m.init_seq(s[b], T + 16);
        for (int p = 0; p < T0; p += C) {
          std::vector<Dsv41::Item> it{{&s[b], std::vector<int>(toks[b].begin() + p, toks[b].begin() + std::min(T0, p + C)), false, p + C >= T0}};
          m.step(it, la.data());
        }
        m.snapshot(s[b], sn[b]);
        tot += lens(b);
      }
      std::vector<Dsv41::Item> it;
      for (int b = 0; b < B; b++) it.push_back({&s[b], std::vector<int>(toks[b].begin() + T0, toks[b].begin() + T0 + lens(b)), false, true});
      m.step(it, lgp.data());
      int diff = 0, nonfin = 0;
      for (int b = 0; b < B; b++) {
        m.restore(s[b], sn[b]);
        std::vector<Dsv41::Item> a1{{&s[b], std::vector<int>(toks[b].begin() + T0, toks[b].begin() + T0 + lens(b)), false, true}};
        m.step(a1, la.data());
        const float* r = lgp.data() + (size_t)b * V;
        const bool d = memcmp(r, la.data(), (size_t)V * 4) != 0;
        float md = 0;
        for (int v = 0; v < V; v++) { nonfin += !std::isfinite(r[v]); md = std::max(md, std::fabs(r[v] - la[v])); }
        diff += d;
        printf("seq %d (%d rows): packed %s alone (max |d| %.4g, pick %d / %d)\n", b, lens(b), d ? "DIFFERS from" : "equals", md, amax(r), amax(la.data()));
      }
      printf("ds_batch_test --ragged: %d of %d sequences differ packed (%d rows in one step) vs alone; %d non-finite logits\n", diff, B, tot, nonfin);
      return diff || nonfin ? 1 : 0;
    }
    if (two_ends) {
      // Two STALE prompt-end chunks in one step (each sequence had a chunk that skipped the decoder half, so each end
      // grows to the cone's rows): rows after the cone ~2 x cone, more than "rows in + one cone". The scratch here is
      // sized for 2 x C step rows so that the step fits; its two logits rows must be finite and equal the same
      // sequences prefilled alone on the same cuts. Also prints fits() for a scratch of C step rows + one cone.
      const int Te = std::min(T, C + C / 2);  // one full chunk, then an end chunk of C / 2 rows
      std::vector<DsSeq> s(4);
      std::vector<float> lg2((size_t)2 * V), la((size_t)V);
      for (int b = 0; b < 4; b++) m.init_seq(s[b], Te + 16);
      for (int b = 0; b < 2; b++) {
        std::vector<Dsv41::Item> it{{&s[b], std::vector<int>(toks[b].begin(), toks[b].begin() + C), false, false}};
        m.step(it, la.data());
      }
      std::vector<Dsv41::Item> it2;
      for (int b = 0; b < 2; b++) it2.push_back({&s[b], std::vector<int>(toks[b].begin() + C, toks[b].begin() + Te), false, true});
      const int ra = m.rows_after(it2);
      printf("two ends: %d rows in, %d rows after the cone; scratch %d rows (a server with %d step rows + one cone: %d)\n",
             2 * (Te - C), ra, m.max_rows, C, m.max_rows - C);
      m.step(it2, lg2.data());
      int diff = 0, nonfin = 0;
      for (int b = 0; b < 2; b++) {
        std::vector<Dsv41::Item> a1{{&s[2 + b], std::vector<int>(toks[b].begin(), toks[b].begin() + C), false, false}};
        m.step(a1, la.data());
        std::vector<Dsv41::Item> a2{{&s[2 + b], std::vector<int>(toks[b].begin() + C, toks[b].begin() + Te), false, true}};
        m.step(a2, la.data());
        const float* r = lg2.data() + (size_t)b * V;
        const bool d = memcmp(r, la.data(), (size_t)V * 4) != 0;
        for (int v = 0; v < V; v++) nonfin += !std::isfinite(r[v]);
        diff += d;
        printf("seq %d: prompt-end logits %s alone (pick %d, alone %d)\n", b, d ? "DIFFER from" : "equal", amax(r), amax(la.data()));
      }
      printf("ds_batch_test --two-ends: %d of 2 sequences differ from alone; %d non-finite logits; %d rows after the cone\n", diff, nonfin, ra);
      return diff || nonfin ? 1 : 0;
    }
    if (mixed) {
      std::vector<DsSeq> s(2);
      DsSnap sn0;
      std::vector<float> lg((size_t)C * V);
      auto amax = [&](const float* r) { int b = 0; for (int v = 1; v < V; v++) if (r[v] > r[b]) b = v; return b; };
      for (int b = 0; b < 2; b++) m.init_seq(s[b], T + N + 16);
      for (int p = 0; p < T; p += C) {
        std::vector<Dsv41::Item> it{{&s[0], std::vector<int>(toks[0].begin() + p, toks[0].begin() + std::min(T, p + C))}};
        m.step(it, lg.data());
      }
      int cur = amax(lg.data());
      m.snapshot(s[0], sn0);
      std::vector<int> in;
      std::vector<std::vector<float>> L;
      int p1 = 0, nmix = 0, nonfin = 0;
      for (int k = 0; k < N; k++) {
        std::vector<Dsv41::Item> it{{&s[0], {cur}}};
        std::vector<Dsv41::Item> it1;  // --split: sequence 1's chunk as the next step
        if (p1 < T) {
          const int e = std::min(T, p1 + C - (split ? 0 : 1));
          (split ? it1 : it).push_back({&s[1], std::vector<int>(toks[1].begin() + p1, toks[1].begin() + e), false, e == T});
          p1 = e; nmix++;
        }
        in.push_back(cur);
        m.step(it, lg.data());
        if (!it1.empty()) { std::vector<float> l1((size_t)V); m.step(it1, l1.data()); }
        L.emplace_back(lg.begin(), lg.begin() + V);
        for (int v = 0; v < V; v++) nonfin += !std::isfinite(lg[v]);
        cur = amax(lg.data());
        printf("mixed step %d: seq 0 pick %d%s\n", k, cur, it.size() > 1 ? " (with a seq 1 chunk)" : !it1.empty() ? " (then a seq 1 chunk step)" : "");
      }
      m.restore(s[0], sn0);
      int diff = 0;
      for (int k = 0; k < N; k++) {
        std::vector<Dsv41::Item> it{{&s[0], {in[k]}}};
        m.step(it, lg.data());
        const bool d = memcmp(lg.data(), L[k].data(), (size_t)V * 4) != 0;
        diff += d;
        if (d) printf("  step %d differs alone (alone pick %d)\n", k, amax(lg.data()));
      }
      printf("ds_batch_test --mixed%s: %d of %d decode steps of seq 0 differ alone vs %s seq 1's prefill (%d %s steps, T %d, chunk %d); %d non-finite logits\n",
             split ? " --split" : "", diff, N, split ? "interleaved with" : "beside", nmix, split ? "chunk" : "mixed", T, C, nonfin);
      return diff || nonfin ? 1 : 0;
    }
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

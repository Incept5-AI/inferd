// stephost_test: host-only (no GPU, no model). core::StepHost must carry each sequence's tokens before its first row,
// so Flash-Next's PLE n-gram ids (NGram::ids reads tok[-1], tok[-2]) see the sequence's real history. P9a (f9a4e03)
// read them from StepHost::tokens, i.e. the previous sequence's rows (or memory before the vector for sequence 0):
// wrong n-gram contexts and run-to-run nondeterminism on Flash-Next (found 2026-11-21). This test fails on that code.
// Steps: decode rows of several sequences, prefill chunks starting at positions 0, 1, 2 and later, verify-style blocks,
// mixed in one step; each sequence's ids from StepHost::context() must equal the ids from its full history.
#include <cstdio>
#include <random>
#include "../src/core/step.h"
#include "../src/qwen4.h"

static int fails = 0;
#define CHECK(c, ...) do { if (!(c)) { fails++; fprintf(stderr, "FAIL: " __VA_ARGS__); fprintf(stderr, "\n"); } } while (0)

int main() {
  NGram ng;  // the real hash with made-up (prime) table sizes: 2-grams and 3-grams, 8 heads each
  ng.ngram = 3, ng.heads_per = 8, ng.heads = 16, ng.eos = 7;
  ng.mult[0] = 1000003, ng.mult[1] = 998244353, ng.mult[2] = 1000000007;
  int64_t total = 0;
  for (int h = 0, p = 101; h < ng.heads; h++) {
    while (!NGram::prime(++p)) {}
    ng.size.push_back(p);
    ng.offset.push_back(total);
    total += p;
  }
  std::mt19937 rng(11);
  const int S = 5, L = 64;
  std::vector<std::vector<int>> hist(S, std::vector<int>(L));
  for (auto& h : hist) for (auto& t : h) t = 100 + (int)(rng() % 5000);  // no EOS: every context token counts
  hist[3][20] = ng.eos;  // one EOS: the n-grams after it are cut there (same on both sides)
  std::vector<std::vector<int>> blocks(S);
  long checked = 0, old_diff = 0;
  core::StepHost host;
  std::vector<int> ctx;
  // per step: (pos0, n) for each sequence; covers pos0 0 / 1 / 2, chunk starts, decode rows and blocks
  const int plan[][S][2] = {
      {{0, 1}, {0, 4}, {0, 8}, {0, 2}, {0, 1}},
      {{1, 1}, {4, 1}, {8, 5}, {2, 6}, {1, 1}},
      {{2, 1}, {5, 3}, {13, 1}, {8, 16}, {2, 9}},
      {{3, 1}, {8, 1}, {14, 1}, {24, 1}, {11, 1}},
      {{4, 5}, {9, 2}, {15, 8}, {25, 1}, {12, 1}},
  };
  for (auto& step : plan) {
    std::vector<core::SeqStep> w;
    for (int s = 0; s < S; s++) w.push_back({s, &blocks[s], step[s][0], hist[s].data() + step[s][0], step[s][1]});
    host.assign(w);
    CHECK((int)host.seq_before.size() == S * core::StepHost::kCtxBefore, "seq_before size %zu", host.seq_before.size());
    for (int s = 0; s < S; s++) {
      const int p0 = step[s][0], n = step[s][1];
      host.context(s, ctx);
      CHECK((int)ctx.size() == n + 2, "seq %d context size %zu", s, ctx.size());
      for (int k = 0; k < n; k++) CHECK(ctx[2 + k] == hist[s][p0 + k], "seq %d row %d", s, k);
      for (int k = 1; k <= 2; k++)
        if (p0 >= k) CHECK(ctx[2 - k] == hist[s][p0 - k], "seq %d pos %d: token %d before = %d, history %d", s, p0, k, ctx[2 - k], hist[s][p0 - k]);
      std::vector<int> a((size_t)n * ng.heads), b(a.size()), o(a.size());
      ng.ids(ctx.data() + 2, p0, n, a.data());
      ng.ids(hist[s].data() + p0, p0, n, b.data());
      CHECK(a == b, "seq %d at %d: n-gram ids differ from the history's", s, p0);
      checked += n;
      // the P9a read (h.toks(s)[-1], [-2] = the previous sequence's rows): must differ where it applies. Only where those
      // rows exist: with fewer than min(p0, 2) rows before the sequence it read before the vector (ASan, 19 Dec).
      if (s > 0 && host.seq_row0[s] >= std::min(p0, 2)) {
        ng.ids(host.toks(s), p0, n, o.data());
        old_diff += p0 >= 1 && o != b;
      }
    }
  }
  CHECK(old_diff > 0, "the test does not distinguish the P9a read");
  printf("stephost_test: %ld rows checked, P9a read wrong on %ld sequence steps, %s\n", checked, old_diff,
         fails ? "FAILED" : "ok");
  return fails ? 1 : 0;
}

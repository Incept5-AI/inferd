// ds_depth_test: DSpark auto-depth (DsDepth, modes 2 and 3) must not get stuck at k = 0 (0.8.0, item 25).
// Host-only simulation, no GPU work: a drafter whose drafts match the output with probability p each, round times from
// the mode-3 prior shape. Phase 1 drives the pick to k = 0 with poor drafts; phase 2 makes the drafts good again and
// checks that drafting resumes within the request; phase 3 checks that a new request starts at the first depth.
// Before the fix, phase 2 and phase 3 never drafted again (llbench78: 5128 sampled rounds, 0 drafts proposed).
#include <cstdio>
#include <random>
#include <string>
#include "../src/models/dsv41/dspark.h"

static int run_mode(int mode) {
  DsDepth d(mode, 4);
  std::mt19937 rng(1234 + mode);
  std::uniform_real_distribution<double> u(0, 1);
  std::vector<int> out;
  const int W = 4, K = 4;
  int next_tok = 1;
  auto round = [&](double p, int& k_out) {
    const int k = d.choose(K);
    k_out = k;
    int a = 0;
    if (k > 0) {
      // full-depth drafts: the first `L` match the tokens the target will emit
      int L = 0;
      while (L < W && u(rng) < p) L++;
      int dr[W];
      for (int j = 0; j < W; j++) dr[j] = j < L ? next_tok + j : -1;
      d.note(out.size(), dr, W);
      a = std::min(L, k);
    }
    for (int j = 0; j <= a; j++) out.push_back(next_tok++);  // a accepted drafts + the target's own token
    d.resolve(out);
    d.update(k, a, 0.020 * DsDepth::kShape[k]);
  };
  int fails = 0, k = 0;
  d.new_request();
  // phase 1: drafts almost never match: the pick should reach 0
  int zeros = 0;
  for (int i = 0; i < 200; i++) { round(0.02, k); zeros += i >= 100 && k == 0; }
  printf("mode %d phase 1 (p 0.02): %d of the last 100 rounds at k = 0 (pick %d)\n", mode, zeros, d.cur);
  if (d.cur != 0) { printf("  FAIL: the pick did not reach 0 (the test needs it there)\n"); fails++; }

  // phase 2: drafts match again within the same request: drafting must resume (probes every 16th round at k = 0)
  int first_draft = -1, drafted = 0, late = 0;
  std::string trace;
  for (int i = 0; i < 400; i++) {
    round(0.9, k);
    if (k > 0) { drafted++; late += i >= 300; if (first_draft < 0) first_draft = i; }
    trace.push_back((char)('0' + k));
  }
  printf("mode %d phase 2 picks: %s\n", mode, trace.c_str());
  printf("mode %d phase 2 (p 0.9): first drafting round %d, %d of 400 rounds drafted, %d of the last 100\n", mode,
         first_draft, drafted, late);
  if (first_draft < 0 || first_draft > 16 || late < 95) { printf("  FAIL: drafting did not resume\n"); fails++; }
  // phase 3: back to 0, then a new request must start drafting at once
  for (int i = 0; i < 200; i++) round(0.02, k);
  d.new_request();
  round(0.9, k);
  printf("mode %d phase 3: the first round of a new request picks k = %d\n", mode, k);
  if (k == 0) { printf("  FAIL: a new request stayed at k = 0\n"); fails++; }
  return fails;
}

int main() {
  int fails = run_mode(2) + run_mode(3);
  printf(fails ? "ds_depth_test: FAIL\n" : "ds_depth_test: ok\n");
  return fails ? 1 : 0;
}

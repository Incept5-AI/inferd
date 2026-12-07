// Context-copy drafts (prompt lookup / n-gram drafting) beside the Flash-Next MTP head (COPY_DRAFT; -DFN builds only).
// Port of engine/src/copydraft.h (the Mac engine), adapted to this engine's order of work: here the MTP
// drafts are made at the start of a step (the fold pass yields d1), so the copy chain is planned *before* drafting and
// the MTP head stops its chain right after d1 when d1 equals the copy's first token (Drafter::stop_d1): the chain
// passes a copy cycle would throw away are not run.
//
// When the last `ng` tokens of a sequence (ending at its staged/bonus token) occurred earlier in the sequence (prompt or
// output), the tokens that followed that earlier occurrence are proposed as the continuation. A chain replaces the MTP
// drafts only when (COPY_CHECK) its first token equals the MTP head's own first draft d1 and the policy's expected
// tokens per ms beat the MTP cycle's. Verification is the usual greedy prefix match against the target's argmax, so the
// committed tokens are the target's whichever drafts were verified.
#pragma once
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unordered_map>
#include <utility>
#include <vector>

struct CopyIndex {
  std::vector<int> toks;                   // the sequence so far (prompt + generated), toks[i] at position i
  std::unordered_map<uint64_t, int> last;  // n-gram key -> the most recent position its last token sits at
  int upto = 0;                            // n-grams ending at positions < upto are in the map
  int ng = 3;

  static uint64_t key(const int* t, int n) {
    uint64_t h = 0x9E3779B97F4A7C15ull;
    for (int i = 0; i < n; i++) h = (h ^ (uint32_t)t[i]) * 0x100000001B3ull + (h >> 29);
    return h;
  }
  // Propose up to K tokens following toks[0..e] (e: the staged token's index). Returns the proposal length (0: no
  // match); match: how many tokens before the continuation agree with the end of the sequence (>= ng, capped at 64).
  int propose(int e, int K, std::vector<int>& out, int& match) {
    out.clear();
    match = 0;
    if (e >= (int)toks.size() || e + 1 < ng + 1 || K <= 0) return 0;
    for (; upto < e; upto++)  // index every n-gram that ends before e
      if (upto >= ng - 1) last[key(&toks[upto - ng + 1], ng)] = upto;
    auto it = last.find(key(&toks[e - ng + 1], ng));
    if (it == last.end()) return 0;
    const int p = it->second;
    for (int i = 0; i < ng; i++)
      if (toks[p - i] != toks[e - i]) return 0;  // hash collision
    match = ng;
    while (match < 64 && p - match >= 0 && toks[p - match] == toks[e - match]) match++;
    for (int i = 1; i <= K && p + i <= e; i++) out.push_back(toks[p + i]);
    return (int)out.size();
  }
};

// Whether (and how long) to verify a copy chain instead of the MTP head's drafts, by expected committed tokens per ms.
// Verify-step cost by rows (COPY_COST "rows:ms,...": a B=1 Flash-Next verify step on a DGX Spark) and per-token acceptance of
// copy drafts by match-length bucket (learned from every copy cycle, starting from the Mac's prior), against the MTP
// cycle's measured tokens / (verify rows' cost + its chain passes after the fold, COPY_PASS_MS each).
struct CopyPolicy {
  // measured 2026-11-24, a DGX Spark, fn_check spec SPEC_ROWS_TIME=1 (KV8 LM8 STATE=bf16, 1-3k context)
  std::vector<std::pair<int, double>> cost{{1, 45.0}, {2, 49.0}, {4, 58.0}, {7, 68.0}, {10, 73.0}, {12, 79.0}, {16, 89.0}};
  double pass_ms = 2.0;  // one MTP chain pass after the fold (draft ~13 ms for ~5 rows, ~5-7 ms with the fold only)
  static constexpr int NB = 5;
  double succ[NB], tried[NB];
  double mtp_tokens = 3.0, mtp_rows = 4.5;  // EMA of MTP cycles' committed tokens and verify rows
  CopyPolicy() {
    const double prior[NB] = {0.55, 0.7, 0.8, 0.88, 0.93};  // match 3-4, 5-8, 9-16, 17-32, 33+
    for (int b = 0; b < NB; b++) { tried[b] = 20; succ[b] = 20 * prior[b]; }
    if (const char* c = getenv("COPY_COST")) {
      cost.clear();
      for (const char* p = c; *p;) {
        int r = atoi(p);
        const char* q = strchr(p, ':');
        if (!q) break;
        cost.push_back({r, atof(q + 1)});
        p = strchr(q, ',');
        if (!p) break;
        p++;
      }
      if (cost.empty()) { fprintf(stderr, "COPY_COST: no rows:ms pairs in '%s'\n", c); exit(1); }
    }
    if (const char* c = getenv("COPY_PASS_MS")) pass_ms = atof(c);
  }
  static int bucket(int match) { return match <= 4 ? 0 : match <= 8 ? 1 : match <= 16 ? 2 : match <= 32 ? 3 : 4; }
  double t(double rows) const {  // linear interpolation in the cost table
    if (rows <= cost.front().first) return cost.front().second;
    for (size_t i = 1; i < cost.size(); i++)
      if (rows <= cost[i].first) {
        const auto [r0, t0] = cost[i - 1];
        const auto [r1, t1] = cost[i];
        return t0 + (t1 - t0) * (rows - r0) / (double)(r1 - r0);
      }
    const auto [r0, t0] = cost.back();
    return t0 * rows / r0;
  }
  double mtp_rate() const { return mtp_tokens / (t(mtp_rows) + pass_ms * std::max(0.0, mtp_rows - 2)); }
  // Copy drafts to verify (0: use the MTP head): the n <= avail maximising expected committed tokens per ms, if that
  // beats the MTP cycle. The first draft must still equal the MTP head's d1 (checked after drafting).
  int choose(int match, int avail) const {
    const int b = bucket(match);
    const double a = std::min(0.995, succ[b] / tried[b]);
    int best = 0;
    double bv = mtp_rate();
    double e = 1, ap = 1;  // expected committed tokens with n drafts: 1 + a + a^2 + ... + a^n
    for (int n = 1; n <= avail; n++) {
      ap *= a;
      e += ap;
      const double v = e / t(n + 1);
      if (v > bv) { bv = v; best = n; }
    }
    return best;
  }
  // After a copy cycle with n drafts that committed c tokens (c - 1 drafts accepted, then the bonus).
  void copy_done(int match, int n, int c) {
    const int b = bucket(match);
    succ[b] += c - 1;
    tried[b] += std::min(c, n);
  }
  void mtp_done(int c, int rows) {
    mtp_tokens = 0.95 * mtp_tokens + 0.05 * c;
    mtp_rows = 0.95 * mtp_rows + 0.05 * rows;
  }
};

// Knobs + policy + stats, shared by the scheduler and `fn_check spec`.
//   COPY_DRAFT  0 off (default), 1 adaptive (CopyPolicy), 2 always the longest chain (COPY_K)
//   COPY_SOLO   1 (default): only while a single sequence decodes; 0: any number of decoders
//   COPY_K      longest chain (default 15 = MAXP - 1: a verify block is at most MAXP rows, the GDN pending tape)
//   COPY_NG     n-gram length (3)
//   COPY_CHECK  1 (default): the chain's first token must equal the MTP head's d1; 0: trust the copy
struct CopyCtl {
  int on = 0, k = 15, ng = 3, check = 1;
  bool solo = true;
  CopyPolicy pol;
  long cycles = 0, committed = 0, drafted = 0, planned = 0, rejected_d1 = 0;
  explicit CopyCtl(int maxk) {
    auto ev = [](const char* n, int d) { const char* v = getenv(n); return v ? atoi(v) : d; };
    on = ev("COPY_DRAFT", 0);
    solo = ev("COPY_SOLO", 1) != 0;
    k = std::max(0, std::min(ev("COPY_K", maxk), maxk));
    ng = std::max(1, ev("COPY_NG", 3));
    check = ev("COPY_CHECK", 1);
    if (on) fprintf(stderr, "copy drafts: COPY_DRAFT=%d solo %d K %d ng %d check %d\n", on, (int)solo, k, ng, check);
  }
  bool active(int n_decoding) const { return on && k > 0 && n_decoding > 0 && (!solo || n_decoding == 1); }
  // Plan a chain for a sequence whose staged token sits at toks[e] (avail: the most drafts worth verifying). Returns the
  // chain length (out resized), 0 for none; match is kept for the policy update.
  int plan(CopyIndex& ix, int e, int avail, std::vector<int>& out, int& match) {
    ix.ng = ng;
    avail = std::min(avail, k);
    const int n = ix.propose(e, avail, out, match);
    if (n <= 0) { out.clear(); return 0; }
    const int c = on == 2 ? n : pol.choose(match, n);
    if (c <= 0) { out.clear(); return 0; }
    out.resize(c);
    planned++;
    return c;
  }
  // The token the MTP head's d1 must equal for the copy to be used (-1: no copy planned; -2: COPY_CHECK=0, any d1).
  int stop_token(const std::vector<int>& chain) const { return chain.empty() ? -1 : check ? chain[0] : -2; }
  // After drafting: keep the chain only if its first token is the MTP head's d1 (nd: MTP drafts proposed, >= 1).
  bool confirm(std::vector<int>& chain, const int* mtp_drafts, int nd) {
    if (chain.empty()) return false;
    if (check && (nd < 1 || mtp_drafts[0] != chain[0])) { chain.clear(); rejected_d1++; return false; }
    return true;
  }
  void done_copy(int match, int n, int c) { cycles++; committed += c; drafted += n; if (on == 1) pol.copy_done(match, n, c); }
  void done_mtp(int c, int rows) { pol.mtp_done(c, rows); }
};

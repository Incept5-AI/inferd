// lproc_test: host tests of src/core/logits_proc.h (the logits processing every server shares). Sampling lane, 25 Nov.
//   1. semantics: each step (allowed_token_ids, bad_words, logit_bias, min_tokens, repetition / frequency / presence)
//      against hand-computed values, in vLLM's order;
//   2. distribution: lproc::pick on processed logits vs an independent double-precision reference of the contract
//      (softmax(x / T), min_p, top_k, top_p), Pearson chi-squared over 200k draws per case;
//   3. history: whole 3-token generations with penalties / bad_words / min_tokens (State across tokens) vs the exact
//      joint distribution enumerated over a 6-token vocabulary, chi-squared on the 216 sequences;
//   4. parse: shapes and ranges refused with a reason, never thrown.
//   5. thinking budget (thinkstop, 19 Dec): forced ids at A.., greedy and sampled, never once the end token is written.
// Fixed seeds: the result is deterministic. Threshold: chi-squared p > 1e-6 (a correct sampler fails a case ~never;
// a wrong one by a few % fails by orders of magnitude at 200k draws).
#include <cassert>
#include <cstdio>
#include <functional>
#include <map>
#include "core/logits_proc.h"

static int fails = 0, checks = 0;
#define CHECK(c, ...) do { checks++; if (!(c)) { fails++; fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); fprintf(stderr, __VA_ARGS__); fprintf(stderr, "\n"); } } while (0)

// Upper tail of chi-squared(k): regularized Q(k/2, x/2) (series / continued fraction, Numerical Recipes).
static double gammq(double a, double x) {
  if (x <= 0) return 1;
  const double gln = std::lgamma(a);
  if (x < a + 1) {
    double ap = a, sum = 1 / a, del = sum;
    for (int n = 0; n < 10000; n++) { ap += 1; del *= x / ap; sum += del; if (std::fabs(del) < std::fabs(sum) * 1e-15) break; }
    return 1 - sum * std::exp(-x + a * std::log(x) - gln);
  }
  double b = x + 1 - a, c = 1 / 1e-300, d = 1 / b, h = d;
  for (int i = 1; i < 10000; i++) {
    const double an = -i * (i - a);
    b += 2;
    d = an * d + b; if (std::fabs(d) < 1e-300) d = 1e-300;
    c = b + an / c; if (std::fabs(c) < 1e-300) c = 1e-300;
    d = 1 / d;
    const double del = d * c;
    h *= del;
    if (std::fabs(del - 1) < 1e-15) break;
  }
  return std::exp(-x + a * std::log(x) - gln) * h;
}

// Pearson chi-squared of counts vs probabilities; cells with expected < 5 are pooled. Returns the p-value; a draw of
// a zero-probability outcome returns 0.
static double chi2_p(const std::map<long, long>& cnt, const std::map<long, double>& prob, long N, const char* name) {
  for (auto& [k, c] : cnt)
    if (!prob.count(k) || prob.at(k) <= 0) { fprintf(stderr, "%s: drew outcome %ld of probability 0 (%ld times)\n", name, k, c); return 0; }
  double x2 = 0, pool_e = 0, pool_o = 0;
  int cells = 0;
  for (auto& [k, p] : prob) {
    const double e = p * N, o = cnt.count(k) ? cnt.at(k) : 0;
    if (e < 5) { pool_e += e; pool_o += o; continue; }
    x2 += (o - e) * (o - e) / e;
    cells++;
  }
  if (pool_e > 0) { x2 += (pool_o - pool_e) * (pool_o - pool_e) / std::max(pool_e, 1e-12); cells++; }
  const int dof = std::max(1, cells - 1);
  const double p = gammq(dof / 2.0, x2 / 2);
  printf("  %-44s chi2 %9.2f dof %4d p %.3g\n", name, x2, dof, p);
  return p;
}

// The contract, independently: probabilities of each token under processed logits x (double precision, full sort).
static std::map<long, double> reference(const std::vector<float>& x, float T, float top_p, int top_k, float min_p) {
  const int V = (int)x.size();
  std::vector<int> ord(V);
  for (int i = 0; i < V; i++) ord[i] = i;
  std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) { return x[a] > x[b]; });  // ties: lower id first
  std::map<long, double> p;
  if (T <= 0) { p[ord[0]] = 1; return p; }
  std::vector<double> w(V);
  for (int i = 0; i < V; i++) w[i] = std::isfinite(x[i]) ? std::exp(((double)x[i] - x[ord[0]]) / T) : 0;
  std::vector<int> keep;
  for (int i : ord) {
    if (w[i] <= 0) break;
    if (min_p > 0 && w[i] < min_p * w[ord[0]] * (1 - 1e-6)) break;  // p_i / p_max < min_p
    keep.push_back(i);
  }
  if (top_k > 0 && (int)keep.size() > top_k) keep.resize(top_k);
  double Z = 0;
  for (int i : keep) Z += w[i];
  if (top_p < 1) {
    double acc = 0;
    size_t k = 0;
    for (; k < keep.size(); k++) { acc += w[keep[k]]; if (acc >= top_p * Z) { k++; break; } }
    keep.resize(std::min(k, keep.size()));
    Z = 0;
    for (int i : keep) Z += w[i];
  }
  for (int i : keep) p[i] = w[i] / Z;
  return p;
}

static void semantics() {
  const int V = 8;
  lproc::Params p;
  lproc::State s;
  std::vector<float> x;
  auto fresh = [&] { x = {2, -1, 0.5f, 3, -2, 1, 0, 4}; };
  // allowed_token_ids
  p = {}; p.allowed = {1, 3, 7};
  s.init(p, {}, V); fresh();
  lproc::apply(x.data(), V, p, s, 0, nullptr, 0);
  for (int i = 0; i < V; i++) CHECK((i == 1 || i == 3 || i == 7) ? std::isfinite(x[i]) : x[i] == -INFINITY, "allowed %d", i);
  // bad_words: single token always; two tokens only after the first was the last OUTPUT token (the prompt does not count)
  p = {}; p.bad = {{5}, {2, 6}};
  s.init(p, {2}, V); fresh();
  lproc::apply(x.data(), V, p, s, 0, nullptr, 0);
  CHECK(x[5] == -INFINITY && x[6] == 0, "bad_words before output: x5 %g x6 %g", x[5], x[6]);
  s.note(p, 2); fresh();
  lproc::apply(x.data(), V, p, s, 1, nullptr, 0);
  CHECK(x[5] == -INFINITY && x[6] == -INFINITY, "bad_words after 2: x6 %g", x[6]);
  s.note(p, 3); fresh();
  lproc::apply(x.data(), V, p, s, 2, nullptr, 0);
  CHECK(x[6] == 0, "bad_words after 2 3: x6 %g", x[6]);
  // logit_bias, then min_tokens (stop masked while generated < min_tokens)
  p = {}; p.bias = {{1, 5}, {7, -100}}; p.min_tokens = 2;
  s.init(p, {}, V); fresh();
  const int stop[] = {3};
  lproc::apply(x.data(), V, p, s, 1, stop, 1);
  CHECK(x[1] == 4 && x[7] == -96 && x[3] == -INFINITY, "bias/min_tokens: %g %g %g", x[1], x[7], x[3]);
  fresh();
  lproc::apply(x.data(), V, p, s, 2, stop, 1);
  CHECK(x[3] == 3, "min_tokens reached: x3 %g", x[3]);
  // repetition over prompt + output (positive divided, negative multiplied); frequency / presence over output only
  p = {}; p.repetition = 2; p.frequency = 0.5f; p.presence = 0.25f;
  s.init(p, {0, 1}, V);
  s.note(p, 3); s.note(p, 3); s.note(p, 4);
  fresh();
  lproc::apply(x.data(), V, p, s, 3, nullptr, 0);
  CHECK(x[0] == 1 && x[1] == -2, "repetition on prompt: %g %g", x[0], x[1]);
  CHECK(x[3] == 3.f / 2 - (0.5f * 2 + 0.25f), "rep + freq x2 + presence on 3: %g", x[3]);
  CHECK(x[4] == -2.f * 2 - (0.5f + 0.25f), "rep + freq x1 + presence on 4: %g", x[4]);
  CHECK(x[2] == 0.5f && x[7] == 4, "untouched: %g %g", x[2], x[7]);
  // the order: bias before repetition (vLLM: logits processors, then penalties)
  p = {}; p.bias = {{2, 1}}; p.repetition = 2;
  s.init(p, {2}, V); fresh();
  lproc::apply(x.data(), V, p, s, 0, nullptr, 0);
  CHECK(x[2] == (0.5f + 1) / 2, "bias then repetition: %g", x[2]);
  // greedy = argmax of the processed logits (first index on ties)
  std::mt19937_64 rng(1);
  p = {}; p.bias = {{0, 2}};
  s.init(p, {}, V); fresh();
  lproc::apply(x.data(), V, p, s, 0, nullptr, 0);
  CHECK(lproc::pick(x.data(), V, 0, 1, 0, 0, rng) == 0, "greedy tie -> lowest id");
  // inactive: nothing changes, State records nothing
  p = {};
  CHECK(!p.active() && !p.needs_row(), "default params are inactive");
  p.logprobs = 0;
  CHECK(!p.active() && p.needs_row(), "logprobs alone needs the row, processes nothing");
}

static void distribution() {
  printf("distribution (200k draws each):\n");
  const int V = 64;
  std::mt19937_64 g(7);
  std::normal_distribution<float> nd(0, 2);
  std::vector<float> base(V);
  for (auto& v : base) v = nd(g);
  struct Case { const char* name; float T, top_p; int top_k; float min_p; };
  const Case cases[] = {{"T 1", 1, 1, 0, 0}, {"T 0.7 top_k 20", 0.7f, 1, 20, 0}, {"T 1 top_p 0.9", 1, 0.9f, 0, 0},
                        {"T 1.3 top_k 40 top_p 0.8", 1.3f, 0.8f, 40, 0}, {"T 1 min_p 0.05", 1, 1, 0, 0.05f},
                        {"T 0.8 min_p 0.1 top_k 10 top_p 0.95", 0.8f, 0.95f, 10, 0.1f}};
  for (auto& c : cases) {
    lproc::Params p;
    p.min_p = c.min_p;
    p.bias = {{3, 2.5f}, {9, -1}};
    p.repetition = 1.3f;
    lproc::State s;
    s.init(p, {3, 4, 5}, V);
    std::vector<float> x = base;
    lproc::apply(x.data(), V, p, s, 0, nullptr, 0);
    auto ref = reference(x, c.T, c.top_p, c.top_k, c.min_p);
    std::mt19937_64 rng(1234);
    std::map<long, long> cnt;
    const long N = 200000;
    for (long n = 0; n < N; n++) cnt[lproc::pick(x.data(), V, c.T, c.top_p, c.top_k, c.min_p, rng)]++;
    char nm[96];
    snprintf(nm, sizeof nm, "pick %s (+bias, rep)", c.name);
    CHECK(chi2_p(cnt, ref, N, nm) > 1e-6, "%s", nm);
  }
  // Negative control: the same draws judged against a reference that leaves out one processing step (the bias of
  // +2.5 on token 3) must fail, or the test is blind.
  {
    lproc::Params p;
    p.bias = {{3, 2.5f}};
    lproc::State s;
    s.init(p, {}, V);
    std::vector<float> x = base;
    lproc::apply(x.data(), V, p, s, 0, nullptr, 0);
    std::mt19937_64 rng(1234);
    std::map<long, long> cnt;
    const long N = 200000;
    for (long n = 0; n < N; n++) cnt[lproc::pick(x.data(), V, 1, 1, 0, 0, rng)]++;
    CHECK(chi2_p(cnt, reference(base, 1, 1, 0, 0), N, "CONTROL (must fail): reference without bias") < 1e-6, "control not detected");
  }
}

// Whole generations: the exact joint law of 3 tokens (each step's distribution depends on the State the earlier
// tokens left), enumerated, vs sample_active driven exactly as a server drives it.
static void history() {
  printf("history (3-token sequences over V=6, 200k each):\n");
  const int V = 6, L = 3;
  const std::vector<float> row = {1.0f, 0.6f, 0.3f, 0.0f, -0.4f, 0.8f};
  const std::vector<int> prompt = {0, 4};
  const int stop[] = {5};
  struct Case { const char* name; lproc::Params p; float T; int top_k; float top_p; };
  std::vector<Case> cases;
  { lproc::Params p; p.frequency = 0.7f; p.presence = 0.3f; cases.push_back({"frequency + presence", p, 1, 0, 1}); }
  { lproc::Params p; p.repetition = 1.8f; cases.push_back({"repetition (prompt + output)", p, 0.9f, 0, 1}); }
  { lproc::Params p; p.bad = {{1, 2}, {3}}; p.bias = {{2, 1.5f}}; cases.push_back({"bad_words + bias", p, 1, 0, 1}); }
  { lproc::Params p; p.min_tokens = 2; p.frequency = 0.4f; cases.push_back({"min_tokens + frequency", p, 1.2f, 4, 1}); }
  { lproc::Params p; p.allowed = {0, 1, 2, 5}; p.presence = 1; p.min_p = 0.2f; cases.push_back({"allowed + presence + min_p", p, 1, 0, 0.9f}); }
  for (auto& c : cases) {
    // exact: recursive enumeration (a stop token ends the sequence: encoded as 5 then padding 6s)
    std::map<long, double> exact;
    std::function<void(lproc::State&, std::vector<int>&, double)> rec = [&](lproc::State& s, std::vector<int>& seq, double pr) {
      if ((int)seq.size() == L || (!seq.empty() && seq.back() == 5)) {
        long key = 0;
        for (int k = 0; k < L; k++) key = key * 7 + (k < (int)seq.size() ? seq[k] : 6);
        exact[key] += pr;
        return;
      }
      std::vector<float> x = row;
      lproc::apply(x.data(), V, c.p, s, (int)seq.size(), stop, 1);
      for (auto& [t, q] : reference(x, c.T, c.top_p, c.top_k, c.p.min_p)) {
        lproc::State s2 = s;
        if (t != 5) s2.note(c.p, (int)t);
        seq.push_back((int)t);
        rec(s2, seq, pr * q);
        seq.pop_back();
      }
    };
    lproc::State s0;
    s0.init(c.p, prompt, V);
    std::vector<int> seq;
    rec(s0, seq, 1);
    std::mt19937_64 rng(99);
    std::map<long, long> cnt;
    const long N = 200000;
    for (long n = 0; n < N; n++) {
      lproc::State s;
      s.init(c.p, prompt, V);
      std::vector<int> out;
      while ((int)out.size() < L) {
        const int t = lproc::sample_active(row.data(), V, c.p, s, (int)out.size(), stop, 1, c.T, c.top_p, c.top_k, rng);
        out.push_back(t);
        if (t == 5) break;  // a stop id: the servers end here and never note it
        s.note(c.p, t);
      }
      long key = 0;
      for (int k = 0; k < L; k++) key = key * 7 + (k < (int)out.size() ? out[k] : 6);
      cnt[key]++;
    }
    CHECK(chi2_p(cnt, exact, N, c.name) > 1e-6, "%s", c.name);
  }
}

static void parsing() {
  auto P = [](const char* js, int V = 100) {
    lproc::Params p;
    return lproc::parse(json::parse(js), p, V);
  };
  CHECK(P("{}").empty(), "empty ok");
  CHECK(P("{\"presence_penalty\":1,\"frequency_penalty\":-1,\"repetition_penalty\":1.2,\"min_p\":0.1,\"min_tokens\":3,"
          "\"logprobs\":5,\"logit_bias\":[[1,2.5]],\"allowed_token_ids\":[3,1,3],\"bad_words\":[[4],[5,6]]}").empty(), "full ok");
  CHECK(!P("{\"presence_penalty\":3}").empty(), "presence range");
  CHECK(!P("{\"repetition_penalty\":0}").empty(), "repetition range");
  CHECK(!P("{\"min_p\":\"x\"}").empty(), "min_p type");
  CHECK(!P("{\"logit_bias\":[[100,1]]}").empty(), "bias id range");
  CHECK(!P("{\"logit_bias\":[[1,101]]}").empty(), "bias value range");
  CHECK(!P("{\"logit_bias\":{\"1\":2}}").empty(), "bias shape");
  CHECK(!P("{\"allowed_token_ids\":[]}").empty(), "allowed empty");
  CHECK(!P("{\"allowed_token_ids\":[100]}").empty(), "allowed range");
  CHECK(!P("{\"bad_words\":[[]]}").empty(), "bad_words empty word");
  CHECK(!P("{\"bad_words\":[1]}").empty(), "bad_words shape");
  CHECK(!P("{\"logprobs\":21}").empty(), "logprobs range");
  CHECK(!P("{\"min_tokens\":1.5}").empty(), "min_tokens integral");
  lproc::Params p;
  lproc::parse(json::parse("{\"allowed_token_ids\":[3,1,3]}"), p, 100);
  CHECK(p.allowed == std::vector<int>({1, 3}), "allowed sorted unique");
}

// IDEAS #114: seeds never throw; integers wrap modulo 2^64, everything else is refused.
static void seeds() {
  auto S = [](const char* js, uint64_t& o) { return lproc::seed_of(json::parse(js)["seed"], o); };
  uint64_t o = 0;
  CHECK(S("{\"seed\":42}", o).empty() && o == 42, "seed 42");
  CHECK(S("{\"seed\":-1}", o).empty() && o == ~0ull, "seed -1 -> 2^64 - 1");
  CHECK(S("{\"seed\":9223372036854775807}", o).empty() && o == 9223372036854775807ull, "seed INT64_MAX");
  CHECK(S("{\"seed\":9223372036854775808}", o).empty() && o == 9223372036854775808ull, "seed INT64_MAX + 1 (serve.py seed + k)");
  CHECK(S("{\"seed\":18446744073709551615}", o).empty() && o == ~0ull, "seed 2^64 - 1");
  CHECK(S("{\"seed\":18446744073709551616}", o).empty() && o == 0, "seed 2^64 wraps to 0");
  CHECK(S("{\"seed\":1e30}", o).empty(), "seed 1e30 (integral double) wraps");
  CHECK(!S("{\"seed\":1.5}", o).empty(), "seed 1.5 refused");
  CHECK(!S("{\"seed\":\"x\"}", o).empty(), "seed string refused");
  CHECK(!S("{\"seed\":true}", o).empty(), "seed bool refused");
}

// A whole generation under a thinking budget: the "model" prefers token 2 everywhere; ids 6, 7 are the bridge, 5 the end.
static void think_budget() {
  const int V = 8;
  lproc::Params p;
  std::string why = lproc::parse(json::parse("{\"think_budget\":{\"at\":3,\"end\":5,\"force\":[6,7,5]}}"), p, V);
  CHECK(why.empty() && p.active() && p.tb_at == 3 && p.tb_force.size() == 3, "parse: %s", why.c_str());
  for (float temp : {0.f, 1.f}) {
    lproc::State s;
    s.init(p, {0, 1}, V);
    std::mt19937_64 rng(7);
    std::vector<int> out;
    for (int g = 0; g < 10; g++) {
      std::vector<float> x = {0, 0, 9, 0, 0, -1, -1, -1};
      lproc::apply(x.data(), V, p, s, g, nullptr, 0);
      const int t = lproc::pick(x.data(), V, temp, 1, 0, 0, rng);
      out.push_back(t);
      s.note(p, t);
    }
    CHECK(out[0] == 2 && out[2] == 2 && out[3] == 6 && out[4] == 7 && out[5] == 5 && out[6] == 2 && out[9] == 2 && s.tb_done,
          "forced 6 7 5 at 3..5 (T %g): %d %d %d %d %d %d", temp, out[2], out[3], out[4], out[5], out[6], out[9]);
  }
  {  // the model writes the end token itself before the budget: never cut
    lproc::State s;
    s.init(p, {}, V);
    s.note(p, 2);
    s.note(p, 5);
    std::vector<float> x = {0, 0, 9, 0, 0, -1, -1, -1};
    lproc::apply(x.data(), V, p, s, 3, nullptr, 0);
    CHECK(x[2] == 9 && x[6] == -1, "no cut after a natural end: %g %g", x[2], x[6]);
  }
  lproc::Params q;
  CHECK(!lproc::parse(json::parse("{\"think_budget\":{\"at\":3,\"end\":5,\"force\":[6,7]}}"), q, V).empty(), "force must end with end");
  lproc::Params r;
  CHECK(!lproc::parse(json::parse("{\"think_budget\":{\"at\":-1,\"end\":5,\"force\":[5]}}"), r, V).empty(), "at < 0 refused");
  lproc::Params u;
  CHECK(!lproc::parse(json::parse("{\"think_budget\":{\"at\":1,\"end\":9,\"force\":[9]}}"), u, V).empty(), "end out of range refused");
  lproc::Params w;
  CHECK(!lproc::parse(json::parse("{\"think_budget\":3}"), w, V).empty(), "non-object refused");
}

int main() {
  semantics();
  think_budget();
  parsing();
  distribution();
  history();
  seeds();
  printf("lproc_test: %d/%d checks passed\n", checks - fails, checks);
  return fails ? 1 : 0;
}

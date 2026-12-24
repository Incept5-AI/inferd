// vLLM's per-request logits processing, one implementation for every server that samples on the host (the core
// scheduler, ink_server, glm5f_server, ds_server). Sampling lane, 2026-11-25.
//
// Order (vLLM V1 Sampler.forward, raw logits in float):
//   allowed_token_ids (every other token -inf), bad_words (the last token of a word whose earlier tokens the OUTPUT
//   ends with: -inf), logit_bias (added), min_tokens (stop ids -inf until that many tokens), repetition_penalty (prompt
//   + output tokens: positive logits divided, negative multiplied), frequency / presence (output token counts), then
//   temperature, min_p (drop below p_max * min_p), top_k, top_p (src/core/sampling.h draw). Greedy is the argmax of
//   the processed logits (the first index on ties).
// A request with any of these set is "active": servers sample it on the host from the full logits row, one token
// per step, never from GPU picks, pipelined picks or drafts (none of those paths sees per-token history). Logprobs
// are always the RAW target model's (vLLM's default raw_logprobs), so they need the logits row but not processing.
//
// Thinking budget (lane thinkstop, 19 Dec; serve.py's `thinking_budget`): "think_budget":{"at":A,"end":E,"force":[...]}.
// While the reply has not written E (the model's end-of-thinking token), output tokens A, A+1, ... are forced to
// force[0], force[1], ... (every other token -inf; the last forced id is E), so the model leaves its reasoning after A
// tokens and continues into its answer in the same sequence: no re-prefill. A model that writes E before A is never cut.
// The front end computes A from the request (an absolute budget, or an offset from this request's end) and the bridge
// text. Like every other field here it makes the request active (host sampler, one token per step).
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <mutex>
#include <random>
#include <string>
#include <utility>
#include <vector>
#include "json.h"
#include "sampling.h"

namespace lproc {

constexpr int kMaxBias = 1024, kMaxAllowed = 1 << 20, kMaxBad = 256, kMaxBadLen = 64, kMaxLogprobs = 20;

struct Params {
  float presence = 0, frequency = 0, repetition = 1, min_p = 0;
  std::vector<std::pair<int, float>> bias;  // logit_bias
  std::vector<int> allowed;                 // allowed_token_ids, sorted and unique (empty: every token)
  std::vector<std::vector<int>> bad;        // bad_words as token sequences
  int min_tokens = 0;
  int logprobs = -1;                        // >= 0: each token event carries ,"lp":[...] with the top N
  int tb_at = -1, tb_end = -1;              // thinking budget: the first forced output index (-1: off), the end token
  std::vector<int> tb_force;                // the forced ids (bridge + end token; the last one is tb_end)
  bool active() const {
    return presence != 0 || frequency != 0 || repetition != 1 || min_p > 0 || !bias.empty() || min_tokens > 0 ||
           !allowed.empty() || !bad.empty() || tb_at >= 0;
  }
  bool needs_row() const { return active() || logprobs >= 0; }  // the host must see the row's logits
};

// Per-request history the penalties and bad_words read.
struct State {
  std::vector<std::pair<int, int>> out_n;  // (token, count) over the output (frequency / presence)
  std::vector<uint8_t> seen;               // repetition_penalty: tokens in prompt + output ([vocab], lazily)
  std::vector<int> seen_ids;
  std::vector<int> out;                    // the output tokens (bad_words only)
  bool tb_done = false;                    // thinking budget: the reply has written the end-of-thinking token
  void note_seen(int t) {
    if (t >= 0 && t < (int)seen.size() && !seen[t]) { seen[t] = 1; seen_ids.push_back(t); }
  }
  void init(const Params& p, const std::vector<int>& prompt, int V) {
    out_n.clear(); seen.clear(); seen_ids.clear(); out.clear();
    tb_done = false;
    if (p.repetition != 1) {
      seen.assign(V, 0);
      for (int t : prompt) note_seen(t);
    }
  }
  // Every delivered output token of an active request, in order.
  void note(const Params& p, int t) {
    if (!p.active()) return;
    if (p.tb_at >= 0 && t == p.tb_end) tb_done = true;
    if (!seen.empty()) note_seen(t);
    auto it = std::find_if(out_n.begin(), out_n.end(), [&](auto& e) { return e.first == t; });
    if (it == out_n.end()) out_n.push_back({t, 1});
    else it->second++;
    if (!p.bad.empty()) out.push_back(t);
  }
};

// Range checks shared by every server: "" or the reason (callers answer "error: bad request: <reason>").
inline std::string check(const Params& p, int V) {
  auto fin = [](float x, float lo, float hi) { return std::isfinite(x) && x >= lo && x <= hi; };
  if (!fin(p.presence, -2, 2) || !fin(p.frequency, -2, 2) || !fin(p.repetition, 1e-3f, 100) || !fin(p.min_p, 0, 1) ||
      p.min_tokens < 0 || p.logprobs < -1 || p.logprobs > kMaxLogprobs)
    return "penalties in [-2, 2], repetition_penalty in (0, 100], min_p in [0, 1], min_tokens >= 0, logprobs -1..20";
  if (p.bias.size() > (size_t)kMaxBias) return "logit_bias: at most 1024 entries";
  for (auto& [t, b] : p.bias)
    if (t < 0 || t >= V || !fin(b, -100, 100)) return "logit_bias ids in [0, vocab), biases in [-100, 100]";
  if (p.allowed.size() > (size_t)kMaxAllowed) return "allowed_token_ids: too many";
  for (int t : p.allowed)
    if (t < 0 || t >= V) return "allowed_token_ids must lie in [0, vocab)";
  if (p.bad.size() > (size_t)kMaxBad) return "bad_words: at most 256 token sequences";
  for (auto& w : p.bad) {
    if (w.empty() || w.size() > (size_t)kMaxBadLen) return "bad_words: token sequences of 1..64 ids";
    for (int t : w)
      if (t < 0 || t >= V) return "bad_words ids must lie in [0, vocab)";
  }
  if (p.tb_at >= 0) {
    if (p.tb_force.empty() || p.tb_force.size() > (size_t)kMaxBadLen || p.tb_force.back() != p.tb_end)
      return "think_budget: force must be 1..64 ids ending with its end token";
    for (int t : p.tb_force)
      if (t < 0 || t >= V) return "think_budget ids must lie in [0, vocab)";
  }
  return "";
}

// Reads the protocol fields ("presence_penalty", "frequency_penalty", "repetition_penalty", "min_p", "min_tokens",
// "logprobs", "logit_bias":[[id,bias],...], "allowed_token_ids":[id,...], "bad_words":[[id,...],...]) and checks them.
// Returns "" or the reason. Malformed shapes are reasons too (never thrown).
inline std::string parse(const json::Value& v, Params& p, int V) {
  try {
    auto num = [&](const char* k, float& dst) {
      if (!v.has(k)) return;
      if (v[k].type != json::Value::Num) throw std::runtime_error(std::string(k) + " must be a number");
      dst = (float)v[k].n;
    };
    num("presence_penalty", p.presence);
    num("frequency_penalty", p.frequency);
    num("repetition_penalty", p.repetition);
    num("min_p", p.min_p);
    if (v.has("min_tokens")) p.min_tokens = v["min_tokens"].i();
    if (v.has("logprobs")) p.logprobs = v["logprobs"].i();
    if (v.has("logit_bias")) {
      if (v["logit_bias"].type != json::Value::Arr) throw std::runtime_error("logit_bias must be [[id, bias], ...]");
      for (auto& e : v["logit_bias"].a) {
        if (e.type != json::Value::Arr || e.a.size() != 2 || e.a[1].type != json::Value::Num)
          throw std::runtime_error("logit_bias must be [[id, bias], ...]");
        p.bias.push_back({e.a[0].i(), (float)e.a[1].n});
      }
    }
    if (v.has("allowed_token_ids")) {
      if (v["allowed_token_ids"].type != json::Value::Arr || v["allowed_token_ids"].a.empty())
        throw std::runtime_error("allowed_token_ids must be a non-empty list of ids");
      for (auto& e : v["allowed_token_ids"].a) p.allowed.push_back(e.i());
      std::sort(p.allowed.begin(), p.allowed.end());
      p.allowed.erase(std::unique(p.allowed.begin(), p.allowed.end()), p.allowed.end());
    }
    if (v.has("bad_words")) {
      if (v["bad_words"].type != json::Value::Arr) throw std::runtime_error("bad_words must be [[id, ...], ...]");
      for (auto& w : v["bad_words"].a) {
        if (w.type != json::Value::Arr) throw std::runtime_error("bad_words must be [[id, ...], ...]");
        std::vector<int> ids;
        for (auto& e : w.a) ids.push_back(e.i());
        p.bad.push_back(std::move(ids));
      }
    }
    if (v.has("think_budget")) {  // {"at":A,"end":E,"force":[ids...]} (see the header)
      const json::Value& b = v["think_budget"];
      if (b.type != json::Value::Obj || !b.has("at") || !b.has("end") || !b.has("force") || b["force"].type != json::Value::Arr)
        throw std::runtime_error("think_budget must be {\"at\": N, \"end\": id, \"force\": [ids]}");
      p.tb_at = b["at"].i();
      p.tb_end = b["end"].i();
      if (p.tb_at < 0) throw std::runtime_error("think_budget.at must be >= 0");
      for (auto& e : b["force"].a) p.tb_force.push_back(e.i());
    }
  } catch (const std::exception& e) {
    return e.what();
  }
  return check(p, V);
}

// The masks that come before logit_bias (allowed_token_ids, bad_words), in place on float logits x[V].
inline void mask(float* x, int V, const Params& p, const int* out, int n_out) {
  if (!p.allowed.empty()) {
    size_t k = 0;
    for (int i = 0; i < V; i++) {
      if (k < p.allowed.size() && p.allowed[k] == i) { k++; continue; }
      x[i] = -INFINITY;
    }
  }
  for (auto& w : p.bad) {  // vLLM V1 apply_bad_words: the prefix must match the last tokens of the output
    const int L = (int)w.size() - 1;
    if (L > n_out) continue;
    bool match = true;
    for (int j = 0; j < L && match; j++) match = out[n_out - L + j] == w[j];
    if (match) x[w.back()] = -INFINITY;
  }
}

// Every processing step, in place on float logits x[V] (the raw row converted to float). generated: output tokens so
// far; stop: the request's stop ids (masked until min_tokens).
inline void apply(float* x, int V, const Params& p, const State& s, int generated, const int* stop, int n_stop) {
  // thinking budget: output index generated is forced (the model's logit for the forced id is kept, every other -inf)
  if (p.tb_at >= 0 && !s.tb_done && generated >= p.tb_at && generated - p.tb_at < (int)p.tb_force.size()) {
    const int f = p.tb_force[generated - p.tb_at];
    const float keep = std::isfinite(x[f]) ? x[f] : 0.f;
    for (int i = 0; i < V; i++) x[i] = -INFINITY;
    x[f] = keep;
    return;
  }
  mask(x, V, p, s.out.data(), (int)s.out.size());
  for (auto& [t, b] : p.bias) x[t] += b;
  if (generated < p.min_tokens)
    for (int k = 0; k < n_stop; k++) if (stop[k] >= 0 && stop[k] < V) x[stop[k]] = -INFINITY;
  if (p.repetition != 1)
    for (int t : s.seen_ids) x[t] = x[t] > 0 ? x[t] / p.repetition : x[t] * p.repetition;
  for (auto& [t, n] : s.out_n) x[t] -= p.frequency * n + p.presence;
}

// Draw from processed float logits x[V] (the contract of sampling::sample, plus min_p before top_k / top_p).
inline int pick(const float* x, int V, float temp, float top_p, int top_k, float min_p, std::mt19937_64& rng) {
  int best = 0;
  for (int i = 1; i < V; i++) if (x[i] > x[best]) best = i;
  if (temp <= 0 || !std::isfinite(x[best])) return best;
  float lo = x[best] - sampling::kSpan * temp;
  if (min_p > 0) lo = std::max(lo, x[best] + temp * std::log(min_p));
  static thread_local std::vector<std::pair<float, int>> c;
  c.clear();
  for (int i = 0; i < V; i++) if (x[i] >= lo) c.push_back({x[i], i});
  const int t = sampling::draw(c, temp, top_p, top_k, rng);
  return t < 0 ? best : t;
}

// Logprobs of token t under a raw logits row (log-softmax over the whole vocabulary), plus the top n, as the JSON
// members of its token event: ,"lp":[LP,[id,LP,...]]. -inf is written as -9999 (vLLM's convention). at(i): logit i.
template <class At>
inline std::string logprob_json(At at, int V, int t, int n) {
  float mx = -INFINITY;
  for (int i = 0; i < V; i++) mx = std::max(mx, at(i));
  double Z = 0;
  for (int i = 0; i < V; i++) Z += std::exp((double)at(i) - mx);
  const double lz = mx + std::log(Z);
  auto lp = [&](int i) {
    const double v = at(i) - lz;
    return std::isfinite(v) ? std::max(v, -9999.0) : -9999.0;
  };
  std::vector<std::pair<float, int>> top;  // the n largest, descending (ties: lower id first)
  for (int i = 0; i < V && n > 0; i++) {
    std::pair<float, int> e{at(i), i};
    if ((int)top.size() == n && !sampling::desc(e, top.back())) continue;
    top.insert(std::upper_bound(top.begin(), top.end(), e, sampling::desc), e);
    if ((int)top.size() > n) top.pop_back();
  }
  char b[64];
  snprintf(b, sizeof b, ",\"lp\":[%.7g,[", lp(t));
  std::string o = b;
  for (size_t k = 0; k < top.size(); k++) {
    snprintf(b, sizeof b, "%s%d,%.7g", k ? "," : "", top[k].second, lp(top[k].second));
    o += b;
  }
  return o + "]]";
}

// The branch servers' whole host sampler for an active request: process a copy of the float row, then pick.
inline int sample_active(const float* row, int V, const Params& p, const State& s, int generated, const int* stop,
                         int n_stop, float temp, float top_p, int top_k, std::mt19937_64& rng) {
  static thread_local std::vector<float> x;
  x.assign(row, row + V);
  apply(x.data(), V, p, s, generated, stop, n_stop);
  return pick(x.data(), V, temp, top_p, top_k, p.min_p, rng);
}

// An unseeded request's generator seed (0.8.2, user decision 22 Dec 2026): drawn from one generator per server process,
// seeded from std::random_device, so unseeded replies differ between requests AND between server restarts (until
// 0.8.1 it was the request id x 0x9E3779B97F4A7C15, and request ids restart with the server, so a fresh server repeated
// the previous one's "random" replies). Kept below 2^53: the logged value, sent back as the request's "seed", replays
// the request exactly on every path (a JSON double holds it exactly). An explicit seed is unchanged (seed_of).
inline uint64_t fresh_seed() {
  static std::mutex mu;
  static std::mt19937_64 g{((uint64_t)std::random_device{}() << 32) ^ (uint64_t)std::random_device{}()};
  std::lock_guard<std::mutex> lk(mu);
  return g() & ((1ull << 53) - 1);
}
// One log line per request with its effective seed (stderr = the engine log): "<who>: req <id> seed <s> (given)" or
// "(generated)". A generated seed sent back as "seed" reproduces the reply.
inline void log_seed(const char* who, unsigned long long id, uint64_t seed, bool given) {
  fprintf(stderr, "%s: req %llu seed %llu (%s)\n", who, id, (unsigned long long)seed, given ? "given" : "generated");
}
// A request's "seed" as the RNG's 64-bit seed (IDEAS #114, 28 Nov): any integer is taken modulo 2^64 (exact int64, exact
// values up to 2^64 - 1, and larger integral numbers reduced from the double), so serve.py's seed + k for n > 1 choices can
// never make a server throw. Returns "" or the reason (the server answers "error: bad request: ..."): a seed must be an
// integral number. Before this the per-model servers read it with json::Value::i64(), which throws out of their read loop.
inline std::string seed_of(const json::Value& v, uint64_t& out) {
  if (v.type == json::Value::Num) {
    if (v.exact) { out = (uint64_t)v.ll; return ""; }
    if (v.uexact) { out = (uint64_t)v.ull; return ""; }
    const double n = v.n;
    if (std::isfinite(n) && n == std::floor(n)) {
      double r = std::fmod(n, 18446744073709551616.0);  // 2^64; exact for integral doubles
      if (r < 0) r += 18446744073709551616.0;
      out = r >= 9223372036854775808.0 ? (uint64_t)(r - 9223372036854775808.0) + (1ull << 63) : (uint64_t)r;
      return "";
    }
  }
  return "seed must be an integer";
}

}  // namespace lproc

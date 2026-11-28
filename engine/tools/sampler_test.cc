// sampler_test (host-only): the per-model servers' host sampler as seeded token streams, one section per server, over a
// grid of temperature / top_p / top_k / seed / logits-processing settings and synthetic logits rows (ties included).
//
// RECORDING STAGE (Phase D slice 2, S4 "before"): this version drives VERBATIM copies of the four servers' sample()
// functions (namespace legacy, from srvloop-rb = sampling ea7e2be + knobs + srvloop S1-S3) and writes the streams to
// tools/testdata/sampler_golden.txt. The next commit replaces them with srv::sample (src/core/srv_proto.h), which every
// per-model server then calls, and checks it against that file: same seeds, same tokens.
//   build/sampler_test             # compare with tools/testdata/sampler_golden.txt
//   build/sampler_test --record F  # write the output to F
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <vector>
#include "core/json.h"
#include "core/logits_proc.h"
#include "core/srv_proto.h"

namespace {

struct Req : srv::Stream {
  bool processed() const { return proc.active(); }
};

namespace legacy {
// ---- hy4_server.mm ----
int hy4_sample(const float* lg, int V, Req& r) {
  if (r.proc.active()) {
    const std::vector<int> stop(r.stop.begin(), r.stop.end());
    return lproc::sample_active(lg, V, r.proc, r.pst, (int)r.gen.size(), stop.data(), (int)stop.size(), r.temperature,
                                r.top_p, r.top_k, r.rng);
  }
  if (r.temperature > 0.f && (r.top_k <= 0 || r.top_k > 1024))
    return lproc::pick(lg, V, r.temperature, r.top_p, r.top_k, 0, r.rng);
  int best = 0;
  for (int i = 1; i < V; i++) if (lg[i] > lg[best]) best = i;
  if (r.temperature <= 0.f) return best;
  std::vector<std::pair<float, int>> c(V);
  for (int i = 0; i < V; i++) c[i] = {lg[i] / r.temperature, i};
  int k = std::min(r.top_k > 0 ? r.top_k : V, 1024);
  std::partial_sort(c.begin(), c.begin() + k, c.end(), [](auto& a, auto& b) { return a.first > b.first; });
  double mx = c[0].first, sum = 0;
  std::vector<double> p(k);
  for (int i = 0; i < k; i++) sum += p[i] = std::exp(c[i].first - mx);
  double cum = 0;
  int kk = k;
  for (int i = 0; i < k; i++) { cum += p[i] / sum; if (cum >= r.top_p) { kk = i + 1; break; } }
  double tot = 0;
  for (int i = 0; i < kk; i++) tot += p[i];
  double u = std::uniform_real_distribution<double>(0, tot)(r.rng);
  for (int i = 0; i < kk; i++) { u -= p[i]; if (u <= 0) return c[i].second; }
  return c[kk - 1].second;
}
// ---- ink_server.mm ----
int ink_sample_processed(const std::vector<float>& lg, Req& r) {
  const std::vector<int> stop(r.stop.begin(), r.stop.end());
  return lproc::sample_active(lg.data(), (int)lg.size(), r.proc, r.pst, (int)r.gen.size(), stop.data(), (int)stop.size(),
                              r.temperature, r.top_p, r.top_k, r.rng);
}
int ink_sample(const std::vector<float>& lg, Req& r) {
  if (r.processed()) return ink_sample_processed(lg, r);
  if (r.temperature > 0.f && (r.top_k <= 0 || r.top_k > 1024))
    return lproc::pick(lg.data(), (int)lg.size(), r.temperature, r.top_p, r.top_k, 0, r.rng);
  int best = 0;
  for (int i = 1; i < (int)lg.size(); i++) if (lg[i] > lg[best]) best = i;
  if (r.temperature <= 0.f) return best;
  std::vector<std::pair<float, int>> c;
  c.reserve(lg.size());
  for (int i = 0; i < (int)lg.size(); i++) c.push_back({lg[i] / r.temperature, i});
  int k = r.top_k > 0 ? std::min(r.top_k, (int)c.size()) : (int)c.size();
  std::partial_sort(c.begin(), c.begin() + std::min(k, 1024), c.end(), [](auto& a, auto& b) { return a.first > b.first; });
  k = std::min(k, 1024);
  double mx = c[0].first, sum = 0;
  std::vector<double> p(k);
  for (int i = 0; i < k; i++) sum += p[i] = std::exp(c[i].first - mx);
  double cum = 0;
  int kk = k;
  for (int i = 0; i < k; i++) { cum += p[i] / sum; if (cum >= r.top_p) { kk = i + 1; break; } }
  double tot = 0;
  for (int i = 0; i < kk; i++) tot += p[i];
  double u = std::uniform_real_distribution<double>(0, tot)(r.rng);
  for (int i = 0; i < kk; i++) { u -= p[i]; if (u <= 0) return c[i].second; }
  return c[kk - 1].second;
}
// ---- glm5f_server.mm ----
int glm_sample(const std::vector<float>& lg, Req& r) {
  if (r.proc.active()) {
    const std::vector<int> stop(r.stop.begin(), r.stop.end());
    return lproc::sample_active(lg.data(), (int)lg.size(), r.proc, r.pst, (int)r.gen.size(), stop.data(),
                                (int)stop.size(), r.temperature, r.top_p, r.top_k, r.rng);
  }
  if (r.temperature > 0.f && (r.top_k <= 0 || r.top_k > 1024))
    return lproc::pick(lg.data(), (int)lg.size(), r.temperature, r.top_p, r.top_k, 0, r.rng);
  int best = 0;
  for (int i = 1; i < (int)lg.size(); i++) if (lg[i] > lg[best]) best = i;
  if (r.temperature <= 0.f) return best;
  std::vector<std::pair<float, int>> c;
  c.reserve(lg.size());
  for (int i = 0; i < (int)lg.size(); i++) c.push_back({lg[i] / r.temperature, i});
  int k = r.top_k > 0 ? std::min(r.top_k, (int)c.size()) : (int)c.size();
  std::partial_sort(c.begin(), c.begin() + std::min(k, 1024), c.end(), [](auto& a, auto& b) { return a.first > b.first; });
  k = std::min(k, 1024);
  double mx = c[0].first, sum = 0;
  std::vector<double> p(k);
  for (int i = 0; i < k; i++) sum += p[i] = std::exp(c[i].first - mx);
  double cum = 0;
  int kk = k;
  for (int i = 0; i < k; i++) { cum += p[i] / sum; if (cum >= r.top_p) { kk = i + 1; break; } }
  double tot = 0;
  for (int i = 0; i < kk; i++) tot += p[i];
  double u = std::uniform_real_distribution<double>(0, tot)(r.rng);
  for (int i = 0; i < kk; i++) { u -= p[i]; if (u <= 0) return c[i].second; }
  return c[kk - 1].second;
}
// ---- ds_server.mm ----
int ds_sample(const float* lg, int V, Req& r) {
  if (r.proc.active())
    return lproc::sample_active(lg, V, r.proc, r.pst, (int)r.gen.size(), r.stop.data(), (int)r.stop.size(), r.temperature,
                                r.top_p, r.top_k, r.rng);
  if (r.temperature <= 0) { int b = 0; for (int v = 1; v < V; v++) if (lg[v] > lg[b]) b = v; return b; }
  std::vector<int> idx(V);
  for (int v = 0; v < V; v++) idx[v] = v;
  const int k = r.top_k > 0 ? std::min(r.top_k, V) : V;
  std::partial_sort(idx.begin(), idx.begin() + k, idx.end(), [&](int a, int b) { return lg[a] > lg[b]; });
  std::vector<double> p(k);
  double s = 0;
  for (int i = 0; i < k; i++) { p[i] = std::exp((lg[idx[i]] - lg[idx[0]]) / r.temperature); s += p[i]; }
  double cum = 0;
  int n = k;
  for (int i = 0; i < k; i++) { cum += p[i] / s; if (cum >= r.top_p) { n = i + 1; break; } }
  double tot = 0;
  for (int i = 0; i < n; i++) tot += p[i];
  double u = std::uniform_real_distribution<double>(0, tot)(r.rng);
  for (int i = 0; i < n; i++) { u -= p[i]; if (u <= 0) return idx[i]; }
  return idx[n - 1];
}
}  // namespace legacy

// The server under test: one call, as each server makes it.
int draw(int server, const std::vector<float>& row, Req& r) {
  switch (server) {
    case 0: return legacy::hy4_sample(row.data(), (int)row.size(), r);
    case 1: return legacy::ink_sample(row, r);
    case 2: return legacy::glm_sample(row, r);
    default: return legacy::ds_sample(row.data(), (int)row.size(), r);
  }
}

// A logits row: coarse values (ties at many ranks), a few strong leaders, -inf for a handful of ids.
std::vector<float> make_row(int V, uint64_t key) {
  std::mt19937_64 g(key);
  std::vector<float> x(V);
  for (int i = 0; i < V; i++) x[i] = (float)((int)(g() % 41) - 20) * 0.25f;
  for (int j = 0; j < 6; j++) x[g() % V] = 6.0f + (float)(g() % 5);
  for (int j = 0; j < 3; j++) x[g() % V] = -INFINITY;
  return x;
}

}  // namespace

int main(int argc, char** argv) {
  const char* names[] = {"hy4_server", "ink_server", "glm5f_server", "ds_server"};
  const char* procs[] = {"", R"({"presence_penalty":1.5})", R"({"min_p":0.05,"logit_bias":[[7,3.5]]})",
                         R"({"frequency_penalty":0.7,"repetition_penalty":1.2,"min_tokens":3})"};
  std::string text;
  long draws = 0;
  for (int s = 0; s < 4; s++) {
    text += std::string("== ") + names[s] + "\n";
    for (int V : {1100, 5000})
      for (float temp : {0.f, 0.3f, 0.7f, 1.0f, 1.6f})
        for (float top_p : {1.f, 0.9f, 0.4f})
          for (int top_k : {0, 1, 5, 40, 1024, 1025, 100000})
            for (uint64_t seed : {1ull, 42ull})
              for (int pi = 0; pi < 4; pi++) {
                if (temp == 0.f && (top_p != 1.f || top_k > 1 || seed != 1)) continue;  // greedy: one setting enough
                Req r;
                r.temperature = temp, r.top_p = top_p, r.top_k = top_k;
                r.rng.seed(seed);
                r.stop = {9};
                r.prompt = {3, 4, 5};
                lproc::parse(json::parse(*procs[pi] ? procs[pi] : "{}"), r.proc, V);
                r.pst.init(r.proc, r.prompt, V);
                char head[160];
                snprintf(head, sizeof head, "V=%d T=%g p=%g k=%d seed=%llu proc=%d:", V, temp, top_p, top_k,
                         (unsigned long long)seed, pi);
                text += head;
                for (int step = 0; step < 12; step++) {
                  const std::vector<float> row = make_row(V, (uint64_t)V * 1000003u + step * 7919u + pi);
                  const int t = draw(s, row, r);
                  r.gen.push_back(t);
                  r.pst.note(r.proc, t);
                  text += " " + std::to_string(t);
                  draws++;
                }
                text += "\n";
              }
  }
  if (argc > 2 && std::string(argv[1]) == "--record") {
    std::ofstream(argv[2], std::ios::binary) << text;
    printf("sampler_test: recorded %ld draws to %s\n", draws, argv[2]);
    return 0;
  }
  std::ifstream f("tools/testdata/sampler_golden.txt", std::ios::binary);
  std::stringstream ss;
  ss << f.rdbuf();
  if (ss.str() != text) {
    std::ofstream("/tmp/sampler_out.txt", std::ios::binary) << text;
    fprintf(stderr, "sampler_test: FAIL: streams differ from tools/testdata/sampler_golden.txt (written to /tmp/sampler_out.txt)\n");
    return 1;
  }
  printf("sampler_test: ok (%ld seeded draws, four servers)\n", draws);
  return 0;
}

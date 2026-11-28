// sampler_test (host-only): the per-model servers' host sampler as seeded token streams, one section per server, over a
// grid of temperature / top_p / top_k / seed / logits-processing settings and synthetic logits rows (ties included).
//
// tools/testdata/sampler_golden.txt was recorded (S4 "before", srvloop-s4 9591c66) from VERBATIM copies of the four
// servers' sample() functions (srvloop-rb = sampling ea7e2be + knobs + srvloop S1-S3). This test drives srv::sample
// (src/core/srv_proto.h), which every per-model server calls since S4, and must reproduce every stream: same seeds,
// same tokens. A deliberate sampler change re-records it (--record) and says why in its commit.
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

struct Req : srv::Stream {};

// The server under test: srv::sample, as each server calls it (hy4 / ds: a row pointer and V; ink / glm5f: a vector).
int draw(int server, const std::vector<float>& row, Req& r) {
  static const srv::Dialect* d[] = {&srv::kHy4, &srv::kInk, &srv::kGlm5f, &srv::kDs};
  return srv::sample(*d[server], row.data(), (int)row.size(), r);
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

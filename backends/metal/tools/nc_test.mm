// nc_test: Mistral NemoChonk in inferd, test driver (lane nemochonk, 17 Dec 2026).
//   nc_test logits MODEL_DIR TOKENS OUT_PREFIX [chunk=256]   every position's logits -> OUT_PREFIX.<seq>.f32 [n][V]
//   nc_test gen MODEL_DIR TOKENS N [chunk=256]               greedy continuation of each line (ids)
//   nc_test bench MODEL_DIR PROMPT_LEN GEN [chunk=512]       single-stream prefill and decode tok/s, memory
// TOKENS: one sequence per line, space-separated token ids (the reference driver's tokens.txt).
#include <chrono>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
#include "../src/models/nemochonk/model.h"

static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static std::vector<std::vector<int>> read_toks(const std::string& f) {
  std::vector<std::vector<int>> r;
  std::ifstream in(f);
  std::string line;
  while (std::getline(in, line)) {
    std::istringstream ss(line);
    std::vector<int> v;
    int x;
    while (ss >> x) v.push_back(x);
    if (!v.empty()) r.push_back(v);
  }
  return r;
}
static int argmax(const float* x, int n) {
  int a = 0;
  for (int i = 1; i < n; i++) if (x[i] > x[a]) a = i;
  return a;
}
static void top5(const float* x, int n, int* id) {
  for (int k = 0; k < 5; k++) {
    int a = -1;
    for (int i = 0; i < n; i++) {
      bool used = false;
      for (int j = 0; j < k; j++) used |= id[j] == i;
      if (!used && (a < 0 || x[i] > x[a])) a = i;
    }
    id[k] = a;
  }
}

int main(int argc, char** argv) {
  knob::init(argc, argv, "nc_test");
  if (argc < 4) { fprintf(stderr, "usage: nc_test logits|gen|bench MODEL_DIR ...\n"); return 1; }
  const std::string cmd = argv[1], dir = argv[2];
  std::ifstream pf(dir + "/params.json");
  if (!pf) { fprintf(stderr, "no params.json in %s\n", dir.c_str()); return 1; }
  std::stringstream ps; ps << pf.rdbuf();
  const json::Value params = json::parse(ps.str());
  NSString* exe = [[NSBundle mainBundle] executablePath];
  std::string bdir = [[exe stringByDeletingLastPathComponent] UTF8String];
  Gpu g(bdir + "/nemochonk.metallib");
  const double t0 = now();
  if (cmd == "logits" || cmd == "gen") {
    auto seqs = read_toks(argv[3]);
    const int chunk = argc > 5 ? atoi(argv[5]) : 256;
    int maxlen = 0;
    for (auto& s : seqs) maxlen = std::max<int>(maxlen, s.size());
    const int ngen = cmd == "gen" ? atoi(argv[4]) : 0;
    nc::Model m(g, dir, params, chunk, 1, maxlen + ngen + 8, cmd == "logits" ? chunk : 1);
    fprintf(stderr, "loaded %.1f GiB in %.1f s; GPU allocated %.1f GiB\n", m.weight_bytes / 1073741824.0, now() - t0,
            g.dev.currentAllocatedSize / 1073741824.0);
    const int V = m.cfg.V;
    for (size_t si = 0; si < seqs.size(); si++) {
      auto& s = seqs[si];
      m.zero_slot(0);
      FILE* f = nullptr;
      if (cmd == "logits") f = fopen((std::string(argv[4]) + "." + std::to_string(si) + ".f32").c_str(), "wb");
      const double t1 = now();
      double gpu = 0;
      std::vector<float> last(V);
      for (int p = 0; p < (int)s.size(); p += chunk) {
        const int T = std::min<int>(chunk, s.size() - p);
        const int nout = cmd == "logits" ? T : 1;
        gpu += m.step(0, s.data() + p, p, T, nout);
        if (f) fwrite(m.logit_rows(), 4, (size_t)nout * V, f);
        memcpy(last.data(), m.logit_rows() + (size_t)(nout - 1) * V, V * 4);
      }
      if (f) fclose(f);
      int id[5];
      top5(last.data(), V, id);
      fprintf(stderr, "seq %zu: %zu tokens, %.2f s (GPU %.2f s); last top-5:", si, s.size(), now() - t1, gpu);
      for (int k = 0; k < 5; k++) fprintf(stderr, " %d (%.3f)", id[k], last[id[k]]);
      fprintf(stderr, "\n");
      if (cmd == "gen") {
        std::vector<int> out;
        int tok = argmax(last.data(), V), pos = s.size();
        const double t2 = now();
        for (int i = 0; i < ngen; i++) {
          out.push_back(tok);
          m.step(0, &tok, pos++, 1, 1);
          tok = argmax(m.logit_rows(), V);
        }
        printf("seq %zu gen:", si);
        for (int x : out) printf(" %d", x);
        printf("\n");
        fprintf(stderr, "decode %.2f tok/s\n", ngen / (now() - t2));
      }
    }
    return 0;
  }
  if (cmd == "bench") {
    const int L = atoi(argv[3]), N = argc > 4 ? atoi(argv[4]) : 64, chunk = argc > 5 ? atoi(argv[5]) : 512;
    nc::Model m(g, dir, params, chunk, 1, L + N + 8, 1);
    fprintf(stderr, "loaded %.1f GiB in %.1f s; GPU allocated %.1f GiB\n", m.weight_bytes / 1073741824.0, now() - t0,
            g.dev.currentAllocatedSize / 1073741824.0);
    std::vector<int> toks(L);
    for (int i = 0; i < L; i++) toks[i] = 1000 + (i * 7919) % 100000;
    for (int rep = 0; rep < 2; rep++) {
      m.zero_slot(0);
      double t1 = now(), gpu = 0;
      for (int p = 0; p < L; p += chunk) gpu += m.step(0, toks.data() + p, p, std::min(chunk, L - p), 1);
      const double pf = now() - t1;
      int tok = argmax(m.logit_rows(), m.cfg.V), pos = L;
      t1 = now();
      double gd = 0;
      for (int i = 0; i < N; i++) { gd += m.step(0, &tok, pos++, 1, 1); tok = argmax(m.logit_rows(), m.cfg.V); }
      const double dt = now() - t1;
      printf("bench rep %d: prefill %d tokens %.2f s = %.1f tok/s (GPU %.2f s); decode %d tokens = %.2f tok/s (GPU %.1f ms/token)\n",
             rep, L, pf, L / pf, gpu, N, N / dt, gd / N * 1e3);
    }
    printf("GPU allocated %.1f GiB\n", g.dev.currentAllocatedSize / 1073741824.0);
    return 0;
  }
  fprintf(stderr, "unknown command %s\n", cmd.c_str());
  return 1;
}

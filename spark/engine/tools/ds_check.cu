// DeepSeek V4.1 check / bench tool.
// usage: ds_check <exl3 dir> <release dir> <ds_meta.bin> <toks file> <out prefix> <mode> [args]
//   prefill            one step with every token of the file's first line (slot 0); logits of the last KEEP (env,
//                      default all) positions -> <prefix>_logits.f32 [KEEP][V]
//   decode <n>         the first T-n tokens as a prefill in CHUNK-row steps (env, default 512), then n one-row steps
//                      fed the file's next tokens (teacher forcing); logits of those n rows -> <prefix>_logits.f32
//   bench <B> <ctx> <steps>   B sequences (the file's tokens, repeated) prefilled to ctx, then timed greedy decode steps
// env: DS_DUMP=all|l,l,..  stream dumps <prefix>_h<l>.f32 ([rows][4][5120] f32, rows in step order)
//      DS_STREAM=1 (layer streaming, world 1), DS_LAYERS=n, DS_WORLD / DS_RANK / DS_ADDR (rank 1 runs follow())
//      MAX_CTX (default: T + 64), MAX_SLOTS (default B)
#include <chrono>
#include <cstring>
#include <cmath>
#include <fstream>
#include <sstream>

#include "../src/ds_model.h"

static double now_s() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
static void write_f32(const std::string& p, const float* d, size_t n) {
  FILE* f = fopen(p.c_str(), "wb");
  if (!f) DIE("open %s", p.c_str());
  fwrite(d, 4, n, f);
  fclose(f);
}

int main(int argc, char** argv) {
  setvbuf(stdout, nullptr, _IOLBF, 0);  // DIE aborts: keep what was printed when piped through tee
  if (argc < 7) DIE("usage: ds_check <exl3 dir> <release dir> <meta> <toks> <out prefix> prefill|decode n|bench B ctx steps");
  std::vector<int> toks;
  {
    std::ifstream f(argv[4]);
    std::string line;
    std::getline(f, line);
    std::stringstream ss(line);
    int t;
    while (ss >> t) toks.push_back(t);
  }
  const int T = (int)toks.size();
  const std::string out = argv[5], mode = argv[6];
  int B = 1, ctx = T, steps = 0, ndec = 0;
  if (mode == "decode" || mode == "ragged") ndec = atoi(argv[7]);
  if (mode == "bench") B = atoi(argv[7]), ctx = atoi(argv[8]), steps = atoi(argv[9]);
  const int chunk = env_int("CHUNK", 512);
  const int max_ctx = env_int("MAX_CTX", std::max(T, ctx + steps) + 64);
  const int keep = mode == "prefill" ? env_int("KEEP", T) : ndec;
  int max_rows = mode == "prefill" ? T : std::max(chunk, B);
  max_rows = env_int("MAX_ROWS", max_rows);
  DsModel m;
  {
    const char* d = getenv("DS_DUMP");
    if (d && *d) {
      if (!strcmp(d, "all"))
        for (int l = 0; l < ds::NL; l++) m.dump_layers.push_back(l);
      else {
        std::stringstream ss(d);
        std::string tok;
        while (std::getline(ss, tok, ',')) m.dump_layers.push_back(atoi(tok.c_str()));
      }
    }
  }
  m.load(argv[1], argv[2], argv[3], max_rows, std::max(keep, B), env_int("MAX_SLOTS", B), max_ctx);
  if (m.rank > 0) {
    m.follow();
    return 0;
  }
  std::map<int, std::vector<float>> dumps;
  auto collect = [&]() {
    for (auto& [l, v] : m.dump_h) dumps[l].insert(dumps[l].end(), v.begin(), v.end());
    m.dump_h.clear();
  };
  std::vector<float> lg;
  auto take_logits = [&](int n) {
    const size_t off = lg.size();
    lg.resize(off + (size_t)n * ds::VOC);
    CK(cudaMemcpy(lg.data() + off, m.logits, (size_t)n * ds::VOC * 4, cudaMemcpyDeviceToHost));
  };
  StepHost h;
  if (mode == "prefill") {
    h.clear();
    h.add(0, 0, toks.data(), T, 0);
    for (int i = T - keep; i < T; i++) h.logit_rows.push_back(i);
    const double t0 = now_s();
    m.forward(h);
    printf("prefill %d tokens: %.2f s\n", T, now_s() - t0);
    collect();
    if (m.run_layers == ds::NL) take_logits(keep);
  } else if (mode == "decode") {
    const int T0 = T - ndec;
    double t0 = now_s();
    for (int c0 = 0; c0 < T0; c0 += chunk) {
      const int n = std::min(chunk, T0 - c0);
      h.clear();
      h.add(0, c0, toks.data() + c0, n, 0, 0, 0, m.cone_mid < 0 || T0 - (c0 + n) < m.cone_rows);  // DS_CONE policy
      m.forward(h);
      collect();
    }
    printf("prefill %d tokens in %d-row chunks: %.2f s\n", T0, chunk, now_s() - t0);
    t0 = now_s();
    for (int i = 0; i < ndec; i++) {
      h.clear();
      h.add(0, T0 + i, toks.data() + T0 + i, 1, 1);
      m.forward(h);
      collect();
      if (m.run_layers == ds::NL) take_logits(1);
    }
    printf("decode %d steps: %.1f ms/step\n", ndec, 1000 * (now_s() - t0) / std::max(1, ndec));
  } else if (mode == "ragged") {
    // ragged (the Mac engine's --ragged-big): sequence A (slot 0) = the file's tokens in CHUNK-row chunks with the
    // DS_CONE policy, sequence B (slot 1) = 600 tokens from the file's middle in one chunk. Run each alone, then
    // together with B's chunk in the same step as A's chunk that runs the cone (the first with seq_pend 1), then
    // NDEC decode steps of both. Prints whether each sequence's logits (prompt end + decode) are byte-identical.
    const int nb = 600, nd = ndec > 0 ? ndec : 4, TA = T - nd;
    std::vector<int> tb(toks.begin() + T / 2, toks.begin() + T / 2 + nb + nd);
    auto pendA = [&](int c0, int n) { return m.cone_mid < 0 || TA - (c0 + n) < m.cone_rows ? 1 : 0; };
    auto logits_of = [&](int nl) {
      std::vector<float> v((size_t)nl * ds::VOC);
      CK(cudaMemcpy(v.data(), m.logits, v.size() * 4, cudaMemcpyDeviceToHost));
      return v;
    };
    // returns, per sequence, its logits rows in order (prompt end, then decode)
    auto run = [&](bool useA, bool useB, bool together) {
      std::vector<std::vector<float>> out(2);
      m.reset_slot(0), m.reset_slot(1);
      bool b_done = !useB;
      for (int c0 = 0; useA && c0 < TA; c0 += chunk) {
        const int n = std::min(chunk, TA - c0), pe = pendA(c0, n), last = c0 + n == TA;
        h.clear();
        h.add(0, c0, toks.data() + c0, n, last ? 1 : 0, 0, 0, pe);
        const bool withB = together && !b_done && pe;
        if (withB) h.add(1, 0, tb.data(), nb, 1), b_done = true;
        const int nl = m.forward(h);
        auto lg = logits_of(nl);
        int li = 0;
        if (last) out[0].insert(out[0].end(), lg.begin(), lg.begin() + ds::VOC), li++;
        if (withB) out[1].insert(out[1].end(), lg.begin() + (size_t)li * ds::VOC, lg.begin() + (size_t)(li + 1) * ds::VOC);
      }
      if (!b_done) {
        h.clear();
        h.add(1, 0, tb.data(), nb, 1);
        const int nl = m.forward(h);
        auto lg = logits_of(nl);
        out[1].insert(out[1].end(), lg.begin(), lg.end());
      }
      for (int i = 0; i < nd; i++) {
        h.clear();
        if (useA) h.add(0, TA + i, toks.data() + TA + i, 1, 1);
        if (useB) h.add(1, nb + i, tb.data() + nb + i, 1, 1);
        const int nl = m.forward(h);
        auto lg = logits_of(nl);
        int li = 0;
        if (useA) out[0].insert(out[0].end(), lg.begin(), lg.begin() + ds::VOC), li++;
        if (useB) out[1].insert(out[1].end(), lg.begin() + (size_t)li * ds::VOC, lg.begin() + (size_t)(li + 1) * ds::VOC);
      }
      return out;
    };
    auto a = run(true, false, false), b = run(false, true, false), ab = run(true, true, true);
    printf("ragged: A (%d tokens, chunks of %d) %s alone vs together; B (%d tokens) %s alone vs together\n", TA, chunk,
           a[0] == ab[0] ? "BYTE-IDENTICAL" : "DIFFERS", nb, b[1] == ab[1] ? "BYTE-IDENTICAL" : "DIFFERS");
    for (int q = 0; q < 2; q++) {  // per logit row: prompt end, then decode steps
      const auto& x = q ? b[1] : a[0];
      const auto& y = ab[q];
      printf("  %c rows:", q ? 'B' : 'A');
      for (size_t r = 0; r * ds::VOC < std::min(x.size(), y.size()); r++) {
        double mx = 0;
        for (int v = 0; v < ds::VOC; v++) mx = std::max(mx, (double)std::fabs(x[r * ds::VOC + v] - y[r * ds::VOC + v]));
        printf(" %s", mx == 0 ? "=" : std::to_string(mx).substr(0, 6).c_str());
      }
      printf("\n");
    }
  } else if (mode == "bench") {
    std::vector<int> p(ctx);
    for (int i = 0; i < ctx; i++) p[i] = toks[i % T];
    double t0 = now_s();
    for (int b = 0; b < B; b++)
      for (int c0 = 0; c0 < ctx; c0 += chunk) {
        const int n = std::min(chunk, ctx - c0);
        h.clear();
        h.add(b, c0, p.data() + c0, n, c0 + n == ctx ? 1 : 0, 0, 0, m.cone_mid < 0 || ctx - (c0 + n) < m.cone_rows);
        m.forward(h);
      }
    printf("prefill %d x %d tokens: %.2f s (%.0f tok/s)\n", B, ctx, now_s() - t0, B * ctx / (now_s() - t0));
    std::vector<int> last(B, p[ctx - 1]);
    for (int i = 0; i < steps + 3; i++) {
      if (i == 3) t0 = now_s();
      h.clear();
      for (int b = 0; b < B; b++) h.add(b, ctx + i, &last[b], 1, 1);
      m.forward(h);
      for (int b = 0; b < B; b++) last[b] = m.h_argmax[b];
    }
    const double dt = (now_s() - t0) / steps;
    printf("decode B=%d at %d: %.2f ms/step, %.1f tok/s aggregate\n", B, ctx, 1000 * dt, B / dt);
  } else {
    DIE("unknown mode %s", mode.c_str());
  }
  m.quit();
  if (!lg.empty()) {
    write_f32(out + "_logits.f32", lg.data(), lg.size());
    // quick self-report: teacher-forced top-1 and NLL against the file's next tokens
    const int n = (int)(lg.size() / ds::VOC), first = T - n;
    int agree = 0;
    double nll = 0;
    int cnt = 0;
    for (int i = 0; i < n; i++) {
      const float* r = lg.data() + (size_t)i * ds::VOC;
      int am = 0;
      double mx = r[0];
      for (int v = 1; v < ds::VOC; v++)
        if (r[v] > r[am]) am = v;
      mx = r[am];
      if (first + i + 1 < T) {
        double z = 0;
        for (int v = 0; v < ds::VOC; v++) z += std::exp((double)r[v] - mx);
        nll += std::log(z) + mx - r[toks[first + i + 1]];
        agree += am == toks[first + i + 1];
        cnt++;
      }
    }
    printf("logits: %d rows -> %s_logits.f32; next-token top-1 %d/%d, NLL %.4f\n", n, out.c_str(), agree, cnt,
           cnt ? nll / cnt : 0.0);
  }
  for (auto& [l, v] : dumps) write_f32(out + "_h" + std::to_string(l) + ".f32", v.data(), v.size());
  if (!dumps.empty()) printf("dumped %zu layers' streams\n", dumps.size());
  return 0;
}

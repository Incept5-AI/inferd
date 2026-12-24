// gl_check: Muse Glimmer 1.5 correctness and speed checks (lane glimspark, results/glimspark-2026-12-20).
//   gl_check logits SNAP TOKS OUT STRIDE [CHUNK] [FIRST] [COUNT]
//       teacher-forced logits (f32, softcapped, VOC columns) at positions STRIDE-1, 2 STRIDE-1, ... of sequences
//       FIRST .. FIRST+COUNT-1 of TOKS ("B T" then B lines of ids), one file per sequence: OUT_<b>.f32 [T/STRIDE][VOC].
//       CHUNK rows per step (1 = the decode path). GL_LG_PREFIX=P: CHUNK-row steps for the first P tokens, then 1-row steps.
//       GL_LG_TREE=K (with GL_LG_PREFIX, lane glim081s): after the prefix, K-row verify trees shaped as chains (node j = the
//       token at ctx0 + j, parent j - 1) through the token-tree path (tree scratch K / V, k_attn_tree, commit of every
//       node): the served verify path's logits, teacher-forced.
//   gl_check bench SNAP B CTX NDEC [CHUNK]
//       prefill B sequences of CTX tokens (one at a time, CHUNK rows per step), then NDEC greedy decode steps of B rows.
//       Tokens from GL_TOKS (a TOKS file, sequences cycled) or synthetic.
//   gl_check gen SNAP TOKS N [LEN]   greedy continuation of sequence 0 (its first LEN ids; ids printed)
#include <cuda_profiler_api.h>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>

#include "../src/gl_model.h"

using namespace gl;
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static std::vector<std::vector<int>> read_toks(const char* path, int& B, int& Tn) {
  std::ifstream f(path);
  if (!f) DIE("open %s", path);
  f >> B >> Tn;
  std::vector<std::vector<int>> s(B, std::vector<int>(Tn));
  for (int b = 0; b < B; b++)
    for (int t = 0; t < Tn; t++) f >> s[b][t];
  return s;
}

int main(int argc, char** argv) {
  if (argc < 3) { fprintf(stderr, "usage: see the header of tools/gl_check.cu\n"); return 1; }
  std::string cmd = argv[1], snap = argv[2];
  GlModel m;
  if (cmd == "logits") {
    if (argc < 6) DIE("logits SNAP TOKS OUT STRIDE [CHUNK] [FIRST] [COUNT]");
    int B, Tn;
    auto seqs = read_toks(argv[3], B, Tn);
    const int S = atoi(argv[5]), chunk = argc > 6 ? atoi(argv[6]) : 256;
    const int first = argc > 7 ? atoi(argv[7]) : 0, count = argc > 8 ? atoi(argv[8]) : B - first;
    const int pre = getenv("GL_LG_PREFIX") ? atoi(getenv("GL_LG_PREFIX")) : 0;  // CHUNK-row steps (no logit rows) up to
    // PREFIX, then 1-row steps; the file then holds only positions >= PREFIX ([T - PREFIX][VOC], stride must be 1)
    if (pre > 0 && S != 1) DIE("GL_LG_PREFIX needs STRIDE 1");
    const int tk = getenv("GL_LG_TREE") ? atoi(getenv("GL_LG_TREE")) : 0;
    if (tk > 0 && (pre <= 0 || tk > 64 || tk > chunk)) DIE("GL_LG_TREE needs GL_LG_PREFIX and 1..64 (<= CHUNK) rows");
    // GL_LG_FROM=F (lane pf082s): CHUNK-row prefill steps throughout, logit rows only at positions >= F (stride 1): the
    // prefill path's own logits at long context ([T - F][VOC]); for exact-class attention reorders (FP4 prefill is off on
    // steps that are all logit rows)
    const int from = getenv("GL_LG_FROM") ? atoi(getenv("GL_LG_FROM")) : 0;
    if (from > 0 && (S != 1 || pre > 0)) DIE("GL_LG_FROM needs STRIDE 1 and no GL_LG_PREFIX");
    const int skip = pre > 0 ? pre : from;
    // GL_LG_CHUNKS=c1,c2,... (lane pf082s): explicit prefill step sizes, the last repeating (not with GL_LG_PREFIX): for the
    // PREFILL_TAIL gate, steps of up to CHUNK + 128 rows
    std::vector<int> csz;
    if (const char* e = getenv("GL_LG_CHUNKS"))
      for (const char* q = e; *q;) { csz.push_back(atoi(q)); while (*q && *q != ',') q++; if (*q) q++; }
    if (!csz.empty() && pre > 0) DIE("GL_LG_CHUNKS is not for GL_LG_PREFIX");
    int maxc = chunk;
    for (int c : csz) maxc = std::max(maxc, c);
    const int per = skip > 0 ? Tn - skip : Tn / S, cap = std::max(1, maxc / S + 1);
    m.load_linear(snap, maxc, cap, 1, Tn + 8, maxc);
    std::vector<float> row(VOC), out((size_t)per * VOC);
    for (int b = first; b < first + count && b < B; b++) {
      const double t0 = now();
      m.reset_slot(0);
      for (int c0 = 0, n = 0, si = 0; c0 < Tn; c0 += n, si++) {  // GL_LG_PREFIX: FP4-prefilled K/V read by exact 1-row decode
        n = pre > 0 ? (c0 < pre ? std::min(chunk, pre - c0) : std::min(std::max(tk, 1), Tn - c0)) : std::min(chunk, Tn - c0);
        if (!csz.empty()) n = std::min(csz[std::min(si, (int)csz.size() - 1)], Tn - c0);
        StepHost h;
        const bool tree = tk > 0 && c0 >= pre;
        h.add(0, c0, seqs[b].data() + c0, n, 0, tree ? 1 : 0);
        std::vector<int> want;
        for (int j = 0; j < n; j++)
          if ((c0 + j + 1) % S == 0 && c0 + j >= skip) { h.logit_rows.push_back(j); want.push_back(c0 + j); }
        if (tree) {  // a chain-shaped verify tree: every row sees its predecessors and itself
          h.seq_tree.assign(1, 1);
          h.row_anc.assign(n, 0ull);
          for (int j = 0; j < n; j++) h.row_anc[j] = (j ? h.row_anc[j - 1] : 0ull) | (1ull << j);
        }
        const int nl = m.forward(h);
        for (int k = 0; k < nl; k++)
          CK(cudaMemcpy(&out[(size_t)(skip > 0 ? want[k] - skip : (want[k] + 1) / S - 1) * VOC], m.logits + (size_t)k * VPAD, VOC * 4, cudaMemcpyDeviceToHost));
        if (tree) {  // every node accepted: its K / V into the cache
          std::vector<int> rows(n);
          for (int j = 0; j < n; j++) rows[j] = j;
          m.commit(rows.data(), n);
        }
      }
      const std::string fn = std::string(argv[4]) + "_" + std::to_string(b) + ".f32";
      FILE* f = fopen(fn.c_str(), "wb");
      if (!f) DIE("open %s", fn.c_str());
      fwrite(out.data(), 4, out.size(), f);
      fclose(f);
      const float* r = &out[(size_t)(per - 1) * VOC];
      int a = 0;
      for (int v = 1; v < VOC; v++) if (r[v] > r[a]) a = v;
      fprintf(stderr, "logits: seq %d, %d tokens, chunk %d, %d rows -> %s, %.1f s; last top-1 %d\n", b, Tn, chunk, per,
              fn.c_str(), now() - t0, a);
    }
    return 0;
  }
  if (cmd == "bench") {
    if (argc < 6) DIE("bench SNAP B CTX NDEC [CHUNK]");
    const int B = atoi(argv[3]), ctx = atoi(argv[4]), ndec = atoi(argv[5]), chunk = argc > 6 ? atoi(argv[6]) : 1024;
    std::vector<std::vector<int>> src;
    if (getenv("GL_TOKS")) { int b, t; src = read_toks(getenv("GL_TOKS"), b, t); }
    std::vector<std::vector<int>> seqs(B, std::vector<int>(ctx));
    uint32_t x = 12345;
    for (int b = 0; b < B; b++)
      for (int t = 0; t < ctx; t++) {
        if (!src.empty()) {
          const auto& s = src[b % src.size()];
          seqs[b][t] = s[(t + 997 * (b / src.size())) % s.size()];
        } else {
          x = x * 1664525u + 1013904223u;
          seqs[b][t] = 1000 + (x >> 8) % 150000;
        }
      }
    m.load_linear(snap, std::max(chunk, B), B, B, ctx + ndec + 8, chunk);
    double tp = 0;
    for (int b = 0; b < B; b++) {
      m.reset_slot(b);
      const double t0 = now();
      for (int c0 = 0; c0 < ctx; c0 += chunk) {
        const int n = std::min(chunk, ctx - c0);
        StepHost h;
        h.add(b, c0, seqs[b].data() + c0, n, c0 + n == ctx ? 1 : 0);
        m.forward(h);
      }
      tp += now() - t0;
      seqs[b].push_back(m.h_argmax[0]);
    }
    printf("prefill B=%d ctx=%d chunk=%d: %.1f tok/s (%.3f s per sequence)\n", B, ctx, chunk, (double)B * ctx / tp, tp / B);
    auto step = [&]() {
      StepHost h;
      for (int b = 0; b < B; b++) {
        const int pos = (int)seqs[b].size() - 1;
        h.add(b, pos, &seqs[b][pos], 1, 1);
      }
      m.forward(h);
      for (int b = 0; b < B; b++) seqs[b].push_back(m.h_argmax[b]);
    };
    step();
    step();
    CK(cudaProfilerStart());
    const double t0 = now();
    for (int i = 0; i < ndec; i++) step();
    const double dt = now() - t0;
    CK(cudaProfilerStop());
    printf("decode B=%d ctx=%d: %.2f ms/step, %.1f tok/s aggregate, %.1f tok/s per sequence\n", B, ctx, dt / ndec * 1e3,
           (double)B * ndec / dt, ndec / dt);
    printf("seq 0 tail:");
    for (size_t i = seqs[0].size() - std::min<size_t>(16, ndec); i < seqs[0].size(); i++) printf(" %d", seqs[0][i]);
    printf("\n");
    return 0;
  }
  if (cmd == "gen") {
    if (argc < 5) DIE("gen SNAP TOKS N [LEN]");
    int B, Tn;
    auto seqs = read_toks(argv[3], B, Tn);
    const int N = atoi(argv[4]), len = argc > 5 ? std::min(atoi(argv[5]), Tn) : Tn;
    std::vector<int> s(seqs[0].begin(), seqs[0].begin() + len);
    m.load_linear(snap, 512, 1, 1, len + N + 8, 512);
    m.reset_slot(0);
    for (int c0 = 0; c0 < len; c0 += 512) {
      const int n = std::min(512, len - c0);
      StepHost h;
      h.add(0, c0, s.data() + c0, n, c0 + n == len ? 1 : 0);
      m.forward(h);
    }
    const double t0 = now();
    for (int i = 0; i < N; i++) {
      s.push_back(m.h_argmax[0]);
      printf("%d ", s.back());
      fflush(stdout);
      StepHost h;
      h.add(0, (int)s.size() - 1, &s.back(), 1, 1);
      m.forward(h);
    }
    printf("\n%.1f tok/s\n", N / (now() - t0));
    return 0;
  }
  DIE("unknown command %s", cmd.c_str());
}

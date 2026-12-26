// ink_test: Inkling 2 Mini first light, logits gates and timing (branch inkling, 22 Nov 2026).
//   ink_test logits MODEL TOKS OUT.bin CHUNK [ALL.bin STRIDE]
//       TOKS: ref_logits.py's token file ("B T" then one line per sequence). Each sequence is prefilled alone in
//       chunks of CHUNK rows (CHUNK 1 = decode steps); OUT.bin = the last row's f32 logits per sequence [B][Vu]
//       (ref_logits.py compare-bin layout), ALL.bin = every STRIDE-th position's logits [B][T/STRIDE][Vu].
//   ink_test gen MODEL "ID ID ..." N             greedy continuation (prints the ids)
//   ink_test bench MODEL CTX B[,B...] [N]         B sequences prefill CTX tokens each (chunks of max_tokens), then N
//                                                 decode steps of all B together: prefill tok/s and decode ms/step
//   ink_test repeat MODEL TOKS CHUNK              the logits run twice in one process: byte-identical?
//   ink_test batch MODEL TOKS CHUNK [NDEC]        batch invariance: sequences alone vs together (prefill + decode)
//   ink_test mixed MODEL TOKS CHUNK [NA]         mixed steps: NA decode rows beside another sequence's prefill chunks
//                                                 vs each in steps of its own (row classes, model.h linc): byte-identical?
//   ink_test headcmp MODEL TOKS R NDEC [CHUNK]    INK_HEAD_NAX's bits: R rows decoded with the fixed-order head and the NAX head
//   ink_test spec MODEL TOKS B NGEN [K] [PREFIX]  drafted == plain (D15): the first B sequences (PREFIX tokens each)
//                                                 decoded greedily together, plain and with the DSpark drafter (K
//                                                 drafts per round, 0 = cost-priced depth); every emitted token and the
//                                                 logits row behind it must be byte-identical. B (K + 1) <= 8.
//                                                 INK_DFLASH=<dir>: the DFlash2 draft instead of DSpark.
// Env: INK_MAX_TOKENS (step rows, default 1024), INK_MAX_CTX (default 8192 + 512).
#include <chrono>
#include <cstdio>
#include "../src/ops/linear.h"
#include "../src/models/inkling/model.h"
#include "../src/models/inkling/dspark.h"
#include "../src/models/inkling/dflash.h"

static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

static std::vector<std::vector<int>> read_toks(const char* path) {
  FILE* f = fopen(path, "r");
  if (!f) { perror(path); exit(1); }
  int B = 0, T = 0;
  if (fscanf(f, "%d %d", &B, &T) != 2) { fprintf(stderr, "%s: expected 'B T' first\n", path); exit(1); }
  std::vector<std::vector<int>> s(B, std::vector<int>(T));
  for (int b = 0; b < B; b++)
    for (int t = 0; t < T; t++)
      if (fscanf(f, "%d", &s[b][t]) != 1) { fprintf(stderr, "%s: short\n", path); exit(1); }
  fclose(f);
  return s;
}
static int envi(KN k, int d) { return knob::i(k, d); }  // getenv ? atoi : d, through the knob registry

// Prefill one sequence in chunks; out rows: the last row, plus every stride-th position when all != nullptr.
static void run_seq(Inkling& m, const std::vector<int>& ids, int chunk, int slot, float* last, float* all, int stride) {
  m.zero_slot(slot);
  const int Vu = m.cfg.Vu;
  int na = 0;
  for (int p0 = 0; p0 < (int)ids.size(); p0 += chunk) {
    const int n = std::min(chunk, (int)ids.size() - p0);
    std::vector<int> tok(ids.begin() + p0, ids.begin() + p0 + n), rows;
    m.set_step(tok, {p0}, {n}, {slot});
    std::vector<int> which;
    for (int i = 0; i < n; i++) {
      const int pos = p0 + i;
      if ((all && (pos + 1) % stride == 0) || pos == (int)ids.size() - 1) { rows.push_back(i); which.push_back(pos); }
    }
    if ((int)rows.size() > m.max_seqs) { fprintf(stderr, "ink_test: %zu output rows > max_seqs\n", rows.size()); exit(1); }
    m.run(rows);
    for (size_t k = 0; k < rows.size(); k++) {
      const float* src = m.logits.ptr<float>() + k * Vu;
      if (which[k] == (int)ids.size() - 1) memcpy(last, src, Vu * 4);
      if (all && (which[k] + 1) % stride == 0) memcpy(all + (size_t)na++ * Vu, src, Vu * 4);
    }
  }
}

int main(int argc, char** argv) {
  knob::init(argc, argv, "ink_test");
  if (argc < 3) { fprintf(stderr, "usage: ink_test logits|gen|bench|repeat MODEL ...\n"); return 1; }
  const std::string cmd = argv[1];
  const std::string fv51_path = fv51::find_weights(argv[2]);
  std::unique_ptr<Checkpoint> ck_ptr;
  std::unique_ptr<fv51::Pack> pk_ptr;
  if (!fv51_path.empty()) pk_ptr = std::make_unique<fv51::Pack>(fv51_path);
  else ck_ptr = std::make_unique<Checkpoint>(argv[2]);
  auto make_ink = [&](Gpu& g, int mt, int ms, int ns, int mc, int mo = 0, int rr = 0) {
    return pk_ptr ? std::make_unique<Inkling>(g, *pk_ptr, mt, ms, ns, mc, mo, rr)
                  : std::make_unique<Inkling>(g, *ck_ptr, mt, ms, ns, mc, mo, rr);
  };
  // A FV51MAC1 container (src/formats/fv51.h) runs `bench` only, without INK_BENCH_DSPARK; every other command
  // reads the safetensors checkpoint.
  if (pk_ptr && (cmd != "bench" || knob::raw(KN::INK_BENCH_DSPARK))) {
    fprintf(stderr, "ink_test: a FV51MAC1 container runs `bench` only (without INK_BENCH_DSPARK)\n");
    return 1;
  }
  Checkpoint* ckp = ck_ptr.get();  // null for a FV51MAC1 container
  NSString* exe = [[NSBundle mainBundle] executablePath];
  std::string dir = [[exe stringByDeletingLastPathComponent] UTF8String];
  Gpu g(dir + "/inkling.metallib");
  const int max_tokens = envi(KN::INK_MAX_TOKENS, 1024), max_ctx = envi(KN::INK_MAX_CTX, 8192 + 512);
  if (cmd == "logits" || cmd == "repeat") {
    auto seqs = read_toks(argv[3]);
    const int chunk = atoi(argv[cmd == "logits" ? 5 : 4]);
    const int stride = cmd == "logits" && argc >= 8 ? atoi(argv[7]) : 0;
    const int B = (int)seqs.size(), Tn = (int)seqs[0].size();
    const double t0 = now();
    Inkling m(g, *ckp, std::max(chunk, 1), std::max(16, stride ? (chunk + stride - 1) / stride + 1 : 1), 1, Tn + chunk + 8);
    fprintf(stderr, "loaded in %.1f s\n", now() - t0);
    const int Vu = m.cfg.Vu;
    std::vector<float> last((size_t)B * Vu), all(stride ? (size_t)B * (Tn / stride) * Vu : 0);
    for (int b = 0; b < B; b++) {
      const double t1 = now();
      run_seq(m, seqs[b], chunk, 0, last.data() + (size_t)b * Vu, stride ? all.data() + (size_t)b * (Tn / stride) * Vu : nullptr, stride);
      int am = 0;
      for (int v = 1; v < Vu; v++) if (last[(size_t)b * Vu + v] > last[(size_t)b * Vu + am]) am = v;
      fprintf(stderr, "seq %d: %d tokens in %.2f s, top-1 %d\n", b, Tn, now() - t1, am);
    }
    if (cmd == "repeat") {
      std::vector<float> again((size_t)B * Vu);
      for (int b = 0; b < B; b++) run_seq(m, seqs[b], chunk, 0, again.data() + (size_t)b * Vu, nullptr, 0);
      const bool same = memcmp(last.data(), again.data(), last.size() * 4) == 0;
      printf("repeat: %s\n", same ? "byte-identical" : "DIFFERENT");
      return same ? 0 : 1;
    }
    FILE* f = fopen(argv[4], "wb");
    fwrite(last.data(), 4, last.size(), f);
    fclose(f);
    if (stride) { f = fopen(argv[6], "wb"); fwrite(all.data(), 4, all.size(), f); fclose(f); }
    return 0;
  }
  if (cmd == "tfdec") {
    // ink_test tfdec MODEL TOKS ALL.bin R STRIDE: teacher-forced DECODE steps of R rows for the many-position gate.
    // TOKS' sequences are taken R at a time (the last group is filled up with sequences from the start, whose rows are
    // not kept); every step holds one row per sequence of the group, all at the same position, so each position's KV
    // and logits come from the route a step of R decode rows takes (R > INK_ROWK: NAX GEMM linears + sorted gathered
    // experts, and the NAX head with INK_HEAD_NAX; else the fixed-order row kernels). ALL.bin has `logits`' layout:
    // [B][T / STRIDE][V] f32, the rows of positions STRIDE-1, 2*STRIDE-1, ... (`ink_test logits ... 1 ALL.bin STRIDE`
    // is the R = 1 case). Prints the route and the mean ms per step.
    auto seqs = read_toks(argv[3]);
    const int R = atoi(argv[5]), stride = atoi(argv[6]);
    const int B = (int)seqs.size(), Tn = (int)seqs[0].size(), per = Tn / stride;
    if (R < 1 || stride < 1) { fprintf(stderr, "tfdec: R and STRIDE must be >= 1\n"); return 1; }
    Inkling m(g, *ckp, std::max(R, 8), R, R, Tn + 8);
    const int Vu = m.cfg.Vu;
    std::vector<float> all((size_t)B * per * Vu);
    double t_steps = 0;
    long n_steps = 0;
    for (int b0 = 0; b0 < B; b0 += R) {
      std::vector<int> sq(R), sl(R), ones(R, 1), rows(R), tok(R), pos(R);
      for (int r = 0; r < R; r++) { sq[r] = (b0 + r) % B; sl[r] = r; rows[r] = r; m.zero_slot(r); }
      for (int p = 0; p < Tn; p++) {
        for (int r = 0; r < R; r++) { tok[r] = seqs[sq[r]][p]; pos[r] = p; }
        const bool out = (p + 1) % stride == 0 && (p + 1) / stride <= per;
        const double t1 = now();
        m.set_step(tok, pos, ones, sl);
        m.run(out ? rows : std::vector<int>{});
        t_steps += now() - t1; n_steps++;
        if (out)
          for (int r = 0; r < R && b0 + r < B; r++)
            memcpy(all.data() + ((size_t)(b0 + r) * per + (p + 1) / stride - 1) * Vu, m.logits.ptr<float>() + (size_t)r * Vu, (size_t)Vu * 4);
      }
    }
    fprintf(stderr, "tfdec: %d sequences x %d tokens in steps of %d decode rows (rowk %d: %s; head %s), %.1f ms a step\n", B, Tn, R,
            m.rowk, m.rowk == 0 || R <= m.rowk ? "row kernels" : "NAX route", m.head_nax && !(m.rowk == 0 || R <= m.rowk) ? "NAX" : "fixed-order",
            1e3 * t_steps / n_steps);
    FILE* f = fopen(argv[4], "wb");
    if (!f) { perror(argv[4]); return 1; }
    fwrite(all.data(), 4, all.size(), f);
    fclose(f);
    return 0;
  }
  if (cmd == "tucmp") {
    // ink_test tucmp MODEL [T=8] (run with INK_TU=1: the route's scratch is allocated at construction): INK_TU's expert route vs ink_ggv on random bf16 inputs of T rows (random distinct
    // experts per row), layers 0 (NVFP4) and 20 (MXFP8): the w13 outputs (bf16 ulps, matched through inv) and the
    // combined f32 outputs (max relative difference).
    const int T = argc > 3 ? atoi(argv[3]) : 8, K = 8;
    Inkling m(g, *ckp, std::max(T, 8), T, T, 64);
    uint32_t st = 777;
    auto rnd = [&]() { st = st * 1664525u + 1013904223u; return (st >> 8) / 16777216.f; };
    for (int i = 0; i < T * m.cfg.D; i++) { const float v = (rnd() - 0.5f) * 4.f; uint32_t u; memcpy(&u, &v, 4); m.xm.ptr<uint16_t>()[i] = (uint16_t)(u >> 16); }
    for (int t = 0; t < T; t++) {
      std::vector<int> used;
      while ((int)used.size() < K) { const int e = (int)(rnd() * 128) % 128; if (std::find(used.begin(), used.end(), e) == used.end()) used.push_back(e); }
      for (int k = 0; k < K; k++) { m.idx.ptr<int>()[t * K + k] = used[k]; m.wt.ptr<float>()[t * K + k] = 0.1f + rnd(); }
    }
    const int R = T * K, N = 2 * m.cfg.I;
    for (int l : {0, 20}) {
      std::vector<uint16_t> gu[2];
      std::vector<float> y[2];
      for (int v = 0; v < 2; v++) {
        m.tu = v == 1;
        m.c.run([&](Enc& e) { m.moe_part(e, m.L[l], 0, T, false, 0); });
        gu[v].assign((size_t)R * N, 0);
        for (int p = 0; p < R; p++) {
          const int q = v ? m.inv.ptr<int>()[p] : p;
          memcpy(gu[v].data() + (size_t)p * N, m.gu.ptr<uint16_t>() + (size_t)q * N, N * 2);
        }
        y[v].assign(m.ymoe.ptr<float>(), m.ymoe.ptr<float>() + (size_t)T * m.cfg.D);
      }
      long diff = 0; int maxu = 0;
      for (size_t i = 0; i < gu[0].size(); i++)
        if (gu[0][i] != gu[1][i]) { diff++; maxu = std::max(maxu, std::abs((int)(int16_t)gu[0][i] - (int)(int16_t)gu[1][i])); }
      double maxr = 0, num = 0, den = 0;
      for (size_t i = 0; i < y[0].size(); i++) { const double d = y[0][i] - y[1][i]; num += d * d; den += (double)y[0][i] * y[0][i]; maxr = std::max(maxr, std::fabs(d) / (std::fabs(y[0][i]) + 1e-3)); }
      printf("layer %d (%s) T=%d: w13 %ld of %zu bf16 outputs differ, max %d ulp; expert sum rel. L2 %.3e, max rel %.3e\n", l,
             m.L[l].w13.fp4 ? "nvfp4" : "mxfp8", T, diff, gu[0].size(), maxu, std::sqrt(num / den), maxr);
    }
    return 0;
  }
  if (cmd == "gqcmp") {
    // ink_test gqcmp MODEL [GQ=42]: MLX's fp_gather_qmv vs ink_gqmv on random bf16 inputs, 64 (row, expert) pairs, for
    // layer 0 (NVFP4) and layer 20 (MXFP8), w13 (K 2304) and w2 (K 1152): outputs that differ and the max ulp distance.
    const int gq = argc > 3 ? atoi(argv[3]) : 42, P = 64;
    Inkling m(g, *ckp, 64, 1, 1, 64);
    uint32_t st = 12345;
    auto rnd = [&]() { st = st * 1664525u + 1013904223u; return (st >> 8) / 16777216.f; };
    for (int i = 0; i < P * 2304; i++) {
      const float v = (rnd() - 0.5f) * 4.f;
      uint32_t u; memcpy(&u, &v, 4);
      m.xs.ptr<uint16_t>()[i] = (uint16_t)(u >> 16);
    }
    for (int i = 0; i < P; i++) { m.idx.ptr<int>()[i] = (int)(rnd() * 128) % 128; m.iota.ptr<int>()[i] = i; }
    for (int l : {0, 20})
      for (int which = 0; which < 2; which++) {
        const auto& W = which ? m.L[l].w2 : m.L[l].w13;
        std::vector<uint16_t> out[2];
        for (int v = 0; v < 2; v++) {
          m.gq_force = v ? gq : 0;
          m.c.run([&](Enc& e) { m.gather_mv(e, m.xs, W.K, W, m.iota, m.idx, m.ye, P); });
          out[v].assign(m.ye.ptr<uint16_t>(), m.ye.ptr<uint16_t>() + (size_t)P * W.N);
        }
        int diff = 0, maxu = 0;
        for (size_t i = 0; i < out[0].size(); i++)
          if (out[0][i] != out[1][i]) { diff++; maxu = std::max(maxu, std::abs((int)(int16_t)out[0][i] - (int)(int16_t)out[1][i])); }
        printf("layer %d %s (K %d, %s): %d of %zu outputs differ, max %d bf16 ulp\n", l, which ? "w2" : "w13", W.K,
               W.fp4 ? "nvfp4" : "mxfp8", diff, out[0].size(), maxu);
      }
    return 0;
  }
  if (cmd == "gqreal") {
    // ink_test gqreal MODEL TOKS [GQ=42]: prefill the first sequence, then 2 decode steps with every gather GEMV run
    // by both MLX's kernel and ink_gqmv on the model's real activations; prints the calls whose outputs differ.
    auto seqs = read_toks(argv[3]);
    const int gq = argc > 4 ? atoi(argv[4]) : 42, npre = argc > 5 ? atoi(argv[5]) : 256, nst = argc > 6 ? atoi(argv[6]) : 2;
    Inkling m(g, *ckp, 256, 1, 1, 1024);
    m.chk_out = m.c.scratch((size_t)200 * 8 * 2304 * 2);
    m.chk_ref = m.c.scratch((size_t)200 * 8 * 2304 * 2);
    m.zero_slot(0);
    const int n = std::min(npre, (int)seqs[0].size());
    m.set_step(std::vector<int>(seqs[0].begin(), seqs[0].begin() + n), {0}, {n}, {0});
    m.run({n - 1});
    int bad_calls = 0;
    for (int st = 0; st < nst; st++) {
      m.gq_check = gq; m.gq_force = 0; m.chk_n = 0; m.chk_off = 0; m.chk_rows.clear(); m.chk_N.clear();
      m.set_step({seqs[0][n + st]}, {n + st}, {1}, {0});
      m.run({0});
      m.gq_check = 0; m.gq_force = -1;
      size_t off = 0;
      for (int i = 0; i < m.chk_n; i++) {
        const size_t cnt = (size_t)m.chk_rows[i] * m.chk_N[i];
        const uint16_t* a = m.chk_ref.ptr<uint16_t>() + off; const uint16_t* b = m.chk_out.ptr<uint16_t>() + off;
        int d = 0, maxu = 0, first = -1;
        for (size_t k = 0; k < cnt; k++) if (a[k] != b[k]) { if (first < 0) first = (int)k; d++; maxu = std::max(maxu, std::abs((int)(int16_t)a[k] - (int)(int16_t)b[k])); }
        if (d) { bad_calls++; printf("step %d call %d (N %d): %d of %zu differ, max %d ulp, first %d: mlx %04x ink %04x\n", st, i, m.chk_N[i], d, cnt, maxu, first, a[first], b[first]); }
        off += cnt;
      }
      if (st < 2) printf("step %d: %d calls checked\n", st, m.chk_n);
    }
    printf("gqreal: %d calls differ\n", bad_calls);
    return 0;
  }
  if (cmd == "probe") {
    // ink_test probe MODEL TOKS POS CHUNK OUT: prefill sequence 0 in CHUNK-token steps up to and including POS; OUT gets
    // every layer application's intermediates at POS (Inkling::probe_words() words per app: router logits, xmf, ob,
    // top-k ids) followed by the logits at POS (f32 [Vu]).
    auto seqs = read_toks(argv[3]);
    const int P = atoi(argv[4]), chunk = atoi(argv[5]);
    Inkling m(g, *ckp, chunk, 16, 1, P + chunk + 64);
    const int A = m.cfg.napps(), Vu = m.cfg.Vu;
    m.probe_dump = m.c.scratch((size_t)A * m.probe_words() * 4);
    if (argc > 7) {  // [APP]: also the last step's whole ob at APP, written after the logits
      m.probe_app = atoi(argv[7]);
      const size_t qc = (size_t)m.cfg.H * m.cfg.Dh;
      m.probe_full = m.c.scratch(((size_t)chunk * (qc / 2 + qc + m.cfg.H * m.cfg.Dr + m.L[0].nq / 2) +
                                  (size_t)m.cap_of(m.probe_app < m.cfg.L ? m.probe_app : m.cfg.core_start) * m.cfg.Hkv * m.cfg.Dh +
                                  (size_t)m.cfg.rel_extent * m.cfg.Dr) * 4 + (64 << 20));
    }
    m.zero_slot(0);
    for (int p0 = 0; p0 <= P; p0 += chunk) {
      const int n = std::min(chunk, (int)seqs[0].size() - p0);
      const bool last = p0 + n > P;
      m.probe_row = last ? P - p0 : -1;
      m.set_step(std::vector<int>(seqs[0].begin() + p0, seqs[0].begin() + p0 + n), {p0}, {n}, {0});
      m.run(last ? std::vector<int>{P - p0} : std::vector<int>{});
      if (last) break;
    }
    FILE* f = fopen(argv[6], "wb");
    fwrite(m.probe_dump.ptr<char>(), 4, (size_t)A * m.probe_words(), f);
    fwrite(m.logits.ptr<float>(), 4, Vu, f);
    if (m.probe_full.buf) {  // ob, qf, rs, Gq, kc, vc, projT of the last step (see Inkling::layer)
      const size_t qc = (size_t)m.cfg.H * m.cfg.Dh, T = m.T;
      const int l = m.probe_app < m.cfg.L ? m.probe_app : m.cfg.core_start + (m.probe_app - m.cfg.L) % m.cfg.nloop();
      const size_t words = T * (qc / 2 + qc + m.cfg.H * m.cfg.Dr + m.L[l].nq / 2) + (size_t)m.cap_of(l) * m.cfg.Hkv * m.cfg.Dh +
                           (size_t)m.cfg.rel_extent * m.cfg.Dr;
      fwrite(m.probe_full.ptr<char>(), 4, words, f);
      fprintf(stderr, "probe: full dump T %zu nq %d cap %d words %zu\n", T, m.L[l].nq, m.cap_of(l), words);
    }
    fclose(f);
    printf("probe: %d apps x %zu words + %d logits at pos %d (chunk %d)\n", A, m.probe_words(), Vu, P, chunk);
    return 0;
  }
  if (cmd == "experts") {
    // ink_test experts MODEL TOKS B NGEN [PREFIX]: prices a grouped expert GEMV. The first B sequences (PREFIX tokens
    // each) decode NGEN greedy steps together; every layer application's top-k ids are dumped. Prints the mean number
    // of distinct experts per application (a) across the B rows of one step (multi-agent decode) and (b) over w
    // consecutive tokens of one sequence (a w-row verify block), against the K x rows a per-row GEMV reads.
    auto seqs = read_toks(argv[3]);
    const int B = atoi(argv[4]), NG = atoi(argv[5]);
    const int P = argc > 6 ? std::min(atoi(argv[6]), (int)seqs[0].size()) : (int)seqs[0].size();
    Inkling m(g, *ckp, max_tokens, B, B, P + NG + 64);
    const int A = m.cfg.napps(), K = m.cfg.K, E = m.cfg.E, Vu = m.cfg.Vu;
    m.idx_dump = m.c.scratch((size_t)A * max_tokens * K * 4);
    std::vector<int> nxt(B), pos(B, P), sl(B), ones(B, 1), rows(B);
    auto argmax = [&](const float* l) { int a = 0; for (int v = 1; v < Vu; v++) if (l[v] > l[a]) a = v; return a; };
    for (int b = 0; b < B; b++) {
      m.zero_slot(b);
      for (int p0 = 0; p0 < P; p0 += max_tokens) {
        const int n = std::min(max_tokens, P - p0);
        m.set_step(std::vector<int>(seqs[b].begin() + p0, seqs[b].begin() + p0 + n), {p0}, {n}, {b});
        m.run(p0 + n == P ? std::vector<int>{n - 1} : std::vector<int>{});
      }
      nxt[b] = argmax(m.logits.ptr<float>());
      sl[b] = b; rows[b] = b;
    }
    std::vector<int> dump((size_t)NG * A * B * K);  // [step][app][b][k]
    for (int i = 0; i < NG; i++) {
      m.set_step(nxt, pos, ones, sl);
      m.run(rows);
      memcpy(dump.data() + (size_t)i * A * B * K, m.idx_dump.ptr<int>(), (size_t)A * B * K * 4);  // app stride = T*K = B*K
      for (int b = 0; b < B; b++) { nxt[b] = argmax(m.logits.ptr<float>() + (size_t)b * Vu); pos[b]++; }
    }
    auto at = [&](int i, int a, int b, int k) { return dump[(((size_t)i * A + a) * B + b) * K + k]; };
    auto fp4 = [&](int a) { const int l = a < m.cfg.L ? a : m.cfg.core_start + (a - m.cfg.L) % m.cfg.nloop(); return l < 20; };
    // (a) across rows
    for (int nb = 2; nb <= B; nb *= 2) {
      double d = 0, d4 = 0; int n = 0, n4 = 0;
      for (int i = 0; i < NG; i++)
        for (int a = 0; a < A; a++) {
          std::vector<char> seen(E, 0); int c = 0;
          for (int b = 0; b < nb; b++) for (int k = 0; k < K; k++) if (!seen[at(i, a, b, k)]++) c++;
          d += c; n++; if (fp4(a)) { d4 += c; n4++; }
        }
      printf("rows %d: %.2f distinct experts per application of %d (%.0f%% of a per-row read; NVFP4 apps %.2f)\n", nb,
             d / n, nb * K, 100. * d / n / (nb * K), d4 / n4);
    }
    // (b) consecutive tokens of one sequence
    for (int w = 2; w <= 8; w++) {
      double d = 0; int n = 0;
      for (int b = 0; b < B; b++)
        for (int i = 0; i + w <= NG; i++)
          for (int a = 0; a < A; a++) {
            std::vector<char> seen(E, 0); int c = 0;
            for (int j = 0; j < w; j++) for (int k = 0; k < K; k++) if (!seen[at(i + j, a, b, k)]++) c++;
            d += c; n++;
          }
      printf("verify block of %d tokens: %.2f distinct of %d (%.0f%%)\n", w, d / n, w * K, 100. * d / n / (w * K));
    }
    return 0;
  }
  if (cmd == "batch") {
    // ink_test batch MODEL TOKS CHUNK [NDEC]: every sequence prefilled alone (slot 0), then all together in shared steps
    // (one slot each, CHUNK rows per sequence per step), then NDEC decode steps of fixed tokens alone vs together. The
    // logits of each sequence must be byte-identical (batch invariance).
    auto seqs = read_toks(argv[3]);
    const int chunk = atoi(argv[4]), ndec = argc > 5 ? atoi(argv[5]) : 4;
    const int B = (int)seqs.size(), Tn = (int)seqs[0].size();
    Inkling m(g, *ckp, B * chunk, B, B, Tn + ndec + chunk + 8);
    const int Vu = m.cfg.Vu;
    auto lg = [&](int k) { return std::vector<float>(m.logits.ptr<float>() + (size_t)k * m.cfg.Vu, m.logits.ptr<float>() + (size_t)(k + 1) * m.cfg.Vu); };
    std::vector<std::vector<std::vector<float>>> solo(B), tog(B);
    for (int b = 0; b < B; b++) {
      m.zero_slot(b);
      for (int p0 = 0; p0 < Tn; p0 += chunk) {
        const int n = std::min(chunk, Tn - p0);
        m.set_step(std::vector<int>(seqs[b].begin() + p0, seqs[b].begin() + p0 + n), {p0}, {n}, {b});
        m.run({n - 1});
      }
      solo[b].push_back(lg(0));
      for (int i = 0; i < ndec; i++) { m.set_step({1000 + 7 * i + b}, {Tn + i}, {1}, {b}); m.run({0}); solo[b].push_back(lg(0)); }
    }
    for (int b = 0; b < B; b++) m.zero_slot(b);
    for (int p0 = 0; p0 < Tn; p0 += chunk) {
      const int n = std::min(chunk, Tn - p0);
      std::vector<int> tok, p0s, ns, sl, rows;
      for (int b = 0; b < B; b++) {
        tok.insert(tok.end(), seqs[b].begin() + p0, seqs[b].begin() + p0 + n);
        p0s.push_back(p0); ns.push_back(n); sl.push_back(b); rows.push_back(b * n + n - 1);
      }
      m.set_step(tok, p0s, ns, sl);
      m.run(rows);
    }
    for (int b = 0; b < B; b++) tog[b].push_back(lg(b));
    for (int i = 0; i < ndec; i++) {
      std::vector<int> tok, p0s, ns(B, 1), sl, rows;
      for (int b = 0; b < B; b++) { tok.push_back(1000 + 7 * i + b); p0s.push_back(Tn + i); sl.push_back(b); rows.push_back(b); }
      m.set_step(tok, p0s, ns, sl);
      m.run(rows);
      for (int b = 0; b < B; b++) tog[b].push_back(lg(b));
    }
    int bad = 0;
    for (int b = 0; b < B; b++)
      for (size_t k = 0; k < solo[b].size(); k++)
        if (memcmp(solo[b][k].data(), tog[b][k].data(), (size_t)Vu * 4)) { bad++; fprintf(stderr, "seq %d step %zu differs\n", b, k); }
    printf("batch: %s (%d sequences x %zu outputs, chunk %d)\n", bad ? "DIFFERENT" : "byte-identical", B, solo[0].size(), chunk);
    return bad ? 1 : 0;
  }
  if (cmd == "headcmp") {
    // ink_test headcmp MODEL TOKS R NDEC [CHUNK=256]: the cost in bits of INK_HEAD_NAX. R sequences (TOKS' sequences
    // cycled, each cut 16 tokens shorter than the one before) are prefilled into two slot sets, then NDEC greedy decode
    // steps of all R rows run on both sets with the same tokens (set A's picks): set A with the fixed-order head
    // (ink_mv16), set B with the NAX head. Everything before the head takes the same route in both, so the hidden
    // rows are the same bytes and only the head's arithmetic differs. Prints per-row max |dlogit|, KL(A || B),
    // pick flips and the margin (A's top-1 minus top-2 logit) at each flip. Needs R > INK_ROWK for the NAX head to run.
    auto seqs = read_toks(argv[3]);
    const int R = atoi(argv[4]), ndec = atoi(argv[5]), chunk = argc > 6 ? atoi(argv[6]) : 256;
    const int Tn = (int)seqs[0].size(), Vu0 = 0;
    (void)Vu0;
    Inkling m(g, *ckp, std::max(chunk, 2 * R), 2 * R, 2 * R, Tn + ndec + chunk + 8);
    const int Vu = m.cfg.Vu;
    std::vector<int> len(R);
    std::vector<std::vector<int>> first(2, std::vector<int>(R));
    for (int arm = 0; arm < 2; arm++)
      for (int r = 0; r < R; r++) {
        const auto& sq = seqs[r % seqs.size()];
        len[r] = std::max(32, Tn - 16 * r);
        const int sl = arm * R + r;
        m.zero_slot(sl);
        for (int p0 = 0; p0 < len[r]; p0 += chunk) {
          const int n = std::min(chunk, len[r] - p0);
          m.set_step(std::vector<int>(sq.begin() + p0, sq.begin() + p0 + n), {p0}, {n}, {sl});
          m.run({n - 1});
        }
        const float* l = m.logits.ptr<float>();
        first[arm][r] = (int)(std::max_element(l, l + Vu) - l);
      }
    int pre_bad = 0;
    for (int r = 0; r < R; r++) pre_bad += first[0][r] != first[1][r];
    std::vector<int> tok = first[0];
    std::vector<float> la((size_t)R * Vu), lb((size_t)R * Vu);
    double max_d = 0, max_kl = 0, sum_kl = 0, min_flip_margin = 1e9, max_flip_margin = 0;
    std::vector<double> kls, dmaxs;
    int flips = 0, rows_n = 0, hbad = 0;
    for (int i = 0; i < ndec; i++) {
      std::vector<int> rows(R), ones(R, 1), pos(R), sl(R);
      for (int r = 0; r < R; r++) { rows[r] = r; pos[r] = len[r] + i; sl[r] = r; }
      m.head_nax = false;
      m.set_step(tok, pos, ones, sl);
      m.run(rows);
      memcpy(la.data(), m.logits.ptr<float>(), la.size() * 4);
      for (int r = 0; r < R; r++) sl[r] = R + r;
      m.head_nax = true;
      m.set_step(tok, pos, ones, sl);
      m.run(rows);
      memcpy(lb.data(), m.logits.ptr<float>(), lb.size() * 4);
      for (int r = 0; r < R; r++) {
        const float *a = &la[(size_t)r * Vu], *b = &lb[(size_t)r * Vu];
        int ia = 0, ib = 0;
        double ma = -1e30, mb = -1e30, a2 = -1e30, d = 0;
        for (int v = 0; v < Vu; v++) {
          if (a[v] > ma) { a2 = ma; ma = a[v]; ia = v; } else if (a[v] > a2) a2 = a[v];
          if (b[v] > mb) { mb = b[v]; ib = v; }
          d = std::max(d, (double)fabsf(a[v] - b[v]));
        }
        double za = 0, zb = 0;
        for (int v = 0; v < Vu; v++) { za += exp(a[v] - ma); zb += exp(b[v] - mb); }
        double kl = 0;
        for (int v = 0; v < Vu; v++) {
          const double pa = exp(a[v] - ma) / za;
          if (pa > 0) kl += pa * ((a[v] - ma - log(za)) - (b[v] - mb - log(zb)));
        }
        if (!std::isfinite(d) || !std::isfinite(kl)) hbad++;
        max_d = std::max(max_d, d); max_kl = std::max(max_kl, kl); sum_kl += kl; kls.push_back(kl); dmaxs.push_back(d);
        rows_n++;
        if (ia != ib) {
          flips++;
          min_flip_margin = std::min(min_flip_margin, ma - a2); max_flip_margin = std::max(max_flip_margin, ma - a2);
          printf("  flip: step %d row %d A picks %d B picks %d, A's margin %.5f\n", i, r, ia, ib, ma - a2);
        }
        tok[r] = ia;
      }
    }
    std::sort(kls.begin(), kls.end()); std::sort(dmaxs.begin(), dmaxs.end());
    printf("headcmp: %d rows (%d sequences x %d steps, rowk %d), prefill picks differing between the slot sets %d, non-finite rows %d\n",
           rows_n, R, ndec, m.rowk, pre_bad, hbad);
    printf("  max |dlogit|: median %.3g, max %.3g; KL(A||B) nats: median %.3g, mean %.3g, p99 %.3g, max %.3g\n",
           dmaxs[dmaxs.size() / 2], max_d, kls[kls.size() / 2], sum_kl / rows_n, kls[(size_t)(kls.size() * 0.99)], max_kl);
    printf("  pick flips: %d of %d", flips, rows_n);
    if (flips) printf(" (A's margin at the flips: %.5f .. %.5f)", min_flip_margin, max_flip_margin);
    printf("\n");
    return hbad ? 1 : 0;
  }
  if (cmd == "mixed") {
    // ink_test mixed MODEL TOKS CHUNK [NA=1]: row-class invariance in mixed steps (IDEAS #76 / #89). Sequences 0..NA-1
    // are prefilled, then decode fixed tokens; sequence NA is prefilled in chunks of CHUNK rows. Alone: every decode
    // step holds the NA decode rows only, and the prefill runs in steps of its own. Mixed: step j holds the NA decode
    // rows and prefill chunk j. Every decode row's logits and the prompt's last-row logits must be byte-identical.
    auto seqs = read_toks(argv[3]);
    const int ch = atoi(argv[4]), NA = argc > 5 ? atoi(argv[5]) : 1;
    const int Tn = (int)seqs[0].size(), nd = (Tn + ch - 1) / ch, Vu = Inkling::vu_of(*ckp);
    if ((int)seqs.size() < NA + 1) { fprintf(stderr, "mixed: need %d sequences\n", NA + 1); return 1; }
    Inkling m(g, *ckp, std::max(ch, max_tokens) + NA, NA + 1, NA + 1, Tn + nd + ch + 8);
    auto lg = [&](int k) { return std::vector<float>(m.logits.ptr<float>() + (size_t)k * Vu, m.logits.ptr<float>() + (size_t)(k + 1) * Vu); };
    auto prefill = [&](int b, int slot) {
      m.zero_slot(slot);
      for (int p0 = 0; p0 < Tn; p0 += max_tokens) {
        const int n = std::min(max_tokens, Tn - p0);
        m.set_step(std::vector<int>(seqs[b].begin() + p0, seqs[b].begin() + p0 + n), {p0}, {n}, {slot});
        m.run({n - 1});
      }
    };
    std::vector<std::vector<std::vector<float>>> dec[2];
    std::vector<float> last[2];
    for (int mode = 0; mode < 2; mode++) {
      dec[mode].assign(NA, {});
      for (int a = 0; a < NA; a++) prefill(a, a);
      m.zero_slot(NA);
      for (int j = 0; j < nd; j++) {
        const int p0 = j * ch, n = std::min(ch, Tn - p0);
        std::vector<int> tok, p0s, ns, sl, rows;
        for (int a = 0; a < NA; a++) { tok.push_back(1000 + 7 * j + a); p0s.push_back(Tn + j); ns.push_back(1); sl.push_back(a); rows.push_back(a); }
        if (mode == 0) {  // alone: the decode rows, then the chunk
          m.set_step(tok, p0s, ns, sl);
          m.run(rows);
          for (int a = 0; a < NA; a++) dec[0][a].push_back(lg(a));
          m.set_step(std::vector<int>(seqs[NA].begin() + p0, seqs[NA].begin() + p0 + n), {p0}, {n}, {NA});
          m.run({n - 1});
          if (p0 + n == Tn) last[0] = lg(0);
        } else {
          tok.insert(tok.end(), seqs[NA].begin() + p0, seqs[NA].begin() + p0 + n);
          p0s.push_back(p0); ns.push_back(n); sl.push_back(NA); rows.push_back(NA + n - 1);
          m.set_step(tok, p0s, ns, sl);
          m.run(rows);
          for (int a = 0; a < NA; a++) dec[1][a].push_back(lg(a));
          if (p0 + n == Tn) last[1] = lg(NA);
        }
      }
    }
    int bad = 0;
    for (int a = 0; a < NA; a++)
      for (int j = 0; j < nd; j++)
        if (memcmp(dec[0][a][j].data(), dec[1][a][j].data(), (size_t)Vu * 4)) { bad++; if (bad <= 8) fprintf(stderr, "decode seq %d step %d differs\n", a, j); }
    const bool pb = memcmp(last[0].data(), last[1].data(), (size_t)Vu * 4) != 0;
    if (pb) fprintf(stderr, "the prompt's last row differs\n");
    printf("mixed: %s (%d decode rows x %d steps beside chunks of %d: %d differ; prompt last row %s)\n",
           bad || pb ? "DIFFERENT" : "byte-identical", NA, nd, ch, bad, pb ? "differs" : "equal");
    return bad || pb ? 1 : 0;
  }
  if (cmd == "spec") {
    auto seqs = read_toks(argv[3]);
    const int B = atoi(argv[4]), NG = atoi(argv[5]), Kfix = argc > 6 ? atoi(argv[6]) : 0;
    const int P = argc > 7 ? std::min(atoi(argv[7]), (int)seqs[0].size()) : (int)seqs[0].size();
    const int KM = Kfix > 0 ? Kfix : 7;
    if (B > (int)seqs.size() || B * (KM + 1) > 8) { fprintf(stderr, "spec: need B <= sequences and B (K + 1) <= 8\n"); return 1; }
    Inkling m(g, *ckp, max_tokens, B, B, P + NG + 64, B * 8);
    const char* dfdir = knob::raw(KN::INK_DFLASH);
    std::unique_ptr<Checkpoint> dck;
    std::unique_ptr<InkDrafter> drp;
    std::function<void()> attach;
    if (dfdir && *dfdir) {
      dck.reset(new Checkpoint(std::string(dfdir)));
      auto* d = new InkDFlash(m, B);
      d->load(*dck);
      attach = [d] { d->attach(); };
      drp.reset(d);
    } else {
      auto* d = new InkDraft(m, B);
      d->load(*ckp);
      attach = [d] { d->attach(); };
      drp.reset(d);
    }
    InkDrafter& dr = *drp;
    m.enable_tape(B * 8);
    const int Vu = m.cfg.Vu;
    auto hash = [&](const float* l) { uint64_t h = 1469598103934665603ull; const uint8_t* p = (const uint8_t*)l;
      for (size_t i = 0; i < (size_t)Vu * 4; i++) h = (h ^ p[i]) * 1099511628211ull; return h; };
    auto argmax = [&](const float* l) { int a = 0; for (int v = 1; v < Vu; v++) if (l[v] > l[a]) a = v; return a; };
    auto prefill = [&](int b) {
      m.zero_slot(b);
      dr.reset_slot(b);
      for (int p0 = 0; p0 < P; p0 += max_tokens) {
        const int n = std::min(max_tokens, P - p0);
        m.set_step(std::vector<int>(seqs[b].begin() + p0, seqs[b].begin() + p0 + n), {p0}, {n}, {b});
        m.run(p0 + n == P ? std::vector<int>{n - 1} : std::vector<int>{});
      }
      return argmax(m.logits.ptr<float>());
    };
    std::vector<std::vector<int>> ptok(B), stok(B);
    std::vector<std::vector<uint64_t>> ph(B), sh(B);
    // plain (taps on too: they only copy)
    std::vector<int> nxt(B), pos(B, P);
    for (int b = 0; b < B; b++) nxt[b] = prefill(b);
    double t0 = now();
    for (int i = 0; i < NG; i++) {
      std::vector<int> sl(B), ones(B, 1), rows(B);
      for (int b = 0; b < B; b++) { sl[b] = b; rows[b] = b; }
      m.set_step(nxt, pos, ones, sl);
      m.run(rows);
      for (int b = 0; b < B; b++) {
        const float* l = m.logits.ptr<float>() + (size_t)b * Vu;
        ptok[b].push_back(nxt[b]);
        ph[b].push_back(hash(l));
        nxt[b] = argmax(l);
        pos[b]++;
      }
    }
    const double tplain = now() - t0;
    attach();
    for (int b = 0; b < B; b++) { nxt[b] = prefill(b); pos[b] = P; }
    std::vector<InkDepth> dep(B);
    std::vector<std::vector<int>> drafts;
    std::vector<int> sl(B);
    for (int b = 0; b < B; b++) sl[b] = b;
    int rounds = 0, acc_sum = 0, drafted = 0;
    double t_draft = 0;  // drafter passes (the ANE study's bound for a drafter moved off the GPU)
    std::vector<int> hist(9, 0);
    t0 = now();
    bool going = true;
    while (going) {
      std::vector<int> ks(B);
      int kmax = 0;
      for (int b = 0; b < B; b++) { ks[b] = Kfix > 0 ? Kfix : dep[b].choose(KM); kmax = std::max(kmax, ks[b]); }
      const double tr0 = now();
      if (kmax) dr.draft(nxt, pos, sl, kmax, drafts);
      t_draft += now() - tr0;
      std::vector<int> tok, p0s, ns, tr, rows;
      for (int b = 0; b < B; b++) {
        tok.push_back(nxt[b]);
        for (int j = 0; j < ks[b]; j++) tok.push_back(drafts[b][j]);
        p0s.push_back(pos[b]); ns.push_back(ks[b] + 1); tr.push_back(ks[b] ? b * 8 : -1);
      }
      for (int r = 0; r < (int)tok.size(); r++) rows.push_back(r);
      m.set_step(tok, p0s, ns, sl, &tr);
      m.run(rows);
      const double dt = now() - tr0;
      int r = 0;
      going = false;
      for (int b = 0; b < B; b++) {
        int a = 0;
        for (int i = 0; i <= ks[b]; i++) {
          const float* l = m.logits.ptr<float>() + (size_t)(r + i) * Vu;
          const int t = argmax(l);
          if ((int)stok[b].size() < NG) { stok[b].push_back(i ? drafts[b][i - 1] : nxt[b]); sh[b].push_back(hash(l)); }
          if (i < ks[b] && drafts[b][i] == t) { a++; continue; }
          nxt[b] = t;
          break;
        }
        if (ks[b]) m.commit(b, b * 8, a + 1);
        pos[b] += a + 1;
        r += ks[b] + 1;
        dep[b].update(ks[b], a, dt);
        if (ks[b]) { rounds++; acc_sum += a; drafted += ks[b]; hist[a]++; }
        if ((int)stok[b].size() < NG) going = true;
      }
    }
    const double tspec = now() - t0;
    int bad = 0;
    for (int b = 0; b < B; b++)
      for (int i = 0; i < NG; i++)
        if (ptok[b][i] != stok[b][i] || ph[b][i] != sh[b][i]) {
          if (bad < 5) fprintf(stderr, "seq %d token %d: plain %d / %016llx, drafted %d / %016llx\n", b, i, ptok[b][i],
                               (unsigned long long)ph[b][i], stok[b][i], (unsigned long long)sh[b][i]);
          bad++;
        }
    printf("spec: %s (B=%d, %d tokens each, prefix %d, K %s)\n", bad ? "DIFFERENT" : "drafted == plain (tokens and logits bytes)",
           B, NG, P, Kfix > 0 ? std::to_string(Kfix).c_str() : "auto");
    printf("  acceptance: %.2f of %.2f drafts per round (%d rounds), %.2f tokens per round; hist", rounds ? (double)acc_sum / rounds : 0.,
           rounds ? (double)drafted / rounds : 0., rounds, rounds ? 1. + (double)acc_sum / rounds : 0.);
    for (int i = 0; i <= KM; i++) printf(" %d", hist[i]);
    printf("\n  plain %.1f tok/s per sequence, drafted %.1f (%.2fx); drafter passes %.2f s of %.2f (%.1f%%)\n", NG / tplain, NG / tspec,
           tplain / tspec, t_draft, tspec, 100 * t_draft / tspec);
    if (Kfix <= 0) {  // the depth controller's view at the end
      const InkDepth& d = dep[0];
      double e = 1, pr = 1;
      for (int k = 0; k <= KM; k++) {
        if (k) { pr *= d.rate(k); e += pr; }
        printf("  k=%d: a_k %.3f (%.1f/%.1f) E %.2f T %.1f ms (n %.0f) E/T %.2f\n", k, k ? d.rate(k) : 1.,
               d.hit[k], d.tot[k], e, d.tmodel(k) * 1e3, d.tn[k], e / d.tmodel(k) / 1e3);
      }
    }
    if (knob::raw(KN::INK_SPEC_PRINT)) { printf("  ids:"); for (int v : stok[0]) printf(" %d", v); printf("\n"); }
    return bad ? 1 : 0;
  }
  if (cmd == "gen") {
    std::vector<int> ids;
    for (char* p = argv[3]; *p;) { char* e; long v = strtol(p, &e, 10); if (e == p) break; ids.push_back((int)v); p = e; }
    const int N = atoi(argv[4]);
    Inkling m(g, *ckp, max_tokens, 1, 1, (int)ids.size() + N + max_tokens);
    m.zero_slot(0);
    std::vector<int> out;
    const double t0 = now();
    int pos = 0, nxt = 0;
    for (int p0 = 0; p0 < (int)ids.size(); p0 += max_tokens) {
      const int n = std::min(max_tokens, (int)ids.size() - p0);
      m.set_step(std::vector<int>(ids.begin() + p0, ids.begin() + p0 + n), {p0}, {n}, {0});
      m.run(p0 + n == (int)ids.size() ? std::vector<int>{n - 1} : std::vector<int>{});
      pos = p0 + n;
    }
    const double t1 = now();
    auto argmax = [&]() { const float* l = m.logits.ptr<float>(); int a = 0; for (int v = 1; v < m.cfg.Vu; v++) if (l[v] > l[a]) a = v; return a; };
    nxt = argmax();
    for (int i = 0; i < N; i++) {
      out.push_back(nxt);
      if (nxt == 200006) break;
      m.set_step({nxt}, {pos++}, {1}, {0});
      m.run({0});
      nxt = argmax();
    }
    const double t2 = now();
    printf("OUT_IDS");
    for (int v : out) printf(" %d", v);
    printf("\nprefill %zu tokens %.2f s, decode %zu tokens %.2f s (%.1f tok/s)\n", ids.size(), t1 - t0, out.size(), t2 - t1,
           out.size() / (t2 - t1));
    return 0;
  }
  if (cmd == "bench") {
    const int ctx = atoi(argv[3]);
    std::vector<int> Bs;
    for (char* p = argv[4]; *p;) { Bs.push_back((int)strtol(p, &p, 10)); if (*p == ',') p++; }
    const int N = argc > 5 ? atoi(argv[5]) : 32;
    int Bmax = 1;
    for (int b : Bs) Bmax = std::max(Bmax, b);
    auto m_ptr = make_ink(g, std::max(max_tokens, Bmax), Bmax, Bmax, ctx + (N + 2) * (int)Bs.size() * 12 + max_tokens);
    Inkling& m = *m_ptr;
    std::unique_ptr<InkDraft> dr;
    if (knob::raw(KN::INK_BENCH_DSPARK)) { dr.reset(new InkDraft(m, Bmax)); dr->load(*ckp); dr->attach(); }  // the context update's prefill cost
    // Slots are prefilled once and kept across the B list (23 Nov: the scaling sweep 1..64 at 16k re-prefilled 127
    // sequences); INK_BENCH_REFILL=1 restores a fresh prefill of every sequence per B. Decode positions continue.
    // INK_BENCH_PF = sequences prefilled together per step (default 1; rows per sequence = max_tokens / that many).
    const bool refill = envi(KN::INK_BENCH_REFILL, 0);
    const int pfb = std::max(1, envi(KN::INK_BENCH_PF, 1));
    // INK_BENCH_ROWKS2: a second pass over the B list with these codes (the opt-in routes last: a failing kernel then
    // costs only its own arms)
    std::vector<int> gpos, rowks;
    std::vector<std::vector<int>> passes;
    for (KN key : {KN::INK_BENCH_ROWKS, KN::INK_BENCH_ROWKS2}) {
      std::vector<int> rk;
      if (const char* v = knob::raw(key)) for (const char* q = v; *q;) { char* e2; rk.push_back((int)strtol(q, &e2, 10)); q = *e2 == ',' ? e2 + 1 : e2; }
      else if (passes.empty()) rk.push_back(m.rowk);
      if (!rk.empty()) passes.push_back(rk);
    }
    auto print_prof = [&](const char* what) {
      std::vector<std::pair<double, std::string>> v;
      double tot = 0;
      for (auto& [k, t] : *Enc::prof) { v.push_back({t, k}); tot += t; }
      std::sort(v.rbegin(), v.rend());
      printf("  profile (%s): %.1f ms\n", what, tot);
      for (auto& [t, k] : v) printf("  %8.1f ms %5.1f%%  %s\n", t, 100 * t / tot, k.c_str());
    };
    for (auto& pass_rowks : passes) {
    rowks = pass_rowks;
    for (int B : Bs) {
      if (refill) gpos.clear();
      double tp = 0;
      int npf = 0;
      for (int s0 = (int)gpos.size(); s0 < B; s0 += pfb) {
        const int nb = std::min(pfb, B - s0), per = std::max(16, max_tokens / nb / 16 * 16);
        std::vector<std::vector<int>> ids(nb, std::vector<int>(ctx));
        for (int j = 0; j < nb; j++) {
          m.zero_slot(s0 + j);
          for (int i = 0; i < ctx; i++) ids[j][i] = 1000 + (int)(((uint64_t)(i + 1) * 2654435761u + (s0 + j) * 97) % 150000);
        }
        const double t0 = now();
        for (int p0 = 0; p0 < ctx; p0 += per) {
          const int n = std::min(per, ctx - p0);
          std::vector<int> tok, p0s, ns, sl, rows;
          for (int j = 0; j < nb; j++) {
            tok.insert(tok.end(), ids[j].begin() + p0, ids[j].begin() + p0 + n);
            p0s.push_back(p0); ns.push_back(n); sl.push_back(s0 + j);
          }
          m.set_step(tok, p0s, ns, sl);
          m.run(p0 + n == ctx ? std::vector<int>{n - 1} : std::vector<int>{});
        }
        tp += now() - t0;
        npf += nb;
        for (int j = 0; j < nb; j++) gpos.push_back(ctx);
      }
      std::vector<int> pos(gpos.begin(), gpos.begin() + B);
      std::vector<int> slot(B), ones(B, 1);
      for (int s = 0; s < B; s++) slot[s] = s;
      std::vector<int> rows(B);
      for (int s = 0; s < B; s++) rows[s] = s;
      if (npf) printf("B=%d ctx=%d: prefill %.1f tok/s (%.2f s per sequence, %d sequences, %d a step)\n", B, ctx,
                      (double)npf * ctx / tp, tp / npf, npf, pfb);
      // INK_BENCH_ROWKS="8,0,1": the decode loop once per INK_ROWK value (model.h linc: 8 = the default route, 0 = the
      // fixed-order row kernels at every B, 1 = the NAX kernels from 2 rows), same slots, positions continue
      for (int rk : rowks) {
        m.rowk = rk % 100;  // + 100: INK_DEC_NAX=1 (row-class rows past the threshold on the NAX attention), + 200: INK_HEAD_NAX=1
        m.dec_nax = (rk / 100) & 1;
        m.head_nax = (rk / 100) & 2;
        double td = 0;
        if (Enc::prof && knob::raw(KN::INK_PROF_DECODE)) Enc::prof->clear();  // profile the decode steps only
        double gpu0 = 0;
        uint64_t d0 = 0;
        for (int i = 0; i < N + 2; i++) {
          std::vector<int> tok(B);
          for (int s = 0; s < B; s++) tok[s] = 1234 + i + 31 * s;  // distinct tokens per sequence: distinct expert sets
          m.set_step(tok, pos, ones, slot);
          const double t0 = now();
          m.run(rows);
          if (i >= 2) td += now() - t0;  // two warm-up steps
          if (i == 1) { gpu0 = m.c.gpu_s; d0 = Enc::dispatches; }
          for (auto& p : pos) p++;
        }
        printf("B=%d ctx=%d rowk=%d: decode %.2f ms/step = %.1f tok/s per sequence, %.1f aggregate\n",
               B, pos[0], rk, td / N * 1e3, N / td, (double)B * N / td);
        printf("  decode: %.0f dispatches/step, GPU busy %.2f ms/step (HY_GPU_TIME=1), wall %.2f\n",
               (double)(Enc::dispatches - d0) / N, (m.c.gpu_s - gpu0) / N * 1e3, td / N * 1e3);
        if (Enc::prof && knob::raw(KN::INK_PROF_DECODE)) { char w[64]; snprintf(w, sizeof w, "decode B=%d rowk=%d, %d steps", B, rk, N + 2); print_prof(w); }
        fflush(stdout);
      }
      for (int s = 0; s < B; s++) gpos[s] = pos[s];
    }
    }
    if (Enc::prof && !knob::raw(KN::INK_PROF_DECODE)) print_prof("whole run");
    return 0;
  }
  fprintf(stderr, "unknown command %s\n", cmd.c_str());
  return 1;
}

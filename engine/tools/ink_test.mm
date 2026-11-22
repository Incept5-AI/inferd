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
//   ink_test spec MODEL TOKS B NGEN [K] [PREFIX]  drafted == plain (D15): the first B sequences (PREFIX tokens each)
//                                                 decoded greedily together, plain and with the DSpark drafter (K
//                                                 drafts per round, 0 = cost-priced depth); every emitted token and the
//                                                 logits row behind it must be byte-identical. B (K + 1) <= 8.
// Env: INK_MAX_TOKENS (step rows, default 1024), INK_MAX_CTX (default 8192 + 512).
#include <chrono>
#include <cstdio>
#include "../src/ops/linear.h"
#include "../src/models/inkling/model.h"
#include "../src/models/inkling/dspark.h"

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
static int envi(const char* k, int d) { const char* v = getenv(k); return v ? atoi(v) : d; }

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
  Checkpoint ck(argv[2]);
  NSString* exe = [[NSBundle mainBundle] executablePath];
  std::string dir = [[exe stringByDeletingLastPathComponent] UTF8String];
  Gpu g(dir + "/inkling.metallib");
  const int max_tokens = envi("INK_MAX_TOKENS", 1024), max_ctx = envi("INK_MAX_CTX", 8192 + 512);
  if (cmd == "logits" || cmd == "repeat") {
    auto seqs = read_toks(argv[3]);
    const int chunk = atoi(argv[cmd == "logits" ? 5 : 4]);
    const int stride = cmd == "logits" && argc >= 8 ? atoi(argv[7]) : 0;
    const int B = (int)seqs.size(), Tn = (int)seqs[0].size();
    const double t0 = now();
    Inkling m(g, ck, std::max(chunk, 1), std::max(16, stride ? (chunk + stride - 1) / stride + 1 : 1), 1, Tn + chunk + 8);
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
  if (cmd == "gqcmp") {
    // ink_test gqcmp MODEL [GQ=42]: MLX's fp_gather_qmv vs ink_gqmv on random bf16 inputs, 64 (row, expert) pairs, for
    // layer 0 (NVFP4) and layer 20 (MXFP8), w13 (K 2304) and w2 (K 1152): outputs that differ and the max ulp distance.
    const int gq = argc > 3 ? atoi(argv[3]) : 42, P = 64;
    Inkling m(g, ck, 64, 1, 1, 64);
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
    Inkling m(g, ck, 256, 1, 1, 1024);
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
    Inkling m(g, ck, chunk, 16, 1, P + chunk + 64);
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
    Inkling m(g, ck, max_tokens, B, B, P + NG + 64);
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
    Inkling m(g, ck, B * chunk, B, B, Tn + ndec + chunk + 8);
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
  if (cmd == "spec") {
    auto seqs = read_toks(argv[3]);
    const int B = atoi(argv[4]), NG = atoi(argv[5]), Kfix = argc > 6 ? atoi(argv[6]) : 0;
    const int P = argc > 7 ? std::min(atoi(argv[7]), (int)seqs[0].size()) : (int)seqs[0].size();
    const int KM = Kfix > 0 ? Kfix : 7;
    if (B > (int)seqs.size() || B * (KM + 1) > 8) { fprintf(stderr, "spec: need B <= sequences and B (K + 1) <= 8\n"); return 1; }
    Inkling m(g, ck, max_tokens, B, B, P + NG + 64, B * 8);
    InkDraft dr(m, B);
    dr.load(ck);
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
    dr.attach();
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
    if (getenv("INK_SPEC_PRINT")) { printf("  ids:"); for (int v : stok[0]) printf(" %d", v); printf("\n"); }
    return bad ? 1 : 0;
  }
  if (cmd == "gen") {
    std::vector<int> ids;
    for (char* p = argv[3]; *p;) { char* e; long v = strtol(p, &e, 10); if (e == p) break; ids.push_back((int)v); p = e; }
    const int N = atoi(argv[4]);
    Inkling m(g, ck, max_tokens, 1, 1, (int)ids.size() + N + max_tokens);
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
    Inkling m(g, ck, max_tokens, Bmax, Bmax, ctx + N + max_tokens);
    std::unique_ptr<InkDraft> dr;
    if (getenv("INK_BENCH_DSPARK")) { dr.reset(new InkDraft(m, Bmax)); dr->load(ck); dr->attach(); }  // the context update's prefill cost
    for (int B : Bs) {
      std::vector<int> pos(B, 0);
      double tp = 0;
      for (int s = 0; s < B; s++) {
        m.zero_slot(s);
        std::vector<int> ids(ctx);
        for (int i = 0; i < ctx; i++) ids[i] = 1000 + (int)(((uint64_t)(i + 1) * 2654435761u + s * 97) % 150000);
        const double t0 = now();
        for (int p0 = 0; p0 < ctx; p0 += max_tokens) {
          const int n = std::min(max_tokens, ctx - p0);
          m.set_step(std::vector<int>(ids.begin() + p0, ids.begin() + p0 + n), {p0}, {n}, {s});
          m.run(p0 + n == ctx ? std::vector<int>{n - 1} : std::vector<int>{});
        }
        tp += now() - t0;
        pos[s] = ctx;
      }
      std::vector<int> slot(B), ones(B, 1);
      for (int s = 0; s < B; s++) slot[s] = s;
      std::vector<int> rows(B);
      for (int s = 0; s < B; s++) rows[s] = s;
      double td = 0;
      if (Enc::prof && getenv("INK_PROF_DECODE")) Enc::prof->clear();  // profile the decode steps only
      double gpu0 = 0;
      uint64_t d0 = 0;
      for (int i = 0; i < N + 2; i++) {
        std::vector<int> tok(B, 1234 + i);
        m.set_step(tok, pos, ones, slot);
        const double t0 = now();
        m.run(rows);
        if (i >= 2) td += now() - t0;  // two warm-up steps
        if (i == 1) { gpu0 = m.c.gpu_s; d0 = Enc::dispatches; }
        for (auto& p : pos) p++;
      }
      printf("B=%d ctx=%d: prefill %.1f tok/s (%.2f s per sequence), decode %.2f ms/step = %.1f tok/s per sequence, %.1f aggregate\n",
             B, ctx, (double)B * ctx / tp, tp / B, td / N * 1e3, N / td, (double)B * N / td);
      printf("  decode: %.0f dispatches/step, GPU busy %.2f ms/step (HY_GPU_TIME=1), wall %.2f\n",
             (double)(Enc::dispatches - d0) / N, (m.c.gpu_s - gpu0) / N * 1e3, td / N * 1e3);
    }
    if (Enc::prof) {  // PROF_KERNELS=1: GPU ms per kernel name over the whole run (every dispatch alone)
      std::vector<std::pair<double, std::string>> v;
      double tot = 0;
      for (auto& [k, t] : *Enc::prof) { v.push_back({t, k}); tot += t; }
      std::sort(v.rbegin(), v.rend());
      for (auto& [t, k] : v) printf("  %8.1f ms %5.1f%%  %s\n", t, 100 * t / tot, k.c_str());
    }
    return 0;
  }
  fprintf(stderr, "unknown command %s\n", cmd.c_str());
  return 1;
}

// ink_check: Inkling 2 Mini correctness and speed checks (study log the development notes).
//   ink_check logits SNAP TOKS OUT STRIDE [CHUNK] [BATCH]
//       teacher-forced logits (f32, softcapped, VU columns) at positions STRIDE-1, 2 STRIDE-1, ... of every sequence
//       of TOKS ("B T" then B lines of ids), written [B][T/STRIDE][VU] (the Mac lane's ALL.bin layout). CHUNK rows
//       per step (1 = the decode path); BATCH=1 runs all sequences side by side in the same steps.
//   ink_check bench SNAP B CTX NDEC [CHUNK]
//       prefill B sequences of CTX tokens (one at a time, CHUNK rows per step), then NDEC greedy decode steps of B
//       rows. Tokens from INK_TOKS (a TOKS file, sequences cycled) or synthetic.
//   ink_check gen SNAP TOKS N    greedy continuation of sequence 0 (ids printed)
//   ink_check spec SNAP TOKS CTX N  DSpark: drafted greedy output must equal plain; tokens/cycle and speed (DRAFT_ADAPT, DRAFT_K)
//   ink_check specb SNAP TOKS CTX B NCYC [WARM]  batched drafted cycles (the scheduler's protocol), ms/cycle, depth; SPECB_PLAIN=1
//   ink_check snap SNAP TOKS L N    prefix snapshot / restore check (restored decode == original, byte for byte)
#include <cuda_profiler_api.h>
#include <cstdlib>
#include <chrono>
#include <cstring>
#include <fstream>
#include <sstream>

#include "../src/ink_drafter.h"
#include "../src/ink_model.h"

using namespace ink;
static double now() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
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
  setenv("INK_CHECK_LAUNCH", "1", 0);  // launch errors DIE here (gemm.h launch_check); INK_CHECK_LAUNCH=0 to disable
  if (argc < 3) {
    fprintf(stderr, "usage: see the header of tools/ink_check.cu\n");
    return 1;
  }
  std::string cmd = argv[1], snap = argv[2];
  InkModel m;
  if (cmd == "logits") {
    if (argc < 6) DIE("logits SNAP TOKS OUT STRIDE [CHUNK] [BATCH]");
    int B, Tn;
    auto seqs = read_toks(argv[3], B, Tn);
    const int S = atoi(argv[5]), chunk = argc > 6 ? atoi(argv[6]) : 256, batch = argc > 7 ? atoi(argv[7]) : 0;
    const int nb = batch ? B : 1, per = Tn / S;
    m.load_linear(snap, chunk * nb, std::max(1, chunk * nb / S + nb), nb, Tn + 8, chunk);
    std::vector<float> out((size_t)B * per * VU);
    std::vector<float> row(VU);
    double t0 = now();
    auto run = [&](const std::vector<int>& which) {
      for (size_t i = 0; i < which.size(); i++) m.reset_slot((int)i);
      for (int c0 = 0; c0 < Tn; c0 += chunk) {
        const int n = std::min(chunk, Tn - c0);
        StepHost h;
        std::vector<std::pair<int, int>> want;  // (sequence, position) per logit row
        for (size_t i = 0; i < which.size(); i++) {
          const int b = which[i], r0 = (int)h.tokens.size();
          h.add((int)i, c0, seqs[b].data() + c0, n, 0);
          for (int j = 0; j < n; j++)
            if ((c0 + j + 1) % S == 0) { h.logit_rows.push_back(r0 + j); want.push_back({b, c0 + j}); }
        }
        const int nl = m.forward(h);
        for (int k = 0; k < nl; k++) {
          CK(cudaMemcpy(row.data(), m.logits + (size_t)k * VPAD, VU * 4, cudaMemcpyDeviceToHost));
          const int b = want[k].first, pi = (want[k].second + 1) / S - 1;
          memcpy(&out[((size_t)b * per + pi) * VU], row.data(), VU * 4);
        }
      }
    };
    if (batch) {
      std::vector<int> all(B);
      for (int b = 0; b < B; b++) all[b] = b;
      run(all);
    } else {
      for (int b = 0; b < B; b++) run({b});
    }
    double t1 = now();
    FILE* f = fopen(argv[4], "wb");
    fwrite(out.data(), 4, out.size(), f);
    fclose(f);
    fprintf(stderr, "logits: %d x %d tokens, chunk %d%s, %d rows written, %.1f s\n", B, Tn, chunk,
            batch ? " (batched)" : "", B * per, t1 - t0);
    for (int b = 0; b < B; b++) {
      const float* r = &out[((size_t)b * per + per - 1) * VU];
      int a = 0;
      for (int v = 1; v < VU; v++) if (r[v] > r[a]) a = v;
      fprintf(stderr, "  seq %d last top-1 %d\n", b, a);
    }
    return 0;
  }
  if (cmd == "bench") {
    if (argc < 6) DIE("bench SNAP B CTX NDEC [CHUNK]");
    const int B = atoi(argv[3]), ctx = atoi(argv[4]), ndec = atoi(argv[5]), chunk = argc > 6 ? atoi(argv[6]) : 1024;
    std::vector<std::vector<int>> src;
    if (getenv("INK_TOKS")) {
      int b, t;
      src = read_toks(getenv("INK_TOKS"), b, t);
    }
    std::vector<std::vector<int>> seqs(B, std::vector<int>(ctx));
    uint32_t x = 12345;
    for (int b = 0; b < B; b++)
      for (int t = 0; t < ctx; t++) {
        if (!src.empty()) {
          const auto& s = src[b % src.size()];
          // sequences cycled, offset per batch row so rows differ
          seqs[b][t] = s[(t + 997 * (b / src.size())) % s.size()];
        } else {
          x = x * 1664525u + 1013904223u;
          seqs[b][t] = 1000 + (x >> 8) % 150000;
        }
      }
    m.load_linear(snap, std::max(chunk, B), B, B, ctx + ndec + 8, chunk);
    // prefill, one sequence at a time
    double tp = 0;
    for (int b = 0; b < B; b++) {
      m.reset_slot(b);
      double t0 = now();
      for (int c0 = 0; c0 < ctx; c0 += chunk) {
        const int n = std::min(chunk, ctx - c0);
        StepHost h;
        h.add(b, c0, seqs[b].data() + c0, n, c0 + n == ctx ? 1 : 0);
        m.forward(h);
      }
      tp += now() - t0;
      seqs[b].push_back(m.h_argmax[0]);
    }
    printf("prefill B=%d ctx=%d chunk=%d: %.1f tok/s (%.3f s per sequence)\n", B, ctx, chunk, (double)B * ctx / tp,
           tp / B);
    // decode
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
    CK(cudaProfilerStart());  // nsys --capture-range=cudaProfilerApi: decode steps only
    double t0 = now();
    for (int i = 0; i < ndec; i++) step();
    double dt = now() - t0;
    CK(cudaProfilerStop());
    printf("decode B=%d ctx=%d: %.2f ms/step, %.1f tok/s aggregate, %.1f tok/s per sequence\n", B, ctx,
           dt / ndec * 1e3, (double)B * ndec / dt, ndec / dt);
    printf("seq 0 tail:");
    for (size_t i = seqs[0].size() - std::min<size_t>(16, ndec); i < seqs[0].size(); i++) printf(" %d", seqs[0][i]);
    printf("\n");
    return 0;
  }
  if (cmd == "gen") {
    if (argc < 5) DIE("gen SNAP TOKS N");
    int B, Tn;
    auto seqs = read_toks(argv[3], B, Tn);
    const int N = atoi(argv[4]);
    m.load_linear(snap, 1024, 1, 1, Tn + N + 8, 1024);
    m.reset_slot(0);
    std::vector<int> s = seqs[0];
    for (int c0 = 0; c0 < Tn; c0 += 1024) {
      const int n = std::min(1024, Tn - c0);
      StepHost h;
      h.add(0, c0, s.data() + c0, n, c0 + n == Tn ? 1 : 0);
      m.forward(h);
    }
    s.push_back(m.h_argmax[0]);
    for (int i = 1; i < N; i++) {
      StepHost h;
      const int pos = (int)s.size() - 1;
      h.add(0, pos, &s[pos], 1, 1);
      m.forward(h);
      s.push_back(m.h_argmax[0]);
    }
    printf("GEN");
    for (int i = Tn; i < (int)s.size(); i++) printf(" %d", s[i]);
    printf("\n");
    return 0;
  }
  if (cmd == "snap") {
    // snapshot / restore check through the server's API: prefill L tokens in slot 0, snapshot (copy_slot + shared pages
    // + a private copy of the partial page), decode N teacher-forced steps in slot 0, restore into slot 1, decode the
    // same N steps there: the logits must be byte-identical.
    if (argc < 6) DIE("snap SNAP TOKS L N");
    int B, Tn;
    auto seqs = read_toks(argv[3], B, Tn);
    const int Lp = atoi(argv[4]), N = atoi(argv[5]);
    if (Lp + N > Tn) DIE("snap: L + N > %d", Tn);
    const auto& tk = seqs[0];
    const int np = cdiv(Lp + N, KPAGE), full = Lp / KPAGE;
    m.load(snap, 1024, 2, 2, (size_t)(2 * np + 2) * KPAGE * NGLOB * KVC * 2 * (env_int("KV8", 0) ? 1 : 2), 1);
    int next_page = 0;
    int* bt0 = m.h_block_table.data();
    int* bt1 = bt0 + m.max_pages;
    for (int i = 0; i < np; i++) bt0[i] = next_page++;
    m.reset_slot(0);
    for (int c0 = 0; c0 < Lp; c0 += 1000) {  // not a multiple of the tile, on purpose
      const int n = std::min(1000, Lp - c0);
      StepHost h;
      h.add(0, c0, tk.data() + c0, n, 0);
      m.forward(h);
    }
    const int snap_slot = 2;
    int snap_page = -1;
    m.copy_slot(0, snap_slot);
    if (Lp % KPAGE) { snap_page = next_page++; m.copy_page(bt0[full], snap_page); }
    std::vector<float> a((size_t)N * VU), b((size_t)N * VU);
    auto dec = [&](int slot, std::vector<float>& out) {
      for (int i = 0; i < N; i++) {
        StepHost h;
        h.add(slot, Lp + i, &tk[Lp + i], 1, 1);
        m.forward(h);
        CK(cudaMemcpy(&out[(size_t)i * VU], m.logits, VU * 4, cudaMemcpyDeviceToHost));
      }
    };
    dec(0, a);
    for (int i = 0; i < full; i++) bt1[i] = bt0[i];
    for (int i = full; i < np; i++) bt1[i] = next_page++;
    if (snap_page >= 0) m.copy_page(snap_page, bt1[full]);
    m.copy_slot(snap_slot, 1);
    dec(1, b);
    size_t diff = 0;
    double maxd = 0;
    for (size_t i = 0; i < a.size(); i++) {
      if (memcmp(&a[i], &b[i], 4)) diff++;
      maxd = std::max(maxd, (double)fabsf(a[i] - b[i]));
    }
    printf("snap: L %d, %d decode steps, %zu of %zu logits differ (max |d| %.3g): %s\n", Lp, N, diff, a.size(), maxd,
           diff ? "FAIL" : "restored == original, byte for byte");
    return diff ? 1 : 0;
  }
  if (cmd == "specb") {
    // Batched drafted decode, the scheduler's cycle (draft for every sequence, one verify step, accept, context
    // append) for B sequences of CTX tokens from TOKS (cycled, offset per row as in bench). NCYC measured cycles after
    // WARM; nsys --capture-range=cudaProfilerApi sees the measured cycles only. SPECB_PLAIN=1: no drafter, one row per
    // sequence per step (the plain baseline on the same prompts).
    if (argc < 7) DIE("specb SNAP TOKS CTX B NCYC [WARM]");
    int nb, Tn;
    auto src = read_toks(argv[3], nb, Tn);
    const int ctx = atoi(argv[4]), B = atoi(argv[5]), ncyc = atoi(argv[6]), warm = argc > 7 ? atoi(argv[7]) : 40;
    const bool plain = env_int("SPECB_PLAIN", 0) != 0;
    std::vector<std::vector<int>> seqs(B, std::vector<int>(ctx));
    for (int b = 0; b < B; b++)
      for (int t = 0; t < ctx; t++) {
        const auto& s = src[b % src.size()];
        seqs[b][t] = s[(t + 997 * (b / src.size())) % s.size()];
      }
    const int total = ctx + (warm + ncyc) * 8 + 16;
    m.load_linear(snap, 1024, std::max(64, B * 8), B, total, 1024);
    Drafter* dr = nullptr;
    if (!plain) { dr = new Drafter(); dr->load("mtp", m, B, 1024); }
    std::vector<int> pos(B), bonus(B), npend(B, 0), slot(B);
    std::vector<std::vector<int>> gen(B);  // generated tokens per sequence (SPECB_OUT: one line each)
    for (int b = 0; b < B; b++) {
      slot[b] = b;
      m.reset_slot(b);
      for (int c0 = 0; c0 < ctx; c0 += 1024) {
        const int n = std::min(1024, ctx - c0);
        StepHost h;
        h.add(b, c0, seqs[b].data() + c0, n, c0 + n == ctx ? 1 : 0);
        m.forward(h);
        if (dr) {
          std::vector<int> rows(n), ps(n), sl(n, b);
          for (int i = 0; i < n; i++) rows[i] = i, ps[i] = c0 + i;
          dr->append_context(rows.data(), ps.data(), sl.data(), n);
        }
      }
      bonus[b] = m.h_argmax[0];
      pos[b] = ctx;
      gen[b].push_back(bonus[b]);
    }
    const int K = dr ? dr->block - 1 : 0;
    std::vector<int> drafts((size_t)B * std::max(K, 1)), rowbuf, crow, cpos, cslot;
    double td = 0, tv = 0;
    long toks = 0, vrows = 0;
    int hist[9] = {};
    for (int c = 0; c < warm + ncyc; c++) {
      if (c == warm) CK(cudaProfilerStart());
      const double t0 = now();
      if (dr) dr->draft(slot.data(), pos.data(), bonus.data(), B, drafts.data());
      const double t1 = now();
      StepHost h;
      for (int b = 0; b < B; b++) {
        if (dr) {
          const int nd = dr->nd[b];
          rowbuf.assign(nd + 1, bonus[b]);
          for (int j = 0; j < nd; j++) rowbuf[j + 1] = drafts[(size_t)b * K + j];
          h.add(b, pos[b], rowbuf.data(), nd + 1, 2, 1, npend[b]);
        } else {
          h.add(b, pos[b], &bonus[b], 1, 1);
        }
      }
      m.forward(h);
      const double t2 = now();
      crow.clear(), cpos.clear(), cslot.clear();
      int li = 0, step_toks = 0;
      for (int b = 0; b < B; b++) {
        int n = 0;
        if (dr) {
          const int nd = dr->nd[b];
          while (n < nd && drafts[(size_t)b * K + n] == m.h_argmax[li + n]) n++;
          for (int j = 0; j < n; j++) gen[b].push_back(drafts[(size_t)b * K + j]);
          bonus[b] = m.h_argmax[li + n];
          gen[b].push_back(bonus[b]);
          li += nd + 1;
          for (int j = 0; j <= n; j++) crow.push_back(h.seq_row0[b] + j), cpos.push_back(pos[b] + j), cslot.push_back(b);
          npend[b] = n + 1;
          if (c >= warm) hist[nd]++;
        } else {
          bonus[b] = m.h_argmax[li++];
          gen[b].push_back(bonus[b]);
        }
        pos[b] += n + 1;
        step_toks += n + 1;
      }
      if (dr) dr->append_context(crow.data(), cpos.data(), cslot.data(), (int)crow.size());
      const double t3 = now();
      if (c >= warm) { td += t1 - t0; tv += t3 - t1; toks += step_toks; vrows += (long)h.tokens.size(); }
    }
    CK(cudaProfilerStop());
    const double tc = td + tv;
    printf("specb%s B=%d ctx=%d: %.2f ms/cycle (draft %.2f, verify+accept %.2f), %.1f verify rows/cycle, "
           "%.2f tokens/seq/cycle, %.1f tok/s aggregate\n", plain ? " plain" : "", B, ctx, tc / ncyc * 1e3,
           td / ncyc * 1e3, tv / ncyc * 1e3, (double)vrows / ncyc, (double)toks / ncyc / B, toks / tc);
    if (const char* fo = getenv("SPECB_OUT")) {
      FILE* f = fopen(fo, "w");
      for (int b = 0; b < B; b++) {
        for (int t : gen[b]) fprintf(f, "%d ", t);
        fprintf(f, "\n");
      }
      fclose(f);
    }
    if (dr) {
      printf("depth (sequence-cycles):");
      for (int k = 0; k <= K; k++) printf(" %d:%d", k, hist[k]);
      printf("\n");
    }
    return 0;
  }
  if (cmd == "spec") {
    // DSpark check: greedy continuation of sequence 0's first CTX tokens, plain (one row per step) and drafted (verify
    // blocks through the scheduler's protocol); the token streams must be equal. Reports tokens per cycle and tok/s.
    if (argc < 6) DIE("spec SNAP TOKS CTX N");
    int B, Tn;
    auto seqs = read_toks(argv[3], B, Tn);
    const int ctx = std::min(atoi(argv[4]), Tn), N = atoi(argv[5]);
    const std::vector<int> prompt(seqs[0].begin(), seqs[0].begin() + ctx);
    m.load_linear(snap, 1024, 16, 1, ctx + N + 16, 1024);
    std::vector<float> row(VU);
    auto margin = [&](int k) {  // top-1 minus top-2 of logit row k
      CK(cudaMemcpy(row.data(), m.logits + (size_t)k * VPAD, VU * 4, cudaMemcpyDeviceToHost));
      float a = -INFINITY, b = -INFINITY;
      for (float v : row) { if (v > a) { b = a; a = v; } else if (v > b) b = v; }
      return a - b;
    };
    Drafter* dr = nullptr;
    auto prefill = [&]() {
      m.reset_slot(0);
      for (int c0 = 0; c0 < ctx; c0 += 1024) {
        const int n = std::min(1024, ctx - c0);
        StepHost h;
        h.add(0, c0, prompt.data() + c0, n, c0 + n == ctx ? 1 : 0);
        m.forward(h);
        if (dr) {
          std::vector<int> rows(n), pos(n), slot(n, 0);
          for (int i = 0; i < n; i++) rows[i] = i, pos[i] = c0 + i;
          dr->append_context(rows.data(), pos.data(), slot.data(), n);
        }
      }
      return m.h_argmax[0];
    };
    // plain
    std::vector<int> plain;
    std::vector<float> marg;
    double tp = 0;
    {
      plain.push_back(prefill());
      for (int w = 0; w < 2 && (int)plain.size() < N; w++) {  // warm (graph capture)
        StepHost h; const int pos = ctx + (int)plain.size() - 1;
        h.add(0, pos, &plain.back(), 1, 1); m.forward(h); marg.push_back(margin(0)); plain.push_back(m.h_argmax[0]);
      }
      const int n0 = (int)plain.size();
      while ((int)plain.size() < N) {
        StepHost h;
        const int pos = ctx + (int)plain.size() - 1;
        h.add(0, pos, &plain.back(), 1, 1);
        double t0 = now();
        m.forward(h);
        tp += now() - t0;
        marg.push_back(margin(0));
        plain.push_back(m.h_argmax[0]);
      }
      printf("plain: %d tokens, %.2f ms/token, %.1f tok/s\n", N - n0, tp / (N - n0) * 1e3, (N - n0) / tp);
    }
    // drafted
    dr = new Drafter();
    dr->load("mtp", m, 1, 1024);
    std::vector<int> out;
    out.push_back(prefill());
    int pos = ctx, npend = 0, cycles = 0, drafted = 0, accepted = 0, slot = 0;
    double td = 0, tdraft = 0;
    std::vector<int> drafts(dr->block - 1), rows;
    int hist[9] = {};
    const int warm = 3;
    int n_at_warm = 0;
    while ((int)out.size() < N) {
      int bonus = out.back();
      double t0 = now();
      dr->draft(&slot, &pos, &bonus, 1, drafts.data());
      double t1 = now();
      const int nd = dr->nd[0];
      rows.assign(1, bonus);
      for (int j = 0; j < nd; j++) rows.push_back(drafts[j]);
      StepHost h;
      h.add(0, pos, rows.data(), nd + 1, 2, 1, npend);
      m.forward(h);
      int n = 0;
      while (n < nd && drafts[n] == m.h_argmax[n]) n++;
      for (int j = 0; j < n; j++) out.push_back(drafts[j]);
      out.push_back(m.h_argmax[n]);
      std::vector<int> cr(n + 1), cp(n + 1), cs(n + 1, 0);
      for (int j = 0; j <= n; j++) cr[j] = j, cp[j] = pos + j;
      dr->append_context(cr.data(), cp.data(), cs.data(), n + 1);
      double t2 = now();
      if (cycles >= warm) { td += t2 - t0; tdraft += t1 - t0; drafted += nd; accepted += n; hist[nd]++; }
      else n_at_warm = (int)out.size();
      cycles++;
      npend = n + 1;
      pos += n + 1;
    }
    out.resize(N);
    const int ntok = N - n_at_warm, ncyc = cycles - warm;
    int div = -1;
    for (int i = 0; i < N; i++)
      if (out[i] != plain[i]) { div = i; break; }
    printf("drafted: %d tokens in %d cycles (%.2f tokens/cycle, %.2f drafts/cycle, %.0f%% accepted), %.2f ms/cycle "
           "(draft %.2f), %.1f tok/s = %.2fx plain\n", ntok, ncyc, (double)ntok / ncyc, (double)drafted / ncyc,
           drafted ? 100.0 * accepted / drafted : 0.0, td / ncyc * 1e3, tdraft / ncyc * 1e3, ntok / td,
           (ntok / td) / ((N - 3) / tp));
    printf("depth histogram (cycles with k drafts):");
    for (int k = 0; k < 8; k++) printf(" %d:%d", k, hist[k]);
    printf("\n");
    if (div < 0) printf("drafted == plain: all %d tokens equal\n", N);
    else printf("DIVERGED at token %d (plain %d, drafted %d); plain's top-1 margin there %.4f logits\n", div, plain[div],
                out[div], div > 0 ? marg[div - 1] : -1.f);
    printf("OUT");
    for (int i = 0; i < N; i++) printf(" %d", out[i]);
    printf("\n");
    return 0;
  }
  DIE("unknown command %s", cmd.c_str());
}

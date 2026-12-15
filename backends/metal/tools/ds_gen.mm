// ds_gen MODEL_DIR TOKENS TABLES_JSON OUT_PREFIX [--chunk C] [--gen N] [--pair] [--T n]
// DeepSeek-V4.1 serving path check (src/dsv41_model.h, the whole model resident): prefill the first sequence of TOKENS
// ("B T" then rows of ids) in chunks of C rows (odd C exercises the ratio-2 pending row), write the last prompt
// position's logits (f32 [V]) to OUT_PREFIX.logits.bin, then greedy-decode N tokens. --pair runs two copies of the
// sequence in the same steps and reports whether the two agree bit for bit (batching must not change a sequence).
// Compare the logits with tools/ds_compare.py-style checks against dsv41_ref.py / ds_fwd at the same T.
// --tail N (p20-ds): prefill the first T-N tokens, then feed the last N prompt tokens one row per step (the decode path,
// teacher-forced) and write their logits (f32 [N, V]) to OUT_PREFIX.tail.bin: positions T-N .. T-1, comparable with a
// reference that stores every position. The last one is also OUT_PREFIX.logits.bin.
// --draft K (p20-ds step 5): greedy generation with DSpark drafts, verifying up to K (<= 5) drafts a round; prints the
// tokens (comparable with a run without --draft: they must be identical), rounds and accepted drafts.
// --each (ds-256): every sequence of TOKENS in turn on one load (a fresh sequence each), with --all or --tail, files
// OUT_PREFIX.s<i>.all.bin / .tail.bin; no decode. For panel KL on big models (one load instead of one per sequence).
// --all (p20-ds): the prompt through the prefill path (chunks of C) writing every position's logits (f32 [T, V]) to
// OUT_PREFIX.all.bin: the prefill half of the 2,047-position gate (allpos.py). Needs DS_CONE=0.
#include <algorithm>
#include <fstream>
#include "tokfile.h"  // checked token-file reads (IDEAS #103)
#include "../src/dsv41_model.h"
#include "../src/models/dsv41/dspark.h"

int main(int argc, char** argv) {
  for (int i = 5; i < argc; i++) if (std::string(argv[i]) == "--all") setenv("DS_CONE", "0", 1);  // every row is needed
  knob::init(argc, argv, "ds_gen");  // the preset layer (exact by default; --preset fast | legacy), like decode_test
  if (argc < 5) { fprintf(stderr, "usage: ds_gen MODEL TOKENS TABLES OUT [--chunk C] [--gen N] [--pair] [--T n]\n"); return 1; }
  setenv("RESIDENCY", "1", 0);  // 279 GiB of weights: without a residency set every command buffer re-wires its layer
  @autoreleasepool {
    int C = 512, N = 16, Tmax = 0, nseq = 1, tail = 0, dk = -1, dbench = 0;
    bool pair = false, all = false, each = false;
    std::string kos;  // --kos "set;set;...": after the plain decode, knock-out timing (Dsv41 ds_ko; output garbage)
    for (int i = 5; i < argc; i++) {
      std::string a = argv[i];
      if (a == "--chunk" && i + 1 < argc) C = atoi(argv[++i]);
      else if (a == "--gen" && i + 1 < argc) N = atoi(argv[++i]);
      else if (a == "--draft-bench" && i + 1 < argc) dbench = atoi(argv[++i]);
      else if (a == "--T" && i + 1 < argc) Tmax = atoi(argv[++i]);
      else if (a == "--pair") { pair = true; nseq = 2; }
      else if (a == "--tail" && i + 1 < argc) tail = atoi(argv[++i]);
      else if (a == "--draft" && i + 1 < argc) dk = atoi(argv[++i]);
      else if (a == "--nseq" && i + 1 < argc) nseq = atoi(argv[++i]);
      else if (a == "--all") all = true;
      else if (a == "--each") each = true;
      else if (a == "--kos" && i + 1 < argc) kos = argv[++i];
    }
    std::ifstream tf(argv[2]);
    int B, T;
    if (!tok_header(tf, argv[2], B, T)) return 1;
    std::vector<int> toks(T);
    if (!tok_ids(tf, argv[2], toks)) return 1;
    std::vector<std::vector<int>> rows{toks};
    if (each) {
      for (int b = 1; b < B; b++) { rows.emplace_back(T); if (!tok_ids(tf, argv[2], rows.back())) return 1; }
      if (!all && tail <= 0) { fprintf(stderr, "--each needs --all or --tail\n"); return 1; }
      if (pair || nseq != 1 || dk >= 0) { fprintf(stderr, "--each: one sequence at a time, no drafts\n"); return 1; }
    }
    if (Tmax > 0 && Tmax < T) { for (auto& r : rows) r.resize(Tmax); toks.resize(Tmax); T = Tmax; }
    Gpu g("build/core.metallib");
    Checkpoint ck(argv[1], ds_names(argv[1]));  // EXL3 packs: release names (models/dsv41/exl3.h)
    Dsv41 m(g, ck);
    const double t0 = CFAbsoluteTimeGetCurrent();
    m.load(argv[3], nseq * std::max(C, 1));
    fprintf(stderr, "loaded in %.1f s\n", CFAbsoluteTimeGetCurrent() - t0);
    std::unique_ptr<DsDraft> dr;
    if (dk >= 0) { dr = std::make_unique<DsDraft>(m); dr->load(); if (nseq != 1) { fprintf(stderr, "--draft: one sequence\n"); return 1; } }
    if (each) {  // --each: one load, every sequence
      std::vector<float> lg(m.V), al(all ? (size_t)T * m.V : 0);
      for (int b = 0; b < (int)rows.size(); b++) {
        DsSeq s;
        m.init_seq(s, T + 16);
        std::vector<float> tl;
        const double tb = CFAbsoluteTimeGetCurrent();
        for (int p = 0; p < T;) {
          const int e = p >= T - tail ? p + 1 : std::min(T - tail, p + C);
          std::vector<Dsv41::Item> items{{&s, std::vector<int>(rows[b].begin() + p, rows[b].begin() + e), false, e >= T - tail}};
          if (all) m.all_out = al.data() + (size_t)p * m.V;
          m.step(items, lg.data());
          m.all_out = nullptr;
          if (p >= T - tail) tl.insert(tl.end(), lg.begin(), lg.end());
          p = e;
        }
        const std::string pre = std::string(argv[4]) + ".s" + std::to_string(b);
        if (tail > 0) std::ofstream(pre + ".tail.bin", std::ios::binary).write((char*)tl.data(), tl.size() * 4);
        if (all) std::ofstream(pre + ".all.bin", std::ios::binary).write((char*)al.data(), al.size() * 4);
        printf("sequence %d: %d tokens in %.1f s\n", b, T, CFAbsoluteTimeGetCurrent() - tb);
        fflush(stdout);
      }
      return 0;
    }
    std::vector<DsSeq> seqs(nseq);
    int kocap = 0;  // --kos: room for every set's steps (KO_STEPS + 4 each)
    if (!kos.empty()) kocap = (int)(std::count(kos.begin(), kos.end(), ';') + 1) * ((knob::i(KN::KO_STEPS, 64)) + 4);
    for (auto& s : seqs) { m.init_seq(s, T + N + 16 + kocap); if (dr) dr->init_seq(s); }
    std::vector<float> logits((size_t)nseq * m.V);
    const double t1 = CFAbsoluteTimeGetCurrent();
    std::vector<float> tl, al(all ? (size_t)T * m.V : 0);
    for (int p = 0; p < T;) {
      const int e = p >= T - tail ? p + 1 : std::min(T - tail, p + C);
      std::vector<Dsv41::Item> items;
      const bool pend = e >= T - tail;  // DS_CONE: only the prompt's last chunk (or a tail row) runs the decoder half
      for (auto& s : seqs) items.push_back({&s, std::vector<int>(toks.begin() + p, toks.begin() + e), false, pend});
      if (all) m.all_out = al.data() + (size_t)p * m.V;
      if (m.fits(items)) m.step(items, logits.data());
      else {  // --nseq: B stale prompt-end chunks grow to a cone each (2k x 8: 16800 rows > rows + one cone); split the
              // step greedily into steps that fit (a prefill row does not depend on the step's other chunks: cls2)
        for (size_t i = 0; i < items.size();) {
          std::vector<Dsv41::Item> part{items[i]};
          size_t j = i + 1;
          while (j < items.size()) { part.push_back(items[j]); if (!m.fits(part)) { part.pop_back(); break; } j++; }
          m.step(part, logits.data() + i * m.V);
          i = j;
        }
      }
      m.all_out = nullptr;
      if (dr && (pend || m.cone_mid < 0)) { const int n = m.rows_out[0], k = std::min(n, 128); dr->ingest(seqs[0], n - k, e - k, k); }
      if (p >= T - tail) tl.insert(tl.end(), logits.begin(), logits.begin() + m.V);
      p = e;
    }
    if (tail > 0) std::ofstream(std::string(argv[4]) + ".tail.bin", std::ios::binary).write((char*)tl.data(), tl.size() * 4);
    const double tp = CFAbsoluteTimeGetCurrent() - t1;
    if (all) std::ofstream(std::string(argv[4]) + ".all.bin", std::ios::binary).write((char*)al.data(), al.size() * 4);
    std::ofstream(std::string(argv[4]) + ".logits.bin", std::ios::binary).write((char*)logits.data(), (size_t)m.V * 4);
    auto argmax = [&](const float* r) { int b = 0; for (int v = 1; v < m.V; v++) if (r[v] > r[b]) b = v; return b; };
    printf("prefill %d tokens in chunks of %d: %.2f s (%.0f tok/s); last position top-1 %d\n", T, C, tp, T * nseq / tp,
           argmax(logits.data()));
    if (pair) printf("pair: prompt logits identical across the two sequences: %s\n",
                     memcmp(logits.data(), logits.data() + m.V, (size_t)m.V * 4) ? "NO" : "yes");
    std::vector<std::vector<int>> out(nseq);
    if (Enc::prof && N > 0 && dbench == 0) {  // PROF_KERNELS: the decode tables below count the decode loop only
      double tot = 0;
      for (auto& [k, ms] : *Enc::prof) tot += ms;
      printf("prefill kernels (PROF_KERNELS, serialised): %.0f ms GPU, left out of the decode tables\n", tot);
      Enc::prof->clear();
    }
    const double t2 = CFAbsoluteTimeGetCurrent();
    if (dr) {  // DSpark: draft, verify [anchor, d1 .. dk], keep the matching prefix + the target's bonus token
      DsSeq& s = seqs[0];
      int anchor = argmax(logits.data()), P = T, rounds = 0, acc = 0;
      if (dbench > 0) {  // --draft-bench N: the drafter alone, N passes at the prompt's end (draft() writes scratch only)
        int d[8];
        for (int i = 0; i < 3; i++) dr->draft(s, anchor, P, d);
        if (Enc::prof) Enc::prof->clear();
        const uint64_t d0 = Enc::dispatches;
        const double tb0 = CFAbsoluteTimeGetCurrent();
        for (int i = 0; i < dbench; i++) dr->draft(s, anchor, P, d);
        const double tbw = (CFAbsoluteTimeGetCurrent() - tb0) / dbench;
        printf("draft-bench: %d passes, %.3f ms a pass (wall%s), %.1f dispatches a pass; drafts:", dbench, tbw * 1e3,
               Enc::prof ? ", PROF_KERNELS: one command buffer a dispatch" : "", (double)(Enc::dispatches - d0) / dbench);
        for (int j = 0; j < dr->W; j++) printf(" %d", d[j]);
        printf("\n");
        if (Enc::prof) {
          std::vector<std::pair<double, std::string>> v;
          double tot = 0;
          for (auto& [k, ms] : *Enc::prof) { v.push_back({ms / dbench, k}); tot += ms / dbench; }
          std::sort(v.rbegin(), v.rend());
          printf("draft-bench kernels: %.3f ms GPU a pass\n", tot);
          for (auto& [ms, k] : v) printf("  %8.4f ms  %5.1f%%  %s\n", ms, 100 * ms / tot, k.c_str());
        }
        return 0;
      }
      std::vector<int> hist_a(dr->W + 1, 0), hist_k(dr->W + 1, 0);
      // PROF_KERNELS stage split: 0 the host's draft pass (draft(); none on chained rounds), 1 the verify step (with
      // DS_EARLY its command buffers also hold the chained ingest + next pass), 2 verify_keep + ingest (unchained rounds)
      std::map<std::string, double> pst[3];
      auto pmark = [&](int st) { if (!Enc::prof) return; for (auto& [kk, ms] : *Enc::prof) pst[st][kk] += ms; Enc::prof->clear(); };
      const int automode = knob::i(KN::DS_DSPARK_AUTO);
      const bool autok = automode != 0;
      DsDepth dd(automode, knob::i(KN::DS_DSPARK_AUTO_KMAX));
      out[0].push_back(anchor);
      double tdr = 0, tver = 0;
      const double busy0 = m.gpu_busy;
      const double pso_ms0 = g.pso_ms;
      const int pso_n0 = (int)g.pso_created;
      // DS_EARLY (default 1): drafts behind the verify (Dsv41::after_picks, DsDraft::encode_chain)
      const bool early = knob::i(KN::DS_EARLY) > 0;
      bool have = false;  // nd: this round's drafts, made by the previous round's chain
      int nd[8], chained = 0, early_bad = 0;
      while ((int)out[0].size() < N) {
        int d[8], pk[8];
        const double ta = CFAbsoluteTimeGetCurrent();
        const int k = autok ? dd.choose(std::min(dk, dr->W)) : std::min(dk, dr->W);
        if (k > 0) {
          if (have) { memcpy(d, nd, sizeof nd); chained++; } else dr->draft(s, anchor, P, d);
          pmark(0);
          dd.note(out[0].size(), d, dr->W);
        }
        const double tb = CFAbsoluteTimeGetCurrent();
        std::vector<Dsv41::Item> items{{&s, {anchor}, true}};
        for (int j = 0; j < k; j++) items[0].toks.push_back(d[j]);
        const bool chain = early && k > 0;
        if (chain) { dr->reserve(); m.after_picks = [&](Enc& e) { dr->encode_chain(e, s, P, k); }; }
        m.step(items, nullptr, pk);
        m.after_picks = nullptr;
        pmark(1);
        int a = 0;
        while (a < k && d[a] == pk[a]) a++;
        have = chain;
        if (chain) {
          const int* er = dr->early_res.ptr<int>();
          if (er[0] != a || er[1] != pk[a]) { early_bad++; have = false; }
          memcpy(nd, dr->drafts.ptr<int>(), (size_t)dr->W * 4);
        }
        m.verify_keep(s, P, a + 1);
        if (!chain) dr->ingest(s, 0, P, a + 1);
        pmark(2);
        tver += CFAbsoluteTimeGetCurrent() - tb; tdr += tb - ta;
        dd.update(k, a, CFAbsoluteTimeGetCurrent() - ta); hist_k[k]++;
        for (int j = 0; j < a; j++) out[0].push_back(d[j]);
        out[0].push_back(pk[a]);
        dd.resolve(out[0]);
        anchor = pk[a]; P += a + 1; rounds++; acc += a; hist_a[a]++;
      }
      out[0].resize(N);
      const double td = CFAbsoluteTimeGetCurrent() - t2;
      printf("draft K=%d: %d tokens in %d rounds (%.2f tokens a round, %d drafts accepted), %.2f s (%.1f tok/s); drafter %.1f ms, "
             "verify+keep+ingest %.1f ms a round; accepted histogram:", dk, N, rounds, (double)N / rounds, acc, td, N / td,
             tdr / rounds * 1e3, tver / rounds * 1e3);
      for (int a = 0; a <= dr->W; a++) printf(" %d", hist_a[a]);
      printf("; depth histogram:");
      for (int a = 0; a <= dr->W; a++) printf(" %d", hist_k[a]);
      printf("; pipelines made in the loop: %d (%.1f ms)", (int)g.pso_created - pso_n0, g.pso_ms - pso_ms0);
      if (early) printf("; early: %d rounds took chained drafts, %d chains disagreed with the host", chained, early_bad);
      printf("; GPU busy %.2f ms a round of %.2f", (m.gpu_busy - busy0) / rounds * 1e3, td / rounds * 1e3);
      printf("\n");
      if (Enc::prof) {  // PROF_KERNELS: every dispatch ran on its own; GPU ms a round per kernel (expert GB/s from these)
        static const char* const stn[3] = {"draft pass (host)", "verify step", "keep + ingest"};
        for (int st = 0; st < 3; st++) {
          std::vector<std::pair<double, std::string>> w;
          double t = 0;
          for (auto& [kk, ms] : pst[st]) { w.push_back({ms / rounds, kk}); t += ms / rounds; (*Enc::prof)[kk] += ms; }
          std::sort(w.rbegin(), w.rend());
          printf("stage %d %s (PROF_KERNELS, ms a round, serialised): %.3f\n", st, stn[st], t);
          for (auto& [ms, kk] : w) if (ms >= 0.02) printf("  s%d %8.3f ms  %s\n", st, ms, kk.c_str());
        }
        std::vector<std::pair<double, std::string>> v;
        double tot = 0;
        for (auto& [kk, ms] : *Enc::prof) { v.push_back({ms / rounds, kk}); tot += ms / rounds; }
        std::sort(v.rbegin(), v.rend());
        printf("draft kernels (PROF_KERNELS, ms a round, serialised): %.3f\n", tot);
        for (auto& [ms, kk] : v) if (ms >= 0.05) printf("  %8.3f ms  %5.1f%%  %s\n", ms, 100 * ms / tot, kk.c_str());
      }
      if (dd.mode >= 2) {
        printf("depth table (mode %d): resolved %.1f;", dd.mode, dd.ctot);
        for (int k = 0; k <= dr->W; k++)
          if (dd.tc[k] > 0) printf(" k%d: n %d, T %.2f ms, E %.3f, E/T %.1f;", k, dd.tc[k], dd.tmed(k) * 1e3, dd.expect(k), dd.expect(k) / dd.tmed(k));
        printf("\n");
      }
      N = 0;  // the plain loop below runs no steps
    }
    for (int k = 0; k < N; k++) {
      std::vector<Dsv41::Item> items;
      for (int s = 0; s < nseq; s++) {
        const int nt = argmax(logits.data() + (size_t)s * m.V);
        out[s].push_back(nt);
        items.push_back({&seqs[s], {nt}});
      }
      m.step(items, logits.data());
    }
    const double td = CFAbsoluteTimeGetCurrent() - t2;
    printf("decode %d steps x %d sequences: %.2f s (%.1f tok/s per sequence, %.1f tok/s total)\n", N, nseq, td, N / td, N * nseq / td);
    if (!kos.empty() && nseq == 1 && N > 0) {  // knock-outs: each set times KO_STEPS one-row steps fed the plain tokens
      const int ks = knob::i(KN::KO_STEPS, 64);
      std::vector<float> lg(m.V);
      size_t at = 0;
      for (size_t a = 0, b; a <= kos.size(); a = b + 1) {
        b = kos.find(';', a); if (b == std::string::npos) b = kos.size();
        const std::string set = kos.substr(a, b - a);
        ds_ko = set == "-" || set.empty() ? "" : "," + set + ",";
        for (int w = 0; w < 4; w++) { std::vector<Dsv41::Item> it{{&seqs[0], {out[0][at++ % out[0].size()]}}}; m.step(it, lg.data()); }
        const double k0 = CFAbsoluteTimeGetCurrent();
        for (int k = 0; k < ks; k++) { std::vector<Dsv41::Item> it{{&seqs[0], {out[0][at++ % out[0].size()]}}}; m.step(it, lg.data()); }
        const double kt = CFAbsoluteTimeGetCurrent() - k0;
        printf("ko %-40s %d steps: %.3f ms a step (pos %d)\n", set.c_str(), ks, kt / ks * 1e3, seqs[0].pos);
        fflush(stdout);
      }
      ds_ko.clear();
    }
    for (int s = 0; s < nseq; s++) {
      printf("seq %d:", s);
      for (int v : out[s]) printf(" %d", v);
      printf("\n");
    }
    if (pair) printf("pair: generated tokens identical: %s\n", out[0] == out[1] ? "yes" : "NO");
    if (knob::on(KN::DS_TOPK_CHECK)) printf("topk check: %zu rows compared, %zu differ\n", m.chk_rows, m.chk_bad);
    ds_rowst_report();  // DS_ROWS_TCHK=1: tile calls against the reference row kernels, per shape
    if (Enc::prof) {  // PROF_KERNELS=1: GPU ms per kernel over the whole run, largest first
      std::vector<std::pair<double, std::string>> v;
      double tot = 0;
      for (auto& [k, ms] : *Enc::prof) { v.push_back({ms, k}); tot += ms; }
      std::sort(v.rbegin(), v.rend());
      printf("kernels: %.0f ms GPU total\n", tot);
      for (size_t i = 0; i < v.size() && i < 25; i++) printf("  %9.1f ms  %5.1f%%  %s\n", v[i].first, 100 * v[i].first / tot, v[i].second.c_str());
    }
  }
  return 0;
}

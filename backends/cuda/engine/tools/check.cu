// check <snapdir> <toks.txt> <outprefix> [prefill|decode|chunkN]  -> <outprefix>_<i>.f32 logits [T, VOCAB]
// bench <snapdir> <B list> <ctx> [steps]                           -> decode step timing at B sequences x ctx
#include <chrono>
#include <fstream>
#include <random>
#include <sstream>

#include <cuda_profiler_api.h>

#include "../src/model.h"
#include "../src/drafter.h"
#ifdef FN
#include "../src/copydraft.h"
#endif

static std::vector<std::vector<int>> read_toks(const char* path) {
  std::vector<std::vector<int>> out;
  std::ifstream f(path);
  std::string line;
  while (std::getline(f, line)) {
    std::istringstream ss(line);
    std::vector<int> v;
    int t;
    while (ss >> t) v.push_back(t);
    if (!v.empty()) out.push_back(v);
  }
  return out;
}

static void assign_pages(Model& m, int slot, int ntok) {
  int per = m.n_pages / m.max_slots;
  if (cdiv(ntok, PAGE) > per) DIE("slot needs %d pages > %d", cdiv(ntok, PAGE), per);
  for (int i = 0; i < cdiv(ntok, PAGE); i++) m.h_block_table[(size_t)slot * m.max_pages + i] = slot * per + i;
}

static int cmd_check(int argc, char** argv) {
  auto seqs = read_toks(argv[3]);
  std::string mode = argc > 5 ? argv[5] : "prefill";
  int maxT = 0;
  for (auto& s : seqs) maxT = std::max(maxT, (int)s.size());
  Model m;
  int chunkmax = mode == "prefill" ? maxT : mode == "decode" ? 1 : atoi(mode.c_str() + 5);
  // CHECK_CHUNKS=c1,c2,... (lane pf082s, 22 Dec): explicit prefill step sizes (the last repeats) instead of the mode's
  // chunk, for the PREFILL_TAIL KL leg (steps of PREFILL_BUSY + up to 128 rows)
  std::vector<int> csz;
  if (const char* e = getenv("CHECK_CHUNKS"))
    for (const char* q = e; *q;) { csz.push_back(atoi(q)); while (*q && *q != ',') q++; if (*q) q++; }
  for (int c : csz) chunkmax = std::max(chunkmax, c);
  m.load(argv[2], std::max(std::min(chunkmax, maxT), 64), std::max(std::min(env_int("KEEP", maxT), maxT), 64), 4,
         (size_t)4 << 30);
#ifdef FN
  if (m.ep_rank > 0) return m.follow(), 0;
#endif
  std::vector<float> f;
  for (size_t i = 0; i < seqs.size(); i++) {
    auto& s = seqs[i];
    int T = (int)s.size();
    m.reset_slot(0);
    assign_pages(m, 0, T);
    int keep = std::min(T, env_int("KEEP", T)), first = T - keep;  // logits for positions >= first
    std::vector<bf16> lg((size_t)keep * VOCAB);
    StepHost hs;
    int chunk = mode == "prefill" ? T : mode == "decode" ? 1 : atoi(mode.c_str() + 5);
    int got = 0;
    for (int p = 0, n = 0, si = 0; p < T; p += n, si++) {
      n = std::min(csz.empty() ? chunk : csz[std::min(si, (int)csz.size() - 1)], T - p);
      hs.clear();
      hs.add(0, p, s.data() + p, n, 0);
      for (int r = std::max(p, first); r < p + n; r++) hs.logit_rows.push_back(r - p);
      int nl = m.forward(hs);
      CK(cudaMemcpyAsync(lg.data() + (size_t)got * VOCAB, m.logits, (size_t)nl * VOCAB * 2, cudaMemcpyDeviceToHost, m.st));
      got += nl;
    }
    CK(cudaStreamSynchronize(m.st));
    f.resize(lg.size());
    for (size_t j = 0; j < lg.size(); j++) f[j] = __bfloat162float(lg[j]);
    std::string out = std::string(argv[4]) + "_" + std::to_string(i) + ".f32";
    FILE* fo = fopen(out.c_str(), "wb");
    fwrite(f.data(), 4, f.size(), fo);
    fclose(fo);
    int best = 0;
    for (int v = 1; v < VOCAB; v++)
      if (f[(size_t)(keep - 1) * VOCAB + v] > f[(size_t)(keep - 1) * VOCAB + best]) best = v;
    fprintf(stderr, "seq %zu: T=%d mode=%s top1(last)=%d\n", i, T, mode.c_str(), best);
  }
  return 0;
}

// Decode-step timing: B sequences, each prefilled to ctx with random tokens (chunked), then timed decode steps.
static int cmd_bench(int argc, char** argv) {
  std::vector<int> Bs;
  {
    std::stringstream ss(argv[3]);
    std::string t;
    while (std::getline(ss, t, ',')) Bs.push_back(atoi(t.c_str()));
  }
  int ctx = atoi(argv[4]), steps = argc > 5 ? atoi(argv[5]) : 10;
  int maxB = *std::max_element(Bs.begin(), Bs.end());
  int chunk = env_int("CHUNK", 2048);
  Model m;
  size_t kvb = (size_t)env_int("KV_GB", 40) << 30;
  const int bt0 = std::max(1, env_int("BENCH_T", 1));
  m.load(argv[2], std::max(chunk, maxB * bt0), maxB * bt0, maxB, kvb);
#ifdef FN
  if (m.ep_rank > 0) return m.follow(), 0;
#endif
  std::mt19937 rng(7);
  std::vector<int> toks(ctx + steps + 8);
  StepHost hs;
  for (int b = 0; b < maxB; b++) {
    m.reset_slot(b);
    assign_pages(m, b, ctx + steps + 8 + MAXP);
  }
  // BENCH_NOPF=1: skip the prefill (KV/state contents are whatever the allocation held; timing only).
  // BENCH_T=<n>: n rows per sequence per step as a verify block (seq_spec=1, logits for every row), like DFlash2.
  const int nopf = env_int("BENCH_NOPF", 0), bt = std::max(1, env_int("BENCH_T", 1));
  auto t0 = std::chrono::steady_clock::now();
  // BENCH_TOKS=<file> (lane pf082s, 22 Dec; IDEAS #104: prefill profiles on real text): every sequence's prompt is the
  // file's longest line (must hold ctx + steps + 8 tokens), not random ids. QSA's key selection depends on the text.
  std::vector<int> real;
  if (const char* bt_file = getenv("BENCH_TOKS"); bt_file && *bt_file) {
    for (auto& s : read_toks(bt_file))
      if (s.size() > real.size()) real = s;
    if ((int)real.size() < (int)toks.size()) DIE("BENCH_TOKS: longest line has %zu tokens < %zu", real.size(), toks.size());
  }
  for (int b = 0; b < maxB && !nopf; b++) {
    if (!real.empty()) std::copy(real.begin(), real.begin() + toks.size(), toks.begin());
    else for (auto& t : toks) t = rng() % 150000;
    for (int p = 0; p < ctx; p += chunk) {
      hs.clear();
      hs.add(b, p, toks.data() + p, std::min(chunk, ctx - p), 1);
      m.forward(hs);
    }
  }
  CK(cudaStreamSynchronize(m.st));
  double pf = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  fprintf(stderr, "prefill %d x %d tokens: %.2f s (%.0f tok/s)\n", maxB, ctx, pf, (double)maxB * ctx / pf);
  cudaProfilerStart();
  for (int B : Bs) {
    std::vector<int> pos(B, ctx);
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    float total = 0;
    for (int s = 0; s < steps + 2; s++) {
      hs.clear();
      for (int b = 0; b < B; b++) {
        int t[MAXP];
        for (int j = 0; j < bt; j++) t[j] = rng() % 150000;
        if (bt == 1) hs.add(b, pos[b]++, t, 1, 1);
        else hs.add(b, pos[b], t, bt, 2, 1), pos[b] += 1;  // verify block; context advances ~1 per step
      }
      cudaEventRecord(e0, m.st);
      m.forward(hs);
      cudaEventRecord(e1, m.st);
      cudaEventSynchronize(e1);
      float ms;
      cudaEventElapsedTime(&ms, e0, e1);
      if (s >= 2) total += ms;
    }
    for (int b = 0; b < B; b++) m.reset_slot(b);  // positions advanced; keep ctx roughly fixed
    float ms = total / steps;
    printf("B=%3d T=%d ctx=%6d  step %.2f ms  %.1f tok/s aggregate  %.1f tok/s per stream\n", B, bt, ctx, ms, B * 1000.f / ms,
           1000.f / ms);
  }
  cudaProfilerStop();
  return 0;
}


// spec <snap> <draftdir> <B> <prompts.txt> <gen> : speculative decoding (DFlash2) on real prompts; with B=1 also
// checks the output equals plain greedy decoding.
static int cmd_spec(int argc, char** argv) {
  int B = atoi(argv[4]), gen = atoi(argv[6]);
  auto all_prompts = read_toks(argv[5]);
  // SPEC_EACH=1 (B=1): run every prompt of the file in turn on one loaded model and print a pooled summary line
  const bool each = env_int("SPEC_EACH", 0) && B == 1;
  auto prompts = all_prompts;
  #ifdef FN
  int chunk = env_int("CHUNK", 2048), blk = env_int("DRAFT_BLOCK", 7);
#else
  int chunk = env_int("CHUNK", 2048), blk = env_int("DRAFT_BLOCK", 8);
#endif
  Model m;
  m.load(argv[2], std::max(chunk, B * blk), std::max(B * blk, 64), std::max(B, 2), (size_t)env_int("KV_GB", 24) << 30);
  m.enable_capture({5, 19, 33, 47, 61});
#ifdef FN
  if (m.ep_rank > 0) return m.follow(), 0;
#endif
  Drafter dr;
  dr.load(argv[3], m, B, std::max(chunk, B * blk));
  long ea_tok = 0, ea_cyc = 0, ea_rows = 0;
  double ea_el = 0, ea_dr = 0, ea_vf = 0;
  for (size_t pi = 0; pi < (each ? all_prompts.size() : 1); pi++) {
  if (each) prompts = {all_prompts[pi]};
  StepHost hs;
  std::vector<int> pos(B), bonus(B), npend(B, 0), ngen(B, 0);
  std::vector<std::vector<int>> out(B);
  std::vector<int> argm(std::max(B * blk, 64));
  // prefill
  auto t0 = std::chrono::steady_clock::now();
  for (int b = 0; b < B; b++) {
    auto& pr = prompts[b % prompts.size()];
    int P = (int)pr.size();
    m.reset_slot(b);
    assign_pages(m, b, P + gen + 64);
    for (int p = 0; p < P; p += chunk) {
      int n = std::min(chunk, P - p);
      hs.clear();
      hs.add(b, p, pr.data() + p, n, p + n == P ? 1 : 0);
      m.forward(hs);
      std::vector<int> rows(n), ps(n), sl(n, b);
      for (int i = 0; i < n; i++) rows[i] = i, ps[i] = p + i;
      dr.append_context(rows.data(), ps.data(), sl.data(), n);
    }
    CK(cudaMemcpyAsync(argm.data(), m.d_argmax, 4, cudaMemcpyDeviceToHost, m.st));
    CK(cudaStreamSynchronize(m.st));
    pos[b] = P;
    bonus[b] = argm[0];
    out[b].push_back(bonus[b]);
  }
  double tpf = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  fprintf(stderr, "prefilled %d prompts in %.2f s\n", B, tpf);
  // spec cycles
  int steps = blk - 1, cycles = 0;
  long emitted = 0, accepted = 0, vrows = 0;
  double t_draft = 0, t_verify = 0, t_app = 0;
  std::vector<int> drafts(B * steps), sl(B), hist(std::max(blk, MAXP) + 1, 0);
#ifdef FN
  CopyCtl copy(MAXP - 1);  // context-copy drafts (COPY_DRAFT; src/copydraft.h), as in the scheduler
  std::vector<CopyIndex> cix(B);
  std::vector<std::vector<int>> cdr(B);
  std::vector<int> cmatch(B, 0);
  long copy_hist[MAXP + 1] = {};
#endif
  // SPEC_ROWS_TIME=1: verify ms per step by the step's row count (calibrates COPY_COST; meaningful at B=1)
  static const bool rows_time = env_int("SPEC_ROWS_TIME", 0);
  std::vector<double> rt_ms(B * MAXP + 1, 0.0);
  std::vector<long> rt_n(B * MAXP + 1, 0);
  for (int b = 0; b < B; b++) sl[b] = b;
  auto c0 = std::chrono::steady_clock::now();
  cudaProfilerStart();
  while (true) {
    std::vector<int> act;
    for (int b = 0; b < B; b++)
      if (ngen[b] < gen) act.push_back(b);
    if (act.empty()) break;
    // End-of-turn snapshot check (B=1): restore the committed state into slot 1, prefill the pending rows there and compare
    // the bonus row's logits with the next verify's. Control: the same with one pending token skipped (state off by one).
    static const int es_every = env_int("ENDSNAP_CHECK", 0);
    bool es_now = es_every && B == 1 && npend[0] && cycles % es_every == 0;
    std::vector<bf16> es_lg[2];
    if (es_now) {
      int P = (int)prompts[0].size(), c = pos[0] - npend[0], per = m.n_pages / m.max_slots;
      assign_pages(m, 1, P + gen + 64);
      for (int v = 0; v < 2; v++) {
        m.copy_slot(0, 1);
        for (int i = 0; i <= pos[0] / PAGE; i++) m.copy_page(i, per + i);
        std::vector<int> rows;
        for (int j = c + v; j <= pos[0]; j++) rows.push_back(out[0][j - P]);
        hs.clear();
        hs.add(1, c + v, rows.data(), (int)rows.size(), 1);
        m.forward(hs);
        es_lg[v].resize(VOCAB);
        CK(cudaMemcpyAsync(es_lg[v].data(), m.logits, VOCAB * 2, cudaMemcpyDeviceToHost, m.st));
        CK(cudaStreamSynchronize(m.st));
      }
    }
    int S = (int)act.size();
    std::vector<int> as(S), ap(S), ab(S);
    for (int i = 0; i < S; i++) as[i] = act[i], ap[i] = pos[act[i]], ab[i] = bonus[act[i]];
    auto d0 = std::chrono::steady_clock::now();
#ifdef FN
    for (int b = 0; b < B; b++) cdr[b].clear();
    dr.stop_d1.clear();
    if (copy.active(S)) {
      int out_rows = 0;
      for (int i = 0; i < S; i++) {
        int b = act[i], P = (int)prompts[b % prompts.size()].size();
        auto& t = cix[b].toks;
        while ((int)t.size() <= pos[b]) {
          int j = (int)t.size();
          t.push_back(j < P ? prompts[b % prompts.size()][j] : out[b][j - P]);
        }
        copy.plan(cix[b], pos[b], MAXP - 1, cdr[b], cmatch[b]);
        out_rows += cdr[b].empty() ? blk : (int)cdr[b].size() + 1;
      }
      while (out_rows > m.max_logits) {
        int lg = -1;
        for (int b : act)
          if (!cdr[b].empty() && (lg < 0 || cdr[b].size() > cdr[lg].size())) lg = b;
        if (lg < 0) break;
        out_rows -= (int)cdr[lg].size() + 1 - blk;
        cdr[lg].clear();
      }
      dr.stop_d1.resize(S);
      for (int i = 0; i < S; i++) {
        int b = act[i];
        dr.stop_d1[i] = copy.stop_token(cdr[b]);
        if (!cdr[b].empty()) m.ple_prefetch(b, bonus[b], cdr[b].data(), (int)cdr[b].size());
      }
    }
#endif
    dr.draft(as.data(), ap.data(), ab.data(), S, drafts.data());
    auto d1 = std::chrono::steady_clock::now();
    auto ndm = [&](int i) { return dr.nd.empty() ? steps : dr.nd[i]; };
#ifdef FN
    for (int i = 0; i < S; i++) copy.confirm(cdr[act[i]], &drafts[i * steps], ndm(i));
    auto dptr = [&](int i) { return cdr[act[i]].empty() ? &drafts[i * steps] : cdr[act[i]].data(); };
    auto ndr = [&](int i) { return cdr[act[i]].empty() ? ndm(i) : (int)cdr[act[i]].size(); };
#else
    auto dptr = [&](int i) { return &drafts[i * steps]; };
    auto ndr = ndm;
#endif
    hs.clear();
    int step_rows = 0;
    for (int i = 0; i < S; i++) {
      int b = act[i];
      int nd = ndr(i);
      const int* dp = dptr(i);
      step_rows += nd + 1;
      std::vector<int> rows(nd + 1);
      rows[0] = bonus[b];
      for (int j = 0; j < nd; j++) rows[j + 1] = dp[j];
      hs.add(b, pos[b], rows.data(), nd + 1, 2, 1, npend[b]);
      vrows += nd + 1;
    }
    int nl = m.forward(hs);
    CK(cudaMemcpyAsync(argm.data(), m.d_argmax, nl * 4, cudaMemcpyDeviceToHost, m.st));
    CK(cudaStreamSynchronize(m.st));
    auto d2 = std::chrono::steady_clock::now();
    if (rows_time && step_rows < (int)rt_ms.size())
      rt_ms[step_rows] += 1000 * std::chrono::duration<double>(d2 - d1).count(), rt_n[step_rows]++;
    if (es_now) {
      auto fv = [](const bf16& x) { uint16_t b; memcpy(&b, &x, 2); uint32_t u = (uint32_t)b << 16; float f; memcpy(&f, &u, 4); return f; };
      std::vector<bf16> ml(VOCAB);
      CK(cudaMemcpyAsync(ml.data(), m.logits, VOCAB * 2, cudaMemcpyDeviceToHost, m.st));
      CK(cudaStreamSynchronize(m.st));
      double r[2];
      int am[2], mm = 0;
      for (int i = 0; i < VOCAB; i++)
        if (fv(ml[i]) > fv(ml[mm])) mm = i;
      for (int v = 0; v < 2; v++) {
        double ab_ = 0, aa = 0, bb = 0;
        am[v] = 0;
        for (int i = 0; i < VOCAB; i++) {
          double x = fv(es_lg[v][i]), y = fv(ml[i]);
          ab_ += x * y, aa += x * x, bb += y * y;
          if (fv(es_lg[v][i]) > fv(es_lg[v][am[v]])) am[v] = i;
        }
        r[v] = ab_ / sqrt(aa * bb);
      }
      printf("endsnap cycle %d rows %d: restored cos %.5f top %d, off-by-one cos %.5f top %d, live top %d\n", cycles, npend[0] + 1,
             r[0], am[0], r[1], am[1], mm);
    }
    std::vector<int> crow, cpos, cslot;
    int li = 0;
    for (int i = 0; i < S; i++) {
      int b = act[i], n = 0, nd = ndr(i), row0 = li;
      const int* dp = dptr(i);
      const int* a = argm.data() + li;
      li += nd + 1;
      while (n < nd && dp[n] == a[n]) n++;
#ifdef FN
      if (!cdr[b].empty()) copy.done_copy(cmatch[b], nd, n + 1), copy_hist[n]++;
      else if (copy.active(S)) copy.done_mtp(n + 1, nd + 1);
#endif
      if (getenv("SPEC_DEBUG") && cycles < atoi(getenv("SPEC_DEBUG"))) {
        fprintf(stderr, "cyc %d pos %d bonus %d %s", cycles, pos[b], bonus[b], dp == &drafts[i * steps] ? "drafts" : "copy");
        for (int j = 0; j < nd; j++) fprintf(stderr, " %d", dp[j]);
        fprintf(stderr, " | verify");
        for (int j = 0; j <= nd; j++) fprintf(stderr, " %d", a[j]);
#ifdef FN
        if (!m.h_dp.empty() && dp == &drafts[i * steps]) {  // SPEC_PROBS=1: MTP probability of each draft
          fprintf(stderr, " | p");
          for (int j = 0; j < nd; j++) fprintf(stderr, " %.3f", m.h_dp[(size_t)j * S + i]);
        }
#endif
        fprintf(stderr, "\n");
      }
      for (int j = 0; j < n; j++) out[b].push_back(dp[j]);
      out[b].push_back(a[n]);
      for (int j = 0; j <= n; j++) crow.push_back(row0 + j), cpos.push_back(pos[b] + j), cslot.push_back(b);
      npend[b] = n + 1;
      pos[b] += n + 1;
      bonus[b] = a[n];
      ngen[b] += n + 1;
      emitted += n + 1;
      accepted += n;
      hist[n]++;
    }
    dr.append_context(crow.data(), cpos.data(), cslot.data(), (int)crow.size());
    CK(cudaStreamSynchronize(m.st));
    t_app += std::chrono::duration<double>(std::chrono::steady_clock::now() - d2).count();
    t_draft += std::chrono::duration<double>(d1 - d0).count();
    t_verify += std::chrono::duration<double>(d2 - d1).count();
    cycles++;
  }
  CK(cudaStreamSynchronize(m.st));
  cudaProfilerStop();
  double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - c0).count();
  long seqcycles = 0;
  int hmax = steps;  // copy chains can accept more than steps drafts
  for (int n = 0; n < (int)hist.size(); n++) seqcycles += hist[n], hmax = hist[n] ? std::max(hmax, n) : hmax;
  printf("B=%d block=%d: %ld tokens in %.2f s = %.1f tok/s aggregate, %.1f per stream; %.2f tokens/cycle/seq; "
         "%d cycles, draft %.1f ms + verify %.1f ms + append %.1f ms per cycle; %.2f verify rows/seq\n",
         B, blk, emitted, el, emitted / el, emitted / el / B, (double)emitted / seqcycles, cycles,
         1000 * t_draft / cycles, 1000 * t_verify / cycles, 1000 * t_app / cycles, (double)vrows / seqcycles);
  if (rows_time) {
    printf("verify ms by step rows:");
    for (size_t r = 0; r < rt_ms.size(); r++)
      if (rt_n[r]) printf(" %zu:%.1f(%ld)", r, rt_ms[r] / rt_n[r], rt_n[r]);
    printf("\n");
  }
  printf("accepted-drafts histogram:");
  for (int n = 0; n <= hmax; n++) printf(" %d:%d", n, hist[n]);
  printf("\n");
#ifdef FN
  if (copy.on) {
    printf("copy drafts: %ld cycles of %ld, %.2f tokens per copy cycle (%.1f drafts), %ld planned, %ld dropped at d1; "
           "accepted histogram:", copy.cycles, seqcycles, copy.cycles ? (double)copy.committed / copy.cycles : 0.0,
           copy.cycles ? (double)copy.drafted / copy.cycles : 0.0, copy.planned, copy.rejected_d1);
    for (int n = 0; n <= MAXP; n++) if (copy_hist[n]) printf(" %d:%ld", n, copy_hist[n]);
    printf("\n");
  }
#endif
#ifdef FN
  if (m.graph_captures) printf("cuda graphs: %ld captured, %ld replays\n", m.graph_captures, m.graph_replays);
#endif
  if (getenv("SPEC_DUMP")) {  // with SPEC_EACH: one file per prompt, <SPEC_DUMP>.<i>
    FILE* f = fopen(each ? (std::string(getenv("SPEC_DUMP")) + "." + std::to_string(pi)).c_str() : getenv("SPEC_DUMP"), "w");
    for (int b = 0; b < B; b++) {
      for (int t : out[b]) fprintf(f, "%d ", t);
      fprintf(f, "\n");
    }
    fclose(f);
  }
  if (B == 1 && env_int("SPEC_CHECK", 1)) {  // lossless check against plain greedy decode
    auto& pr = prompts[0];
    int P = (int)pr.size();
    m.reset_slot(1);
    assign_pages(m, 1, P + gen + 64);
    for (int p = 0; p < P; p += chunk) {
      int n = std::min(chunk, P - p);
      hs.clear();
      hs.add(1, p, pr.data() + p, n, p + n == P ? 1 : 0);
      m.forward(hs);
    }
    CK(cudaMemcpyAsync(argm.data(), m.d_argmax, 4, cudaMemcpyDeviceToHost, m.st));
    CK(cudaStreamSynchronize(m.st));
    std::vector<int> ref = {argm[0]};
    bool reported = false;
    int p = P;
    // SPEC_TF=1: teacher-force the spec output (feed out[0], not plain's own tokens) and report, at every position,
    // plain's logit gap between its argmax and the spec token: verify bugs give large gaps, numerics small rare ones.
    static const bool tf = env_int("SPEC_TF", 0);
    int tf_miss = 0;
    double tf_max = 0;
    std::vector<int> tf_bins(5, 0);  // gaps (0,0.25] (0.25,0.5] (0.5,1] (1,2] >2
    while ((int)ref.size() < (int)out[0].size()) {
      hs.clear();
      hs.add(1, p++, tf ? &out[0][ref.size() - 1] : &ref.back(), 1, 1);
      m.forward(hs);
      CK(cudaMemcpyAsync(argm.data(), m.d_argmax, 4, cudaMemcpyDeviceToHost, m.st));
      std::vector<bf16> lg(VOCAB);
      CK(cudaMemcpyAsync(lg.data(), m.logits, VOCAB * 2, cudaMemcpyDeviceToHost, m.st));
      CK(cudaStreamSynchronize(m.st));
      ref.push_back(argm[0]);
      int j = (int)ref.size() - 1;
      if (tf && ref[j] != out[0][j]) {
        auto v = [&](int t) { uint16_t b; memcpy(&b, &lg[t], 2); uint32_t u = (uint32_t)b << 16; float f; memcpy(&f, &u, 4); return f; };
        double g = v(ref[j]) - v(out[0][j]);
        tf_miss++;
        tf_max = std::max(tf_max, g);
        tf_bins[g <= 0.25 ? 0 : g <= 0.5 ? 1 : g <= 1 ? 2 : g <= 2 ? 3 : 4]++;
        printf("tf mismatch at %d: plain %d, spec %d, gap %.3f\n", j, ref[j], out[0][j], g);
      }
      if (ref[j] != out[0][j] && !reported) {  // how close was the first divergence? (near-tie vs a verify bug)
        reported = true;
        auto v = [&](int t) { uint16_t b; memcpy(&b, &lg[t], 2); uint32_t u = (uint32_t)b << 16; float f; memcpy(&f, &u, 4); return f; };
        printf("first divergence at token %d: plain %d logit %.3f, spec %d logit %.3f (gap %.3f)\n", j, ref[j], v(ref[j]),
               out[0][j], v(out[0][j]), v(ref[j]) - v(out[0][j]));
      }
    }
    if (tf)
      printf("teacher-forced: %d of %zu spec tokens are not plain's argmax; max gap %.3f; gaps <=0.25 %d, <=0.5 %d, "
             "<=1 %d, <=2 %d, >2 %d\n", tf_miss, ref.size(), tf_max, tf_bins[0], tf_bins[1], tf_bins[2], tf_bins[3],
             tf_bins[4]);
    int same = 0;
    while (same < (int)ref.size() && ref[same] == out[0][same]) same++;
    printf("lossless check: spec output matches plain greedy for the first %d of %zu tokens\n", same, ref.size());
  }
  ea_tok += emitted, ea_cyc += seqcycles, ea_rows += vrows, ea_el += el, ea_dr += t_draft, ea_vf += t_verify;
  }
  if (each)
    printf("EACH %zu prompts: %ld tokens in %.2f s = %.1f tok/s; %.2f tokens/cycle; %ld cycles, draft %.1f ms + verify %.1f ms "
           "per cycle; %.2f verify rows\n", all_prompts.size(), ea_tok, ea_el, ea_tok / ea_el, (double)ea_tok / ea_cyc, ea_cyc,
           1000 * ea_dr / ea_cyc, 1000 * ea_vf / ea_cyc, (double)ea_rows / ea_cyc);
  return 0;
}


#if !defined(FN) && !defined(INK) && !defined(DS)
// calib <snap> <toks.txt> <out.safetensors>   (sparkload, 2026-11-29)
// KV8 scales for a checkpoint that has none (HF block FP8 / bf16, GGUF): prefill each sequence with bf16 KV (KV8=0),
// read the KV pages back and write k_scale / v_scale = bf16(amax / 448) per attention layer, the scale an fp8 e4m3 KV
// entry is divided by. Then KV_SCALES=<out.safetensors> KV8=1 serves with them.
static int cmd_calib(int argc, char** argv) {
  if (argc < 5) DIE("usage: check calib <snap> <toks> <out.safetensors>");
  setenv("KV8", "0", 1);
  setenv("KV8_UNCALIBRATED", "1", 1);  // (the guard only applies with KV8=1)
  auto seqs = read_toks(argv[3]);
  int maxT = 0;
  for (auto& q : seqs) maxT = std::max(maxT, (int)q.size());
  Model m;
  m.load(argv[2], std::min(maxT, 2048), 64, 4, (size_t)8 << 30);
#ifdef Q36
  const int natt = m.n_att;
#else
  const int natt = (int)m.kc.size();
#endif
  std::vector<float> ka(natt, 0.f), va(natt, 0.f);
  const size_t pe = (size_t)ATT_KVH * PAGE * ATT_D;  // bf16 values per page
  std::vector<uint16_t> h;
  long tokens = 0;
  for (auto& q : seqs) {
    const int T = (int)q.size();
    m.reset_slot(0);
    assign_pages(m, 0, T);
    StepHost hs;
    for (int p = 0; p < T; p += 2048) {
      const int n = std::min(2048, T - p);
      hs.clear();
      hs.add(0, p, q.data() + p, n, 0);
      if (p + n == T) hs.logit_rows.push_back(n - 1);
      m.forward(hs);
    }
    CK(cudaStreamSynchronize(m.st));
    const int np = cdiv(T, PAGE), per = m.n_pages / m.max_slots;
    (void)per;
    for (int a = 0; a < natt; a++)
      for (int kv = 0; kv < 2; kv++) {
        const uint16_t* src = (const uint16_t*)(kv ? m.vc[a] : m.kc[a]);
        float& mx = kv ? va[a] : ka[a];
        for (int pg = 0; pg < np; pg++) {
          const int page = m.h_block_table[pg];  // slot 0
          h.resize(pe);
          CK(cudaMemcpy(h.data(), src + (size_t)page * pe, pe * 2, cudaMemcpyDeviceToHost));
          const int valid = std::min(PAGE, T - pg * PAGE);  // [KVH][PAGE][D]: tokens past T are stale
          for (int kh = 0; kh < ATT_KVH; kh++)
            for (int t = 0; t < valid; t++)
              for (int d = 0; d < ATT_D; d++) {
                uint32_t u = (uint32_t)h[((size_t)kh * PAGE + t) * ATT_D + d] << 16;
                float f;
                memcpy(&f, &u, 4);
                mx = std::max(mx, std::fabs(f));
              }
        }
      }
    tokens += T;
  }
  // safetensors: model.language_model.layers.<4a+3>.self_attn.{k,v}_scale, BF16 [1]
  std::string hdr = "{";
  std::vector<uint16_t> vals;
  for (int a = 0; a < natt; a++)
    for (int kv = 0; kv < 2; kv++) {
      const float sc = std::max((kv ? va[a] : ka[a]) / 448.f, 1e-8f);
      uint32_t u;
      memcpy(&u, &sc, 4);
      u += 0x7fff + ((u >> 16) & 1);
      const size_t off = vals.size() * 2;
      vals.push_back((uint16_t)(u >> 16));
      char b[256];
      snprintf(b, sizeof b, "\"model.language_model.layers.%d.self_attn.%s_scale\":{\"dtype\":\"BF16\",\"shape\":[1],\"data_offsets\":[%zu,%zu]},",
               4 * a + 3, kv ? "v" : "k", off, off + 2);
      hdr += b;
      if (kv)
        fprintf(stderr, "layer %2d: k amax %8.3f scale %.5f   v amax %8.3f scale %.5f\n", 4 * a + 3, ka[a], ka[a] / 448.f,
                va[a], va[a] / 448.f);
    }
  hdr += "\"__metadata__\":{\"calibrated_by\":\"inferd-spark check calib\",\"tokens\":\"" + std::to_string(tokens) + "\"}}";
  while (hdr.size() % 8) hdr += ' ';
  FILE* f = fopen(argv[4], "wb");
  if (!f) DIE("open %s", argv[4]);
  uint64_t hl = hdr.size();
  fwrite(&hl, 8, 1, f);
  fwrite(hdr.data(), 1, hdr.size(), f);
  fwrite(vals.data(), 2, vals.size(), f);
  fclose(f);
  fprintf(stderr, "wrote %d k/v scale pairs over %ld tokens to %s\n", natt, tokens, argv[4]);
  return 0;
}
#endif

int main(int argc, char** argv) {
  if (argc < 3) {
    fprintf(stderr, "usage: check check <snap> <toks> <out> [prefill|decode|chunkN] | bench <snap> <B,..> <ctx> [steps]\n");
    return 1;
  }
  std::string c = argv[1];
  if (c == "check") return cmd_check(argc, argv);
  if (c == "bench") return cmd_bench(argc, argv);
  if (c == "spec") return cmd_spec(argc, argv);
#if !defined(FN) && !defined(INK) && !defined(DS)
  if (c == "calib") return cmd_calib(argc, argv);
#endif
  return 1;
}

// DeepSeek V4.1 DSpark drafter checks (the development notes, DSpark, gate 2). Needs DS_MTP=1 (on every rank).
// usage: ds_mtp_check <exl3 dir> <release dir> <ds_meta.bin> <toks file> <out prefix> spec <n> [k1,k2,..]
//   multi <n> <S,S,..> [k]: the isolating test for multi-stream text differences (gate 3, 30 Nov). S distinct prompts
//         (MULTI_T tokens each, default 2048: slices of the file's line), each prefilled on its own (no prefill ever
//         shares a step with decode rows, so arrival timing plays no part) into three slots; then n greedy tokens each
//         (a) alone: one sequence one row a step; (b) together: all S one row each a step; (c) drafted together: all S
//         in rounds of verify blocks [bonus, d1 .. dk] (fixed k, default W). Prints per sequence whether b == a and
//         c == b (the first differing token otherwise). Needs MAX_SLOTS-free sizing: 3 x max(S) slots.
//   spec: the file's first line is the prompt (T tokens). Slot 1 prefills it and decodes n greedy tokens one row a step
//         (plain). For each depth k (default DS_MTP_K or the block's W), slot 0 prefills it again and decodes with
//         drafts: a round = one draft pass at the bonus token + one verify step [bonus, d1 .. dk] (seq_spec), the
//         accepted prefix + the target's next token delivered, the block folded by the next step (seq_npend).
//         The drafted tokens must equal the plain ones byte for byte. Prints acceptance (histogram of accepted drafts
//         0..k), tokens a round, ms a round (draft / verify), tok/s vs plain; writes <prefix>_spec.txt.
// env: CHUNK (2048), MAX_CTX (T + n + 64), DS_MTP_DUMP=<file> (drafted slot's passes for tools/ds_mtp_ref.py),
//      DS_WORLD / DS_RANK / DS_ADDR as ds_check (rank 1 runs follow())
#include <chrono>
#include <cstring>
#include <fstream>
#include <sstream>

#include "../src/ds_model.h"
#include "../src/ds_mtp.h"

static double now_s() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

int main(int argc, char** argv) {
  setvbuf(stdout, nullptr, _IOLBF, 0);
  if (argc < 8) DIE("usage: ds_mtp_check <exl3> <release> <meta> <toks> <out prefix> spec <n> [k1,k2,..]");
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
  if (mode != "spec" && mode != "multi") DIE("unknown mode %s", mode.c_str());
  const int ndec = atoi(argv[7]);
  const int chunk = env_int("CHUNK", 2048);
  const bool multi = mode == "multi";
  const int PL = env_int("MULTI_T", 2048);
  std::vector<int> Ss;
  if (multi) {
    std::stringstream ss(argc > 8 ? argv[8] : "2,4,8");
    std::string t;
    while (std::getline(ss, t, ',')) Ss.push_back(atoi(t.c_str()));
  }
  const int Smax = multi ? *std::max_element(Ss.begin(), Ss.end()) : 1;
  if (multi && Smax * PL > T) DIE("multi: %d prompts of %d tokens need %d tokens in the file (%d)", Smax, PL, Smax * PL, T);
  const int max_ctx = env_int("MAX_CTX", (multi ? PL : T) + ndec + 64);
  setenv("DS_MTP", "1", 1);
  DsModel m;
  m.load(argv[1], argv[2], argv[3], env_int("MAX_ROWS", chunk), multi ? 64 : 16, multi ? 3 * Smax : 2, max_ctx, 0, 0);
  if (m.rank > 0) {
    m.follow();
    return 0;
  }
  if (!m.mtp) DIE("no drafter");
  const int W = m.mtp->W;
  std::vector<int> ks;
  {
    std::string a = argc > 8 ? argv[8] : std::to_string(env_int("DS_MTP_K", W));
    std::stringstream ss(a);
    std::string t;
    while (std::getline(ss, t, ',')) ks.push_back(atoi(t.c_str()));
  }
  StepHost h;
  if (multi) {
    const int k = argc > 9 ? atoi(argv[9]) : W;
    if (k < 1 || k > W || Smax * (k + 1) > 64) DIE("multi: k %d with %d sequences", k, Smax);
    auto pre = [&](int slot, const int* p) {
      m.reset_slot(slot);
      for (int c0 = 0; c0 < PL; c0 += chunk) {
        const int n = std::min(chunk, PL - c0);
        h.clear();
        h.add(slot, c0, p + c0, n, c0 + n == PL ? 1 : 0, 0, 0, m.cone_mid < 0 || PL - (c0 + n) < m.cone_rows);
        m.forward(h);
      }
      return m.h_argmax[0];
    };
    bool all_ok = true;
    FILE* rep = fopen((out + "_multi.txt").c_str(), "w");
    for (int S : Ss) {
      std::vector<std::vector<int>> A(S), B(S), C(S);
      std::vector<int> first(S);
      for (int i = 0; i < S; i++) {
        const int* p = toks.data() + (size_t)i * PL;
        first[i] = pre(i, p);
        if (pre(S + i, p) != first[i] || pre(2 * S + i, p) != first[i]) DIE("multi: prefill of prompt %d not repeatable", i);
      }
      for (int i = 0; i < S; i++) {  // (a) alone
        int b = first[i];
        A[i].push_back(b);
        for (int j = 1; j < ndec; j++) {
          h.clear();
          h.add(i, PL + j - 1, &b, 1, 1);
          m.forward(h);
          b = m.h_argmax[0];
          A[i].push_back(b);
        }
      }
      {  // (b) together, one row each
        std::vector<int> b(first);
        for (int i = 0; i < S; i++) B[i].push_back(b[i]);
        for (int j = 1; j < ndec; j++) {
          h.clear();
          for (int i = 0; i < S; i++) h.add(S + i, PL + j - 1, &b[i], 1, 1);
          m.forward(h);
          for (int i = 0; i < S; i++) b[i] = m.h_argmax[i], B[i].push_back(b[i]);
        }
      }
      long rounds = 0, acc = 0;
      {  // (c) drafted together
        std::vector<int> b(first), pos(S, PL), np(S, 0), sl(S), d((size_t)S * W), row(k + 1);
        for (int i = 0; i < S; i++) C[i].push_back(b[i]), sl[i] = 2 * S + i;
        auto done = [&]() {
          for (int i = 0; i < S; i++)
            if ((int)C[i].size() < ndec) return false;
          return true;
        };
        while (!done()) {  // only the sequences that still need tokens (a finished one would run past MAX_CTX)
          std::vector<int> act, asl, apos, ab;
          for (int i = 0; i < S; i++)
            if ((int)C[i].size() < ndec) act.push_back(i), asl.push_back(sl[i]), apos.push_back(pos[i]), ab.push_back(b[i]);
          const int na = (int)act.size();
          m.mtp->draft(asl.data(), apos.data(), ab.data(), na, d.data());
          h.clear();
          for (int q = 0; q < na; q++) {
            const int i = act[q];
            row[0] = b[i];
            for (int j = 0; j < k; j++) row[j + 1] = d[(size_t)q * W + j];
            h.add(sl[i], pos[i], row.data(), k + 1, 2, 1, np[i]);
          }
          m.forward(h);
          for (int q = 0; q < na; q++) {
            const int i = act[q];
            const int* a = m.h_argmax.data() + (size_t)q * (k + 1);
            int n = 0;
            while (n < k && d[(size_t)q * W + n] == a[n]) n++;
            for (int j = 0; j < n; j++) C[i].push_back(d[(size_t)q * W + j]);
            C[i].push_back(a[n]);
            b[i] = a[n], pos[i] += n + 1, np[i] = n + 1;
            acc += n;
          }
          rounds += na;
        }
      }
      int ab = 0, bc = 0;
      for (int i = 0; i < S; i++) {
        C[i].resize(ndec);
        auto fd = [&](const std::vector<int>& x, const std::vector<int>& y) {
          for (int j = 0; j < ndec; j++)
            if (x[j] != y[j]) return j;
          return -1;
        };
        const int dab = fd(A[i], B[i]), dbc = fd(B[i], C[i]), dac = fd(A[i], C[i]);
        ab += dab < 0, bc += dbc < 0;
        printf("S=%d k=%d seq %d: together %s alone%s; drafted %s together%s; drafted vs alone %s\n", S, k, i,
               dab < 0 ? "==" : "!=", dab < 0 ? "" : (" (token " + std::to_string(dab) + ")").c_str(),
               dbc < 0 ? "==" : "!=", dbc < 0 ? "" : (" (token " + std::to_string(dbc) + ")").c_str(),
               dac < 0 ? "==" : ("differs at " + std::to_string(dac)).c_str());
        fprintf(rep, "S %d k %d seq %d ab %d bc %d ac %d\n", S, k, i, dab, dbc, dac);
      }
      printf("S=%d k=%d: together == alone %d/%d, drafted == together %d/%d; %.2f drafts accepted a round\n", S, k, ab, S,
             bc, S, (double)acc / std::max(1L, rounds));
      all_ok = all_ok && ab == S && bc == S;
      for (int i = 0; i < 3 * S; i++) m.reset_slot(i);
    }
    fclose(rep);
    m.quit();
    printf("%s\n", all_ok ? "ALL EQUAL" : "SOME DIFFER");
    return all_ok ? 0 : 1;
  }
  auto prefill = [&](int slot) {
    m.reset_slot(slot);
    const double t0 = now_s();
    for (int c0 = 0; c0 < T; c0 += chunk) {
      const int n = std::min(chunk, T - c0);
      h.clear();
      h.add(slot, c0, toks.data() + c0, n, c0 + n == T ? 1 : 0, 0, 0, m.cone_mid < 0 || T - (c0 + n) < m.cone_rows);
      m.forward(h);
    }
    printf("prefill slot %d: %d tokens in %.2f s\n", slot, T, now_s() - t0);
    return m.h_argmax[0];
  };
  // plain greedy decode in slot 1
  std::vector<int> plain;
  int bonus = prefill(1);
  plain.push_back(bonus);
  double t0 = now_s();
  for (int i = 1; i < ndec; i++) {
    h.clear();
    h.add(1, T + i - 1, &bonus, 1, 1);
    m.forward(h);
    bonus = m.h_argmax[0];
    plain.push_back(bonus);
  }
  const double t_plain = now_s() - t0;
  printf("plain: %d tokens, %.1f ms/token, %.2f tok/s\n", ndec, 1e3 * t_plain / std::max(1, ndec - 1),
         (ndec - 1) / t_plain);
  FILE* rep = fopen((out + "_spec.txt").c_str(), "w");
  fprintf(rep, "T %d n %d W %d plain %.2f tok/s (%.1f ms/token)\n", T, ndec, W, (ndec - 1) / t_plain,
          1e3 * t_plain / std::max(1, ndec - 1));
  bool all_ok = true;
  for (int k : ks) {
    if (k < 1 || k > W) DIE("depth %d out of 1..%d", k, W);
    std::vector<int> got;
    bonus = prefill(0);
    got.push_back(bonus);
    std::vector<long> hist(k + 1, 0);
    int pos = T, npend = 0, rounds = 0;
    double td = 0, tv = 0;
    std::vector<int> d(W), row(k + 1);
    t0 = now_s();
    while ((int)got.size() < ndec) {
      const double a = now_s();
      const int slot = 0;
      m.mtp->draft(&slot, &pos, &bonus, 1, d.data());
      const double b = now_s();
      row[0] = bonus;
      for (int j = 0; j < k; j++) row[j + 1] = d[j];
      h.clear();
      h.add(0, pos, row.data(), k + 1, 2, 1, npend);
      m.forward(h);
      tv += now_s() - b, td += b - a;
      int n = 0;
      while (n < k && d[n] == m.h_argmax[n]) n++;
      for (int j = 0; j < n; j++) got.push_back(d[j]);
      got.push_back(m.h_argmax[n]);
      hist[n]++;
      rounds++;
      bonus = m.h_argmax[n];
      pos += n + 1, npend = n + 1;
    }
    const double tt = now_s() - t0;
    got.resize(ndec);
    int first_diff = -1;
    for (int i = 0; i < ndec && first_diff < 0; i++)
      if (got[i] != plain[i]) first_diff = i;
    all_ok = all_ok && first_diff < 0;
    const double tpr = (double)(ndec - 1) / rounds;
    std::string hs;
    for (int j = 0; j <= k; j++) hs += (j ? " " : "") + std::to_string(hist[j]);
    printf("k=%d: %s; %d rounds, %.2f tokens/round, accepted histogram (0..%d) %s; draft %.1f ms + verify %.1f ms a "
           "round; %.2f tok/s (plain %.2f, x%.2f)\n", k, first_diff < 0 ? "tokens == plain" : "TOKENS DIFFER", rounds,
           tpr, k, hs.c_str(), 1e3 * td / rounds, 1e3 * tv / rounds, (ndec - 1) / tt, (ndec - 1) / t_plain,
           ((ndec - 1) / tt) / ((ndec - 1) / t_plain));
    if (first_diff >= 0)
      printf("  first difference at token %d: drafted %d, plain %d\n", first_diff, got[first_diff], plain[first_diff]);
    fprintf(rep, "k %d %s rounds %d tokens/round %.3f hist %s draft_ms %.2f verify_ms %.2f tok/s %.2f\n", k,
            first_diff < 0 ? "EQUAL" : "DIFFER", rounds, tpr, hs.c_str(), 1e3 * td / rounds, 1e3 * tv / rounds,
            (ndec - 1) / tt);
  }
  fprintf(rep, "plain tokens:");
  for (int t : plain) fprintf(rep, " %d", t);
  fprintf(rep, "\n");
  fclose(rep);
  m.quit();
  printf("%s\n", all_ok ? "ALL EQUAL" : "SOME DIFFER");
  return all_ok ? 0 : 1;
}

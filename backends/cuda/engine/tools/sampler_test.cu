// sampler_test: the GPU sampler (src/sampler.h) against an exact CPU reference of vLLM's processing.
//   ./build/sampler_test [samples per case (20480)]
// Per case: one logits row (Qwen vocabulary width, bf16), processed on the CPU in double (bias, bans, penalties,
// temperature, min_p, top_k, top_p) into the exact distribution p; the kernel samples it N times (distinct positions,
// so independent draws). Checks: no sample outside the kept set; total variation to p within 1.6x of what N CPU
// draws from p give (plus 0.01); with a draft token, P(out = draft) matches p(draft) and the rest still follows p
// (lossless verify); greedy rows equal the CPU argmax of the processed logits.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <map>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#include "../src/sampler.h"

static const int V = 248320, VLIM = 248077;

struct Case {
  const char* name;
  float temp = 1, top_p = 1, min_p = 0, rep = 1, pres = 0, freq = 0;
  int top_k = 0;
  bool pen = false, draft = false, bias = false, ban = false, peaked = false;
  float qT = 0;  // > 0: sampled drafts (SPEC_Q): per row a draft drawn from q = softmax(logit / qT) over 16 candidates
};

int main(int argc, char** argv) {
  const int N = argc > 1 ? atoi(argv[1]) : 20480, B = 1024;  // rows per launch
  const bool F32 = argc > 2 && std::string(argv[2]) == "f32";  // fp32 logits (Inkling's format)
  printf("logits %s, %d samples per case\n", F32 ? "fp32" : "bf16", N);
  cudaStream_t st;
  CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
  std::mt19937_64 rng(12345);
  std::normal_distribution<float> nd(0.f, 1.f);
  std::vector<Case> cases = {
      {"qwen default T1 k20 p.95", 1.0f, 0.95f, 0, 1, 0, 0, 20},
      {"T0.7 no truncation", 0.7f},
      {"T1 top_p 0.8", 1.0f, 0.8f},
      {"T1 min_p 0.05", 1.0f, 1.0f, 0.05f},
      {"T0.6 k50 p.9 min_p .02", 0.6f, 0.9f, 0.02f, 1, 0, 0, 50},
      {"penalties rep1.3 pres.5 freq.3 k40", 1.0f, 1.0f, 0, 1.3f, 0.5f, 0.3f, 40, true},
      {"draft T1 k20 p.95", 1.0f, 0.95f, 0, 1, 0, 0, 20, false, true},
      {"draft no truncation T0.8", 0.8f, 1, 0, 1, 0, 0, 0, false, true},
      {"draft + penalties + bias + ban", 1.0f, 0.95f, 0, 1.2f, 0.4f, 0.2f, 30, true, true, true, true},
      {"peaked T1 p.95 (draft)", 1.0f, 0.95f, 0, 1, 0, 0, 0, false, true, false, false, true},
      {"greedy + penalties + bias", 0.0f, 1, 0, 1.3f, 0.5f, 0.3f, 0, true, false, true},
      // sampled drafts: q over the top-15 logits + one token outside the kept set (min(1, p/q), residual max(p - q, 0))
      {"q-draft T1 k20 p.95 (q at T1.0)", 1.0f, 0.95f, 0, 1, 0, 0, 20, false, true, false, false, false, 1.0f},
      {"q-draft T1 k20 p.95 (q at T2.0)", 1.0f, 0.95f, 0, 1, 0, 0, 20, false, true, false, false, false, 2.0f},
      {"q-draft T0.7 no truncation (q T0.5)", 0.7f, 1, 0, 1, 0, 0, 0, false, true, false, false, false, 0.5f},
      {"q-draft + penalties + bias + ban", 1.0f, 0.95f, 0, 1.2f, 0.4f, 0.2f, 30, true, true, true, true, false, 1.0f},
      {"q-draft peaked T1 p.95", 1.0f, 0.95f, 0, 1, 0, 0, 0, false, true, false, false, true, 1.0f},
  };
  int* d_qid = nullptr;
  float* d_qp = nullptr;
  CK(cudaMalloc(&d_qid, SAMPLE_QK * 4));
  CK(cudaMalloc(&d_qp, SAMPLE_QK * 4));
  Sampler smp;
  smp.init(2, V, st);
  void* d_lg = nullptr;
  CK(cudaMalloc(&d_lg, (size_t)B * V * (F32 ? 4 : 2)));
  int* d_out = nullptr;
  CK(cudaMalloc(&d_out, B * 4));
  int fails = 0;
  for (size_t ci = 0; ci < cases.size(); ci++) {
    const Case& c = cases[ci];
    // logits: N(0, 3) with a few strong tokens (a realistic head), or one dominant token
    std::vector<float> lg(V);
    for (int i = 0; i < V; i++) lg[i] = 3.f * nd(rng);
    for (int j = 0; j < 8; j++) lg[rng() % VLIM] = 14.f + 2.f * nd(rng);
    if (c.peaked) lg[rng() % VLIM] = 30.f;
    std::vector<bf16> hb(V);
    for (int i = 0; i < V; i++) hb[i] = __float2bfloat16(lg[i]), lg[i] = __bfloat162float(hb[i]);
    for (int r = 0; r < B; r++) {
      if (F32) CK(cudaMemcpy((float*)d_lg + (size_t)r * V, lg.data(), (size_t)V * 4, cudaMemcpyHostToDevice));
      else CK(cudaMemcpy((bf16*)d_lg + (size_t)r * V, hb.data(), (size_t)V * 2, cudaMemcpyHostToDevice));
    }
    // top tokens by raw logit (to aim penalties / bias / bans / drafts at tokens that matter)
    std::vector<int> ord(VLIM);
    std::iota(ord.begin(), ord.end(), 0);
    std::partial_sort(ord.begin(), ord.begin() + 64, ord.end(), [&](int a, int b) { return lg[a] > lg[b]; });
    // penalty state: prompt holds top tokens 0,1 (+ noise); generated: top 2 twice, top 3 once
    std::vector<int> cnt(V, 0);
    std::vector<char> inprompt(V, 0);
    if (c.pen) {
      std::vector<int> prompt = {ord[0], ord[1], 17, 99, 1234};
      for (int t : prompt) inprompt[t] = 1;
      smp.reset_slot(0, prompt.data(), (int)prompt.size());
      for (int t : {ord[2], ord[2], ord[3]}) smp.add(0, t), cnt[t]++;
      smp.run(nullptr, false, V, {}, {}, d_out);  // applies the queued counts
    }
    std::vector<SampleFix> fix;
    std::map<int, SampleFix> fx;
    if (c.bias) fx[ord[4]].bias = 5.f, fx[ord[0]].bias = -3.f;
    if (c.ban) fx[ord[1]].ban = 1;
    const int draft = c.draft ? ord[c.peaked ? 0 : 2] : -1;
    // drafts earlier in the block (penalty rows): pretend ord[5] was drafted before this row
    if (c.pen && c.draft) fx[ord[5]].extra = 1;
    for (auto& kv : fx) {
      SampleFix f = kv.second;
      f.tok = kv.first;
      fix.push_back(f);
    }
    // CPU reference
    std::vector<double> x(VLIM);
    for (int i = 0; i < VLIM; i++) {
      double v = lg[i];
      int cc = c.pen ? cnt[i] : 0;
      bool seen = c.pen && (cc > 0 || (c.rep != 1.f && inprompt[i]));
      bool banned = false;
      auto it = fx.find(i);
      if (it != fx.end()) {
        banned = it->second.ban;
        v += it->second.bias;
        cc += it->second.extra;
        seen = seen || it->second.extra > 0;
      }
      if (c.pen) {
        if (seen && c.rep != 1.f) v = v > 0 ? v / c.rep : v * c.rep;
        v -= c.freq * cc + (cc > 0 ? c.pres : 0);
      }
      x[i] = banned ? -INFINITY : v;
    }
    const int am = (int)(std::max_element(x.begin(), x.end()) - x.begin());
    const double xm = x[am];
    std::vector<double> p(VLIM);
    for (int i = 0; i < VLIM; i++) p[i] = c.temp > 0 ? std::exp((x[i] - xm) / c.temp) : 0;
    std::vector<char> keep(VLIM, 0);
    for (int i = 0; i < VLIM; i++) keep[i] = p[i] > 0 && p[i] >= c.min_p;
    std::vector<int> so;
    for (int i = 0; i < VLIM; i++)
      if (keep[i]) so.push_back(i);
    std::sort(so.begin(), so.end(), [&](int a, int b) { return p[a] > p[b]; });
    if (c.top_k > 0 && c.top_k < (int)so.size()) {
      double th = p[so[c.top_k - 1]];
      for (int i : so) keep[i] = p[i] >= th;
      so.erase(std::remove_if(so.begin(), so.end(), [&](int i) { return !keep[i]; }), so.end());
    }
    if (c.top_p < 1.f) {
      double M = 0, acc = 0;
      for (int i : so) M += p[i];
      double th = 0;  // the token where the mass reaches top_p; every token at or above its p is kept (ties too)
      for (int i : so) {
        acc += p[i];
        if (acc >= c.top_p * M) {
          th = p[i];
          break;
        }
      }
      for (int i : so) keep[i] = p[i] >= th;
    }
    double Z = 0;
    int nk = 0;
    for (int i = 0; i < VLIM; i++)
      if (keep[i]) Z += p[i], nk++;
    // sampled drafts: q over candidates ord[0..14] + one token far down the order (outside every kept set)
    std::vector<int> qid(SAMPLE_QK);
    std::vector<float> qpf(SAMPLE_QK);
    double qacc = 0;  // expected acceptance sum min(p, q)
    std::discrete_distribution<int> qdist;
    if (c.qT > 0) {
      for (int k = 0; k < SAMPLE_QK - 1; k++) qid[k] = ord[k];
      qid[SAMPLE_QK - 1] = ord[63];
      double qs = 0;
      std::vector<double> qw(SAMPLE_QK);
      for (int k = 0; k < SAMPLE_QK; k++) qw[k] = std::exp((lg[qid[k]] - lg[ord[0]]) / c.qT), qs += qw[k];
      qw[SAMPLE_QK - 1] = std::max(qw[SAMPLE_QK - 1], 0.03 * qs), qs = 0;  // give the outside token real mass
      for (int k = 0; k < SAMPLE_QK; k++) qs += qw[k];
      for (int k = 0; k < SAMPLE_QK; k++) qpf[k] = (float)(qw[k] / qs);
      qdist = std::discrete_distribution<int>(qpf.begin(), qpf.end());
      for (int k = 0; k < SAMPLE_QK; k++) qacc += std::min((double)qpf[k], keep[qid[k]] ? p[qid[k]] / Z : 0.0);
      CK(cudaMemcpy(d_qid, qid.data(), SAMPLE_QK * 4, cudaMemcpyHostToDevice));
      CK(cudaMemcpy(d_qp, qpf.data(), SAMPLE_QK * 4, cudaMemcpyHostToDevice));
    }
    // GPU samples
    std::vector<int> hist(V, 0);
    int outside = 0, greedy_bad = 0, total = 0, qaccepted = 0;
    for (int done = 0; done < N; done += B) {
      std::vector<SampleRow> rows(B);
      for (int r = 0; r < B; r++) {
        SampleRow& R = rows[r];
        R.lrow = r, R.slot = c.pen ? 0 : -1, R.draft = draft, R.top_k = c.top_k, R.vlim = VLIM;
        R.temp = c.temp, R.top_p = c.top_p, R.min_p = c.min_p, R.rep = c.rep, R.pres = c.pres, R.freq = c.freq;
        R.k0 = 0xA5A5u + (uint32_t)ci, R.k1 = 77, R.pos = (uint32_t)(done + r);
        R.fix0 = 0, R.nfix = (int)fix.size();
        if (c.qT > 0) R.draft = qid[qdist(rng)], R.qrow = 0;
      }
      if (c.qT > 0) smp.run(d_lg, F32, V, rows, fix, d_out, d_qid, d_qp);
      else smp.run(d_lg, F32, V, rows, fix, d_out);
      std::vector<int> out(B);
      CK(cudaMemcpyAsync(out.data(), d_out, B * 4, cudaMemcpyDeviceToHost, st));
      CK(cudaStreamSynchronize(st));
      for (int r = 0; r < B; r++) qaccepted += c.qT > 0 && out[r] == rows[r].draft;
      for (int t : out) {
        total++;
        if (c.temp == 0) {
          greedy_bad += t != am;
          continue;
        }
        if (t < 0 || t >= VLIM || !keep[t]) outside++;
        else hist[t]++;
      }
    }
    bool ok = true;
    if (c.temp == 0) {
      ok = greedy_bad == 0;
      printf("%-38s greedy: %d/%d differ from the CPU argmax %s\n", c.name, greedy_bad, total, ok ? "OK" : "FAIL");
    } else {
      double tv = 0;
      for (int i = 0; i < VLIM; i++)
        if (keep[i]) tv += std::fabs(hist[i] / (double)total - p[i] / Z);
      tv /= 2;
      // the noise floor: TV of N CPU draws from p
      std::discrete_distribution<int> dd;
      std::vector<double> w;
      std::vector<int> idx;
      for (int i = 0; i < VLIM; i++)
        if (keep[i]) w.push_back(p[i]), idx.push_back(i);
      std::discrete_distribution<int> cd(w.begin(), w.end());
      std::vector<int> ch(w.size(), 0);
      for (int k = 0; k < total; k++) ch[cd(rng)]++;
      double tv0 = 0;
      for (size_t k = 0; k < w.size(); k++) tv0 += std::fabs(ch[k] / (double)total - w[k] / Z);
      tv0 /= 2;
      ok = outside == 0 && tv <= 1.6 * tv0 + 0.01;
      printf("%-38s kept %6d  outside %d  TV %.4f (CPU draws %.4f)", c.name, nk, outside, tv, tv0);
      if (c.qT > 0) {  // acceptance = sum min(p, q)
        double fa = qaccepted / (double)total, sd = std::sqrt(qacc * (1 - qacc) / total) + 1e-9;
        bool oka = std::fabs(fa - qacc) <= 4 * sd + 1e-4;
        printf("  accept sum-min %.4f got %.4f %s", qacc, fa, oka ? "" : "(!)");
        ok = ok && oka;
      } else if (draft >= 0) {
        double pd = keep[draft] ? p[draft] / Z : 0, fd = hist[draft] / (double)total;
        double sd = std::sqrt(pd * (1 - pd) / total) + 1e-9;
        bool okd = std::fabs(fd - pd) <= 4 * sd + 1e-4;
        printf("  draft p %.4f got %.4f %s", pd, fd, okd ? "" : "(!)");
        ok = ok && okd;
      }
      printf("  %s\n", ok ? "OK" : "FAIL");
    }
    fails += !ok;
  }
  // determinism: the same seed and position give the same token
  {
    std::vector<SampleRow> rows(B);
    for (int r = 0; r < B; r++) rows[r].lrow = r, rows[r].temp = 1, rows[r].vlim = VLIM, rows[r].k0 = 5, rows[r].k1 = 6, rows[r].pos = 1000 + (r % 4);
    smp.run(d_lg, F32, V, rows, {}, d_out);
    std::vector<int> out(B);
    CK(cudaMemcpyAsync(out.data(), d_out, B * 4, cudaMemcpyDeviceToHost, st));
    CK(cudaStreamSynchronize(st));
    int bad = 0;
    for (int r = 4; r < B; r++) bad += out[r] != out[r % 4];
    printf("%-38s %d/%d rows differ  %s\n", "seed + position reproducible", bad, B - 4, bad ? "FAIL" : "OK");
    fails += bad != 0;
  }
  // speed: one launch of 64 rows at the Qwen default (k20 p.95) and with no truncation
  for (int k : {20, 0}) {
    std::vector<SampleRow> rows(64);
    for (int r = 0; r < 64; r++) rows[r].lrow = r, rows[r].temp = 1, rows[r].top_k = k, rows[r].top_p = k ? 0.95f : 1.f, rows[r].vlim = VLIM, rows[r].pos = r;
    cudaEvent_t a, b;
    CK(cudaEventCreate(&a));
    CK(cudaEventCreate(&b));
    smp.run(d_lg, F32, V, rows, {}, d_out);
    CK(cudaEventRecord(a, st));
    for (int it = 0; it < 20; it++) smp.run(d_lg, F32, V, rows, {}, d_out);
    CK(cudaEventRecord(b, st));
    CK(cudaEventSynchronize(b));
    float ms = 0;
    CK(cudaEventElapsedTime(&ms, a, b));
    printf("speed: 64 rows, top_k %d top_p %.2f: %.3f ms per launch; 1 row: ", k, k ? 0.95 : 1.0, ms / 20);
    rows.resize(1);
    CK(cudaEventRecord(a, st));
    for (int it = 0; it < 20; it++) smp.run(d_lg, F32, V, rows, {}, d_out);
    CK(cudaEventRecord(b, st));
    CK(cudaEventSynchronize(b));
    CK(cudaEventElapsedTime(&ms, a, b));
    printf("%.3f ms\n", ms / 20);
  }
  printf(fails ? "FAILED %d\n" : "ALL OK\n", fails);
  return fails != 0;
}

// Inkling 2 Mini's DSpark drafter (the checkpoint's mtp.safetensors), branch inkling, 22 Nov 2026.
// Reference: oMLX 0.8.2 omlx/patches/inkling2/dspark.py and omlx/speculative/dflash (drafter.py _draft_batched,
// selection.select_markov), Apache-2.0; read, not copied. transformers 5.24 has no drafter.
//
//   taps:    the target's partial block sum entering layer visits target_layer_ids[0..2] (5, 23, 41: loop passes count
//            as visits) and the final norm output (48), bf16 [rows][4][D] (Inkling::enable_taps).
//   context: per draft layer i, mix_i = rms_norm(sum_j softmax(fuse_weight)[i][j] tap_j, dflare_norm_i);
//            k = rope(k_norm_ctx(k_proj_ctx(mix_i)), pos), v = v_proj_ctx(mix_i), into the slot's ring at pos % cap
//            with a position tag. Every target row of every step is written (rejected verify rows too: a later step
//            rewrites their positions before a block can attend them; the tag keeps stale rows out).
//   block:   [anchor, mask_embed x 7] at positions P .. P+7 (P = the anchor's position); 3 pre-norm layers (q/k head
//            norms, RoPE theta 1e6, GQA 24/8 x 128, SiLU MLP 9216); every block row attends the newest window - 1
//            context positions (tags in [P - 1023, P)) and all 8 block rows (no causal mask), as oMLX does for all
//            three layers. Residual stream in f32 (oMLX: bf16).
//   propose: base = unembed(norm(h)) for the 7 mask rows (no softcap); the Markov head runs left to right from the
//            anchor: an RNN over [state, markov_w1[prev], hidden[j], rows_f] (rows_f = the Markov mixture of the newest
//            committed context row) whose latent adds fold = unembed @ hidden_out (folded at load, bf16) to the base
//            logits; softcap 30, argmax over the unpadded vocabulary.
//   verify:  the target runs [anchor, d1 .. dk] (Inkling::set_step with a conv tape); every row is computed as a
//            one-row decode is (ink_mv16 per row, gathered expert GEMV per row, split-K attention per row) while the
//            step has at most 8 rows, so greedy output is the same with drafts on or off. Inkling::commit applies the
//            accepted rows' conv states.
#pragma once
#include <algorithm>
#include <cmath>
#include "model.h"
#include "dspark_args.h"
#include "dvocab.h"
#include "drafter.h"

// Cost-priced depth (IDEAS #10, the DeepSeek lane's DsDepth): k in [0, K] maximising E(k) / T(k), E(k) = 1 +
// sum_{j<=k} prod_{i<=j} a_i (a_i = acceptance of draft i given drafts 1..i-1 were; Beta(3,1) prior, forgetting),
// T(k) = the measured round time with k drafts (a line through the measured points until each k is seen).
// Round time per k is a property of the machine and the load, not of a request: the server shares one table (cost)
// across requests. The update is outlier-robust (a slower sample moves it 10%, a faster one 50%): the first round of a
// process includes pipeline compilation, and with a symmetric EMA that one sample kept k=3 overpriced on the M6
// (auto 30.2 tok/s vs 33.5 at a fixed K=3, 16k code).
struct InkCost { double t[8] = {}, tn[8] = {}; };
struct InkDepth {
  static constexpr int KM = 7;
  double hit[KM + 1] = {}, tot[KM + 1] = {};
  InkCost own, *cost = &own;
  double* t = own.t;
  double* tn = own.tn;
  void share(InkCost* c) { cost = c; t = c->t; tn = c->tn; }
  int zero_run = 0;
  // Pooled per-draft acceptance (every verified draft position): the prior each position's rate is centred on
  // (strength 8). With a fixed Beta(3, 1) prior a depth seen only in probes read as 0.61 where fixed-K runs show 0.9,
  // and the controller never left k = 2 on the M6.
  double ph = 0, pt = 0;
  double rate(int j) const {
    const double a = (ph + 1) / (pt + 2);  // starts at 0.5: a request's first rounds stay shallow until it shows acceptance
    return (hit[j] + 8 * a) / (tot[j] + 8);
  }
  double tmodel(int k) const {
    if (tn[k] > 0) return t[k];
    double n = 0, sk = 0, st = 0, skk = 0, skt = 0;
    for (int j = 0; j <= KM; j++) if (tn[j] > 0) { n++; sk += j; st += t[j]; skk += j * j; skt += j * t[j]; }
    if (n == 0) return 1 + 0.2 * k;
    double a, b;
    if (n == 1 || n * skk - sk * sk == 0) { a = st / (n + 0.2 * sk); b = 0.2 * a; }
    else { b = (n * skt - sk * st) / (n * skk - sk * sk); a = (st - b * sk) / n; if (b < 0) b = 0; }
    return std::max(1e-4, a + b * k);
  }
  // Exploration (22 Nov, M6): without it the line fitted through the first rounds' times priced k=3 too high and the
  // controller stayed at k=2 (30.4 tok/s vs 32.6 at a fixed K=3). Every 8th round probes the best k's neighbour (up,
  // then down), so the round time of both neighbours is measured on this machine, not extrapolated.
  mutable int nround = 0;
  // After 8 rounds without drafts, re-probe at 2 drafts (not K: a K-deep probe costs a whole 8-row verify step, which
  // on prose at the M6 made drafting slower than plain).
  // The re-probe interval doubles (8 .. 64 rounds) while re-probes accept less than one draft (prose).
  int probe_every = 8;
  int choose(int K) const {
    if (zero_run >= probe_every) return std::min(K, 2);
    double best = -1; int bk = K;
    for (int k = 0; k <= K; k++) {
      double e = 1, pr = 1;
      for (int j = 1; j <= k; j++) { pr *= rate(j); e += pr; }
      const double v = e / tmodel(k);
      if (v > best) { best = v; bk = k; }
    }
    const int ph = nround++ % 16;
    if (ph == 7) return std::min(K, bk + 1);
    if (ph == 15) return std::max(bk > 1 ? 1 : 0, bk - 1);
    return bk;
  }
  void update(int k, int a, double sec) {
    const double f = 0.98;
    for (int j = 1; j <= k; j++) { hit[j] *= f; tot[j] *= f; }
    for (int j = 1; j <= std::min(a + 1, k); j++) { tot[j] += 1; hit[j] += j <= a; }
    if (k) { ph = ph * f + a; pt = pt * f + std::min(a + 1, k); }
    t[k] = tn[k] > 0 ? (sec < t[k] ? 0.5 * t[k] + 0.5 * sec : 0.9 * t[k] + 0.1 * sec) : sec; tn[k] += 1;
    if (k && zero_run >= probe_every) probe_every = a >= 1 ? 8 : std::min(64, probe_every * 2);
    zero_run = k == 0 ? zero_run + 1 : 0;
  }
};

// Joint depth (IDEAS #50, 22 Nov): one decision per step for every decoding request together. On a bandwidth-limited
// box each verify row adds its own experts' bytes to a step that all decoding requests share, so a per-request
// controller (above) cannot see what its drafts cost the others (M6, 4 agents: prose drafted 29-31 vs 46 tok/s plain).
// The step's tokens are E = sum_i E_i(k_i) (each request's own acceptance rates, InkDepth::rate); its time is the
// measured decode-only step time at nd decoding requests and R = nd + sum k_i rows, plus the drafter pass (measured
// by drafting requests and depth). Rows are added greedily by the largest marginal expected token (optimal for a cost
// that depends on R only) and the best E / T seen is kept. Every 8th step probes one row past the best.
struct InkJoint {
  static constexpr int NR = 65, KM = 7;  // R up to 64 rows (INK_SPEC_ROWS <= 64; was 9: R > 8 would index past the tables)
  double st[NR][NR] = {}, sn[NR][NR] = {};  // decode-only step time [nd][R]
  double dt[NR][KM + 1] = {}, dn[NR][KM + 1] = {};  // drafter pass [requests][depth]
  int nstep = 0;
  static void robust(double& t, double& n, double s) { t = n > 0 ? (s < t ? 0.5 * t + 0.5 * s : 0.9 * t + 0.1 * s) : s; n += 1; }
  void step_seen(int nd, int R, double s) { if (nd > 0 && nd < NR && R < NR) robust(st[nd][R], sn[nd][R], s); }
  void draft_seen(int n, int k, double s) { if (n > 0 && n < NR && k > 0 && k <= KM) robust(dt[n][k], dn[n][k], s); }
  // a line through the measured points of row tab[a][*] (x from lo..hi), else the default
  static double line(const double* t, const double* tn, int lo, int hi, int x, double def0, double defslope) {
    if (tn[x] > 0) return t[x];
    double n = 0, sx = 0, sy = 0, sxx = 0, sxy = 0;
    for (int j = lo; j <= hi; j++) if (tn[j] > 0) { n++; sx += j; sy += t[j]; sxx += j * j; sxy += j * t[j]; }
    if (n == 0) return def0 + defslope * (x - lo);
    if (n == 1 || n * sxx - sx * sx == 0) return sy / n + defslope * (x - sx / n);
    double b = (n * sxy - sx * sy) / (n * sxx - sx * sx);
    if (b < 0.25 * defslope) b = 0.25 * defslope;
    return std::max(1e-4, (sy - b * sx) / n + b * x);
  }
  double step_t(int nd, int R) const {
    // default slope per extra row: a third of a one-row step (M6: ~16 of 48 ms)
    const double base = sn[nd][nd] > 0 ? st[nd][nd] : (sn[1][1] > 0 ? st[1][1] * (1 + 0.4 * (nd - 1)) : 0.05 * (1 + 0.4 * (nd - 1)));
    const double slope = (sn[1][1] > 0 ? st[1][1] : 0.05) / 3;
    return line(st[nd], sn[nd], nd, NR - 1, R, base, slope);
  }
  double draft_t(int n, int k) const {
    if (!k) return 0;
    const double base = 0.25 * step_t(n, n);
    return line(dt[n], dn[n], 1, KM, k, base, 0.1 * base);
  }
  // ks[i]: depth for request i (rates from d[i]); rows: the step's row budget (nd + sum k <= rows)
  // ndec: decoding requests in the step (>= d.size(): sampled requests decode without drafts)
  std::vector<int> choose(const std::vector<const InkDepth*>& d, int ndec, int Kmax, int rows, bool explore = true) {
    const int nd = (int)d.size();
    std::vector<int> k(nd, 0), best(nd, 0);
    if (nd <= 0 || ndec >= NR) return best;
    std::vector<double> pr(nd, 1.0);
    double E = ndec, bestv = E / step_t(ndec, ndec);
    int R = ndec, kmax = 0, bestR = ndec, ndr = 0;
    std::vector<std::vector<int>> path;
    for (;;) {
      int bi = -1; double bm = 0;
      for (int i = 0; i < nd; i++) {
        if (k[i] >= Kmax || R >= rows) continue;
        const double m = pr[i] * d[i]->rate(k[i] + 1);
        if (m > bm) { bm = m; bi = i; }
      }
      if (bi < 0) break;
      pr[bi] *= d[bi]->rate(k[bi] + 1);
      ndr += k[bi] == 0;  // the drafter pass runs for the drafting requests only
      k[bi]++; R++; E += bm; kmax = std::max(kmax, k[bi]);
      path.push_back(k);
      const double v = E / (step_t(ndec, R) + draft_t(ndr, kmax));
      if (v > bestv) { bestv = v; best = k; bestR = R; }
    }
    // exploration: every 8th step one row past the best (so the next R's time is measured, not extrapolated)
    // (only while drafting already pays: probing up from k = 0 costs a drafter pass; per-request re-probes cover it)
    bool drafting = false;
    for (int v : best) drafting |= v > 0;
    if (explore && drafting && nstep++ % 8 == 7) {
      const int idx = bestR - ndec;  // path[idx] is one row past best
      if (idx < (int)path.size()) best = path[idx];
    }
    return best;
  }
};

struct InkDraft : InkDrafter {
  Inkling& m;
  Gpu& g;
  static constexpr int NL = 3;
  int W = 8, H = 24, Hkv = 8, Dh = 128, I = 9216, rank = 256, win = 1023, cap = 1064, max_b = 1;
  float eps = 1e-6f, theta = 1e6f;
  struct Lyr { BufRef in_ln, post_ln, qn, kn, kn_ctx, mixw, Wqkv, Wkvc, Wo, Wgu, Wd; };
  Lyr Ls[NL];
  BufRef norm, mask, alpha, mk_norm, w1, rnn_w, rnn_b, fold, fbias;
  // INK_DVOCAB=N (Q4, IDEAS #9; drafter-only): the drafter scores Vd ids (the first N of dvocab.h's ranking plus the
  // special tail >= 199,990, ascending), from compacted copies of the head / fold / fold bias; dmap[i] = the i-th id.
  // Each kept logit is computed as the full head computes it (same row kernel, same K order), so a pick inside the set
  // is the full pick; a target token outside it is only a rejected draft. Verification is unchanged (drafted == plain).
  int Vd = 0;
  BufRef dhead, dmap;
  // state and scratch
  BufRef RK, RV, tag, mkr;                 // rings [slot][layer][Hkv][cap][Dh] bf16, tags [slot][cap], Markov [slot][cap][D]
  BufRef mix, kvc;                         // context: [3][rows][D] bf16, [layers][rows][2 Hkv Dh] bf16
  BufRef anchor, pos, slots, prev, drafts;
  BufRef h, y, x, qkv, Q, BK, ob, gu, hh, dh, base, mkin, mkp, state, latent, mklog;

  InkDraft(Inkling& m_, int max_b_) : m(m_), g(m_.g), max_b(std::max(1, max_b_)) {}

  void load(const Checkpoint& ck) {
    const json::Value& mc = ck.config["mtp_config"];
    auto gi = [&](const char* k, int& v) { if (mc.has(k)) v = (int)mc[k].n; };
    gi("block_size", W); gi("num_attention_heads", H); gi("num_key_value_heads", Hkv); gi("head_dim", Dh);
    gi("intermediate_size", I); gi("markov_rank", rank);
    if (mc.has("rms_norm_eps")) eps = (float)mc["rms_norm_eps"].n;
    if (mc.has("rope_theta")) theta = (float)mc["rope_theta"].n;
    if (mc.has("sliding_window_size")) win = (int)mc["sliding_window_size"].n - 1;
    cap = (win + W + 7) / 8 * 8;
    if (W != 8 || H != 3 * Hkv || Dh != 128 || (int)mc["num_hidden_layers"].n != NL || cap + W > 1088 ||
        mc["markov_head_type"].s != "rnn_hidden" || (int)mc["hidden_size"].n != m.cfg.D) {
      fprintf(stderr, "inkling dspark: unsupported mtp_config\n");
      exit(1);
    }
    auto& c = m.c;
    auto b16 = [&](const std::string& n) { return ops::load_b16(c, ck, n); };
    auto cat = [&](const std::vector<std::string>& ns) { int rows; return m.cat_b16(ck, ns, rows); };
    for (int l = 0; l < NL; l++) {
      const std::string p = "layers." + std::to_string(l) + ".", a = p + "self_attn.";
      Lyr& y = Ls[l];
      y.in_ln = b16(p + "input_layernorm.weight");
      y.post_ln = b16(p + "post_attention_layernorm.weight");
      y.mixw = b16(p + "dflare_norm.weight");
      y.qn = b16(a + "q_norm.weight");
      y.kn = b16(a + "k_norm.weight");
      y.Wqkv = cat({a + "q_proj.weight", a + "k_proj.weight", a + "v_proj.weight"});
      y.Wkvc = cat({a + "k_proj_ctx.weight", a + "v_proj_ctx.weight"});
      y.Wo = b16(a + "o_proj.weight");
      y.Wgu = cat({p + "mlp.gate_proj.weight", p + "mlp.up_proj.weight"});
      y.Wd = b16(p + "mlp.down_proj.weight");
    }
    {  // k_norm_ctx of the 3 layers side by side [3][Dh]
      Ls[0].kn_ctx = c.alloc((size_t)NL * Dh * 2);
      for (int l = 0; l < NL; l++) {
        const std::string n = "layers." + std::to_string(l) + ".self_attn.k_norm_ctx.weight";
        ck.read_into(ck.info(n), Ls[0].kn_ctx.ptr<char>() + (size_t)l * Dh * 2, (size_t)Dh * 2);
      }
    }
    norm = b16("norm.weight");
    mask = b16("mask_embed");
    mk_norm = b16("markov_head.dflare_norm.weight");
    w1 = b16("markov_head.markov_w1.weight");
    rnn_w = b16("markov_head.rnn_proj.weight");
    rnn_b = b16("markov_head.rnn_proj.bias");
    {  // alpha = bf16(softmax_f32(fuse_weight)) [4][4], kept as f32
      auto fw = ops::read_f32(ck, "fuse_weight");
      alpha = c.alloc(16 * 4);
      float* al = alpha.ptr<float>();
      for (int i = 0; i < 4; i++) {
        float mx = -INFINITY, z = 0;
        for (int j = 0; j < 4; j++) mx = std::max(mx, fw[i * 4 + j]);
        float e[4];
        for (int j = 0; j < 4; j++) { e[j] = std::exp(fw[i * 4 + j] - mx); z += e[j]; }
        for (int j = 0; j < 4; j++) {
          float v = e[j] / z;
          uint32_t u; memcpy(&u, &v, 4);
          u = (u + 0x7fff + ((u >> 16) & 1)) & 0xffff0000u;  // round to bf16 (nearest even)
          memcpy(&v, &u, 4);
          al[i * 4 + j] = v;
        }
      }
    }
    // fold = unembed @ hidden_out.weight [Vu][rank] (bf16), fbias = unembed @ hidden_out.bias [Vu] (f32 sums)
    const int D = m.cfg.D, Vu = m.cfg.Vu;
    {
      auto ho = ops::read_f32(ck, "markov_head.hidden_out.weight");  // [D][rank]
      BufRef hoT = c.scratch((size_t)rank * D * 2);
      uint16_t* t = hoT.ptr<uint16_t>();
      for (int d = 0; d < D; d++)
        for (int r = 0; r < rank; r++) {
          float v = ho[(size_t)d * rank + r];
          uint32_t u; memcpy(&u, &v, 4);
          t[(size_t)r * D + d] = (uint16_t)(u >> 16);  // values are bf16 already: exact
        }
      BufRef hob = b16("markov_head.hidden_out.bias");
      fold = c.alloc((size_t)Vu * rank * 2);
      fbias = c.alloc((size_t)Vu * 4);
      c.run([&](Enc& e) {
        m.lin(e, m.unembed, hoT, fold, Vu, rank, D);
        m.lin(e, hob, m.unembed, fbias, 1, Vu, D, true);
      });
    }
    if (const int n = knob::i(KN::INK_DVOCAB); n > 0) {
      std::vector<int> ids(kInkDvocab, kInkDvocab + std::min(n, kInkDvocabN));
      for (int t = 199990; t < Vu; t++) ids.push_back(t);
      std::sort(ids.begin(), ids.end());
      ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
      ids.erase(std::remove_if(ids.begin(), ids.end(), [&](int t) { return t < 0 || t >= Vu; }), ids.end());
      Vd = (int)ids.size();
      dhead = c.alloc((size_t)Vd * D * 2);
      BufRef f2 = c.alloc((size_t)Vd * rank * 2), b2 = c.alloc((size_t)Vd * 4);
      dmap = c.alloc((size_t)Vd * 4);
      for (int i = 0; i < Vd; i++) {
        memcpy(dhead.ptr<char>() + (size_t)i * D * 2, m.unembed.ptr<char>() + (size_t)ids[i] * D * 2, (size_t)D * 2);
        memcpy(f2.ptr<char>() + (size_t)i * rank * 2, fold.ptr<char>() + (size_t)ids[i] * rank * 2, (size_t)rank * 2);
        b2.ptr<float>()[i] = fbias.ptr<float>()[ids[i]];
        dmap.ptr<int>()[i] = ids[i];
      }
      fold = f2; fbias = b2;
      fprintf(stderr, "inkling dspark: INK_DVOCAB=%d: drafting from %d of %d ids (head %.0f MB)\n", n, Vd, Vu,
              (double)Vd * D * 2 / 1e6);
    }
    alloc();
  }

  void alloc() {
    auto& c = m.c;
    const int D = m.cfg.D, Vu = m.cfg.Vu, T = m.max_tokens, R = max_b * W, kvw = 2 * Hkv * Dh;
    RK = c.scratch((size_t)m.n_slots * NL * Hkv * cap * Dh * 2);
    RV = c.scratch((size_t)m.n_slots * NL * Hkv * cap * Dh * 2);
    tag = c.scratch((size_t)m.n_slots * cap * 4);
    mkr = c.scratch((size_t)m.n_slots * cap * D * 2);
    for (int s = 0; s < m.n_slots; s++) reset_slot(s);
    mix = c.scratch((size_t)3 * T * D * 2);
    kvc = c.scratch((size_t)NL * T * kvw * 2);
    auto ib = [&](size_t n) { return c.scratch(n * 4); };
    anchor = ib(max_b); pos = ib(max_b); slots = ib(max_b); prev = ib(max_b); drafts = ib(max_b * W);
    h = c.scratch((size_t)R * D * 4); y = c.scratch((size_t)R * D * 4); x = c.scratch((size_t)R * D * 2);
    qkv = c.scratch((size_t)R * (H + 2 * Hkv) * Dh * 2); Q = c.scratch((size_t)R * H * Dh * 4);
    BK = c.scratch((size_t)R * Hkv * Dh * 2); ob = c.scratch((size_t)R * H * Dh * 2);
    gu = c.scratch((size_t)R * 2 * I * 2); hh = c.scratch((size_t)R * I * 2);
    dh = c.scratch((size_t)max_b * (W - 1) * D * 2); base = c.scratch((size_t)max_b * (W - 1) * Vu * 4);
    mkin = c.scratch((size_t)max_b * (2 * rank + 2 * D) * 2); mkp = c.scratch((size_t)max_b * 3 * rank * 4);
    state = c.scratch((size_t)max_b * rank * 2); latent = c.scratch((size_t)max_b * rank * 2);
    mklog = c.scratch((size_t)max_b * Vu * 4);
  }
  // Prefix-cache snapshots carry the drafter's context: the slot's K / V rings, tags and Markov ring (a resumed
  // follow-up turn then drafts from the same context rows a cold prefill would have written).
  const char* name() const override { return "DSpark"; }
  void save_slot(int s, std::vector<char>& out) const override {
    const size_t kv = (size_t)NL * Hkv * cap * Dh * 2, tg = (size_t)cap * 4, mk = (size_t)cap * m.cfg.D * 2;
    out.resize(2 * kv + tg + mk);
    memcpy(out.data(), RK.ptr<char>() + s * kv, kv);
    memcpy(out.data() + kv, RV.ptr<char>() + s * kv, kv);
    memcpy(out.data() + 2 * kv, tag.ptr<char>() + s * tg, tg);
    memcpy(out.data() + 2 * kv + tg, mkr.ptr<char>() + s * mk, mk);
  }
  void load_slot(int s, const std::vector<char>& in) override {
    const size_t kv = (size_t)NL * Hkv * cap * Dh * 2, tg = (size_t)cap * 4, mk = (size_t)cap * m.cfg.D * 2;
    if (in.size() != 2 * kv + tg + mk) { reset_slot(s); return; }
    memcpy(RK.ptr<char>() + s * kv, in.data(), kv);
    memcpy(RV.ptr<char>() + s * kv, in.data() + kv, kv);
    memcpy(tag.ptr<char>() + s * tg, in.data() + 2 * kv, tg);
    memcpy(mkr.ptr<char>() + s * mk, in.data() + 2 * kv + tg, mk);
  }
  void reset_slot(int s) override {
    int* t = tag.ptr<int>() + (size_t)s * cap;
    for (int i = 0; i < cap; i++) t[i] = -1;
  }
  // Hook into the target: taps on, and the context update at the end of every target step.
  void attach() {
    m.enable_taps();
    m.after_encode = [this](Enc& e) { ctx_update(e); };
  }

  // Every row of the step -> the 4 mixtures, and the draft layers' context K / V into the rings.
  void ctx_update(Enc& e) {
    const int D = m.cfg.D, T = m.T, kvw = 2 * Hkv * Dh;
    DsMix ma{D, m.max_tokens, cap, eps};
    e.k("ink_ds_mix").buf(0, m.taps).buf(1, alpha).buf(2, Ls[0].mixw).buf(3, Ls[1].mixw).buf(4, Ls[2].mixw)
        .buf(5, mk_norm).buf(6, mix).args(7, ma).buf(8, mkr).buf(9, m.rpos).buf(10, m.rseq).buf(11, m.sslot);
    e.groups(MTLSizeMake(T, 1, 1), MTLSizeMake(256, 1, 1));
    for (int l = 0; l < NL; l++)
      m.lin(e, mix.at((size_t)l * m.max_tokens * D * 2), Ls[l].Wkvc, kvc.at((size_t)l * m.max_tokens * kvw * 2), T, kvw, D);
    DsCtx ca{Hkv, Dh, NL, cap, m.max_tokens * kvw, eps, theta};
    e.k("ink_ds_ctx_store").buf(0, kvc).buf(1, Ls[0].kn_ctx).buf(2, RK).buf(3, RV).buf(4, tag).buf(5, m.rpos)
        .buf(6, m.rseq).buf(7, m.sslot).args(8, ca);
    e.groups(MTLSizeMake(Hkv, T, NL), MTLSizeMake(Dh, 1, 1));
  }

  // One draft block per sequence b: anchor token a[b] at position p[b] (= the number of committed context rows; the
  // target steps so far wrote their context), cache slot sl[b]. k proposal steps (<= W - 1); out[b] gets k tokens.
  void draft(const std::vector<int>& a, const std::vector<int>& p, const std::vector<int>& sl, int k,
             std::vector<std::vector<int>>& out) override {
    const int B = (int)a.size(), R = B * W, D = m.cfg.D, Vu = m.cfg.Vu, qkvw = (H + 2 * Hkv) * Dh;
    if (B > max_b) { fprintf(stderr, "inkling dspark: %d sequences > max %d\n", B, max_b); exit(1); }
    k = std::min(k, W - 1);
    memcpy(anchor.ptr<int>(), a.data(), B * 4);
    memcpy(prev.ptr<int>(), a.data(), B * 4);
    memcpy(pos.ptr<int>(), p.data(), B * 4);
    memcpy(slots.ptr<int>(), sl.data(), B * 4);
    memset(state.ptr<char>(), 0, (size_t)B * rank * 2);
    m.c.run([&](Enc& e) {
      DsBlk ba{D, W, H, Hkv, Dh, NL, 0, cap, win, eps, theta, 1.f / std::sqrt((float)Dh)};
      e.k("ink_ds_embed").buf(0, anchor).buf(1, m.embed).buf(2, m.embed_norm).buf(3, mask).buf(4, h).args(5, ba);
      e.groups(MTLSizeMake(R, 1, 1), MTLSizeMake(256, 1, 1));
      for (int l = 0; l < NL; l++) {
        const Lyr& L = Ls[l];
        ba.layer = l;
        m.rmsnorm(e, h, L.in_ln, x, R);
        m.lin(e, x, L.Wqkv, qkv, R, qkvw, D);
        e.k("ink_ds_qk").buf(0, qkv).buf(1, L.qn).buf(2, L.kn).buf(3, Q).buf(4, BK).buf(5, pos).args(6, ba);
        e.groups(MTLSizeMake(H + Hkv, R, 1), MTLSizeMake(Dh, 1, 1));
        e.k("ink_ds_attn").buf(0, Q).buf(1, BK).buf(2, qkv).buf(3, RK).buf(4, RV).buf(5, tag).buf(6, pos).buf(7, slots)
            .buf(8, ob).args(9, ba);
        e.groups(MTLSizeMake(Hkv, R, 1), MTLSizeMake(128, 1, 1));
        linadd(e, ob, L.Wo, R, D, H * Dh);
        m.rmsnorm(e, h, L.post_ln, x, R);
        m.lin(e, x, L.Wgu, gu, R, 2 * I, D);
        e.k("ink_ds_silu").buf(0, gu).buf(1, hh).args(2, I);
        e.threads(MTLSizeMake(I, R, 1), MTLSizeMake(256, 1, 1));
        linadd(e, hh, L.Wd, R, D, I);
      }
      e.k("ink_ds_norm_out").buf(0, h).buf(1, norm).buf(2, dh).args(3, ba);
      e.groups(MTLSizeMake(B * (W - 1), 1, 1), MTLSizeMake(256, 1, 1));
      // base logits [B][W-1][Vu]: f32 GEMV up to 8 rows (one head read), else the NAX GEMM in bf16 (the ink_mv16 f32
      // path re-reads the 0.92 GB head every 8 rows: at 4 sequences the drafter pass cost more than it saved)
      const bool wide = B * (W - 1) > 8;
      const int Vs = Vd ? Vd : Vu;
      m.lin(e, dh, Vd ? dhead : m.unembed, base, B * (W - 1), Vs, D, !wide);
      for (int s = 0; s < k; s++) {
        DsMk mk{D, W, rank, Vs, s, cap, m.cfg.final_cap};
        e.k("ink_ds_mk_in").buf(0, state).buf(1, w1).buf(2, prev).buf(3, dh).buf(4, mkr).buf(5, pos).buf(6, mkin)
            .args(7, mk).buf(8, slots);
        e.groups(MTLSizeMake(B, 1, 1), MTLSizeMake(256, 1, 1));
        m.lin(e, mkin, rnn_w, mkp, B, 3 * rank, 2 * rank + 2 * D, true);
        e.k("ink_ds_mk_gate").buf(0, mkp).buf(1, rnn_b).buf(2, state).buf(3, latent).args(4, mk);
        e.groups(MTLSizeMake(B, 1, 1), MTLSizeMake(rank, 1, 1));
        m.lin(e, latent, fold, mklog, B, Vs, rank, true);
        e.k(Vd ? (wide ? "ink_ds_pick_b16_map" : "ink_ds_pick_map") : (wide ? "ink_ds_pick_b16" : "ink_ds_pick"))
            .buf(0, base).buf(1, mklog).buf(2, fbias).buf(3, prev).buf(4, drafts).args(5, mk).buf(6, Vd ? dmap : base);
        e.groups(MTLSizeMake(B, 1, 1), MTLSizeMake(1024, 1, 1));
      }
    });
    out.assign(B, {});
    for (int b = 0; b < B; b++) out[b].assign(drafts.ptr<int>() + b * (W - 1), drafts.ptr<int>() + b * (W - 1) + k);
  }
  // h += A W^T: f32 GEMV up to 8 rows; above, the NAX GEMM in bf16 (one weight read) and a bf16 add
  void linadd(Enc& e, const BufRef& A, const BufRef& Wt, int M, int N, int K) {
    if (M <= 8) { m.lin(e, A, Wt, y, M, N, K, true); add(e, h, y, M * N); return; }
    m.lin(e, A, Wt, y, M, N, K);  // bf16 into y's bytes
    e.k("ink_ds_add_b16").buf(0, h).buf(1, y).args(2, M * N);
    e.threads(MTLSizeMake(M * N, 1, 1), MTLSizeMake(256, 1, 1));
  }
  void add(Enc& e, const BufRef& X, const BufRef& Y, int n) {
    e.k("ink_ds_add").buf(0, X).buf(1, Y).args(2, n);
    e.threads(MTLSizeMake(n, 1, 1), MTLSizeMake(256, 1, 1));
  }
};

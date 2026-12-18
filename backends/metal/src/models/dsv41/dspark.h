#include <array>
// DSpark: DeepSeek V4.1 Flash's own drafter (the checkpoint's mtp.0-2 stages), p20-ds step 5 (21 Nov 2026).
// Spec with citations into oMLX 0.8.0 and TensorFold 1.3.2: results/ds-decode-2026-11-21 (README, "DSpark").
//
//   taps:    the mean of the 4 streams entering target layers 37, 38, 39 (Dsv41::taps_on), bf16 [rows, 3, H].
//   ingest:  main_x = act_quant(main_norm(main_proj(act_quant(taps)))); per stage s, key k_s[p] =
//            act_quant(rope(kv_norm_s(wkv_s(main_x[p])), p)) into the sequence's ring dring[s] (position p at row
//            p % kDsRing). Only committed positions are ingested (prompt: the last 128 rows of every chunk).
//   draft:   block [anchor, noise x (w-1)] at positions P .. P+w-1, the target's embedding in all 4 streams; 3 stages,
//            each a target-style layer (mHC, window attention, MoE 128 experts top-3 + shared expert) with no
//            compressor; every block row attends to the context keys P-128 .. P-1 plus all w block keys (no causal mask
//            inside the block); act_quant on every FP8-linear input, the keys and o. Head: collapse with the last
//            stage's FFN pre, mtp.2.norm, the target's head (fp32). Drafts: the rank-256 Markov bias of the previous
//            token (anchor first) added to every logit of the row (ds_markov_part; DS_DSPARK_TOP64: to the top 64 only),
//            argmax (ties to the lower id), in order.
//   verify:  the target runs [anchor, d1 .. dk] as one all_rows item; every row is bit-equal to a one-row decode (every
//            DeepSeek decode kernel is per row with fixed order), so greedy output is identical with drafts on or off.
//            Dsv41::verify_keep rolls back the rejected tail; ingest() then takes the kept rows' taps.
#pragma once
#include <algorithm>
#include <cstring>
#include <vector>
#include "../../dsv41_model.h"

// Cost-priced depth (DS_DSPARK_AUTO): k in [0, K] maximising E(k) / T(k), where E(k) = 1 + sum_{j<=k} prod_{i<=j} a_i
// (a_i = observed rate of draft i being accepted given drafts 1..i-1 were; exponential forgetting) and T(k) the round time
// with k drafts (draft pass included for k > 0). Rounds that verify k drafts update a_1..a_k only up to the first
// rejection. Only the number of verify rows changes: the output is the target's own greedy tokens whatever k is.
//   mode 1 (the first version): Beta(3, 1) prior; T(k) = the measured mean, else a line a + b k through the measured
//          points (dp1: picks 4 on code where fixed 3 is 2% faster; trails the best fixed depth by 3-7%).
//   mode 2 (dp2): acceptance is measured at full depth on every drafted round, whatever k it verified: greedy output does
//          not depend on k, so once the target's tokens past a round's anchor are known, the number of that round's W
//          drafts that match them (L) is known too (note() + resolve()). E(k) = 1 + sum_{j<=k} P(L >= j) over the
//          resolved rounds (forgetting 0.98), with no prior and no exploration for acceptance. T(k) only from measured
//          rounds at exactly k (the median of the last 9), never a line: a depth is a candidate once it has 3, and the pick moves only
//          to a depth priced 2% better (round-time noise is ~1-3%). Start at min(3, K). A neighbour of the pick with fewer than 3 times is run every 2nd round; measured neighbours every
//          16th, alternating below/above, so the adjacent times stay current. new_request() clears the acceptance
//          (code and prose differ) and keeps the times (a property of the machine and the context length).
//   mode 3 (dm1, 24 Nov): mode 2's acceptance (full depth, per request) and measured medians, but a depth without 3
//          measured rounds is priced from a prior shape of the round time (kShape: Mac Studio M5 Ultra 512 GB rm1, DS_ROWS_T tiles from 4
//          rows), scaled to the best-measured depth, so no round is spent measuring depths the prior already rules out.
//          Start at min(kStart, K); a neighbour is run every 16th round (alternating sides) only while its price is
//          within kProbe (2%) of the pick's. Meant with DS_DSPARK_AUTO_KMAX=4 (dm1: KMAX 5 code 84.8 / 83.2 vs
//          KMAX 4 85.1 / 85.7 tok/s, prose equal). rm1 showed mode 2's start-up probes (k2 / k3 at 2nd rounds) and its start at 3
//          cost code ~3% against fixed K4 in a 256-token reply, and prose could sit at k1 for 34 rounds.
struct DsDepth {
  static constexpr int KM = 8, NS = 9;
  static constexpr double kHyst = 0.02;  // mode 2: move off the current depth only for a 2% better price
  int mode = 1;
  double hit[KM + 1] = {}, tot[KM + 1] = {}, t[KM + 1] = {}, tn[KM + 1] = {};
  int zero_run = 0;  // mode 1: rounds in a row without drafts: re-probe at K after 8 (acceptance is only seen when drafting)
  // mode 2
  float ts[KM + 1][NS] = {};  // the last NS round times at each k
  int tc[KM + 1] = {}, cur = -1, rounds = 0, dir = -1, nd = 0;
  double cl[KM + 2] = {}, ctot = 0;  // full-depth accepted-length counts (forgetting)
  struct Note { size_t at; int n; int d[KM]; };
  std::vector<Note> pend;
  explicit DsDepth(int mode_ = 1, int kcap_ = 3) : mode(mode_), kcap(kcap_ > 0 ? kcap_ : 8) {}
  int zr = 0;  // modes 2 / 3: rounds in a row with the pick at k = 0 (a k = 0 round drafts nothing, so acceptance stops being seen)
  void new_request() {
    if (mode < 2) return;
    for (int j = 0; j <= KM + 1; j++) cl[j] = 0;
    ctot = 0; pend.clear();
    // 0.8.0 (item 25): k = 0 was absorbing. Acceptance is per request, so a request that started at k = 0 had nothing
    // to re-price from, and every later request of the server start decoded at plain speed. A new request starts at
    // the mode's first depth again when the last one ended at 0; a depth above 0 carries over as before.
    if (cur == 0) cur = -1;
    zr = 0;
  }
  // mode 2: drafts d[0..n) predict the output stream from index `at` on.
  void note(size_t at, const int* d, int n) {
    if (mode < 2) return;
    Note x{at, std::min(n, KM), {}};
    for (int j = 0; j < x.n; j++) x.d[j] = d[j];
    nd = std::max(nd, x.n);
    pend.push_back(x);
  }
  // mode 2: resolve every note whose accepted length the known output stream decides.
  void resolve(const std::vector<int>& out) {
    if (mode < 2) return;
    size_t w = 0;
    for (size_t i = 0; i < pend.size(); i++) {
      const Note& x = pend[i];
      int L = 0;
      while (L < x.n && x.at + L < out.size() && out[x.at + L] == x.d[L]) L++;
      if (L == x.n || x.at + L < out.size()) {
        for (int j = 0; j <= KM + 1; j++) cl[j] *= 0.98;
        ctot = ctot * 0.98 + 1; cl[L] += 1;
      } else {
        pend[w++] = x;
      }
    }
    pend.resize(w);
  }
  double tmed(int k) const {
    const int n = std::min(tc[k], NS);
    float v[NS];
    for (int i = 0; i < n; i++) v[i] = ts[k][i];
    std::sort(v, v + n);
    return n & 1 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
  }
  // Round time with k drafts (mode 1): measured if this k has been run, else a line a + b k through the measured points
  // (least squares over every measured k; one point: b = 0.2 a, about a verify row's share of a B=1 step).
  double tmodel(int k) const {
    if (tn[k] > 0) return t[k];
    double n = 0, sk = 0, st = 0, skk = 0, skt = 0;
    for (int j = 0; j <= KM; j++) if (tn[j] > 0) { n++; sk += j; st += t[j]; skk += j * j; skt += j * t[j]; }
    if (n == 0) return 1 + 0.2 * k;
    double a, b;
    if (n == 1 || n * skk - sk * sk == 0) { a = st / (n * 1 + 0.2 * sk); b = 0.2 * a; }
    else { b = (n * skt - sk * st) / (n * skk - sk * sk); a = (st - b * sk) / n; if (b < 0) b = 0; }
    return std::max(1e-4, a + b * k);
  }
  int choose(int K) {
    if (mode >= 2) return choose2(K);
    if (zero_run >= 8) return K;
    double best = -1; int bk = K;
    for (int k = 0; k <= K; k++) {
      double e = 1, pr = 1;
      for (int j = 1; j <= k; j++) { pr *= (hit[j] + 3) / (tot[j] + 4); e += pr; }
      const double v = e / tmodel(k);
      if (v > best) { best = v; bk = k; }
    }
    return bk;
  }
  // mode 2: expected tokens a round at depth k from the full-depth counts.
  double expect(int k) const {
    double e = 1, ge = ctot;  // ge = weight of rounds with L >= j
    for (int j = 1; j <= k; j++) { ge -= cl[j - 1]; e += ge / ctot; }
    return e;
  }
  int kcap = 3;  // mode 2: deepest depth tried (DS_DSPARK_AUTO_KMAX; dp3: code's best is 3, prose's 2, 4-5 never win)
  // mode 3: round time at k relative to k = 0 (Mac Studio M5 Ultra 512 GB, 2k, rm1 medians: 20.8 / 29.8 / 34.5 / 36.8 / 40.2 / 43.4 ms;
  // past 5, +3.3 ms a row). Only a prior: measured medians replace it once a depth has 3 rounds.
  static constexpr double kShape[KM + 1] = {1.000, 1.433, 1.659, 1.769, 1.933, 2.087, 2.246, 2.405, 2.564};
  static constexpr double kProbe = 0.02;  // mode 3: probe a neighbour priced within 2% (= kHyst) of the pick (dm1: 3% spent code rounds on k3, 3.0% below k4)
  static constexpr int kStart = 4;        // mode 3: first depth (code's best; prose leaves it after 4 resolved rounds)
  double tprice(int k) const {  // mode 3: measured median, else the prior scaled to the depth with the most rounds
    if (tc[k] >= 3) return tmed(k);
    int b = -1;
    for (int j = 0; j <= KM; j++) if (tc[j] >= 3 && (b < 0 || tc[j] > tc[b])) b = j;
    return b < 0 ? kShape[k] : tmed(b) * kShape[k] / kShape[b];
  }
  int choose3(int K) {
    K = std::min(K, kcap);
    rounds++;
    if (cur < 0) cur = std::min(kStart, std::max(K, 1));
    const int K3 = nd > 0 ? std::min(K, nd) : K;
    if (ctot >= 4) {
      double bv = -1, vc = -1; int bk = -1;
      const int c0 = std::min(cur, K3);
      for (int k = 0; k <= K3; k++) {
        const double v = expect(k) / tprice(k);
        if (k == c0) vc = v;
        if (v > bv) { bv = v; bk = k; }
      }
      if (bk >= 0 && (vc < 0 || bv > vc * (1 + kHyst))) cur = bk;
    }
    const int c = std::min(cur, K3);
    if (ctot >= 4 && rounds % 16 == 0) {
      const double vc = expect(c) / tprice(c);
      for (int t = 0; t < 2; t++) {
        dir = -dir;
        const int n = c + dir;
        if (n >= 0 && n <= K3 && expect(n) / tprice(n) >= vc * (1 - kProbe)) return n;
      }
    }
    return c;
  }
  // modes 2 / 3 (0.8.0, item 25): while the pick is 0, every 8th round drafts at the mode's first depth, as mode 1's
  // zero_run does, so the full-depth acceptance keeps being measured and the pick can leave 0 (ds_depth_test: within
  // ~70 rounds once drafts match again). Output is unchanged whatever k is.
  int choose2(int K) {
    const int k = mode == 3 ? choose3(K) : choose2b(K);
    if (cur != 0) { zr = 0; return k; }
    if (++zr < 8 || k != 0) return k;
    zr = 0;
    const int Kc = std::min(K, kcap);
    const int K3 = mode == 3 && nd > 0 ? std::min(Kc, nd) : Kc;
    return std::min(mode == 3 ? kStart : 3, K3);
  }
  int choose2b(int K) {
    K = std::min(K, kcap);
    rounds++;
    if (cur < 0) cur = std::min(3, std::max(K, 1));
    if (ctot >= 4) {
      double bv = -1, vc = -1; int bk = -1;
      const int c0 = std::min(cur, K);
      for (int k = 0; k <= K; k++) {
        if (tc[k] < 3 || (k > nd && nd > 0)) continue;
        const double v = expect(k) / tmed(k);
        if (k == c0) vc = v;
        if (v > bv) { bv = v; bk = k; }
      }
      if (bk >= 0 && (vc < 0 || bv > vc * (1 + kHyst))) cur = bk;
    }
    const int c = std::min(cur, K);
    // a neighbour: unmeasured ones every 2nd round, measured ones every 16th (alternating sides)
    const int lo = c - 1, hi = c + 1;
    const bool nlo = lo >= 0 && tc[lo] < 3, nhi = hi <= K && tc[hi] < 3;
    if ((nlo || nhi) && rounds % 2 == 0) return nhi && (!nlo || (rounds / 2) % 2) ? hi : lo;
    if (rounds % 16 == 0) {
      dir = -dir;
      int n = c + dir;
      if (n < 0 || n > K) n = c - dir;
      if (n >= 0 && n <= K) return n;
    }
    return c;
  }
  void update(int k, int a, double sec) {
    if (mode >= 2) { ts[k][tc[k] % NS] = (float)sec; tc[k]++; return; }
    const double f = 0.98;  // forget: ~50 rounds
    for (int j = 1; j <= k; j++) { hit[j] *= f; tot[j] *= f; }
    for (int j = 1; j <= std::min(a + 1, k); j++) { tot[j] += 1; hit[j] += j <= a; }
    t[k] = tn[k] > 0 ? 0.8 * t[k] + 0.2 * sec : sec; tn[k] += 1;
    zero_run = k == 0 ? zero_run + 1 : 0;
  }
};

struct DsDraft {
  Dsv41& m;
  Gpu& g;
  Dsv41::Layer S[3];
  DsLin main_proj;
  BufRef main_norm, norm2, mhead, membed, freqs;
  int W = 5, noise = 0, R = 256, E = 128, K = 3;
  // buffers
  BufRef dtok, dpos, dposm1, blist, bcnt, anchor_b, drafts, cand, ccnt, rowof3, ipos, tapq, mainx;
  static constexpr int kIngestMax = 256;
  const bool head16 = knob::on(KN::DS_DSPARK_HEAD16);
  const bool phases = knob::on(KN::DS_DRAFT_PHASES);
  const int vocab = knob::i(KN::DS_DSPARK_VOCAB);
  const bool top64 = knob::on(KN::DS_DSPARK_TOP64);
  const bool dxq = knob::on(KN::DS_DSPARK_XQMV);
  const bool head8 = knob::on(KN::DS_DSPARK_HEAD8);
  const bool mkfuse = knob::on(KN::DS_DSPARK_MKFUSE);
  const int mma_mode = knob::i(KN::DS_DSPARK_MMA);
  const bool mma = mma_mode > 0, mmah = mma_mode == 2;
  BufRef xqh, qnh, oah, sah;  // DS_DSPARK_MMA=2: half copies of the fq8-rounded inputs of the tiled MXFP8 linears
  const int mma_ksg = knob::i(KN::DS_MMA_KSG);
  bool woa_tiled = false, gw_tiled = false, h8_tiled = false;
  DsMmCfg mcfg(bool bf16) const { return DsMmCfg{8, mma_ksg, 2, bf16 ? 0 : 32}; }
  // A drafter linear at W rows: the matmul2d row tile when its weights were repacked (DS_DSPARK_MMA), else as before.
  void dl(Enc& e, const BufRef& x, const DsLin& l, const BufRef& y) {
    if (l.tiled && mmah) {
      const BufRef& xh = x.buf == m.xq.buf && x.off == m.xq.off ? xqh : x.buf == m.qn.buf && x.off == m.qn.off ? qnh
                       : x.buf == m.oa.buf && x.off == m.oa.off ? oah : sah;
      DsMmCfg c = mcfg(false);
      c.ah = true;
      ds_mm_run(g, e, 0, l.mx.w, l.mx.s, xh, l.K, y, l.N, l.N, l.K, W, false, 1, 0, 0, 0, 0, c);
    } else if (l.tiled) ds_mm_run(g, e, 0, l.mx.w, l.mx.s, x, l.K, y, l.N, l.N, l.K, W, false, 1, 0, 0, 0, 0, mcfg(false));
    else ds_run_lin(g, e, x, l, y, W);
  }
  // fq8 of a tiled linear's input: with DS_DSPARK_MMA=2 also its half copy
  void fqx(Enc& e, const BufRef& in, const BufRef& out, const BufRef& h, size_t n) {
    if (mmah) m.fq8h(e, in, out, h, n);
    else m.fq8(e, in, out, n);
  }
  void gate(Enc& e, Dsv41::Layer& y) {  // router logits (fp32), E x H bf16
    if (gw_tiled) ds_mm_run(g, e, 1, y.gw, y.gw, m.xn, m.H, m.rlog, E, E, m.H, W, true, 1, 0, 0, 0, 0, DsMmCfg{8, mma_ksg, 2, 32});
    else ds_rows_run(g, e, 1, y.gw, y.gw, m.xn, m.H, m.rlog, E, E, m.H, W, true);
  }
  void tile_lin(DsLin& l) {
    if (!l.is_mx || l.mx.bits != 8 || l.N % 32 || l.K % 64) return;
    ds_tile_mx8(l.mx.w, l.mx.s, 1, l.N, l.K, 32);
    l.tiled = true;
  }
  MxLinear h8;  // DS_DSPARK_HEAD8: the head's first V' rows as MXFP8 (E4M3 codes, E8M0 scale per 32)

  // An E4M3 code of x (|x| <= 448 after scaling), round to nearest even.
  static uint8_t e4m3(float x) {
    uint8_t sgn = std::signbit(x) ? 0x80 : 0;
    float a = std::fabs(x);
    if (!(a > 0)) return sgn;
    if (a >= 448.f) return sgn | 0x7E;
    int ex;
    std::frexp(a, &ex);  // a = f * 2^ex, f in [0.5, 1)
    int e = ex - 1;      // a in [2^e, 2^(e+1))
    if (e < -6) e = -6;  // subnormals share the step 2^-9
    const float step = std::ldexp(1.f, e - 3);
    float q = std::nearbyint(a / step);  // mantissa steps (8 per binade); FE_TONEAREST: ties to even
    if (q >= 16.f) { e++; q = 8.f; }
    if (e > 8 || (e == 8 && q > 14.f)) return sgn | 0x7E;
    if (e == -6 && q < 8.f) return sgn | (uint8_t)q;  // subnormal
    return sgn | (uint8_t)(((e + 7) << 3) | ((int)q - 8));
  }
  void make_head8(int V) {
    const int H = m.H;
    h8.bits = 8; h8.N = V; h8.K = H;
    h8.w = g.alloc((size_t)V * H);
    h8.s = g.alloc((size_t)V * H / 32);
    const uint16_t* src = m.head.ptr<uint16_t>();
    uint8_t* w = h8.w.ptr<uint8_t>();
    uint8_t* sc = h8.s.ptr<uint8_t>();
    dispatch_apply((size_t)V, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t r) {
      for (int g0 = 0; g0 < H; g0 += 32) {
        float v[32], amax = 0.f;
        for (int k = 0; k < 32; k++) {
          uint32_t b = (uint32_t)src[r * H + g0 + k] << 16;
          memcpy(&v[k], &b, 4);
          amax = std::max(amax, std::fabs(v[k]));
        }
        int sx = amax > 0 ? (int)std::ceil(std::log2(amax / 448.f)) : -127;
        sx = std::max(-127, std::min(127, sx));
        sc[(r * H + g0) / 32] = (uint8_t)(sx + 127);
        const float inv = std::ldexp(1.f, -sx);
        for (int k = 0; k < 32; k++) w[r * H + g0 + k] = e4m3(v[k] * inv);
      }
    });
  }
  static constexpr int kMkP = 512;  // ds_markov_part threadgroups a row
  BufRef mkv, mki;
  FILE* dump = nullptr;  // DS_DSPARK_DUMP: records for tools/ds_dspark_ref.py (int32 header, then the payload)

  DsDraft(Dsv41& m_) : m(m_), g(m_.g) {}

  void load() {
    const json::Value& root = m.ck.config;
    const json::Value& cj = root.has("text_config") ? root["text_config"] : root;
    W = cj.has("dspark_block_size") ? cj["dspark_block_size"].i() : 5;
    noise = cj.has("dspark_noise_token_id") ? cj["dspark_noise_token_id"].i() : 128799;
    R = cj.has("dspark_markov_rank") ? cj["dspark_markov_rank"].i() : 256;
    E = cj.has("dspark_n_routed_experts") ? cj["dspark_n_routed_experts"].i() : 128;
    K = cj.has("dspark_num_experts_per_tok") ? cj["dspark_num_experts_per_tok"].i() : 3;
    int tl[3] = {37, 38, 39};
    if (cj.has("dspark_target_layer_ids"))
      for (int k = 0; k < 3; k++) tl[k] = cj["dspark_target_layer_ids"].a[k].i();
    const std::string P = "language_model.mtp.";
    std::vector<float> fr = ds_rope_freqs(m.c, false);
    freqs = g.alloc(fr.size() * 4);
    memcpy(freqs.ptr<float>(), fr.data(), fr.size() * 4);
    for (int s = 0; s < 3; s++) {
      const std::string p = P + std::to_string(s) + ".";
      Dsv41::Layer& y = S[s];
      const char* hn[3] = {"_fn", "_base", "_scale"};
      for (int i = 0; i < 3; i++) { y.hcA[i] = m.ck.load(g, p + "hc_attn" + hn[i]); y.hcF[i] = m.ck.load(g, p + "hc_ffn" + hn[i]); }
      y.anw = m.ck.load(g, p + "attn_norm.weight"); y.qnw = m.ck.load(g, p + "attn.q_norm.weight");
      y.kvnw = m.ck.load(g, p + "attn.kv_norm.weight"); y.fnw = m.ck.load(g, p + "ffn_norm.weight");
      y.sinks = m.ck.load(g, p + "attn.attn_sink"); y.woa = m.ck.load(g, p + "attn.wo_a.weight");
      y.wqa = ds_load_lin(g, m.ck, p + "attn.wq_a"); y.wqb = ds_load_lin(g, m.ck, p + "attn.wq_b");
      y.wkv = ds_load_lin(g, m.ck, p + "attn.wkv"); y.wob = ds_load_lin(g, m.ck, p + "attn.wo_b");
      y.gw = m.ck.load(g, p + "ffn.gate.weight"); y.gb = m.ck.load(g, p + "ffn.gate.bias");
      y.w1 = load_mx_experts(g, m.ck, p + "ffn.experts.w1", 4);
      y.w3 = load_mx_experts(g, m.ck, p + "ffn.experts.w3", 4);
      y.w2 = load_mx_experts(g, m.ck, p + "ffn.experts.w2", 4);
      y.s1 = ds_load_lin(g, m.ck, p + "ffn.shared_experts.w1"); y.s3 = ds_load_lin(g, m.ck, p + "ffn.shared_experts.w3");
      y.s2 = ds_load_lin(g, m.ck, p + "ffn.shared_experts.w2");
      if (y.w1.E != E) { fprintf(stderr, "dspark: stage %d has %d experts, config %d\n", s, y.w1.E, E); exit(1); }
    }
    main_proj = ds_load_lin(g, m.ck, P + "0.main_proj");
    main_norm = m.ck.load(g, P + "0.main_norm.weight");
    norm2 = m.ck.load(g, P + "2.norm.weight");
    mhead = m.ck.load(g, P + "2.markov_head.head.weight");
    membed = m.ck.load(g, P + "2.markov_head.embed.weight");
    auto B = [&](size_t n) { return g.alloc(std::max<size_t>(n, 16)); };
    dtok = B(64); dpos = B(64); dposm1 = B(64); blist = B(64); bcnt = B(64); anchor_b = B(16); drafts = B(64);
    mkv = B((size_t)W * kMkP * 4); mki = B((size_t)W * kMkP * 4);
    if (R != 256) { fprintf(stderr, "dspark: Markov rank %d (ds_markov_part needs 256)\n", R); exit(1); }
    cand = B((size_t)W * 64 * 4); ccnt = B(64); rowof3 = B((size_t)W * K * 4); ipos = B(kIngestMax * 4);
    tapq = B((size_t)kIngestMax * 3 * m.H * 2); mainx = B((size_t)kIngestMax * m.H * 2);
    for (int i = 0; i < 16; i++) { blist.ptr<int>()[i] = i; bcnt.ptr<int>()[i] = W; }
    for (int b = 0; b < W * K; b++) rowof3.ptr<int>()[b] = b / K;
    m.taps = B((size_t)m.max_rows * 3 * m.H * 2);
    for (int k = 0; k < 3; k++) m.tap_l[k] = tl[k];
    m.taps_on = true;
    if (head8) {
      const int V8 = vocab > 0 && vocab < m.V ? vocab & ~63 : m.V;
      const double t0 = CFAbsoluteTimeGetCurrent();
      make_head8(V8);
      fprintf(stderr, "dspark: MXFP8 head copy, %d rows, %.1f s\n", V8, CFAbsoluteTimeGetCurrent() - t0);
    }
    if (mma) {  // drafter-only weights, repacked in place (wkv stays: ingest reads it through the MLX kernels)
      const double t0 = CFAbsoluteTimeGetCurrent();
      const int Kg = m.NH * m.D / m.c.o_groups;
      for (int st = 0; st < 3; st++) {
        Dsv41::Layer& y = S[st];
        for (DsLin* l : {&y.wqa, &y.wqb, &y.wob, &y.s1, &y.s2, &y.s3}) tile_lin(*l);
        ds_tile_bf16(y.woa, m.c.o_groups, m.c.o_lora, Kg);
        ds_tile_bf16(y.gw, 1, E, m.H);
      }
      woa_tiled = gw_tiled = true;
      if (mmah) {
        xqh = g.alloc((size_t)W * m.H * 2); qnh = g.alloc((size_t)W * m.c.q_lora * 2);
        oah = g.alloc((size_t)W * m.c.o_groups * m.c.o_lora * 2); sah = g.alloc((size_t)W * m.c.moe_inter * 2);
      }
      if (head8 && h8.N % 32 == 0) { ds_tile_mx8(h8.w, h8.s, 1, h8.N, h8.K, 32); h8_tiled = true; }
      fprintf(stderr, "dspark: matmul2d row tiles (DS_DSPARK_MMA), weights tile-major in %.1f s\n", CFAbsoluteTimeGetCurrent() - t0);
    }
    if (m.ced_min > 0) { fprintf(stderr, "dspark: not with DS_CED\n"); exit(1); }
    if (!m.lmqa || W > 8 || W * K > (int)(m.max_rows * m.c.topk)) { fprintf(stderr, "dspark: needs DS_LMQA and W <= 8\n"); exit(1); }
    if (const char* dp = knob::raw(KN::DS_DSPARK_DUMP); dp && *dp) {
      dump = fopen(dp, "wb");
      if (!dump) { fprintf(stderr, "dspark: cannot write %s\n", dp); exit(1); }
    }
    fprintf(stderr, "dspark: 3 stages, block %d, %d experts top-%d, taps at layers %d %d %d\n", W, E, K, tl[0], tl[1], tl[2]);
  }
  void init_seq(DsSeq& s) {
    s.dring.assign(3, BufRef());
    for (auto& b : s.dring) b = g.alloc((size_t)kDsRing * m.D * 2);
  }

  void rope(Enc& e, const BufRef& x, const BufRef& pos, int rows, int heads, int inverse) {
    struct { int heads, D; float scale; int inverse; } a{heads, m.D, 1.f, inverse};
    e.k("ds_rope_p").buf(0, x).buf(1, freqs).buf(2, pos).args(3, a);
    e.threads(MTLSizeMake(32, heads, rows), MTLSizeMake(32, 1, 1));
  }

  // The context keys of n committed positions p0 .. p0+n-1 from target tap rows row0 .. (one command buffer).
  void ingest(DsSeq& s, int row0, int p0, int n) {
    if (n > kIngestMax) { row0 += n - kIngestMax; p0 += n - kIngestMax; n = kIngestMax; }
    if (n <= 0) return;
    for (int i = 0; i < n; i++) ipos.ptr<int>()[i] = p0 + i;
    const int H = m.H, D = m.D;
    if (dump) {  // 'I', p0, n, H; taps bf16 [n, 3, H]
      const int hd[4] = {'I', p0, n, H};
      fwrite(hd, 4, 4, dump);
      fwrite(m.taps.ptr<char>() + (size_t)row0 * 3 * H * 2, 2, (size_t)n * 3 * H, dump);
    }
    id<MTLCommandBuffer> cb = [g.queue commandBuffer];
    Enc e(g, cb);
    encode_ingest(e, s, row0, p0, n);
    e.end();
    m.commit(cb);
  }
  // ingest()'s kernels into the caller's encoder (ipos is written by the host: nothing may be in flight that reads it).
  void encode_ingest(Enc& e, DsSeq& s, int row0, int p0, int n) {
    const int H = m.H, D = m.D;
    for (int i = 0; i < n; i++) ipos.ptr<int>()[i] = p0 + i;
    m.fq8(e, m.taps.at((size_t)row0 * 3 * H * 2), tapq, (size_t)n * 3 * H);
    ds_run_lin(g, e, tapq, main_proj, mainx, n);
    m.norm(e, mainx, main_norm, mainx, n, H);
    m.fq8(e, mainx, mainx, (size_t)n * H);
    for (int st = 0; st < 3; st++) {
      Dsv41::Layer& y = S[st];
      ds_run_lin(g, e, mainx, y.wkv, m.kv, n);
      m.norm(e, m.kv, y.kvnw, m.kv, n, D);
      rope(e, m.kv, ipos, n, 1, 0);
      m.fq8(e, m.kv, m.kv, (size_t)n * D);
      m.ring_write(e, m.kv, p0, n, s.dring[st]);
    }
  }

  // W drafts after `anchor` (the committed-but-unverified token at position P); out[0 .. W-1].
  void draft(DsSeq& s, int anchor, int P, int* out) {
    for (int i = 0; i < W; i++) {
      dtok.ptr<int>()[i] = i == 0 ? anchor : noise;
      dpos.ptr<int>()[i] = P + i;
      dposm1.ptr<int>()[i] = P - 1;
    }
    anchor_b.ptr<int>()[0] = anchor;
    reserve();
    id<MTLCommandBuffer> cb = [g.queue commandBuffer];
    Enc e(g, cb, phases);
    encode_pass(e, s);
    e.end();
    m.commit(cb);
    memcpy(out, drafts.ptr<int>(), (size_t)W * 4);
    if (dump) dump_pass(anchor, P, out);
  }
  // ds-mac (15 Dec): several sequences' passes in ONE command buffer and one wait (batched DSpark rounds: one wait
  // instead of n). Each pass gets its own input / output buffers (the host writes them before the buffer runs), the
  // members are pointed at them while its kernels are encoded, and a barrier separates passes (shared scratch). Each
  // pass's kernels and inputs are draft()'s, so its drafts are the same.
  std::vector<std::array<BufRef, 5>> mslot;  // dtok, dpos, dposm1, anchor_b, drafts per pass
  void draft_many(DsSeq* const* ss, const int* anchors, const int* Ps, int (*out)[8], int n) {
    if (n == 1) { draft(*ss[0], anchors[0], Ps[0], out[0]); return; }
    while ((int)mslot.size() < n) mslot.push_back({g.alloc(64), g.alloc(64), g.alloc(64), g.alloc(16), g.alloc(64)});
    const std::array<BufRef, 5> keep{dtok, dpos, dposm1, anchor_b, drafts};
    reserve();
    id<MTLCommandBuffer> cb = [g.queue commandBuffer];
    Enc e(g, cb, phases);
    for (int j = 0; j < n; j++) {
      auto& sl = mslot[j];
      for (int i = 0; i < W; i++) {
        sl[0].ptr<int>()[i] = i == 0 ? anchors[j] : noise;
        sl[1].ptr<int>()[i] = Ps[j] + i;
        sl[2].ptr<int>()[i] = Ps[j] - 1;
      }
      sl[3].ptr<int>()[0] = anchors[j];
      dtok = sl[0]; dpos = sl[1]; dposm1 = sl[2]; anchor_b = sl[3]; drafts = sl[4];
      if (j > 0) { e.bar(); m.arena_reserve(pass_bytes()); }  // the next pass reuses the scratch after this one
      encode_pass(e, *ss[j]);
    }
    dtok = keep[0]; dpos = keep[1]; dposm1 = keep[2]; anchor_b = keep[3]; drafts = keep[4];
    e.end();
    m.commit(cb);
    for (int j = 0; j < n; j++) memcpy(out[j], mslot[j][4].ptr<int>(), (size_t)W * 4);
  }
  // ds-mac: the target's keep and the drafter's ingest for several sequences after one batched verify step, in one
  // command buffer and one wait (each with its own position buffer; the same kernels as verify_keep + ingest).
  std::vector<BufRef> ipos_slot;
  void keep_ingest_many(DsSeq* const* ss, const int* row0, const int* Ps, const int* keep, int n) {
    while ((int)ipos_slot.size() < n) ipos_slot.push_back(g.alloc(kIngestMax * 4));
    const BufRef ip = ipos;
    id<MTLCommandBuffer> cb = [g.queue commandBuffer];
    Enc e(g, cb);
    for (int j = 0; j < n; j++) m.verify_keep_enc(e, *ss[j], Ps[j], keep[j]);
    for (int j = 0; j < n; j++) {
      int r0 = row0[j], p0 = Ps[j], k = keep[j];
      if (k > kIngestMax) { r0 += k - kIngestMax; p0 += k - kIngestMax; k = kIngestMax; }
      if (k <= 0) continue;
      ipos = ipos_slot[j];
      encode_ingest(e, *ss[j], r0, p0, k);
    }
    ipos = ip;
    e.end();
    m.commit(cb);
  }
  // ds-mac: one-row ingests of several sequences after a plain decode step, in one command buffer and one wait
  void ingest_many(DsSeq* const* ss, const int* row0, const int* Ps, int n) {
    if (n == 1) { ingest(*ss[0], row0[0], Ps[0], 1); return; }
    while ((int)ipos_slot.size() < n) ipos_slot.push_back(g.alloc(kIngestMax * 4));
    const BufRef ip = ipos;
    id<MTLCommandBuffer> cb = [g.queue commandBuffer];
    Enc e(g, cb);
    for (int j = 0; j < n; j++) { ipos = ipos_slot[j]; encode_ingest(e, *ss[j], row0[j], Ps[j], 1); }
    ipos = ip;
    e.end();
    m.commit(cb);
  }
  size_t pass_bytes() const {
    return m.lmqa->plan(W, m.c.window + W).scratch_bytes + 4 * ((size_t)W * (4 * m.H / 512 + 1) * 25 * 4 + 256) + 65536;
  }
  void reserve() { m.arena_reserve(pass_bytes()); }  // between steps: the arena never moves under work in flight

  // DS_EARLY (drafts behind the verify, TF #3404's shape): encoded right behind a DSpark verify of [anchor, d1 .. dk] at
  // P (Dsv41::after_picks): the drafts the verify's picks accept and the bonus (ds_early_accept, the host's rule), the
  // drafter ingest of all k + 1 verify rows at P .. P + k, then the next pass at P + acc + 1 from the bonus. Rows past
  // the accepted ones land at positions >= the next anchor's, which no pass reads before they are ingested again when
  // committed (the ring holds 256 positions, a pass reads the 128 before its anchor). The host reads early_res (the
  // count, the bonus) and checks them against its own; drafts[] then holds the next round's drafts.
  BufRef early_res;
  void encode_chain(Enc& e, DsSeq& s, int P, int k) {
    if (!early_res.buf) early_res = g.alloc(64);
    struct { int k, P, W, noise; } a{k, P, W, noise};
    e.k("ds_early_accept").buf(0, m.tok).buf(1, m.pks).buf(2, dtok).buf(3, dpos).buf(4, dposm1).buf(5, anchor_b)
        .buf(6, early_res).args(7, a);
    e.threads(MTLSizeMake(W, 1, 1), MTLSizeMake(32, 1, 1));
    encode_ingest(e, s, 0, P, k + 1);
    m.arena_reserve(pass_bytes());  // resets the offset only: reserve() before the step made it large enough
    encode_pass(e, s);
  }

  // The pass's kernels: block inputs dtok / dpos / dposm1 / anchor_b already on the GPU; drafts -> drafts[0 .. W-1].
  void encode_pass(Enc& e, DsSeq& s) {
    const int H = m.H, D = m.D, NH = m.NH, I = m.c.moe_inter, RK = W * K;
    const int V = vocab > 0 && vocab < m.V ? vocab & ~63 : m.V;  // DS_DSPARK_VOCAB: a prefix of the head (rows of 64)
    const ops::LmqaPlan lp = m.lmqa->plan(W, m.c.window + W);
    {
      struct { int H; } a{H};
      e.k("ds_embed4").buf(0, dtok).buf(1, m.embed).buf(2, m.st).args(3, a);
      e.threads(MTLSizeMake(H, W, 1), MTLSizeMake(256, 1, 1));
    }
    struct { int I; float lim; } swa{I, m.c.swiglu_limit};
    struct { int H; } ea{H};
    BufRef scr = m.tmp(lp.scratch_bytes);
    // DS_DRAFT_PHASES: independent dispatches between explicit barriers (row-kernel linears only: one dispatch each)
    // (DS_DSPARK_XQMV adds one level: the plan after the router, then gate/up, swiglu, down from the plan)
    const bool ph = phases && e.conc && W <= 8 && m.xqmv_rows <= 0;
    for (int st = 0; st < 3; st++) {
      Dsv41::Layer& y = S[st];
      m.mhc(e, y.hcA, m.mixA, m.mixF, y.anw, m.xn, W, st == 0);
      fqx(e, m.xn, m.xq, xqh, (size_t)W * H);
      if (ph && ds_rows_ok(y.wqa, W) && ds_rows_ok(y.wkv, W) && ds_rows_ok(y.wqb, W)) {
        e.phases_begin();
        dl(e, m.xq, y.wqa, m.qa);
        dl(e, m.xq, y.wkv, m.kv);
        e.bar();
        m.norm(e, m.qa, y.qnw, m.qn, W, m.c.q_lora);
        m.norm(e, m.kv, y.kvnw, m.kv, W, D);
        e.bar();
        fqx(e, m.qn, m.qn, qnh, (size_t)W * m.c.q_lora);
        rope(e, m.kv, dpos, W, 1, 0);
        e.bar();
        dl(e, m.qn, y.wqb, m.q);
        m.fq8(e, m.kv, m.kv, (size_t)W * D);
        e.bar();
        rope(e, m.q, dpos, W, NH, 0);
        e.phases_end();
      } else {
      dl(e, m.xq, y.wqa, m.qa);
      m.norm(e, m.qa, y.qnw, m.qn, W, m.c.q_lora);
      fqx(e, m.qn, m.qn, qnh, (size_t)W * m.c.q_lora);
      dl(e, m.qn, y.wqb, m.q);
      rope(e, m.q, dpos, W, NH, 0);
      dl(e, m.xq, y.wkv, m.kv);
      m.norm(e, m.kv, y.kvnw, m.kv, W, D);
      rope(e, m.kv, dpos, W, 1, 0);
      m.fq8(e, m.kv, m.kv, (size_t)W * D);
      }
      ops::LmqaIO io;
      io.q = m.q; io.q_rs = NH * D; io.q_hs = D;
      io.cache_a = s.dring[st]; io.bt_a = m.bt_ring; io.bs_a = Dsv41::kDsTab;
      io.cache_b = m.kv; io.bt_b = m.bt_iota; io.bs_b = Dsv41::kDsTab;
      io.list = blist; io.count = bcnt; io.list_stride = 0;
      io.row_seq = m.zint; io.row_pos = dposm1;
      io.sinks = y.sinks;
      io.out = m.att; io.o_rs = NH * D; io.o_hs = D;
      io.scratch = scr;
      m.lmqa->encode(e, lp, io);
      rope(e, m.att, dpos, W, NH, 1);
      m.fq8(e, m.att, m.att, (size_t)W * NH * D);
      const int Kg = NH * D / m.c.o_groups;
      if (woa_tiled)
        ds_mm_run(g, e, 1, y.woa, y.woa, m.att, NH * D, m.oa, m.c.o_groups * m.c.o_lora, m.c.o_lora, Kg, W, false,
                  m.c.o_groups, Kg, (long)m.c.o_lora * Kg, 0, m.c.o_lora, DsMmCfg{8, mma_ksg, 2, 32});
      else
        ds_rows_run(g, e, 1, y.woa, y.woa, m.att, NH * D, m.oa, m.c.o_groups * m.c.o_lora, m.c.o_lora, Kg, W, false,
                    m.c.o_groups, Kg, (long)m.c.o_lora * Kg, 0, m.c.o_lora);
      fqx(e, m.oa, m.oa, oah, (size_t)W * m.c.o_groups * m.c.o_lora);
      dl(e, m.oa, y.wob, m.f);
      e.k("ds_hc_expand").buf(0, m.st).buf(1, m.mixA).buf(2, m.f).args(3, ea);
      e.threads(MTLSizeMake(H, W, 1), MTLSizeMake(256, 1, 1));
      // FFN
      m.mhc(e, y.hcF, m.mixF, m.mixA, y.fnw, m.xn, W, false);
      if (ph && ds_rows_ok(y.s1, W) && ds_rows_ok(y.s3, W) && ds_rows_ok(y.s2, W) && y.w1.bits == 4) {
        struct { int E, H, k; float rs; } ra{E, H, K, m.c.routed_scale};
        e.phases_begin();
        gate(e, y);
        fqx(e, m.xn, m.xq, xqh, (size_t)W * H);
        e.bar();
        e.k("ds_router_topk").buf(0, m.rlog).buf(1, y.gb).buf(2, m.ridx).buf(3, m.rw).args(4, ra);
        e.groups(MTLSizeMake(W, 1, 1), MTLSizeMake(32, 1, 1));
        dl(e, m.xq, y.s1, m.sg);
        dl(e, m.xq, y.s3, m.su);
        e.bar();
        if (dxq) {  // router -> plan -> gate/up -> swiglu_w -> fq8 -> down, the shared expert beside it
          BufRef plan = m.tmp(ds_xplan_ints(RK) * 4);
          ds_xplan_run(e, m.ridx, plan, RK);
          e.k("ds_swiglu").buf(0, m.sg).buf(1, m.su).buf(2, m.sa).args(3, swa);
          e.threads(MTLSizeMake(I, W, 1), MTLSizeMake(256, 1, 1));
          e.bar();
          ds_xqmv2_run(e, m.xq, y.w1, y.w3, plan, m.g1, m.u3, RK, K);
          fqx(e, m.sa, m.sa, sah, (size_t)W * I);
          e.bar();
          e.k("ds_swiglu_w").buf(0, m.g1).buf(1, m.u3).buf(2, m.act).buf(3, m.rw).buf(4, m.iota).args(5, swa);
          e.threads(MTLSizeMake(I, RK, 1), MTLSizeMake(256, 1, 1));
          dl(e, m.sa, y.s2, m.so);
          e.bar();
          m.fq8(e, m.act, m.act, (size_t)RK * I);
          e.bar();
          ds_xqmv_run(e, m.act, y.w2, plan, m.dn, RK, 1);
          e.bar();
          struct { int H, k; } cba{H, K};
          e.k("ds_comb_expand").buf(0, m.dn).buf(1, m.iota).buf(2, m.ones).buf(3, m.so).buf(4, m.st).buf(5, m.mixF).args(6, cba);
          e.threads(MTLSizeMake(H, W, 1), MTLSizeMake(256, 1, 1));
          e.phases_end();
          continue;
        }
        mx_gather_qmv(g, e, m.xq, H, y.w1, rowof3, m.ridx, m.g1, RK, m.dummy);
        mx_gather_qmv(g, e, m.xq, H, y.w3, rowof3, m.ridx, m.u3, RK, m.dummy);
        e.k("ds_swiglu").buf(0, m.sg).buf(1, m.su).buf(2, m.sa).args(3, swa);
        e.threads(MTLSizeMake(I, W, 1), MTLSizeMake(256, 1, 1));
        e.bar();
        e.k("ds_swiglu_w").buf(0, m.g1).buf(1, m.u3).buf(2, m.act).buf(3, m.rw).buf(4, m.iota).args(5, swa);
        e.threads(MTLSizeMake(I, RK, 1), MTLSizeMake(256, 1, 1));
        fqx(e, m.sa, m.sa, sah, (size_t)W * I);
        e.bar();
        m.fq8(e, m.act, m.act, (size_t)RK * I);
        dl(e, m.sa, y.s2, m.so);
        e.bar();
        mx_gather_qmv(g, e, m.act, I, y.w2, m.iota, m.ridx, m.dn, RK, m.dummy);
        e.bar();
        struct { int H, k; } cba{H, K};
        e.k("ds_comb_expand").buf(0, m.dn).buf(1, m.iota).buf(2, m.ones).buf(3, m.so).buf(4, m.st).buf(5, m.mixF).args(6, cba);
        e.threads(MTLSizeMake(H, W, 1), MTLSizeMake(256, 1, 1));
        e.phases_end();
        continue;
      }
      gate(e, y);
      struct { int E, H, k; float rs; } ra{E, H, K, m.c.routed_scale};
      e.k("ds_router_topk").buf(0, m.rlog).buf(1, y.gb).buf(2, m.ridx).buf(3, m.rw).args(4, ra);
      e.groups(MTLSizeMake(W, 1, 1), MTLSizeMake(32, 1, 1));
      fqx(e, m.xn, m.xq, xqh, (size_t)W * H);
      BufRef plan;
      if ((m.xqmv_rows > 0 || dxq) && y.w1.bits == 4) {  // each expert once for the block's rows that picked it
        plan = m.tmp(ds_xplan_ints(RK) * 4);
        ds_xplan_run(e, m.ridx, plan, RK);
        ds_xqmv2_run(e, m.xq, y.w1, y.w3, plan, m.g1, m.u3, RK, K);
      } else {
        mx_gather_qmv(g, e, m.xq, H, y.w1, rowof3, m.ridx, m.g1, RK, m.dummy);
        mx_gather_qmv(g, e, m.xq, H, y.w3, rowof3, m.ridx, m.u3, RK, m.dummy);
      }
      e.k("ds_swiglu_w").buf(0, m.g1).buf(1, m.u3).buf(2, m.act).buf(3, m.rw).buf(4, m.iota).args(5, swa);
      e.threads(MTLSizeMake(I, RK, 1), MTLSizeMake(256, 1, 1));
      m.fq8(e, m.act, m.act, (size_t)RK * I);
      if (plan.buf) ds_xqmv_run(e, m.act, y.w2, plan, m.dn, RK, 1);
      else mx_gather_qmv(g, e, m.act, I, y.w2, m.iota, m.ridx, m.dn, RK, m.dummy);
      dl(e, m.xq, y.s1, m.sg);
      dl(e, m.xq, y.s3, m.su);
      e.k("ds_swiglu").buf(0, m.sg).buf(1, m.su).buf(2, m.sa).args(3, swa);
      e.threads(MTLSizeMake(I, W, 1), MTLSizeMake(256, 1, 1));
      fqx(e, m.sa, m.sa, sah, (size_t)W * I);
      dl(e, m.sa, y.s2, m.so);
      struct { int H, k; } cba{H, K};
      e.k("ds_comb_expand").buf(0, m.dn).buf(1, m.iota).buf(2, m.ones).buf(3, m.so).buf(4, m.st).buf(5, m.mixF).args(6, cba);
      e.threads(MTLSizeMake(H, W, 1), MTLSizeMake(256, 1, 1));
    }
    {  // head: collapse with the last FFN pre, mtp.2.norm, the target's head
      struct { int H, first; } ca{H, 0};
      e.k("ds_hc_collapse").buf(0, m.st).buf(1, m.mixF).buf(2, m.x).args(3, ca);
      e.threads(MTLSizeMake(H, W, 1), MTLSizeMake(256, 1, 1));
      m.norm(e, m.x, norm2, m.xn, W, H);
      if (head16) {  // drafter-only: the bf16 GEMM (bf16 logits, widened) instead of the fp32 row kernels at W rows
        ds_gemm_bf16(g, e, m.xn, H, m.head, m.lgb, V, W, V, H);
        struct { int n; float scale; } sa{W * V, 1.f};
        e.k("ds_bf16_to_f32_scaled").buf(0, m.lgb).buf(1, m.lg).args(2, sa);
        e.threads(MTLSizeMake((size_t)W * V, 1, 1), MTLSizeMake(256, 1, 1));
      } else if (head8)
        if (h8_tiled) ds_mm_run(g, e, 0, h8.w, h8.s, m.xn, H, m.lg, V, V, H, W, true, 1, 0, 0, 0, 0, mcfg(false));
        else ds_rows_run(g, e, 0, h8.w, h8.s, m.xn, H, m.lg, V, V, H, W, true);
      else
        ds_rows_run(g, e, 1, m.head, m.head, m.xn, H, m.lg, V, V, H, W, true);
      if (top64 || dump) {  // the top-64 candidates (the old rule's input; the dump's record)
        struct { int G, K, ratio, pos0, cb, cnb, cstride, use_cand; } ta{V, 64, 1, V, 8, 0, 16, 0};
        e.k("ds_topk_sel").buf(0, m.lg).buf(1, m.dummy).buf(2, cand).buf(3, ccnt).args(4, ta);
        e.groups(MTLSizeMake(W, 1, 1), MTLSizeMake(1024, 1, 1));
      }
      if (top64) {
        struct { int V, w, R, K; } mk{V, W, R, 64};
        e.k("ds_markov").buf(0, m.lg).buf(1, cand).buf(2, mhead).buf(3, membed).buf(4, anchor_b).buf(5, drafts).args(6, mk);
        e.groups(MTLSizeMake(1, 1, 1), MTLSizeMake(64, 1, 1));
      } else {  // the whole vocabulary (prefix V): per row, chunk bests then the argmax's final pass into drafts[i]
        const int chunk = (V + kMkP - 1) / kMkP;
        for (int i = 0; i < W; i++) {
          struct { int V, P, chunk, row, fuse; } ma{V, kMkP, chunk, i, mkfuse ? 1 : 0};
          e.k("ds_markov_part").buf(0, m.lg).buf(1, mhead).buf(2, membed).buf(3, anchor_b).buf(4, drafts).buf(5, mkv)
              .buf(6, mki).args(7, ma);
          e.groups(MTLSizeMake(kMkP, 1, 1), MTLSizeMake(256, 1, 1));
          if (mkfuse && i + 1 < W) continue;  // the next row's threadgroups finish this one
          const size_t off = mkfuse ? (size_t)i * kMkP * 4 : 0;
          struct { int V, ld, P, chunk; } fa{V, V, kMkP, chunk};
          e.k("ds_argmax_fin").buf(0, mkv.at(off)).buf(1, mki.at(off)).buf(2, drafts.at((size_t)i * 4)).args(3, fa);
          e.groups(MTLSizeMake(1, 1, 1), MTLSizeMake(32, 1, 1));
        }
      }
    }
  }
  void dump_pass(int anchor, int P, const int* out) {
    const int H = m.H;
    const int V = vocab > 0 && vocab < m.V ? vocab & ~63 : m.V;
    {  // 'D', anchor, P, W, V, H; drafts [W]; candidates [W, 64] (-1 none); their logits f32 [W, 64]; head rows bf16 [W, H]
      const int hd[6] = {'D', anchor, P, W, V, H};
      fwrite(hd, 4, 6, dump);
      fwrite(out, 4, W, dump);
      const int* cd = cand.ptr<int>();
      std::vector<float> cv((size_t)W * 64);
      for (int i = 0; i < W; i++)
        for (int j = 0; j < 64; j++) { const int c = cd[i * 64 + j]; cv[i * 64 + j] = c >= 0 ? m.lg.ptr<float>()[(size_t)i * V + c] : -INFINITY; }
      fwrite(cd, 4, (size_t)W * 64, dump);
      fwrite(cv.data(), 4, cv.size(), dump);
      fwrite(m.xn.ptr<char>(), 2, (size_t)W * H, dump);
      fflush(dump);
    }
  }
};

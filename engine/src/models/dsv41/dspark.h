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
#include <cstring>
#include "../../dsv41_model.h"

// Cost-priced depth (DS_DSPARK_AUTO): k in [0, K] maximising E(k) / T(k), where E(k) = 1 + sum_{j<=k} prod_{i<=j} a_i
// (a_i = observed rate of draft i being accepted given drafts 1..i-1 were, centred on the pooled rate; exponential forgetting) and
// T(k) = the measured mean round time with k drafts (draft pass included for k > 0; seeded from k = 0 plus a per-row
// guess until measured). Rounds that verify k drafts update a_1..a_k only up to the first rejection. Only the number of
// verify rows changes: the output is the target's own greedy tokens whatever k is.
struct DsDepth {
  static constexpr int KM = 8;
  double hit[KM + 1] = {}, tot[KM + 1] = {}, t[KM + 1] = {}, tn[KM + 1] = {};
  int zero_run = 0;  // rounds in a row without drafts
  // 22 Nov, ported from the Inkling lane (its InkDepth, measured on the M6: 16k auto 30.4 -> 32.7, best fixed K
  // 32.6-33.5). Each position's rate is centred on the POOLED per-draft rate (strength 8) instead of a fixed Beta(3, 1):
  // a depth seen only in probes read as 0.61 where fixed-K runs showed 0.9. The pool starts at 0.5.
  double ph = 0, pt = 0;
  double rate(int j) const {
    const double a = (ph + 1) / (pt + 2);
    return (hit[j] + 8 * a) / (tot[j] + 8);
  }
  // Round time with k drafts: measured if this k has been run, else a line a + b k through the measured points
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
  // Every 8th round probes the best k's neighbour (up, then down), so both neighbours' round times are measured rather
  // than extrapolated. After probe_every rounds without drafts, re-probe at 2 drafts (not K: a K-deep probe costs a
  // whole K+1-row verify); the interval doubles (8 .. 64) while re-probes accept less than one draft.
  mutable int nround = 0;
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
    const int phase = nround++ % 16;
    if (phase == 7) return std::min(K, bk + 1);
    if (phase == 15) return std::max(bk > 1 ? 1 : 0, bk - 1);
    return bk;
  }
  void update(int k, int a, double sec) {
    const double f = 0.98;  // forget: ~50 rounds
    for (int j = 1; j <= k; j++) { hit[j] *= f; tot[j] *= f; }
    for (int j = 1; j <= std::min(a + 1, k); j++) { tot[j] += 1; hit[j] += j <= a; }
    if (k) { ph = ph * f + a; pt = pt * f + std::min(a + 1, k); }
    // outlier-robust: a slow round (an Engram miss, a preempting process) moves the estimate by 0.1, a fast one by 0.5
    t[k] = tn[k] > 0 ? (sec < t[k] ? 0.5 * t[k] + 0.5 * sec : 0.9 * t[k] + 0.1 * sec) : sec; tn[k] += 1;
    if (k && zero_run >= probe_every) probe_every = a >= 1 ? 8 : std::min(64, probe_every * 2);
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
    mkv = B(kMkP * 4); mki = B(kMkP * 4);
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
    e.end();
    m.commit(cb);
  }

  // W drafts after `anchor` (the committed-but-unverified token at position P); out[0 .. W-1].
  void draft(DsSeq& s, int anchor, int P, int* out) {
    const int H = m.H, D = m.D, NH = m.NH, I = m.c.moe_inter, RK = W * K;
    const int V = vocab > 0 && vocab < m.V ? vocab & ~63 : m.V;  // DS_DSPARK_VOCAB: a prefix of the head (rows of 64)
    for (int i = 0; i < W; i++) {
      dtok.ptr<int>()[i] = i == 0 ? anchor : noise;
      dpos.ptr<int>()[i] = P + i;
      dposm1.ptr<int>()[i] = P - 1;
    }
    anchor_b.ptr<int>()[0] = anchor;
    const ops::LmqaPlan lp = m.lmqa->plan(W, m.c.window + W);
    m.arena_reserve(lp.scratch_bytes + 4 * ((size_t)W * (4 * H / 512 + 1) * 25 * 4 + 256) + 65536);
    id<MTLCommandBuffer> cb = [g.queue commandBuffer];
    Enc e(g, cb, phases);
    {
      struct { int H; } a{H};
      e.k("ds_embed4").buf(0, dtok).buf(1, m.embed).buf(2, m.st).args(3, a);
      e.threads(MTLSizeMake(H, W, 1), MTLSizeMake(256, 1, 1));
    }
    struct { int I; float lim; } swa{I, m.c.swiglu_limit};
    struct { int H; } ea{H};
    BufRef scr = m.tmp(lp.scratch_bytes);
    // DS_DRAFT_PHASES: independent dispatches between explicit barriers (row-kernel linears only: one dispatch each)
    const bool ph = phases && e.conc && W <= 8 && m.xqmv_rows <= 0 && !dxq;
    for (int st = 0; st < 3; st++) {
      Dsv41::Layer& y = S[st];
      m.mhc(e, y.hcA, m.mixA, m.mixF, y.anw, m.xn, W, st == 0);
      m.fq8(e, m.xn, m.xq, (size_t)W * H);
      if (ph && ds_rows_ok(y.wqa, W) && ds_rows_ok(y.wkv, W) && ds_rows_ok(y.wqb, W)) {
        e.phases_begin();
        ds_run_lin(g, e, m.xq, y.wqa, m.qa, W);
        ds_run_lin(g, e, m.xq, y.wkv, m.kv, W);
        e.bar();
        m.norm(e, m.qa, y.qnw, m.qn, W, m.c.q_lora);
        m.norm(e, m.kv, y.kvnw, m.kv, W, D);
        e.bar();
        m.fq8(e, m.qn, m.qn, (size_t)W * m.c.q_lora);
        rope(e, m.kv, dpos, W, 1, 0);
        e.bar();
        ds_run_lin(g, e, m.qn, y.wqb, m.q, W);
        m.fq8(e, m.kv, m.kv, (size_t)W * D);
        e.bar();
        rope(e, m.q, dpos, W, NH, 0);
        e.phases_end();
      } else {
      ds_run_lin(g, e, m.xq, y.wqa, m.qa, W);
      m.norm(e, m.qa, y.qnw, m.qn, W, m.c.q_lora);
      m.fq8(e, m.qn, m.qn, (size_t)W * m.c.q_lora);
      ds_run_lin(g, e, m.qn, y.wqb, m.q, W);
      rope(e, m.q, dpos, W, NH, 0);
      ds_run_lin(g, e, m.xq, y.wkv, m.kv, W);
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
      ds_rows_run(g, e, 1, y.woa, y.woa, m.att, NH * D, m.oa, m.c.o_groups * m.c.o_lora, m.c.o_lora, Kg, W, false,
                  m.c.o_groups, Kg, (long)m.c.o_lora * Kg, 0, m.c.o_lora);
      m.fq8(e, m.oa, m.oa, (size_t)W * m.c.o_groups * m.c.o_lora);
      ds_run_lin(g, e, m.oa, y.wob, m.f, W);
      e.k("ds_hc_expand").buf(0, m.st).buf(1, m.mixA).buf(2, m.f).args(3, ea);
      e.threads(MTLSizeMake(H, W, 1), MTLSizeMake(256, 1, 1));
      // FFN
      m.mhc(e, y.hcF, m.mixF, m.mixA, y.fnw, m.xn, W, false);
      if (ph && ds_rows_ok(y.s1, W) && ds_rows_ok(y.s3, W) && ds_rows_ok(y.s2, W) && y.w1.bits == 4) {
        struct { int E, H, k; float rs; } ra{E, H, K, m.c.routed_scale};
        e.phases_begin();
        ds_rows_run(g, e, 1, y.gw, y.gw, m.xn, H, m.rlog, E, E, H, W, true);
        m.fq8(e, m.xn, m.xq, (size_t)W * H);
        e.bar();
        e.k("ds_router_topk").buf(0, m.rlog).buf(1, y.gb).buf(2, m.ridx).buf(3, m.rw).args(4, ra);
        e.groups(MTLSizeMake(W, 1, 1), MTLSizeMake(32, 1, 1));
        ds_run_lin(g, e, m.xq, y.s1, m.sg, W);
        ds_run_lin(g, e, m.xq, y.s3, m.su, W);
        e.bar();
        mx_gather_qmv(g, e, m.xq, H, y.w1, rowof3, m.ridx, m.g1, RK, m.dummy);
        mx_gather_qmv(g, e, m.xq, H, y.w3, rowof3, m.ridx, m.u3, RK, m.dummy);
        e.k("ds_swiglu").buf(0, m.sg).buf(1, m.su).buf(2, m.sa).args(3, swa);
        e.threads(MTLSizeMake(I, W, 1), MTLSizeMake(256, 1, 1));
        e.bar();
        e.k("ds_swiglu_w").buf(0, m.g1).buf(1, m.u3).buf(2, m.act).buf(3, m.rw).buf(4, m.iota).args(5, swa);
        e.threads(MTLSizeMake(I, RK, 1), MTLSizeMake(256, 1, 1));
        m.fq8(e, m.sa, m.sa, (size_t)W * I);
        e.bar();
        m.fq8(e, m.act, m.act, (size_t)RK * I);
        ds_run_lin(g, e, m.sa, y.s2, m.so, W);
        e.bar();
        mx_gather_qmv(g, e, m.act, I, y.w2, m.iota, m.ridx, m.dn, RK, m.dummy);
        e.bar();
        struct { int H, k; } cba{H, K};
        e.k("ds_comb_expand").buf(0, m.dn).buf(1, m.iota).buf(2, m.ones).buf(3, m.so).buf(4, m.st).buf(5, m.mixF).args(6, cba);
        e.threads(MTLSizeMake(H, W, 1), MTLSizeMake(256, 1, 1));
        e.phases_end();
        continue;
      }
      ds_rows_run(g, e, 1, y.gw, y.gw, m.xn, H, m.rlog, E, E, H, W, true);
      struct { int E, H, k; float rs; } ra{E, H, K, m.c.routed_scale};
      e.k("ds_router_topk").buf(0, m.rlog).buf(1, y.gb).buf(2, m.ridx).buf(3, m.rw).args(4, ra);
      e.groups(MTLSizeMake(W, 1, 1), MTLSizeMake(32, 1, 1));
      m.fq8(e, m.xn, m.xq, (size_t)W * H);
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
      ds_run_lin(g, e, m.xq, y.s1, m.sg, W);
      ds_run_lin(g, e, m.xq, y.s3, m.su, W);
      e.k("ds_swiglu").buf(0, m.sg).buf(1, m.su).buf(2, m.sa).args(3, swa);
      e.threads(MTLSizeMake(I, W, 1), MTLSizeMake(256, 1, 1));
      m.fq8(e, m.sa, m.sa, (size_t)W * I);
      ds_run_lin(g, e, m.sa, y.s2, m.so, W);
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
        ds_rows_run(g, e, 0, h8.w, h8.s, m.xn, H, m.lg, V, V, H, W, true);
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
          struct { int V, P, chunk, row; } ma{V, kMkP, chunk, i};
          e.k("ds_markov_part").buf(0, m.lg).buf(1, mhead).buf(2, membed).buf(3, anchor_b).buf(4, drafts).buf(5, mkv)
              .buf(6, mki).args(7, ma);
          e.groups(MTLSizeMake(kMkP, 1, 1), MTLSizeMake(256, 1, 1));
          struct { int V, ld, P, chunk; } fa{V, V, kMkP, chunk};
          e.k("ds_argmax_fin").buf(0, mkv).buf(1, mki).buf(2, drafts.at((size_t)i * 4)).args(3, fa);
          e.groups(MTLSizeMake(1, 1, 1), MTLSizeMake(32, 1, 1));
        }
      }
    }
    e.end();
    m.commit(cb);
    memcpy(out, drafts.ptr<int>(), (size_t)W * 4);
    if (dump) {  // 'D', anchor, P, W, V, H; drafts [W]; candidates [W, 64] (-1 none); their logits f32 [W, 64]; head rows bf16 [W, H]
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

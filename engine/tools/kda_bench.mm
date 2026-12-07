// kda_bench: checks and timing of the fused GLM-5.3-Flash KDA decode step (kernels/linear/qmv_fast.metal +
// kernels/recur/kda_decode.metal: stacked in_proj qmv -> kda_step -> o_proj qmv, 3 launches) against an fp64 CPU
// reference and the current chain of glm5f_eng.h (15 launches: q, k, v, f_a, g_a, b qmv; g5s_conv; g5s_conv_tail;
// g5_qk_l2; f_b, g_b (MLX qmm, K = 128); g5_kda_gates; g5s_kda; g5_onorm; o_proj qmv), on synthetic weights at the real
// shapes (64 heads x 128, hidden 4096, fp32 state 64 x 128 x 128 per slot).
//
//   kda_bench [metallib] [--bits 4,8] [--b 1,2,4,8] [--in RPS,NSG] [--out RPS,NSG] [--nsg n] [--iters n] [--no-time]
//             [--no-old] [--sweep] [--seq2]
//
// bits 4 = pipenetwork (every KDA projection 4-bit), 8 = Jundot oQ4e (all 8-bit). B sequences, one decode row each,
// sequence s in slot s at position 1000 + 37 s (--seq2: B / 2 sequences of two rows each, as speculative verify rows).
// Per (bits, B, impl): yn (o_proj input) and out vs the fp64 reference (ulps vs the reference with the model's bf16
// rounding points; max abs / norm-wise relative vs the pure fp64 chain), the new state (max norm-wise relative error per
// head vs the pure chain), the conv tail (must equal the current chain's bytes), det (two runs byte-identical: yn, out,
// state, tail), inv (each sequence's bytes equal the same sequence at B = 8), cold GPU us per layer and launches.
#include "dk_common.h"

constexpr int H = 64, Dh = 128, C = H * Dh, D = 4096, PS = 3 * C + 2 * Dh + H, BMAX = 8;
struct G5Seq { int slot, p0, r0, n; };
struct G5Step { int R, NS, C, H, cap, capP; float eps; };
struct G5Args { int T, D, H, n, stride; float eps; };
struct G5Gemm { int M, N, K, xr; };
struct KdaArgs { int R, NS, PS, pad; float lower, eps; };
struct QmvfArgs { int R, N; };
static const float LOWER = -5.f, EPS = 1e-5f;

struct KData {
  int bits;
  QWt win, wfb, wgb, wo;
  id<MTLBuffer> x, cw, alog, dtb, onw, st0, tail0;
};
static KData make_kdata(int bits) {
  KData d;
  d.bits = bits;
  const float s4 = bits == 4 ? 0.01f : 0.01f * 4.6f / 74.f;
  d.win = make_qw(PS, D, bits, 500 + bits, s4);
  d.wfb = make_qw(C, Dh, bits, 510 + bits, s4);
  d.wgb = make_qw(C, Dh, bits, 520 + bits, s4);
  d.wo = make_qw(D, C, bits, 530 + bits, s4);
  d.x = up(rand_bf16((size_t)BMAX * D, 540));
  d.cw = up(rand_bf16((size_t)3 * C * 4, 541, 0.3f));
  std::vector<float> al(H), dt(C);
  Rng g(542);
  for (auto& v : al) v = std::log(1.f + 15.f * g.u());
  for (auto& v : dt) v = 0.5f * g.g();
  d.alog = up(al);
  d.dtb = up(dt);
  d.onw = up(rand_bf16(Dh, 543, 0.1f, 1.f));
  std::vector<float> st((size_t)BMAX * H * Dh * Dh);
  Rng gs(544);
  for (auto& v : st) v = 0.05f * gs.g();
  d.st0 = up(st);
  d.tail0 = up(rand_bf16((size_t)BMAX * 3 * 3 * C, 545, 2.f));
  return d;
}

// Sequences of one run: B rows; seq2: B / 2 sequences of 2 rows.
struct Seqs { int R, NS; std::vector<G5Seq> sq; std::vector<int> rs, rp; };
static Seqs make_seqs(int B, bool seq2) {
  Seqs s;
  s.R = B;
  s.NS = seq2 ? B / 2 : B;
  const int n = seq2 ? 2 : 1;
  for (int i = 0; i < s.NS; i++) {
    s.sq.push_back({i, 1000 + 37 * i, i * n, n});
    for (int j = 0; j < n; j++) { s.rs.push_back(i); s.rp.push_back(1000 + 37 * i + j); }
  }
  return s;
}

// ---- fp64 reference (pure and with the model's bf16 rounding points), per sequence
struct KRef {
  std::vector<double> yn_x, yn_r, out_x, out_r;  // [R][C], [R][D]
  std::vector<double> st_x, st_r;                 // [NS][H][Dh][Dh]
};
static double sig(double v) { return 1 / (1 + std::exp(-v)); }
static KRef make_kref(const KData& d, const Seqs& S) {
  KRef K;
  const int R = S.R, NS = S.NS;
  K.yn_x.resize((size_t)R * C); K.yn_r.resize(K.yn_x.size());
  K.out_x.resize((size_t)R * D); K.out_r.resize(K.out_x.size());
  K.st_x.resize((size_t)NS * H * Dh * Dh); K.st_r.resize(K.st_x.size());
  std::vector<double> Px((size_t)R * PS), Pr((size_t)R * PS);
  double *PX = Px.data(), *PR = Pr.data();
  const QWt win = d.win, wfb = d.wfb, wgb = d.wgb, wo = d.wo;
  const bf16* xb = P<bf16>(d.x);
  // projections, rows in parallel blocks
  dispatch_apply(R * 64, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t job) {
    const int r = (int)job / 64, part = (int)job % 64;
    std::vector<double> xd(D);
    for (int i = 0; i < D; i++) xd[i] = bf2f(xb[(size_t)r * D + i]);
    for (int n = part; n < PS; n += 64) { PX[(size_t)r * PS + n] = win.dot(n, xd.data()); PR[(size_t)r * PS + n] = bfr(PX[(size_t)r * PS + n]); }
  });
  const bf16* cw = P<bf16>(d.cw);
  const bf16* tail = P<bf16>(d.tail0);
  const float* st0 = P<float>(d.st0);
  const float* alog = P<float>(d.alog);
  const float* dtb = P<float>(d.dtb);
  const bf16* onw = P<bf16>(d.onw);
  double *YX = K.yn_x.data(), *YR = K.yn_r.data(), *SX = K.st_x.data(), *SR = K.st_r.data();
  const G5Seq* sq = S.sq.data();
  dispatch_apply(NS * H, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t job) {
    const int s = (int)job / H, h = (int)job % H;
    const G5Seq q = sq[s];
    for (int pass = 0; pass < 2; pass++) {  // 0 pure, 1 rounded
      const bool rnd = pass == 1;
      const double* Pv = rnd ? PR : PX;
      auto bq = [&](double v) { return rnd ? bfr(v) : v; };
      double* Sm = (rnd ? SR : SX) + ((size_t)s * H + h) * Dh * Dh;
      for (int i = 0; i < Dh * Dh; i++) Sm[i] = st0[((size_t)q.slot * H + h) * Dh * Dh + i];
      for (int i = 0; i < q.n; i++) {
        const int r = q.r0 + i, pos = q.p0 + i;
        double cv[3][Dh];
        for (int p = 0; p < 3; p++)
          for (int dd = 0; dd < Dh; dd++) {
            const int ch = p * C + h * Dh + dd;
            double v = 0;
            for (int j = 0; j < 4; j++) {
              const int pp = pos - 3 + j;
              double xv = 0;
              if (pp >= q.p0) xv = Pv[(size_t)(q.r0 + pp - q.p0) * PS + ch];
              else if (pp >= 0) xv = bf2f(tail[((size_t)q.slot * 3 + (pp - (q.p0 - 3))) * 3 * C + ch]);
              v += bf2f(cw[ch * 4 + j]) * xv;
            }
            const double f = bq(v);
            cv[p][dd] = bq(f * sig(f));
          }
        for (int p = 0; p < 2; p++) {
          double ss = 0;
          for (int dd = 0; dd < Dh; dd++) ss += cv[p][dd] * cv[p][dd];
          const double rr = 1 / std::sqrt(ss + 1e-6) * (p == 0 ? 1 / std::sqrt(128.0) : 1.0);
          for (int dd = 0; dd < Dh; dd++) cv[p][dd] = bq(cv[p][dd] * rr);
        }
        double fa[Dh], ga[Dh], g[Dh], gb[Dh];
        for (int k = 0; k < Dh; k++) { fa[k] = Pv[(size_t)r * PS + 3 * C + k]; ga[k] = Pv[(size_t)r * PS + 3 * C + Dh + k]; }
        for (int dd = 0; dd < Dh; dd++) {
          const double fb = bq(wfb.dot(h * Dh + dd, fa));
          gb[dd] = bq(wgb.dot(h * Dh + dd, ga));
          g[dd] = std::exp(LOWER * sig(std::exp((double)alog[h]) * (fb + dtb[h * Dh + dd])));
        }
        const double beta = bq(sig(Pv[(size_t)r * PS + 3 * C + 2 * Dh + h]));
        double y[Dh];
        for (int dv = 0; dv < Dh; dv++) {
          double* row = Sm + (size_t)dv * Dh;
          double kv = 0;
          for (int k = 0; k < Dh; k++) { row[k] *= g[k]; kv += row[k] * cv[1][k]; }
          const double delta = (cv[2][dv] - kv) * beta;
          double o = 0;
          for (int k = 0; k < Dh; k++) { row[k] += cv[1][k] * delta; o += row[k] * cv[0][k]; }
          y[dv] = bq(o);
        }
        double ss = 0;
        for (int dd = 0; dd < Dh; dd++) ss += y[dd] * y[dd];
        const double rn = 1 / std::sqrt(ss / 128 + EPS);
        for (int dd = 0; dd < Dh; dd++)
          (rnd ? YR : YX)[(size_t)r * C + h * Dh + dd] = bq(bf2f(onw[dd]) * (y[dd] * rn) * sig(gb[dd]));
      }
    }
  });
  double *OX = K.out_x.data(), *OR = K.out_r.data();
  dispatch_apply(R * 16, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t job) {
    const int r = (int)job / 16, part = (int)job % 16;
    for (int n = part; n < D; n += 16) {
      OX[(size_t)r * D + n] = wo.dot(n, YX + (size_t)r * C);
      OR[(size_t)r * D + n] = bfr(wo.dot(n, YR + (size_t)r * C));
    }
  });
  return K;
}

// ---- GPU buffers of one run
struct KBufs {
  id<MTLBuffer> st, tail, sq, rs, rp, P, yn, out;                        // new (P stacked) and shared state
  id<MTLBuffer> qkv, fa, ga, bb, conv, fb, gbuf, gf, beta, yk;            // old
};
static KBufs make_kbufs() {
  KBufs b;
  b.st = mk((size_t)BMAX * H * Dh * Dh * 4);
  b.tail = mk((size_t)BMAX * 3 * 3 * C * 2);
  b.sq = mk(BMAX * sizeof(G5Seq)); b.rs = mk(BMAX * 4); b.rp = mk(BMAX * 4);
  b.P = mk((size_t)BMAX * PS * 2); b.yn = mk((size_t)BMAX * C * 2); b.out = mk((size_t)BMAX * D * 2);
  b.qkv = mk((size_t)3 * BMAX * C * 2); b.fa = mk((size_t)BMAX * Dh * 2); b.ga = mk((size_t)BMAX * Dh * 2);
  b.bb = mk((size_t)BMAX * H * 2); b.conv = mk((size_t)3 * BMAX * C * 2); b.fb = mk((size_t)BMAX * C * 2);
  b.gbuf = mk((size_t)BMAX * C * 2); b.gf = mk((size_t)BMAX * C * 4); b.beta = mk((size_t)BMAX * H * 4);
  b.yk = mk((size_t)BMAX * C * 2);
  return b;
}
static void kreset(const KData& d, KBufs& b, const Seqs& S) {
  memcpy(b.st.contents, d.st0.contents, b.st.length);
  memcpy(b.tail.contents, d.tail0.contents, b.tail.length);
  memcpy(b.sq.contents, S.sq.data(), S.sq.size() * sizeof(G5Seq));
  memcpy(b.rs.contents, S.rs.data(), S.rs.size() * 4);
  memcpy(b.rp.contents, S.rp.data(), S.rp.size() * 4);
  memset(b.yn.contents, 0, b.yn.length); memset(b.out.contents, 0, b.out.length); memset(b.P.contents, 0, b.P.length);
}

struct KShape { int in_r = 2, in_n = 2, out_r = 2, out_n = 2, nsg = 16, rg = 0; };  // rg 0: auto (rows per simdgroup <= 2)
// row groups (Mac Studio M5 Ultra 512 GB sweep, 21 Nov): in_proj 1 up to 2 rows then rows / 2; o_proj one row per simdgroup
static int rgroups(const KShape& s, int mb, bool out = false) { const int g = s.rg ? s.rg : out ? mb : (mb <= 2 ? 1 : mb / 2); return std::min(g, mb); }
static std::string qname(int bits, int K, int r, int n, int mb, int g) {
  char nm[64]; snprintf(nm, sizeof nm, "qmvf%d_k%d_r%d_n%d_b%d%s", bits, K, r, n, mb / g, g > 1 ? ("_g" + std::to_string(g)).c_str() : "");
  return nm;
}
static int maxb(int B) { return B <= 1 ? 1 : B <= 2 ? 2 : B <= 4 ? 4 : 8; }
// parts: 1 in_proj, 2 kda_step, 4 o_proj
static void enc_new(Enc& e, const KData& d, KBufs& b, const Seqs& S, const KShape& s, int parts = 7) {
  const int R = S.R, mb = maxb(R);
  char nm[64];
  if (parts & 1) {
    const int g = rgroups(s, mb);
    const QmvfArgs a{R, PS};
    e.k(qname(d.bits, D, s.in_r, s.in_n, mb, g).c_str()).buf(0, BufRef(d.x)).buf(1, d.win.W()).buf(2, d.win.S()).buf(3, d.win.Z()).buf(4, BufRef(b.P)).args(5, a);
    e.groups(S3((PS + s.in_r * s.in_n - 1) / (s.in_r * s.in_n)), S3(32 * s.in_n * g));
  }
  if (parts & 2) {
    snprintf(nm, sizeof nm, "kda_step%d_n%d", d.bits, s.nsg);
    const KdaArgs a{R, S.NS, PS, 0, LOWER, EPS};
    e.k(nm).buf(0, BufRef(b.P)).buf(1, BufRef(d.cw)).buf(2, BufRef(b.tail)).buf(3, d.wfb.W()).buf(4, d.wfb.S())
        .buf(5, d.wfb.Z()).buf(6, d.wgb.W()).buf(7, d.wgb.S()).buf(8, d.wgb.Z()).buf(9, BufRef(d.alog))
        .buf(10, BufRef(d.dtb)).buf(11, BufRef(d.onw)).buf(12, BufRef(b.st)).buf(13, BufRef(b.sq)).buf(14, BufRef(b.yn))
        .args(15, a);
    e.groups(S3(H, S.NS), S3(32 * s.nsg));
  }
  if (parts & 4) {
    const int g = rgroups(s, mb, true);
    const QmvfArgs a{R, D};
    e.k(qname(d.bits, C, s.out_r, s.out_n, mb, g).c_str()).buf(0, BufRef(b.yn)).buf(1, d.wo.W()).buf(2, d.wo.S()).buf(3, d.wo.Z()).buf(4, BufRef(b.out)).args(5, a);
    e.groups(S3((D + s.out_r * s.out_n - 1) / (s.out_r * s.out_n)), S3(32 * s.out_n * g));
  }
}

// the current chain (glm5f_eng.h's linear-layer branch; m.mm = qmv for K % 512 == 0, else MLX qmm)
static void mm_old(Enc& e, const BufRef& A, const QWt& W, size_t row0, int N, const BufRef& Cb, int M) {
  char nm[48];
  if (W.K % 512 == 0) {
    const int R = M <= 1 ? 1 : 2;
    snprintf(nm, sizeof nm, "qmv%d_r%d_m0", W.bits, R);
    const G5Gemm ga{M, N, W.K, 0};
    e.k(nm).buf(0, A).buf(1, W.W(row0)).buf(2, W.S(row0)).buf(3, W.Z(row0)).buf(4, Cb).args(5, ga);
    e.groups(S3((M + R - 1) / R, (N + 7) / 8), S3(64));
    return;
  }
  snprintf(nm, sizeof nm, "mlx_qmm_b%d_bm32_al%s", W.bits, N % 64 == 0 ? "true" : "false");
  int zero = 0, K = W.K;
  e.k(G->pso_fc(nm, {{40, false}})).buf(0, W.W(row0)).buf(1, W.S(row0)).buf(2, W.Z(row0)).buf(3, A).buf(4, Cb)
      .args(5, K).args(6, N).args(7, M);
  e.args(8, zero).args(11, zero);
  e.groups(S3((N + 63) / 64, (M + 31) / 32), S3(128));
}
static void enc_old(Enc& e, const KData& d, KBufs& b, const Seqs& S) {
  const int R = S.R, NS = S.NS;
  for (int p = 0; p < 3; p++) mm_old(e, BufRef(d.x), d.win, (size_t)p * C, C, BufRef(b.qkv, (size_t)p * R * C * 2), R);
  mm_old(e, BufRef(d.x), d.win, 3 * C, Dh, BufRef(b.fa), R);
  mm_old(e, BufRef(d.x), d.win, 3 * C + Dh, Dh, BufRef(b.ga), R);
  mm_old(e, BufRef(d.x), d.win, 3 * C + 2 * Dh, H, BufRef(b.bb), R);
  const G5Step st{R, NS, C, H, 0, 0, 0};
  e.k("g5s_conv").buf(0, BufRef(b.qkv)).buf(1, BufRef(d.cw)).buf(2, BufRef(b.tail)).buf(3, BufRef(b.conv)).buf(4, BufRef(b.rs))
      .buf(5, BufRef(b.rp)).buf(6, BufRef(b.sq)).args(7, st);
  e.threads(S3(C, R, 3), S3(256));
  e.k("g5s_conv_tail").buf(0, BufRef(b.qkv)).buf(1, BufRef(b.tail)).buf(2, BufRef(b.sq)).args(3, st);
  e.threads(S3(3 * C, NS), S3(256));
  const G5Args ca{R, C, H, 0, 0, 0};
  e.k("g5_qk_l2").buf(0, BufRef(b.conv)).args(1, ca);
  e.groups(S3(H, R, 2), S3(32));
  mm_old(e, BufRef(b.fa), d.wfb, 0, C, BufRef(b.fb), R);
  mm_old(e, BufRef(b.ga), d.wgb, 0, C, BufRef(b.gbuf), R);
  const G5Args ga{R, C, H, 0, 0, LOWER};
  e.k("g5_kda_gates").buf(0, BufRef(b.fb)).buf(1, BufRef(d.alog)).buf(2, BufRef(d.dtb)).buf(3, BufRef(b.gf))
      .buf(4, BufRef(b.bb)).buf(5, BufRef(b.beta)).args(6, ga);
  e.threads(S3(C, R), S3(256));
  e.k("g5s_kda").buf(0, BufRef(b.conv)).buf(1, BufRef(b.gf)).buf(2, BufRef(b.beta)).buf(3, BufRef(b.yk)).buf(4, BufRef(b.st))
      .buf(5, BufRef(b.sq)).args(6, st);
  e.threads(S3(32, Dh, H * NS), S3(32, 4, 1));
  const G5Args na{R, C, H, 0, 0, EPS};
  e.k("g5_onorm").buf(0, BufRef(b.yk)).buf(1, BufRef(b.gbuf)).buf(2, BufRef(d.onw)).buf(3, BufRef(b.yn)).args(4, na);
  e.groups(S3(H, R), S3(32));
  mm_old(e, BufRef(b.yn), d.wo, 0, D, BufRef(b.out), R);
}

// bytes of sequence s after a run: yn and out rows, state, tail
static std::vector<uint8_t> seq_bytes(const KBufs& b, const Seqs& S, int s) {
  std::vector<uint8_t> v;
  auto app = [&](id<MTLBuffer> buf, size_t off, size_t n) { const uint8_t* p = (const uint8_t*)buf.contents + off; v.insert(v.end(), p, p + n); };
  const G5Seq q = S.sq[s];
  app(b.yn, (size_t)q.r0 * C * 2, (size_t)q.n * C * 2);
  app(b.out, (size_t)q.r0 * D * 2, (size_t)q.n * D * 2);
  app(b.st, (size_t)q.slot * H * Dh * Dh * 4, (size_t)H * Dh * Dh * 4);
  app(b.tail, (size_t)q.slot * 9 * C * 2, (size_t)9 * C * 2);
  return v;
}
struct KOut { Err yn, out; double st_rel = 0, st_rel_r = 0; };
static KOut kcompare(const KBufs& b, const KRef& K, const Seqs& S) {
  KOut o;
  for (int r = 0; r < S.R; r++) {
    o.yn.add_row(P<bf16>(b.yn) + (size_t)r * C, &K.yn_x[(size_t)r * C], &K.yn_r[(size_t)r * C], C);
    o.out.add_row(P<bf16>(b.out) + (size_t)r * D, &K.out_x[(size_t)r * D], &K.out_r[(size_t)r * D], D);
  }
  for (int s = 0; s < S.NS; s++)
    for (int h = 0; h < H; h++) {
      const float* g = P<float>(b.st) + ((size_t)S.sq[s].slot * H + h) * Dh * Dh;
      const double* x = &K.st_x[((size_t)s * H + h) * Dh * Dh];
      const double* rr = &K.st_r[((size_t)s * H + h) * Dh * Dh];
      double n1 = 0, n2 = 0, d1 = 0;
      for (int i = 0; i < Dh * Dh; i++) { n1 += (g[i] - x[i]) * (g[i] - x[i]); n2 += (g[i] - rr[i]) * (g[i] - rr[i]); d1 += x[i] * x[i]; }
      o.st_rel = std::max(o.st_rel, std::sqrt(n1 / d1));
      o.st_rel_r = std::max(o.st_rel_r, std::sqrt(n2 / d1));
    }
  return o;
}

int main(int argc, char** argv) {
  @autoreleasepool {
    const char* libpath = "build/decodek.metallib";
    std::vector<int> Bs = {1, 2, 4, 8}, bitsl = {4, 8};
    KShape shp;
    bool timing = true, old = true, sweep = false, seq2 = false;
    for (int i = 1; i < argc; i++) {
      std::string a = argv[i];
      if (a == "--b") Bs = parse_list(argv[++i]);
      else if (a == "--bits") bitsl = parse_list(argv[++i]);
      else if (a == "--in") { auto v = parse_list(argv[++i]); shp.in_r = v[0]; shp.in_n = v[1]; }
      else if (a == "--out") { auto v = parse_list(argv[++i]); shp.out_r = v[0]; shp.out_n = v[1]; }
      else if (a == "--nsg") shp.nsg = atoi(argv[++i]);
      else if (a == "--rg") shp.rg = atoi(argv[++i]);
      else if (a == "--iters") g_iters = atoi(argv[++i]);
      else if (a == "--no-time") timing = false;
      else if (a == "--no-old") old = false;
      else if (a == "--sweep") sweep = true;
      else if (a == "--seq2") seq2 = true;
      else libpath = argv[i];
    }
    G = new Gpu(libpath);
    thr_x = mk(THR); thr_y = mk(THR);
    printf("# kda_bench on %s (%d GPU cores); in_proj %d,%d o_proj %d,%d kda nsg %d%s\n", G->dev.name.UTF8String, G->cores,
           shp.in_r, shp.in_n, shp.out_r, shp.out_n, shp.nsg, seq2 ? "; two rows per sequence" : "");
    std::vector<std::string> fails;
    KBufs b = make_kbufs(), b2 = make_kbufs();
    for (int bits : bitsl) {
      KData d = make_kdata(bits);
      const Seqs S8 = make_seqs(8, seq2);
      fprintf(stderr, "[kda %d-bit] reference...\n", bits);
      const KRef K8 = make_kref(d, S8);
      kreset(d, b, S8);
      run([&](Enc& e) { enc_new(e, d, b, S8, shp); });
      std::vector<std::vector<uint8_t>> seqs8;
      for (int s = 0; s < S8.NS; s++) seqs8.push_back(seq_bytes(b, S8, s));
      if (sweep) {
        printf("\n## KDA %d-bit: kernel shapes (cold us per call; inv = bytes equal the default shape's)\n\n", bits);
        printf("| B | kernel | shape | us cold | inv |\n|---|---|---|---|---|\n");
        const int qs[][2] = {{1, 2}, {2, 1}, {2, 2}, {4, 1}, {4, 2}};
        for (int B : Bs) {
          const Seqs S = make_seqs(B, seq2);
          for (int g : {1, 2, 4, 8}) {
            if (g > maxb(B)) continue;
            for (int part = 1; part <= 4; part *= 4) {
              KShape s = shp; s.rg = g;
              kreset(d, b2, S);
              run([&](Enc& e) { enc_new(e, d, b2, S, s); });
              bool inv = true;
              for (int i = 0; i < S.NS; i++) inv &= seq_bytes(b2, S, i) == seqs8[i];
              const double t = timing ? time_cold([&](Enc& e) { enc_new(e, d, b2, S, s, part); }) : 0;
              printf("| %d | %s | rg %d | %.1f | %s |\n", B, part == 1 ? "in_proj" : "o_proj", g, t, inv ? "yes" : "NO");
              if (!inv) fails.push_back("rg inv");
            }
          }
          for (auto& q : qs) {
            KShape s = shp; s.in_r = q[0]; s.in_n = q[1];
            kreset(d, b2, S);
            run([&](Enc& e) { enc_new(e, d, b2, S, s); });
            bool inv = true;
            for (int i = 0; i < S.NS; i++) inv &= seq_bytes(b2, S, i) == seqs8[i];
            const double t = timing ? time_cold([&](Enc& e) { enc_new(e, d, b2, S, s, 1); }) : 0;
            printf("| %d | in_proj | %d x %d | %.1f | %s |\n", B, q[0], q[1], t, inv ? "yes" : "NO");
            if (!inv) fails.push_back("in shape inv");
          }
          for (int nsg : {8, 16, 32}) {
            KShape s = shp; s.nsg = nsg;
            kreset(d, b2, S);
            run([&](Enc& e) { enc_new(e, d, b2, S, s); });
            bool inv = true;
            for (int i = 0; i < S.NS; i++) inv &= seq_bytes(b2, S, i) == seqs8[i];
            const double t = timing ? time_cold([&](Enc& e) { enc_new(e, d, b2, S, s, 2); }) : 0;
            printf("| %d | kda_step | nsg %d | %.1f | %s |\n", B, nsg, t, inv ? "yes" : "NO");
            if (!inv) fails.push_back("kda nsg inv");
          }
          for (auto& q : qs) {
            KShape s = shp; s.out_r = q[0]; s.out_n = q[1];
            kreset(d, b2, S);
            run([&](Enc& e) { enc_new(e, d, b2, S, s); });
            bool inv = true;
            for (int i = 0; i < S.NS; i++) inv &= seq_bytes(b2, S, i) == seqs8[i];
            const double t = timing ? time_cold([&](Enc& e) { enc_new(e, d, b2, S, s, 4); }) : 0;
            printf("| %d | o_proj | %d x %d | %.1f | %s |\n", B, q[0], q[1], t, inv ? "yes" : "NO");
            if (!inv) fails.push_back("out shape inv");
          }
        }
        continue;
      }
      printf("\n## KDA %d-bit (34 layers)\n\n", bits);
      printf("| B | impl | launches | us cold | in_proj | kda_step | o_proj | yn ulp | yn max rel | out ulp | out max abs | out max rel | state rel (pure / rounded) | tail copy ok | det | inv |\n");
      printf("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|\n");
      for (int B : Bs) {
        if (seq2 && B < 2) continue;
        const Seqs S = make_seqs(B, seq2);
        for (int isold = 1; isold >= 0; isold--) {
          if (isold && !old) continue;
          auto chain = [&](Enc& e, KBufs& bb) { if (isold) enc_old(e, d, bb, S); else enc_new(e, d, bb, S, shp); };
          kreset(d, b, S);
          run([&](Enc& e) { chain(e, b); });
          // reference rows: the same sequences at B = 8 (rows of sequence s are its rows there)
          KRef Kb;
          {
            Kb.yn_x.assign(K8.yn_x.begin(), K8.yn_x.begin() + (size_t)S.R * C);
            Kb.yn_r.assign(K8.yn_r.begin(), K8.yn_r.begin() + (size_t)S.R * C);
            Kb.out_x.assign(K8.out_x.begin(), K8.out_x.begin() + (size_t)S.R * D);
            Kb.out_r.assign(K8.out_r.begin(), K8.out_r.begin() + (size_t)S.R * D);
            Kb.st_x.assign(K8.st_x.begin(), K8.st_x.begin() + (size_t)S.NS * H * Dh * Dh);
            Kb.st_r.assign(K8.st_r.begin(), K8.st_r.begin() + (size_t)S.NS * H * Dh * Dh);
          }
          const KOut o = kcompare(b, Kb, S);
          // conv tail = the last 3 raw inputs (this chain's own projection rows, or the previous tail): copy semantics
          bool tok = true;
          for (int si = 0; si < S.NS; si++) {
            const G5Seq q = S.sq[si];
            for (int j = 0; j < 3; j++)
              for (int ch = 0; ch < 3 * C; ch++) {
                const int pp = q.p0 + q.n - 3 + j;
                bf16 want;
                if (pp >= q.p0) {
                  const int r = q.r0 + pp - q.p0, p = ch / C, c = ch % C;
                  want = isold ? P<bf16>(b.qkv)[(size_t)p * S.R * C + (size_t)r * C + c] : P<bf16>(b.P)[(size_t)r * PS + ch];
                } else {
                  want = P<bf16>(d.tail0)[((size_t)q.slot * 3 + (pp - (q.p0 - 3))) * 3 * C + ch];
                }
                tok &= P<bf16>(b.tail)[((size_t)q.slot * 3 + j) * 3 * C + ch] == want;
              }
          }
          const std::string tail_eq = tok ? "yes" : "NO";
          kreset(d, b2, S);
          run([&](Enc& e) { chain(e, b2); });
          bool det = true;
          for (int s = 0; s < S.NS; s++) det &= seq_bytes(b, S, s) == seq_bytes(b2, S, s);
          std::string inv = "-";
          if (!isold) {
            bool ok = true;
            for (int s = 0; s < S.NS; s++) ok &= seq_bytes(b, S, s) == seqs8[s];
            inv = ok ? "yes" : "NO";
            if (!ok) fails.push_back("kda " + std::to_string(bits) + " B" + std::to_string(B) + " inv");
            if (!det) fails.push_back("kda " + std::to_string(bits) + " B" + std::to_string(B) + " det");
            if (tail_eq == "NO") fails.push_back("kda " + std::to_string(bits) + " B" + std::to_string(B) + " tail");
          }
          double t = 0, t1 = 0, t2 = 0, t3 = 0;
          if (timing) {
            t = time_cold([&](Enc& e) { chain(e, b2); });
            if (!isold) {
              t1 = time_cold([&](Enc& e) { enc_new(e, d, b2, S, shp, 1); });
              t2 = time_cold([&](Enc& e) { enc_new(e, d, b2, S, shp, 2); });
              t3 = time_cold([&](Enc& e) { enc_new(e, d, b2, S, shp, 4); });
            }
          }
          if (timing && !isold && knob::raw(KN::DK_PARTS))  // launch pairs (diagnosing chain vs sum-of-parts)
            for (int pm : {3, 6, 5, 7})
              fprintf(stderr, "kda %d-bit B%d parts %d: %.1f us\n", bits, B, pm, time_cold([&](Enc& e) { enc_new(e, d, b2, S, shp, pm); }));
          auto f1 = [&](double v) { char s[32]; snprintf(s, sizeof s, "%.1f", v); return isold ? std::string("-") : std::string(s); };
          printf("| %d | %s | %d | %.1f | %s | %s | %s | %s | %.2e | %s | %.2e | %.2e | %.1e / %.1e | %s | %s | %s |\n", B,
                 isold ? "old" : "new", isold ? 15 : 3, t, f1(t1).c_str(), f1(t2).c_str(), f1(t3).c_str(), o.yn.ulps().c_str(),
                 o.yn.max_rel, o.out.ulps().c_str(), o.out.max_abs, o.out.max_rel, o.st_rel, o.st_rel_r, tail_eq.c_str(),
                 det ? "yes" : "NO", inv.c_str());
          fflush(stdout);
        }
      }
    }
    printf("\n# %s\n", fails.empty() ? "all new-kernel checks passed (det, inv, tail)" : "FAILURES:");
    for (auto& f : fails) printf("#   %s\n", f.c_str());
    return fails.empty() ? 0 : 2;
  }
}

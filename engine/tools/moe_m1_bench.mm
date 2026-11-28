// moe_m1_bench: checks and timing of the 1..8-row MoE decode kernels (kernels/moe/moe_m1.metal) against an fp64 CPU
// reference and each model's current decode chain, on synthetic weights at the real shapes.
//
//   moe_m1_bench [metallib] [--case g5p,g5j,hy4,q35] [--b 1,2,4,8] [--gu NSG,RPS] [--dn NSG,RPS] [--split S]
//                [--iters n] [--no-time] [--no-old] [--sweep]
//
// Cases (one MoE layer; random x rows, random router -> near-uniform routing):
//   g5p  GLM-5.3-Flash, pipenetwork: 288 experts top-8, 4096 -> 2048 -> 4096, 4-bit; shared expert 4-bit; fp32 router,
//        sigmoid + bias, x 2.5; clamped SwiGLU (10). Old: g5_rlog, g5_rsel, shared MLP (qmv, qmv, g5_swiglu, qmv),
//        g5m_plan, g5m_gu_4_4, g5m_dn_4, g5m_comb, g5_hc_expand (11 launches). New: m1_logits(+route), m1_gu, m1_dn,
//        m1_comb_hcx_g5 (the combine inside the mHC expand that follows anyway).
//   g5j  the same with Jundot oQ4e's 8-bit shared expert.
//   hy4  Hy4-flash: 512 experts top-16 on the 1536-wide latent (stacked gate|up), shared expert 3072 -> 1536 -> 3072;
//        bf16 router, sigmoid + bias, x 3.998. Old: hy_rlog, hy_rsel, shared (qmv4 x 2, hy_swiglu, qmv4), hy_xm_plan,
//        hy_xm_gu, hy_xm_dn, hy_xm_comb. New: m1_logits, m1_gu, m1_dn, m1_comb_hy4 (the latent combine).
//   q35  Qwen3.6-35B-A3B: 256 experts top-8, 2048 -> 512 -> 2048 (stacked), 8-bit router with the shared-gate row,
//        softmax; 8-bit shared expert. Old: moe_router8, moe_plan, moe_gu2, moe_dn2 (combine + residual add inside).
//        New: m1_logits, m1_gu, m1_dn, m1_comb_q35. Also run with the shared expert flipped at load (q35f, W8A8): bits
//        must equal the unflipped run.
// Per (case, B, impl): routing vs fp64 (rows whose picks differ), act / y / out vs the fp64 reference: ulps vs the
// reference with the model's bf16 rounding points (max, share of elements that differ), and max abs / max norm-wise
// relative error vs the pure fp64 chain; "det": two runs byte-identical; "inv": every row's bytes equal the same row
// at B = 8 (and, at B = 1, the replay path's); timing: cold in-stream GPU us per layer, launches, GB/s on the bytes
// read (unique experts + shared + router).
#include "dk_common.h"
#include <tuple>

enum { WT_F32, WT_BF16, WT_Q8 };
enum { ACT_DIV, ACT_MUL };
struct MCase {
  const char* name;
  int D, KI, N, GES, DO, SKI, SN, SDO, E, TOPK, LS, RB, SB, WT;
  bool softmax, hyeps, shgate, stk_r, stk_s;
  int act_r, act_s;
  float rlim, slim, scale;
  int layers;
  int kind;  // 0 GLM, 1 Hy4, 2 Qwen
};
static const float INF = INFINITY;
static const MCase CASES[] = {
    {"g5p", 4096, 4096, 2048, 2048, 4096, 4096, 2048, 4096, 288, 8, 288, 4, 4, WT_F32, false, false, false, false, false,
     ACT_DIV, ACT_DIV, 10.f, 10.f, 2.5f, 42, 0},
    {"g5j", 4096, 4096, 2048, 2048, 4096, 4096, 2048, 4096, 288, 8, 288, 4, 8, WT_F32, false, false, false, false, false,
     ACT_DIV, ACT_DIV, 10.f, 10.f, 2.5f, 42, 0},
    {"hy4", 3072, 1536, 1536, 3072, 1536, 3072, 1536, 3072, 512, 16, 512, 4, 4, WT_BF16, false, true, false, true, false,
     ACT_MUL, ACT_MUL, 10.f, INF, 3.998f, 41, 1},
    {"q35", 2048, 2048, 512, 1024, 2048, 2048, 512, 2048, 256, 8, 257, 4, 8, WT_Q8, true, false, true, true, true, ACT_DIV,
     ACT_DIV, INF, INF, 1.f, 40, 2},
};
constexpr int BMAX = 8, PB = 8;
struct M1Args { int R, umax; float scale, rlim, slim; int pad; };
struct M1Comb { int R, D; };
struct G5Args { int T, D, H, n, stride; float eps; };
struct G5Gemm { int M, N, K, xr; };
struct HyMoe { int R, D, E, K, I, n, pad, pad2; float scale, limit; };
struct HyEw { int R, D, n, stride; float f; };
struct RouterArgs { int N, K, T; };
struct MoePlanArgs { int E, k, stride, T, dedup; };
struct MoeGuArgs { int k, I, K, xr, T; };
struct MoeDnArgs { int k, I, H, xr, assign; };

struct Shape { int gn = 1, gr = 2, dn = 1, dr = 2, split = 2; };
static int maxb(int B) { return B <= 1 ? 1 : B <= 2 ? 2 : B <= 4 ? 4 : 8; }

struct MData {
  const MCase* c;
  QWt gate, up, down, sgate, sup, sdown, sgate_f, sdown_f, rq8;
  id<MTLBuffer> router, bias;
  id<MTLBuffer> x, xs, xr;  // routed input [8][KI], shared input [8][SKI], router input [8][D]
  id<MTLBuffer> X0, post, comb, res0;  // GLM mHC streams / mixes; Qwen residual
  // routed gate / up rows of (expert e, column n)
  size_t grow(int e, int n) const { return (size_t)e * c->GES + n; }
  size_t urow(int e, int n) const { return c->stk_r ? (size_t)e * c->GES + c->N + n : (size_t)e * c->GES + n; }
  const QWt& upq() const { return c->stk_r ? gate : up; }
  size_t sgrow(int n) const { return n; }
  size_t surow(int n) const { return c->stk_s ? (size_t)c->SN + n : n; }
  const QWt& supq() const { return c->stk_s ? sgate : sup; }
  size_t expert_bytes() const {
    const MCase& m = *c;
    auto rb = [](int K, int bits) { return (size_t)K * bits / 8 + (size_t)K / 64 * 4; };
    return 2 * (size_t)m.N * rb(m.KI, m.RB) + (size_t)m.DO * rb(m.N, m.RB);
  }
  size_t shared_bytes() const {
    const MCase& m = *c;
    auto rb = [](int K, int bits) { return (size_t)K * bits / 8 + (size_t)K / 64 * 4; };
    return 2 * (size_t)m.SN * rb(m.SKI, m.SB) + (size_t)m.SDO * rb(m.SN, m.SB);
  }
  size_t router_bytes() const {
    const MCase& m = *c;
    return m.WT == WT_F32 ? (size_t)m.LS * m.D * 4 : m.WT == WT_BF16 ? (size_t)m.LS * m.D * 2 : (size_t)m.LS * (m.D + m.D / 64 * 4);
  }
};

static MData make_data(const MCase& c) {
  MData d;
  d.c = &c;
  const uint64_t s0 = 100 + c.kind * 17 + c.SB;
  auto sc = [](int bits, float base) { return bits == 4 ? base : base * 4.6f / 74.f; };
  if (c.stk_r) {
    d.gate = make_qw((size_t)c.E * c.GES, c.KI, c.RB, s0 + 1, sc(c.RB, 0.01f));
  } else {
    d.gate = make_qw((size_t)c.E * c.N, c.KI, c.RB, s0 + 1, sc(c.RB, 0.01f));
    d.up = make_qw((size_t)c.E * c.N, c.KI, c.RB, s0 + 2, sc(c.RB, 0.01f));
  }
  d.down = make_qw((size_t)c.E * c.DO, c.N, c.RB, s0 + 3, sc(c.RB, 0.005f));
  if (c.stk_s) {
    d.sgate = make_qw((size_t)2 * c.SN, c.SKI, c.SB, s0 + 4, sc(c.SB, 0.01f));
  } else {
    d.sgate = make_qw((size_t)c.SN, c.SKI, c.SB, s0 + 4, sc(c.SB, 0.01f));
    d.sup = make_qw((size_t)c.SN, c.SKI, c.SB, s0 + 5, sc(c.SB, 0.01f));
  }
  d.sdown = make_qw((size_t)c.SDO, c.SN, c.SB, s0 + 6, sc(c.SB, 0.005f));
  if (c.kind == 2) { d.sgate_f = flipped(d.sgate); d.sdown_f = flipped(d.sdown); }
  if (c.WT == WT_F32) {
    std::vector<float> w((size_t)c.LS * c.D);
    Rng g(s0 + 7);
    for (auto& v : w) v = 0.02f * g.g();
    d.router = up(w);
  } else if (c.WT == WT_BF16) {
    d.router = up(rand_bf16((size_t)c.LS * c.D, s0 + 7, 0.02f));
  } else {
    d.rq8 = make_qw(c.LS, c.D, 8, s0 + 7, 0.02f / 74.f * 1.7f);
    d.router = d.rq8.w;
  }
  std::vector<float> bias(c.E);
  Rng gb(s0 + 8);
  for (auto& v : bias) v = 0.1f * gb.g();
  d.bias = up(bias);
  d.xr = up(rand_bf16((size_t)BMAX * c.D, s0 + 9));
  d.x = c.kind == 1 ? up(rand_bf16((size_t)BMAX * c.KI, s0 + 10)) : d.xr;
  d.xs = d.xr;
  d.X0 = up(rand_bf16((size_t)BMAX * 4 * c.D, s0 + 11));
  std::vector<float> post(BMAX * 4), comb(BMAX * 16);
  Rng gp(s0 + 12);
  for (auto& v : post) v = 0.5f + gp.u();
  for (auto& v : comb) v = 0.5f * gp.u();
  d.post = up(post);
  d.comb = up(comb);
  d.res0 = up(rand_bf16((size_t)BMAX * c.D, s0 + 13));
  return d;
}

// ---- fp64 reference for the 8 rows
struct Ref {
  std::vector<int> pick;                       // [8][TOPK]
  std::vector<double> w, sg;                   // [8][TOPK], [8]
  std::vector<double> act_x, act_r, acts_x, acts_r, y_x, y_r, ysh_x, ysh_r, out_x, out_r;
  int out_len = 0;                             // per row
};
static double act_fn(int act, double gd, double ud, double lim, bool rnd) {
  double g = std::min(rnd ? bfr(gd) : gd, lim), u = std::clamp(rnd ? bfr(ud) : ud, -lim, lim);
  if (act == ACT_DIV) {
    const double t = g / (1 + std::exp(-g));
    return rnd ? bfr(bfr(t) * u) : t * u;
  }
  const double t = g * (1 / (1 + std::exp(-g))) * u;
  return rnd ? bfr(t) : t;
}
static Ref make_ref(const MData& d) {
  const MCase& c = *d.c;
  Ref R;
  const int K = c.TOPK;
  R.pick.resize(BMAX * K);
  R.w.resize(BMAX * K);
  R.sg.resize(BMAX);
  const bf16* xr = P<bf16>(d.xr);
  // routing
  for (int r = 0; r < BMAX; r++) {
    std::vector<double> xd(c.D), l(c.LS);
    for (int k = 0; k < c.D; k++) xd[k] = bf2f(xr[r * c.D + k]);
    for (int e = 0; e < c.LS; e++) {
      double a = 0;
      if (c.WT == WT_F32) { const float* w = P<float>(d.router) + (size_t)e * c.D; for (int k = 0; k < c.D; k++) a += w[k] * xd[k]; }
      else if (c.WT == WT_BF16) { const bf16* w = P<bf16>(d.router) + (size_t)e * c.D; for (int k = 0; k < c.D; k++) a += bf2f(w[k]) * xd[k]; }
      else a = d.rq8.dot(e, xd.data());
      l[e] = a;
    }
    std::vector<double> s(c.E), v(c.E);
    if (!c.softmax) {
      for (int e = 0; e < c.E; e++) { s[e] = 1 / (1 + std::exp(-l[e])); v[e] = s[e] + P<float>(d.bias)[e]; }
    } else {
      double mx = -1e300, sum = 0;
      for (int e = 0; e < c.E; e++) mx = std::max(mx, l[e]);
      for (int e = 0; e < c.E; e++) { s[e] = std::exp(l[e] - mx); sum += s[e]; }
      for (int e = 0; e < c.E; e++) { s[e] /= sum; v[e] = s[e]; }
    }
    double tot = 0;
    for (int k = 0; k < K; k++) {
      int be = -1;
      for (int e = 0; e < c.E; e++) if (be < 0 || v[e] > v[be]) be = e;
      R.pick[r * K + k] = be;
      R.w[r * K + k] = s[be];
      tot += s[be];
      v[be] = -1e300;
    }
    for (int k = 0; k < K; k++) R.w[r * K + k] = R.w[r * K + k] / (c.hyeps ? tot + 1e-20 : tot) * (c.softmax ? 1.0 : c.scale);
    R.sg[r] = c.shgate ? 1 / (1 + std::exp(-l[c.E])) : 0;
  }
  // experts
  R.act_x.resize((size_t)BMAX * K * c.N); R.act_r.resize(R.act_x.size());
  R.y_x.resize((size_t)BMAX * K * c.DO); R.y_r.resize(R.y_x.size());
  R.acts_x.resize((size_t)BMAX * c.SN); R.acts_r.resize(R.acts_x.size());
  R.ysh_x.resize((size_t)BMAX * c.SDO); R.ysh_r.resize(R.ysh_x.size());
  const bf16* xp = P<bf16>(d.x);
  const bf16* xsp = P<bf16>(d.xs);
  const QWt UQ = d.upq(), SUQ = d.supq(), GQ = d.gate, DQ = d.down, SGQ = d.sgate, SDQ = d.sdown;
  const MData dd0 = d;
  const int* pick = R.pick.data();
  double *AX = R.act_x.data(), *AR = R.act_r.data(), *YX = R.y_x.data(), *YR = R.y_r.data();
  double *SAX = R.acts_x.data(), *SAR = R.acts_r.data(), *SYX = R.ysh_x.data(), *SYR = R.ysh_r.data();
  dispatch_apply(BMAX * (K + 1), dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t job) {
    const int r = (int)job / (K + 1), k = (int)job % (K + 1);
    if (k < K) {
      const int e = pick[r * K + k];
      std::vector<double> xd(c.KI);
      for (int i = 0; i < c.KI; i++) xd[i] = bf2f(xp[r * c.KI + i]);
      double* ax = AX + ((size_t)r * K + k) * c.N;
      double* ar = AR + ((size_t)r * K + k) * c.N;
      for (int n = 0; n < c.N; n++) {
        const double gd = GQ.dot(dd0.grow(e, n), xd.data()), ud = UQ.dot(dd0.urow(e, n), xd.data());
        ax[n] = act_fn(c.act_r, gd, ud, c.rlim, false);
        ar[n] = act_fn(c.act_r, gd, ud, c.rlim, true);
      }
      double* yx = YX + ((size_t)r * K + k) * c.DO;
      double* yr = YR + ((size_t)r * K + k) * c.DO;
      for (int n = 0; n < c.DO; n++) {
        yx[n] = DQ.dot((size_t)e * c.DO + n, ax);
        yr[n] = bfr(DQ.dot((size_t)e * c.DO + n, ar));
      }
    } else {
      std::vector<double> xd(c.SKI);
      for (int i = 0; i < c.SKI; i++) xd[i] = bf2f(xsp[r * c.SKI + i]);
      double* ax = SAX + (size_t)r * c.SN;
      double* ar = SAR + (size_t)r * c.SN;
      for (int n = 0; n < c.SN; n++) {
        const double gd = SGQ.dot(dd0.sgrow(n), xd.data()), ud = SUQ.dot(dd0.surow(n), xd.data());
        ax[n] = act_fn(c.act_s, gd, ud, c.slim, false);
        ar[n] = act_fn(c.act_s, gd, ud, c.slim, true);
      }
      for (int n = 0; n < c.SDO; n++) {
        SYX[(size_t)r * c.SDO + n] = SDQ.dot(n, ax);
        SYR[(size_t)r * c.SDO + n] = bfr(SDQ.dot(n, ar));
      }
    }
  });
  // combine (+ the next op where it is folded in)
  if (c.kind == 0) {  // GLM: rv = bf16(bf16(sum) + shared); X[i] = bf16(post_i rv + sum_j comb_ji X_j)
    R.out_len = 4 * c.D;
    R.out_x.resize((size_t)BMAX * 4 * c.D); R.out_r.resize(R.out_x.size());
    for (int r = 0; r < BMAX; r++)
      for (int dd = 0; dd < c.D; dd++) {
        double sx = 0, sr = 0;
        for (int k = 0; k < K; k++) {
          sx += R.w[r * K + k] * R.y_x[((size_t)r * K + k) * c.DO + dd];
          sr += R.w[r * K + k] * R.y_r[((size_t)r * K + k) * c.DO + dd];
        }
        const double rvx = sx + R.ysh_x[(size_t)r * c.SDO + dd], rvr = bfr(bfr(sr) + R.ysh_r[(size_t)r * c.SDO + dd]);
        for (int i = 0; i < 4; i++) {
          double vx = P<float>(d.post)[r * 4 + i] * rvx, vr = P<float>(d.post)[r * 4 + i] * rvr;
          for (int j = 0; j < 4; j++) {
            const double xj = bf2f(P<bf16>(d.X0)[((size_t)r * 4 + j) * c.D + dd]), cj = P<float>(d.comb)[r * 16 + j * 4 + i];
            vx += cj * xj;
            vr += cj * xj;
          }
          R.out_x[((size_t)r * 4 + i) * c.D + dd] = vx;
          R.out_r[((size_t)r * 4 + i) * c.D + dd] = bfr(vr);
        }
      }
  } else if (c.kind == 1) {  // Hy4: latent combine bf16(sum)
    R.out_len = c.DO;
    R.out_x.resize((size_t)BMAX * c.DO); R.out_r.resize(R.out_x.size());
    for (int r = 0; r < BMAX; r++)
      for (int dd = 0; dd < c.DO; dd++) {
        double sx = 0, sr = 0;
        for (int k = 0; k < K; k++) {
          sx += R.w[r * K + k] * R.y_x[((size_t)r * K + k) * c.DO + dd];
          sr += R.w[r * K + k] * R.y_r[((size_t)r * K + k) * c.DO + dd];
        }
        R.out_x[(size_t)r * c.DO + dd] = sx;
        R.out_r[(size_t)r * c.DO + dd] = bfr(sr);
      }
  } else {  // Qwen: x + bf16(sum + sg * shared)
    R.out_len = c.D;
    R.out_x.resize((size_t)BMAX * c.D); R.out_r.resize(R.out_x.size());
    for (int r = 0; r < BMAX; r++)
      for (int dd = 0; dd < c.D; dd++) {
        double sx = 0, sr = 0;
        for (int k = 0; k < K; k++) {
          sx += R.w[r * K + k] * R.y_x[((size_t)r * K + k) * c.DO + dd];
          sr += R.w[r * K + k] * R.y_r[((size_t)r * K + k) * c.DO + dd];
        }
        sx += R.sg[r] * R.ysh_x[(size_t)r * c.SDO + dd];
        sr += R.sg[r] * R.ysh_r[(size_t)r * c.SDO + dd];
        const double x0 = bf2f(P<bf16>(d.res0)[(size_t)r * c.D + dd]);
        R.out_x[(size_t)r * c.D + dd] = x0 + sx;
        R.out_r[(size_t)r * c.D + dd] = bfr(x0 + bfr(sr));
      }
  }
  return R;
}

// ---- GPU work buffers (one set per run; outputs read back after)
struct Bufs {
  id<MTLBuffer> logits, plan, ridx, rw, rsg, ctr, act, acts, y, ysh, out, X, res;
  // old chains
  id<MTLBuffer> rlog, oplan, gt, upb, sact, sh, ag, yg, r_, act2;
};
static Bufs make_bufs(const MCase& c) {
  Bufs b;
  const int K = c.TOPK, U = std::min(c.E, BMAX * K);
  b.logits = mk((size_t)BMAX * c.LS * 4);
  b.plan = mk((size_t)(1 + U + U * PB) * 4);
  b.ridx = mk((size_t)BMAX * K * 4); b.rw = mk((size_t)BMAX * K * 4); b.rsg = mk(BMAX * 4);
  b.ctr = mk(16);
  memset(b.ctr.contents, 0, 16);
  b.act = mk((size_t)BMAX * K * c.N * 2); b.acts = mk((size_t)BMAX * c.SN * 2);
  b.y = mk((size_t)BMAX * K * c.DO * 2); b.ysh = mk((size_t)BMAX * c.SDO * 2);
  b.out = mk((size_t)BMAX * c.DO * 2);
  b.X = mk((size_t)BMAX * 4 * c.D * 2);
  b.res = mk((size_t)BMAX * c.D * 2);
  b.rlog = mk((size_t)BMAX * c.LS * 4);
  b.oplan = mk((size_t)(1 + 2 * BMAX * K + BMAX * K * BMAX + 8 * K * 9 + 16) * 4);
  b.gt = mk((size_t)BMAX * c.SN * 2); b.upb = mk((size_t)BMAX * c.SN * 2); b.sact = mk((size_t)BMAX * c.SN * 2);
  b.sh = mk((size_t)BMAX * c.SDO * 2);
  b.ag = mk((size_t)BMAX * K * c.N * 2); b.yg = mk((size_t)BMAX * K * c.DO * 2);
  b.r_ = mk((size_t)BMAX * c.D * 2);
  b.act2 = mk((size_t)BMAX * (K + 1) * c.N * 2);
  return b;
}
static void reset_inputs(const MData& d, Bufs& b) {  // in-place outputs start from the same inputs every run
  const MCase& c = *d.c;
  memcpy(b.X.contents, d.X0.contents, (size_t)BMAX * 4 * c.D * 2);
  memcpy(b.res.contents, d.res0.contents, (size_t)BMAX * c.D * 2);
  memset(b.act.contents, 0, b.act.length); memset(b.y.contents, 0, b.y.length);
  memset(b.acts.contents, 0, b.acts.length); memset(b.ysh.contents, 0, b.ysh.length);
  memset(b.ag.contents, 0, b.ag.length); memset(b.yg.contents, 0, b.yg.length); memset(b.act2.contents, 0, b.act2.length);
}

// ---- new chain
struct NewK { std::string lg, gu, dn; };
// mode 0: plan (record only); 1: pick + replay in gu (simdgroup argmax; 3 launches); 2: m1_route + pick (4 launches);
// 3: pick + rank-form replay by the whole gu threadgroup (3 launches); 4: m1_route2 (rank form) + pick (4 launches)
static int g_pr_nsg = 8;  // mode 3: gu threadgroups of this many simdgroups (the rank replay needs threads); 0: --gu
// 5: mode 3 with one shared slot for every row at B > 1 (refactor P19l: m1_gu ..._prs / m1_dn ..._pks)
static Shape shape_for(int mode, Shape s) { if ((mode == 3 || mode == 5) && g_pr_nsg) s.gn = g_pr_nsg; return s; }
static NewK new_names(const MCase& c, int B, int mode, const Shape& s0, bool flip) {
  const Shape s = shape_for(mode, s0);
  const bool rep = mode != 0;
  const std::string cf = std::string(c.name == std::string("g5p") ? "g5p" : c.name) + (flip ? "f" : "");
  char lg[64], gu[64], dn[64];
  const int mb = rep ? 1 : maxb(B);
  snprintf(lg, sizeof lg, "m1_logits_%s_s%d_b%d", cf.c_str(), s.split, maxb(B));  // mode 0 (plan) has no route since the _r removal
  const bool shr = mode == 5 && B > 1;
  snprintf(gu, sizeof gu, "m1_gu_%s_n%d_r%d_b%d%s", cf.c_str(), s.gn, s.gr, mb, (mode == 2 || mode == 4) ? "_px" : shr ? "_prs" : (mode == 3 || mode == 5) ? "_pr" : rep ? "_pk" : "");
  snprintf(dn, sizeof dn, "m1_dn_%s_n%d_r%d_b%d%s", cf.c_str(), s.dn, s.dr, mb, shr ? "_pks" : rep ? "_pk" : "");
  return {lg, gu, dn};
}
// parts: 1 logits, 2 gu, 4 dn, 8 combine
// parts: 1 logits (+ route launch in mode 2), 2 gu, 4 dn, 8 combine
static void enc_new(Enc& e, const MData& d, Bufs& b, int B, int mode, const Shape& s0, bool flip, int parts = 15) {
  const Shape s = shape_for(mode, s0);
  const bool rep = mode != 0;
  const MCase& c = *d.c;
  const int umax = std::min(c.E, B * c.TOPK);
  const int slots = mode == 5 && B > 1 ? B * c.TOPK + 1 : rep ? B * (c.TOPK + 1) : umax + 1;
  const M1Args a{B, umax, c.scale, c.rlim, c.slim, 0};
  const NewK nk = new_names(c, B, mode, s, flip);
  const QWt& sg = flip ? d.sgate_f : d.sgate;
  const QWt& sd = flip ? d.sdown_f : d.sdown;
  const QWt& su = c.stk_s ? sg : d.sup;
  const QWt& uq = d.upq();
  if (parts & 1) {
    e.k(nk.lg.c_str()).buf(0, BufRef(d.xr)).buf(1, BufRef(d.router))
        .buf(2, BufRef(c.WT == WT_Q8 ? d.rq8.s : d.router)).buf(3, BufRef(c.WT == WT_Q8 ? d.rq8.b : d.router))
        .buf(4, BufRef(b.logits)).buf(5, BufRef(d.bias)).buf(6, BufRef(b.plan)).buf(7, BufRef(b.ridx))
        .buf(8, BufRef(b.rw)).buf(9, BufRef(b.rsg)).buf(10, BufRef(b.ctr)).args(11, a);
    e.groups(S3((c.LS + 8 / s.split - 1) / (8 / s.split)), S3(256));
    if (mode == 2 || mode == 4) {
      char rn[32];
      snprintf(rn, sizeof rn, "m1_route%s_%s%s", mode == 4 ? "2" : "", c.name, flip ? "f" : "");
      e.k(rn).buf(0, BufRef(b.logits)).buf(1, BufRef(d.bias)).buf(2, BufRef(b.ridx)).buf(3, BufRef(b.rw))
          .buf(4, BufRef(b.rsg)).args(5, a);
      e.groups(S3(B), S3(mode == 4 ? 256 : 32));
    }
  }
  if (parts & 2) {
    e.k(nk.gu.c_str()).buf(0, BufRef(d.x)).buf(1, BufRef(d.xs))
        .buf(2, d.gate.W()).buf(3, d.gate.S()).buf(4, d.gate.Z())
        .buf(5, uq.W(c.stk_r ? c.N : 0)).buf(6, uq.S(c.stk_r ? c.N : 0)).buf(7, uq.Z(c.stk_r ? c.N : 0))
        .buf(8, sg.W()).buf(9, sg.S()).buf(10, sg.Z())
        .buf(11, su.W(c.stk_s ? c.SN : 0)).buf(12, su.S(c.stk_s ? c.SN : 0)).buf(13, su.Z(c.stk_s ? c.SN : 0))
        .buf(14, BufRef(b.logits)).buf(15, BufRef(d.bias)).buf(16, BufRef(b.plan)).buf(17, BufRef(b.ridx))
        .buf(18, BufRef(b.rw)).buf(19, BufRef(b.rsg)).buf(20, BufRef(b.act)).buf(21, BufRef(b.acts)).args(22, a);
    const int rows = std::max(c.N, c.SN), per = s.gn * s.gr;
    e.groups(S3((rows + per - 1) / per, slots), S3(32 * s.gn));
  }
  if (parts & 4) {
    e.k(nk.dn.c_str()).buf(0, BufRef(b.act)).buf(1, BufRef(b.acts)).buf(2, d.down.W()).buf(3, d.down.S()).buf(4, d.down.Z())
        .buf(5, sd.W()).buf(6, sd.S()).buf(7, sd.Z()).buf(8, BufRef(b.plan)).buf(9, BufRef(b.ridx))
        .buf(10, BufRef(b.y)).buf(11, BufRef(b.ysh)).args(12, a);
    const int rows = std::max(c.DO, c.SDO), per = s.dn * s.dr;
    e.groups(S3((rows + per - 1) / per, slots), S3(32 * s.dn));
  }
  if (parts & 8) {
    if (c.kind == 0) {
      const M1Comb ca{B, c.D};
      e.k("m1_comb_hcx_g5").buf(0, BufRef(b.X)).buf(1, BufRef(b.y)).buf(2, BufRef(b.ysh)).buf(3, BufRef(b.rw))
          .buf(4, BufRef(d.post)).buf(5, BufRef(d.comb)).args(6, ca);
      e.threads(S3(c.D, B), S3(256));
    } else if (c.kind == 1) {
      const M1Comb ca{B, c.DO};
      e.k("m1_comb_hy4").buf(0, BufRef(b.out)).buf(1, BufRef(b.y)).buf(2, BufRef(b.rw)).args(3, ca);
      e.threads(S3(c.DO, B), S3(256));
    } else {
      const M1Comb ca{B, c.D};
      e.k("m1_comb_q35").buf(0, BufRef(b.res)).buf(1, BufRef(b.y)).buf(2, BufRef(b.ysh)).buf(3, BufRef(b.rw))
          .buf(4, BufRef(b.rsg)).args(5, ca);
      e.threads(S3(c.D, B), S3(256));
    }
  }
}

// ---- the current chains
static void qmv_old(Enc& e, const BufRef& A, const QWt& W, size_t row0, int N, const BufRef& C, int M, int xr = 0) {
  char nm[24];
  const int R = M <= 1 ? 1 : 2;
  snprintf(nm, sizeof nm, "qmv%d_r%d_m0", W.bits, R);
  const G5Gemm ga{M, N, W.K, xr};
  e.k(nm).buf(0, A).buf(1, W.W(row0)).buf(2, W.S(row0)).buf(3, W.Z(row0)).buf(4, C).args(5, ga);
  e.groups(S3((M + R - 1) / R, (N + 7) / 8), S3(64));
}
static int old_launches(const MCase& c) { return c.kind == 0 ? 11 : c.kind == 1 ? 10 : 4; }
static void enc_old(Enc& e, const MData& d, Bufs& b, int B, bool flip) {
  const MCase& c = *d.c;
  const int R = B, K = c.TOPK;
  if (c.kind == 0) {
    const G5Args ra{R, c.D, K, c.E, 0, c.scale};
    e.k("g5_rlog").buf(0, BufRef(d.xr)).buf(1, BufRef(d.router)).buf(2, BufRef(b.rlog)).args(3, ra);
    e.groups(S3((c.E + 7) / 8, R), S3(256));
    e.k("g5_rsel").buf(0, BufRef(b.rlog)).buf(1, BufRef(d.bias)).buf(2, BufRef(b.ridx)).buf(3, BufRef(b.rw)).args(4, ra);
    e.groups(S3(R), S3(32));
    qmv_old(e, BufRef(d.xr), d.sgate, 0, c.SN, BufRef(b.gt), R);
    qmv_old(e, BufRef(d.xr), d.sup, 0, c.SN, BufRef(b.upb), R);
    const G5Args sa{R, c.SN, 0, 0, 0, c.slim};
    e.k("g5_swiglu").buf(0, BufRef(b.gt)).buf(1, BufRef(b.upb)).buf(2, BufRef(b.sact)).args(3, sa);
    e.threads(S3(c.SN, R), S3(256));
    qmv_old(e, BufRef(b.sact), d.sdown, 0, c.SDO, BufRef(b.sh), R);
    const G5Args pa{R, 0, K, c.E, 0, 0};
    e.k("g5m_plan").buf(0, BufRef(b.ridx)).buf(1, BufRef(b.oplan)).args(2, pa);
    e.groups(S3(1), S3(256));
    const G5Args ga{R, c.D, K, c.N, 0, c.rlim};
    e.k("g5m_gu_4_4").buf(0, BufRef(d.x)).buf(1, BufRef(b.oplan)).buf(2, d.gate.W()).buf(3, d.gate.S()).buf(4, d.gate.Z())
        .buf(5, d.up.W()).buf(6, d.up.S()).buf(7, d.up.Z()).buf(8, BufRef(b.ag)).args(9, ga);
    e.groups(S3(c.N / 8, R * K), S3(256));
    const G5Args da{R, c.N, K, c.D, 0, 0};
    e.k("g5m_dn_4").buf(0, BufRef(b.ag)).buf(1, BufRef(b.oplan)).buf(2, d.down.W()).buf(3, d.down.S()).buf(4, d.down.Z())
        .buf(5, BufRef(b.yg)).args(6, da);
    e.groups(S3(c.D / 8, R * K), S3(256));
    const G5Args ca{R, c.D, K, 0, 0, 0};
    e.k("g5m_comb").buf(0, BufRef(b.yg)).buf(1, BufRef(b.rw)).buf(2, BufRef(b.sh)).buf(3, BufRef(b.r_)).args(4, ca);
    e.threads(S3(c.D, R), S3(256));
    const G5Args xa{R, c.D, 0, 0, 0, 0};
    e.k("g5_hc_expand").buf(0, BufRef(b.X)).buf(1, BufRef(b.r_)).buf(2, BufRef(d.post)).buf(3, BufRef(d.comb)).args(4, xa);
    e.threads(S3(c.D, R), S3(256));
  } else if (c.kind == 1) {
    const HyMoe ra{R, c.D, c.E, K, c.N, 0, 0, 0, c.scale, c.rlim};
    e.k("hy_rlog").buf(0, BufRef(d.xr)).buf(1, BufRef(d.router)).buf(2, BufRef(b.rlog)).args(3, ra);
    e.groups(S3((c.E + 7) / 8, R), S3(256));
    e.k("hy_rsel").buf(0, BufRef(b.rlog)).buf(1, BufRef(d.bias)).buf(2, BufRef(b.ridx)).buf(3, BufRef(b.rw)).args(4, ra);
    e.groups(S3(R), S3(256));
    qmv_old(e, BufRef(d.xs), d.sgate, 0, c.SN, BufRef(b.gt), R);
    qmv_old(e, BufRef(d.xs), d.sup, 0, c.SN, BufRef(b.upb), R);
    const HyEw sw{R, c.SN, 0, 0, 0.f};
    e.k("hy_swiglu").buf(0, BufRef(b.gt)).buf(1, BufRef(b.upb)).buf(2, BufRef(b.sact)).args(3, sw);
    e.threads(S3(c.SN, R), S3(256));
    qmv_old(e, BufRef(b.sact), d.sdown, 0, c.SDO, BufRef(b.sh), R);
    const HyMoe a{R, c.KI, c.E, K, c.N, c.DO, 0, 0, c.scale, c.rlim};
    e.k("hy_xm_plan").buf(0, BufRef(b.ridx)).buf(1, BufRef(b.oplan)).args(2, a);
    e.groups(S3(1), S3(256));
    e.k("hy_xm_gu").buf(0, BufRef(d.x)).buf(1, BufRef(b.oplan)).buf(2, d.gate.W()).buf(3, d.gate.S()).buf(4, d.gate.Z())
        .buf(5, BufRef(b.ag)).args(6, a);
    e.groups(S3(c.N / 8, R * K), S3(256));
    e.k("hy_xm_dn").buf(0, BufRef(b.ag)).buf(1, BufRef(b.oplan)).buf(2, d.down.W()).buf(3, d.down.S()).buf(4, d.down.Z())
        .buf(5, BufRef(b.yg)).args(6, a);
    e.groups(S3(c.DO / 8, R * K), S3(256));
    e.k("hy_xm_comb").buf(0, BufRef(b.yg)).buf(1, BufRef(b.rw)).buf(2, BufRef(b.out)).args(3, a);
    e.threads(S3(c.DO, R), S3(256));
  } else {
    const int T = maxb(R);
    char nm[32];
    snprintf(nm, sizeof nm, "moe_router8_t%d", T);
    const RouterArgs r1{c.LS, c.D, R};
    e.k(nm).buf(0, BufRef(d.xr)).buf(1, d.rq8.W()).buf(2, d.rq8.S()).buf(3, d.rq8.Z()).buf(4, BufRef(b.rlog)).args(5, r1);
    e.groups(S3((c.LS + 7) / 8), S3(256));
    const MoePlanArgs pa{c.E, K, c.LS, R, 1};
    e.k("moe_plan").buf(0, BufRef(b.rlog)).buf(1, BufRef(b.ridx)).buf(2, BufRef(b.rw)).buf(3, BufRef(b.rsg))
        .buf(4, BufRef(b.oplan)).args(5, pa);
    e.groups(S3(1), S3(256));
    const QWt& sg = flip ? d.sgate_f : d.sgate;
    const QWt& sd = flip ? d.sdown_f : d.sdown;
    const MoeGuArgs ga{K, c.N, c.KI, flip ? 0x80 : 0, R};
    snprintf(nm, sizeof nm, "moe_gu2_4_%d_t%d", c.SB, T);
    e.k(nm).buf(0, BufRef(d.x)).buf(1, BufRef(b.oplan)).buf(2, d.gate.W()).buf(3, d.gate.S()).buf(4, d.gate.Z())
        .buf(5, sg.W()).buf(6, sg.S()).buf(7, sg.Z()).buf(8, BufRef(b.act2)).args(9, ga);
    e.groups(S3(c.N / 8, R * K + R), S3(256));
    const MoeDnArgs da{K, c.N, c.D, flip ? 0x80 : 0, 0};
    snprintf(nm, sizeof nm, "moe_dn2_4_%d", c.SB);
    e.k(nm).buf(0, BufRef(b.act2)).buf(1, BufRef(b.ridx)).buf(2, BufRef(b.rw)).buf(3, BufRef(b.rsg))
        .buf(4, d.down.W()).buf(5, d.down.S()).buf(6, d.down.Z()).buf(7, sd.W()).buf(8, sd.S()).buf(9, sd.Z())
        .buf(10, BufRef(b.res)).args(11, da);
    e.groups(S3(c.D / 8, R), S3(256));
  }
}

// ---- read back and compare
struct Outcome {
  int pick_bad = 0;
  Err act, y, out, ysh;
  std::vector<int> picks;
};
static Outcome compare(const MData& d, const Ref& R, const Bufs& b, int B, bool old) {
  const MCase& c = *d.c;
  const int K = c.TOPK;
  Outcome o;
  const int* ridx = P<int>(b.ridx);
  o.picks.assign(ridx, ridx + B * K);
  for (int r = 0; r < B; r++) {
    bool ok = true;
    for (int k = 0; k < K; k++) ok &= ridx[r * K + k] == R.pick[r * K + k];
    if (!ok) { o.pick_bad++; continue; }
    // act (routed + shared), y (routed + shared)
    if (!(old && c.kind == 2)) {
      const bf16* ag = P<bf16>(old ? b.ag : b.act);
      for (int k = 0; k < K; k++)
        o.act.add_row(ag + ((size_t)r * K + k) * c.N, &R.act_x[((size_t)r * K + k) * c.N], &R.act_r[((size_t)r * K + k) * c.N], c.N);
      const bf16* yg = P<bf16>(old ? b.yg : b.y);
      for (int k = 0; k < K; k++)
        o.y.add_row(yg + ((size_t)r * K + k) * c.DO, &R.y_x[((size_t)r * K + k) * c.DO], &R.y_r[((size_t)r * K + k) * c.DO], c.DO);
      const bf16* as = P<bf16>(old ? b.sact : b.acts);
      o.act.add_row(as + (size_t)r * c.SN, &R.acts_x[(size_t)r * c.SN], &R.acts_r[(size_t)r * c.SN], c.SN);
      const bf16* ys = P<bf16>(old ? b.sh : b.ysh);
      if (knob::raw(KN::DK_DUMP) && r == 0) {
        const bf16* asp = P<bf16>(old ? b.sact : b.acts);
        std::vector<double> av(c.SN);
        for (int i = 0; i < c.SN; i++) av[i] = bf2f(asp[i]);
        int bad = 0;
        for (int n = 0; n < c.SDO; n++) bad += ys[n] != f2bf((float)d.sdown.dot(n, av.data()));
        fprintf(stderr, "%s: ysh vs fp64 down of its own act: %d of %d differ\n", old ? "old" : "new", bad, c.SDO);
        int dr = 0; double mx = 0;
        for (int i = 0; i < c.SN; i++) { const bf16 rr = f2bf((float)R.acts_r[i]); if (asp[i] != rr) { dr++; mx = std::max(mx, std::fabs(av[i] - bf2f(rr))); if (dr < 4) fprintf(stderr, "  act[%d] gpu %.6g ref_r %.6g ref_x %.6g\n", i, av[i], bf2f(rr), R.acts_x[i]); } }
        fprintf(stderr, "  acts vs ref_r: %d differ, max abs %.3g\n", dr, mx);
        const bf16* xin = P<bf16>(d.xr);
        double s0 = 0; for (int i = 0; i < c.SN; i++) s0 += av[i] * av[i];
        fprintf(stderr, "act rms %.3g x0 %.3g\n", sqrt(s0 / c.SN), bf2f(xin[0]));
        int shown = 0;
        for (int n = 0; n < c.SDO && shown < 6; n++) {
          const bf16 rr = f2bf((float)R.ysh_r[n]);
          if (ys[n] != rr) { fprintf(stderr, "%s ysh[%d] gpu %.6g ref_r %.6g ref_x %.9g\n", old ? "old" : "new", n, bf2f(ys[n]), bf2f(rr), R.ysh_x[n]); shown++; }
        }
      }
      o.ysh.add_row(ys + (size_t)r * c.SDO, &R.ysh_x[(size_t)r * c.SDO], &R.ysh_r[(size_t)r * c.SDO], c.SDO);
    } else {  // old Qwen: act2 [(t * (k + 1) + j) * I], no y
      const bf16* a2 = P<bf16>(b.act2);
      for (int k = 0; k < K; k++)
        o.act.add_row(a2 + ((size_t)r * (K + 1) + k) * c.N, &R.act_x[((size_t)r * K + k) * c.N], &R.act_r[((size_t)r * K + k) * c.N], c.N);
      o.act.add_row(a2 + ((size_t)r * (K + 1) + K) * c.N, &R.acts_x[(size_t)r * c.SN], &R.acts_r[(size_t)r * c.SN], c.SN);
    }
    const bf16* out = c.kind == 0 ? P<bf16>(b.X) + (size_t)r * 4 * c.D : c.kind == 1 ? P<bf16>(b.out) + (size_t)r * c.DO
                                                                                     : P<bf16>(b.res) + (size_t)r * c.D;
    o.out.add_row(out, &R.out_x[(size_t)r * R.out_len], &R.out_r[(size_t)r * R.out_len], R.out_len);
  }
  return o;
}
// bytes of the outputs a run produces (for det / inv): act, acts, y, ysh, out rows of row r
struct RowBytes { std::vector<uint8_t> v; };
static RowBytes row_bytes(const MCase& c, const Bufs& b, int r) {
  RowBytes rb;
  auto app = [&](id<MTLBuffer> buf, size_t off, size_t n) {
    const uint8_t* p = (const uint8_t*)buf.contents + off;
    rb.v.insert(rb.v.end(), p, p + n);
  };
  const int K = c.TOPK;
  app(b.ridx, (size_t)r * K * 4, K * 4);
  app(b.rw, (size_t)r * K * 4, K * 4);
  app(b.act, (size_t)r * K * c.N * 2, (size_t)K * c.N * 2);
  app(b.acts, (size_t)r * c.SN * 2, (size_t)c.SN * 2);
  app(b.y, (size_t)r * K * c.DO * 2, (size_t)K * c.DO * 2);
  app(b.ysh, (size_t)r * c.SDO * 2, (size_t)c.SDO * 2);
  if (c.kind == 0) app(b.X, (size_t)r * 4 * c.D * 2, (size_t)4 * c.D * 2);
  else if (c.kind == 1) app(b.out, (size_t)r * c.DO * 2, (size_t)c.DO * 2);
  else { app(b.res, (size_t)r * c.D * 2, (size_t)c.D * 2); app(b.rsg, (size_t)r * 4, 4); }
  return rb;
}

static double gbps(const MData& d, const Bufs& b, int B, double us, bool new_plan) {
  // unique experts from the routing this run produced
  const MCase& c = *d.c;
  std::vector<int> seen(c.E, 0);
  int u = 0;
  for (int i = 0; i < B * c.TOPK; i++) { const int e = P<int>(b.ridx)[i]; if (!seen[e]++) u++; }
  (void)new_plan;
  const double bytes = (double)u * d.expert_bytes() + d.shared_bytes() + d.router_bytes();
  return bytes / (us * 1e-6) / 1e9;
}

int main(int argc, char** argv) {
  @autoreleasepool {
    const char* libpath = "build/decodek.metallib";
    std::vector<int> Bs = {1, 2, 4, 8};
    std::vector<std::string> only;
    Shape shp;
    bool timing = true, old = true, sweep = false, with_plan = false;
    int smode = 1;  // --sweep-mode 1..4
    for (int i = 1; i < argc; i++) {
      std::string a = argv[i];
      if (a == "--b") Bs = parse_list(argv[++i]);
      else if (a == "--case") only = parse_names(argv[++i]);
      else if (a == "--gu") { auto v = parse_list(argv[++i]); shp.gn = v[0]; shp.gr = v[1]; }
      else if (a == "--dn") { auto v = parse_list(argv[++i]); shp.dn = v[0]; shp.dr = v[1]; }
      else if (a == "--split") shp.split = atoi(argv[++i]);
      else if (a == "--iters") g_iters = atoi(argv[++i]);
      else if (a == "--no-time") timing = false;
      else if (a == "--no-old") old = false;
      else if (a == "--sweep") sweep = true;
      else if (a == "--plan") with_plan = true;
      else if (a == "--sweep-mode") smode = atoi(argv[++i]);
      else if (a == "--gu-nsg-pr") g_pr_nsg = atoi(argv[++i]);
      else libpath = argv[i];
    }
    G = new Gpu(libpath);
    thr_x = mk(THR); thr_y = mk(THR);
    printf("# moe_m1_bench on %s (%d GPU cores, neural accelerators: %s); gu %d,%d dn %d,%d split %d\n",
           G->dev.name.UTF8String, G->cores, G->nax ? "yes" : "no", shp.gn, shp.gr, shp.dn, shp.dr, shp.split);
    std::vector<std::string> fails;
    for (const MCase& c : CASES) {
      if (!only.empty() && std::find(only.begin(), only.end(), c.name) == only.end()) continue;
      MData d = make_data(c);
      fprintf(stderr, "[%s] data ready (%.2f GB experts); reference...\n", c.name, (double)d.expert_bytes() * c.E / 1e9);
      const Ref R = make_ref(d);
      Bufs b = make_bufs(c);
      Bufs b2 = make_bufs(c);
      std::vector<RowBytes> rows8;  // row r's bytes at B = 8 (plan path)
      {
        reset_inputs(d, b);
        run([&](Enc& e) { enc_new(e, d, b, 8, 1, shp, false); });
        for (int r = 0; r < 8; r++) rows8.push_back(row_bytes(c, b, r));
      }
      if (sweep) {  // per-kernel shapes: timing of each kernel alone, and their bits against the default shape
        printf("\n## %s: kernel shapes (cold us per call; inv = bytes equal the default shape's)\n\n", c.name);
        printf("| B | kernel | shape | us cold | inv |\n|---|---|---|---|---|\n");
        const int sh[][2] = {{1, 1}, {1, 2}, {1, 4}, {2, 2}, {4, 2}, {2, 4}, {8, 2}, {4, 1}, {8, 1}};
        for (int B : Bs) {
          for (int split : {1, 2, 4}) {
            Shape s = shp;
            s.split = split;
            reset_inputs(d, b2);
            run([&](Enc& e) { enc_new(e, d, b2, B, smode, s, false); });
            const bool inv = same_bytes(b.logits, b2.logits, 0) && memcmp(P<float>(b2.logits), P<float>(b2.logits), 4) == 0;
            (void)inv;
            const double t = timing ? time_cold([&](Enc& e) { enc_new(e, d, b2, B, smode, s, false, 1); }) : 0;
            printf("| %d | logits+route | split %d | %.1f | - |\n", B, split, t);
          }
          for (auto& g : sh) {
            Shape s = shp;
            s.gn = g[0]; s.gr = g[1];
            reset_inputs(d, b2);
            run([&](Enc& e) { enc_new(e, d, b2, B, smode, s, false); });
            bool inv = true;
            for (int r = 0; r < B; r++) inv &= row_bytes(c, b2, r).v == rows8[r].v;
            const double t = timing ? time_cold([&](Enc& e) { enc_new(e, d, b2, B, smode, s, false, 2); }) : 0;
            printf("| %d | gu | %d x %d | %.1f | %s |\n", B, g[0], g[1], t, inv ? "yes" : "NO");
            if (!inv) fails.push_back(std::string(c.name) + " gu shape inv");
          }
          for (auto& g : sh) {
            Shape s = shp;
            s.dn = g[0]; s.dr = g[1];
            reset_inputs(d, b2);
            run([&](Enc& e) { enc_new(e, d, b2, B, smode, s, false); });
            bool inv = true;
            for (int r = 0; r < B; r++) inv &= row_bytes(c, b2, r).v == rows8[r].v;
            const double t = timing ? time_cold([&](Enc& e) { enc_new(e, d, b2, B, smode, s, false, 4); }) : 0;
            printf("| %d | dn | %d x %d | %.1f | %s |\n", B, g[0], g[1], t, inv ? "yes" : "NO");
            if (!inv) fails.push_back(std::string(c.name) + " dn shape inv");
          }
        }
        continue;
      }
      printf("\n## %s (%d experts top-%d; %d MoE layers)\n\n", c.name, c.E, c.TOPK, c.layers);
      printf("| B | impl | launches | us cold | GB/s | logits | gu | dn | comb | pick rows bad | act ulp | y ulp | ysh ulp | out ulp | out max abs | out max rel | det | inv |\n");
      printf("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|\n");
      for (int B : Bs) {
        // kind: 1 new (pick + replay, 3 launches), 4 new-r (route + pick, 4 launches), 2 new-flip (q35, mode 2),
        // 0 new-plan, 3 old
        std::vector<std::pair<std::string, int>> impls = {{"new", 1}, {"new-r", 4}, {"new-pr", 5}, {"new-rr", 6}, {"new-prs", 7}};
        if (c.kind == 2) impls.push_back({"new-flip", 2});
        if (with_plan) impls.push_back({"new-plan", 0});
        if (old) impls.push_back({"old", 3});
        for (auto& [nm, kind] : impls) {
          const bool flip = kind == 2, isold = kind == 3;
          const int mode = kind == 0 ? 0 : kind == 1 ? 1 : kind == 5 ? 3 : kind == 6 ? 4 : kind == 7 ? 5 : 2;
          auto chain = [&](Enc& e, Bufs& bb) {
            if (isold) enc_old(e, d, bb, B, false);
            else enc_new(e, d, bb, B, mode, shp, flip);
          };
          reset_inputs(d, b);
          run([&](Enc& e) { chain(e, b); });
          Outcome o = compare(d, R, b, B, isold);
          reset_inputs(d, b2);
          run([&](Enc& e) { chain(e, b2); });
          bool det = true;
          if (isold) {
            const size_t K = c.TOPK;
            const std::vector<std::tuple<id<MTLBuffer>, id<MTLBuffer>, size_t>> parts = {
                {b.ridx, b2.ridx, B * K * 4}, {b.rw, b2.rw, B * K * 4}, {b.ag, b2.ag, B * K * c.N * 2},
                {b.yg, b2.yg, B * K * c.DO * 2}, {b.act2, b2.act2, B * (K + 1) * c.N * 2}, {b.sact, b2.sact, (size_t)B * c.SN * 2},
                {b.sh, b2.sh, (size_t)B * c.SDO * 2}, {b.X, b2.X, (size_t)B * 4 * c.D * 2}, {b.out, b2.out, (size_t)B * c.DO * 2},
                {b.res, b2.res, (size_t)B * c.D * 2}};
            for (auto& [p1, p2, n] : parts) det &= same_bytes(p1, p2, n);
          } else {
            for (int r = 0; r < B; r++) det &= row_bytes(c, b, r).v == row_bytes(c, b2, r).v;
          }
          std::string inv = "-";
          if (!isold) {
            bool ok = true;
            for (int r = 0; r < B; r++) ok &= row_bytes(c, b, r).v == rows8[r].v;
            inv = ok ? "yes" : "NO";
            if (!ok) fails.push_back(std::string(c.name) + " B" + std::to_string(B) + " " + nm + " inv");
          }
          if (!det && !isold) fails.push_back(std::string(c.name) + " B" + std::to_string(B) + " " + nm + " det");
          double t = 0, tl = 0, tg = 0, td = 0, tc = 0;
          if (timing) {
            t = time_cold([&](Enc& e) { chain(e, b2); });
            if (!isold) {
              tl = time_cold([&](Enc& e) { enc_new(e, d, b2, B, mode, shp, flip, 1); });
              tg = time_cold([&](Enc& e) { enc_new(e, d, b2, B, mode, shp, flip, 2); });
              td = time_cold([&](Enc& e) { enc_new(e, d, b2, B, mode, shp, flip, 4); });
              tc = time_cold([&](Enc& e) { enc_new(e, d, b2, B, mode, shp, flip, 8); });
            }
          }
          const int launches = isold ? old_launches(c) : (mode == 2 || mode == 4) ? 5 : 4;  // incl. the combine (folded in GLM)
          auto f1 = [](double v) { char s[32]; snprintf(s, sizeof s, "%.1f", v); return std::string(s); };
          printf("| %d | %s | %d | %.1f | %.0f | %s | %s | %s | %s | %d | %s | %s | %s | %s | %.2e | %.2e | %s | %s |\n", B,
                 nm.c_str(), launches, t, t > 0 ? gbps(d, b, B, t, !isold) : 0.0, isold ? "-" : f1(tl).c_str(),
                 isold ? "-" : f1(tg).c_str(), isold ? "-" : f1(td).c_str(), isold ? "-" : f1(tc).c_str(), o.pick_bad,
                 o.act.ulps().c_str(), (isold && c.kind == 2) ? "-" : o.y.ulps().c_str(), (isold && c.kind == 2) ? "-" : o.ysh.ulps().c_str(), o.out.ulps().c_str(),
                 o.out.max_abs, o.out.max_rel, det ? "yes" : "NO", inv.c_str());
          fflush(stdout);
        }
      }
    }
    printf("\n# %s\n", fails.empty() ? "all new-kernel checks passed (det, inv)" : "FAILURES:");
    for (auto& f : fails) printf("#   %s\n", f.c_str());
    return fails.empty() ? 0 : 2;
  }
}

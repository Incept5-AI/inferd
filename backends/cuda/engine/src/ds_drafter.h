// DeepSeek V4.1 (ds_inferd): the scheduler's Drafter over the model's own DSpark drafter (ds_mtp.h, DS_MTP=1 on every
// rank; it lives in DsModel because rank 1 never constructs a Drafter). As Flash-Next's MTP shim: the context is
// ingested inside DsModel::forward and copied by DsModel::copy_slot, so append_context / copy_slot do nothing here.
//
// Depth per request (DS_MTP_AUTO=1, default): the Mac engine's DsDepth mode 3 (the Mac engine,
// engine/src/models/dsv41/dspark.h). Acceptance is measured at full depth on every drafted round: greedy output does
// not depend on k, so once the request's tokens past a round's anchor are known, the number L of that round's W drafts
// that match them is known too; E(k) = 1 + sum_{j<=k} P(L >= j) (forgetting 0.98). Round time T(k): the median of the
// last 9 rounds at exactly k with the same number of decoding sequences, else a prior shape (kShape, measured here on
// 30 Nov: plain 64.6 ms, k1 77.6, k3 92.6, k5 111 at B=1 4k) scaled to the best-measured depth. Pick argmax E(k)/T(k),
// moving only for a 2% better price; a neighbour is probed every 16th round while it is priced within 2%. A step whose
// sequences all chose k = 0 skips the draft pass (every 16th such round of a request drafts anyway, to keep its
// acceptance current). Only the number of verified rows changes: the output is the target's greedy tokens whatever k is.
// Several decoding sequences (DS_MTP_JOINT=1, default; 30 Nov, after served gate 3 lost 6% on prose at N=8): one depth
// for the step, argmax of the summed E_i(k) over the step time measured at (S, k); the prior shape grows with S.
// DS_MTP_AUTO=0: fixed DS_MTP_K drafts a round. DS_MTP_KMAX (default W = 5) caps the depth; block = KMAX + 1.
#pragma once
#include <chrono>
#include <string>
#include <vector>

#include "ds_model.h"
#include "ds_mtp.h"

struct DsDepthTimes {  // round times by depth, for one number of decoding sequences
  static constexpr int KM = 8, NS = 9;
  float ts[KM + 1][NS] = {};
  int tc[KM + 1] = {};
  void add(int k, double sec) { ts[k][tc[k] % NS] = (float)sec, tc[k]++; }
  double tmed(int k) const {
    const int n = std::min(tc[k], NS);
    float v[NS];
    for (int i = 0; i < n; i++) v[i] = ts[k][i];
    std::sort(v, v + n);
    return n & 1 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
  }
};

struct DsDepthReq {  // one request's acceptance and pick (DsDepth mode 3)
  static constexpr int KM = DsDepthTimes::KM;
  static constexpr double kHyst = 0.02, kProbe = 0.02;
  static constexpr double kShape[KM + 1] = {1.000, 1.201, 1.315, 1.433, 1.578, 1.718, 1.86, 2.0, 2.14};
  double cl[KM + 2] = {}, ctot = 0;
  int cur = -1, rounds = 0, dir = -1, nd = 0, zero_rounds = 0;
  struct Note { int at, n; int d[KM]; };
  std::vector<Note> pend;
  std::vector<int> out;  // the request's tokens by position from `base`
  int base = 0;
  void reset(int pos) {
    *this = DsDepthReq();
    base = pos;
  }
  void note(int at, const int* d, int n) {
    Note x{at, std::min(n, KM), {}};
    for (int j = 0; j < x.n; j++) x.d[j] = d[j];
    nd = std::max(nd, x.n);
    pend.push_back(x);
  }
  void resolve() {
    size_t w = 0;
    const int end = base + (int)out.size();
    for (size_t i = 0; i < pend.size(); i++) {
      const Note& x = pend[i];
      int L = 0;
      while (L < x.n && x.at + L < end && out[x.at + L - base] == x.d[L]) L++;
      if (L == x.n || x.at + L < end) {
        for (int j = 0; j <= KM + 1; j++) cl[j] *= 0.98;
        ctot = ctot * 0.98 + 1, cl[L] += 1;
      } else {
        pend[w++] = x;
      }
    }
    pend.resize(w);
  }
  double expect(int k) const {
    double e = 1, ge = ctot;
    for (int j = 1; j <= k; j++) ge -= cl[j - 1], e += ge / ctot;
    return e;
  }
  // prior shape at S decoding sequences: a verify row costs more of a step as S grows (each row adds its own experts).
  // Slope from the logged (S, k) step times (30 Nov session 7: S=16 k0 144 / k2 310 / k3 345 ms, i.e. k3 / k0 = 2.40;
  // 1 + 0.433 x (1 + 0.15 x 15) = 2.41). Only a prior: measured medians replace it after 3 steps at (S, k).
  static double shape(int k, int S) { return 1.0 + (kShape[k] - 1.0) * (1.0 + 0.15 * (std::max(S, 1) - 1)); }
  static double tprice(const DsDepthTimes& t, int k, int S = 1) {
    if (t.tc[k] >= 3) return t.tmed(k);
    int b = -1;
    for (int j = 0; j <= KM; j++)
      if (t.tc[j] >= 3 && (b < 0 || t.tc[j] > t.tc[b])) b = j;
    return b < 0 ? shape(k, S) : t.tmed(b) * shape(k, S) / shape(b, S);
  }
  int choose(int K, int kstart, const DsDepthTimes& t) {
    rounds++;
    if (cur < 0) cur = std::min(kstart, K);
    const int K3 = nd > 0 ? std::min(K, nd) : K;
    if (ctot >= 4) {
      double bv = -1, vc = -1;
      int bk = -1;
      const int c0 = std::min(cur, K3);
      for (int k = 0; k <= K3; k++) {
        const double v = expect(k) / tprice(t, k);
        if (k == c0) vc = v;
        if (v > bv) bv = v, bk = k;
      }
      if (bk >= 0 && (vc < 0 || bv > vc * (1 + kHyst))) cur = bk;
    }
    const int c = std::min(cur, K3);
    if (ctot >= 4 && rounds % 16 == 0) {
      const double vc = expect(c) / tprice(t, c);
      for (int s = 0; s < 2; s++) {
        dir = -dir;
        const int n = c + dir;
        if (n >= 0 && n <= K3 && expect(n) / tprice(t, n) >= vc * (1 - kProbe)) return n;
      }
    }
    return c;
  }
};

struct Drafter {
  int block = 6, max_ctx = 1 << 30, k = 5, kmax = 5, kstart = 3;
  bool autod = true;
  std::vector<int> nd;
  long n_rounds = 0, n_drafted = 0, n_accepted = 0, n_skipped = 0;  // accepted counted at the slot's next round
  long hist[DsDepthTimes::KM + 1] = {};  // depths chosen
  long n_calls = 0;
  DsModel* m = nullptr;
  struct Slot {
    int last_pos = -1, last_k = 0, last_S = 0;
    double last_t = 0;
    bool timed = false;
    std::vector<int> last_d;
    DsDepthReq dep;
  };
  std::vector<Slot> sl;
  std::vector<DsDepthTimes> times;  // by the number of decoding sequences in the step
  // DS_MTP_JOINT (1): with S >= 2 decoding sequences, one depth for the whole step: argmax over k of the summed expected
  // tokens / the step time measured at (S, k) (the step is shared, so per-request picks mis-attribute its time).
  bool joint = true;
  // DS_MTP_PURE (1; ds-conc 15 Dec): round times are recorded only for steps that carried no prefill rows. A step with a
  // prefill chunk (up to PREFILL_BUSY rows) costs about the same at every depth, and those times had priced depth 5 as
  // nearly free at 64 sequences (884 ms for 384 verify rows, where 128 rows cost ~420 ms). Set by the scheduler for the
  // step it just ran; read when the next round is timed. Host-only: depth never changes greedy output.
  bool step_mixed = false;
  const bool pure = env_int("DS_MTP_PURE", 1) != 0;
  struct Joint { int cur = -1, rounds = 0, dir = -1; };
  std::vector<Joint> jt;
  double j_t = 0;
  int j_k = -1, j_S = 0;
  bool j_timed = false;
  std::vector<int> buf;
  static double now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
  }
  void load(const std::string&, DsModel& t, int, int) {
    if (!t.mtp) DIE("DeepSeek: the DSpark drafter is not loaded (DS_MTP=1 on every rank)");
    m = &t;
    const int W = t.mtp->W;
    autod = env_int("DS_MTP_AUTO", 1) != 0;
    kmax = std::max(1, std::min(env_int("DS_MTP_KMAX", W), std::min(W, DsDepthTimes::KM)));
    k = std::max(0, std::min(env_int("DS_MTP_K", kmax), kmax));
    kstart = std::max(0, std::min(env_int("DS_MTP_KSTART", 3), kmax));
    block = kmax + 1;
    sl.assign(t.max_slots + t.n_snap, Slot());
    times.assign(t.max_slots + 1, DsDepthTimes());
    jt.assign(t.max_slots + 1, Joint());
    joint = env_int("DS_MTP_JOINT", 1) != 0;
    fprintf(stderr, "drafter: DSpark (mtp.0-2), block %d; %s\n", W,
            autod ? (std::string(joint ? "one depth a step at S >= 2, else " : "") + "cost-priced depth per request, k <= " + std::to_string(kmax) + ", start " + std::to_string(kstart)).c_str()
                  : ("fixed depth " + std::to_string(k)).c_str());
  }
  void copy_slot(int, int) {}
  void append_context(const int*, const int*, const int*, int) {}
  void draft(const int* slot, const int* pos, const int* bonus, int S, int* out) {
    const int W = m->mtp->W;
    const double t0 = now();
    std::vector<int> ks(S);
    bool any = false;
    const bool jstep = autod && joint && S >= 2;
    const bool clean = !(pure && step_mixed);
    if (jstep && j_timed && j_S == S && j_k >= 0 && clean) times[S].add(j_k, t0 - j_t);  // the last step's time at (S, its k)
    for (int i = 0; i < S; i++) {
      Slot& s = sl[slot[i]];
      const int P = pos[i];
      const bool cont = s.last_pos >= 0 && P > s.last_pos && P <= s.last_pos + s.last_k + 1;
      if (cont) {
        const int a = P - s.last_pos - 1;  // drafts the last round kept
        n_accepted += a;
        DsDepthReq& d = s.dep;
        d.out.resize(s.last_pos + 1 - d.base);  // positions up to the last anchor are known
        for (int j = 0; j < a; j++) d.out.push_back(s.last_d[j]);
        d.out.push_back(bonus[i]);
        d.resolve();
        if (!jstep && s.timed && s.last_S == S && clean) times[S].add(s.last_k, t0 - s.last_t);
      } else {
        s.dep.reset(P);
        s.dep.out.push_back(bonus[i]);
      }
      int kk = !autod ? k : jstep ? 0 : s.dep.choose(kmax, kstart, times[S]);
      ks[i] = kk;
      any = any || kk > 0;
    }
    if (jstep) {  // one depth for the step
      auto E = [&](const DsDepthReq& d, int kk) {
        if (d.ctot >= 4) return d.expect(kk);
        double e = 1, p = 1;  // a request without resolved rounds yet: 0.6 a draft
        for (int j = 1; j <= kk; j++) p *= 0.6, e += p;
        return e;
      };
      Joint& J = jt[S];
      J.rounds++;
      if (J.cur < 0) J.cur = std::min(kstart, kmax);
      std::vector<double> v(kmax + 1);
      double bv = -1;
      int bk = J.cur;
      for (int kk = 0; kk <= kmax; kk++) {
        double tot = 0;
        for (int i = 0; i < S; i++) tot += E(sl[slot[i]].dep, kk);
        v[kk] = tot / DsDepthReq::tprice(times[S], kk, S);
        if (v[kk] > bv) bv = v[kk], bk = kk;
      }
      if (bv > v[J.cur] * (1 + DsDepthReq::kHyst)) J.cur = bk;
      int c = J.cur;
      // DS_MTP_EXPLORE (4): a neighbour of the pick measured fewer than 3 times at this S is run every 4th step, so the
      // measured (S, k) times, not the prior, decide (the prior alone kept code at N=4 shallower than it pays, 30 Nov)
      static const int explore = env_int("DS_MTP_EXPLORE", 4);
      bool explored = false;
      if (explore > 0 && J.rounds % explore == 0)
        for (int t = 0; t < 2 && !explored; t++) {
          const int n = c + (((J.rounds / explore) + t) % 2 ? 1 : -1);
          if (n >= 0 && n <= kmax && times[S].tc[n] < 3) c = n, explored = true;
        }
      if (!explored && J.rounds % 16 == 0)
        for (int t = 0; t < 2; t++) {  // a neighbour priced within 2%, alternating sides
          J.dir = -J.dir;
          const int n = c + J.dir;
          if (n >= 0 && n <= kmax && v[n] >= v[c] * (1 - DsDepthReq::kProbe)) { c = n; break; }
        }
      for (int i = 0; i < S; i++) ks[i] = c;
      any = c > 0;
    }
    // all at depth 0: skip the pass, except now and then so acceptance stays current. One request: its every 16th such
    // round. A joint step (S >= 2): every DS_MTP_PROBE-th step at that S, on the step's own counter (per-request
    // counters out of phase fired a pass over all S sequences on most steps: conc 16k N=32 lost 21%, 30 Nov session 7).
    static const int probe_every = std::max(1, env_int("DS_MTP_PROBE", 32));
    bool probe = false;
    if (!any && jstep) probe = jt[S].rounds % probe_every == 0;
    else if (!any)
      for (int i = 0; i < S; i++) probe = probe || ++sl[slot[i]].dep.zero_rounds % 16 == 0;
    const bool pass = any || probe;
    buf.assign((size_t)S * W, -1);
    if (pass) m->mtp->draft(slot, pos, bonus, S, buf.data());
    else n_skipped++;
    nd.assign(S, 0);
    for (int i = 0; i < S; i++) {
      Slot& s = sl[slot[i]];
      if (pass) s.dep.note(pos[i] + 1, &buf[(size_t)i * W], W);
      nd[i] = ks[i];
      for (int j = 0; j < ks[i]; j++) out[(size_t)i * (block - 1) + j] = buf[(size_t)i * W + j];
      s.last_d.assign(buf.begin() + (size_t)i * W, buf.begin() + (size_t)(i + 1) * W);
      s.last_pos = pos[i], s.last_k = ks[i], s.last_S = S, s.last_t = t0, s.timed = !(probe && !any);
      hist[ks[i]]++;
      n_rounds++, n_drafted += ks[i];
    }
    j_t = t0, j_k = jstep ? ks[0] : -1, j_S = S, j_timed = jstep && !(probe && !any);
    // every 500 steps: the measured round / step times by (S, k) and the depths chosen (the data for tuning the prior)
    if (++n_calls % 500 == 0) {
      std::string o = "drafter: depths chosen";
      for (int j = 0; j <= kmax; j++) o += " " + std::to_string(hist[j]);
      o += "; median ms (rounds) by S, k:";
      for (int sS = 1; sS < (int)times.size(); sS++) {
        const DsDepthTimes& t = times[sS];
        std::string r;
        for (int j = 0; j <= kmax; j++)
          if (t.tc[j]) r += " k" + std::to_string(j) + " " + std::to_string((int)(1e3 * t.tmed(j) + 0.5)) + " (" + std::to_string(t.tc[j]) + ")";
        if (!r.empty()) o += " | S" + std::to_string(sS) + ":" + r;
      }
      fprintf(stderr, "%s\n", o.c_str());
    }
  }
};

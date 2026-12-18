// nc_server (CUDA, DGX Spark; lane nc-spark 18 Dec 2026: a port of the Mac lane's backends/metal/tools/nc_server.mm,
// the same request loop (srv::serve from backends/metal/src/core, host-only C++) over src/nc_model.h).
// Original header: Mistral NemoChonk behind inferd's engine socket protocol (the subset frontend/serve.py uses, through
// srv::serve as ink_server does), lane nemochonk, 17 Dec 2026. Continuous batching: one ragged step per round with
// every decoding request's next token plus prefill chunks up to prefill_rows rows. Prefix resume when a prompt extends a free slot's fed tokens (the GDP
// states cannot rewind, so only an exact prefix of what the slot holds counts).
//   nc_server <model_dir> <socket> [max_running=4] [max_ctx=2048] [prefill_rows=512] [mtp_depth=0]
// max_ctx above 2048 turns on the DSA indexer (top-2048 keys per row).
#include <chrono>
#include <deque>
#include <fstream>
#include <functional>
#include <map>
#include <random>
#include <sstream>
#include <sys/socket.h>
#include <sys/un.h>
#include "../../metal/src/core/config.h"
#include "../../metal/src/core/logits_proc.h"
#include "../../metal/src/core/sampling.h"
#include "../../metal/src/core/srv_proto.h"
#include "../../metal/src/core/server_loop.h"
#include "../src/nc_model.h"

static double gpu_used_gib() { size_t f = 0, t = 0; cudaMemGetInfo(&f, &t); return (t - f) / 1073741824.0; }
static double gpu_total_gib() { size_t f = 0, t = 0; cudaMemGetInfo(&f, &t); return t / 1073741824.0; }
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static int argmax_row(const float* x) {
  int a = 0;
  for (int i = 1; i < 262144; i++) if (x[i] > x[a]) a = i;
  return a;
}
static const srv::Dialect kNc{"nc_server", false, false, true, 1, true, 256, true};

struct Req : srv::Stream {
  std::vector<int> fed;
  int slot = -1, next = -1;
  bool decoding = false;
  double t_arrive = 0, t_first = 0, t_pf = 0;
  int n_dec = 0;
  double t_dec = 0;
  std::vector<int> eix;  // images: eix[pos] = the embeds row of prompt position pos (-1: text); empty without images
  int d0 = -1;  // MTP: the drafter's next first draft (from its last catch-up pass), -1 none
  int cycles = 0, emitted = 0;
  std::vector<int> reach = std::vector<int>(4), acc = std::vector<int>(4);
  double t_draft = 0, t_verify = 0;
};
// toks: what the slot's live state holds; snap / snapst: the state at the last prompt's end (a follow-up turn whose
// template re-renders the reply differently from the generated tokens resumes there)
struct Slot { long long owner = -1; std::vector<int> toks, snap; std::vector<char> snapst; double used = 0; };

int main(int argc, char** argv) {
  knob::init(argc, argv, "nc_server");
  if (argc < 3) { fprintf(stderr, "usage: nc_server <model_dir> <socket> [max_running] [max_ctx] [prefill_rows]\n"); return 1; }
  const int max_running = argc > 3 ? atoi(argv[3]) : 4, max_ctx = argc > 4 ? atoi(argv[4]) : 2048;
  const int pf_rows = argc > 5 ? atoi(argv[5]) : 512;
  // MTP drafting (lane nemochonk, 17 Dec): depth 1..3 with the checkpoint's MTP head, single user only (max_running 1),
  // greedy requests without logits processing; verify in one step, GDP state rollback from the verify tapes.
  const int mtp_k = argc > 6 ? atoi(argv[6]) : 0;
  if (mtp_k && max_running != 1) { fprintf(stderr, "nc_server: MTP drafting needs max_running 1 (single user)\n"); return 1; }
  if (mtp_k < 0 || mtp_k > 3) { fprintf(stderr, "nc_server: MTP depth 1..3\n"); return 1; }
  {
    const double t0 = now();
    std::ifstream pf(std::string(argv[1]) + "/params.json");
    if (!pf) { fprintf(stderr, "nc_server: no params.json in %s\n", argv[1]); return 1; }
    std::stringstream ps; ps << pf.rdbuf();
    const std::string ptxt = ps.str();
    const JVal params = JParse(ptxt).parse();
    const int cap = (max_ctx + 31) / 32 * 32;
    const int nslot = max_running;
    nc::Model m(argv[1], params, pf_rows + max_running, nslot, cap, std::max(max_running, mtp_k + 1), mtp_k > 0);
    if (mtp_k) { m.enable_spec(mtp_k + 1); fprintf(stderr, "nc_server: MTP drafter on, depth %d (greedy requests)\n", mtp_k); }
    fprintf(stderr, "nc_server: loaded %.1f GiB in %.0f s; %d slots x %d tokens, %d prefill rows a step; %.1f GiB device memory in use (of %.1f; unified)%s\n",
            m.weight_bytes / 1073741824.0, now() - t0, nslot, cap, pf_rows, gpu_used_gib(), gpu_total_gib(), m.dsa ? "; DSA indexer on" : "");
    std::vector<Slot> slots(nslot);
    const int ls = srv::listen_unix(argv[2], 4, false);
    if (ls < 0) return 1;
    fprintf(stderr, "nc_server: listening on %s\n", argv[2]);
    const int V = m.cfg.V;
    for (;;) {
      int fd = accept(ls, nullptr, nullptr);
      if (fd < 0) continue;
      const size_t max_out = (size_t)knob::strict(KN::INFERD_OUT_MIB) << 20;
      const double out_stall = knob::strictf(KN::INFERD_OUT_STALL_S);
      srv::Bounds bounds;
      bounds.name = "nc_server";
      {
        const long long mib = srv::default_line_mib(cap);
        bounds.max_line = (size_t)knob::strict(KN::INFERD_MAX_LINE_MIB, mib) << 20;
        bounds.max_inbox = (size_t)knob::strict(KN::INFERD_INBOX_MIB, std::max<long long>(512, mib)) << 20;
      }
      srv::Engine e;
      e.d = &kNc, e.name = "nc_server", e.V = V, e.cap = cap, e.reserve = 0, e.max_running = max_running;
      e.hidden = m.cfg.D, e.img_v = V;  // images: one bf16 row of D per prompt id in [V, V + 2^24) (frontend/vision.py)
      e.bounds = bounds;
      e.make = [] { return new Req; };
      e.destroy = [](srv::Stream* s) { delete static_cast<Req*>(s); };
      e.fed = [](const srv::Stream& s) { return (int)static_cast<const Req&>(s).fed.size(); };
      e.next = [](srv::Stream& s, int t) { static_cast<Req&>(s).next = t; };
      e.iter = [&](const std::function<void()>& body) { body(); };
      e.arrived = [&](srv::Stream& st) {
        Req* r = &static_cast<Req&>(st);
        r->t_arrive = now();
        if (!r->embeds.empty()) {  // parse_gen checked one row per image id, in order
          int k = 0;
          for (int t : r->prompt) r->eix.push_back(t >= V ? k++ : -1);
        }
      };
      e.admit = [&](srv::Stream& st, const srv::Tok&) {
        Req* r = &static_cast<Req&>(st);
        int best = -1, best_len = 0, lru = -1;
        bool best_snap = false;
        for (int s = 0; s < nslot; s++) {
          if (slots[s].owner != -1) continue;
          const auto& t = slots[s].toks;
          if (!t.empty() && t.size() < r->prompt.size() && (int)t.size() > best_len &&
              std::equal(t.begin(), t.end(), r->prompt.begin())) { best = s; best_len = (int)t.size(); best_snap = false; }
          const auto& sn = slots[s].snap;
          if (!sn.empty() && sn.size() < r->prompt.size() && (int)sn.size() > best_len &&
              std::equal(sn.begin(), sn.end(), r->prompt.begin())) { best = s; best_len = (int)sn.size(); best_snap = true; }
          if (lru < 0 || slots[s].used < slots[lru].used) lru = s;
        }
        if (best < 0 && lru < 0) return false;
        const int s = best >= 0 ? best : lru;
        slots[s].owner = r->id;
        r->slot = s;
        if (best >= 0 && best_snap) { m.load_state(s, slots[s].snapst); slots[s].toks = slots[s].snap; }
        if (best >= 0) { r->fed = slots[s].toks; r->cached = best_len; }
        else { r->fed.clear(); m.zero_slot(s); slots[s].toks.clear(); slots[s].snap.clear(); }
        return true;
      };
      // MTP single-user round: one request; prefill chunks feed the drafter's cache, decode runs draft -> verify ->
      // accept -> commit -> drafter catch-up. Returns false when the plain path should handle the round.
      auto mtp_round = [&](Req* r, const srv::Tok& tok) {
        const int K = mtp_k;
        if (!r->decoding) {
          const int P = (int)r->prompt.size();
          const int snap_at = P >= 2 && r->prompt[P - 2] == 34 && r->prompt[P - 1] == 35 ? P - 2 : P;
          const int pos = (int)r->fed.size();
          const int n = std::min<int>(pf_rows, (pos < snap_at ? snap_at : P) - pos);
          const double t1 = now();
          m.step(r->slot, r->prompt.data() + pos, pos, n, 1, r->embeds.empty() ? nullptr : r->embeds.data(),
                 r->eix.empty() ? nullptr : r->eix.data() + pos);
          r->t_pf += now() - t1;
          r->fed.insert(r->fed.end(), r->prompt.begin() + pos, r->prompt.begin() + pos + n);
          if ((int)r->fed.size() == snap_at) { slots[r->slot].snap = r->fed; m.save_state(r->slot, slots[r->slot].snapst); }
          std::vector<int> nx(r->prompt.begin() + pos + 1, r->prompt.begin() + pos + n);
          const bool done = (int)r->fed.size() == P;
          if (done) {
            r->decoding = true;
            r->t_first = now();
            if (!tok(*r, -1, m.logit_rows(), V)) return;
            nx.push_back(r->next);
          } else nx.push_back(r->prompt[pos + n]);
          const double t2 = now();
          m.draft(r->slot, nx.data(), m.fin_rows(0), pos, n);
          r->t_draft += now() - t2;
          r->d0 = argmax_row(m.draft_logits());
          return;
        }
        const bool greedy = r->temperature <= 0.f && !r->proc.needs_row();
        const int pos = (int)r->fed.size();
        if (!greedy || r->d0 < 0 || pos + K + 1 > cap) {  // plain decode step (the drafter's cache falls behind)
          const int t = r->next;
          const double t1 = now();
          m.step(r->slot, &t, pos, 1, 1);
          r->t_dec += now() - t1;
          r->n_dec++;
          r->fed.push_back(t);
          r->d0 = -1;
          tok(*r, -1, m.logit_rows(), V);
          return;
        }
        int d[4] = {r->d0, 0, 0, 0};
        const double t1 = now();
        for (int j = 1; j < K; j++) {
          m.draft(r->slot, &d[j - 1], m.mtp_hidden(0), pos + j - 1, 1);
          d[j] = argmax_row(m.draft_logits());
        }
        const double t2 = now();
        int row[5] = {r->next, d[0], d[1], d[2], d[3]};
        m.set_tape(true);
        m.step(r->slot, row, pos, K + 1, K + 1);
        m.set_tape(false);
        int y[5];
        for (int i = 0; i <= K; i++) y[i] = argmax_row(m.logit_rows() + (size_t)i * V);
        int k = 0;
        while (k < K && d[k] == y[k]) k++;
        if (k < K) m.commit_rows(r->slot, k);
        const double t3 = now();
        r->t_draft += t2 - t1;
        r->t_verify += t3 - t2;
        r->cycles++;
        for (int j = 0; j < K; j++) { if (j <= k) r->reach[j]++; if (j < k) r->acc[j]++; }
        r->fed.insert(r->fed.end(), row, row + k + 1);  // the current token and the accepted drafts
        bool alive = true;
        for (int i = 0; i <= k && alive; i++) { alive = tok(*r, y[i], m.logit_rows() + (size_t)i * V, V); r->emitted++; }
        r->n_dec += k + 1;
        if (!alive) return;
        const double t4 = now();
        m.draft(r->slot, y, m.fin_rows(0), pos, k + 1);  // the drafter's cache for the verified rows + the next draft
        r->t_draft += now() - t4;
        r->d0 = argmax_row(m.draft_logits());
      };
      e.round = [&](std::vector<srv::Stream*>& streams, const srv::Tok& tok) {
        if (mtp_k) {
          for (srv::Stream* x : streams) {
            Req* r = static_cast<Req*>(x);
            if (!r->cancelled && !r->ended) mtp_round(r, tok);
          }
          return;
        }
        // One ragged step: every decoding request's next token (1 row each), then prefill chunks within pf_rows.
        std::vector<nc::Model::Seq> seqs;
        std::vector<Req*> who;
        std::vector<int> one(streams.size());
        int budget = pf_rows;
        for (size_t i = 0; i < streams.size(); i++) {
          Req* r = static_cast<Req*>(streams[i]);
          if (r->cancelled || r->ended || !r->decoding) continue;
          one[i] = r->next;
          seqs.push_back({r->slot, (int)r->fed.size(), 1, &one[i], 1});
          who.push_back(r);
        }
        for (srv::Stream* x : streams) {
          Req* r = static_cast<Req*>(x);
          if (r->cancelled || r->ended || r->decoding || budget <= 0) continue;
          // the snapshot point: the prompt's end, or before a trailing [THINK][/THINK] (the front end's thinking-off
          // suffix, which the next turn's template does not repeat)
          const int P = (int)r->prompt.size();
          const int snap_at = P >= 2 && r->prompt[P - 2] == 34 && r->prompt[P - 1] == 35 ? P - 2 : P;
          const int pos = (int)r->fed.size();
          const int n = std::min<int>(budget, (pos < snap_at ? snap_at : P) - pos);
          budget -= n;
          seqs.push_back({r->slot, pos, n, r->prompt.data() + pos, 1, r->embeds.empty() ? nullptr : r->embeds.data(),
                          r->eix.empty() ? nullptr : r->eix.data() + pos});
          who.push_back(r);
        }
        if (seqs.empty()) return;
        const double t1 = now();
        m.step(seqs);
        const double dt = now() - t1;
        for (size_t j = 0; j < seqs.size(); j++) {
          Req* r = who[j];
          const float* row = m.logit_rows() + (size_t)j * V;
          if (r->decoding) {
            r->fed.push_back(seqs[j].tok[0]);
            r->t_dec += dt;
            r->n_dec++;
            tok(*r, -1, row, V);
            continue;
          }
          r->fed.insert(r->fed.end(), seqs[j].tok, seqs[j].tok + seqs[j].n);
          r->t_pf += dt;
          const int P = (int)r->prompt.size();
          const int snap_at = P >= 2 && r->prompt[P - 2] == 34 && r->prompt[P - 1] == 35 ? P - 2 : P;
          if ((int)r->fed.size() == snap_at) {  // the snapshot (before any reply token is fed)
            slots[r->slot].snap = r->fed;
            m.save_state(r->slot, slots[r->slot].snapst);
          }
          if (r->fed.size() == r->prompt.size()) {
            r->decoding = true;
            r->t_first = now();
            tok(*r, -1, row, V);
          }
        }
      };
      e.finished = [&](srv::Stream& st) {
        Req* r = &static_cast<Req&>(st);
        if (mtp_k && r->cycles) {
          fprintf(stderr, "nc_server: req %lld MTP: %d cycles, %.2f tokens/cycle, draft %.1f ms + verify/commit %.1f ms per cycle; acceptance", r->id,
                  r->cycles, (double)r->emitted / r->cycles, r->t_draft / r->cycles * 1e3, r->t_verify / r->cycles * 1e3);
          for (int j = 0; j < mtp_k; j++) fprintf(stderr, " d%d=%d/%d", j + 1, r->acc[j], r->reach[j]);
          fprintf(stderr, "\n");
        }
        const int pre = (int)r->prompt.size() - r->cached;
        fprintf(stderr, "nc_server: req %lld: prompt %zu (cached %d) prefill steps %.2f s (%.1f tok/s), first token %.2f s; %d decode steps %.2f tok/s (shared steps)\n",
                r->id, r->prompt.size(), r->cached, r->t_pf, r->t_pf > 0 ? pre / r->t_pf : 0., r->t_first - r->t_arrive,
                r->n_dec, r->t_dec > 0 ? r->n_dec / r->t_dec : 0.);
      };
      e.release = [&](srv::Stream& st) {
        Req* r = &static_cast<Req&>(st);
        slots[r->slot].owner = -1;
        slots[r->slot].toks = r->fed;
        slots[r->slot].used = now();
      };
      e.drop = [&](srv::Stream& st) {
        Req* r = &static_cast<Req&>(st);
        slots[r->slot].owner = -1;
        slots[r->slot].toks.clear();
      };
      srv::serve(e, fd, max_out, out_stall);
    }
  }
  return 0;
}

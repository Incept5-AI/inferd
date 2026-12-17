// nc_server: Mistral NemoChonk behind inferd's engine socket protocol (the subset frontend/serve.py uses, through
// srv::serve as ink_server does), lane nemochonk, 17 Dec 2026. Continuous batching: one ragged step per round with
// every decoding request's next token plus prefill chunks up to prefill_rows rows. Prefix resume when a prompt extends a free slot's fed tokens (the GDP
// states cannot rewind, so only an exact prefix of what the slot holds counts).
//   nc_server <model_dir> <socket> [max_running=4] [max_ctx=2048] [prefill_rows=512]
// max_ctx above 2048 turns on the DSA indexer (top-2048 keys per row).
#include <chrono>
#include <deque>
#include <fstream>
#include <functional>
#include <map>
#include <mach/mach.h>
#include <random>
#include <sstream>
#include <sys/socket.h>
#include <sys/un.h>
#include "../src/core/logits_proc.h"
#include "../src/core/sampling.h"
#include "../src/core/srv_proto.h"
#include "../src/core/server_loop.h"
#include "../src/models/nemochonk/model.h"

static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static const srv::Dialect kNc{"nc_server", false, false, true, 1, true, 256, true};

struct Req : srv::Stream {
  std::vector<int> fed;
  int slot = -1, next = -1;
  bool decoding = false;
  double t_arrive = 0, t_first = 0, t_pf = 0;
  int n_dec = 0;
  double t_dec = 0;
};
// toks: what the slot's live state holds; snap / snapst: the state at the last prompt's end (a follow-up turn whose
// template re-renders the reply differently from the generated tokens resumes there)
struct Slot { long long owner = -1; std::vector<int> toks, snap; std::vector<char> snapst; double used = 0; };

int main(int argc, char** argv) {
  knob::init(argc, argv, "nc_server");
  if (argc < 3) { fprintf(stderr, "usage: nc_server <model_dir> <socket> [max_running] [max_ctx] [prefill_rows]\n"); return 1; }
  const int max_running = argc > 3 ? atoi(argv[3]) : 4, max_ctx = argc > 4 ? atoi(argv[4]) : 2048;
  const int pf_rows = argc > 5 ? atoi(argv[5]) : 512;
  @autoreleasepool {
    NSString* exe = [[NSBundle mainBundle] executablePath];
    Gpu g(std::string([[exe stringByDeletingLastPathComponent] UTF8String]) + "/nemochonk.metallib");
    const double t0 = now();
    std::ifstream pf(std::string(argv[1]) + "/params.json");
    if (!pf) { fprintf(stderr, "nc_server: no params.json in %s\n", argv[1]); return 1; }
    std::stringstream ps; ps << pf.rdbuf();
    const json::Value params = json::parse(ps.str());
    const int cap = (max_ctx + 31) / 32 * 32;
    const int nslot = max_running;
    nc::Model m(g, argv[1], params, pf_rows + max_running, nslot, cap, max_running);
    fprintf(stderr, "nc_server: loaded %.1f GiB in %.0f s; %d slots x %d tokens, %d prefill rows a step; %.1f GiB allocated (budget %.1f)%s\n",
            m.weight_bytes / 1073741824.0, now() - t0, nslot, cap, pf_rows, g.dev.currentAllocatedSize / 1073741824.0,
            g.dev.recommendedMaxWorkingSetSize / 1073741824.0, m.dsa ? "; DSA indexer on" : "");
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
      e.bounds = bounds;
      e.make = [] { return new Req; };
      e.destroy = [](srv::Stream* s) { delete static_cast<Req*>(s); };
      e.fed = [](const srv::Stream& s) { return (int)static_cast<const Req&>(s).fed.size(); };
      e.next = [](srv::Stream& s, int t) { static_cast<Req&>(s).next = t; };
      e.iter = [&](const std::function<void()>& body) { @autoreleasepool { body(); } };
      e.arrived = [&](srv::Stream& st) { static_cast<Req&>(st).t_arrive = now(); };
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
      e.round = [&](std::vector<srv::Stream*>& streams, const srv::Tok& tok) {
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
          seqs.push_back({r->slot, pos, n, r->prompt.data() + pos, 1});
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

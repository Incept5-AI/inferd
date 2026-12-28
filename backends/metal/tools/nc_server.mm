// nc_server: Mistral NemoChonk behind inferd's engine socket protocol (the subset frontend/serve.py uses, through
// srv::serve as ink_server does), lane nemochonk, 17 Dec 2026. Continuous batching: one ragged step per round with
// every decoding request's next token plus prefill chunks up to prefill_rows rows. Prefix resume when a prompt extends a free slot's fed tokens (the GDP
// states cannot rewind, so only an exact prefix of what the slot holds counts).
//   nc_server <model_dir> <socket> [max_running=4] [max_ctx=2048] [prefill_rows=512] [mtp_depth=0]
// max_ctx above 2048 turns on the DSA indexer (top-2048 keys per row).
#include <array>
#include <atomic>
#include <thread>
#include <unistd.h>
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
static int argmax_row(const float* x) { return fpick::argmax_first(x, 262144); }
static constexpr int kMaxDraftSeqs = 4;
static const srv::Dialect kNc{"nc_server", false, false, true, 1, true, 256, true};

struct Req : srv::Stream {
  std::vector<int> fed;
  int slot = -1, next = -1;
  bool decoding = false;
  double t_arrive = 0, t_first = 0, t_pf = 0, t_ka = 0;
  int n_dec = 0;
  double t_dec = 0;
  std::vector<int> eix;  // images: eix[pos] = the embeds row of prompt position pos (-1: text); empty without images
  int hrow0 = -1;
  int hint = 0;  // NC_SNAP_SYS: the leading system prompt's end (a snapshot point), 0 = none  // MTP batched: the row of the drafter's last pass (mh) that holds this request's output hidden
  int d0 = -1;  // MTP: the drafter's next first draft (from its last catch-up pass), -1 none
  int cycles = 0, emitted = 0;
  std::vector<int> reach = std::vector<int>(4), acc = std::vector<int>(4);
  double t_draft = 0, t_verify = 0;
};
// toks: what the slot's live state holds; snap / snapst: the state at the last prompt's end (a follow-up turn whose
// template re-renders the reply differently from the generated tokens resumes there)
// A slot's caches: toks = what its KV holds (the last request's prompt + reply); snap / snapst = the state at that
// request's prompt end; hsnap / hsnapst = the state at the end of its leading system prompt (NC_SNAP_SYS), so a
// request with the same system prompt and a different question (a document pack: the gateway warms it with "Ready?")
// resumes there. Invariant: hsnap is a prefix of snap and of toks (a slot is only ever extended from a whole match).
constexpr int kSnapMinRows = 17;  // NC_SNAP_SYS: the smallest chunk that may end at a system-prompt snapshot
struct Slot { long long owner = -1; std::vector<int> toks, snap, hsnap; std::vector<char> snapst, hsnapst; double used = 0; };

int main(int argc, char** argv) {
  knob::init(argc, argv, "nc_server");
  if (argc < 3) { fprintf(stderr, "usage: nc_server <model_dir> <socket> [max_running] [max_ctx] [prefill_rows]\n"); return 1; }
  const int max_running = argc > 3 ? atoi(argv[3]) : 4, max_ctx = argc > 4 ? atoi(argv[4]) : 2048;
  const int pf_rows = argc > 5 ? atoi(argv[5]) : 512;
  // NC_PF_IDLE (lane ncopt, 19 Dec): a round with no request decoding takes up to this many prefill rows (default 2048;
  // 0 = prefill_rows). Rows compute the same in any chunk size (Mac: sorted experts / row kernels per row; Spark: k_xmma
  // and the GEMMs per row), so this only changes how fast a prefill goes when nobody waits for a token: the routed
  // experts' weights are read once per step, so 4x the rows read them a quarter as often (Spark 8k: +43% with
  // NC_XMMA_MT=4). With decoders in the round the budget stays prefill_rows, so their tokens do not wait longer.
  // Auto (-1, lane pf082m): 8192 on Macs with 192 GB or more (Mac Studio class), where its ~5.7 GiB of scratch is noise
  // (Nano served +7-10%); 2048 elsewhere
  const int pf_req = knob::i(KN::NC_PF_IDLE);
  const int pf_idle = std::max(pf_rows, pf_req >= 0 ? pf_req : [NSProcessInfo processInfo].physicalMemory >= 192ull << 30 ? 8192 : 2048);
  // MTP drafting (lane nemochonk, 17 Dec): depth 1..3 with the checkpoint's MTP head, single user only (max_running 1),
  // greedy requests without logits processing; verify in one step, GDP state rollback from the verify tapes.
  const int mtp_k = argc > 6 ? atoi(argv[6]) : 0;
  // max_running > 1 with MTP: batched drafting (every decoding request drafts; one verify step for all of them;
  // prefill steps run on their own).
  if (mtp_k < 0 || mtp_k > 3) { fprintf(stderr, "nc_server: MTP depth 1..3\n"); return 1; }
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
    // drafting runs while at most kMaxDraftSeqs requests decode (verify rows stay on the row kernels: <= 8 rows at
    // depth 1); the tapes (31.6 MB a row) are sized for that many
    const int draft_seqs = std::min(max_running, kMaxDraftSeqs);
    nc::Model m(g, argv[1], params, pf_idle + max_running + draft_seqs * mtp_k, nslot, cap, std::max(max_running, draft_seqs * (mtp_k + 1)), mtp_k > 0);
    if (mtp_k) { m.enable_spec(draft_seqs * (mtp_k + 1)); fprintf(stderr, "nc_server: MTP drafter on, depth %d (greedy and sampled requests)\n", mtp_k); }
    fprintf(stderr, "nc_server: loaded %.1f GiB in %.0f s; %d slots x %d tokens, %d prefill rows a step (%d with nothing decoding); %.1f GiB allocated (budget %.1f)%s\n",
            m.weight_bytes / 1073741824.0, now() - t0, nslot, cap, pf_rows, pf_idle, g.dev.currentAllocatedSize / 1073741824.0,
            g.dev.recommendedMaxWorkingSetSize / 1073741824.0, m.dsa ? "; DSA indexer on" : "");
    std::vector<Slot> slots(nslot);
    // NC_SNAP_SYS=N (lane nc-spark, 18 Dec; default 4096, 0 = off): a prompt whose leading system prompt (BOS, then
    // [SYSTEM_PROMPT]..[/SYSTEM_PROMPT] blocks) is >= N tokens gets a prefill chunk boundary and a state snapshot at its end,
    // so a later prompt with the same system prompt and a different question resumes there (a document pack's warm
    // ends in a "Ready?" turn no ask repeats). Prompts under N are split and computed as before.
    const int sys_min = knob::i(KN::NC_SNAP_SYS);
    auto sys_hint = [&](const std::vector<int>& p) {
      int q = !p.empty() && p[0] == 1 ? 1 : 0, h = 0;  // <s>
      while (q < (int)p.size() && p[q] == 17) {  // [SYSTEM_PROMPT]
        const auto it = std::find(p.begin() + q + 1, p.end(), 18);  // [/SYSTEM_PROMPT]
        if (it == p.end()) break;
        q = h = (int)(it - p.begin()) + 1;
      }
      const int P = (int)p.size();
      const int snap_at = P >= 2 && p[P - 2] == 34 && p[P - 1] == 35 ? P - 2 : P;
      return sys_min > 0 && h >= sys_min && h < snap_at ? h : 0;
    };
    // The chunk that ends at the system prompt's end must carry >= kSnapMinRows rows: a shorter one runs on the small-row
    // kernels (Mac: per-pair experts under 17 rows; Spark: GEMV <= 8, grouped experts under 16) where 0.8.0 computed those
    // rows in a larger chunk, a reorder that failed the 8k KV8 KL leg (18 Dec). Such a request gets no snapshot.
    auto stop_at = [](Req* r, int pos, int snap_at, int P, int budget) {
      if (pos < r->hint && r->hint - pos <= budget && r->hint - pos < kSnapMinRows) r->hint = 0;
      return pos < r->hint ? r->hint : pos < snap_at ? snap_at : P;
    };
    auto save_hint = [&](Req* r) {  // the system-prompt snapshot, unless this request resumed at or past it
      if (r->hint && (int)r->fed.size() == r->hint && r->cached < r->hint) {
        slots[r->slot].hsnap = r->fed;
        m.save_state(r->slot, slots[r->slot].hsnapst);
      }
    };
    // Prefill order (lane ncopt, 19 Dec; host only: a request's rows compute the same whatever else shares its step, and
    // one request alone is never reordered). 0.8.0 handed a round's prefill budget out in arrival order, so a short ask
    // resumed from a pack waited 11.6 s behind another client's 10.9k cold prefill (a production DGX Spark, 18 Dec). Now requests with at
    // most NC_PF_SHORT prompt tokens left go first, fewest left first (ties: arrival); longer ones follow in arrival
    // order. No starvation: while short requests take the budget, the oldest long request still gets NC_PF_FLOOR rows a
    // round (so it runs at >= NC_PF_FLOOR / prefill_rows of its FIFO speed, and at full speed again once the short ones
    // are through, each within NC_PF_SHORT / (prefill_rows - NC_PF_FLOOR) rounds). NC_PF_SHORT=0: arrival order (0.8.0).
    const int pf_short = knob::i(KN::NC_PF_SHORT), pf_floor = std::min(knob::i(KN::NC_PF_FLOOR), pf_rows);
    // chunk_n(seg, avail): rows to prefill now of a segment of seg rows (to the next snapshot point or the prompt's end)
    // with avail rows of budget. A budget above prefill_rows (NC_PF_IDLE) takes whole multiples of prefill_rows and
    // leaves the segment's last seg % prefill_rows rows for a chunk of their own, as prefill_rows-sized steps would: a
    // tail of under 17 rows runs on the small-row kernels (Mac per-pair experts, Spark row GEMV), so merging it into a
    // large chunk moved bits (Mac Studio served --ref, 19 Dec: a 1,039-token prompt, 512 + 512 + 15 vs 1,039). Rows in
    // chunks of >= 17 compute the same in any chunk size, so the bits equal 0.8.0's.
    auto chunk_n = [&](int seg, int avail) {
      int n = std::min(seg, avail);
      if (seg > pf_rows && n >= pf_rows) n -= n % pf_rows;
      return n;
    };
    // take_prefill(pre, budget, add): pre = the prefilling requests in arrival order; add(r, pos, n) for each chunk, in
    // step order; returns the budget left.
    auto take_prefill = [&](const std::vector<Req*>& pre, int budget, const std::function<void(Req*, int, int)>& add) {
      auto left = [](const Req* r) { return (int)r->prompt.size() - (int)r->fed.size(); };
      std::vector<Req*> ord, lg;
      for (Req* r : pre) (pf_short > 0 && left(r) <= pf_short ? ord : lg).push_back(r);
      std::stable_sort(ord.begin(), ord.end(), [&](const Req* a, const Req* b) { return left(a) < left(b); });
      const int reserve = !ord.empty() && !lg.empty() ? std::min(pf_floor, left(lg[0])) : 0;
      const size_t ns = ord.size();
      ord.insert(ord.end(), lg.begin(), lg.end());
      for (size_t i = 0; i < ord.size() && budget > 0; i++) {
        Req* r = ord[i];
        const int avail = budget - (i < ns ? reserve : 0);
        if (avail <= 0) continue;
        // the snapshot point: the prompt's end, or before a trailing [THINK][/THINK] (the front end's thinking-off
        // suffix, which the next turn's template does not repeat)
        const int P = (int)r->prompt.size();
        const int snap_at = P >= 2 && r->prompt[P - 2] == 34 && r->prompt[P - 1] == 35 ? P - 2 : P;
        const int pos = (int)r->fed.size();
        const int n = chunk_n(stop_at(r, pos, snap_at, P, avail) - pos, avail);
        budget -= n;
        add(r, pos, n);
      }
      return budget;
    };
    // NC_HEAT=n (exact: no bits change): while requests are running, a second command queue keeps one small spinning
    // kernel (n iterations a dispatch) going, so the GPU's clock does not drop between light decode steps (measured
    // on the 512 GB Mac Studio: one-row decode 23.4 -> 17.7 ms GPU a token with n = 200000)
    const double ka_s = knob::i(KN::NC_KEEPALIVE_S);
    const int heat = knob::i(KN::NC_HEAT);  // default on (18 Dec: +26% one-row decode, +4.5% tok/J)
    std::atomic<double> heat_last{0.0};  // the last round's time: heat while a round ran in the last 50 ms
    if (heat > 0) {
      id<MTLCommandQueue> q2 = [g.dev newCommandQueue];
      id<MTLBuffer> hb = g.alloc(64 * 4);
      // looked up here: Gpu's pipeline maps have no lock, and the first request's steps fill them while this thread runs (seen once on
      // a Mac Studio M5 Ultra, 24 Dec 2026: the server ended on its first request)
      id<MTLComputePipelineState> spin = g.pso("nc_spin");
      std::thread([&g, q2, hb, heat, spin, &heat_last] {
        for (;;) @autoreleasepool {
          if (now() - heat_last.load() > 0.05) { usleep(2000); continue; }
          id<MTLCommandBuffer> cb = [q2 commandBuffer];
          Enc e(g, cb);
          e.k(spin).buf(0, hb).args(1, heat);
          e.threads(MTLSizeMake(64, 1, 1), MTLSizeMake(64, 1, 1));
          e.end();
          [cb commit];
          [cb waitUntilCompleted];
        }
      }).detach();
      fprintf(stderr, "nc_server: NC_HEAT=%d: GPU kept busy while requests run\n", heat);
    }
    const int ls = srv::listen_unix(argv[2], 4, true, "nc_server: socket");  // owner-only (0600), as ds_server (run.sh checks the mode)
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
        // an image token comes as a row of D bf16 numbers in base64 (8 KB for Nano), and a conversation sends all its images every
        // turn: the text's share alone (64 MiB up to 786k tokens) is full after a few full-HD screenshots
        const long long mib = std::max(srv::default_line_mib(cap), srv::default_line_mib(std::min(cap, 131072), m.cfg.D * 8 / 3.0));
        bounds.max_line = (size_t)knob::strict(KN::INFERD_MAX_LINE_MIB, mib) << 20;
        bounds.max_inbox = (size_t)knob::strict(KN::INFERD_INBOX_MIB, std::max<long long>(512, 4 * mib)) << 20;
      }
      srv::Engine e;
      e.d = &kNc, e.name = "nc_server", e.V = V, e.cap = cap, e.reserve = 0, e.max_running = max_running;
      e.hidden = m.cfg.D, e.img_v = V;  // images: one bf16 row of D per prompt id in [V, V + 2^24) (frontend/vision.py)
      e.bounds = bounds;
      e.make = [] { return new Req; };
      e.destroy = [](srv::Stream* s) { delete static_cast<Req*>(s); };
      e.fed = [](const srv::Stream& s) { return (int)static_cast<const Req&>(s).fed.size(); };
      e.next = [](srv::Stream& s, int t) { static_cast<Req&>(s).next = t; };
      e.iter = [&](const std::function<void()>& body) { @autoreleasepool { body(); } };
      e.arrived = [&](srv::Stream& st) {
        Req* r = &static_cast<Req&>(st);
        r->t_arrive = now();
        r->hint = sys_hint(r->prompt);
        if (!r->embeds.empty()) {  // parse_gen checked one row per image id, in order
          int k = 0;
          for (int t : r->prompt) r->eix.push_back(t >= V ? k++ : -1);
        }
      };
      e.admit = [&](srv::Stream& st, const srv::Tok&) {
        Req* r = &static_cast<Req&>(st);
        int best = -1, best_len = 0, best_kind = 0, lru = -1, lru_pin = -1;  // kind: 0 toks, 1 snap, 2 hsnap
        auto cand = [&](int s, const std::vector<int>& t, int kind) {
          if (!t.empty() && t.size() < r->prompt.size() && (int)t.size() > best_len &&
              std::equal(t.begin(), t.end(), r->prompt.begin())) { best = s; best_len = (int)t.size(); best_kind = kind; }
        };
        for (int s = 0; s < nslot; s++) {
          if (slots[s].owner != -1) continue;
          cand(s, slots[s].toks, 0);
          cand(s, slots[s].snap, 1);
          cand(s, slots[s].hsnap, 2);
          // a slot holding a system-prompt snapshot (a warmed pack) is reused last (NC_SNAP_SYS)
          int& l = slots[s].hsnap.empty() ? lru : lru_pin;
          if (l < 0 || slots[s].used < slots[l].used) l = s;
        }
        if (lru < 0) lru = lru_pin;
        if (best < 0 && lru < 0) return false;
        const int s = best >= 0 ? best : lru;
        slots[s].owner = r->id;
        r->slot = s;
        if (best >= 0 && best_kind == 1) { m.load_state(s, slots[s].snapst); slots[s].toks = slots[s].snap; }
        if (best >= 0 && best_kind == 2) {  // KV past the system prompt is about to be overwritten: the end snapshot goes
          m.load_state(s, slots[s].hsnapst); slots[s].toks = slots[s].hsnap; slots[s].snap.clear();
        }
        if (best >= 0) { r->fed = slots[s].toks; r->cached = best_len; }
        else { r->fed.clear(); m.zero_slot(s); slots[s].toks.clear(); slots[s].snap.clear(); slots[s].hsnap.clear(); }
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
          const int n = chunk_n(stop_at(r, pos, snap_at, P, pf_idle) - pos, pf_idle);
          const double t1 = now();
          m.step(r->slot, r->prompt.data() + pos, pos, n, 1, r->embeds.empty() ? nullptr : r->embeds.data(),
                 r->eix.empty() ? nullptr : r->eix.data() + pos);
          r->t_pf += now() - t1;
          r->fed.insert(r->fed.end(), r->prompt.begin() + pos, r->prompt.begin() + pos + n);
          save_hint(r);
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
        // Any request drafts (greedy, sampled, with logits processing): verify row i is sampled with the request's own
        // sampler and RNG exactly as plain decoding samples that position (the verify rows compute what a one-row
        // decode does), and a draft is accepted while it equals the sampled token. So the reply is the plain reply,
        // greedy or seeded-sampled, byte for byte; for sampled requests this is speculative sampling with a one-hot
        // draft (acceptance p(draft)).
        const int pos = (int)r->fed.size();
        if (r->d0 < 0 || pos + K + 1 > cap) {  // plain decode step (the drafter's cache falls behind)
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
        int k = 0;
        bool alive = true;
        for (int i = 0; i <= K; i++) {
          const float* rowl = m.logit_rows() + (size_t)i * V;
          y[i] = tok.draw(*r, rowl, V);
          alive = tok.put(*r, y[i], rowl, V);
          r->emitted++;
          k = i;
          if (!alive || i == K || d[i] != y[i]) break;
        }
        if (k < K) m.commit_rows(r->slot, k);
        const double t3 = now();
        r->t_draft += t2 - t1;
        r->t_verify += t3 - t2;
        r->cycles++;
        for (int j = 0; j < K; j++) { if (j <= k) r->reach[j]++; if (j < k) r->acc[j]++; }
        r->fed.insert(r->fed.end(), row, row + k + 1);  // the current token and the accepted drafts
        r->n_dec += k + 1;
        if (!alive) return;
        const double t4 = now();
        m.draft(r->slot, y, m.fin_rows(0), pos, k + 1);  // the drafter's cache for the verified rows + the next draft
        r->t_draft += now() - t4;
        r->d0 = argmax_row(m.draft_logits());
      };
      // MTP, several requests: a prefill step for every prompt still prefilling (and the drafter's cache over its rows),
      // else one verify step for every decoding request (k drafts each, from batched drafter passes).
      auto mtp_round_batch = [&](std::vector<Req*>& rs, const srv::Tok& tok) {
        const int K = mtp_k;
        std::vector<Req*> pre;
        for (Req* r : rs) if (!r->decoding) pre.push_back(r);
        if (!pre.empty()) {
          std::vector<nc::Model::Seq> seqs;
          std::vector<Req*> who;
          take_prefill(pre, pre.size() < rs.size() ? pf_rows : pf_idle, [&](Req* r, int pos, int n) {
            seqs.push_back({r->slot, pos, n, r->prompt.data() + pos, 1, r->embeds.empty() ? nullptr : r->embeds.data(),
                            r->eix.empty() ? nullptr : r->eix.data() + pos});
            who.push_back(r);
          });
          const double t1 = now();
          m.step(seqs);
          const double dt = now() - t1;
          std::vector<nc::Model::DRow> drows;
          std::vector<int> outs;
          std::vector<Req*> got;
          for (size_t j = 0; j < seqs.size(); j++) {
            Req* r = who[j];
            const int pos = seqs[j].pos0, n = seqs[j].n, P = (int)r->prompt.size();
            r->fed.insert(r->fed.end(), r->prompt.begin() + pos, r->prompt.begin() + pos + n);
            r->t_pf += dt;
            const int snap_at = P >= 2 && r->prompt[P - 2] == 34 && r->prompt[P - 1] == 35 ? P - 2 : P;
            save_hint(r);
          if ((int)r->fed.size() == snap_at) { slots[r->slot].snap = r->fed; m.save_state(r->slot, slots[r->slot].snapst); }
            int last = -1;
            if ((int)r->fed.size() == P) {
              r->decoding = true;
              r->t_first = now();
              if (tok(*r, -1, m.logit_rows() + (size_t)j * V, V)) last = r->next;
              else r->d0 = -1;  // its rows stay in the drafter's pass: that reads the step's rows one for one
            }
            for (int i = 0; i < n; i++) {
              const int nt = pos + i + 1 < P ? r->prompt[pos + i + 1] : last;
              drows.push_back({r->slot, pos + i, nt < 0 ? 0 : nt});
            }
            if (last >= 0) { outs.push_back((int)drows.size() - 1); got.push_back(r); }
          }
          if (!drows.empty()) {
            const double t2 = now();
            m.draft(drows, m.fin_rows(0), outs.empty() ? std::vector<int>{(int)drows.size() - 1} : outs);
            for (size_t j = 0; j < got.size(); j++) {
              got[j]->d0 = argmax_row(m.draft_logits() + (size_t)j * V);
              got[j]->hrow0 = outs[j];
              got[j]->t_draft += now() - t2;
            }
          }
          return;
        }
        // decode: drafts for every request with a first draft and room
        std::vector<Req*> dec;
        for (Req* r : rs) if (r->decoding && !r->cancelled && !r->ended) dec.push_back(r);
        if (dec.empty()) return;
        const int B = (int)dec.size();
        std::vector<std::array<int, 4>> d(B);
        std::vector<int> kd(B);  // drafts per request (0: plain row)
        for (int b = 0; b < B; b++) {
          Req* r = dec[b];
          // drafts only while the verify step stays on the row kernels (<= 8 rows: every verify row then computes
          // what a one-row decode does, so drafted replies equal plain ones)
          kd[b] = B <= kMaxDraftSeqs && B * (K + 1) <= 8 && r->d0 >= 0 && (int)r->fed.size() + K + 1 <= cap ? K : 0;
          d[b][0] = r->d0;
        }
        const double t1 = now();
        // depth 2..K: batched drafter passes over the requests that draft, each on its own last hidden (mh rows)
        std::vector<int> hrow(B, -1);  // the request's row in mh after the last pass
        for (int j = 1; j < K; j++) {
          std::vector<nc::Model::DRow> rows;
          std::vector<int> outs, bi, src;
          for (int b = 0; b < B; b++) {
            if (kd[b] < K) continue;
            rows.push_back({dec[b]->slot, (int)dec[b]->fed.size() + j - 1, d[b][j - 1]});
            src.push_back(j == 1 ? dec[b]->hrow0 : hrow[b]);
            bi.push_back(b);
          }
          if (rows.empty()) break;
          BufRef H = m.gather_hidden(m.mh_buf(), src);
          for (size_t i = 0; i < rows.size(); i++) outs.push_back((int)i);
          m.draft(rows, H, outs);
          for (size_t i = 0; i < bi.size(); i++) { d[bi[i]][j] = argmax_row(m.draft_logits() + i * V); hrow[bi[i]] = (int)i; }
        }
        const double t2 = now();
        std::vector<nc::Model::Seq> seqs;
        std::vector<std::array<int, 5>> rowtok(B);
        std::vector<int> r0(B);
        int T = 0;
        for (int b = 0; b < B; b++) {
          Req* r = dec[b];
          rowtok[b] = {r->next, d[b][0], d[b][1], d[b][2], d[b][3]};
          seqs.push_back({r->slot, (int)r->fed.size(), kd[b] + 1, rowtok[b].data(), kd[b] + 1});
          r0[b] = T;
          T += kd[b] + 1;
        }
        bool anyd = false;
        for (int b = 0; b < B; b++) anyd |= kd[b] > 0;
        m.set_tape(anyd);
        m.step(seqs);
        m.set_tape(false);
        const double t3 = now();
        const bool catchup = B <= kMaxDraftSeqs;  // above that no drafting: the drafter's cache is not kept up
        std::vector<nc::Model::DRow> crow;
        std::vector<int> hsrc, outs;
        std::vector<Req*> got;
        for (int b = 0; b < B; b++) {
          Req* r = dec[b];
          const int pos = (int)r->fed.size();
          int y[5], k = 0;
          bool alive = true;
          for (int i = 0; i <= kd[b]; i++) {
            const float* rowl = m.logit_rows() + (size_t)(r0[b] + i) * V;
            y[i] = tok.draw(*r, rowl, V);
            alive = tok.put(*r, y[i], rowl, V);
            r->emitted++;
            k = i;
            if (!alive || i == kd[b] || d[b][i] != y[i]) break;
          }
          if (k < kd[b]) m.commit_rows(r->slot, r0[b] + k);
          r->t_draft += t2 - t1;
          r->t_verify += t3 - t2;
          if (kd[b]) {
            r->cycles++;
            for (int j = 0; j < K; j++) { if (j <= k) r->reach[j]++; if (j < k) r->acc[j]++; }
          }
          r->fed.insert(r->fed.end(), rowtok[b].begin(), rowtok[b].begin() + k + 1);
          r->n_dec += k + 1;
          if (!alive || !catchup) { r->d0 = -1; continue; }
          for (int i = 0; i <= k; i++) { crow.push_back({r->slot, pos + i, y[i]}); hsrc.push_back(r0[b] + i); }
          outs.push_back((int)crow.size() - 1);
          got.push_back(r);
        }
        if (!crow.empty()) {
          const double t4 = now();
          BufRef H = m.gather_hidden(m.fin_buf(), hsrc);
          m.draft(crow, H, outs);
          for (size_t j = 0; j < got.size(); j++) {
            got[j]->d0 = argmax_row(m.draft_logits() + j * V);
            got[j]->hrow0 = outs[j];
            got[j]->t_draft += now() - t4;
          }
        }
      };
      e.round = [&](std::vector<srv::Stream*>& streams, const srv::Tok& tok) {
        heat_last.store(now());
        // NC_KEEPALIVE_S (lane ncopt, 19 Dec): a request still prefilling gets {"id", "ka": tokens fed} every N s, so the
        // front end's INFERD_EVENT_TIMEOUT (1,800 s without an engine event) does not abandon a long cold prompt (a 506k
        // prefill took ~3,060 s on a DGX Spark). The front end takes it as an event and passes nothing on.
        if (ka_s > 0) {
          const double tn = now();
          for (srv::Stream* x : streams) {
            Req* r = static_cast<Req*>(x);
            if (r->cancelled || r->ended || r->decoding) continue;
            if (!r->t_ka) r->t_ka = r->t_arrive;
            if (tn - r->t_ka < ka_s) continue;
            r->t_ka = tn;
            tok.write("{\"id\":" + std::to_string(r->id) + ",\"ka\":" + std::to_string(r->fed.size()) + "}\n");
          }
        }
        if (mtp_k && max_running > 1) {
          std::vector<Req*> rs;
          for (srv::Stream* x : streams) { Req* r = static_cast<Req*>(x); if (!r->cancelled && !r->ended) rs.push_back(r); }
          mtp_round_batch(rs, tok);
          return;
        }
        if (mtp_k) {
          for (srv::Stream* x : streams) {
            Req* r = static_cast<Req*>(x);
            if (!r->cancelled && !r->ended) mtp_round(r, tok);
          }
          return;
        }
        // One ragged step: every decoding request's next token (1 row each), then prefill chunks within pf_rows.
        const double t0 = now();
        // NC_STEP_LOG=N (same bits): every N rounds, the mean wall time per round split into: outside the round (the
        // server loop, socket I/O, the front end's pace), planning, the step (and its GPU time), and the per-row
        // token handling (logit processing, sampling, detokenising, streaming)
        struct StepLog {
          double t0, t1 = 0, t2 = 0, gpu = 0; int rows = 0;
          ~StepLog() {
            static const int every = knob::i(KN::NC_STEP_LOG);
            static double last = 0, out = 0, plan = 0, st = 0, g = 0, tk = 0; static long n = 0, rw = 0;
            if (!every || !t1) return;
            const double t3 = now();
            if (last) out += t0 - last;
            last = t3; plan += t1 - t0; st += t2 - t1; g += gpu; tk += t3 - t2; rw += rows;
            if (++n % every == 0) {
              fprintf(stderr, "nc_server: step log: %ld rounds, %.1f rows a round; ms a round: outside %.2f, plan %.2f, step %.2f (GPU %.2f), tokens %.2f\n",
                      (long)every, (double)rw / every, out / every * 1e3, plan / every * 1e3, st / every * 1e3, g / every * 1e3, tk / every * 1e3);
              out = plan = st = g = tk = 0; rw = 0;
            }
          }
        } slog{t0};
        std::vector<nc::Model::Seq> seqs;
        std::vector<Req*> who;
        std::vector<int> one(streams.size());
        for (size_t i = 0; i < streams.size(); i++) {
          Req* r = static_cast<Req*>(streams[i]);
          if (r->cancelled || r->ended || !r->decoding) continue;
          one[i] = r->next;
          seqs.push_back({r->slot, (int)r->fed.size(), 1, &one[i], 1});
          who.push_back(r);
        }
        std::vector<Req*> pre;
        for (srv::Stream* x : streams) {
          Req* r = static_cast<Req*>(x);
          if (!r->cancelled && !r->ended && !r->decoding) pre.push_back(r);
        }
        take_prefill(pre, who.empty() ? pf_idle : pf_rows, [&](Req* r, int pos, int n) {
          seqs.push_back({r->slot, pos, n, r->prompt.data() + pos, 1, r->embeds.empty() ? nullptr : r->embeds.data(),
                          r->eix.empty() ? nullptr : r->eix.data() + pos});
          who.push_back(r);
        });
        if (seqs.empty()) return;
        const double t1 = now();
        slog.t1 = t1;
        const double gpu = m.step(seqs);
        const double dt = now() - t1;
        slog.t2 = now(); slog.gpu = gpu; slog.rows = (int)seqs.size();
        // Every row's token first, side by side (a row reads its own logits and changes only its request's sampler state): one
        // after another, 64 rows kept the GPU waiting for 25 ms. They are then handed on in order, as before.
        std::vector<int> pick(seqs.size(), -1);
        fpick::par_rows(seqs.size(), [&](size_t j) {
          Req* r = who[j];
          if (r->decoding || r->fed.size() + seqs[j].n == r->prompt.size()) pick[j] = tok.draw(*r, m.logit_rows() + j * V, V);
        });
        for (size_t j = 0; j < seqs.size(); j++) {
          Req* r = who[j];
          const float* row = m.logit_rows() + (size_t)j * V;
          if (r->decoding) {
            r->fed.push_back(seqs[j].tok[0]);
            r->t_dec += dt;
            r->n_dec++;
            tok(*r, pick[j], row, V);
            continue;
          }
          r->fed.insert(r->fed.end(), seqs[j].tok, seqs[j].tok + seqs[j].n);
          r->t_pf += dt;
          const int P = (int)r->prompt.size();
          const int snap_at = P >= 2 && r->prompt[P - 2] == 34 && r->prompt[P - 1] == 35 ? P - 2 : P;
          save_hint(r);
          if ((int)r->fed.size() == snap_at) {  // the snapshot (before any reply token is fed)
            slots[r->slot].snap = r->fed;
            m.save_state(r->slot, slots[r->slot].snapst);
          }
          if (r->fed.size() == r->prompt.size()) {
            r->decoding = true;
            r->t_first = now();
            tok(*r, pick[j], row, V);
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

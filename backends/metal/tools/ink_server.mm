// ink_server: Inkling 2 Mini behind inferd's engine socket protocol (the subset frontend/serve.py uses: "gen" with
// tokens / max_tokens / temperature / top_p / top_k / stop / seed, "cancel", "stats", "vocab"), adapted from
// glm5f_server.mm (branch inkling, 22 Nov 2026): continuous batching of decode rows plus prefill chunks in one ragged
// step, and prefix resume when a prompt extends a free slot's processed tokens (no snapshots yet: the conv states and
// sliding rings are updated in place).
//   ink_server <model_dir> <socket> [max_running=8] [max_ctx=16896] [slots=max_running*3/2] [prefill_rows=1024]
// Prefix resume (22 Nov): a prompt resumes from a free slot whose processed tokens it extends, or from the slot's
// snapshot at its last prompt's end (the conv states saved there; K/V rows are position-indexed), which is what a
// follow-up turn hits when the template re-renders the reply differently from the generated tokens.
// INK_DSPARK=1: drafted decoding with the checkpoint's DSpark drafter (src/models/inkling/dspark.h) for greedy
// requests; cost-priced depth per request (INK_DSPARK_K = max drafts, default 7); a step verifies at most 8 rows
// (INK_SPEC_ROWS), where every verify row is computed as a one-row decode is: drafted output == plain output.
// INK_DFLASH=<dir> (29 Nov; the default drafter when run.sh finds it): the same drafted rounds with Inco AI's DFlash2 draft for Inkling
// (incoai/Inkling-2-Mini-DFlash2; src/models/inkling/dflash.h) in place of DSpark; verification is unchanged.
// Images (inkling-vision, 8 Dec; from lane mm-ink): "embeds" (base64 bf16 [n][2304]) with prompt ids in [V, V + 2^24)
// (V = the padded vocabulary 201,024; frontend/vision.py InklingVision), one embeds row per such id in order (srv_proto
// parse_gen, Engine::hidden / img_v); those prompt rows take their embeds row instead of the normalised token embedding
// (models/inkling/model.h set_images). Only prefill rows can be image rows. The drafters never embed a prompt id (their
// anchors are sampled tokens, their context the target's taps). Requests without images run exactly as before.
#include <chrono>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <thread>
#include <fstream>
#include <functional>
#include <map>
#include <mach/mach.h>
#include <poll.h>
#include <random>
#include <set>
#include <sys/socket.h>
#include <sys/un.h>
#include "../src/core/logits_proc.h"
#include "../src/core/sampling.h"
#include "../src/core/srv_proto.h"
#include "../src/core/server_loop.h"
#include "../src/ops/linear.h"
#include "../src/models/inkling/model.h"
#include "../src/models/inkling/dspark.h"
#include "../src/models/inkling/dflash.h"

static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

// The protocol fields (id, prompt, reply, sampling, stop ids, cached) are srv::Stream's (src/core/srv_proto.h, dialect
// srv::kInk), and with them vLLM's logits processing (IDEAS #97; src/core/logits_proc.h, the core scheduler's
// contract): allowed_token_ids, bad_words, logit_bias, min_tokens, repetition / frequency / presence penalties, then
// temperature, min_p, top_k, top_p. A processed request, or one asking for logprobs, takes the host sampler on every
// token (no GPU pick, no drafts), greedy included.
struct Req : srv::Stream {
  std::vector<int> fed;  // fed: every token whose KV / state is in the slot
  int slot = -1;
  bool processed() const { return proc.active(); }
  bool plain_greedy() const { return temperature <= 0.f && !proc.needs_row(); }
  // INK_SPEC_SAMPLED (P2, 28 Nov): a sampled request without logits processing drafts too. Verification samples row j
  // with the request's own RNG (srv::sample) and accepts the draft while it equals the sampled token, so a round of a + 1
  // emitted tokens makes the same a + 1 sample calls, in the order and on the logits rows plain decoding uses: the reply
  // is the plain sampled reply (same seed, same bytes). Processed requests (penalties, logprobs) stay plain.
  bool draftable(bool sampled) const { return !proc.needs_row() && (temperature <= 0.f || sampled); }
  bool decoding = false;
  int next = -1;  // the sampled token to feed next (decode)
  int spec = 0;   // drafts accepted
  int rounds = 0, drafted = 0;  // drafted rounds, drafts verified
  double t_verify = 0, t_plain = 0; int n_plain = 0;
  int dh[8] = {}, dtot[8] = {};  // per-depth drafts accepted / reached (oMLX's MTP depth[dN=a/d] log)
  InkDepth dep;
  std::vector<int> drafts;
  std::vector<float> pre_logits;  // an exact repeat of a snapshot's prompt: its last row's logits (no prefill step)
  std::vector<int> eix;  // images: eix[pos] = the embeds row of prompt position pos (-1: text); empty without images
  double t_arrive = 0;
};
// snap: tokens at the state snapshot (a prompt's end), snapst: the conv states there
struct Slot { long long owner = -1; std::vector<int> toks, snap; std::vector<char> snapst, snapdr; std::vector<float> snaplg; double used = 0; };  // snapdr: the drafter's rings

extern "C" { void* objc_autoreleasePoolPush(void); void objc_autoreleasePoolPop(void*); }  // the runtime calls behind @autoreleasepool

static double footprint_gib() {  // the process's physical footprint (what the memory guard and Activity Monitor see)
  task_vm_info_data_t vm;
  mach_msg_type_number_t n = TASK_VM_INFO_COUNT;
  if (task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&vm, &n) != KERN_SUCCESS) return 0;
  return vm.phys_footprint / 1073741824.0;
}


// The host sampler is srv::sample (src/core/srv_proto.h, S4): a processed request through lproc (scheduler.h
// sample_processed's contract) on this server's f32 logits rows, top_k off -> lproc::pick.
static int sample(const std::vector<float>& lg, Req& r) { return srv::sample(srv::kInk, lg.data(), (int)lg.size(), r); }

int main(int argc, char** argv) {
  knob::init(argc, argv, "ink_server");  // --preset, --print-config (printed once loaded)
  if (argc < 3) { fprintf(stderr, "usage: ink_server <model_dir> <socket> [max_running] [max_ctx] [slots] [prefill_rows]\n"); return 1; }
  knob::print_startup(stderr, "ink_server");  // the preset's differences from exact and every knob the environment sets
  const int max_running = argc > 3 ? atoi(argv[3]) : 8, max_ctx = argc > 4 ? atoi(argv[4]) : 16896;
  const int nslot = argc > 5 ? atoi(argv[5]) : max_running * 3 / 2, pf_rows = argc > 6 ? atoi(argv[6]) : 1024;  // IDEAS #17: 1024 > 512 on the M6 (each step re-reads the experts)
  @autoreleasepool {
    NSString* exe = [[NSBundle mainBundle] executablePath];
    Gpu g(std::string([[exe stringByDeletingLastPathComponent] UTF8String]) + "/inkling.metallib");
    double t0 = now();
    const std::string fv51_path = fv51::find_weights(argv[1]);
    std::unique_ptr<Checkpoint> ck_ptr;
    std::unique_ptr<fv51::Pack> pk_ptr;
    if (!fv51_path.empty()) {
      fprintf(stderr, "ink_server: loading FV51MAC1 container %s (native packed MoE experts)\n", fv51_path.c_str());
      pk_ptr = std::make_unique<fv51::Pack>(fv51_path);
    } else {
      ck_ptr = std::make_unique<Checkpoint>(argv[1]);
    }
    const int cap = (max_ctx + 255) / 256 * 256;
    const char* dflash_dir = knob::raw(KN::INK_DFLASH);
    const bool dflash = dflash_dir && *dflash_dir;
    const bool dspark = dflash || (ck_ptr && knob::on(KN::INK_DSPARK, false));  // dspark: drafted rounds on (either drafter)
    const bool spec_sampled = knob::on(KN::INK_SPEC_SAMPLED, false);
    const int KM = std::min(7, knob::i(KN::INK_DSPARK_K, 7));
    // Rows kept free at the context end (srv::at_context_end): a drafted round writes up to KM rows past the next token;
    // without the drafter none (S3: KM was reserved either way, and admission reserved none).
    const int ink_reserve = dspark ? KM : 0;
    // INK_SPEC_MAXB: no drafts while more than this many requests decode (default 2). On the M6 a verify row costs
    // ~16 ms of expert reads: at 4 agents even one draft each lost (ctxbench N=4 prose 29-31 vs 46 tok/s plain), and the
    // per-request depth controller cannot see it because the step time is shared. A joint controller is the next step.
    // INK_SPEC_JOINT (default 1): one depth decision per step for all decoding requests (InkJoint, IDEAS #50), priced by
    // the measured step time at that many rows; INK_SPEC_MAXB then defaults to no cap. 0: the per-request controller.
    // INK_SPEC_MIXED=1 lets drafts ride in steps that carry a prefill chunk (default: no drafts while a prompt is
    // being prefilled or one waits for a slot; those rows take the GEMM / sorted-MoE paths).
    const bool joint_on = knob::on(KN::INK_SPEC_JOINT, true);
    const bool spec_mixed = knob::on(KN::INK_SPEC_MIXED, false);
    const int spec_maxb = knob::i(KN::INK_SPEC_MAXB, joint_on ? 8 : 2);
    // INK_SPEC_ROWS: the step's verify-row budget (decoders + drafts). Default with DSpark (P2, 28 Nov): 64 when Metal's
    // budget is >= 40 GiB (M5 Pro: quick64 8 x 4k 92.5 -> 105.0 tok/s; at 8 rows 8 decoders never draft), else 16 (the
    // M6's 25 GiB budget has no room for 64 rows of scratch at 12 agents, and a verify row costs ~16 ms there); never more
    // than 8 rows per request that may draft. A drafted step stays on the row kernels whatever its row count
    // (model.h row_family: drafting runs at <= INK_SPEC_MAXB decoders, where plain steps are on them too), so
    // drafted == plain; plain steps route as before (INK_ROWK).
    const int spec_rows = knob::set(KN::INK_SPEC_ROWS) ? knob::i(KN::INK_SPEC_ROWS, 8)
                        : !dspark ? 8
                        : std::max(8, std::min(g.dev.recommendedMaxWorkingSetSize >= (40ull << 30) ? 64 : 16,
                                               8 * std::min(max_running, std::max(1, spec_maxb))));
    InkJoint joint;
    // INK_TRACE=1: one stderr line per step (rows by kind, step and drafter ms) and per request event (arrive, admit,
    // first token), times in ms since the server started: the first-token analysis of drafted multi-agent runs
    static const bool trace = knob::on(KN::INK_TRACE, false);
    // INK_TRACE_EXP=1 (with INK_TRACE): each step line also carries ex=U/M: the distinct (layer application, expert)
    // pairs the step's rows selected, of the M = apps x min(rows x K, E) it could select. Every distinct pair is one
    // expert's weights read from memory, so U is the step's expert traffic (the hypothesis: replies that start alike
    // share experts, and a round's steps slow down as they diverge). Costs one small copy per application.
    static const bool trace_exp = trace && knob::on(KN::INK_TRACE_EXP, false);
    const double tz = now();
    // INK_RING_REPLY (default 1024): the longest reply after which a follow-up turn still resumes from the snapshot at
    // its prompt's end (the sliding rings must still hold the window before it; 164 KB per row per slot). With a
    // 256-row step the rings held 288 rows, so every follow-up after a 512-token reply re-prefilled its whole context
    // (M6 quick64 8 x 8k: first token 17-35 s from round 2).
    const int ring_reply = knob::i(KN::INK_RING_REPLY, 1024);
    std::unique_ptr<Inkling> m_ptr = pk_ptr
        ? std::make_unique<Inkling>(g, *pk_ptr, pf_rows + max_running + spec_rows, max_running, nslot, cap, max_running + spec_rows, ring_reply + 16)
        : std::make_unique<Inkling>(g, *ck_ptr, pf_rows + max_running + spec_rows, max_running, nslot, cap, max_running + spec_rows, ring_reply + 16);
    Inkling& m = *m_ptr;
    if (trace_exp) m.idx_dump = m.c.scratch((size_t)m.cfg.napps() * (pf_rows + max_running + spec_rows) * m.cfg.K * 4);
    std::unique_ptr<InkDrafter> dr;
    if (dflash) {
      static Checkpoint dck{std::string(dflash_dir)};
      auto* d = new InkDFlash(m, max_running);
      d->load(dck);
      d->attach();
      dr.reset(d);
    } else if (dspark && ck_ptr) {
      auto* d = new InkDraft(m, max_running);
      d->load(*ck_ptr);
      d->attach();
      dr.reset(d);
    }
    if (dr) {
      m.enable_tape(spec_rows);
      fprintf(stderr, "ink_server: %s drafter on (max %d drafts, %d verify rows per step, %s depth, max %d decoding)\n",
              dr->name(), KM, spec_rows, joint_on ? "joint" : "per-request", spec_maxb);
    }
    fprintf(stderr, "ink_server: loaded in %.0f s; %d slots x %d tokens, max_running %d, %d prefill rows a step, rings %d rows; %.1f GiB allocated (budget %.1f)\n",
            now() - t0, nslot, cap, max_running, pf_rows, m.ring_cap, g.dev.currentAllocatedSize / 1073741824.0,
            g.dev.recommendedMaxWorkingSetSize / 1073741824.0);
    std::vector<Slot> slots(nslot);
    knob::print_if_requested();
    const int ls = srv::listen_unix(argv[2], 4, false);
    if (ls < 0) return 1;
    fprintf(stderr, "ink_server: listening on %s\n", argv[2]);
    for (;;) {
      int fd = accept(ls, nullptr, nullptr);
      if (fd < 0) continue;
      // Input lines come from a reader thread (22 Nov): reading at most one recv per step delivered a 9k-token request
      // (~60 KB of JSON) through macOS's 8 KB AF_UNIX buffer over ~8 steps, so 4 agents' turns reached the engine
      // 0.6-1 s apart (decode steps) and quick64's priming prompts 9 s apart (prefill steps): most of the measured
      // first-token time. The main server (tools/server.mm) already reads on its own thread.
      // (S2: the reader thread and the non-blocking event queue are srv::Conn, src/core/srv_proto.h; a client that stops
      // reading is dropped: INFERD_OUT_MIB / INFERD_OUT_STALL_S.)
      const size_t max_out = (size_t)knob::strict(KN::INFERD_OUT_MIB) << 20;
      const double out_stall = knob::strictf(KN::INFERD_OUT_STALL_S);
      // Input bounds (R02; server.mm's since S7, this server's since srvloop S8): one request line (INFERD_MAX_LINE_MIB,
      // default a max_ctx prompt, srv::default_line_mib) and the lines waiting for the loop (INFERD_INBOX_MIB). An oversized
      // line is answered to the id at its tail, a "gen" that would overfill the inbox "error: overloaded" (srv::Conn).
      srv::Bounds bounds;
      bounds.name = "ink_server";
      {
        const long long mib = srv::default_line_mib(cap);
        bounds.max_line = (size_t)knob::strict(KN::INFERD_MAX_LINE_MIB, mib) << 20;
        bounds.max_inbox = (size_t)knob::strict(KN::INFERD_INBOX_MIB, std::max<long long>(512, mib)) << 20;
      }
      uint64_t steps = 0;
      double tdraft = 0;  // the last drafter pass (priced into the drafted rounds' time)
      // Server-wide acceptance prior (22 Nov): a new request starts from the pooled per-draft rate and re-probe interval
      // of the requests that finished before it, not from 0.5 and 8. Fresh prose requests at N=4 spent their first
      // rounds learning that drafts do not pay (ctxbench 128-token replies: 26 of 117 steps carried verify rows).
      // INK_SPEC_PRIOR=0: off. Capped at the strength of 16 drafts, and the inherited interval at 32.
      static const bool prior_on = knob::on(KN::INK_SPEC_PRIOR, true);
      double pr_h = 0, pr_t = 0;
      static const bool gprobe = knob::on(KN::INK_SPEC_GPROBE, true);
      int g_zero = 0, g_every = 8;
      long long probe_id = -1;
      int pr_every = 8;
      std::map<int, InkCost> costs;  // round time per depth, shared by the requests, per number of decoding requests
                                     // (a B=1 round prices a B=4 round wrongly: ctxbench N=4 prose ran 25.6 vs 45.7 plain)
      // INK_MEMLOG=N: every N steps one stderr line with Metal's allocated size and the process footprint (IDEAS #98).
      static const int memlog = knob::i(KN::INK_MEMLOG, 0);
      // INK_LOOP_POOL (default 1; 0 = the single pool of main, as before 23 Nov): one autorelease pool per loop iteration
      // (IDEAS #98). MTLBuffer.contents is an inner-pointer method, so ARC retain-autoreleases the buffer on every
      // BufRef::ptr call the loop makes (set_step, picks, logits); in main's pool those entries were never drained.
      static const bool loop_pool = knob::on(KN::INK_LOOP_POOL, true);
      // The request loop is srv::serve (src/core/server_loop.h, S6): input / output, parsing, control ops, cancels,
      // admission order, stop / length / context end, done and cancel lines. This server supplies the model side through
      // srv::Engine: its slot choice (prefix / snapshot resume), the rounds (row classes, GPU picks, DSpark verify and
      // drafting, the jstop trim), the per-request statistics on finishing and the slot bookkeeping on release.
      srv::Engine e;
      e.d = &srv::kInk, e.name = "ink_server", e.V = m.cfg.Vu, e.cap = cap, e.reserve = ink_reserve, e.max_running = max_running;
      e.hidden = m.cfg.D, e.img_v = m.cfg.V;  // images: one bf16 row of D per prompt id in [V, V + 2^24) (set_images)
      e.bounds = bounds;
      e.make = [] { return new Req; };
      e.destroy = [](srv::Stream* s) { delete static_cast<Req*>(s); };
      e.fed = [](const srv::Stream& s) { return (int)static_cast<const Req&>(s).fed.size(); };
      e.next = [](srv::Stream& s, int t) { static_cast<Req&>(s).next = t; };
      e.spec = [](const srv::Stream& s) { return static_cast<const Req&>(s).spec; };
      e.iter = [&](const std::function<void()>& body) {
        void* loop_ctx = loop_pool ? objc_autoreleasePoolPush() : nullptr;
        struct PoolPop { void* c; ~PoolPop() { if (c) objc_autoreleasePoolPop(c); } } pool_pop{loop_ctx};
        body();
      };
      e.arrived = [&](srv::Stream& st) {
        Req* r = &static_cast<Req&>(st);
        const long long id = r->id;
        r->t_arrive = now();
        if (!r->embeds.empty()) {  // parse_gen checked one row per image id, in order
          int k = 0;
          for (int t : r->prompt) r->eix.push_back(t >= m.cfg.V ? k++ : -1);
        }
        if (trace) fprintf(stderr, "TR %.1f arrive %lld p=%zu\n", (r->t_arrive - tz) * 1e3, id, r->prompt.size());
      };
      // Admission: the longest cached slot whose tokens the prompt extends; else a free slot (LRU).
      e.admit = [&](srv::Stream& st, const srv::Tok&) {
        Req* r = &static_cast<Req&>(st);
        int best = -1, best_len = 0, lru = -1;
        bool best_snap = false, exact = false;
        for (int s = 0; s < nslot; s++) {
          if (slots[s].owner != -1) continue;
          // the same prompt again (ctxbench --prime, a retried request): the snapshot plus its last row's logits
          const auto& sn0 = slots[s].snap;
          if (!exact && sn0.size() == r->prompt.size() && !slots[s].snaplg.empty() && sn0 == r->prompt &&
              (int)slots[s].toks.size() - (int)sn0.size() + 8 < m.ring_cap - m.cfg.window) {
            best = s; best_len = (int)sn0.size(); best_snap = true; exact = true;
          }
          if (exact) continue;
          const auto& t = slots[s].toks;
          if (!t.empty() && t.size() < r->prompt.size() && (int)t.size() > best_len &&
              std::equal(t.begin(), t.end(), r->prompt.begin())) { best = s; best_len = (int)t.size(); best_snap = false; }
          // the snapshot: valid while the sliding rings still hold its last window (tokens fed after it, verify rows
          // included, stay under ring_cap - window)
          const auto& sn = slots[s].snap;
          if (!sn.empty() && sn.size() < r->prompt.size() && (int)sn.size() > best_len &&
              (int)t.size() - (int)sn.size() + 8 < m.ring_cap - m.cfg.window &&
              std::equal(sn.begin(), sn.end(), r->prompt.begin())) { best = s; best_len = (int)sn.size(); best_snap = true; }
          if (lru < 0 || slots[s].used < slots[lru].used) lru = s;
        }
        if (best < 0 && lru < 0) return false;  // no free slot: it waits
        if (best < 0)  // say when a usable prefix was lost to the ring (a reply longer than INK_RING_REPLY)
          for (int s2 = 0; s2 < nslot; s2++) {
            const auto& sn = slots[s2].snap;
            if (slots[s2].owner == -1 && !sn.empty() && sn.size() < r->prompt.size() && std::equal(sn.begin(), sn.end(), r->prompt.begin())) {
              fprintf(stderr, "ink_server: req %lld re-prefills %zu cached tokens: %zu tokens were written after the snapshot, the rings keep %d (INK_RING_REPLY)\n",
                      r->id, sn.size(), slots[s2].toks.size() - sn.size(), m.ring_cap - m.cfg.window - 8);
              break;
            }
          }
        const int s = best >= 0 ? best : lru;
        slots[s].owner = r->id;
        r->slot = s;
        if (best < 0) m.drop_commits(s);  // a finished request's last verify: its state is replaced
        if (best >= 0 && best_snap) {
          m.drop_commits(s);
          m.load_slot_state(s, slots[s].snapst);
          if (dr) dr->load_slot(s, slots[s].snapdr);
          slots[s].toks = slots[s].snap;
        }
        if (exact) r->pre_logits = slots[s].snaplg;
        if (best >= 0) { r->fed = slots[s].toks; r->cached = best_len; }
        else {
          r->fed.clear(); m.zero_slot(s); slots[s].toks.clear(); slots[s].snap.clear();
          if (dr) dr->reset_slot(s);
        }
        if (trace) fprintf(stderr, "TR %.1f admit %lld slot=%d cached=%d%s\n", (now() - tz) * 1e3, r->id, s, r->cached, exact ? " exact" : "");
        return true;
      };
      e.round = [&](std::vector<srv::Stream*>& streams, const srv::Tok& tok) {
        std::vector<Req*> running;
        for (srv::Stream* x : streams) running.push_back(static_cast<Req*>(x));
        // One step: every decoding request's token, then prefill chunks up to pf_rows.
        // Row-class sequences first (decode rows, verify blocks, prompt tails of <= 8 rows), then the prefill chunks:
        // the model routes each class as it would in a step of its own (model.h linc), so a decode row computes the same
        // bits whether or not a prompt is being prefilled beside it.
        struct Work { int slot, pos; const int* toks; int n, k, tape; };
        std::vector<Work> W;
        std::vector<Req*> who;
        std::vector<std::vector<int>> owned(running.size());  // decode / verify tokens outlive this block
        int oi = 0, budget = pf_rows, vrows = 0, trow = 0;
        for (auto* r : running) {
          if (r->cancelled || !r->decoding) continue;
          vrows++;
        }
        for (auto* r : running) {
          if (r->cancelled || !r->decoding) continue;
          auto& o = owned[oi++];
          o.assign(1, r->next);
          int k = std::min((int)r->drafts.size(), spec_rows - vrows);  // verify rows beyond the 8-row budget: fewer drafts
          if (k < 0) k = 0;
          vrows += k;
          o.insert(o.end(), r->drafts.begin(), r->drafts.begin() + k);
          int tp = -1;
          if (k) { tp = trow; trow += k + 1; }
          W.push_back({r->slot, (int)r->fed.size(), o.data(), k + 1, k, tp});
          who.push_back(r);
        }
        // Prefill: a request's chunks are min(left, pf_rows) rows whatever else is in the step (INK_PF_PLAN=0: the old
        // rule, a chunk shrinks to the step's leftover rows, so chunk boundaries depended on the other requests).
        static const bool pf_plan = knob::on(KN::INK_PF_PLAN, true);
        std::vector<std::pair<Work, Req*>> pf;
        for (auto* r : running) {
          if (r->cancelled || r->decoding) continue;
          const int pos = (int)r->fed.size(), left = (int)r->prompt.size() - pos;
          if (left == 0 && !r->pre_logits.empty()) {  // exact repeat: no rows, the saved logits
            pf.push_back({{r->slot, pos, nullptr, 0, 0, -1}, r});
            continue;
          }
          const int n = pf_plan ? std::min(left, pf_rows) : std::min(left, budget);
          if (n <= 0 || n > budget) continue;
          budget -= n;
          pf.push_back({{r->slot, pos, r->prompt.data() + pos, n, 0, -1}, r});
        }
        std::stable_partition(pf.begin(), pf.end(), [](const std::pair<Work, Req*>& a) { return a.first.n <= 8; });
        for (auto& x : pf) { W.push_back(x.first); who.push_back(x.second); }
        // logits: every verify row of a drafted request, the last row of the others
        // Greedy rows take the GPU's pick (model.h ink_argmax: the first index of the maximum, as sample() scans); the
        // logits are copied to the host only for sampled requests and at a prompt's end (the snapshot keeps them).
        // INK_ARGMAX_CHECK=1 copies every row and aborts if a pick differs from the host scan.
        static const bool pick_check = knob::on(KN::INK_ARGMAX_CHECK, false);
        std::vector<std::vector<float>> lg(W.size());
        std::vector<std::vector<int>> pk(W.size());
        std::vector<char> bad_pick(W.size(), 0);
        std::vector<int> lrow0(W.size());
        double tstep = 0;
        int step_dec = 0, step_rows = 0;
        bool step_pf = false;
        for (size_t i = 0; i < W.size(); i++) {
          if (who[i]->decoding) { step_dec++; step_rows += W[i].n; } else if (W[i].n) step_pf = true;
        }
        if (!W.empty()) {
          std::vector<int> tok, p0, n, sl, rows, tp;
          std::vector<std::pair<int, const uint16_t*>> img;  // the step's image rows (prefill chunks only)
          for (size_t i = 0; i < W.size(); i++) {
            auto& w = W[i];
            if (!w.n) continue;
            const int r0 = (int)tok.size();
            const Req* wr = who[i];
            if (!wr->decoding && !wr->eix.empty()) {
              for (int j = 0; j < w.n; j++) {
                if (wr->eix[w.pos + j] >= 0) img.push_back({r0 + j, wr->embeds.data() + (size_t)wr->eix[w.pos + j] * m.cfg.D});
                tok.push_back(w.toks[j]);
              }
            } else
              for (int j = 0; j < w.n; j++) tok.push_back(w.toks[j]);
            p0.push_back(w.pos); n.push_back(w.n); sl.push_back(w.slot); tp.push_back(w.tape);
            lrow0[i] = (int)rows.size();
            if (w.k) for (int j = 0; j <= w.k; j++) rows.push_back(r0 + j);
            else rows.push_back((int)tok.size() - 1);
          }
          const double t0 = now(), gpu0 = m.c.gpu_s;
          double tset = 0;
          if (!tok.empty()) {
            m.set_step(tok, p0, n, sl, &tp);
            if (!img.empty()) m.set_images(img);
            tset = now() - t0;
            m.run(rows);
          }
          tstep = now() - t0;
          if (!step_pf && step_dec) joint.step_seen(step_dec, step_rows, tstep);
          if (trace) {
            int pfr = 0, nv = 0;
            for (size_t i = 0; i < W.size(); i++) if (!who[i]->decoding) pfr += W[i].n; else nv += W[i].k;
            // set_ms: set_step's host time inside ms; gpu_ms: the command buffer's GPU time (HY_GPU_TIME=1, else 0)
            char ex[48] = "";
            if (trace_exp && !tok.empty()) {  // idx_dump: [app][rows x K] ids, the application stride = this step's rows x K
              const int T = (int)tok.size(), K = m.cfg.K, E = m.cfg.E, A = m.cfg.napps();
              int uniq = 0;
              std::vector<char> seen(E);
              for (int a = 0; a < A; a++) {
                std::fill(seen.begin(), seen.end(), 0);
                const int* id = m.idx_dump.ptr<int>() + (size_t)a * T * K;
                for (int i = 0; i < T * K; i++) if (id[i] >= 0 && id[i] < E && !seen[id[i]]) { seen[id[i]] = 1; uniq++; }
              }
              snprintf(ex, sizeof ex, " ex=%d/%d", uniq, A * std::min(T * K, E));
            }
            fprintf(stderr, "TR %.1f step dec=%d vrows=%d pf=%d ms=%.1f draft_ms=%.1f set_ms=%.2f gpu_ms=%.1f%s\n", (now() - tz) * 1e3, step_dec, nv, pfr,
                    tstep * 1e3, tdraft * 1e3, tset * 1e3, (m.c.gpu_s - gpu0) * 1e3, ex);
          }
          for (size_t i = 0; i < W.size(); i++) {
            Req* r = who[i];
            if (!W[i].n) { lg[i].swap(r->pre_logits); continue; }
            const bool greedy = r->plain_greedy();
            const bool fin = !r->decoding && r->fed.size() + (size_t)W[i].n == r->prompt.size();  // the prompt's last chunk
            if (!r->decoding && !fin) continue;  // a prompt's inner chunk: no output
            if (greedy)
              for (int j = 0; j <= W[i].k; j++) {
                pk[i].push_back(m.pick(lrow0[i] + j));
                if (!std::isfinite(m.pick_logit(lrow0[i] + j)) || pk[i].back() < 0) bad_pick[i] = 1;
              }
            if (!greedy || fin || pick_check)
              lg[i].assign(m.logits.ptr<float>() + (size_t)lrow0[i] * m.cfg.Vu,
                           m.logits.ptr<float>() + (size_t)(lrow0[i] + W[i].k + 1) * m.cfg.Vu);
            if (pick_check && greedy)
              for (int j = 0; j <= W[i].k; j++) {
                const std::vector<float> row(lg[i].begin() + (size_t)j * m.cfg.Vu, lg[i].begin() + (size_t)(j + 1) * m.cfg.Vu);
                if (sample(row, *r) != pk[i][j]) { fprintf(stderr, "ink_server: GPU pick %d != host %d (req %lld)\n", pk[i][j], sample(row, *r), r->id); abort(); }
              }
          }
          steps++;
          if (memlog && steps % memlog == 0)
            fprintf(stderr, "ink_server: mem steps %llu allocated %.3f GiB footprint %.3f GiB\n", (unsigned long long)steps,
                    g.dev.currentAllocatedSize / 1073741824.0, footprint_gib());
        }
        std::vector<Req*> to_draft;
        for (size_t i = 0; i < W.size(); i++) {
          Req* r = who[i];
          const int Vu = m.cfg.Vu, k = W[i].k;
          const bool was_dec = r->decoding;
          // verify: row j's target token; the drafts are accepted while they equal it (greedy only)
          int a = 0;
          std::vector<int> emit;
          if (k) {
            for (int j = 0; j <= k; j++) {
              int t;
              if (!pk[i].empty()) t = pk[i][j];
              else { const std::vector<float> row(lg[i].begin() + (size_t)j * Vu, lg[i].begin() + (size_t)(j + 1) * Vu); t = sample(row, *r); }
              emit.push_back(t);
              if (j < k && W[i].toks[j + 1] == t) { a++; continue; }
              break;
            }
            m.commit(W[i].slot, W[i].tape, a + 1);
            r->dep.update(k, a, tstep + tdraft);
            if (r->id == probe_id) { g_every = a >= 1 ? 8 : std::min(64, 2 * g_every); probe_id = -1; }
            r->spec += a;
            r->rounds++; r->drafted += k; r->t_verify += tstep + tdraft;
            for (int j = 1; j <= std::min(k, a + 1) && j < 8; j++) { r->dtot[j]++; r->dh[j] += j <= a; }
          }
          for (int j = 0; j < (k ? a + 1 : W[i].n); j++) r->fed.push_back(W[i].toks[j]);
          if (!r->decoding && r->fed.size() < r->prompt.size()) continue;  // more prompt to go
          if (!r->decoding && W[i].n) {  // the prompt's end: snapshot the conv states (+ logits) for follow-up turns
            slots[r->slot].snap = r->fed;
            slots[r->slot].snaplg = lg[i];
            m.save_slot_state(r->slot, slots[r->slot].snapst);
            if (dr) dr->save_slot(r->slot, slots[r->slot].snapdr);
          }
          if (trace && !r->decoding) fprintf(stderr, "TR %.1f first %lld ttft_ms=%.1f\n", (now() - tz) * 1e3, r->id, (now() - r->t_arrive) * 1e3);
          if (!r->decoding && dr && prior_on && pr_t > 0) {
            const double sc = pr_t > 16 ? 16 / pr_t : 1;
            r->dep.ph = pr_h * sc; r->dep.pt = pr_t * sc; r->dep.probe_every = std::min(pr_every, 32);
          }
          r->decoding = true;
          if (!k) {
            emit.push_back(!pk[i].empty() ? pk[i][0] : sample(lg[i], *r));
            if (dr && was_dec && r->draftable(spec_sampled)) { r->dep.update(0, 0, tstep); r->t_plain += tstep; r->n_plain++; }
          }
          int t = -1;
          int jstop = -1;
          if (bad_pick[i]) {  // IDEAS #89: a non-finite logits row ends its request; it never becomes a token
            fprintf(stderr, "ink_server: req %lld: non-finite logits, request ended\n", r->id);
            emit.clear();
            tok.end(*r, "error: non-finite logits");
          }
          for (int j = 0; j < (int)emit.size(); j++) {
            t = emit[j];
            // logprobs: row j of this request's logits (a logprobs request is never drafted: k = 0)
            const float* row = lg[i].size() >= (size_t)(j + 1) * Vu ? lg[i].data() + (size_t)j * Vu : nullptr;
            // stop id, token event, max_tokens or the context end, the done line (srv::serve's tok, src/core/server_loop.h)
            if (!tok.put(*r, t, row, Vu)) { jstop = j; break; }
          }
          // A drafted round that ends the request keeps only the rows a plain decode would have fed: next and the
          // drafts before the stopping token (jstop + 1 of a + 1). The slot's tokens then end where the reply does, so
          // the follow-up turn resumes from them; the accepted surplus used to make every such follow-up fall back to
          // the prompt-end snapshot and re-prefill the whole reply (M6 quick64: 5 of 8 follow-ups, +0.6 s each).
          if (k && jstop >= 0 && jstop < a) {
            r->fed.resize(r->fed.size() - (a - jstop));
            m.set_commit_keep(W[i].slot, jstop + 1);
          }
          if (r->ended) continue;  // its done line went out (the statistics: e.finished)
          r->next = t;
          r->drafts.clear();
          if (dr && r->draftable(spec_sampled)) to_draft.push_back(r);
        }
        // drafts for the next step (one drafter pass for every greedy decoding request; depth chosen per request)
        if (!to_draft.empty()) {
          std::vector<int> an, ps, sl;
          int kmax = 0, ndec = 0;
          std::vector<int> kk;
          bool pf_next = tok.waiting > 0 && (int)running.size() < max_running;
          for (auto* r : running) {
            ndec += !r->cancelled && r->decoding;
            pf_next |= !r->cancelled && !r->decoding;
          }
          if (ndec > spec_maxb || (pf_next && !spec_mixed)) to_draft.clear();
          if (joint_on && !to_draft.empty()) {
            std::vector<const InkDepth*> d;
            for (auto* r : to_draft) d.push_back(&r->dep);
            kk = joint.choose(d, ndec, KM, spec_rows);
            // re-probe at most one request per step: the one longest past its probe interval. With INK_SPEC_GPROBE
            // (default 1) the interval is server-wide: one probe per g_every steps without drafts, doubling (8 .. 64)
            // while probes accept less than one draft. Per request, 4 prose agents probed 4x as often (ctxbench N=4:
            // 18-30 of ~120 steps carried a 2-draft probe, ~34 ms each with the drafter pass).
            bool any = false;
            for (int v : kk) any |= v > 0;
            g_zero = any ? 0 : g_zero + 1;
            int pi = -1, pz = 0;
            for (size_t i = 0; i < to_draft.size(); i++) {
              const int z = to_draft[i]->dep.zero_run - (gprobe ? 0 : to_draft[i]->dep.probe_every);
              if (!kk[i] && z >= 0 && (pi < 0 || z > pz)) { pi = (int)i; pz = z; }
            }
            if (gprobe && (any || g_zero < g_every)) pi = -1;
            if (pi >= 0) { kk[pi] = std::min(KM, 2); probe_id = to_draft[pi]->id; g_zero = 0; }
          }
          // the drafter pass runs for the drafting requests only (the rings are written by every target step)
          std::vector<int> who_d;
          for (size_t i = 0; i < to_draft.size(); i++) {
            Req* r = to_draft[i];
            r->dep.share(&costs[ndec]);
            const int k = joint_on ? kk[i] : r->dep.choose(KM);
            if (!joint_on) kk.push_back(k);
            if (!k) continue;
            kmax = std::max(kmax, k);
            who_d.push_back((int)i);
            an.push_back(r->next); ps.push_back((int)r->fed.size()); sl.push_back(r->slot);
          }
          if (kmax) {
            std::vector<std::vector<int>> out;
            const double t0 = now();
            dr->draft(an, ps, sl, kmax, out);
            tdraft = now() - t0;
            joint.draft_seen((int)who_d.size(), kmax, tdraft);
            if (trace) fprintf(stderr, "TR %.1f draft n=%zu kmax=%d ms=%.1f\n", (now() - tz) * 1e3, who_d.size(), kmax, tdraft * 1e3);
            for (size_t j = 0; j < who_d.size(); j++) to_draft[who_d[j]]->drafts.assign(out[j].begin(), out[j].begin() + kk[who_d[j]]);
          }
        }
      };
      e.finished = [&](srv::Stream& st) {
        Req* r = &static_cast<Req&>(st);
        if (dr && (r->rounds || r->n_plain))
          fprintf(stderr, "ink_server: req %lld: %d drafted rounds, %.2f of %.2f drafts accepted (%.1f ms per round incl. draft %.1f), "
                  "%d plain steps (%.1f ms)\n", r->id, r->rounds, r->rounds ? (double)r->spec / r->rounds : 0.,
                  r->rounds ? (double)r->drafted / r->rounds : 0., r->rounds ? r->t_verify / r->rounds * 1e3 : 0., tdraft * 1e3,
                  r->n_plain, r->n_plain ? r->t_plain / r->n_plain * 1e3 : 0.);
        if (dr && r->rounds) {
          std::string ds = "ink_server: req " + std::to_string(r->id) + " depth[";
          for (int j = 1; j < 8 && r->dtot[j]; j++) ds += (j > 1 ? "," : "") + std::string("d") + std::to_string(j) + "=" + std::to_string(r->dh[j]) + "/" + std::to_string(r->dtot[j]);
          fprintf(stderr, "%s]\n", ds.c_str());
        }
        if (dr && prior_on && r->dep.pt > 0) {  // fold this request's pooled acceptance into the server's prior
          pr_h = pr_t > 0 ? 0.5 * pr_h + 0.5 * r->dep.ph : r->dep.ph;
          pr_t = pr_t > 0 ? 0.5 * pr_t + 0.5 * r->dep.pt : r->dep.pt;
          pr_every = r->dep.probe_every;
        }
        r->cancelled = true;  // finished (the old marker): the rest of this round skips it; released after the round
      };
      e.release = [&](srv::Stream& st) {
        Req* r = &static_cast<Req&>(st);
        slots[r->slot].owner = -1;
        slots[r->slot].toks = r->fed;
        slots[r->slot].used = now();
      };
      e.drop = [&](srv::Stream& st) {  // the client went away: the slot's tokens are not kept
        Req* r = &static_cast<Req&>(st);
        slots[r->slot].owner = -1; slots[r->slot].toks.clear();
      };
      e.gone = [&] {
        fprintf(stderr, "ink_server: client gone after %llu steps; %.3f GiB allocated, footprint %.3f GiB\n", (unsigned long long)steps,
                g.dev.currentAllocatedSize / 1073741824.0, footprint_gib());
      };
      srv::serve(e, fd, max_out, out_stall);
    }
  }
  return 0;
}

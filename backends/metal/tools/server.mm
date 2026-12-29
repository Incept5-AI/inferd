// inferd: the engine as a local server. Listens on a Unix socket for newline-delimited JSON:
//   {"op":"gen","id":N,"tokens":[...],"max_tokens":N,"temperature":T,"top_p":P,"top_k":K (0: no limit),"stop":[...],"seed":S,
//    "spec_truncate":1 (sampled requests the GPU sampler cannot draw exactly, top_k > 64 or top_k 0 with top_p 1:
//    speculate with each step cut to the top 64; otherwise they decode one token per step on the exact host
//    sampler, src/core/sampling.h),
//    "max_context":C,"priority":R,"snap_at":[pos...],"gen_snap":1,"tail_trim":1}   (optional: context cap, preemption priority, positions
//    worth a prefix-cache snapshot, e.g. the end of the system prompt)
//    OpenAI / vLLM extras (optional; src/core/logits_proc.h): "presence_penalty","frequency_penalty","repetition_penalty",
//    "min_p","min_tokens","logit_bias":[[id,bias],...],"allowed_token_ids":[id,...],"bad_words":[[id,...],...] (any of
//    them: decoded on the host sampler, not speculated), "logprobs":N (0..20: token events carry
//    ,"lp":[logprob,[id,logprob,...top N]] under the raw target logits)
//   multimodal prompts add "mrope":[t,h,w per prompt token...],"rope_delta":D,"embeds":"<base64 bf16 [n, hidden]>"
//   (rows with token id >= vocab take the next embeds row; see frontend/vision.py)
//   {"op":"cancel","id":N}
//   agent contexts (docs/CONTEXTS.md): "gen" with "ctx":"<name>" (+ "pin":1, "ssd":1) computes the prompt (whole KV
//   blocks) and registers it, finishing without output (done event with "ctx":{...}); "gen" with "session":"<agent>"
//   marks that agent's latest snapshot, "no_cache":1 takes no snapshots. Ops answered with
//   {"id":N,"done":"ok|error: ...",...}: {"op":"ctx_drop"|"ctx_offload","id":N,"ctx":"<name>"},
//   {"op":"session_drop"|"session_offload","id":N,"session":"<agent>"}, {"op":"stats","id":N} (+ "stats":{...}).
//   {"op":"vocab","hex":["<token bytes as hex>",...],"special":[ids...]}   (once per connection, before any
//   "json_schema" request: the vocabulary as bytes for structured output; "gen" then takes "json_schema":{...}
//   (the token stream is constrained to it, src/core/grammar.h) and "think_end":ID (unconstrained until that token))
//   (optional "tail_ws":[[id, class],...]: whitespace tokens, class bits 1 ends in / 2 all / 4 starts with whitespace, for
//   requests with "tail_trim":1, whose reply the next prompt re-renders stripped: Scheduler SNAP_TAIL)
// and writes events: {"id":N,"t":[tok]} per token, then {"id":N,"done":"stop|length|...","p":P,"c":C,"cached":K,"spec":0|1}
//   (C counts a stop token that ended the reply: vLLM's completion_tokens; the per-model servers agree since S9)
// ("spec": admitted to speculative decoding; "spec_host": N speculative rows sampled on the host, present when N > 0;
// "stop_tok": the stop id that ended it). Every line that names an id ends in exactly one done event; a line that
// does not parse and has no recoverable id drops the connection (all its requests end).
// One client (the HTTP front end) at a time; it multiplexes requests by id.
// The request loop is srv::serve (src/core/server_loop.h) with the core Scheduler as its srv::Engine (S7d; see main).
// usage: inferd <model_dir> <socket> [max_running=64] [step_tokens=2048] [kv_gib=96] [snapshots=96] [max_ctx=131072]
#include <poll.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <list>
#include <mutex>
#include <thread>
#include "../src/core/scheduler.h"
#include "../src/registry.h"
#include "../src/spec/make.h"
#if defined(__has_include) && __has_include(<mongrelkv.h>)
#define INFERD_HAS_MONGRELKV 1
#define MONGRELKV_STATIC
#define MONGRELKV_IMPLEMENTATION
#include "../src/inferd_mongrelkv.h"
#endif
#include "../src/core/protocol.h"
#include "sched_engine.h"  // server.mm's request handling and srv::Engine (S7d; moved in S8)
#include "../src/backend/metal/backend.h"

static std::mutex sch_mu;  // held by the main thread while it works on the scheduler (the shutdown flush takes it)
static std::atomic<bool> stopping{false};
// Bounds on what the reader buffers (Codex review 2026-11-03, R02; srv::Bounds in src/core/srv_proto.h since S7): one
// request line (INFERD_MAX_LINE_MIB; default: a max_ctx prompt of image rows, so every request the engine could serve
// fits) and the parsed requests waiting for the GPU loop (INFERD_INBOX_MIB; at least one maximal line). A line over its
// limit is discarded as it streams in and its request fails (the front end writes "id" last, so it is read from the
// line's tail); a "gen" that would overfill the inbox fails at once with "error: overloaded". Cancels and control ops
// always pass. Both are per-request errors.
static size_t max_line = 256u << 20, max_inbox = 512u << 20;

// A request line is parsed (and, for structured output, its schema compiled) on the reader thread (sched_srv::prep_line,
// srv::Conn's prep hook); typed fields, schemas and the request handling: tools/sched_engine.h.

int main(int argc, char** argv) {
  setvbuf(stdout, nullptr, _IONBF, 0);
  // Knob registry (src/core/config.h): --preset NAME, --print-config (prints every resolved knob after the warm-up, then
  // exits without listening), warnings for unknown knob names.
  knob::init(argc, argv, "inferd");
  if (argc < 3) { fprintf(stderr, "usage: inferd <model_dir> <socket> [max_running] [step_tokens] [kv_gib] [snapshots] [max_ctx]\n"); return 1; }
  // The quality preset (exact by default since 21 Nov; fast = exact + KV8 + ATTN_IQ): named first, so a log says it.
  printf("inferd: preset %s: %s\n", knob::g_preset.c_str(), knob::preset_summary(knob::g_preset));
  knob::print_startup(stdout, "inferd");  // the preset's differences from exact and every knob the environment sets
  // Launch arguments are range-checked (Codex review 2026-11-03, R03: atoi/atof fed unchecked values into the
  // allocation sizes and int arithmetic below).
  int max_running = argc > 3 ? (int)knob_int("max_running", argv[3], 1, 4096) : 64;
  int step_tokens = argc > 4 ? (int)knob_int("step_tokens", argv[4], 1, 1 << 20) : 2048;
  double kv_gib = argc > 5 ? knob_num("kv_gib", argv[5], -1, 1 << 20) : 96;
  int snapshots = argc > 6 ? (int)knob_int("snapshots", argv[6], 0, 1 << 16) : 96;
  int max_ctx = argc > 7 ? (int)knob_int("max_ctx", argv[7], KV_BLOCK, 1 << 24) : 131072;
  if (strlen(argv[2]) >= sizeof(sockaddr_un::sun_path)) { fprintf(stderr, "inferd: socket path too long\n"); return 1; }
  signal(SIGPIPE, SIG_IGN);
  sigset_t term;  // SIGTERM / SIGINT go to the shutdown thread (blocked here, before any thread exists)
  sigemptyset(&term);
  sigaddset(&term, SIGTERM);
  sigaddset(&term, SIGINT);
  pthread_sigmask(SIG_BLOCK, &term, nullptr);
  @autoreleasepool {
    Gpu g(std::string(knob::raw(KN::INFERD_HOME) ? knob::raw(KN::INFERD_HOME) : ".") + "/build/core.metallib");
    Checkpoint ck(argv[1]);
    // The cache layout before loading (src/registry.h): KV8 / KV4 decided as the model will (int8 values + a float
    // scale; KV4: signed nibbles + KV8's scales), so the pool is sized from what one block costs in every paged cache.
    const std::string family = family_for(ck.config);
    size_t block_bytes = layout_for(ck.config).block_bytes();
    // Elastic KV (ELASTIC_KV, issue #24; src/core/kv_ledger.h): the KV pool is a fixed virtual block space whose extents
    // are mapped as it grows and given back as it shrinks, inside a budget shared with the other engines on this Mac
    // through a ledger file. kv_gib (or KV_MIN_GIB) is the minimum. Off by default: nothing below runs without it.
    const bool elastic = knob::on(KN::ELASTIC_KV);
    kvl::ElasticKV ek;
    std::unique_ptr<kvl::Ledger> ledger;
    if (elastic) {
      std::string lp = knob::text(KN::KV_LEDGER, "");
      if (lp.empty()) lp = std::string(NSHomeDirectory().UTF8String) + "/.inferd/kv-budget.json";
      ledger = std::make_unique<kvl::Ledger>(lp);
      ek.ledger = ledger.get();
      ek.key = argv[2];
      ek.me.pid = (long)getpid();
      ek.me.model = argv[1];
      ek.me.state = "starting";
      ek.cold_s = knob::strictf(KN::ELASTIC_COLD_S);
      ek.budget = knob::strictf(KN::KV_SHARED_GIB);
      ek.device = g.dev.recommendedMaxWorkingSetSize / (double)(1ull << 30);
      // Until the model is loaded, its fixed memory is an estimate (the weights + 15% + 2 GiB): the other engines stop
      // growing into it, and give back what they hold above their minimum if the machine has no room for it.
      double wbytes = 0;
      for (auto& [name, ti] : ck.t) wbytes += ti.nbytes;
      ek.me.fixed = wbytes * 1.15 / (1ull << 30) + 2;
      ek.headroom = ek.device > 64 ? 0.12 * ek.device : 1.5;
      double short_gib = 0;
      ledger->with(ek.key, [&](kvl::View& v) {
        ek.fill_machine(v);
        v.inst[ek.key] = ek.me;
        ek.me.hb = kvl::now_s();
        v.inst[ek.key].hb = ek.me.hb;
        short_gib = std::max(0.0, -v.unheld());
        return true;
      });
      printf("inferd: elastic KV: ledger %s, registered (estimated fixed %.1f GiB)%s\n", lp.c_str(), ek.me.fixed,
             short_gib > 0 ? "; asking the other engines for room" : "");
      const double wait_s = knob::strictf(KN::ELASTIC_START_WAIT_S), t0 = kvl::now_s();
      while (short_gib > 0 && kvl::now_s() - t0 < wait_s) {
        ek.post_want(short_gib, "start-up: weights");
        ledger->with(ek.key, [&](kvl::View& v) {
          ek.me.hb = kvl::now_s();
          v.inst[ek.key] = ek.me;
          short_gib = std::max(0.0, -v.unheld());
          return true;
        });
        if (short_gib > 0) usleep(200000);
      }
      ek.post_want(0, "");
      if (short_gib > 0)
        printf("inferd: elastic KV: WARNING: the machine is still %.1f GiB short for this model after %.0f s\n", short_gib, wait_s);
    }
    // kv_gib <= 0: size the pool from what the model, drafter, state slots and scratch leave of Metal's working-set
    // budget (recommendedMaxWorkingSetSize, the stock GPU limit), less a margin (KV_MARGIN_GIB, 1.5), as Splash does.
    const bool auto_kv = kv_gib <= 0;
    if (!auto_kv && kv_gib * (1ull << 30) / block_bytes > (1 << 28)) { fprintf(stderr, "inferd: kv_gib too large\n"); return 1; }
    // The pool is allocated once everything else is (also for an explicit kv_gib, since 8 Nov), so it can be fitted to
    // the budget: req_blocks is the explicit request, n_blocks what exists until alloc_kv below.
    const int req_blocks = auto_kv ? 0 : (int)(kv_gib * (1ull << 30) / block_bytes);
    int n_blocks = 4;
    int max_blocks = max_ctx / KV_BLOCK + 1;
    const double gib = 1ull << 30;
    // PREFILL_STEP: rows a step may hold while nothing decodes (Scheduler::prefill_step); default 8,192 for Flash-Next
    const int prefill_step = (int)knob::strict(KN::PREFILL_STEP, family == "qwen4" ? 8192 : 0);
    LinearOps::pf8_defer = true;  // PF8 auto: decided below, once the KV need is known
    std::unique_ptr<Model> model =
        make_model(g, ck, {std::max(step_tokens, prefill_step) + max_running * kMaxBlock, max_running, max_running + snapshots,
                           n_blocks, max_blocks});
    Model& m = *model;  // the runtime's view: sizing, the scheduler, the SSD tier, the protocol
    const core::ModelInfo mi = m.info();
    // Qwen35-specific until the weight-copy policy (PF8/QA8) becomes the model's memory policy: the PF8/QA8 decisions
    // below. (The drafters went behind spec::Drafter / TargetTaps in refactor P13.)
    Qwen35& q = *m.as<Qwen35>();
    const double after_model = g.dev.currentAllocatedSize / gib - n_blocks * (double)block_bytes / gib;  // less the KV pool
    const double pf8_in_model = q.lin.pf8_bytes / gib;  // copies made at construction (PF8=1 forced)
    // The drafter (src/spec/make.h): Flash-Next's MTP head or DFlash2 (DRAFT), behind spec::Drafter; it sizes the
    // verify scratch now, before the KV pool. `drafter` is its block-drafter view (the SSD tier's identity and rings).
    // DRAFT_KV_CTX (lane pf082m): every buffer the drafter and its verify scratch allocate is tracked, so the start can
    // drop a DFlash2 drafter below if the KV pool it leaves would not hold max_running x DRAFT_KV_CTX tokens.
    std::vector<id<MTLBuffer>> draft_bufs;
    g.track = &draft_bufs;
    const double before_draft = g.dev.currentAllocatedSize / (double)(1ull << 30);
    // Its own autorelease pool: the command buffers it commits at load (flips, ring zeroing) are autoreleased and retain
    // every buffer they bound until their pool drains; inside main's pool a dropped drafter kept ~0.3 GiB (M6, b16).
    std::unique_ptr<spec::Drafter> draft;
    @autoreleasepool { draft = spec::make_drafter(g, m, max_running); }
    g.track = nullptr;
    spec::BlockDrafter* drafter = draft ? draft->as_block() : nullptr;
    const double budget = g.dev.recommendedMaxWorkingSetSize / gib;
    // The Neural Engine split's surfaces and the ANE service's own buffers are outside Metal's count (ANE_MARGIN_GIB,
    // 0.5: on the M6 wired memory with the split was ~0.3 GiB above Metal's count; 2.5 starved the KV pool, 4x slower).
    const double ane_margin = knob::strictf(KN::ANE_MARGIN_GIB);
    // Headroom: 1.5 GiB on small machines (their budgets fit as measured); 12% of the budget above 64 GiB, because
    // filling the Studio's 224 GiB to 222.5 made requests stall (a 20-token request took 37 s; a first request
    // hung on 2026-11-01) as the OS, file cache and front end compete for the rest (Codex review F03).
    const double base_margin = budget > 64 ? 0.12 * budget : 1.5;
    // Images (VISION=1, set when the server will take image requests): the front end runs the vision tower in its own
    // MLX process, outside this budget, so leave room for its weights and activations (VISION_MARGIN_GIB: 1 on
    // budgets up to 64 GiB, 0 above, where the 12% margin covers it; measured 1.15 GiB on the M6). Without it the M4
    // Pro's KV pool grew into the space the drafter cut freed and 4 concurrent OCR agents hit a GPU out-of-memory
    // step failure (2026-11-02). Opt-in, because the front end loads the tower only on the first image request: a
    // reserve keyed on the checkpoint alone cost text-only fleets on the 32 GB M6 ~40% of their KV pool.
    const bool vision_on = knob::on(KN::VISION) && ck.config.has("vision_config");
    const double vision_margin = knob::strictf(KN::VISION_MARGIN_GIB, !vision_on ? 0.0 : budget > 64 ? 0.0 : 1.0);
    const double margin = knob::strictf(KN::KV_MARGIN_GIB, base_margin) + (q.ane ? ane_margin : 0) + vision_margin;
    // PF8 (group-free int8 prefill GEMMs, Qwen35::pf8): forced by PF8=0/1; otherwise on when the GPU has neural
    // accelerators and the KV pool left after the int8 copies still holds PF8_KV_FRAC (1.0) x max_running x max_ctx
    // tokens (auto KV), or the budget keeps 8% headroom beside an explicit pool. 64 GB Macs: the 27B's 22.7 GiB of
    // copies would take most of a ~28 GiB pool, so it stays off there unless forced.
    // QA8 (int8 activations x the packed 4-bit weights, Qwen35::qa8; no copy): QA8=0/1 forces; auto = on with neural
    // accelerators unless PF8=1 forces PF8, off for Flash-Next. Decided before PF8 (an auto PF8 stays off where QA8 is on:
    // QA8 is faster on the Studio and needs no copies) and before the KV pool, so its activation scratch is counted.
    std::string qa8_why;
    {
      const bool forced = q.lin.qa8_on >= 0;
      if (!forced) q.lin.qa8_on = q.lin.qa8_auto();
      if (q.lin.qa8_on > 0) q.lin.qa8_prepare();
      char buf[192];
      if (forced) snprintf(buf, sizeof buf, "%s (QA8=%d%s)", q.lin.qa8_on > 0 ? "on" : "off", q.lin.qa8_on,
                           q.lin.qa8_on > 0 ? "" : "; an opt-in: W4A8=1 QA8=1, cost in --print-config");
      else snprintf(buf, sizeof buf, "%s (auto: %s)", q.lin.qa8_on > 0 ? "on" : "off",
                    !q.g.nax ? "no neural accelerators" : q.cfg.qwen4 ? "not for Flash-Next" : q.lin.pf8_on > 0 ? "PF8=1 forces PF8"
                    : q.lin.qa8_on > 0 ? "neural accelerators, no weight copy" : "no flipped 4-bit linears (W4A8=0 or not 4-bit)");
      qa8_why = buf;
      knob::note(KN::QA8, q.lin.qa8_on, !forced);
    }
    std::string pf8_why;
    {
      const double copies = q.lin.pf8_estimate() / gib;
      const double need = (double)((long)max_running * max_ctx / KV_BLOCK + 1) * block_bytes / gib *
                          knob::strictf(KN::PF8_KV_FRAC);
      const double used0 = g.dev.currentAllocatedSize / gib - n_blocks * (double)block_bytes / gib;
      char buf[256];
      if (q.lin.pf8_on < 0 && q.cfg.qwen4) {  // Flash-Next: opt-in (32k tail KL 0.0229 vs 0.0205 off, top-1 94.8 vs 95.5%)
        q.lin.pf8_on = 0;
        snprintf(buf, sizeof buf, "off (Flash-Next default; PF8=1 to enable)");
      } else if (q.lin.pf8_on < 0 && q.lin.qa8_on > 0) {  // QA8 does the large steps without the copies
        q.lin.pf8_on = 0;
        snprintf(buf, sizeof buf, "off (auto: QA8 is on; PF8=1 to force)");
      } else if (q.lin.pf8_on < 0) {
        // the same margin the auto KV sizing below keeps (KV_MARGIN_GIB, the ANE split, VISION_MARGIN_GIB for a vision
        // tower in the front end), so PF8 never takes room a vision checkpoint needs
        const double room = auto_kv ? budget - used0 - margin - copies
                                    : budget - g.dev.currentAllocatedSize / gib - req_blocks * (double)block_bytes / gib -
                                      copies - 0.08 * budget - vision_margin;
        const bool ok = g.nax && (auto_kv ? room >= need : room >= 0);
        q.lin.pf8_on = ok;
        snprintf(buf, sizeof buf, "%s (auto: %s; KV room after copies %.1f GiB, need %.1f for %d x %d tokens)", ok ? "on" : "off",
                 !g.nax ? "no neural accelerators" : ok ? "fits" : "the copies would shrink the KV pool", room, need, max_running, max_ctx);
      } else {
        snprintf(buf, sizeof buf, "%s (PF8=%d%s)", q.lin.pf8_on > 0 ? "on" : "off", q.lin.pf8_on,
                 q.lin.pf8_on > 0 ? "" : "; an opt-in, never automatic: W4A8=1 PF8=1, or PF8=-1 for the room rule");
      }
      pf8_why = buf;
      knob::note(KN::PF8, q.lin.pf8_on, !knob::set(KN::PF8));
      if (q.lin.pf8_on > 0) q.lin.pf8_prepare(q.lin.pf8_list);
    }
    q.log_gemm_paths();
    // DRAFT_KV_CTX (lane pf082m, 21 Dec): with an auto-sized pool, drop a DFlash2 drafter when the pool left with it
    // would hold fewer than max_running x DRAFT_KV_CTX tokens (run.sh passes the agents' context). On the 32 GB M6 the
    // drafter's ~0.7 GiB cut the pool below the agents' contexts at 4 x 16k / 8 x 8k (quick64 70.6 / 58.2 tok/s against
    // 88.4 / 88.1 without it) while it won where they fit (4 x 8k 143.3 vs 85.6); run.sh's own estimate was 0.1-0.15 GiB
    // off, too coarse for cells 0.03 GiB apart, so the decision is made here on the allocator's numbers.
    if (const int dctx = (int)knob::i(KN::DRAFT_KV_CTX); dctx > 0 && auto_kv && !elastic && dynamic_cast<DFlash2*>(draft.get())) {
      const double used_with = g.dev.currentAllocatedSize / gib - n_blocks * (double)block_bytes / gib;
      const double cost = used_with - (before_draft - n_blocks * (double)block_bytes / gib);
      const double have = std::floor((budget - used_with - margin) * gib / block_bytes) * KV_BLOCK;
      const double need = (double)max_running * ((dctx + KV_BLOCK - 1) / KV_BLOCK) * KV_BLOCK;
      if (have < need) {
        if (!m.disable_spec()) {
          printf("inferd: DRAFT_KV_CTX: the pool with the drafter holds %.0f tokens, below %d x %d, but this model cannot "
                 "drop its drafter here; kept\n", have, max_running, dctx);
        } else {
          draft.reset();
          drafter = nullptr;
          for (id<MTLBuffer> b : draft_bufs) g.release(b);
          draft_bufs.clear();
          printf("inferd: drafter: dropped (DRAFT_KV_CTX): with it the KV pool would hold %.0f tokens, below %d sequences x "
                 "%d; it cost %.2f GiB, now %.2f GiB allocated\n", have, max_running, dctx, cost,
                 g.dev.currentAllocatedSize / gib - n_blocks * (double)block_bytes / gib);
        }
      } else {
        printf("inferd: DRAFT_KV_CTX: the KV pool with the drafter holds %.0f tokens >= %d x %d: kept\n", have, max_running, dctx);
      }
    }
    draft_bufs.clear();
    const double used = g.dev.currentAllocatedSize / gib - n_blocks * (double)block_bytes / gib;
    // With bf16 KV (the exact preset's default), 8-bit KV holds about twice the tokens in the same memory.
    // The hint goes on every message about KV room while the preset (not the user or a model rule) chose bf16.
    const std::string kv8_hint = !mi.kv8 && !mi.kv4 && knob::g_from_preset.count("KV8")
        ? std::string(" (bf16 KV from --preset ") + knob::g_preset + ": --preset fast or KV8=1 holds ~2x the tokens)" : "";
    std::string kv_fit;  // an explicit pool over Metal's working-set budget: a warning, or (KV_FIT=1) lowered to fit
    if (elastic) {
      // The minimum, the virtual space (KV_MAX_GIB: the shared budget, else what the GPU budget leaves this engine), and
      // the start: the minimum is committed through the ledger, waiting for other engines to give back if they must.
      const double min_gib = knob::set(KN::KV_MIN_GIB) ? knob::strictf(KN::KV_MIN_GIB) : std::max(0.0, kv_gib);
      const double shared = knob::strictf(KN::KV_SHARED_GIB);
      const double dflt_max = shared > 0 ? shared : budget - used - margin;
      const double max_gib = knob::set(KN::KV_MAX_GIB) ? knob::strictf(KN::KV_MAX_GIB) : dflt_max;
      const int E = (int)knob::strict(KN::ELASTIC_EXTENT);
      const int page_kb = (int)knob::strict(KN::ELASTIC_PAGE_KB);
      const int nb = (int)std::min<double>(std::floor(max_gib * gib / block_bytes / E) * E, (double)(1 << 28) / E * E);
      if (nb < E || max_gib < min_gib) {
        fprintf(stderr, "inferd: elastic KV: no room: max %.1f GiB (one extent is %d blocks, %.2f GiB), min %.1f GiB\n", max_gib,
                E, E * (double)block_bytes / gib, min_gib);
        ek.leave();
        return 1;
      }
      if (const std::string why = m.alloc_kv_elastic(nb, E, page_kb); !why.empty()) {
        fprintf(stderr, "inferd: elastic KV: %s\n", why.c_str());
        ek.leave();
        return 1;
      }
      n_blocks = nb;
      ek.setup(nb, E, m.kv_extent_bytes(), min_gib, max_gib);
      ek.commit = [&m](int e, bool on) { return m.kv_extent(e, on); };
      ek.me.fixed = used;
      ek.me.state = "serving";
      ek.headroom = margin;
      const double wait_s = knob::strictf(KN::ELASTIC_START_WAIT_S), t0 = kvl::now_s();
      int need = ek.min_ext;
      while (need > 0) {
        const int g1 = ek.grantable(need);
        need -= ek.commit_lowest(g1);
        if (need <= 0) break;
        if (kvl::now_s() - t0 > wait_s) {
          fprintf(stderr, "inferd: elastic KV: the minimum (%.1f GiB) is not available after %.0f s: %d extents short (other "
                  "engines hold the budget; see %s)\n", ek.me.min, wait_s, need, ledger->path.c_str());
          ek.leave();
          return 1;
        }
        ek.post_want(need * kvl::ElasticKV::gib(ek.ext_bytes), "start-up: minimum");
        ek.sync();
        usleep(200000);
      }
      ek.post_want(0, "");
      ek.sync();
      printf("inferd: elastic KV: %d blocks virtual (%.1f GiB, %d extents of %d blocks = %.3f GiB physical, %d KiB pages), "
             "min %.1f GiB, max %.1f GiB, committed %.1f GiB; shared KV budget %.1f GiB (%s), headroom %.1f GiB\n", nb,
             nb * (double)block_bytes / gib, ek.n_ext, E, kvl::ElasticKV::gib(ek.ext_bytes), page_kb, ek.me.min, ek.me.max,
             ek.committed_gib(), ek.last.kv_budget(), shared > 0 ? "KV_SHARED_GIB" : "GPU budget less every engine's fixed memory",
             ek.headroom);
    } else {
    if (auto_kv) {
      n_blocks = (int)std::min<double>((budget - used - margin) * gib / block_bytes, 1 << 28);
      if (n_blocks < 64) {  // Codex review F03: never force a pool the budget does not hold
        fprintf(stderr, "inferd: no room for a KV pool: budget %.1f GiB, %.1f used, %.1f margin (lower max_running/snapshots, "
                        "or set kv_gib explicitly)%s\n", budget, used, margin, kv8_hint.c_str());
        return 1;
      }
      m.alloc_kv(n_blocks);
      if (vision_margin > 0) printf("inferd: KV sizing leaves %.1f GiB for the front end's vision tower (VISION=1 / VISION_MARGIN_GIB)\n", vision_margin);
    }
    if (!auto_kv) {
      // 8 Nov, Studio, Flash-Next 160 x 16k (results/s128-2026-11-07): 229.6 GiB allocated on a 222.7 GiB budget ran 1,420
      // tok/s with the GPU ~80% busy and inferd at 33-61% CPU; with RESIDENCY=1 it ran out of GPU memory. Fitted by
      // giving up snapshot slots (288 instead of 352, KV kept at 52 GiB) it ran 1,655.8 (5 runs); fitted by lowering
      // the KV pool instead (KV_FIT=1: 52 -> 45.2 GiB, 2.6M tokens for ~2.9M of contexts) only 494, every round
      // re-reading evicted contexts. So the default warns and says what to lower; KV_FIT=1 lowers the pool. No margin
      // here: an explicit pool keeps its size up to the budget itself.
      const int fit_blocks = (int)std::min<double>((budget - used) * gib / block_bytes, 1 << 28);
      const bool fit = knob::on(KN::KV_FIT);
      n_blocks = req_blocks;
      char buf[512];
      if (req_blocks > fit_blocks && fit) {
        if (fit_blocks < 64) {
          fprintf(stderr, "inferd: no room for a KV pool inside the GPU budget (%.1f GiB, %.1f used): lower max_running or "
                          "snapshots, or KV_FIT=0 to allocate over it%s\n", budget, used, kv8_hint.c_str());
          return 1;
        }
        n_blocks = fit_blocks;
        snprintf(buf, sizeof buf, "inferd: KV pool lowered from %.1f to %.1f GiB to stay inside the GPU budget (%.1f GiB, "
                 "KV_FIT=1)%s\n", req_blocks * (double)block_bytes / gib, n_blocks * (double)block_bytes / gib, budget, kv8_hint.c_str());
        kv_fit = buf;
      } else if (req_blocks > fit_blocks) {
        snprintf(buf, sizeof buf, "inferd: WARNING: the allocation is %.1f GiB over the GPU budget (%.1f GiB): expect stalls "
                 "or GPU out-of-memory errors. Lower snapshots first (%.2f GiB a slot), then kv_gib, or pass 0 for kv_gib to "
                 "size the pool automatically (KV_FIT=1 lowers the pool to fit)%s\n",
                 (req_blocks - fit_blocks) * (double)block_bytes / gib, budget, m.slot_bytes() / gib, kv8_hint.c_str());
        kv_fit = buf;
      }
      m.alloc_kv(n_blocks);
    }
    }  // !elastic
    if (!kv_fit.empty()) fputs(kv_fit.c_str(), stdout);
    if (!kv8_hint.empty() && (double)n_blocks * KV_BLOCK < (double)max_running * max_ctx)
      printf("inferd: note: the KV pool holds %.1fM tokens, less than max_running x max_ctx = %.1fM%s\n",
             n_blocks * (double)KV_BLOCK / 1e6, (double)max_running * max_ctx / 1e6, kv8_hint.c_str());
    if (!elastic && (long)(n_blocks - 1) * KV_BLOCK < (long)max_ctx)  // q4-gap 16 Dec: say it at start, not per request
      printf("inferd: WARNING: the KV pool holds %ld tokens, less than one request's max context (%d): longer prompts are "
             "refused (context_length_exceeded)%s\n", (long)(n_blocks - 1) * KV_BLOCK, max_ctx, kv8_hint.c_str());
    printf("inferd: memory: GPU budget %.1f GiB; model + state + scratch %.1f, drafter %.1f, PF8 %.1f, KV %.1f%s -> %.1f allocated\n",
           budget, after_model - pf8_in_model, used - after_model - (q.lin.pf8_bytes / gib - pf8_in_model), q.lin.pf8_bytes / gib,
           elastic ? ek.committed_gib() : n_blocks * (double)block_bytes / gib, elastic ? " (elastic: committed)" : auto_kv ? " (auto)" : "",
           g.dev.currentAllocatedSize / gib);
    printf("inferd: %s KV, %d KV blocks (%.0f GiB, %.1fM tokens), %d slots (%.1f GiB state), max ctx %d\n", mi.kv4 ? "4-bit" : mi.kv8 ? "8-bit" : "bf16", n_blocks,
           n_blocks * (double)block_bytes / (1ull << 30), n_blocks * (double)KV_BLOCK / 1e6, m.capacity().n_slots,
           m.capacity().n_slots * (double)m.slot_bytes() / (1ull << 30), max_ctx);
    printf("inferd: PF8: %s, copies %.2f GiB%s, KV %.1f GiB\n", pf8_why.c_str(), (q.lin.pf8_on > 0 ? q.lin.pf8_bytes : q.lin.pf8_estimate()) / gib,
           q.lin.pf8_on > 0 ? "" : " (not made)", n_blocks * (double)block_bytes / gib);
    printf("inferd: QA8 (int8-activation prefill GEMM on the packed 4-bit weights): %s, scratch %.2f GiB, steps >= %d rows\n",
           qa8_why.c_str(), q.lin.qa8_on > 0 ? q.lin.qa8_bytes() / gib : 0.0, q.lin.qa8_min);
    metal::Backend backend(g);  // the device facet the scheduler records steps through (refactor P15)
    Scheduler sch(m, backend, max_running, step_tokens, 16, draft.get());
    if (elastic) sch.ek_attach(&ek);
    sch.ctx_limit = max_ctx;
    {  // request line and inbox bounds (R02, see Msg): a max_ctx prompt of tokens, as image rows when there is a tower
      const double row = 64 + (ck.config.has("vision_config") ? mi.hidden * 2 * 4.0 / 3 : 0);
      const long long dflt = (long long)std::clamp(max_ctx * row / (1 << 20) + 16, 64.0, 4096.0);
      max_line = (size_t)knob::strict(KN::INFERD_MAX_LINE_MIB, dflt) << 20;
      // the inbox holds parsed requests: each token costs a json::Value (120 B) on top of its text, so 512 MiB held only
      // ~460 requests of 9.5k tokens and 512 agents at 8k were refused "inbox full" on their second turn (Mac Studio M5 Ultra,
      // 4 Dec 2026): the default also covers every running sequence sending a max_ctx prompt at once
      const long long per_req = (long long)((max_ctx * (sizeof(json::Value) + 8.0)) / (1 << 20)) + 1;
      max_inbox = (size_t)knob::strict(KN::INFERD_INBOX_MIB, std::max<long long>({512, dflt, (long long)max_running * per_req})) << 20;
    }
    const size_t max_out = (size_t)knob::strict(KN::INFERD_OUT_MIB) << 20;
    const double out_stall = knob::strictf(KN::INFERD_OUT_STALL_S);
    sch.prefill_step = prefill_step;
    if (knob::raw(KN::SPILL_DIR) && *knob::raw(KN::SPILL_DIR) && !mi.spill) {
      // Codex review R09 / plan §4 #5. Since P9 the tier writes what the cache layout describes (per-layer KV shapes,
      // GLM-5.3's latent and indexer planes, Flash-Next's PLE history), but each model stays refused until a restored
      // turn is shown identical on it (GLM-5.3: not deterministic until its TopK tie fix; Flash-Next: its MTP fold
      // state is not in the layout). Gemma-4 is enabled since 21 Nov: P9c's region walk round-trips the 31B's
      // restored-turn logits bit-identically (exact / fast / KV8, 1- and 8-row tails; results/p0-minis-2026-11-21).
      fprintf(stderr, "inferd: SPILL_DIR ignored: the SSD tier does not support this model yet\n");
    } else if (knob::raw(KN::SPILL_DIR) && *knob::raw(KN::SPILL_DIR)) {
      double gib = knob::strictf(KN::SPILL_GIB);
      std::string id = std::string("model ") + argv[1] + "\ndraft " + (drafter ? knob::raw(KN::DRAFT) : "none") +
                       " bits " + knob::text(KN::DRAFT_BITS, "4") +
                       "\ncontent " + SpillTier::content_id(argv[1]) + " " +  // replaced weights: a new identity (S07)
                       (drafter ? SpillTier::content_id(knob::raw(KN::DRAFT)) : "none");
      sch.spill = new SpillTier(m, drafter, knob::raw(KN::SPILL_DIR), gib, id);
      if (sch.spill->siblings.removed || sch.spill->siblings.kept)
        printf("inferd: SSD tier: %zu stopped tiers of other ports removed (%.2f GiB, idle over SNAP_FOREIGN_DAYS), %zu left "
               "alone (%.2f GiB)\n", sch.spill->siblings.removed, sch.spill->siblings.removed_bytes / 1073741824.0,
               sch.spill->siblings.kept, sch.spill->siblings.kept_bytes / 1073741824.0);
      if (sch.spill->quota_capped())
        printf("inferd: SSD tier quota %.1f GiB instead of SPILL_GIB %.0f: %.1f GiB free on its volume (SPILL_FREE_PCT %g, "
               "SPILL_FREE_FLOOR_GIB %g)\n", sch.spill->quota / 1073741824.0, gib, sch.spill->free_at_start / 1073741824.0,
               knob::strictf(KN::SPILL_FREE_PCT), knob::strictf(KN::SPILL_FREE_FLOOR_GIB));
      if (!sch.spill->fits(64)) {  // not even one 2k-token context: every spill would fail
        printf("inferd: SSD tier off: its quota (%.2f GiB) does not hold one 2k-token context\n", sch.spill->quota / 1073741824.0);
        delete sch.spill;  // a non-persistent tier removes its directory; a persistent one keeps its files
        sch.spill = nullptr;
      }
    }
    if (sch.spill) {
      if (sch.spill->n_expired)
        printf("inferd: SSD tier: %zu recovered contexts expired at start (%.2f GiB)\n", sch.spill->n_expired,
               sch.spill->bytes_expired / 1073741824.0);
      printf("inferd: SSD tier clean-up: %s\n", sch.spill->pol.describe().c_str());
      if (sch.spill->persist)
        printf("inferd: SSD tier is persistent: %zu contexts recovered (%.1f GiB)\n", sch.spill->n_recovered,
               sch.spill->used / 1073741824.0);
      printf("inferd: SSD tier in %s (%.0f GiB, %.1f MiB per block + %.0f MiB state per context)\n", sch.spill->dir.c_str(),
             sch.spill->quota / 1073741824.0,
             sch.spill->block_bytes() / 1048576.0, sch.spill->state_bytes() / 1048576.0);
    }

    // Warm-up (WARMUP, default 1; 0 off), before the socket listens. The first request after a start paid for the
    // process's first use of its buffers on the GPU: the first command buffers that bind the weights (with PF8 on, also
    // the 22.7 GiB of int8 copies) wait ~0.3 s each on the CPU before the GPU starts (macOS making the allocations
    // resident: wired memory went 2.3 -> 29.7 GiB in that request). M5 Pro, PF8 on: TTFT 3.8-4.1 s for a 0.5k prompt
    // against 1.0 s for the second request (2026-11-03). It is once per process: a request after 5 minutes idle took
    // 0.98 s. Pipeline creation is not it (57 pipelines in 10 ms, from Metal's shader cache). Two throwaway greedy
    // requests on a scratch Scheduler run the paths a turn takes: a prompt that prefills in one step of >= PF8_MIN rows
    // (the PF8 or MLX qmm GEMMs, flash attention, GDN prefill) and a short tail chunk (W4A8) as the prompt-end snapshot
    // splits it, the snapshot copy, speculative verify steps up to a decode snapshot (SNAP_GEN, 128-token boundary),
    // then a 24-token prompt. The scratch Scheduler (its prefix trie, snapshots, block tuner, statistics) is discarded:
    // the real one starts with every slot and KV block free and an empty prefix cache. The state slots and KV blocks
    // the warm-up wrote are overwritten before they are read, as after any finished request.
    if (knob::strict(KN::WARMUP)) {
      const auto t0 = std::chrono::steady_clock::now();
      const int p0 = g.pso_created;
      const double pms0 = g.pso_ms;
      Scheduler w(m, backend, max_running, step_tokens, 16, draft.get());
      if (elastic) w.ek_attach(&ek);
      w.ctx_limit = max_ctx;
      w.prefill_step = prefill_step;
      w.emit = [](const Event&) {};
      const int vocab_ok = std::min(mi.vocab, 150000);  // ordinary text token ids
      // 637 at PF8_MIN 512: a 608-row step, a 29-row tail, a decode snapshot at 640 within the 8 generated tokens
      const int len0 = std::min((std::max(q.lin.pf8_min, 32) + 32 + 127) / 128 * 128 - 3, std::max(32, max_ctx - 64));
      const int lens[2] = {len0, 24};
      int steps = 0;
      for (int k = 0; k < 2; k++) {
        Request r;
        r.id = k + 1;
        for (int i = 0; i < lens[k]; i++) r.prompt.push_back(1000 + (int)((i * 7919u + k * 104729u) % (unsigned)(vocab_ok - 1000)));
        r.max_tokens = 8;
        r.gen_snap = true;
        w.submit(std::move(r));
        while (!w.idle()) {
          @autoreleasepool { w.step(); }
          if (++steps > 256) { fprintf(stderr, "inferd: warm-up did not finish in 256 steps\n"); break; }
        }
      }
      while (!w.running.empty()) w.finish(w.running.size() - 1, "cancelled");
      w.waiting.clear();
      printf("inferd: warm-up: %d + %d-token prompts, 8 tokens each (%d steps; PF8 %s, %s), %d pipelines created "
             "(%.0f ms), %.2f s (WARMUP=0 disables)\n", lens[0], lens[1], steps, q.lin.pf8_on > 0 ? "on" : "off",
             draft ? (draft->autoregressive() ? "MTP verify" : "DFlash2 verify") : "no drafter", g.pso_created - p0, g.pso_ms - pms0,
             std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    }
    knob::print_if_requested();  // --print-config: every knob as this server resolved it, then exit

    // Shutdown: with a persistent SSD tier, write every cached context it lacks first, so a restart resumes them.
    std::thread([&sch, term] {
      int sig = 0;
      sigwait(&term, &sig);
      stopping = true;
      std::lock_guard<std::mutex> l(sch_mu);
      if (sch.spill && sch.spill->persist) {
        auto t0 = std::chrono::steady_clock::now();
        size_t n = sch.spill_all();
        sch.spill->wait_all();  // SPILL_ASYNC: every queued write on disk before _exit
        printf("inferd: flushed %zu contexts to the SSD tier in %.1f s (%zu on disk, %.1f GiB)\n", n,
               std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(), sch.spill->entries.size(),
               sch.spill->used / 1073741824.0);
      } else if (sch.spill) {  // IDEAS #170: _exit skips the destructor, so a stopped server used to leave its files
        const size_t n = sch.spill->entries.size(), b = sch.spill->stop_clean();
        printf("inferd: SSD tier removed on stop: %zu contexts, %.2f GiB (%s)\n", n, b / 1073741824.0, sch.spill->dir.c_str());
      }
      if (sch.ek) sch.ek->leave();  // elastic KV: our lease goes back to the shared budget
      fflush(stdout);
      fflush(stderr);
      _exit(0);
    }).detach();
    // SSD tier expiry (SNAP_TTL_H, 0.8.3): every SNAP_SWEEP_S, between steps (the scheduler lock), idle or busy.
    if (sch.spill && sch.spill->pol.any() && sch.spill->pol.sweep_s > 0)
      std::thread([&sch] {
        const double tick = std::min(30.0, sch.spill->pol.sweep_s);
        for (;;) {
          std::this_thread::sleep_for(std::chrono::milliseconds((long long)(tick * 1000)));
          if (stopping) return;
          std::lock_guard<std::mutex> l(sch_mu);
          if (stopping) return;
          const double t = tier_ttl::now();
          if (sch.spill && sch.spill->sweeper.due(sch.spill->pol, t)) sch.spill_expire(t);
        }
      }).detach();
    // Elastic KV: while the engine is idle (blocked waiting for input, so step() does not run), this thread publishes its
    // holdings and gives back what other engines want, under the scheduler lock. A busy engine does it in step().
    if (elastic)
      std::thread([&sch] {
        const auto tick = std::chrono::microseconds((long long)(knob::strictf(KN::ELASTIC_TICK_MS) * 1000));
        for (;;) {
          std::this_thread::sleep_for(tick);
          if (stopping) return;
          if (sch_mu.try_lock()) {
            if (sch.idle()) sch.ek_tick(true);
            sch_mu.unlock();
          }
        }
      }).detach();

    const int ls = srv::listen_unix(argv[2], 4, true);  // 0600: the engine socket is for this user only (Codex review F13)
    if (ls < 0) return 1;
    printf("inferd: listening on %s\n", argv[2]);

    // Opt-in MongrelKV v1/v2 native hydration (disabled by default unless INFERD_MONGREL_KV_DIR is set).
#ifdef INFERD_HAS_MONGRELKV
    try {
      auto mk_pol = inferd::mongrelkv::Policy::from_knobs();
      if (mk_pol.enabled()) {
        const size_t n_dirs = mk_pol.allowed_dirs.size();
        mk_pol.load_model_dir_base_fingerprint(argv[1]);
        const uint32_t ple_ng = q.ngram.ngram > 0 ? static_cast<uint32_t>(q.ngram.ngram) : 3u;
        auto mk_tgt = inferd::mongrelkv::TargetSpec::from_qwen35_config(
            q.cfg, mi.kv8, mi.kv4, mi.state_bf16, ple_ng, static_cast<uint32_t>(max_ctx));
        sch.mongrel_kv_hydrate = inferd::mongrelkv::make_scheduler_hydrator(
            std::move(mk_pol), std::move(mk_tgt), q.cfg.qsa_chunks(mi.kv8), q.cfg.qsa_ratio);
        printf("inferd: MongrelKV opt-in hydration enabled (%zu allowed dir(s), target %s)\n", n_dirs, mi.family.c_str());
      }
    } catch (const std::exception& e) {
      fprintf(stderr, "inferd: MongrelKV configuration error: %s\n", e.what());
      return 1;
    }
#endif

    // The request loop: srv::serve with the core Scheduler as its srv::Engine (S7d; tools/sched_engine.h since S8: the
    // request handling and the engine, shared with tools/schedloop_test.mm).
    srv::Engine eng = sched_srv::engine(sch, mi.vocab, sch_mu, stopping, max_line, max_inbox);
    for (;;) {
      int fd = accept(ls, nullptr, nullptr);
      if (fd < 0) continue;
      sched_srv::serve_client(eng, sch, fd, max_out, out_stall);  // until the client disconnects or is dropped; the socket is closed
      if (sch.spill && sch.spill->async)
        printf("inferd: SPILL_ASYNC: %.2f s in spill() (index + state copies), %.2f s waiting for the writer (%llu block "
               "allocations waited for it)\n", sch.spill->spill_s, sch.spill->async_wait_s, (unsigned long long)sch.stat_async_waits);
      printf("inferd: client disconnected (%d cached prefix blocks, %d snapshots; %.2f tokens per spec cycle; %llu preempted)\n",
             (int)sch.cache.nodes.size(), sch.snapshot_count,
             sch.stat_cycles ? (double)sch.stat_committed / sch.stat_cycles : 0.0, (unsigned long long)sch.stat_preempted);
      if (sch.picks)
        printf("inferd: pick ring: %llu tokens picked on the GPU, %llu fed from it%s\n", (unsigned long long)sch.stat_picks,
               (unsigned long long)sch.stat_feeds, sch.x1_check ? " (every one checked against the host)" : "");
      if (sch.look)
        printf("inferd: lookahead: %llu steps submitted ahead, %llu drains\n", (unsigned long long)sch.stat_look,
               (unsigned long long)sch.stat_drain);
      if (sch.stat_spec_sampled_rows || sch.stat_spec_refused)
        printf("inferd: speculative sampling: %llu rows committed, %llu of them sampled on the host (nucleus beyond %d "
               "candidates); %llu sampled requests not speculated (not exact on the GPU)\n",
               (unsigned long long)sch.stat_spec_sampled_rows, (unsigned long long)sch.stat_spec_host_rows, m.spec_caps().vtop_k,
               (unsigned long long)sch.stat_spec_refused);
      if (sch.stat_cap_armed)
        printf("inferd: SNAP_CAPTURE: %llu replay snapshots armed, %llu taken, %llu missed (commit short of the boundary), "
               "%llu without a slot\n", (unsigned long long)sch.stat_cap_armed, (unsigned long long)sch.stat_cap_taken,
               (unsigned long long)sch.stat_cap_missed, (unsigned long long)sch.stat_cap_noslot);
      if (sch.hold_wait > 0)
        printf("inferd: SNAP_HOLD_WAIT: %llu evictions had to take a waiting request's resume point\n",
               (unsigned long long)sch.stat_hold_broken);
      if (sch.stat_cap_check_same || sch.stat_cap_check_diff)
        printf("inferd: SNAP_CAPTURE_CHECK: %llu landed captures byte-identical to the sequence's state, %llu different\n",
               (unsigned long long)sch.stat_cap_check_same, (unsigned long long)sch.stat_cap_check_diff);
      if (sch.stat_grammar_fix)
        printf("inferd: structured output: %llu block tokens replaced by the grammar, %llu re-prefills\n",
               (unsigned long long)sch.stat_grammar_fix, (unsigned long long)sch.stat_grammar_rollback);
      if (sch.stat_copy_cycles)
        printf("inferd: copy drafts: %llu cycles, %.2f tokens per copy cycle\n", (unsigned long long)sch.stat_copy_cycles,
               (double)sch.stat_copy_committed / sch.stat_copy_cycles);
      if (sch.stat_fill_cycles)
        printf("inferd: fill rows: %llu spare verify rows in %llu cycles, %llu tokens committed from them\n",
               (unsigned long long)sch.stat_fill_rows, (unsigned long long)sch.stat_fill_cycles,
               (unsigned long long)sch.stat_fill_committed);
      if (sch.spill)
        printf("inferd: SSD tier: %llu spilled (%.1f GiB, %.1f s), %llu restored (%.1f GiB, %.1f s), %zu on disk\n",
               (unsigned long long)sch.spill->n_spilled, sch.spill->bytes_w / 1073741824.0, sch.spill->spill_s,
               (unsigned long long)sch.spill->n_restored, sch.spill->bytes_r / 1073741824.0, sch.spill->restore_s,
               sch.spill->entries.size());
    }
  }
}

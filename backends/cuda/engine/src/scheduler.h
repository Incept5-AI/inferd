// Continuous-batching scheduler: every step is one ragged target pass holding the decode (speculative verify)
// rows of all running sequences plus prefill chunks of admitted prompts, under a row budget.
#pragma once
#include <chrono>
#include <deque>
#include <functional>
#include <list>
#include <memory>
#include <set>
#include <unordered_set>
#include <algorithm>

#ifdef INK
#include "ink_drafter.h"  // Inkling 2 Mini (ink_inferd): its own Drafter (DSpark), same interface
#elif defined(GL)
#include "gl_drafter.h"  // Muse Glimmer 1.5 (gl_inferd): Meta's DFlash2 assistant (P2)
#elif defined(DS)
#include "ds_drafter.h"  // DeepSeek V4.1 (ds_inferd): no drafter yet
#else
#include "drafter.h"
#endif
#include "model.h"
#include "cuda_mongrelkv.h"
#include "sampler.h"
#include <map>
#include <random>
#ifdef FN
#include "copydraft.h"
#endif

struct Req {
  long id = 0;
  std::vector<int> prompt;
  int max_tokens = 256;
  float temperature = 0.f;
  // sampling (sampler.h; vLLM's fields): neutral values keep a request on the plain argmax path
  float top_p = 1.f, min_p = 0.f, rep = 1.f, pres = 0.f, freq = 0.f;
  int top_k = 0, min_tokens = 0, vlim = 0;
  uint32_t seed0 = 0, seed1 = 0;
  uint64_t seed = 0;    // the effective seed (sampler.h seed_key -> seed0 / seed1): the request's, or submit()'s draw
  bool seeded = false;  // the request carried a seed (submit() draws a fresh one otherwise)
  std::vector<std::pair<int, float>> bias;  // logit_bias
  // Thinking budget (thinkstop, 19 Dec; the Mac's src/core/logits_proc.h has the contract): until the reply writes tb_end,
  // output tokens tb_at, tb_at + 1, ... are forced to tb_force (a +1e6 logit bias on that row), the last one tb_end.
  int tb_at = -1, tb_end = -1;
  std::vector<int> tb_force;
  bool tb_done = false;  // the reply has written tb_end
  bool pen() const { return rep != 1.f || pres != 0.f || freq != 0.f; }
  bool sampled() const { return temperature >= 1e-5f || pen() || !bias.empty() || min_tokens > 0 || tb_at >= 0; }
  // images (2026-11-26): prompt ids >= vocab are image rows whose input embeddings come from img_emb
  std::vector<uint16_t> img_emb;  // bf16 [n image rows][hidden], prompt order
  std::vector<int> img_idx;       // [P]: row of img_emb for an image position, -1 otherwise (empty: no images); -2: omitted
  // Lazy image rows (packimg, 17 Dec; 0.7.9): the first embeds_skip image rows are not in img_emb. Admission checks that
  // the prefix it resumes from (a GPU snapshot or the tier) covers them all, else the request ends at once with
  // "error: embeds needed" and the front end resends it with every row. (No preemption here: an admitted sequence keeps
  // its pages, so admission is the only point that needs the rows.)
  int embeds_skip = 0;
  std::vector<int> mrope;         // empty, or [P][3] (t, h, w) M-RoPE positions of the prompt (27B)
  int rope_delta = 0;             // positions after the prompt: p + rope_delta (with mrope)
  std::unordered_set<int> stop;
  std::vector<int> snap_at;  // prompt positions worth a prefix-cache snapshot (sorted)
  bool prefix_waited = false;  // PREFIX_WAIT_MIN: counted once
  int turn_snap = -1;        // the final turn header's position (a conversation's own snapshot, not a shared hint)
  int src_len = 0;           // the snapshot this request restored from (length, hash), 0: none
  uint64_t src_hash = 0;
  std::vector<uint64_t> phash;  // SNAP_HOLD_WAIT: prefix hashes of the prompt while waiting ([L] = hash of [0, L))
  int cached = 0;            // prompt tokens restored from a snapshot
  bool gen_snap = false;     // the front end expects the next turn to re-render this reply token for token
  // Opt-in MongrelKV hydration (isolated from snapshots & snapshot tier; disabled by default).
  bool mongrel_kv = false;
  int mongrel_kv_prefix_tokens = 0;
  std::string mongrel_kv_salt;
  std::string mongrel_kv_sys_sha;
  std::vector<CudaMongrelKvPageSpec> mongrel_kv_pages;
  // runtime
  enum { WAIT, PREFILL, DECODE } state = WAIT;
  int slot = -1, prefilled = 0, pos = 0, bonus = 0, npend = 0, ngen = 0;
  std::vector<int> gen;      // every token emitted, stop token included: gen[i] sits at position prompt.size() + i
  std::vector<int> pages;
  bool cancelled = false;
  double t_arrive = 0, t_first = 0;
#ifdef FN
  CopyIndex copy;            // COPY_DRAFT: n-gram index over prompt + generated tokens (copydraft.h)
  std::vector<int> cdraft;   // COPY_DRAFT: this step's copy chain (verified instead of the MTP drafts), or empty
  int cmatch = 0;            // COPY_DRAFT: that chain's match length
#endif
};

// Callbacks: tokens produced for a request; request finished (reason: stop|length|cancelled|error: ...).
struct Snapshot {
  std::vector<int> toks;  // the prefix [0, L)
  uint64_t hash = 0;
  int sslot = -1;         // state slot (>= max_slots)
  std::vector<int> pages; // KV pages covering [0, L) (the last one a private copy when L is not page-aligned)
  double used = 0;
  long hits = 0;
  bool is_end = false;      // taken at the end of a turn (prompt + committed reply)
  bool superseded = false;  // a later snapshot of the same conversation extends it: evicted first
  bool turn = false;        // taken at a request's final turn header: one conversation's, never a shared system prompt
};

static inline uint64_t fnv_step(uint64_t h, int t) {
  for (int b = 0; b < 4; b++) h = (h ^ ((t >> (8 * b)) & 0xff)) * 1099511628211ULL;
  return h;
}

struct SchedSink {
  std::function<void(long id, const std::vector<int>& toks)> tokens;
  std::function<void(long id, const std::string& reason, int prompt_tokens, int completion_tokens, int cached)> done;
};

class Scheduler {
 public:
  Model& m;
  Drafter* dr;  // null: no speculation
  SchedSink sink;
  int max_slots, block, prefill_chunk, prefill_busy, max_ctx, prefill_solo = 0, prefill_tail = 0;
  std::list<std::shared_ptr<Req>> waiting, running;
  std::vector<int> free_slots, free_pages, page_ref, free_sslots;
  std::list<Snapshot> snaps;
  int min_snap = 256;
  int end_snap = 1;
  int snap_log = env_int("SNAP_LOG", 0);
  int step_log = env_int("STEP_LOG", 0);  // pf082s: per-step composition on stderr (diagnostic, default off)
  // SNAP_HOLD_WAIT (opt-in, host-only; inferd f18d131): eviction spares the snapshot each waiting request would resume
  // from (its deepest prefix snapshot) until nothing else is left. 0 = the old rule.
  int hold_wait = env_int("SNAP_HOLD_WAIT", 0);
#ifdef DS
  int tier_wt_end = env_int("DS_TIER_WT_END", 0);  // 1: end snapshots written through too (before 17 Dec)
#endif
  long stat_hold_spared = 0, stat_hold_broken = 0;  // evictions the hold redirected / that had to take a held snapshot
  // SNAP_PAGE_EVICT (opt-in, host-only): eviction for pages (admit, alloc_page) takes the snapshot that frees the most
  // pages (pages only it references), superseded-then-LRU as the tie-break; one that frees none only when nothing else is
  // left. Before, the LRU rule took snapshots whose pages running requests share (~1 page each) and emptied the pool
  // (64 x 16k, KV_GB=34: 40 evictions for 40 pages). With it, SNAP_HOLD_WAIT applies on the slot path only.
  int page_evict = env_int("SNAP_PAGE_EVICT", 0);
  // SNAP_PIN_MIN (tokens; 0 = off, the default): a snapshot at least this long (a knowledge pack's prefix) is evicted only
  // when no other snapshot can go, on the slot path and the page path. Eviction is otherwise LRU, so an idle pack lost its
  // GPU copy under agent load and its next question paid a multi-GB restore from disk (q4pack, 17 Dec).
  int pin_min = env_int("SNAP_PIN_MIN", 0);
  long stat_pin_evict = 0;
  bool pinned(const Snapshot& sn) const { return pin_min > 0 && (int)sn.toks.size() >= pin_min; }
  long stat_pe_evict = 0, stat_pe_pages = 0, stat_pe_zero = 0;  // page-path evictions, pages they freed, ones freeing 0
  int frees(const Snapshot& sn) const {
    int n = 0;
    for (int p : sn.pages) n += page_ref[p] == 1;
    return n;
  }
  long steps = 0, emitted = 0, seq_cycles = 0, cache_hits = 0, cached_tokens = 0;
  // step-time breakdown since the last log line: drafts, host part of forward, wait for the GPU, the rest of the step
  double p_draft = 0, p_host = 0, p_wait = 0, p_all = 0;
  long p_steps = 0, p_rows = 0, p_vrows = 0, p_cycles = 0;
  double t_start = 0;
#ifdef FN
  CopyCtl copy{MAXP - 1};  // context-copy drafts (COPY_DRAFT, copydraft.h); a verify block is at most MAXP rows
#endif

  Sampler smp;
  // STATS_IDLE (server.cu): sampled rows and GPU ms of the sampler (cudaEvents around Sampler::run)
  long s_rows = 0;
  double s_ms = 0;
  bool s_prof = env_int("STATS_IDLE", 0), s_timed = false;
  cudaEvent_t s_ev0 = nullptr, s_ev1 = nullptr;
  std::vector<SampleRow> srows;
  std::vector<SampleFix> sfix;
  std::mt19937_64 seed_rng{std::random_device{}()};
  int spec_q = env_int("SPEC_Q", 1);                     // sampled drafts for sampled requests (drafter permitting)
  float spec_qt = env_int("SPEC_QT", 100) / 100.f;       // the drafts' temperature, x the request's
  int spec_q_seeded = env_int("SPEC_Q_SEEDED", 0);       // Inkling: sampled drafts for seeded requests too
#if defined(INK)
  static constexpr bool kLogitsF32 = true;
  static constexpr int kLogitsLd = ink::VPAD, kVocab = ink::VU, kHid = ink::D;
#elif defined(GL)
  static constexpr bool kLogitsF32 = true;
  static constexpr int kLogitsLd = gl::VPAD, kVocab = gl::VOC, kHid = gl::D;
#elif defined(DS)
  static constexpr bool kLogitsF32 = true;
  static constexpr int kLogitsLd = ds::VOC, kVocab = ds::VOC, kHid = ds::D;  // image rows: ds-vision (8 Dec)
#else
  static constexpr bool kLogitsF32 = false;
  static constexpr int kLogitsLd = VOCAB, kVocab = VOCAB, kHid = HID;
#endif

  Scheduler(Model& m_, Drafter* d, SchedSink s) : m(m_), dr(d), sink(std::move(s)) {
    max_slots = m.max_slots;
    smp.init(max_slots, kVocab, m.st);
    block = d ? d->block : 1;
    prefill_chunk = env_int("PREFILL_CHUNK", 2048);
    prefill_busy = env_int("PREFILL_BUSY", 1024);  // prefill rows per step while sequences are decoding
    // PREFILL_SOLO (0 = off): rows per step when one request is prefilling and nothing else runs (wider chunks amortize
    // weight streaming; any concurrency keeps PREFILL_CHUNK / PREFILL_BUSY). Needs inferd's max_rows >= it (server.cu).
    prefill_solo = env_int("PREFILL_SOLO", 0);
    // pf082s PREFILL_TAIL (rows; 0 = off): a step may finish a prompt whose remainder is at most this many rows over the
    // step's prefill budget (never past max_rows or a snapshot point), so a turn is not split into a tiny last chunk that
    // gets its first token one step late (quick64 16 x 16k stepcheck, pfX2). Default 128 on Glimmer only (lane pf082s,
    // 22 Dec): D16 8k leg PASS (pfAB: median ratio 1.0, KL changed <= 9.2e-5 only inside the oversized steps, control
    // SAME) and stepcheck (pfAC, mode 7, 6 pairs: tail 128 took the remainder twice and had no cut <= 128 rows left; tail 0
    // had one, which failed). Qwen4-35B-A3B FP8 (pfAD / pfAE, 22 Dec): served --ref MATCH at spec 0 and 1, stepcheck pair
    // all PASS (tail 0 cut 3 turns a run with 65-76 rows left, tail 128 none), D16 PASS on 4 x 2,048 positions (128-row
    // tail median ratio 0.977, 64-row 0.959, material flips 3). DeepSeek V4.1 Flash 1214 (pfAF): layer-11 streams of
    // every row byte-identical for 128- and 64-row tails and 2,048-row steps (12 resident layers; the rest run the same
    // kernels on the same splits). Servers never run with it (Flash-Next, Inkling, Qwen3.6, the NVFP4 Qwen4 build) keep 0.
#if defined(GL) || defined(DS) || (defined(Q4) && !defined(Q4NV))
    prefill_tail = env_int("PREFILL_TAIL", 128);
#else
    prefill_tail = env_int("PREFILL_TAIL", 0);
#endif
    max_ctx = env_int("MAX_CTX", 262144);
    for (int i = max_slots - 1; i >= 0; i--) free_slots.push_back(i);
    for (int p = m.n_pages - 1; p >= 0; p--) free_pages.push_back(p);
    page_ref.assign(m.n_pages, 0);
    for (int i = m.n_snap - 1; i >= 0; i--) free_sslots.push_back(m.max_slots + i);
    min_snap = env_int("MIN_SNAP", 256);
#ifdef FN
    max_ctx = std::min(max_ctx, m.max_ctx);
    end_snap = env_int("END_SNAP", 1);
#else
    end_snap = env_int("END_SNAP", 0);  // the DFlash2 ring is not position-addressed like the MTP state
#endif
#if defined(INK) || defined(DS) || defined(GL)
    max_ctx = std::min(max_ctx, m.max_ctx);  // the block table's row length (DS: the state's capacity)
    end_snap = env_int("END_SNAP", 1);       // all state is position-addressed
#endif
  }

  bool idle() const { return waiting.empty() && running.empty(); }

  void submit(std::shared_ptr<Req> r) {
    r->t_arrive = now();
    if (!r->seeded) {  // no seed: a fresh one per request from this process's random_device-seeded generator (0.8.2:
      // below 2^53 and through the explicit seed's own key derivation, so the logged value replays the request as "seed")
      r->seed = seed_rng() & ((1ull << 53) - 1);
      seed_key(r->seed, r->seed0, r->seed1);
    }
    fprintf(stderr, "inferd: req %ld seed %llu (%s)\n", (long)r->id, (unsigned long long)r->seed, r->seeded ? "given" : "generated");
    std::sort(r->bias.begin(), r->bias.end());
    if (r->prompt.empty()) {
      sink.done(r->id, "error: empty prompt", 0, 0, 0);
      return;
    }
    if (r->mongrel_kv) {
      r->snap_at.clear();
      r->gen_snap = false;
      if (dr) {
        sink.done(r->id, "error: unsupported_mongrel_kv_runtime: speculative drafter must be disabled for MongrelKV requests",
                  (int)r->prompt.size() + std::max(0, r->mongrel_kv_prefix_tokens), 0, 0);
        return;
      }
      if (r->mongrel_kv_prefix_tokens < 0 || r->mongrel_kv_pages.empty()) {
        sink.done(r->id, "error: bad request: invalid MongrelKV page metadata", (int)r->prompt.size(), 0, 0);
        return;
      }
#ifdef FN
      if (m.ep > 1) {
        sink.done(r->id, "error: unsupported_mongrel_kv_runtime: CUDA FN MongrelKV requires EP=1",
                  (int)r->prompt.size() + std::max(0, r->mongrel_kv_prefix_tokens), 0, 0);
        return;
      }
#endif
#if !defined(FN) && !defined(GL)
      sink.done(r->id, "error: unsupported_mongrel_kv_architecture: CUDA MongrelKV requires FN (Qwen4/Flash-Next) or GL (Muse-Glimmer)",
                (int)r->prompt.size() + r->mongrel_kv_prefix_tokens, 0, 0);
      return;
#endif
    }
    const int64_t eff_p = static_cast<int64_t>(r->prompt.size()) +
                          (r->mongrel_kv ? static_cast<int64_t>(r->mongrel_kv_prefix_tokens) : 0);
    if (!cuda_mk_clamp_context_budget(eff_p, block, max_ctx, r->max_tokens)) {
      sink.done(r->id, "error: prompt too long (max_context)", (int)std::min<int64_t>(eff_p, max_ctx), 0, 0);
      return;
    }
    if (r->mongrel_kv) {
      waiting.push_back(r);
      return;
    }
    // snapshot positions: the front end's hints plus the start of the final turn header (the next turn of a chat
    // agent re-renders everything before it identically)
    int P = (int)r->prompt.size();
#ifdef DS
    constexpr int kTurnTok = 128803;  // <｜User｜>: before it the prefix is shared (a pack's system prompt, earlier turns)
#else
    constexpr int kTurnTok = 248045;  // <|im_start|>
#endif
    for (int i = P - 1; i >= 0; i--)
      if (r->prompt[i] == kTurnTok) {
        if (std::find(r->snap_at.begin(), r->snap_at.end(), i) == r->snap_at.end()) r->turn_snap = i;
        r->snap_at.push_back(i);
        break;
      }
#if defined(INK) || defined(GL)
    // Inkling's template has no generation header: the next turn re-renders the whole prompt, so the conversation's
    // snapshot is taken at the prompt's end (after the last prefill step, before the first decode step). Glimmer (GL):
    // the shared Mac front end sends no snapshot hints and Glimmer has no Qwen turn token, so the same rule applies.
    r->turn_snap = P;
    r->snap_at.push_back(P);
#endif
    std::sort(r->snap_at.begin(), r->snap_at.end());
    r->snap_at.erase(std::unique(r->snap_at.begin(), r->snap_at.end()), r->snap_at.end());
    r->snap_at.erase(std::remove_if(r->snap_at.begin(), r->snap_at.end(),
#if defined(INK) || defined(GL)
                                    [&](int p) { return p < min_snap || p > P || !m.n_snap; }),
#else
                                    [&](int p) { return p < min_snap || p >= P || !m.n_snap; }),
#endif
                     r->snap_at.end());
    waiting.push_back(r);
  }
  void cancel(long id) {
    for (auto& r : waiting)
      if (r->id == id) r->cancelled = true;
    for (auto& r : running)
      if (r->id == id) r->cancelled = true;
  }

  static double now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
  }

  // one scheduler step; returns false if there was nothing to do
  bool step() {
#ifdef FN
    NvRange nv_step("step");
#endif
    double t0 = now();
    reap_cancelled();
    admit();
    if (running.empty()) return false;
    // ---- decode set and drafts
    std::vector<Req*> dec, pre;
    for (auto& r : running) (r->state == Req::DECODE ? dec : pre).push_back(r.get());
    int S = (int)dec.size(), steps_ = block - 1;
    std::vector<int> drafts((size_t)S * std::max(steps_, 1));
#ifdef FN
    // Context-copy chains (COPY_DRAFT): planned before drafting so the MTP head can stop after d1 for them, then kept
    // only where d1 agrees. Every verify row is a logit row: the plan keeps the step within max_logits (copydraft.h).
    for (Req* r : dec) r->cdraft.clear();
    if (dr) dr->stop_d1.clear();
    if (dr && copy.active(S)) {
      int out_rows = (int)pre.size();  // a finishing prefill chunk takes one logit row
      for (Req* r : dec) {
        const int P = (int)r->prompt.size();
        auto& t = r->copy.toks;
        if ((int)t.size() > r->pos + 1) t.resize(r->pos + 1), r->copy.upto = 0, r->copy.last.clear();  // never expected
        while ((int)t.size() <= r->pos) {
          const int i = (int)t.size();
          t.push_back(i < P ? r->prompt[i] : r->gen[i - P]);
        }
        // drafts past max_tokens are never delivered (and the pages only cover max_tokens + block + 1)
        const int avail = std::min(MAXP - 1, r->max_tokens - r->ngen - 1);
        copy.plan(r->copy, r->pos, avail, r->cdraft, r->cmatch);
        out_rows += r->cdraft.empty() ? block : (int)r->cdraft.size() + 1;
      }
      while (out_rows > m.max_logits) {  // drop the longest chains until every verify row has an output row
        Req* lg = nullptr;
        for (Req* r : dec)
          if (!r->cdraft.empty() && (!lg || r->cdraft.size() > lg->cdraft.size())) lg = r;
        if (!lg) break;
        out_rows -= (int)lg->cdraft.size() + 1 - block;
        lg->cdraft.clear();
      }
      dr->stop_d1.resize(S);
      for (int i = 0; i < S; i++) {
        Req* r = dec[i];
        dr->stop_d1[i] = copy.stop_token(r->cdraft);
        if (!r->cdraft.empty()) m.ple_prefetch(r->slot, r->bonus, r->cdraft.data(), (int)r->cdraft.size());
      }
    }
#endif
#if !defined(DS)
    // SPEC_Q (2026-11-26; Inkling's DSpark too since 2026-11-26 night, the development notes): sampled requests get drafts sampled
    // from the drafter's own processed distribution (verified with min(1, p/q) in the sampler); greedy requests and
    // SPEC_Q=0 keep deterministic drafts.
    if (dr) {
      dr->samp.clear();
      bool any = false;
      if (spec_q)
        for (Req* r : dec) any |= r->temperature >= 1e-5f;
      if (any) {
        dr->samp.resize(S);
        for (int i = 0; i < S; i++) {
          Req* r = dec[i];
          if (r->temperature < 1e-5f) continue;
#ifdef INK
          // Inkling's draft depth is chosen per step from measured round times, so a seeded request's draft schedule
          // varies between runs, and with sampled drafts its output follows the schedule: seeded requests keep
          // deterministic drafts as before SPEC_Q (whose outputs depend on the schedule far less: a likely argmax draft
          // is accepted, and taken by the plain Gumbel draw, with probability near 1). SPEC_Q_SEEDED=1 overrides.
          if (r->seeded && !spec_q_seeded) continue;
#endif
          DraftSamp& d = dr->samp[i];
          d.temp = r->temperature * spec_qt, d.top_p = r->top_p, d.top_k = r->top_k;
          d.k0 = r->seed0, d.k1 = r->seed1, d.pos = (uint32_t)r->pos;
        }
      }
    }
#endif
    if (dr && S) {
      std::vector<int> sl(S), ps(S), bn(S);
      for (int i = 0; i < S; i++) sl[i] = dec[i]->slot, ps[i] = dec[i]->pos, bn[i] = dec[i]->bonus;
      dr->draft(sl.data(), ps.data(), bn.data(), S, drafts.data());
    }
    double t1 = now();
    auto ndr_mtp = [&](int i) { return dr && !dr->nd.empty() ? dr->nd[i] : steps_; };
#ifdef FN
    if (dr)
      for (int i = 0; i < S; i++) copy.confirm(dec[i]->cdraft, &drafts[(size_t)i * steps_], ndr_mtp(i));
    // the drafts verified for decoder i: its copy chain, or the MTP head's
    auto dptr = [&](int i) { return dec[i]->cdraft.empty() ? &drafts[(size_t)i * steps_] : dec[i]->cdraft.data(); };
    auto ndr = [&](int i) { return dec[i]->cdraft.empty() ? ndr_mtp(i) : (int)dec[i]->cdraft.size(); };
#else
    auto dptr = [&](int i) { return &drafts[(size_t)i * steps_]; };
    auto ndr = ndr_mtp;
#endif
    // ---- build the step
    hs.clear();
#ifdef GL
    const bool gtree = dr && dr->tree_nodes > 0 && (int)dr->tcount.size() == S;
#endif
    for (int i = 0; i < S; i++) {
      Req* r = dec[i];
#ifdef GL
      if (gtree && dr->tcount[i] > 1) {  // a verify tree: node 0 = the bonus token at pos, node n at pos + depth(n)
        const int c = dr->tcount[i], *tk = &dr->ttok[(size_t)i * GlDF2::TMAXN], *tp = &dr->tpar[(size_t)i * GlDF2::TMAXN];
        const int r0 = (int)hs.tokens.size();
        hs.add(r->slot, r->pos, tk, c, 2, 1, r->npend);
        hs.seq_tree.resize(i + 1, 0);
        hs.seq_tree[i] = 1;
        hs.row_anc.resize(hs.tokens.size(), 0ull);
        for (int n = 0; n < c; n++) {
          const int pn = tp[n];
          hs.row_anc[r0 + n] = (pn >= 0 ? hs.row_anc[r0 + pn] : 0ull) | (1ull << n);  // parents precede children
          hs.row_pos[r0 + n] = pn >= 0 ? hs.row_pos[r0 + pn] + 1 : r->pos;
        }
        continue;
      }
#endif
      if (dr) {
        int nd = ndr(i);
        const int* dp = dptr(i);
        rowbuf.assign(nd + 1, 0);
        rowbuf[0] = r->bonus;
        for (int j = 0; j < nd; j++) rowbuf[j + 1] = dp[j];
        hs.add(r->slot, r->pos, rowbuf.data(), nd + 1, 2, 1, r->npend);
      } else {
        hs.add(r->slot, r->pos, &r->bonus, 1, 1, 0, 0);
      }
    }
    int budget = m.max_rows - (int)hs.tokens.size();
    budget = std::min(budget, S ? prefill_busy : !S && pre.size() == 1 && prefill_solo > prefill_chunk ? prefill_solo : prefill_chunk);
    int vrows = (int)hs.tokens.size();
    struct Pf { Req* r; int row0, n; };
    std::vector<Pf> pfs;
    // shortest remaining first: a cold context must not hold up the tail of every cached one behind it
    std::stable_sort(pre.begin(), pre.end(), [](Req* a, Req* b) { return a->prompt.size() - a->prefilled < b->prompt.size() - b->prefilled; });
    for (Req* r : pre) {
      if (budget <= 0) break;
      int P = (int)r->prompt.size(), n = std::min(budget, P - r->prefilled);
      if (prefill_tail > 0 && n < P - r->prefilled && P - r->prefilled - n <= prefill_tail &&
          (int)hs.tokens.size() + (P - r->prefilled) <= m.max_rows)
        n = P - r->prefilled;  // PREFILL_TAIL: take the small remainder now (the snapshot clamp below still applies)
#ifdef INK
      n = std::min(n, m.max_chunk);  // the model's limit on one sequence's rows in a step
#endif
      for (int sp : r->snap_at)
        if (sp > r->prefilled) {
          n = std::min(n, sp - r->prefilled);
          break;
        }
#ifdef DS
      // ds-vision: an image span (a run of ids >= vocab) is prefilled in one chunk when it fits: a chunk that would end
      // inside a span which starts after the chunk's first row ends before that span instead. Text-only prompts and
      // spans longer than a chunk are unchanged.
      if (!r->img_idx.empty() && r->prefilled + n < P && r->prompt[r->prefilled + n - 1] >= kVocab &&
          r->prompt[r->prefilled + n] >= kVocab) {
        int s0 = r->prefilled + n - 1;
        while (s0 > r->prefilled && r->prompt[s0 - 1] >= kVocab) s0--;
        if (s0 > r->prefilled) n = s0 - r->prefilled;
      }
#endif
      int pend = 1;
#ifdef DS
      // DS_CONE: a chunk may skip the decoder half when the next point that needs the full state (the prompt's end,
      // or a snapshot point) is at least the cone's rows away; the model then saves its midpoint rows. A chunk whose
      // rows after the midpoint would overflow the model's scratch waits for a later step.
      if (m.cone_mid > 0) {
        int need_at = P;
        for (int sp : r->snap_at)
          if (sp >= r->prefilled + n) {
            need_at = std::min(need_at, sp);
            break;
          }
        pend = need_at - (r->prefilled + n) < m.cone_rows ? 1 : 0;
        // ds-vision: a chunk with image rows runs the decoder half (its rows never go to a tail ring)
        if (!pend && !r->img_idx.empty())
          for (int i = r->prefilled; i < r->prefilled + n && !pend; i++) pend = r->prompt[i] >= kVocab;
        int after = 0;
        for (int s = 0; s < (int)hs.seq_slot.size(); s++)
          after += m.cone_after(hs.seq_slot[s], hs.seq_ctx0[s], hs.seq_row0[s + 1] - hs.seq_row0[s], hs.seq_pend[s]);
        if (after + m.cone_after(r->slot, r->prefilled, n, pend) > m.rows_cap) continue;
      }
#endif
      int row0 = (int)hs.tokens.size();
      hs.add(r->slot, r->prefilled, r->prompt.data() + r->prefilled, n, r->prefilled + n == P ? 1 : 0, 0, 0, pend);
      pfs.push_back({r, row0, n});
      budget -= n;
    }
    vision_rows(dec, pfs);
#ifdef DS
    if (dr) dr->step_mixed = !pfs.empty();  // DS_MTP_PURE: this step's time is not a decode round's
#endif
    double t2 = now();
    int nl = m.forward(hs);
    if (nl) sample_rows(dec, pfs, dptr, ndr);
    argm.resize(std::max(nl, 1));
    if (nl) CK(cudaMemcpyAsync(argm.data(), m.d_argmax, nl * 4, cudaMemcpyDeviceToHost, m.st));
    double t3 = now();
    {
#ifdef FN
      NvRange nv("step_wait");
#endif
      CK(cudaStreamSynchronize(m.st));
    }
    if (s_timed) {
      float ms = 0.f;
      CK(cudaEventElapsedTime(&ms, s_ev0, s_ev1));
      s_ms += ms, s_timed = false;
    }
    double t4 = now();
    steps++;
    if (step_log) {  // pf082s STEP_LOG=1: one stderr line a step: its time span, decoders and prefill chunks (diagnostic)
      std::string d, p;
      for (Req* r : dec) d += std::to_string(r->id) + " ";
      for (auto& f : pfs)
        p += std::to_string(f.r->id) + ":" + std::to_string(f.n) + (f.r->prefilled + f.n == (int)f.r->prompt.size() ? "!" : "") + " ";
      const double wall = std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count();
      fprintf(stderr, "steplog %d wall_end %.4f t0 %.4f t4 %.4f budget_cap %d rows %d dec [ %s] pf [ %s] waiting %d\n", (int)steps, wall, t0, t4,
              S ? prefill_busy : prefill_chunk, (int)hs.tokens.size(), d.c_str(), p.c_str(), (int)waiting.size());
    }
    p_draft += t1 - t0, p_host += t3 - t2, p_wait += t4 - t3;
    p_steps++, p_rows += hs.tokens.size(), p_vrows += vrows, p_cycles += S;
    // ---- decode results
    crow.clear(), cpos.clear(), cslot.clear();
    int li = 0;  // logit row cursor (decode rows come first, in order)
#ifdef GL
    // verify trees: walk the target's outputs from the root (each node's output is its child's token when that child is
    // accepted), commit the accepted rows' K / V from the tree scratch, then deliver (a finished request frees its slot)
    std::vector<int> tcommit;
    std::vector<std::vector<int>> touts(S);
    for (int i = 0; i < S; i++) {
      if (!(gtree && dr->tcount[i] > 1)) continue;
      Req* r = dec[i];
      const int row0 = hs.seq_row0[i], c = dr->tcount[i];
      const int *tk = &dr->ttok[(size_t)i * GlDF2::TMAXN], *tp = &dr->tpar[(size_t)i * GlDF2::TMAXN];
      const int* a = argm.data() + (hs.seq_row0[i] - hs.seq_row0[0]);  // decode rows' logits are the step's first rows
      int cur = 0, n = 0;
      std::vector<int>& out = touts[i];
      tcommit.push_back(row0);
      crow.push_back(row0), cpos.push_back(r->pos), cslot.push_back(r->slot);
      while (true) {
        const int t = a[cur];
        out.push_back(t);
        int nx = -1;
        for (int k = cur + 1; k < c; k++)
          if (tp[k] == cur && tk[k] == t) { nx = k; break; }
        if (nx < 0) break;
        cur = nx, n++;
        tcommit.push_back(row0 + cur);
        crow.push_back(row0 + cur), cpos.push_back(r->pos + n), cslot.push_back(r->slot);
      }
      r->npend = n + 1;
    }
    if (!tcommit.empty()) m.commit(tcommit.data(), (int)tcommit.size());
#endif
    for (int i = 0; i < S; i++) {
#ifdef GL
      if (gtree && dr->tcount[i] > 1) {
        Req* r = dec[i];
        const int n = (int)touts[i].size() - 1;
        li += dr->tcount[i];
        r->pos += n + 1;
        seq_cycles++;
        deliver(r, touts[i]);
        continue;
      }
#endif
      Req* r = dec[i];
      int row0 = hs.seq_row0[i];
      std::vector<int> out;
      int n = 0;
      if (dr) {
        const int* a = argm.data() + li;
        int nd = ndr(i);
        const int* dp = dptr(i);
        while (n < nd && dp[n] == a[n]) n++;
        for (int j = 0; j < n; j++) out.push_back(dp[j]);
        out.push_back(a[n]);
        li += nd + 1;
#ifdef FN
        if (!r->cdraft.empty()) copy.done_copy(r->cmatch, nd, n + 1);
        else if (copy.active(S)) copy.done_mtp(n + 1, nd + 1);
#endif
        for (int j = 0; j <= n; j++) crow.push_back(row0 + j), cpos.push_back(r->pos + j), cslot.push_back(r->slot);
        r->npend = n + 1;
      } else {
        out.push_back(argm[li++]);
      }
      r->pos += n + 1;
      seq_cycles++;
      deliver(r, out);
    }
    // ---- prefill results
    for (auto& pf : pfs) {
      Req* r = pf.r;
      int P = (int)r->prompt.size();
      if (dr)
        for (int j = 0; j < pf.n; j++)
          crow.push_back(pf.row0 + j), cpos.push_back(r->prefilled + j), cslot.push_back(r->slot);
      r->prefilled += pf.n;
      if (r->prefilled == P) {
        int tok = argm[li++];
        r->state = Req::DECODE;
        r->pos = P;
        r->npend = 0;
        r->t_first = now();
        deliver(r, {tok});
      }
    }
    if (dr && !crow.empty()) {
      // the drafter's context append is capped at its scratch size; long prefill chunks enter in pieces
      for (size_t o = 0; o < crow.size(); o += dr->max_ctx) {
        int n = (int)std::min<size_t>(dr->max_ctx, crow.size() - o);
        dr->append_context(crow.data() + o, cpos.data() + o, cslot.data() + o, n);
      }
    }
    for (auto& pf : pfs)
      if (pf.r->slot >= 0 && std::binary_search(pf.r->snap_at.begin(), pf.r->snap_at.end(), pf.r->prefilled))
        take_snapshot(pf.r, pf.r->prefilled);
    finish_done();
    p_all += now() - t0;
    return true;
  }

  // ---- sampling (sampler.h): rows of requests that are not plain greedy get their token from the sampler, written
  // over the model's argmax. Logit rows: every decode sequence's verify block (or its one row), then each prefill that
  // finished this step, in step order.
  // Image requests: fill hs.emb (runs of image rows, input embeddings from the request) and hs.rope3 (M-RoPE positions,
  // only when some row's request has them). Sequence s of the step is dec[s] for s < S, then the prefill chunks in order.
  template <typename PfV>
  void vision_rows(const std::vector<Req*>& dec, const PfV& pfs) {
    const int S = (int)dec.size(), ns = (int)hs.seq_slot.size();
    bool any_img = false, any_rope = false;
    auto req = [&](int s) { return s < S ? dec[s] : pfs[s - S].r; };
    for (int s = 0; s < ns; s++) any_img |= !req(s)->img_idx.empty(), any_rope |= !req(s)->mrope.empty();
    if (!any_img && !any_rope) return;
    if (any_rope) hs.rope3.resize(hs.tokens.size() * 3);
#ifdef FN
    if (any_rope) hs.rope3s.resize(hs.tokens.size() * 3);
#endif
    for (int s = 0; s < ns; s++) {
      const Req* r = req(s);
      const int nimg = (int)r->img_idx.size(), nm = (int)r->mrope.size() / 3, hid = kHid;
      for (int row = hs.seq_row0[s]; row < hs.seq_row0[s + 1]; row++) {
        const int p = hs.row_pos[row];
        if (any_rope) {
          int* o = &hs.rope3[(size_t)row * 3];
          if (p < nm) o[0] = r->mrope[3 * p], o[1] = r->mrope[3 * p + 1], o[2] = r->mrope[3 * p + 2];
          else o[0] = o[1] = o[2] = p + (nm ? r->rope_delta : 0);
#ifdef FN
          const int q = std::max(p - 3, 0);
          int* b = &hs.rope3s[(size_t)row * 3];
          if (q < nm) b[0] = r->mrope[3 * q], b[1] = r->mrope[3 * q + 1], b[2] = r->mrope[3 * q + 2];
          else b[0] = b[1] = b[2] = q + (nm ? r->rope_delta : 0);
#endif
        }
        const int k = p < nimg ? r->img_idx[p] : -1;
        if (k < 0 || hs.tokens[row] < kVocab) continue;  // a drafted row past the prompt never is an image row
        const uint16_t* src = r->img_emb.data() + (size_t)k * hid;
        if (!hs.emb.empty()) {
          EmbRun& e = hs.emb.back();
          if (e.row + e.n == row && e.src + (size_t)e.n * hid == src) { e.n++; continue; }
        }
        hs.emb.push_back({row, 1, src});
      }
    }
  }

  template <class PF, class DP, class ND>
  void sample_rows(const std::vector<Req*>& dec, const std::vector<PF>& pfs, DP dptr, ND ndr) {
    srows.clear(), sfix.clear();
    auto add = [&](Req* r, int lrow, int draft, int pos, int ngen_before, const int* prev, int nprev, int qrow = -1) {
      SampleRow R;
      R.qrow = qrow;
      R.lrow = lrow, R.slot = r->pen() ? r->slot : -1, R.draft = draft, R.top_k = r->top_k, R.vlim = r->vlim;
      R.temp = r->temperature, R.top_p = r->top_p, R.min_p = r->min_p, R.rep = r->rep, R.pres = r->pres, R.freq = r->freq;
      R.k0 = r->seed0, R.k1 = r->seed1, R.pos = (uint32_t)pos;
      std::map<int, SampleFix> fx;
      auto at = [&](int t) -> SampleFix& { auto& f = fx[t]; f.tok = t; return f; };
      for (auto& b : r->bias) at(b.first).bias += b.second;
      if (r->pen())
        for (int j = 0; j < nprev; j++) at(prev[j]).extra++;  // drafts before this row count as generated
      if (ngen_before < r->min_tokens)
        for (int t : r->stop) at(t).ban = 1;
      if (r->tb_at >= 0 && ngen_before >= r->tb_at && ngen_before - r->tb_at < (int)r->tb_force.size()) {
        bool done = r->tb_done;  // a draft earlier in this block that is the end token also ends the thinking
        for (int j = 0; j < nprev && !done; j++) done = prev[j] == r->tb_end;
        if (!done) at(r->tb_force[ngen_before - r->tb_at]).bias += 1e6f;
      }
      R.fix0 = (int)sfix.size(), R.nfix = (int)fx.size();
      for (auto& kv : fx) sfix.push_back(kv.second);
      srows.push_back(R);
    };
    int li = 0;
    for (int i = 0; i < (int)dec.size(); i++) {
      Req* r = dec[i];
      const int G = (int)r->gen.size();
      if (dr) {
        const int nd = ndr(i);
        const int* dp = dptr(i);
#if !defined(DS)
        bool q = dr->q_on && r->temperature >= 1e-5f;
#ifdef FN
        q = q && r->cdraft.empty();  // a copy chain's drafts are deterministic
#endif
        const int q0 = i * (dr->block - 1);
#else
        const bool q = false;
        const int q0 = 0;
#endif
#ifdef GL
        if (dr->tree_nodes > 0 && (int)dr->tcount.size() == (int)dec.size() && dr->tcount[i] > 1) {
          // a verify tree: every node row samples plainly (coupled drafts); penalties count the node's path as generated
          const int c = dr->tcount[i], *tk = &dr->ttok[(size_t)i * GlDF2::TMAXN], *tp = &dr->tpar[(size_t)i * GlDF2::TMAXN];
          if (r->sampled()) {
            std::vector<int> path;
            for (int n = 0; n < c; n++) {
              path.clear();
              for (int k = n; k > 0; k = tp[k]) path.push_back(tk[k]);
              std::reverse(path.begin(), path.end());
              const int d = (int)path.size();
              add(r, li + n, -1, r->pos + d + 1, G + d, path.data(), d, -1);
            }
          }
          li += c;
          continue;
        }
        // coupled Gumbel drafts (gl_drafter.h): the verify rows sample plainly (no draft, no accept coin), so each row's
        // token is the target's own sample; the accept loop keeps the drafts that equal it
        const bool cpl = dr->coupled && i < (int)dr->samp.size() && dr->samp[i].temp >= 1e-5f;
        if (r->sampled())
          for (int j = 0; j <= nd; j++)
            add(r, li + j, j < nd && !cpl ? dp[j] : -1, r->pos + j + 1, G + j, dp, j, q && j < nd ? q0 + j : -1);
#else
        if (r->sampled())
          for (int j = 0; j <= nd; j++) add(r, li + j, j < nd ? dp[j] : -1, r->pos + j + 1, G + j, dp, j, q && j < nd ? q0 + j : -1);
#endif
        li += nd + 1;
      } else {
        if (r->sampled()) add(r, li, -1, r->pos + 1, G, nullptr, 0);
        li++;
      }
    }
    for (auto& pf : pfs) {
      const int P = (int)pf.r->prompt.size();
      if (pf.r->prefilled + pf.n != P) continue;
      if (pf.r->sampled()) add(pf.r, li, -1, P, (int)pf.r->gen.size(), nullptr, 0);
      li++;
    }
    s_timed = s_prof && !srows.empty();
    if (s_timed) {
      if (!s_ev0) {
        CK(cudaEventCreate(&s_ev0));
        CK(cudaEventCreate(&s_ev1));
      }
      CK(cudaEventRecord(s_ev0, m.st));
    }
#if !defined(DS)
    const int* qid = dr && dr->q_on ? dr->d_qid : nullptr;
    const float* qp = dr && dr->q_on ? dr->d_qp : nullptr;
#else
    const int* qid = nullptr;
    const float* qp = nullptr;
#endif
    smp.run(m.logits, kLogitsF32, kLogitsLd, srows, sfix, m.d_argmax, qid, qp);  // also applies queued penalty counts
    if (s_timed) {
      CK(cudaEventRecord(s_ev1, m.st));
      s_rows += (long)srows.size();
    }
  }

  // ---- prefix cache
  int alloc_page() {
    while (free_pages.empty() && evict_one(nullptr, true)) {
    }
    if (free_pages.empty()) return -1;
    int p = free_pages.back();
    free_pages.pop_back();
    page_ref[p] = 1;
    return p;
  }
  void unref_page(int p) {
    if (--page_ref[p] == 0) free_pages.push_back(p);
  }
  // SNAP_HOLD_WAIT: the snapshots waiting requests would resume from (the longest snapshot shorter than the prompt whose
  // hash matches the prompt's prefix hash; admit() also compares tokens, a hash match is enough to decide what to spare)
  void wait_holds(std::unordered_set<const Snapshot*>& held) {
    for (auto& r : waiting) {
      if (r->mongrel_kv) continue;
      const int P = (int)r->prompt.size();
      if ((int)r->phash.size() != P + 1) {
        r->phash.resize(P + 1);
        r->phash[0] = 1469598103934665603ULL;
        for (int i = 0; i < P; i++) r->phash[i + 1] = fnv_step(r->phash[i], r->prompt[i]);
      }
      const Snapshot* b = nullptr;
      for (auto& sn : snaps) {
        const int L = (int)sn.toks.size();
        if (L < P && r->phash[L] == sn.hash && (!b || L > (int)b->toks.size())) b = &sn;
      }
      if (b) held.insert(b);
    }
  }
  // for_pages: the caller is short of KV pages (admit, alloc_page), not of a snapshot slot (take_snapshot)
  bool evict_one(const Snapshot* keep, bool for_pages = false) {
    if (page_evict && for_pages) {
      auto victim = snaps.end();
      int vf = -1;
      for (int pass = pin_min > 0 ? 0 : 1; pass < 2 && victim == snaps.end(); pass++)  // pass 0: pinned ones spared
        for (auto it = snaps.begin(); it != snaps.end(); ++it) {
          if (&*it == keep || (pass == 0 && pinned(*it))) continue;
          const int f = frees(*it);
          if (victim == snaps.end() || f > vf ||
              (f == vf && ((it->superseded && !victim->superseded) ||
                           (it->superseded == victim->superseded && it->used < victim->used))))
            victim = it, vf = f;
        }
      if (victim == snaps.end()) return false;
      if (pinned(*victim)) {
        stat_pin_evict++;
        fprintf(stderr, "evict: PINNED snapshot of %zu tokens (no other candidate; pages path, %zu free pages)\n",
                victim->toks.size(), free_pages.size());
      }
      stat_pe_evict++, stat_pe_pages += vf, stat_pe_zero += vf == 0;
      if (snap_log)
        fprintf(stderr, "evict: len %zu end %d superseded %d age %.0f s, hits %ld; free pages %zu, sslots %zu, %zu snaps [pages %d]\n",
                victim->toks.size(), victim->is_end, victim->superseded, now() - victim->used, victim->hits, free_pages.size(),
                free_sslots.size(), snaps.size(), vf);
      for (int p : victim->pages) unref_page(p);
      free_sslots.push_back(victim->sslot);
      snaps.erase(victim);
      return true;
    }
    std::unordered_set<const Snapshot*> held;
    if (hold_wait && !waiting.empty()) wait_holds(held);
    bool spare_pins = pin_min > 0;
    auto pick = [&](bool spare) {
      auto victim = snaps.end();
      for (auto it = snaps.begin(); it != snaps.end(); ++it)
        if (&*it != keep && !(spare && held.count(&*it)) && !(spare_pins && pinned(*it)) &&
            (victim == snaps.end() || (it->superseded && !victim->superseded) ||
             (it->superseded == victim->superseded && it->used < victim->used)))
          victim = it;
      return victim;
    };
    auto choose = [&]() {
      auto victim = pick(!held.empty());
      if (!held.empty()) {
        if (victim == snaps.end()) {  // only held snapshots left: take one as before
          victim = pick(false);
          if (victim != snaps.end()) stat_hold_broken++;
        } else if (pick(false) != victim) {
          stat_hold_spared++;
        }
      }
      return victim;
    };
    auto victim = choose();
    if (victim == snaps.end() && spare_pins) {  // only pinned snapshots left: one of them goes
      spare_pins = false;
      victim = choose();
      if (victim != snaps.end()) {
        stat_pin_evict++;
        fprintf(stderr, "evict: PINNED snapshot of %zu tokens (no other candidate; %zu free pages, %zu free slots)\n",
                victim->toks.size(), free_pages.size(), free_sslots.size());
      }
    }
    if (victim == snaps.end()) return false;
    if (snap_log)
      fprintf(stderr, "evict: len %zu end %d superseded %d age %.0f s, hits %ld; free pages %zu, sslots %zu, %zu snaps%s\n", victim->toks.size(),
              victim->is_end, victim->superseded, now() - victim->used, victim->hits, free_pages.size(), free_sslots.size(), snaps.size(),
              held.empty() ? "" : held.count(&*victim) ? " [held]" : " [hold]");
#if defined(DS) || defined(FN)
    tier_spill(*victim);
#endif
    for (int p : victim->pages) unref_page(p);
    free_sslots.push_back(victim->sslot);
    snaps.erase(victim);
    return true;
  }
  // End of a turn: the state is committed through pos - npend (the last verify block is still pending), so the next turn
  // of this conversation restores here and computes only the rest of the reply's last block and the new user turn,
  // instead of the whole reply again. Replaces the turn's header snapshot and the previous turn's end snapshot under
  // memory pressure, not before, so a retry of the same prompt still hits.
  void take_end_snapshot(Req* r) {
    if (r->mongrel_kv || !end_snap || !r->gen_snap || !m.n_snap) return;
#if defined(INK) || defined(GL)
    // only a reply that ended at its stop token re-renders token for token (one cut at max_tokens may re-tokenize
    // differently at the cut, and its snapshot would supersede the usable prompt-end one)
    if (r->gen.empty() || !r->stop.count(r->gen.back())) return;
#endif
    int L = r->pos - r->npend, P = (int)r->prompt.size(), head = r->snap_at.empty() ? P : r->snap_at.back();
    if (L < min_snap || L - P < 16 || L - P > (int)r->gen.size()) return;  // a short reply is not worth a snapshot
    r->prompt.insert(r->prompt.end(), r->gen.begin(), r->gen.end());
#if defined(FN) || defined(DS)
    // FN / DS tier: an end-of-turn snapshot is not written through (a pack question's end snapshot is the whole pack again,
    // GiBs a question, written synchronously in the step loop); it still spills to the tier if evicted unsuperseded
    end_snapping = true;
    const bool took = take_snapshot(r, L);
    end_snapping = false;
    if (!took) return;
#else
    if (!take_snapshot(r, L)) return;
#endif
    auto& nw = snaps.back();
    nw.is_end = true;
    for (auto& sn : snaps) {
      int n = (int)sn.toks.size();
      if (&sn != &nw && n < L && (sn.is_end || n == head) && std::equal(sn.toks.begin(), sn.toks.end(), nw.toks.begin()))
        sn.superseded = true;
    }
  }

#if defined(DS) || defined(FN)
  // DS snapshot tier (and FN's since fn-tier, 17 Dec: Model::tier_put in fn_model.cu) (DsModel::tier_put; the development notes, 30 Nov): an evicted snapshot of at least TIER_MIN tokens is saved
  // to host memory / disk before its pages go; with a disk tier, long snapshots are also written through when taken,
  // so a pack survives a restart. Superseded turn snapshots are not kept (their conversation moved on).
  void tier_spill(const Snapshot& sn) {
    if (!m.tier_on() || sn.superseded || (int)sn.toks.size() < m.tier_min) return;
#ifdef FN
    // FN: skip a snapshot that adds fewer than TIER_SPILL_NEW (4096) tokens to an entry already in the tier (a pack
    // question's end snapshot = the pack + one question and answer: restoring the pack and recomputing ~100 tokens beats
    // a synchronous 5 GB write in the step loop, which stalled every sequence ~2.8 s per eviction at 203k, 17 Dec)
    static const int spill_new = env_int("TIER_SPILL_NEW", 4096);
    if (spill_new > 0 && !m.tier.empty()) {
      const int L = (int)sn.toks.size();
      uint64_t h = 1469598103934665603ULL;
      int covered = 0;
      for (int i = 0; i < L && L - i > 0; i++) {
        h = fnv_step(h, sn.toks[i]);
        auto it = m.tier.find(h);
        if (it != m.tier.end() && it->second.L == i + 1 && std::equal(it->second.toks.begin(), it->second.toks.end(), sn.toks.begin()))
          covered = i + 1;
      }
      if (covered && L - covered < spill_new) return;
    }
#endif
    m.tier_put(sn.hash, sn.sslot, sn.pages, sn.toks);
  }
#endif
  // true if a new snapshot was added (it is then snaps.back())
  bool end_snapping = false;  // FN / DS: take_snapshot called for an end-of-turn snapshot (no tier write-through)
  bool take_snapshot(Req* r, int L) {
    if (r->mongrel_kv) return false;
    uint64_t h = 1469598103934665603ULL;
    for (int i = 0; i < L; i++) h = fnv_step(h, r->prompt[i]);
    for (auto& sn : snaps)
      if ((int)sn.toks.size() == L && sn.hash == h && std::equal(sn.toks.begin(), sn.toks.end(), r->prompt.begin())) {
        sn.used = now();
        return false;
      }
    if (free_sslots.empty() && !evict_one(nullptr)) return false;
    Snapshot sn;
    sn.toks.assign(r->prompt.begin(), r->prompt.begin() + L);
    sn.hash = h;
    sn.sslot = free_sslots.back();
    free_sslots.pop_back();
    int full = L / PAGE;
    for (int i = 0; i < full; i++) {
      page_ref[r->pages[i]]++;
      sn.pages.push_back(r->pages[i]);
    }
    if (L % PAGE) {
      int p = alloc_page();
      if (p < 0) {  // no room: give up on this snapshot
        for (int q : sn.pages) unref_page(q);
        free_sslots.push_back(sn.sslot);
        return false;
      }
      m.copy_page(r->pages[full], p);
      sn.pages.push_back(p);
    }
    m.copy_slot(r->slot, sn.sslot);
    if (dr) dr->copy_slot(r->slot, sn.sslot);
#if defined(DS)
    // written through: prefix points (the turn header <｜User｜>, which for a pack is the end of the pack's system prompt;
    // the front end's hints), not end snapshots. An end snapshot is one conversation's prompt + reply: with a 190k pack
    // every question wrote another 585 MiB a rank (26 questions = 16.5 GB on an R&D Spark, 17 Dec) and stalled the step loop
    // 0.3-4 s each. It still spills to the tier if it is evicted. DS_TIER_WT_END=1 restores writing them through.
    if (!m.tier_dir.empty() && m.tier_wt && (!end_snapping || tier_wt_end) && L >= m.tier_min)
      m.tier_put(sn.hash, sn.sslot, sn.pages, sn.toks);
#elif defined(FN)
    // written through: shared-prefix points only (the front end's hints, e.g. a pack's system-prompt end). A turn-header
    // snapshot (the final <|im_start|>, after this request's own question) or an end snapshot is this conversation's
    // alone: writing it cost 5 GB and ~3-6 s of a stalled step per pack question at 203k (17 Dec); it spills if evicted.
    if (!m.tier_dir.empty() && m.tier_wt && !end_snapping && L != r->turn_snap && L >= m.tier_min)
      m.tier_put(sn.hash, sn.sslot, sn.pages, sn.toks);
#endif
    sn.used = now();
    sn.turn = L == r->turn_snap;
    // The turn snapshot this request resumed from is now extended by this one: the conversation's next turn will hit
    // the new one, so the old one goes first under pressure. (Without this, N agents' follow-ups with fewer than N
    // spare snapshot slots evicted the turn snapshots of agents whose requests had not been admitted yet: 64 agents x
    // 16k with 72 slots re-prefilled whole contexts, TTFT 227 s, 2026-11-23.)
    if (sn.turn && r->src_len > 0 && r->src_len < L)
      for (auto& o : snaps)
        if (o.turn && (int)o.toks.size() == r->src_len && o.hash == r->src_hash) o.superseded = true;
    snaps.push_back(std::move(sn));
    return true;
  }

 private:
  StepHost hs;
  std::vector<int> rowbuf, argm, crow, cpos, cslot;
  std::vector<Req*> finished_;

  // emit tokens (stopping at a stop token / max_tokens); the last emitted token becomes the next bonus
  void deliver(Req* r, const std::vector<int>& toks) {
    std::vector<int> send;
    std::string reason;
    for (int t : toks) {
      r->gen.push_back(t);
      if (r->tb_at >= 0 && t == r->tb_end) r->tb_done = true;
      if (r->pen()) smp.add(r->slot, t);
      if (r->stop.count(t)) {
        reason = "stop";
        break;
      }
      send.push_back(t);
      r->ngen++;
      if (r->ngen >= r->max_tokens) {
        reason = "length";
        break;
      }
    }
    if (!toks.empty()) r->bonus = toks.back();
    if (!send.empty()) {
      sink.tokens(r->id, send);
      emitted += send.size();
    }
    if (!reason.empty()) {
      sink.done(r->id, reason, (int)r->prompt.size(), r->ngen, r->cached);
      finished_.push_back(r);
    }
  }

  void release(Req* r) {
    for (int p : r->pages) unref_page(p);
    r->pages.clear();
    if (r->slot >= 0) free_slots.push_back(r->slot);
    r->slot = -1;
  }

  void finish_done() {
    for (Req* r : finished_) {
      take_end_snapshot(r);
      release(r);
      running.remove_if([r](const std::shared_ptr<Req>& x) { return x.get() == r; });
    }
    finished_.clear();
  }

  void reap_cancelled() {
    for (auto it = waiting.begin(); it != waiting.end();) {
      if ((*it)->cancelled) {
        sink.done((*it)->id, "cancelled", (int)(*it)->prompt.size(), 0, 0);
        it = waiting.erase(it);
      } else ++it;
    }
    for (auto it = running.begin(); it != running.end();) {
      if ((*it)->cancelled) {
        sink.done((*it)->id, "cancelled", (int)(*it)->prompt.size(), (*it)->ngen, 0);
        release(it->get());
        it = running.erase(it);
      } else ++it;
    }
  }

  // PREFIX_WAIT_MIN (tokens; 0 = off, the default): a waiting request whose prompt starts with one of a RUNNING request's
  // snapshot points (at least this many tokens) that the running one has not prefilled past yet is not admitted until
  // that snapshot exists; it then resumes from it. Requests behind it are admitted meanwhile. Without it a cold fan-out
  // (one document, N sub-agents sent together) prefills the document N times, one after the other: 190k tokens, 4
  // sub-agents, TTFT 266 / 266 / 535 / 802 s on two R&D Sparks (lane ptc, 17 Dec).
  int prefix_wait_min = env_int("PREFIX_WAIT_MIN", 0);
  long stat_prefix_waits = 0;
  bool waits_for_inflight(const Req& r) const {
    if (r.mongrel_kv) return false;
    const int P = (int)r.prompt.size();
    for (auto& q : running) {
      if (q->mongrel_kv) continue;
      if (q->prefilled >= (int)q->prompt.size()) continue;  // done prefilling: its snapshots exist (or never will)
      for (int sp : q->snap_at)
        if (sp >= prefix_wait_min && sp > q->prefilled && sp < P && sp <= (int)q->prompt.size() &&
            std::equal(q->prompt.begin(), q->prompt.begin() + sp, r.prompt.begin()))
          return true;
    }
    return false;
  }
  void admit() {
    for (auto wit = waiting.begin(); wit != waiting.end() && !free_slots.empty();) {
      auto r = *wit;
      if (prefix_wait_min > 0 && waits_for_inflight(*r)) {
        if (!r->prefix_waited) r->prefix_waited = true, stat_prefix_waits++;
        ++wit;
        continue;
      }
      int P = (int)r->prompt.size();
      int mk_pfx = r->mongrel_kv ? r->mongrel_kv_prefix_tokens : 0;
      int need = cdiv(P + mk_pfx + r->max_tokens + block + 1, PAGE);
      // longest snapshot that is a prefix of the prompt (leaving at least one token to compute)
      Snapshot* best = nullptr;
#if defined(DS) || defined(FN)
      uint64_t tier_id = 0;  // DS: a longer prefix found in the snapshot tier (host / disk) than on the GPU
#endif
      int tier_L = 0;
      bool any_tier = false;
#if defined(DS) || defined(FN)
      any_tier = !r->mongrel_kv && !m.tier.empty();
#endif
      if (!r->mongrel_kv && (!snaps.empty() || any_tier)) {
        std::vector<uint64_t> H(P + 1);
        H[0] = 1469598103934665603ULL;
        for (int i = 0; i < P; i++) H[i + 1] = fnv_step(H[i], r->prompt[i]);
        for (auto& sn : snaps) {
          int L = (int)sn.toks.size();
          if (L < P && H[L] == sn.hash && (!best || L > (int)best->toks.size()) &&
              std::equal(sn.toks.begin(), sn.toks.end(), r->prompt.begin()))
            best = &sn;
        }
#if defined(DS) || defined(FN)
        const int gL = best ? (int)best->toks.size() : 0;
        for (auto& [id, e] : m.tier)
          if (e.L > std::max(gL, tier_L) && e.L < P && H[e.L] == id && (int)e.toks.size() == e.L &&
              std::equal(e.toks.begin(), e.toks.end(), r->prompt.begin()))
            tier_id = id, tier_L = e.L;
        if (tier_L) best = nullptr;  // restore from the tier into fresh pages
#endif
      }
      int L = best ? (int)best->toks.size() : tier_L, shared = best ? L / PAGE : 0;
      if (r->embeds_skip > 0) {
        bool missing = false;
        for (int p = L; p < (int)r->img_idx.size() && !missing; p++) missing = r->img_idx[p] == -2;
        if (missing) {
          sink.done(r->id, "error: embeds needed (cached prefix " + std::to_string(L) + ")", P, 0, 0);
          // erase THIS request (wit), not the front: since PREFIX_WAIT (d824db9, 0.8.0) admit walks `waiting` with an
          // iterator, and pop_front() here left wit dangling whenever the refused request was the front one, so the
          // next ++/erase on it was a use-after-free: q4_inferd SIGSEGV'd silently on a repeated image request whose
          // rows the engine no longer held (a production DGX Spark, 19 Dec, 0.8.1-rc.2; reproduced, exit 139).
          wit = waiting.erase(wit);
          continue;
        }
      }
      if (snap_log) fprintf(stderr, "admit: P %d restored %d, free pages %zu, %zu snaps\n", P, L, free_pages.size(), snaps.size());
      if (step_log && !snaps.empty() && L < P / 2) {  // pf082s STEP_LOG: a request that restores little: where does it leave its nearest snapshot?
        const Snapshot* nb = nullptr;
        int nl = -1;
        for (auto& sn : snaps) {
          const int n = (int)std::min(sn.toks.size(), (size_t)P);
          int k = 0;
          while (k < n && sn.toks[k] == r->prompt[k]) k++;
          if (k > nl) nl = k, nb = &sn;
        }
        std::string a_, b_;
        for (int i = std::max(0, nl - 4); i < std::min((int)nb->toks.size(), nl + 6); i++) a_ += std::to_string(nb->toks[i]) + " ";
        for (int i = std::max(0, nl - 4); i < std::min(P, nl + 6); i++) b_ += std::to_string(r->prompt[i]) + " ";
        fprintf(stderr, "steplog-miss id %ld P %d restored %d: nearest of %zu snaps has %zu tokens (end %d), matches %d; snap [%s] prompt [%s] (from %d)\n",
                r->id, P, L, snaps.size(), nb->toks.size(), (int)nb->is_end, nl, a_.c_str(), b_.c_str(), std::max(0, nl - 4));
      }
      int fresh = need - shared;
      while ((int)free_pages.size() < fresh && evict_one(best, true)) {
      }
      if ((int)free_pages.size() < fresh) break;  // FIFO: wait for pages
      wit = waiting.erase(wit);
      r->slot = free_slots.back();
      free_slots.pop_back();
      for (int i = 0; i < shared; i++) {
        page_ref[best->pages[i]]++;
        r->pages.push_back(best->pages[i]);
      }
      while ((int)r->pages.size() < need) r->pages.push_back(alloc_page());
      int* bt = m.h_block_table.data() + (size_t)r->slot * m.max_pages;
      for (int i = 0; i < need; i++) bt[i] = r->pages[i];
      bool synthetic_prefix_toks = false;
      if (r->mongrel_kv) {
        if (dr) {
          release(r.get());
          sink.done(r->id, "error: unsupported_mongrel_kv_runtime: speculative drafter must be disabled for MongrelKV requests", P + mk_pfx, 0, 0);
          continue;
        }
#if defined(INFERD_CUDA_HAS_MONGRELKV) && defined(FN)
        if (m.ep > 1) {
          release(r.get());
          sink.done(r->id, "error: unsupported_mongrel_kv_runtime: CUDA FN MongrelKV requires EP=1", P + mk_pfx, 0, 0);
          continue;
        }
#endif
        // Always scrub slot state before hydrating so no prior-tenant GDN/conv/PLE/MTP/SWA state can leak.
        m.reset_slot(r->slot);
        std::string herr;
        int actual_end_pos = 0;
        std::vector<int> pfx_toks;
        bool hydrate_ok = false;
#if defined(INFERD_CUDA_HAS_MONGRELKV) && defined(FN)
        inferd::cuda_mk::FnGpuTarget tgt;
        tgt.n_layers = m.n_layers;
        tgt.hidden = HID;
        tgt.vocab = VOCAB;
        tgt.page_tokens = PAGE;
        tgt.max_ctx = m.max_ctx;
        tgt.att_kvh = ATT_KVH;
        tgt.att_d = ATT_D;
        tgt.idx_d = IDX_D;
        tgt.qsa_ratio = QSA_RATIO;
        tgt.hc = HC;
        tgt.ple_hist = PLE_HIST;
        tgt.ple_conv_k = 4;
        tgt.ple_ngram = 3;
        tgt.ple_index = 1;
        for (int li = 0; li < m.n_layers; ++li) {
          if (m.L[li].ple) { tgt.ple_index = li; break; }
        }
        tgt.eos = m.eos_id();
        tgt.gdn_nk = GDN_KH;
        tgt.gdn_nv = GDN_VH;
        tgt.gdn_dk = GDN_DK;
        tgt.gdn_dv = GDN_DV;
        tgt.gdn_dconv = 4;
        tgt.kv8 = m.kv8;
        tgt.state_dtype = m.state_dtype;
        tgt.has_mtp = m.has_mtp;
        tgt.kc = m.kc;
        tgt.vc = m.vc;
        tgt.idxk.assign(m.idxk.begin(), m.idxk.end());
        tgt.cbk.assign(m.cbk.begin(), m.cbk.end());
        tgt.gstate = m.gstate;
        tgt.cstate.assign(m.cstate.begin(), m.cstate.end());
        tgt.ple_cs = m.ple_cs;
        tgt.mtp_prev = m.mtp_prev_ptr();
        tgt.st = m.st;
        int ple_t[2] = {tgt.eos, tgt.eos};
        std::vector<uint16_t> mtp_h;
        hydrate_ok = inferd::cuda_mk::hydrate_fn_gpu(
            inferd::cuda_mk::global_policy(), tgt, r->slot, r->pages,
            r->mongrel_kv_pages, r->mongrel_kv_sys_sha, r->mongrel_kv_salt,
            actual_end_pos, pfx_toks, ple_t, mtp_h, herr);
#elif defined(INFERD_CUDA_HAS_MONGRELKV) && defined(GL)
        inferd::cuda_mk::GlGpuTarget tgt;
        tgt.n_layers = gl::NL;
        tgt.hkv = gl::HKV;
        tgt.dh = gl::DH;
        tgt.kpage = gl::KPAGE;
        tgt.max_ctx = m.max_ctx;
        tgt.max_slots = m.max_slots;
        tgt.ring_cap = m.ring_cap;
        tgt.max_rows = m.max_rows;
        tgt.kc = m.kc;
        tgt.vc = m.vc;
        tgt.sidx = m.sidx;
        tgt.ringk = m.ringk;
        tgt.ringv = m.ringv;
        tgt.st = m.st;
        int swa_min_pos = 0;
        hydrate_ok = inferd::cuda_mk::hydrate_gl_gpu(
            inferd::cuda_mk::global_policy(), tgt, r->slot, r->pages,
            r->mongrel_kv_pages, r->mongrel_kv_sys_sha, r->mongrel_kv_salt,
            actual_end_pos, pfx_toks, swa_min_pos, herr);
#else
        herr = "unsupported_mongrel_kv_runtime: CUDA engine built without <mongrelkv.h>";
#endif
        if (!hydrate_ok) {
          m.reset_slot(r->slot);
          release(r.get());
          sink.done(r->id, "error: " + herr, P + mk_pfx, 0, 0);
          continue;
        }
        if (actual_end_pos != mk_pfx || (int)pfx_toks.size() != actual_end_pos) {
          m.reset_slot(r->slot);
          release(r.get());
          sink.done(r->id, "error: MongrelKV hydrated prefix length disagrees with request metadata", P + mk_pfx, 0, 0);
          continue;
        }
        // F2: Commit per-slot metadata (ple_tok / slot_len / swa_min) ONLY AFTER verifying actual_end_pos == mk_pfx.
#if defined(INFERD_CUDA_HAS_MONGRELKV) && defined(FN)
        m.set_mongrel_kv_ple_tokens(r->slot, ple_t[0], ple_t[1]);
#elif defined(INFERD_CUDA_HAS_MONGRELKV) && defined(GL)
        m.slot_len[r->slot] = actual_end_pos;
        m.set_mongrel_kv_swa_min(r->slot, swa_min_pos);
        synthetic_prefix_toks = true;
#endif
        if (!pfx_toks.empty()) r->prompt.insert(r->prompt.begin(), pfx_toks.begin(), pfx_toks.end());
        r->prefilled = r->cached = actual_end_pos;
      } else if (best) {
        if (L % PAGE) m.copy_page(best->pages[shared], r->pages[shared]);
        m.copy_slot(best->sslot, r->slot);
        if (dr) dr->copy_slot(best->sslot, r->slot);
        best->used = now();
        best->hits++;
        r->src_len = L, r->src_hash = best->hash;
        r->prefilled = r->cached = L;
        if (best->is_end) r->snap_at.clear();  // only a short tail to compute: a header snapshot would cost another agent's slot
        cache_hits++;
        cached_tokens += L;
#if defined(DS) || defined(FN)
      } else if (tier_L && !m.tier_get(tier_id, r->slot, std::vector<int>(r->pages.begin(), r->pages.begin() + cdiv(tier_L, PAGE)))) {
        // 0.8.0 (item 30): the entry could not be restored (the engine logged why and dropped it): a miss, prefill from 0
        m.reset_slot(r->slot);
      } else if (tier_L) {
        r->src_len = tier_L, r->src_hash = tier_id;
        r->prefilled = r->cached = tier_L;
        cache_hits++;
        cached_tokens += tier_L;
#if defined(FN) || defined(DS)
        // keep the restored prefix on the GPU as a snapshot too, so the next question on this pack is a GPU hit rather
        // than another restore from the tier (the entry exists, so this writes nothing). DS since 17 Dec: after a restart
        // every question of a 190k pack restored it from disk again (26 restores of 283-338 ms, dst-hold-b3).
        if (m.n_snap) take_snapshot(r.get(), tier_L);
#endif
#endif
      } else {
        m.reset_slot(r->slot);
      }
      if (r->pen()) {
        const int pfx_skip = (r->mongrel_kv && synthetic_prefix_toks) ? r->cached : 0;
        const int pen_n = r->rep != 1.f ? std::max(0, (int)r->prompt.size() - pfx_skip) : 0;
        smp.reset_slot(r->slot, pen_n > 0 ? r->prompt.data() + pfx_skip : nullptr, pen_n);
      }
      r->state = Req::PREFILL;
      running.push_back(r);
    }
  }
};

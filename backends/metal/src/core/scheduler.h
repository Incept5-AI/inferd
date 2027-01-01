// Continuous-batching scheduler with a prefix cache for hybrid models.
//
// Each step mixes one decode token for every generating sequence with prefill chunks for new ones, under a
// token budget (vLLM-style chunked prefill). KV lives in 32-token blocks from a refcounted pool. GDN state
// lives in slots; a slot is either bound to a running sequence or holds a prefix-cache snapshot.
//
// Prefix cache: full KV blocks are entered into a trie keyed by their tokens, and immutable once there. A cache
// hit also needs the recurrent state at exactly that position, which cannot be rebuilt from KV, so each prompt's
// prefill is split at a snapshot point a little before its end (chat templates re-render the previous turn's
// tail differently, so follow-up turns diverge a few tokens early) and the slot is copied to a snapshot there.
// A new request resumes from the deepest trie node that carries a snapshot.
//
// Plain C++ (refactor P15, src/core/): the model, the drafter and slot copies record into the step's
// ops::StepRecorder from the backend; no Metal type appears here (tools/core_check.sh).
#pragma once
#include <set>
#include <unordered_set>
#include <chrono>
#include <cmath>
#include <deque>
#include <functional>
#include <random>
#include <unordered_map>
#include "backend.h"  // ops::Backend / StepRecorder: the scheduler records steps through the backend seam (P15)
#include "config.h"
#include "copydraft.h"
#include "srv_proto.h"  // srv::jstr (event text)
#include "drafter.h"
#include "grammar.h"
#include "logits_proc.h"
#include "kv_ledger.h"
#include "model.h"
#include "mtp.h"
#include "sampling.h"
#include "spill.h"
#include "step.h"
#include "tree.h"

struct MongrelKvPageSpec {
  std::string path;
  std::string manifest_path;
  std::string raw_path;
  bool has_pos_offset = false;
  uint32_t pos_offset = 0;
  bool has_expected_crc32 = false;
  uint32_t expected_crc32 = 0;
  std::string expected_sha256;
  std::string expected_system_prompt_sha256;
  std::string expected_base_fingerprint;
  std::string expected_model_fingerprint;
  std::string expected_tokenizer_fingerprint;
  std::string expected_adapter_fingerprint;
  std::string expected_prefix_token_sha256;
  std::string tenant_id;
};

struct Request {
  uint64_t id;
  std::vector<int> prompt;
  int max_tokens = 256;
  float temperature = 0, top_p = 1;
  int top_k = 0;  // 0: no limit (src/core/sampling.h: the one contract for every sampler)
  // Opt-in approximation (Codex review 2026-11-04, R03): speculate a sampled request the GPU sampler cannot draw
  // exactly (top_k above its K = 64 candidates, or top_k off with top_p 1) by truncating each speculative step to the
  // top K (before 2026-11-04 every sampled request was truncated to 16, silently).
  bool spec_truncate = false;
  std::vector<int> stop_ids;
  uint64_t seed = 0;
  bool has_seed = false;
  // Per-agent policy: max_context caps prompt + generated tokens (0: the server's max_ctx only; a longer prompt is
  // refused, generation stops at the cap with "length"); priority decides who is preempted first when the KV pool
  // runs dry (lowest first, then newest). Both act only at submit / preemption time, never per step.
  int max_context = 0;
  int priority = 0;
  // Prompt positions worth a prefix-cache snapshot (the front end sends where the system prompt ends), so agents that
  // share that much but diverge after it resume there instead of recomputing it.
  std::vector<int> snap_hints;
  // The next turn's prompt will extend this one's prompt + output token for token (thinking off: the template
  // re-renders the answer exactly), so snapshots taken while decoding let that turn resume near the answer's end.
  bool gen_snap = false;
  // The front end re-renders this turn's reply with leading / trailing whitespace stripped (the Qwen3.8 template's |trim),
  // so the next prompt reproduces the generated ids only up to the reply's last non-whitespace content (SNAP_TAIL,
  // Scheduler::tail_class: which tokens are whitespace comes with the "vocab" op). Snapshots past that point are useless.
  bool tail_trim = false;
  // Multimodal: M-RoPE positions [prompt, 3], the delta for later positions, and bf16 image features
  // [n, hidden] for the prompt rows whose token id is >= vocab (in prompt order).
  std::vector<int> mrope;
  int rope_delta = 0;
  std::vector<uint16_t> embeds;
  // Lazy image rows (packimg, 17 Dec; 0.7.9 prototype): the first embeds_skip image rows are NOT in `embeds`. The front
  // end sends them only when it believes the engine already holds the prefix that contains them (a document pack
  // asked again). Admission checks that the cached prefix covers every omitted row; otherwise the request ends at once
  // with "error: embeds needed" (nothing generated) and the front end resends it with every row.
  int embeds_skip = 0;
  // Structured output: a JSON Schema matcher (src/core/grammar.h). Host-sampled tokens are drawn under it. Greedy requests
  // stay speculative: a block's committed tokens are checked against it, and the first rejected one is replaced by that
  // row's masked argmax (exact); if drafts past it were already folded into the state, the sequence is re-queued to
  // re-prefill its prompt + output (Scheduler::step, rollback). Sampled requests are speculated only while the grammar
  // is inactive (reasoning): the block is cut right after </think>, and from there they decode one token per step under
  // Matcher::sample (the GPU's speculative sampler keeps 16 candidates; masking only afterwards is not exact).
  std::shared_ptr<gram::Matcher> grammar;
  // Agent contexts (docs/CONTEXTS.md). prefill_only: compute the prompt (cut to whole KV blocks), snapshot at its end and
  // finish without sampling; with ctx_name the chain is registered under that name, pinned (ctx_pin: exempt from
  // eviction) and/or written to the SSD tier (ctx_ssd). no_cache: take no snapshots for this request (one-off agents:
  // nothing of theirs stays in the prefix cache). session: the agent this turn belongs to; its latest snapshot is
  // evicted after other cached prefixes (and goes to the SSD tier first when there is one).
  bool prefill_only = false, no_cache = false, ctx_pin = false, ctx_ssd = false;
  std::string ctx_name, session;
  // Opt-in MongrelKV isolation (disabled by default): isolated from PrefixCache, Agent-Contexts, Sessions, and SpillTier.
  bool mongrel_kv = false;
  int mongrel_kv_prefix_tokens = 0;  // end position (start_pos + total_tokens) of the hydrated prefix
  std::string mongrel_kv_salt;
  std::string mongrel_kv_sys_sha;
  std::vector<MongrelKvPageSpec> mongrel_kv_pages;
  // OpenAI / vLLM extras (docs/API-COMPAT.md; src/core/logits_proc.h, the one implementation every server shares).
  // Processing (allowed_token_ids, bad_words, logit_bias, min_tokens, the three penalties, min_p) is applied to the
  // target's logits on the host sampler in vLLM's order. A processed request is never speculated (one token per step;
  // the GPU sampler cannot apply per-token state inside a block). proc.logprobs >= 0: each token event carries the
  // token's logprob under the raw target logits (vLLM's default "raw_logprobs") and the top N; speculated requests read
  // them from the verify rows.
  lproc::Params proc;
  bool processed() const { return proc.active(); }
};

// Engine → caller events. tokens: newly generated; done: finish reason "stop"/"length"/"error".
struct Event {
  uint64_t id;
  std::vector<int> tokens;
  bool done = false;
  std::string reason;
  int prompt_tokens = 0, completion_tokens = 0, cached_tokens = 0;
  std::string extra;  // raw JSON members appended to the done event (agent contexts: ,"ctx":{...})
};

struct PrefixCache {
  struct Node {
    int parent;          // -1 for children of the root
    std::vector<int> tokens;  // the block's KV_BLOCK tokens
    int block;           // KV block id (the trie holds one reference)
    int snapshot = -1;   // state slot holding the state after this block, or -1
    int children = 0;
    uint64_t last_used = 0;
    int pin = 0;       // pinned contexts whose chain runs through this node: never evicted
    int pin_snap = 0;  // pinned contexts ending here: the snapshot is never dropped
    int sess = 0;      // the latest snapshot of an agent session: evicted after unmarked prefixes
    int pe = 0;        // SNAP_KEEP_PE: the newest prompt-end snapshot on its chain (kept from redundant eviction)
    int depth = 0;     // blocks from the root, this one included
    int gap_end = -1;  // SNAP_KEEP_GAP: this snapshot lies within K tokens before the end (token position) of a turn
    int dsnap = 0;     // DSNAP_SPILL: the snapshot was taken while its turn decoded (SNAP_GEN / SNAP_CAPTURE)
  };
  std::unordered_map<int, Node> nodes;
  std::unordered_map<uint64_t, std::vector<int>> index;  // hash(parent, tokens) -> node ids
  int next_id = 0;

  static uint64_t key(int parent, const int* t) {
    uint64_t h = 1469598103934665603ull ^ (uint64_t)(parent + 1);
    for (int i = 0; i < KV_BLOCK; i++) h = (h ^ (uint32_t)t[i]) * 1099511628211ull;
    return h;
  }
  int find(int parent, const int* t) const {
    auto it = index.find(key(parent, t));
    if (it == index.end()) return -1;
    for (int id : it->second) {
      const Node& n = nodes.at(id);
      if (n.parent == parent && std::equal(n.tokens.begin(), n.tokens.end(), t)) return id;
    }
    return -1;
  }
  int insert(int parent, const int* t, int block) {
    int id = next_id++;
    nodes[id] = Node{parent, std::vector<int>(t, t + KV_BLOCK), block};
    nodes[id].depth = parent >= 0 ? nodes[parent].depth + 1 : 1;
    index[key(parent, t)].push_back(id);
    if (parent >= 0) nodes[parent].children++;
    return id;
  }
  void erase(int id) {
    Node& n = nodes[id];
    const auto k = key(n.parent, n.tokens.data());
    auto& v = index[k];
    v.erase(std::find(v.begin(), v.end(), id));
    if (v.empty()) index.erase(k);  // else the index grows with every evicted prefix (Codex review F06)
    if (n.parent >= 0) nodes[n.parent].children--;
    nodes.erase(id);
  }
};

struct Scheduler {
  Model& m;  // the model interface (src/core/model.h); what the runtime knows of it, read once the model is loaded:
  const core::ModelInfo mi;
  const core::DeviceCaps dc;   // GPU and GEMM row-tile facts for the spec policy (never the model's GEMM members)
  const core::Capacity mcap;   // step rows and sequences, state slots, the KV pool, the block-table width
  core::SpecCaps mspec;        // the verify scratch, as sized by enable_spec (constructor)
  ops::Backend& be;
  core::StepHost step_host;  // this step's rows and sequences (reused across steps)
  core::StepResult step_res;  // its outputs (views into the model's buffers), read after the step completes
  int max_running, step_tokens, snap_margin;
  uint64_t clock = 0;

  // KV block pool (refcounted) and state-slot pool.
  std::vector<int> block_ref;
  // Free KV blocks: a stack with lazy removal (is_free is the truth), so a sequence can also take a specific
  // block: the one right after its previous block, keeping groups of 4 logical pages physically contiguous where
  // possible (attn_mpp then reads a 128-key K tile in one matmul).
  std::vector<int> free_blocks;
  std::vector<char> is_free;
  size_t n_free = 0;
  // Aligned groups of 4 blocks that are entirely free (lazy stack, grp_free is the truth). A sequence starting a new
  // group of 4 logical pages takes a whole free group, so the pool does not fragment over a long uptime: scattered
  // pages cost 10% at 256k x 1 and 14% at 128k x 4 per verify step (decode_test BENCH_SHUFFLE, 2026-10-31), the two
  // cells the milestone run lost to Splash after hours of earlier runs on the same server.
  std::vector<uint8_t> grp_free;
  std::vector<int> free_groups;
  // Elastic KV (ELASTIC_KV, issue #24; src/core/kv_ledger.h): only blocks of committed extents are ever free, and the
  // free blocks / groups are ordered sets so allocation takes the LOWEST free group or block (the top extents drain and
  // can be given back). nullptr (the default): the stacks above, unchanged.
  kvl::ElasticKV* ek = nullptr;
  std::set<int> ek_blocks, ek_groups;
  void push_free(int b) {
    if (ek) {
      is_free[b] = 1; n_free++; ek_blocks.insert(b);
      if (++grp_free[b / 4] == 4) ek_groups.insert(b / 4);
      return;
    }
    is_free[b] = 1; n_free++; free_blocks.push_back(b);
    if (++grp_free[b / 4] == 4) free_groups.push_back(b / 4);
    // The lazy stacks keep stale entries for blocks taken by group or by hint; rebuild them from the flags before
    // they outgrow the pool (Codex review R03: 4 blocks left 40,004 stack entries after 10,000 cycles).
    if (free_blocks.size() > 2 * (size_t)mcap.n_blocks + 64 || free_groups.size() > (size_t)mcap.n_blocks / 2 + 64) {
      free_blocks.clear();
      free_groups.clear();
      for (int x = 0; x < mcap.n_blocks; x++) if (is_free[x]) free_blocks.push_back(x);
      for (int gi = 0; gi < (mcap.n_blocks + 3) / 4; gi++) if (grp_free[gi] == 4) free_groups.push_back(gi);
    }
  }
  std::vector<int> free_slots;
  PrefixCache cache;
  int snapshot_count = 0;
  // Models with no per-sequence state besides KV (pure attention: Muse Glimmer, Gemma-4; no drafter or MTP head,
  // whose context rings and state live in slots too) can resume at any cached block, so their prefixes need no
  // snapshot slot. Until 2026-11-02 they were capped by slots like the hybrids: 16 agents x 32k on a mini kept one
  // cached prefix per slot and re-prefilled the rest one after another (Glimmer, M5 Pro: worst TTFT 503 s). Now
  // every trie node is a resume point; snapshot points are only marked (kNoState) so the SSD tier writes those chains
  // when they are evicted. PREFIX_ANY=0 restores the slot-capped behaviour.
  bool stateless = false;
  static constexpr int kNoState = -2;
  // Trie nodes entered (and snapshots published) while encoding the current step: their KV and state are written by
  // that step's command buffer, so eviction and the SSD tier must not touch them until it has completed.
  std::unordered_set<int> pending_nodes;
  std::vector<int> pending_snaps;
  // Exact context limit in tokens (the server's max_ctx); 0: the block table's capacity.
  int ctx_limit = 0;
  // Flash-Next without the QSA indexer (QSA=0) is exact only while every query sees <= 2,048 keys.
  int qwen4_exact = 2048;
  bool qwen4_long = knob::on(KN::FN_ALLOW_LONG);

  struct Seq {
    Request req;
    std::vector<int> tokens;  // prompt + generated
    int computed = 0;         // tokens whose KV/state are in the slot
    int pick_out = -1;        // X1: the staged token is the model's pick at this output row of step pick_step
    uint64_t pick_step = 0;
    int slot = -1;
    std::vector<int> blocks;
    int cached = 0;
    std::vector<int> snap_pts;  // positions to snapshot at (block-aligned, ascending): the prompt's end, plus any
                                // shared-prefix point a fan-out follower asked for
    int next_snap() const { return snap_pts.empty() ? -1 : snap_pts.front(); }
    int pe_pos = -1;  // SNAP_KEEP_PE: this turn's prompt-end snapshot position
    void add_snap(int pos) {
      auto it = std::lower_bound(snap_pts.begin(), snap_pts.end(), pos);
      if (it == snap_pts.end() || *it != pos) snap_pts.insert(it, pos);
    }
    int generated = 0;
    int bypassed = 0;  // admissions that went past this waiting request (ADMIT_LOOKAHEAD aging)
    bool spec_ok = false;                      // greedy and a drafter is loaded: decode by draft + verify
    bool spec_at_submit = false;               // spec_ok as admitted (reported in the done event: "spec")
    int spec_host_rows = 0;                    // speculative rows sampled on the host (nucleus beyond K; "spec_host")
    int stop_tok = -1;                         // the stop id that ended the request (done event: "stop_tok")
    lproc::State pst;                          // processed requests: the history penalties / bad_words read
    std::vector<spec::CtxRow> pend;            // last step's committed rows, to enter into the drafter context
    std::mt19937_64 rng;
    std::vector<int> ext_idx;  // per prompt position: image feature row, or -1 (empty for text-only prompts); -2: omitted (embeds_skip)
    // Lazy image rows: the trie node this sequence resumed from, pinned (chain + snapshot) while the sequence lives, so
    // a preemption can never lose the prefix that holds its omitted rows (it re-admits from the same node). -1: none.
    int lazy_pin = -1;
    bool mtp_fold = false;     // MTP: the last step left this sequence's d1 / pass-0 state on the GPU (MtpDrafter::fold)
    CopyIndex copy;            // COPY_DRAFT: n-gram index of tokens (src/core/copydraft.h)
    std::vector<int> cdraft;   // COPY_DRAFT: this step's copy chain (verified instead of the MTP drafts), or empty
    int cmatch = 0;            // COPY_DRAFT: that chain's match length
    int fill = 0;              // SPEC_FILL: verify rows on top of the step's block (spare rows of the last row tile)
    float acc = 0.5f;          // SPEC_FILL: running share of this sequence's verify rows that committed
    bool resumed = false;      // preempted mid-generation: re-prefilling prompt + output before decoding again
    bool snap_due = false;     // SNAP_GEN: the last step ended exactly on a decode snapshot boundary
    int last_snap = 0;         // SNAP_GEN: position of this sequence's last decode snapshot
    int cap_at = -1, cap_slot = -1;  // SNAP_CAPTURE: this step's replay snapshot (block boundary, reserved slot)
    int hold_node = -1;               // SNAP_HOLD_WAIT: the snapshot this waiting request resumes from (held for it)
    int stable_end = 0;        // SNAP_TAIL: a snapshot at or below this position is reproduced by the next turn's prompt
    bool tail_lead = false;    // SNAP_TAIL: the reply starts with whitespace (the front end then re-tokenises it all)
    bool prefilling() const { return computed < (int)tokens.size(); }
    // Generating: only the staged (last sampled, not yet processed) token is outstanding.
    bool decoding() const { return generated > 0 && !resumed; }
    // Blocks this sequence will hold by the end of its turn, with up to `reserve` generated tokens.
    int target_blocks(int reserve) const {
      // context so far plus the remaining output allowance (capped by the reserve)
      const int pfx = (req.mongrel_kv && computed == 0) ? req.mongrel_kv_prefix_tokens : 0;
      int base = (int)tokens.size() + pfx + std::min(std::max(0, req.max_tokens - generated), reserve) + kMaxBlock + 1;
      return std::max((int)blocks.size(), (base + KV_BLOCK - 1) / KV_BLOCK);
    }
  };
  std::deque<Seq> waiting;
  std::vector<Seq> running;
  std::function<void(const Event&)> emit;
  // Opt-in MongrelKV hydrator wired by the server (nullptr when disabled -> fail closed with zero standard-path cost).
  // Hydrates model caches via core::CacheView::block_regions/slot_regions, returning "" on success or an error string.
  std::function<std::string(Seq&, Model&, int&, std::vector<int>&)> mongrel_kv_hydrate;

  // The one drafter (src/core/drafter.h; refactor P13), and its typed views for the drafter-specific planning: d =
  // the block drafter, DFlash2 (block policy, tuner, token trees, SPEC_FILL, its block scratch), mtp = Flash-Next's MTP
  // head (passes, folds, the copy-chain check). At most one view is set.
  spec::Drafter* drafter = nullptr;
  spec::BlockDrafter* d = nullptr;
  MtpDrafter* mtp = nullptr;
  std::vector<int> last_prompt;  // per planned sequence: its last row completes a greedy prompt (MTP fold)
  // INFERD_DEBUG=adm: the compact admission / step-shape log only (one line per step while anything prefills or
  // waits, MTP acceptance by draft depth per window); any other value: the full scheduler log. Host-only, no bits.
  bool adm_log = knob::raw(KN::INFERD_DEBUG) && !strcmp(knob::raw(KN::INFERD_DEBUG), "adm");
  bool debug = knob::present(KN::INFERD_DEBUG) && !adm_log;
  const char* adm_why = "";           // admit(): why the first request left waiting stopped (fit / evict / leader)
  int adm_new = 0;                    // admit(): requests admitted this step
  uint64_t adm_hist[2][17] = {};      // MTP-only cycles: [0] drafts per cycle, [1] committed tokens (this window)
  uint64_t adm_cyc = 0, adm_tok = 0, adm_ccyc = 0, adm_ctok = 0;  // window: all cycles / copy cycles
  uint64_t adm_drop_slot = 0, adm_drop_leaf = 0;  // evict(): snapshots dropped from an inner node / with their leaf (cumulative)
  std::vector<std::pair<int, int>> spec_blocks = parse_blocks(knob::raw(KN::SPEC_BLOCKS) ? knob::raw(KN::SPEC_BLOCKS) : "");
  // Qwen4 targets: the most rows a drafted chain block may verify (0 = no cap). Qwen4-35B-A3B's verify of 16-row blocks
  // committed a token the target ranks below its top 20 (RadixArk's DFlash2, 5 Dec 2026; 8 and 12 rows: near-ties only), so
  // every drafter's chain (DFlash2, the MTP head, SPEC_BLOCKS) stops at 8. Context-copy chains keep 0.7.0's 12 (COPY_K 11).
  int q4_rows = 0;
  static std::vector<std::pair<int, int>> parse_blocks(const std::string& v) {
    // "8:4,16:3,32:2": more than 8 decoding -> block 4, more than 16 -> 3, ...
    std::vector<std::pair<int, int>> r;
    size_t i = 0;
    while (i < v.size()) {
      size_t c = v.find(':', i), e = v.find(',', i);
      if (c == std::string::npos) break;
      r.push_back({atoi(v.substr(i, c - i).c_str()), atoi(v.substr(c + 1, e - c - 1).c_str())});
      if (e == std::string::npos) break;
      i = e + 1;
    }
    return r;
  }
  uint64_t stat_cycles = 0, stat_committed = 0, stat_preempted = 0;
  // StepPipeline, stage 2 (refactor X1; X1_PICK): greedy rows without a grammar or logit processing take the model's
  // GPU pick (the host argmax's rule) instead of a host argmax over the logits, and a lone decode row is fed its token
  // from the previous step's pick on the GPU. pick_cur: the ring entry the last step wrote; step_no: steps planned.
  bool picks = false;
  bool x1_check = knob::on(KN::X1_CHECK);
  int pick_cur = 0;
  uint64_t step_no = 0, stat_picks = 0, stat_feeds = 0;
  static bool pick_ok(const Request& q) { return q.temperature <= 0 && !q.grammar && !q.processed(); }
  // StepPipeline, stage 3 (X1_LOOK): lookahead. `flight` is a step submitted and not yet waited for: its rows are the
  // running sequences in order (one row each, output row j for running[j]), its picks go to ring entry `ring`. While
  // it is live a sequence's `computed` and `tokens` do not include its row. See look_ok() for when the next step may
  // be submitted before the flight is read, and drain() for everything else.
  bool look = false;
  struct Flight {
    std::unique_ptr<ops::StepRecorder> rec;
    std::vector<uint64_t> ids;
    int ring = 0;
    uint64_t step = 0;
    bool live = false;
  } flight;
  int look_stage = 0;
  std::vector<std::array<int, 3>> look_tok;  // per row: the two tokens before it and its own (0 when fed blind)
  uint64_t stat_look = 0, stat_drain = 0;
  uint64_t stat_x1_tokens = 0;  // tokens delivered (X1_PROF: tokens per step)
  // X1_PROF=N (timing only; refactor X1 stage 1): where the time of a lone decoder's steps goes. Per step, in ms:
  // gap (the previous step()'s return to this entry: the server's event flush and request poll), plan (entry to the
  // recorder), enc (recorder to the last submit), s2g (recorder to the first GPU start), span (first GPU start to last
  // GPU end), busy (the submissions' GPU time summed; span - busy = the GPU waiting for the host inside a step), wake
  // (last GPU end to the host running again), post (wake to return: picks, sampling, events), subs (submissions).
  // period = gap + plan + s2g + span + wake + post is the time per step; host = period - busy.
  struct X1Prof {
    enum { GAP, PLAN, ENC, S2G, SPAN, BUSY, WAKE, POST, PERIOD, SUBS, TOK, N };
    std::vector<double> v[N];
    std::chrono::steady_clock::time_point last_ret{};
    bool last_ok = false;
    int every = knob::i(KN::X1_PROF);
    static double med(std::vector<double>& a) {
      std::nth_element(a.begin(), a.begin() + a.size() / 2, a.end());
      return a[a.size() / 2];
    }
    static double mean(const std::vector<double>& a) {
      double s = 0;
      for (double x : a) s += x;
      return s / a.size();
    }
    void report(const char* what) {
      static const char* nm[N] = {"gap", "plan", "enc", "s2g", "span", "busy", "wake", "post", "period", "subs", "tok"};
      fprintf(stderr, "x1prof %s %zu steps, median (mean) ms:", what, v[0].size());
      const double host = mean(v[PERIOD]) - mean(v[BUSY]);
      for (int i = 0; i < N; i++) { const double mn = mean(v[i]); fprintf(stderr, " %s %.3f (%.3f)", nm[i], med(v[i]), mn); }
      fprintf(stderr, " | host (mean period - busy) %.3f\n", host);
      for (auto& a : v) a.clear();
    }
  } x1prof;
  // Speculative sampling (R03): rows committed by sampled sequences, rows of those the host sampled (nucleus beyond the
  // GPU's K candidates), sampled requests not speculated because the GPU sampler cannot draw them exactly.
  uint64_t stat_spec_sampled_rows = 0, stat_spec_host_rows = 0, stat_spec_refused = 0;
  uint64_t stat_grammar_fix = 0, stat_grammar_rollback = 0;  // structured output: replaced block tokens, re-prefills
  // COPY_DRAFT (MTP path, greedy sequences; 0 off): context-copy chains of up to COPY_K drafts (n-gram COPY_NG) replace
  // the MTP head's drafts when longer than them and (COPY_CHECK) their first token is the MTP head's own d1.
  // Default (since 3 Nov): any number of decoders (engine-pf gates, Studio, Flash-Next: wall.py decode at N=4 309 -> 341,
  // N=8 444 -> 473 tok/s; conc 16k x8/16/32 483.6/796.6/1033.6 vs 499.1/739.9/1006.0; exactness vs plain greedy
  // decoding as MTP alone, see the study log). COPY_DRAFT=1: any load (as the default); COPY_SOLO=1: only while a single sequence
  // decodes (the 2 Nov default); 0: off.
  int copy_on = knob::i(KN::COPY_DRAFT);
  bool copy_solo = knob::on(KN::COPY_SOLO);
  int copy_k = (int)knob::strict(KN::COPY_K);
  int copy_check = knob::i(KN::COPY_CHECK);
  int copy_trust = knob::i(KN::COPY_TRUST);  // match length to use without d1
  // COPY_DF (DFlash2, greedy; gap-spec 12 Dec): a copy chain of exactly the block's L - 1 drafts replaces the drafter's
  // chain when its n-gram match is at least copy_df tokens long. Same rows as the chain, so the step's shape is unchanged.
  int copy_df = knob::i(KN::COPY_DF);
  uint64_t stat_copy_cycles = 0, stat_copy_committed = 0;
  CopyPolicy copy_pol;  // COPY_DRAFT=1: adaptive chain length (tokens per ms); COPY_DRAFT=2: always the longest chain
  // COPY_SAMPLED: sampled sequences choose their chains from their own table. A sampled verify accepts a draft with
  // probability p(d) of the target, so their chains commit less per row than greedy ones (Qwen4-35B agent turns, 4 Dec
  // 2026: 4.8 tokens per copy cycle); in one table those outcomes would shorten the greedy sequences' chains.
  CopyPolicy copy_pol_s;
  int prefill_step = 0;  // see step(); set by the server (PREFILL_STEP)
  // From the agent-contexts prototype (engine-ctx-prefill-policy.patch, 2 Nov): PREFILL_SHORT orders the prefill
  // budget (prompts with at most this many tokens left first), PREFILL_PRIORITY orders running work by priority.
  int prefill_short = knob::i(KN::PREFILL_SHORT);  // see step()
  bool prefill_priority = knob::on(KN::PREFILL_PRIORITY);  // see step()
  // PREFILL_PRIO (2026-11-02, engine-pf): while prompts are still prefilling and at most this many sequences decode,
  // a step takes the full prefill budget (max(step_tokens, PREFILL_STEP) prompt rows) on top of the decoders' rows,
  // instead of the decoders' rows coming out of step_tokens: users released together reach their first token sooner
  // and the prompts run at the large-step rate. 0: off (the decoders' rows come out of step_tokens). Default 16 since
  // 3 Nov (Studio wall.py, 14k prompts + 6,400 tokens, 2 trials: Flash-Next N=8 last first token 32.5 -> 29.5 s, total
  // 149.2 -> 144.9 s, N=4 99.4 -> 98.2; 27B with PF8 neutral within the spread (N=4 70.0 -> 72.9, N=8 123.0 / 175.1
  // -> 123.8 / 122.6 per trial); conc 16k x 8/16/32 level for both). Default max_running since 8 Nov: with 16 the
  // budget stopped at 16 decoders, so at 128 agents a round's new turns got only what 128 x 4 verify rows left of the
  // step, and half the agents waited 13-42 s for a first token (Studio, Flash-Next, 128 x 16k quick64, 5 runs each:
  // 1,484.2 -> 1,518.0 tok/s, slowest round-3 first token 38 -> 16 s; results/s128-2026-11-07).
  int prefill_prio = knob::i(KN::PREFILL_PRIO, max_running);
  // ROW_CLASS: decode-only and one-prompt steps in turn (see step()); cls_turn alternates them
  bool row_class = false;  // resolved in the constructor (needs mi)
  bool cls_turn = false;
  // PREFILL_MIN: prompt rows every step keeps for prefill even when the decoders' rows use up step_tokens (a floor:
  // without it a step with many wide verify blocks can starve new prompts). 0: off.
  int prefill_min = knob::i(KN::PREFILL_MIN);
  // ADMIT_LOOKAHEAD (Codex S05 / R11): requests behind a head that cannot be admitted (KV budget, slot, fan-out leader)
  // may be admitted if they fit; one bypassed ADMIT_AGE times stops further bypassing (the starvation bound). Default 8
  // since 3 Nov: level on conc 16k x 8/16/32 for both models and on mixed arrivals with small KV pools; 0 off.
  int admit_lookahead = knob::i(KN::ADMIT_LOOKAHEAD);
  int admit_age = knob::i(KN::ADMIT_AGE);
  SpillTier* spill = nullptr;  // SSD tier (SPILL_DIR), or none
  uint64_t stat_async_waits = 0;  // SPILL_ASYNC: evictions / allocations that had to wait for the writer
  size_t async_pinned = 0;        // SPILL_ASYNC: blocks pinned for the writer and not yet unpinned
  // SPILL_ASYNC: unpin the blocks of finished writes (wait: first wait until every queued write is done).
  void async_unpin(bool wait) {
    if (wait) { spill->wait_all(); stat_async_waits++; }
    for (int b : spill->poll()) { unref_block(b); async_pinned--; }
  }
  // Most decoders that still get the full (8-token) block. 16k follow-ups, block 8 vs 5: N=4 339 vs 314 tok/s,
  // N=8 405 vs 445, N=16 450 vs 515 (real agent text accepts less than the spec_test prompts suggest).
  int spec_wide = knob::i(KN::SPEC_WIDE);
  // MTP (Flash-Next): above mtp_wide decoders a cycle verifies 3 rows (2 drafts) instead of MTP_K + 1, since each step
  // is then priced by its rows. Studio, Flash-Next, 128 x 16k quick64, 5 runs each: MTP_K=3 1,580.0 vs MTP_K=2
  // 1,604.7 tok/s (round 1, with nothing yet to copy-draft from, 1,461 vs 1,396; rounds 2-3 1,695 / 1,585 vs
  // 1,708 / 1,711); 160 agents ran on 2 drafts too (results/s128-2026-11-07). Untested between 16 and 96 decoders,
  // so the default only engages where it was measured. 0 off; SPEC_BLOCKS overrides.
  int mtp_wide = (int)knob::strict(KN::MTP_WIDE);
  // Blocks past 8 (12, 16: 2026-11-02) only while decoders x block stays within spec_wide_rows verify rows: one stream
  // verifies 16 rows for about the price of 8 (the linears are weight-bandwidth-bound and W4A8 runs 16-row tiles), so
  // block 16 pays alone and for a few streams; fleets keep 4-8. The fixed rule (SPEC_AUTO=0) uses the widest such block.
  int spec_wide_rows = (int)knob::strict(KN::SPEC_WIDE_ROWS);
  // The block policy for 8-row tiles without neural accelerators (SG_TILES; dense targets, where it was measured):
  // see the constructor and step(). SG_POLICY=0: the rule from before the tiles (start at 5, tuner 4/5/8, 16-node trees).
  bool sg_policy_on = knob::strict(KN::SG_POLICY);
  bool sg_policy() const { return sg_policy_on && !dc.tensor_units && dc.sg_tiles && !mi.moe; }
  int max_block_for(int n_dec) const {
    int L = d ? d->block : 1;
    while (L > 8 && n_dec * L > spec_wide_rows) L = L > 12 ? 12 : 8;
    return L;
  }
  // The most verify rows the policy above (and token trees) can plan in one step for up to max_seqs decoders with a
  // drafter of widest block `block`, counted at the drafter attention's row instance (5/8/12/16). The server sizes
  // the verify scratch, the GDN tapes and the drafter's block scratch with it (Qwen35::enable_spec): 16 sequences
  // need 128 rows (16 x 8: the tuner may pick 8 for a fleet), not 16 x 16. SPEC_BLOCKS overrides the policy, so
  // then every sequence at the widest block. step() clamps chain blocks to it (the drafter's max_rows) as a guard.
  // The cap itself moved to core::SpecSizing::cap (refactor P13: the one sizing source); the name stays for the registry.
  static int spec_rows_cap(int max_seqs, int block) { return core::SpecSizing::cap(max_seqs, block); }

  // Self-tuning speculation width (SPEC_AUTO=0: the fixed rule above). The best block depends on load and context
  // (2026-10-31, Studio, 8-bit KV: 8 agents x 16k favour block 4 or 8 equally, x 128k block 8 by ~10%; 16 x 16k
  // block 4 by ~10%) and on how well the drafter reads the current text, so neither is fixed: acceptance is an EMA
  // of "the first k drafts were all accepted" per position (from every greedy cycle), giving E(L) committed tokens
  // per cycle; the cost is the measured wall time of decode-only steps per regime (decoders x mean context) and
  // block. Each regime tries every candidate a few times, then takes the best n * E(L) / T(L), re-testing one
  // other candidate every 16th step.
  struct BlockTuner {
    static constexpr int kC = 5;
    int far_every = 1;  // set to 4 without neural accelerators (see choose)
    int cand[kC] = {4, 5, 8, 12, 16};  // MoE targets: {2, 3, 4, 5, 8} (the Scheduler constructor)
    double hits[kMaxBlock] = {}, trials[kMaxBlock] = {};
    struct Cell { double t[kC] = {}; int n[kC] = {}; uint64_t steps = 0;
                  double a[kC] = {}, r[kC] = {}; uint64_t last[kC] = {}; int nr[kC] = {}; };
    // SPEC_TUNE=2 (q27-gap, opt-in, host-only): "probe" mode. Each regime keeps an EWMA (weight SPEC_TUNE_ALPHA) of the
    // tokens committed per ms measured at each block (r) and of the tokens per cycle (a), and takes the best block.
    // Every SPEC_TUNE_PROBE-th step it probes the candidate measured longest ago. With SPEC_TUNE_CAP > 0, probes go only
    // to wider blocks, and only while the best block's tokens per cycle are at least that fraction of its length.
    // No acceptance model, so nothing lags a change of text. The 27B on the M5 Pro held block 4 through rounds 2-3 while
    // 96-97% of its cycles committed 4/4, and those runs fell to 4.2 tok/cycle.
    // Results (exact, SNAP_CAPTURE=1 DSNAP_SPILL=0, 4 interleaved runs per arm):
    //   16 x 16k: default 197.2, SPEC_TUNE=2 212.3, + SPEC_TUNE_CAP=0.9 215.8 tok/s.
    //   8 x 16k: default 177.3-191.7 (bimodal), SPEC_TUNE=2 186.2, + SPEC_TUNE_CAP=0.9 190.5 (sd 0.8).
    int mode = knob::i(KN::SPEC_TUNE);
    int probe_every = knob::i(KN::SPEC_TUNE_PROBE);
    double alpha = knob::strictf(KN::SPEC_TUNE_ALPHA);
    double cap_frac = knob::strictf(KN::SPEC_TUNE_CAP);
    int choose_probe(Cell& c, int maxL, int dflt) {
      int best = -1, oldest = -1;
      for (int i = 0; i < kC; i++) {
        if (cand[i] > maxL) continue;
        if (c.nr[i] == 0) return i;  // every candidate measured once first (the fixed rule's block first: choose)
        if (best < 0 || c.r[i] > c.r[best]) best = i;
      }
      if (best < 0) {
        for (int i = 0; i < kC; i++) if (cand[i] == dflt) return i;
        return 0;
      }
      // probing the stalest block whatever its width cost 2.7% at 8 x 16k (block 8 at 7.8 tok/cycle counted as at cap,
      // and the probes went to blocks 4 / 5), so with SPEC_TUNE_CAP > 0 only wider blocks are probed
      const bool capped = cap_frac <= 0 || c.a[best] >= cap_frac * cand[best];
      if (probe_every > 0 && c.steps % probe_every == 0 && capped)
        for (int i = 0; i < kC; i++)
          if (cand[i] <= maxL && i != best && (cap_frac <= 0 || cand[i] > cand[best]) &&
              (oldest < 0 || c.last[i] < c.last[oldest])) oldest = i;
      return oldest >= 0 ? oldest : best;
    }
    std::unordered_map<int, Cell> cells;
    // SPEC_TUNE=3 (q27-gap3 26 Nov, opt-in, host-only): "model" mode, acceptance decoupled from cost. Mode 2's per-block
    // tokens-per-ms EWMA mixes the two: one step's committed tokens are noisy (8 agents on similar text accept together)
    // and a block measured once during a hard stretch keeps its low rate, so the 27B at 8 x 16k (M5 Pro) ran block 4 / 5
    // for most of round 1 although block 8 was 10-28% cheaper per committed token (q27-m5pro-gap Session 4f). Here:
    // - Cost: the measured wall ms of a decode-only step per candidate, per cell of EXACT decoders x context bucket (the
    //   step's rows decide its GEMM tiles: at 8 decoders block 5 = 40 rows costs ~1.37x block 4 and ~0.95x block 8).
    //   Costs are steady, so few samples suffice; an unmeasured cell borrows the nearest decoder count's cost.
    // - Acceptance: per draft depth k, P(draft k accepted | drafts 1..k-1 accepted), from every greedy cycle, decayed
    //   by SPEC_TUNE_QDECAY per step. A depth not verified lately (deeper than the current block) shrinks to the pooled
    //   rate of the depths that were (weight 4 cycles), so E(L) for a wider block follows the text instead of staying
    //   at an old value (mode 1's lock-in: block 4 at 4.00 / 4 per cycle with depths 4-7 frozen low).
    // - Choice: the best E(L) / T(L). An unmeasured candidate is probed when its score with an optimistic cost (the
    //   costliest narrower block's) beats the best; every 2 x SPEC_TUNE_PROBE steps a candidate within 10% of the best
    //   whose cost is 32+ steps old (or borrowed) is re-measured.
    // SPEC_TUNE_WIDE=1 also offers blocks 12 / 16 while decoders x block fits the verify scratch the server sized
    // (Scheduler::spec_rows_cap), instead of SPEC_WIDE_ROWS (32 rows): quick64's follow-up rounds accept ~99% of 7 drafts.
    double qdecay = knob::strictf(KN::SPEC_TUNE_QDECAY);
    bool wide3 = knob::on(KN::SPEC_TUNE_WIDE);
    double wide_q = knob::strictf(KN::SPEC_TUNE_WIDE_Q);
    double qh[kMaxBlock] = {}, qn[kMaxBlock] = {};  // depth k = 1..kMaxBlock-1: decayed accepted / reached
    struct Cost { double t[kC] = {}; int n[kC] = {}; uint64_t last[kC] = {}; uint64_t steps = 0, last_probe = 0; };
    std::unordered_map<int, Cost> costs;  // key: exact decoders * 8 + context bucket
    int ck_last = -1;
    static int ckey(int n_dec, int k) { return std::min(n_dec, 1 << 12) * 8 + k % 8; }
    void observe(int L, int c) {  // one greedy cycle of block L committed c tokens (c - 1 drafts accepted)
      for (int k = 1; k < L && k < kMaxBlock; k++) {
        qn[k] += 1;
        if (k <= c - 1) qh[k] += 1;
        else break;
      }
    }
    double qbar() const {  // pooled conditional acceptance (prior 0.75 at weight 4)
      double h = 3, n = 4;
      for (int k = 1; k < kMaxBlock; k++) h += qh[k], n += qn[k];
      return h / n;
    }
    double expect3(int L) const {
      const double qb = qbar();
      double e = 1, p = 1;
      for (int k = 1; k < L && k < kMaxBlock; k++) e += p *= (qh[k] + 4 * qb) / (qn[k] + 4);
      return e;
    }
    // Step ms of candidate i in cost cell key: 1 = measured here, 2 = borrowed from the nearest decoder count, 0 = none.
    int cost3(int key, int i, double& t) const {
      if (auto it = costs.find(key); it != costs.end() && it->second.n[i] > 0) return t = it->second.t[i], 1;
      const int nd = key / 8, cb = key % 8;
      for (int dd = 1; dd <= 64; dd++)
        for (int s : {-1, 1}) {
          const int m = nd + s * dd;
          if (m < 1) continue;
          if (auto it = costs.find(m * 8 + cb); it != costs.end() && it->second.n[i] > 0) return t = it->second.t[i], 2;
        }
      return 0;
    }
    int choose3(int key, int maxL, int dflt) {
      for (int k = 1; k < kMaxBlock; k++) qh[k] *= 1 - qdecay, qn[k] *= 1 - qdecay;
      ck_last = key;
      Cost& c = costs[key];
      c.steps++;
      double T[kC] = {}, S[kC] = {};
      int src[kC] = {}, best = -1;
      for (int i = 0; i < kC; i++) {
        if (cand[i] > maxL) continue;
        src[i] = cost3(key, i, T[i]);
        if (src[i]) {
          S[i] = expect3(cand[i]) / T[i];
          if (best < 0 || S[i] > S[best]) best = i;
        }
      }
      if (best < 0) {
        for (int i = 0; i < kC; i++) if (cand[i] == dflt) return i;
        return 0;
      }
      if (c.steps - c.last_probe >= 2) {  // unmeasured candidates: probe one whose optimistic score beats the best
        int pi = -1;
        double ps = S[best];
        for (int i = 0; i < kC; i++) {
          if (cand[i] > maxL || src[i]) continue;
          double tl = 0;
          for (int j = 0; j < i; j++) if (src[j] && cand[j] <= maxL) tl = std::max(tl, T[j]);
          const double so = tl > 0 ? expect3(cand[i]) / tl : 1e30;
          if (so > ps) pi = i, ps = so;
        }
        if (pi >= 0) return c.last_probe = c.steps, pi;
      }
      const int every = 2 * std::max(1, probe_every);
      if (c.steps % every == 0) {  // re-measure a close contender whose cost is borrowed or 32+ steps old
        int pi = -1;
        for (int i = 0; i < kC; i++)
          if (i != best && src[i] && S[i] >= 0.9 * S[best] && (src[i] == 2 || c.steps - c.last[i] >= 32) &&
              (pi < 0 || S[i] > S[pi])) pi = i;
        if (pi >= 0) return c.last_probe = c.steps, pi;
      }
      return best;
    }
    static int key(int n_dec, double ctx) {
      const int nb = n_dec <= 2 ? n_dec : n_dec <= 4 ? 4 : n_dec <= 6 ? 6 : n_dec <= 8 ? 8 : n_dec <= 12 ? 12 :
                     n_dec <= 16 ? 16 : n_dec <= 24 ? 24 : n_dec <= 32 ? 32 : 64;
      const int cb = ctx < 12e3 ? 0 : ctx < 24e3 ? 1 : ctx < 48e3 ? 2 : ctx < 96e3 ? 3 : ctx < 192e3 ? 4 : 5;
      return nb * 8 + cb;
    }
    double expect(int L) const {  // committed tokens per cycle at block L (the bonus token included)
      double e = 1;
      for (int k = 1; k < L; k++) e += trials[k] > 4 ? hits[k] / trials[k] : std::pow(0.75, k);
      return e;
    }
    // Index into cand. A regime starts on the fixed rule's block (dflt) and explores on one step in 8 until every
    // candidate has 3 timings, then re-tests one other candidate every 16th step: agents joining and leaving keep
    // moving the fleet between regimes, and forced exploration in each one cost ~10% of a mini's fleet throughput.
    int choose(int k, int n_dec, int maxL, int dflt) {
      Cell& c = cells[k];
      c.steps++;
      if (mode == 3) return choose3(ckey(n_dec, k), maxL, dflt);
      if (mode == 2) {
        bool any = false;
        for (int i = 0; i < kC; i++) any |= c.nr[i] > 0;
        if (!any) for (int i = 0; i < kC; i++) if (cand[i] == dflt && cand[i] <= maxL) return i;
        return choose_probe(c, maxL, dflt);
      }
      int best = -1, least = -1;
      double bs = 0;
      for (int i = 0; i < kC; i++) {
        if (cand[i] > maxL) continue;
        if (least < 0 || c.n[i] < c.n[least]) least = i;
        if (c.n[i] == 0) continue;
        const double sc = n_dec * expect(cand[i]) / c.t[i];
        if (best < 0 || sc > bs) best = i, bs = sc;
      }
      if (least >= 0 && c.n[least] < 3) {
        if (c.steps % 8 == 0) return least;
        if (best < 0)  // nothing timed yet: the fixed rule's block
          for (int i = 0; i < kC; i++)
            if (cand[i] == dflt) return i;
        return best >= 0 ? best : least;
      }
      if (best >= 0 && c.steps % 16 == 0) {  // re-test another candidate
        const int alt = (best + 1 + (int)(c.steps / 16) % (kC - 1)) % kC;
        // far_every (no neural accelerators: 4): a candidate scoring under 75% of the best is re-tested only on every
        // 4th turn. M3 Ultra, 16 x 16k: blocks 4/5/8 time 277/375/510 ms per step, so re-testing 5 and 8 on one step
        // in 16 cost ~4% of throughput (auto 159.6 vs block 4 forced 170.4 tok/s).
        const bool far = c.n[alt] > 0 && n_dec * expect(cand[alt]) / c.t[alt] < 0.75 * bs;
        if (cand[alt] <= maxL && (!far || (c.steps / 16) % far_every == 0)) return alt;
      }
      return best < 0 ? 0 : best;
    }
    void accepted(int L, int c) {  // one greedy cycle of block L committed c tokens
      if (mode == 3) observe(L, c);
      for (int k = 1; k < L; k++) {
        trials[k] = trials[k] * 0.999 + 1;
        hits[k] = hits[k] * 0.999 + (c - 1 >= k);
      }
    }
    void timed(int k, int i, double ms, double tokens = 0, int cycles = 0) {
      if (mode == 3 && ck_last >= 0 && ms > 0) {  // SPEC_TUNE=3: step cost per exact-decoder cell
        Cost& q = costs[ck_last];
        q.t[i] = q.n[i] ? (1 - alpha) * q.t[i] + alpha * ms : ms;
        q.n[i]++;
        q.last[i] = q.steps;
      }
      Cell& c = cells[k];
      if (cycles > 0) {  // tokens per cycle at this block (EMA 0.2, as measured in q27-gap 91c96af)
        const double y = tokens / cycles;
        if (y > 0) c.a[i] = c.n[i] && c.a[i] > 0 ? 0.8 * c.a[i] + 0.2 * y : y;
      }
      if (tokens > 0 && ms > 0) {  // SPEC_TUNE=2: tokens per ms at this block (EWMA SPEC_TUNE_ALPHA)
        const double x = tokens / ms;
        c.r[i] = c.nr[i] ? (1 - alpha) * c.r[i] + alpha * x : x;
        c.nr[i]++;
        c.last[i] = c.steps;
      }
      c.t[i] = c.n[i] ? 0.8 * c.t[i] + 0.2 * ms : ms;
      c.n[i]++;
    }
  } tuner;
  bool spec_auto = knob::on(KN::SPEC_AUTO);
  // Token trees (TREE=<nodes>, up to kMaxBlock; src/core/tree.h): with at most tree_seqs greedy decoders, each verifies
  // a draft tree built on the host from the drafter's per-position candidates instead of a chain. Fleets keep chains.
  // Default 16 nodes (TREE=0: chains only). Single stream, Studio, fixed prompts: 213 -> 231 tok/s (2026-11-02).
  int tree_n = (int)knob::strict(KN::TREE);
  // Always used while tree_ok (trees as SPEC_AUTO candidates measured worse: 218 vs 231 tok/s single stream, the
  // exploration of chain blocks cost more than it found).
  int tree_seqs = (int)knob::strict(KN::TREE_SEQS);
  TreeParams tree_params = TreeParams::from_env(tree_n);
  bool tree_gpu = knob::on(KN::TREE_GPU);  // build the trees on the GPU (no host round trip)
  uint64_t tree_cycles = 0, tree_committed = 0, tree_hist[kMaxBlock + 1] = {};
  // SPEC_FILL=<rows>: the wide linears compute whole row tiles (Qwen35::fill_rows), so 5 decoders x 3 rows pay for 16
  // rows and use 15. On a decode-only chain step the spare rows go out as extra verify rows, one a sequence per round,
  // up to <rows> a sequence (at least the drafter's row instance for the step's block); 0 off. SPEC_FILL_PRIO=0 hands
  // them out in running order instead of best acceptance first. M3 Max (8-row tiles), 2026-11-15, server tok/s
  // without -> with: 3 streams 70.3 -> 79.0, 5: 82.2 -> 89.4, 7: 86.3 -> 96.8, 12: 102.8 -> 106.6, 14: 104.5 -> 107.7;
  // within 2% at 4, 6, 8, 10 and 16. 64% of the spare rows commit a token.
  // Off with neural accelerators until measured there: W4A8 runs 32-row tiles, so SPEC_FILL=5 gives 20 agents x 4 rows
  // (80 of 96) 16 fifth rows.
  int spec_fill = (int)knob::strict(KN::SPEC_FILL, !dc.tensor_units && dc.sg_tiles ? 8 : 0);
  bool spec_fill_prio = knob::strict(KN::SPEC_FILL_PRIO);
  uint64_t stat_fill_cycles = 0, stat_fill_rows = 0, stat_fill_committed = 0;

  // Write the chain ending at node `id` (which carries a snapshot) to the SSD tier, if it is not there already. Returns
  // whether the chain is on the tier afterwards (Codex review 2026-11-03, R05): whatever acknowledges persistence (a
  // context saved with "ssd", an offload) checks it, and a session learns its entry (Session::ssd) only once it exists.
  // INFERD_DEBUG=adm host-time accounting per step (q27-gap 25 Nov): admit, evict (spill included), spill_chain.
  double h_admit = 0, h_evict = 0, h_spill = 0;
  struct HostTimer {
    double& acc;
    std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
    explicit HostTimer(double& a) : acc(a) {}
    ~HostTimer() { acc += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(); }
  };
  bool spill_chain(int id, int prio = 0) {
    if (!spill) return false;
    HostTimer ht(h_spill);
    {
      const auto& t = cache.nodes.at(id);
      if (t.snapshot == -1) return false;  // no state to write (a session mark whose snapshot was dropped)
      if (t.pin_snap || t.sess) prio = std::max(prio, 1);  // named contexts and sessions outlive anonymous prefixes
    }
    std::vector<int> chain;
    for (int x = id; x >= 0; x = cache.nodes.at(x).parent) chain.push_back(x);
    std::reverse(chain.begin(), chain.end());
    std::vector<int> tokens, blocks;
    uint64_t h = SpillTier::kSeed;
    for (int x : chain) {
      auto& n = cache.nodes.at(x);
      tokens.insert(tokens.end(), n.tokens.begin(), n.tokens.end());
      blocks.push_back(n.block);
      h = SpillTier::extend(h, n.tokens.data());
    }
    size_t before = spill->n_spilled;
    const bool ok = spill->spill(h, tokens, blocks, std::max(-1, cache.nodes.at(id).snapshot), prio);
    for (int b : spill->take_pins()) block_ref[b]++, async_pinned++;  // SPILL_ASYNC: written in place by the writer; unpinned by async_unpin
    if (!ok)
      fprintf(stderr, "spill: FAILED to write a %zu-block chain (%.1f GiB used of %.1f)\n", blocks.size(),
              spill->used / 1073741824.0, spill->quota / 1073741824.0);
    if (spill->n_spilled != before)
      fprintf(stderr, "spill: wrote %zu blocks, %.2f s total so far, %.1f GiB on disk\n", blocks.size(), spill->spill_s,
              spill->used / 1073741824.0);
    if (ok && cache.nodes.at(id).sess)  // every session whose latest snapshot this is (R06: not only the last to mark it)
      for (auto& [name, se] : sessions)
        if (se.node == id) se.ssd = h;
    return ok;
  }

  // SNAP_TTL_H on the SSD tier (0.8.3): entries a named context or session still refers to count as pinned. Call under
  // the scheduler lock, between steps (server.mm's timer thread).
  size_t spill_expire(double t) {
    if (!spill) return 0;
    if (spill->async && async_pinned) async_unpin(true);  // drop() waits for the writer anyway; unpin what it finished
    return spill->expire(t, [&](uint64_t h) { return ssd_shared(h, -1, nullptr, nullptr); });
  }

  // Write every cached snapshot chain the SSD tier lacks (shutdown with SPILL_PERSIST). Returns how many it wrote.
  size_t spill_all() {
    if (!spill) return 0;
    size_t before = spill->n_spilled;
    std::vector<int> ids;
    for (auto& [id, n] : cache.nodes)
      if (n.snapshot != -1) ids.push_back(id);
    for (int id : ids) spill_chain(id);
    return spill->n_spilled - before;
  }

  // Bring back the deepest spilled prefix of s.tokens that is deeper than what the trie holds with a snapshot
  // (`ram_depth`), re-entering its blocks in the trie with a snapshot at its end. `path` = trie nodes matched so far.
  void restore_spilled(Seq& s, const std::vector<int>& path, int ram_depth) {
    int P = (int)s.tokens.size(), maxd = (s.req.prefill_only ? P : P - 1) / KV_BLOCK;
    uint64_t h = 0;
    const SpillTier::Entry* e = spill->lookup(s.tokens, ram_depth, maxd, &h);
    static const bool sdebug = knob::present(KN::SPILL_DEBUG);
    if (!e && sdebug && P - ram_depth * KV_BLOCK > 2048) {
      // A big miss: how deep do the trie's KV and the tier's entries go along this prompt (any depth)?
      int deepest = 0;
      uint64_t hh = SpillTier::kSeed;
      for (int dpt = 1; dpt <= maxd; dpt++) {
        hh = SpillTier::extend(hh, s.tokens.data() + (size_t)(dpt - 1) * KV_BLOCK);
        if (spill->entries.count(hh)) deepest = dpt;
      }
      fprintf(stderr, "spill-miss id%llu: %d tokens, trie KV %zu blocks, trie snapshot %d, tier deepest %d, %zu entries, %d snapshots\n",
              (unsigned long long)s.req.id, P, path.size(), ram_depth, deepest, spill->entries.size(), snapshot_count);
    }
    if (!e) return;
    const int D = e->depth;
    spill->pinned = h;  // allocation below may evict and spill other chains: keep this entry and its files
    int keep = std::min((int)path.size(), D);  // blocks already in memory (shared prefix)
    // Pin the deepest kept node so eviction cannot take it while we allocate.
    if (keep > 0) cache.nodes[path[keep - 1]].children++;
    std::vector<int> fresh;
    bool ok = true;
    for (int i = keep; i < D && ok; i++) {
      int b = alloc_block(i % 4 ? (fresh.empty() ? (keep > 0 ? cache.nodes[path[keep - 1]].block + 1 : -1) : fresh.back() + 1) : -1);
      if (b < 0) ok = false; else fresh.push_back(b);
    }
    int slot = -1;
    if (ok && !stateless && (free_slots.empty() && !evict(0, 1))) ok = false;
    if (ok && !stateless) { slot = free_slots.back(); free_slots.pop_back(); }
    if (keep > 0) cache.nodes[path[keep - 1]].children--;
    std::vector<int> blocks(keep, -1);
    blocks.insert(blocks.end(), fresh.begin(), fresh.end());
    const bool got_blocks = ok && (slot >= 0 || stateless);
    if (ok) {
      auto it = spill->entries.find(h);  // the lookup pointer may be stale after the evictions above
      ok = it != spill->entries.end() && spill->load(it->second, blocks, slot);
    }
    spill->pinned = 0;
    if (!ok) {
      fprintf(stderr, "spill: restore FAILED for id%llu (%s; %d of %d blocks fresh, %zu free blocks, %zu free slots)\n",
              (unsigned long long)s.req.id, got_blocks ? "read" : slot < 0 && fresh.size() == (size_t)(D - keep) ? "no slot" : "no blocks",
              D - keep, D, n_free, free_slots.size());
      for (int b : fresh) unref_block(b);
      if (slot >= 0) free_slots.push_back(slot);
      return;
    }
    int parent = keep > 0 ? path[keep - 1] : -1;
    for (int i = keep; i < D; i++) {
      int id = cache.insert(parent, s.tokens.data() + (size_t)i * KV_BLOCK, fresh[i - keep]);
      cache.nodes[id].last_used = ++clock;
      parent = id;
    }
    auto& node = cache.nodes[parent];
    if (stateless) {
      if (node.snapshot == -1) node.snapshot = kNoState;
    } else {
      if (node.snapshot >= 0) { free_slots.push_back(node.snapshot); snapshot_count--; }
      node.snapshot = slot;
      node.dsnap = 0;
      snapshot_count++;
    }
    fprintf(stderr, "spill: restored %d blocks (%d already in memory) for id%llu, %.2f s total so far\n", D, keep,
            (unsigned long long)s.req.id, spill->restore_s);
  }

  Scheduler(Model& m, ops::Backend& be, int max_running, int step_tokens, int snap_margin = 16,
            spec::Drafter* drafter = nullptr)
      : m(m), mi(m.info()), dc(m.caps()), mcap(m.capacity()), be(be), max_running(max_running), step_tokens(step_tokens),
        snap_margin(snap_margin), drafter(drafter), d(drafter ? drafter->as_block() : nullptr),
        mtp(drafter ? drafter->as_mtp() : nullptr) {
    if (mtp && !mtp->copy_ok && !knob::user_set(KN::COPY_DRAFT)) copy_on = 0;  // MtpDrafter::copy_ok (GLM-5.3)
    if (drafter) {  // a no-op when the server already sized the verify scratch (spec::make_drafter)
      m.enable_spec(drafter->capture_layers(), drafter->max_block());
      m.set_verify(true);
    }
    mspec = m.spec_caps();
    // FN_LOOKAHEAD=1 (fn-look) = X1_PICK=1 + X1_LOOK=1; the model decides whether it can (Qwen35: Flash-Next only)
    const bool fl = knob::i(KN::FN_LOOKAHEAD) != 0;
    picks = (knob::i(KN::X1_PICK) || fl) && m.enable_picks();  // after enable_spec: the ring holds one pick per output row
    look = picks && !drafter && (knob::i(KN::X1_LOOK) || fl) && m.enable_lookahead();
    if (picks && knob::is_server())  // Flash-Next only (Qwen35 enable_picks is false elsewhere)
      fprintf(stderr, "inferd: FN_LOOKAHEAD=%d (%s): pick ring %s, lookahead %s\n", (int)fl,
              knob::set(KN::FN_LOOKAHEAD) ? "set explicitly" : "default", picks ? "on" : "off",
              look ? "on (no drafter)" : drafter ? "off (drafter attached)" : "off");
    // Resume at any trie node only without slot state: no slot caches in the layout (GDN, PLE) and no drafter rings.
    stateless = m.layout().stateless() && (!drafter || drafter->stateless_resume()) && (knob::on(KN::PREFIX_ANY));
    if (d && mi.moe) {
      // Qwen3.6-35B-A3B + DFlash2 (2026-11-04): every verify row brings its own routed experts' weights (8 rows of
      // real text: ~33 unique of 64 picks per layer), so a row costs far more than on the dense 27B and the best block
      // is shorter (laptop, one stream at 4k: block 4 230-250 tok/s, 8 240-276, 16 well below; 16 agents: block 4 only
      // matches plain). Token trees (16 rows) lost to chains (120 vs 145 tok/s): off unless TREE is set. The tuner
      // chooses among 2, 3, 4, 5 and 8.
      // (Qwen4 targets have no token-tree verify at all: Qwen35 allocates no tree inputs when cfg.qwen4, so
      // spec_caps().trees is false and TREE does nothing there; with a wide DRAFT_BLOCK it only runs longer chains.)
      if (!knob::set(KN::TREE)) tree_n = 0;
      const int mc[BlockTuner::kC] = {2, 3, 4, 5, 8};
      std::copy(mc, mc + BlockTuner::kC, tuner.cand);
    }
    if (mi.family == "qwen4" && mi.moe) {
      q4_rows = 8;
      for (auto& p : spec_blocks)
        if (p.second > q4_rows) {
          fprintf(stderr, "inferd: SPEC_BLOCKS block %d clamped to %d for this Qwen4 target: wider verify blocks are not lossless yet\n", p.second, q4_rows);
          p.second = q4_rows;
        }
    }
    if (d && sg_policy()) {
      // No neural accelerators, SG_TILES (27B + DFlash2, M3 Max, 2026-11-15): the linears run 8-row tiles and a step of
      // 16 rows costs about twice one of 8, so a lone stream does best on 8 rows (spec_test tok/s: block 8 55.1, 8-node
      // tree 58.9; block 16 49.0, 16-node tree 47.4) and fleets on short blocks: 8-node trees unless TREE is set, and
      // the tuner chooses among 2, 3, 4, 5 and 8. Server tok/s, the old rule -> this one with SPEC_FILL: 1 stream 45.4
      // -> 55.6 (a block-8 chain: 55.2), 2: 60.2 -> 63.7, 3: 73.5 -> 79.0, 5: 77.6 -> 89.4, 7: 86.0 -> 96.8, 8: 95.7 ->
      // 100.2, 16: 102.5 -> 110.0; no count is slower. Without the fill rows 3 streams lose 4% (12 rows in a 16-row tile).
      if (!knob::set(KN::TREE)) tree_n = tree_params.budget = 8;
      const int mc[BlockTuner::kC] = {2, 3, 4, 5, 8};
      std::copy(mc, mc + BlockTuner::kC, tuner.cand);
    }
    knob::note(KN::TREE, tree_n, !knob::set(KN::TREE));  // the resolved value (drafter rules above)
    // SPEC_TUNE=0: the machine rule. q27-gap2 (26 Nov) chose probe mode 2 with SPEC_TUNE_CAP 0.9 on the 16-40-core M5 Pro
    // class and mode 1 elsewhere (the M6 lost 3% to probes). q27-gap3 (26 Nov): model mode 3 with SPEC_TUNE_WIDE beats
    // both where measured (27B exact + SNAP_CAPTURE + SPILL_ASYNC, interleaved fresh-server runs): M5 Pro 8 x 16k mode 2
    // 197.1 (n=6) -> mode 3 202.2 (n=4) -> + WIDE 207.0 (n=6); 16 x 16k 229.9 -> 232.1 (n=4; WIDE cannot reach 12 / 16 there);
    // M6 (10-12 cores) 4 x 16k mode 1 108.2 -> mode 3 110.5 (n=4), 8 x 8k 134.6 -> 136.7 (n=2). So: mode 3 + WIDE for a
    // dense DFlash2 target on a NAX GPU of at most 40 cores; unmeasured classes (Studio 80 cores, MoE, MTP, no NAX)
    // keep mode 1.
    if (tuner.mode == 0) {
      const bool mini = d && !mtp && !mi.moe && dc.tensor_units && dc.cores <= 40;
      tuner.mode = mini ? 3 : 1;
      if (mini && !knob::set(KN::SPEC_TUNE_WIDE)) tuner.wide3 = true;
      // SPEC_TUNE_WIDE_Q 0.9 (5h): M5 Pro 8 x 16k 204.3 -> 206.6 (n=4, a Mac mini M5 Pro), mode 3 207.5 -> 210.2 (n=3, a second one)
      if (mini && !knob::set(KN::SPEC_TUNE_WIDE_Q)) tuner.wide_q = 0.9;
      fprintf(stderr, "inferd: SPEC_TUNE=%d%s (auto: %s%s, %d GPU cores)\n", tuner.mode,
              mini && tuner.wide3 ? (tuner.wide_q > 0 ? " SPEC_TUNE_WIDE=1 SPEC_TUNE_WIDE_Q=0.9" : " SPEC_TUNE_WIDE=1") : "",
              d && !mtp && !mi.moe ? "dense DFlash2 target" : "not a dense DFlash2 target",
              dc.tensor_units ? ", NAX" : ", no NAX", dc.cores);
      knob::note(KN::SPEC_TUNE, tuner.mode, true);
      if (mini && !knob::set(KN::SPEC_TUNE_WIDE)) knob::note(KN::SPEC_TUNE_WIDE, 1, true);
      if (mini && !knob::set(KN::SPEC_TUNE_WIDE_Q)) knob::note(KN::SPEC_TUNE_WIDE_Q, tuner.wide_q, true);
    }
    // capflip (26 Nov): the resolved snapshot-capture setting at start-up. It moves multi-agent follow-up resume points
    // (their bits), so a log names what a run had: the knob, why it is or is not active, and DSNAP_SPILL beside it.
    // capflip option (b), user decision 28 Nov 01:50: under the `exact` preset only, a dense DFlash2 target (the 27B class,
    // where it was measured) takes SNAP_CAPTURE=1 DSNAP_SPILL=0 unless set. D10 on follow-up turns (captured state vs
    // recompute, 27b-r0 6,144 positions): exact PASS on M5 Pro / M6 / M4 Pro, KV8 PASS; fast (KV8 + ATTN_IQ) FAILS the
    // median leg on all positions (M5 Pro, M6), so `fast` (and legacy / ane) keep 0 / 1 (results/capflip-2026-11-26).
    {  // MID_SNAP auto (30 Nov): 2 everywhere except with an MTP drafter, where the mid-step
      // prompt-end point changes the first drafted blocks and so (Flash-Next verify rows are not row-invariant) the
      // drafted text: MTP keeps MID_SNAP=1 behaviour until it is gated under the bit-changing class (IDEAS).
      const int ms = knob::i(KN::MID_SNAP);
      if (ms < 0) mid_snap = mtp ? 1 : 2;
      knob::note(KN::MID_SNAP, mid_snap, ms < 0);
      fprintf(stderr, "inferd: MID_SNAP=%d (%s)\n", mid_snap,
              ms < 0 ? (mtp ? "auto: 1 with an MTP drafter" : "auto") : knob::set(KN::MID_SNAP) ? "set explicitly" : "default");
    }
    {  // ROW_CLASS: auto on where the model runs ROW_INV (with or without a drafter: plain must match drafted)
      const int rc = knob::i(KN::ROW_CLASS);
      row_class = rc < 0 ? mi.row_inv : rc > 0;
      knob::note(KN::ROW_CLASS, row_class, rc < 0);
      fprintf(stderr, "inferd: ROW_CLASS=%d (%s)%s\n", (int)row_class,
              rc < 0 ? "auto" : knob::set(KN::ROW_CLASS) ? "set explicitly" : "default",
              row_class ? ": decode-only and one-prompt steps in turn" : "");
    }
    // capfast (28 Nov): `fast` too. capflip's fast failure was the gate, not the capture: CHECK + SHIFT=-1 pass under
    // fast (KV8 + ATTN_IQ); the baseline re-read the whole reply, while fast without capture resumes from a decode
    // snapshot with the same decoded history; on matched schedules (capture vs no-capture, same decoded reply) the
    // difference is level, and D10 flips between equally valid fast schedules, no-capture ones included
    // (results/capfast-2026-11-28). legacy / ane keep 0 / 1.
    const bool cap_exact = (knob::g_preset == "exact" || knob::g_preset == "fast") && d && !mtp && !mi.moe;
    if (cap_exact && !knob::set(KN::SNAP_CAPTURE)) snap_capture = true;
    if (cap_exact && !knob::set(KN::DSNAP_SPILL)) dsnap_spill = false;
    {
      const bool cap_active = snap_capture && d && snap_gen > 0 && m.replay_snap_ok();
      fprintf(stderr, "inferd: SNAP_CAPTURE=%d (%s; %s) DSNAP_SPILL=%d (%s) SPILL_ASYNC=%d (%s)\n", (int)snap_capture,
              knob::set(KN::SNAP_CAPTURE) ? "set" : cap_exact ? "default: exact / fast preset, dense DFlash2 target" : "default",
              cap_active ? "active: replay snapshots at block boundaries"
              : !snap_capture ? "inactive"
              : !d ? "inactive: no block drafter"
              : snap_gen <= 0 ? "inactive: SNAP_GEN 0"
                              : "inactive: the model's replay has no snapshot variant",
              (int)dsnap_spill, knob::set(KN::DSNAP_SPILL) ? "set" : "default",
              (int)knob::i(KN::SPILL_ASYNC), knob::set(KN::SPILL_ASYNC) ? "set" : "default");
      knob::note(KN::SNAP_CAPTURE, cap_active ? 1 : 0, true);
      if (cap_exact && !knob::set(KN::DSNAP_SPILL)) knob::note(KN::DSNAP_SPILL, 0, true);
    }
    block_ref.assign(mcap.n_blocks, 0);
    is_free.assign(mcap.n_blocks, 0);
    grp_free.assign(mcap.n_blocks / 4 + 1, 0);
    for (int b = mcap.n_blocks - 1; b >= 0; b--) push_free(b);
    for (int s = mcap.n_slots - 1; s >= 0; s--) free_slots.push_back(s);
  }

  // Image rows: prompt token ids in [vocab, vocab + kImageKeys) are content keys (frontend/vision.py image_keys) whose
  // embeddings are the next rows of Request::embeds.
  static constexpr int64_t kImageKeys = 1 << 24;
  // The native request contract (Codex review 2026-11-03, R03), checked before anything is scheduled: the Unix socket
  // is reachable without the HTTP front end. Text token ids index the embedding table (embed4 casts the id to size_t),
  // so they must lie in [0, vocab); image key ids need exactly one embeds row each, and M-RoPE positions cover the
  // prompt exactly. Returns "" or the reason ("bad request: ..."; the front end answers those with HTTP 400).
  std::string invalid(const Request& r) const {
    if (r.prompt.empty()) return "bad request: empty prompt";
    const int V = mi.vocab, H = mi.hidden;
    size_t images = 0;
    for (int t : r.prompt) {
      if (t >= 0 && t < V) continue;
      if (t < V || (int64_t)t >= (int64_t)V + kImageKeys) return "bad request: token id " + std::to_string(t) + " out of range";
      images++;
    }
    if (images && r.prefill_only) return "error: contexts with images are not supported";
    if (r.embeds_skip < 0 || (size_t)r.embeds_skip > images) return "bad request: embeds_skip out of range";
    if (r.embeds.size() != (images - (size_t)r.embeds_skip) * (size_t)H)
      return "bad request: embeds hold " + std::to_string(r.embeds.size() / H) + (r.embeds.size() % H ? "+" : "") +
             " rows of hidden size for " + std::to_string(images - (size_t)r.embeds_skip) + " image tokens";
    if (!r.mrope.empty() && r.mrope.size() != 3 * r.prompt.size()) return "bad request: mrope needs 3 positions per prompt token";
    if (r.max_tokens < 0 || r.max_context < 0 || r.top_k < 0) return "bad request: negative max_tokens / max_context / top_k";
    if (!std::isfinite(r.temperature) || r.temperature < 0 || !std::isfinite(r.top_p) || r.top_p < 0 || r.top_p > 1)
      return "bad request: temperature must be >= 0 and top_p in [0, 1]";
    if (std::string why = lproc::check(r.proc, V); !why.empty()) return "bad request: " + why;
    if (r.ctx_ssd && !spill) return "error: persist ssd needs the SSD tier (SPILL_DIR)";  // R05: never acknowledged
    if (r.mongrel_kv) {
      if (r.prefill_only || r.ctx_pin || r.ctx_ssd || !r.ctx_name.empty() || !r.session.empty())
        return "bad request: MongrelKV requests cannot be saved as Agent-Contexts, attached to sessions, or spilled to SSD";
      if (images > 0) return "bad request: multimodal images cannot be combined with MongrelKV";
      if (r.mongrel_kv_prefix_tokens < 0) return "bad request: negative mongrel_kv_prefix_tokens";
      if (r.mongrel_kv_pages.empty()) return "bad request: MongrelKV request requires at least one page spec";
      if (r.mongrel_kv_salt.size() != 74 || r.mongrel_kv_salt.rfind("mongrelkv:", 0) != 0)
        return "bad request: MongrelKV request requires valid mongrelkv:<64-hex> isolation salt";
      for (size_t i = 10; i < 74; ++i) {
        const unsigned char c = static_cast<unsigned char>(r.mongrel_kv_salt[i]);
        const bool is_hex = (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
        if (!is_hex) return "bad request: MongrelKV request requires valid mongrelkv:<64-hex> isolation salt";
      }
    }
    return "";
  }

  void submit(Request r) {
    if (std::string why = invalid(r); !why.empty()) {
      emit(Event{r.id, {}, true, why.rfind("error: ", 0) == 0 ? why : "error: " + why, (int)r.prompt.size(), 0, 0});
      return;
    }
    Seq s;
    s.req = std::move(r);
    s.tokens = s.req.prompt;
    s.stable_end = (int)s.tokens.size();
    if (!s.req.embeds.empty() || s.req.embeds_skip > 0) {  // one row per image key id, in order (invalid() checked the counts)
      int k = 0;
      const int skip = s.req.embeds_skip;
      for (int t : s.tokens) s.ext_idx.push_back(t >= mi.vocab ? (k++ < skip ? -2 : k - 1 - skip) : -1);  // -2: omitted
    }
    // seed 0 is a seed (Codex F05); unseeded: lproc::fresh_seed() (0.8.2; was the request id x 0x9E3779B97F4A7C15)
    const uint64_t seed = s.req.has_seed ? s.req.seed : lproc::fresh_seed();
    s.rng.seed(seed);
    lproc::log_seed("inferd", (unsigned long long)s.req.id, seed, s.req.has_seed);
    if (s.req.prefill_only) {  // a saved context: whole KV blocks only (the tail is recomputed by each launch)
      s.tokens.resize(s.tokens.size() / KV_BLOCK * KV_BLOCK);
      s.req.prompt = s.tokens;
      s.req.max_tokens = 0;
      s.req.max_context = 0;
      if (s.tokens.empty() || !s.req.embeds.empty()) {
        emit(Event{s.req.id, {}, true, s.tokens.empty() ? "error: a context needs at least one KV block (32 tokens)"
                                                        : "error: contexts with images are not supported", 0, 0, 0});
        return;
      }
    }
    if (s.req.mongrel_kv) {
      s.req.no_cache = true;
      s.req.gen_snap = false;
      s.req.snap_hints.clear();
    }
    if (s.req.prefill_only || s.req.no_cache) s.req.gen_snap = false;
    if (s.req.max_context > 0) {
      const int pfx = s.req.mongrel_kv ? s.req.mongrel_kv_prefix_tokens : 0;
      const int room = s.req.max_context - ((int)s.tokens.size() + pfx);
      if (room <= 0) {
        emit(Event{s.req.id, {}, true, "error: prompt exceeds max_context", (int)s.tokens.size() + pfx, 0, 0});
        return;
      }
      s.req.max_tokens = std::min(s.req.max_tokens, room);
    }
    // Sampled requests are speculated too (speculative sampling on the GPU, spec_accept_s) unless SPEC_SAMPLE=0, but only
    // where that sampler draws the requested distribution exactly (src/core/sampling.h spec_exact: top_k 1..K, or top_k
    // off with top_p < 1, rows outside the K candidates sampled here; Codex review 2026-11-04, R03). Other sampled
    // requests decode one token per step on the host sampler, unless they opted into truncation (spec_truncate).
    static const bool spec_sample = knob::on(KN::SPEC_SAMPLE);
    if (drafter && s.req.temperature > 0 &&
        !sampling::spec_exact(s.req.temperature, s.req.top_k, s.req.top_p, mspec.vtop_k) && !s.req.spec_truncate)
      stat_spec_refused++;
    s.spec_ok = drafter && !s.req.mongrel_kv &&
                (s.req.temperature <= 0 ||
                 (spec_sample && (sampling::spec_exact(s.req.temperature, s.req.top_k, s.req.top_p, mspec.vtop_k) ||
                                  s.req.spec_truncate))) &&
                !(s.req.grammar && s.req.grammar->active && s.req.temperature > 0) &&  // see Request::grammar
                !s.req.processed();  // per-token logits processing: host sampler, one token per step
    s.pst.init(s.req.proc, s.req.prompt, mi.vocab);
    s.spec_at_submit = s.spec_ok;
    if (debug) fprintf(stderr, "[%.3f s] ", std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count());
    if (debug)
      fprintf(stderr, "submit id%llu: %zu prompt tokens, temperature %.2f, spec %d\n", (unsigned long long)s.req.id,
              s.tokens.size(), s.req.temperature, (int)s.spec_ok);
    waiting.push_back(std::move(s));
  }
  bool idle() const { return waiting.empty() && running.empty(); }

  void lazy_unpin(Seq& s) {
    if (s.lazy_pin >= 0 && cache.nodes.count(s.lazy_pin)) pin_chain(s.lazy_pin, -1);
    s.lazy_pin = -1;
  }
  void cancel(uint64_t id) {
    drain();  // a running sequence's slot and blocks may be in use by the step in flight
    for (auto it = waiting.begin(); it != waiting.end(); ++it)
      if (it->req.id == id) {
        lazy_unpin(*it);  // a preempted lazy sequence waiting to resume
        emit(Event{id, {}, true, "cancelled", (int)it->req.prompt.size(), 0, 0});
        waiting.erase(it);
        return;
      }
    for (size_t i = 0; i < running.size(); i++)
      if (running[i].req.id == id) { finish(i, "cancelled"); return; }
  }

  void unref_block(int b) {
    if (--block_ref[b] == 0) push_free(b);
  }
  // Remove node `id` and everything below it from the trie (their blocks back to the pool, snapshot slots freed).
  void drop_subtree(int id) {
    if (!cache.nodes.count(id)) return;
    std::vector<int> kids;
    for (auto& [k, n] : cache.nodes)
      if (n.parent == id) kids.push_back(k);
    for (int k : kids) drop_subtree(k);
    PrefixCache::Node& n = cache.nodes[id];
    if (n.snapshot >= 0) { free_slots.push_back(n.snapshot); snapshot_count--; }
    unref_block(n.block);
    cache.erase(id);
  }

  bool redundant_evict = knob::on(KN::SNAP_REDUNDANT);  // see redundant_victim
  bool dsnap_spill = knob::i(KN::DSNAP_SPILL) > 0;      // q27-gap: redundant decode snapshots to the SSD tier (1: as before)
  // LRU order with agent sessions' latest snapshots after everything else (pinned contexts are never candidates).
  static uint64_t evict_key(const PrefixCache::Node& n) { return n.last_used + (n.sess ? 1ull << 62 : 0); }
  // SNAP_KEEP_LIVE (fn-decode c43, default on; 0 = the old rule): a missing slot is taken, in order, from (1) a redundant
  // snapshot, counting the one the caller is about to take at `keep` (its own shallower snapshot is then swapped out),
  // (2) a consumed snapshot: one a running sequence restored from or prefilled past (its turn will snapshot deeper or
  // donate its slot at the end), and only then (3) the least recently used chain's last snapshot, which an opportunistic
  // request (a decode snapshot) never takes. Before, a sequence's snapshot_at marked its whole chain pending, so it could
  // not drop its own redundant snapshot, and the fallback took an idle agent's only snapshot: on the Studio (64 x 16k,
  // fnmiss g2 / fx1) 58 round-1 follow-ups admitted in one step took their prompt-end snapshots that way and 5 / 9 late
  // arrivals re-prefilled 16.5k tokens each beside 63 decoders. Host-only: which state a restore reads never changes, only
  // which snapshots stay cached.
  bool keep_live = knob::on(KN::SNAP_KEEP_LIVE);
  // Drop node r's snapshot (the node and its KV stay).
  void drop_snapshot(int r, bool spill = true) {
    if (spill) spill_chain(r);
    auto& n = cache.nodes[r];
    free_slots.push_back(n.snapshot);
    n.snapshot = -1;
    n.pe = 0;
    n.gap_end = -1;
    n.dsnap = 0;
    snapshot_count--;
    adm_drop_slot++;
    if (n.sess) {  // now on SSD only (Session::ssd), for every session that marked it (R06)
      n.sess = 0;
      for (auto& [name, se] : sessions)
        if (se.node == r) se.node = -1;
    }
  }
  // SNAP_HOLD_WAIT (q27fleet 29 Nov, default on; host-only): the resume points of waiting requests (each one's deepest
  // snapshot on the trie, computed at the start of admit()) are spared by every rule in evict() until nothing else is
  // left. Before, admitting a fleet that restarts from its primed contexts (agents_m6: 64 at once, max_running 64) took
  // slots by dropping the primes of the agents admitted later in the same call: a prime with one earlier turn below it is
  // "redundant" (rule 1), so 16-32 of the 64 agents re-prefilled their whole 8k context (Studio 27B fleet, 64 in flight:
  // cache hit 0.88 -> 0.84, 57 vs 97 turns/min; M5 Pro 24 in flight 0.89 -> 0.75). Which state a restore reads never changes.
  int hold_wait = knob::i(KN::SNAP_HOLD_WAIT);
  std::unordered_map<int, int> wait_hold;  // node id -> waiting requests resuming there
  bool hold_open = false;             // evict()'s last resort: the hold no longer applies
  bool held_wait(int id) const { return !hold_open && wait_hold.count(id); }
  uint64_t stat_hold_broken = 0;  // evict() calls that had to take a held snapshot (or its blocks)
  void compute_wait_hold() {
    wait_hold.clear();
    if (hold_wait <= 0 || stateless) return;
    for (auto& w : waiting) {
      if (w.req.mongrel_kv) { w.hold_node = -1; continue; }
      const int P = (int)w.tokens.size();
      int parent = -1, best = -1;
      for (int depth = 0; (depth + 1) * KV_BLOCK < P + (int)w.req.prefill_only; depth++) {
        int id = cache.find(parent, w.tokens.data() + depth * KV_BLOCK);
        if (id < 0) break;
        if (cache.nodes[id].snapshot >= 0) best = id;
        parent = id;
      }
      w.hold_node = best;
      if (best >= 0) wait_hold[best]++;
    }
  }
  void release_wait_hold(Seq& w) {  // w leaves the queue (admitted or dropped): its resume point is no longer held for it
    auto it = w.hold_node >= 0 ? wait_hold.find(w.hold_node) : wait_hold.end();
    if (it != wait_hold.end() && --it->second <= 0) wait_hold.erase(it);
    w.hold_node = -1;
  }
  // (2) above: a snapshot on a running sequence's path (its block is held by a sequence besides the trie), not a branch
  // point (other chains may resume there), least recently used first.
  // SNAP_OWN_CONSUMED (q4-single 6 Dec, default 3): first the requesting chain's own consumed snapshot (an ancestor of
  // `keep`, the node about to be snapshotted), the swap the rule is for. Taken from any running chain, a decode snapshot
  // for agent B dropped agent A's only resume point, and A re-prefilled its whole context next turn whenever the pool
  // was tight (16 x 4k quick64 after 1/2/4/8-agent runs on the same server, M5 Pro: 2-8 of 16 contexts a round, 225-256
  // tok/s against 439 fresh).
  // Modes: 0 the old rule (any running chain's); 1 own-only (the first fix); 2 own-only for optional decode snapshots, any running chain's
  // for required ones (tried, worse: 16-24 of 48 fleet_seq follow-ups missed); 3 as 2, but another chain's snapshot only
  // while that chain keeps another snapshot on its path, so no running agent loses its sole resume point. Mode 1 sent the
  // required snapshots that the old rule fed from other chains to the LRU leaf loop instead (SNAP_TAIL fleet 160 x 160,
  // 1 slot an agent: 397 leaf drops at admission against 0, misses 10 against 5); mode 3 there: 163 leaf drops, 6 misses,
  // and 0 of 48 fleet_seq follow-ups missed, as mode 1.
  int own_consumed = knob::i(KN::SNAP_OWN_CONSUMED);
  uint64_t stat_ev_cons_other = 0;  // consumed-rule drops of another running chain's snapshot (modes 0, 2, 3)
  // Another snapshot besides x's on the path of a running sequence whose path runs through x: above x while no other
  // running sequence shares the block (same reference count as x's block; a shared prefix's snapshot, a system prompt's
  // end, is no resume point for a long context), or below x on that sequence's tokens.
  bool chain_keeps_other(int x) {
    const auto& nx = cache.nodes.at(x);
    for (int a = nx.parent; a >= 0;) {
      const auto& n = cache.nodes.at(a);
      if (block_ref[n.block] != block_ref[nx.block]) break;
      if (n.snapshot >= 0) return true;
      a = n.parent;
    }
    const int d0 = nx.depth;  // blocks from the root, x included: x holds tokens [(d0 - 1) * KV_BLOCK, d0 * KV_BLOCK)
    for (const Seq& s : running) {
      if ((int)s.blocks.size() < d0 || s.blocks[d0 - 1] != nx.block) continue;
      for (int id = x, d = d0; (d + 1) * KV_BLOCK <= (int)s.tokens.size(); d++) {
        id = cache.find(id, s.tokens.data() + d * KV_BLOCK);
        if (id < 0) break;
        if (cache.nodes.at(id).snapshot >= 0) return true;
      }
    }
    return false;
  }
  int consumed_victim(int keep, bool opportunistic = false) {
    int victim = -1;
    uint64_t best = UINT64_MAX;
    std::unordered_set<int> held;
    tail_held(held);
    auto ok = [&](int id, const PrefixCache::Node& n) {
      return n.snapshot >= 0 && !n.pin_snap && n.children <= 1 && block_ref[n.block] > 1 && id != keep &&
             !pending_nodes.count(id) && !held.count(id) && !held_wait(id);
    };
    if (own_consumed >= 1) {  // the requesting chain's own shallower snapshot first (ancestors of `keep`)
      if (keep >= 0 && cache.nodes.count(keep))
        for (int x = cache.nodes.at(keep).parent; x >= 0;) {
          auto& n = cache.nodes.at(x);
          if (ok(x, n) && evict_key(n) < best) best = evict_key(n), victim = x;
          x = n.parent;
        }
      if (victim >= 0 || own_consumed == 1 || opportunistic) return victim;
    }
    std::unordered_set<int> own;
    if (own_consumed >= 2 && keep >= 0 && cache.nodes.count(keep))
      for (int x = cache.nodes.at(keep).parent; x >= 0; x = cache.nodes.at(x).parent) own.insert(x);
    for (auto& [id, n] : cache.nodes)
      if (ok(id, n) && evict_key(n) < best && !own.count(id) && (own_consumed != 3 || chain_keeps_other(id)))
        best = evict_key(n), victim = id;
    if (victim >= 0) stat_ev_cons_other++;
    return victim;
  }
  uint64_t stat_snap_refused = 0;  // opportunistic snapshots not taken (SNAP_KEEP_LIVE: only chains' last snapshots left)
  uint64_t stat_ms_dropped = 0;  // planned mid-step snapshots the model refused at the final step size (never expected)
  // Evict least-recently-used trie leaves until `blocks` blocks and `slots` slots are free.
  // `keep`: a node whose snapshot the caller is about to use (never the victim, nor its snapshot dropped).
  // opportunistic: the slot is for a decode snapshot; with SNAP_KEEP_LIVE it never takes a chain's last snapshot.
  bool evict(size_t blocks, size_t slots, int keep = -1, bool opportunistic = false) {
    HostTimer ht(h_evict);
    hold_open = false;
    bool held = false;  // SPILL_ASYNC: this call released a block that stays allocated (pinned for the writer)
    while (n_free < blocks || free_slots.size() < slots) {
      // SPILL_ASYNC: blocks this call released to the tier are only pinned, so n_free does not move and the loop went on
      // to evict (and write out) every other chain in the cache (m6 lane 28 Nov). Wait for the writer once instead.
      if (held && n_free < blocks && spill && spill->async && async_pinned) {
        async_unpin(true);
        held = false;
        continue;
      }
      int victim = -1;
      uint64_t best = UINT64_MAX;
      bool need_slot = free_slots.size() < slots;
      if (need_slot && redundant_evict) {
        if (int r = redundant_victim(keep); r >= 0) {
          // DSNAP_SPILL=0: a decode snapshot under a deeper one on its unbranched chain is not worth the SSD tier (with
          // SNAP_GEN_FORCE=1 SNAP_GEN=32 one 8 x 16k run spilled 393 such chains, 73 GiB, 12.3 s of host time)
          drop_snapshot(r, dsnap_spill || !cache.nodes[r].dsnap);
          stat_ev_red++;
          continue;
        }
      }
      if (need_slot && keep_live) {
        if (int r = consumed_victim(keep, opportunistic); r >= 0) {
          drop_snapshot(r);
          stat_ev_cons++;
          continue;
        }
        if (opportunistic) { stat_snap_refused++; return false; }
      }
      for (auto& [id, n] : cache.nodes) {
        if (n.children || n.pin || id == keep || pending_nodes.count(id) || held_wait(id)) continue;
        if (need_slot && n.snapshot < 0 && n_free >= blocks) continue;
        if (evict_key(n) < best) { best = evict_key(n); victim = id; }
      }
      // SNAP_SLOT_LRU (q4-single 6 Dec): when only a slot is missing, an older snapshot on an inner node goes before a
      // newer leaf's. The leaf rule alone took live agents' turn-end snapshots (leaves) while finished chains kept theirs
      // on inner nodes (reply blocks with no snapshot below them): 16 x 4k quick64 after an 8-agent run on the same
      // server re-prefilled 2-6 of 16 contexts a round (M5 Pro, 304 vs 439 tok/s fresh; 254 after 1/2/4/8 agents).
      if (need_slot && slot_lru && n_free >= blocks) {
        int v2 = -1;
        uint64_t b2 = UINT64_MAX;
        for (auto& [id, n] : cache.nodes)
          if (n.snapshot >= 0 && n.children && !n.pin_snap && !(keep_pe && n.pe) && id != keep && !pending_nodes.count(id) &&
              !held_wait(id) && evict_key(n) < b2) { b2 = evict_key(n); v2 = id; }
        if (v2 >= 0 && (victim < 0 || b2 < best)) {
          drop_snapshot(v2);
          stat_slot_lru++;
          continue;
        }
      }
      if (victim < 0) {
        // No leaf to free; drop the oldest snapshot anywhere when a slot is what's missing.
        if (!need_slot && !hold_open && !wait_hold.empty()) {  // SNAP_HOLD_WAIT: blocks wanted; the held leaves go last
          hold_open = true;
          stat_hold_broken++;
          continue;
        }
        if (!need_slot) return false;
        for (int pass = keep_pe ? 0 : 1; pass < 2 && victim < 0; pass++)  // SNAP_KEEP_PE: prompt-end snapshots last
          for (auto& [id, n] : cache.nodes)
            if (n.snapshot >= 0 && !n.pin_snap && (pass || !n.pe) && id != keep && !pending_nodes.count(id) && !held_wait(id) && evict_key(n) < best) { best = evict_key(n); victim = id; }
        if (victim < 0 && !hold_open && !wait_hold.empty() && !opportunistic) {  // SNAP_HOLD_WAIT: last resort, as before
          hold_open = true;
          stat_hold_broken++;
          continue;
        }
        if (victim < 0) return false;
        // Inner nodes too: an agent's turn start becomes one as soon as its next turn extends it, and a later prompt
        // that resumes there (a retry, a fork, a fleet restarting from its primed contexts) would re-prefill it all.
        // Content-addressed, so this writes the state plus whatever blocks the tier lacks. (Leaves only until
        // 2026-10-30: M5 Pro 16k 16:16 after other cells re-prefilled 192k tokens, 539 s vs 211 from fresh.)
        spill_chain(victim);
        stat_ev_fb++;
        free_slots.push_back(cache.nodes[victim].snapshot);
        cache.nodes[victim].snapshot = -1;
        cache.nodes[victim].dsnap = 0;
        snapshot_count--;
        adm_drop_slot++;
        cache.nodes[victim].pe = 0;
        cache.nodes[victim].gap_end = -1;
        if (cache.nodes[victim].sess) {  // now on SSD only (Session::ssd), for every session that marked it (R06)
          cache.nodes[victim].sess = 0;
          for (auto& [name, se] : sessions)
            if (se.node == victim) se.node = -1;
        }
        continue;
      }
      PrefixCache::Node& n = cache.nodes[victim];
      if (n.snapshot != -1) spill_chain(victim);
      if (n.snapshot >= 0) { free_slots.push_back(n.snapshot); snapshot_count--; adm_drop_leaf++; }
      const int vb = n.block;
      unref_block(vb);
      held |= block_ref[vb] > 0;
      cache.erase(victim);
    }
    return true;
  }

  // A free block, preferring `prefer` when it is free.
  // With the pool full, evict a batch of blocks at once (EVICT_BATCH, 64), not one per allocation. One at a time,
  // each eviction freed the next block down the oldest chain, so a new sequence got its pages in descending order
  // (X, X-1, X-2, ...) and attn_mpp never found a contiguous 4-page group: 12-22% slower verify steps at 64k
  // (decode_test BENCH_SHUFFLE) and 64k x 4/8 decode 305/352 -> 263/287 tok/s after a 128k run filled the pool.
  // A batch frees a run whose lowest block is popped first, so the hints walk it upwards.
  int evict_batch = (int)knob::strict(KN::EVICT_BATCH);
  int alloc_block(int prefer = -1) {
    if (n_free == 0 && ek) ek_grow(1, "alloc");  // elastic: an extent from the shared budget before evicting our own
    if (n_free == 0) {
      evict(std::min<size_t>(evict_batch, mcap.n_blocks), 0);  // as many as it can
      // SPILL_ASYNC: what evict() just sent to the SSD tier stays pinned (take_pins) until the writer is done with it, and
      // step() unpins only at its start. On a pool that holds about one context (M6 27B, --agents 16: 890 blocks) the
      // chain evicted for the next prompt was still pinned, nothing was free, and every other admission failed with
      // "KV pool exhausted" (m6 lane 28 Nov, quick64 16 x 16k: 8 of 16 primes). Wait for the writer, unpin, then decide.
      if (n_free == 0 && spill && spill->async && async_pinned) async_unpin(true);
      if (n_free == 0) return -1;
    }
    int b = prefer >= 0 && prefer < mcap.n_blocks && is_free[prefer] ? prefer : -1;
    if (ek) {  // elastic: the lowest free group, else the lowest free block (the sets hold no stale entries)
      if (b < 0 && prefer < 0 && !ek_groups.empty()) b = *ek_groups.begin() * 4;
      if (b < 0) b = *ek_blocks.begin();
      if (grp_free[b / 4] == 4) ek_groups.erase(b / 4);
      ek_blocks.erase(b);
      is_free[b] = 0;
      n_free--;
      grp_free[b / 4]--;
      block_ref[b] = 1;
      ek->touch[b / ek->E] = ek_now;
      return b;
    }
    while (b < 0 && prefer < 0 && !free_groups.empty()) {  // a group start: take a whole free group
      int gi = free_groups.back();
      free_groups.pop_back();
      if (grp_free[gi] == 4) b = gi * 4;
    }
    while (b < 0) {
      int c = free_blocks.back();
      free_blocks.pop_back();
      if (is_free[c]) b = c;
    }
    is_free[b] = 0;
    n_free--;
    grp_free[b / 4]--;
    block_ref[b] = 1;
    return b;
  }
  // ---- Elastic KV (ELASTIC_KV; issue #24, src/core/kv_ledger.h) ----
  // The pool's block space is fixed (Capacity::n_blocks, the virtual maximum); the backend maps physical pages behind it
  // one extent (ek->E blocks) at a time. Only committed extents' blocks are ever free. Everything below runs only when
  // the server attached an ElasticKV (ek != nullptr): with the knob off none of it is reached.
  double ek_now = 0;            // wall time at the current step's start (touch stamps without a syscall per block)
  double ek_last_tick = 0;
  double ek_tick_s = knob::strictf(KN::ELASTIC_TICK_MS) / 1e3;
  double ek_grow_backoff = knob::strictf(KN::ELASTIC_GROW_MS) / 1e3;
  int ek_shrink_max = (int)knob::strict(KN::ELASTIC_SHRINK_PER_STEP);
  double ek_want_t = 0;         // when the current want was posted (wait accounting)
  // Attach before any block is used: rebuild the free sets from the committed extents.
  void ek_attach(kvl::ElasticKV* e) {
    if (mcap.n_blocks % e->E) { fprintf(stderr, "elastic KV: %d blocks is not a multiple of the extent (%d)\n", mcap.n_blocks, e->E); abort(); }
    ek = e;
    ek_now = kvl::now_s();
    free_blocks.clear(); free_groups.clear(); ek_blocks.clear(); ek_groups.clear();
    n_free = 0;
    std::fill(is_free.begin(), is_free.end(), 0);
    std::fill(grp_free.begin(), grp_free.end(), 0);
    for (int b = mcap.n_blocks - 1; b >= 0; b--)
      if (ek->on[b / ek->E] && block_ref[b] == 0) push_free(b);
  }
  // Up to k more extents from the shared budget (no reclaim: what nobody holds). Returns the extents added.
  int ek_grow(int k, const char* why) {
    if (!ek || k <= 0) return 0;
    const double t = kvl::now_s();
    if (t - ek->grant_cache_t < ek_grow_backoff) return 0;  // the ledger said no a moment ago
    const auto t0 = std::chrono::steady_clock::now();
    const int g = ek->grantable(k);
    if (g < k) { ek->grant_cache_t = t; ek->denied++; }
    if (g <= 0) return 0;
    std::vector<int> got;
    const int n = ek->commit_lowest(g, &got);
    for (int e : got)
      for (int b = (e + 1) * ek->E - 1; b >= e * ek->E; b--) push_free(b);
    ek->grows++;
    ek->ext_grown += n;
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    ek->grow_ms += ms;
    char b[160];
    snprintf(b, sizeof b, "grow %d ext (%s; asked %d, granted %d), %.1f ms, now %.2f GiB", n, why, k, g, ms, ek->committed_gib());
    ek->event(b);
    if (n < g) ek->sync();  // a failed map: the ledger recorded g
    return n;
  }
  bool ek_empty(int e) const {
    for (int b = e * ek->E; b < (e + 1) * ek->E; b++) if (!is_free[b]) return false;
    return true;
  }
  // Take an entirely free extent out of the free sets and unmap it.
  bool ek_release(int e) {
    const int E = ek->E;
    for (int b = e * E; b < (e + 1) * E; b++) { is_free[b] = 0; ek_blocks.erase(b); }
    for (int gi = e * E / 4; gi < (e + 1) * E / 4; gi++) { ek_groups.erase(gi); grp_free[gi] = 0; }
    n_free -= E;
    if (!ek->release(e)) {
      for (int b = (e + 1) * E - 1; b >= e * E; b--) push_free(b);
      return false;
    }
    return true;
  }
  // Remove trie node `id` (a leaf by now), as evict() removes a leaf: its chain to the SSD tier first when it carries
  // state, its snapshot slot and its block back.
  void ek_evict_node(int id) {
    PrefixCache::Node& n = cache.nodes[id];
    if (n.snapshot != -1 && spill_chain(id)) ek->chains_spilled++;
    if (n.snapshot >= 0) { free_slots.push_back(n.snapshot); snapshot_count--; adm_drop_leaf++; }
    if (n.sess)
      for (auto& [name, se] : sessions)
        if (se.node == id) se.node = -1;
    unref_block(n.block);
    cache.erase(id);
    ek->blocks_evicted++;
  }
  // Give back up to k extents, never below the minimum nor extent 0: entirely free ones first (highest first), then,
  // with `cold`, extents untouched for cold_s whose every used block is a cache-only, unpinned trie block (the nodes
  // there and everything below them are evicted, to the SSD tier when it is on). Blocks of running sequences, pinned
  // contexts and waiting requests' resume points are never taken. Runs with nothing in flight.
  int ek_shrink(int k, bool cold, const char* why) {
    if (!ek || k <= 0 || ek->n_on <= ek->min_ext) return 0;
    const auto t0 = std::chrono::steady_clock::now();
    drain();
    if (spill && spill->async && async_pinned) async_unpin(true);
    const int E = ek->E;
    int released = 0, released_cold = 0;
    const uint64_t ev0 = ek->blocks_evicted;
    for (int e = ek->n_ext - 1; e >= 1 && released < k && ek->n_on > ek->min_ext; e--)
      if (ek->on[e] && ek_empty(e) && ek_release(e)) released++;
    if (released < k && cold) {
      for (int e = ek->n_ext - 1; e >= 1 && released < k && ek->n_on > ek->min_ext; e--) {
        if (!ek->on[e] || ek_now - ek->touch[e] < ek->cold_s) continue;
        std::unordered_map<int, int> owner;
        std::unordered_map<int, std::vector<int>> kids;
        for (auto& [id, n] : cache.nodes) {
          if (n.block / E == e) owner[n.block] = id;
          kids[n.parent].push_back(id);
        }
        auto eligible = [&](int id) {
          const auto& n = cache.nodes.at(id);
          return block_ref[n.block] == 1 && !n.pin && !n.pin_snap && !pending_nodes.count(id) && !held_wait(id);
        };
        std::vector<int> C;
        std::unordered_set<int> inC;
        bool ok = true;
        for (int b = e * E; b < (e + 1) * E && ok; b++) {
          if (is_free[b]) continue;
          auto it = owner.find(b);
          if (it == owner.end()) { ok = false; break; }  // a running sequence's own block, or pinned for the SSD writer
          std::vector<int> st{it->second};
          while (!st.empty() && ok) {
            const int x = st.back();
            st.pop_back();
            if (inC.count(x)) continue;
            if (!eligible(x)) { ok = false; break; }
            inC.insert(x);
            C.push_back(x);
            auto kt = kids.find(x);
            if (kt != kids.end()) st.insert(st.end(), kt->second.begin(), kt->second.end());
          }
        }
        if (!ok) continue;
        std::sort(C.begin(), C.end(), [&](int a, int b) { return cache.nodes.at(a).depth > cache.nodes.at(b).depth; });
        for (int id : C) ek_evict_node(id);
        if (spill && spill->async && async_pinned) async_unpin(true);
        if (ek_empty(e) && ek_release(e)) released++, released_cold++;
      }
    }
    if (released) {
      ek->shrinks++;
      ek->ext_released += released;
      ek->ext_released_cold += released_cold;
      const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      ek->shrink_ms += ms;
      char b[200];
      snprintf(b, sizeof b, "reclaim %d ext for %s: %d empty, %d cold (%llu blocks evicted), %.1f ms, now %.2f GiB", released,
               why, released - released_cold, released_cold, (unsigned long long)(ek->blocks_evicted - ev0), ms, ek->committed_gib());
      ek->event(b);
    }
    return released;
  }
  // Admission: grow ahead of a turn whose blocks (beside what the running sequences will still take) exceed the free
  // blocks, before any of our own cache is evicted; what the budget cannot give is posted as a want.
  void ek_admit(const Seq& s, int depth) {
    long need = std::max(0, s.target_blocks(admit_reserve) - depth);
    for (auto& r : running) need += r.target_blocks(admit_reserve) - (long)r.blocks.size();
    if (need <= (long)n_free) return;
    const int k = (int)((need - (long)n_free + ek->E - 1) / ek->E);
    const int got = ek_grow(k, "admit");
    const int short_ext = std::min(k - got, ek->max_ext - ek->n_on);
    if (short_ext > 0) {
      const double w = short_ext * kvl::ElasticKV::gib(ek->ext_bytes);
      const bool news = w > ek->me.want + 1e-9;
      if (ek->me.want <= 0) ek_want_t = kvl::now_s();
      char b[120];
      snprintf(b, sizeof b, "admit: %ld blocks needed, %zu free, %d ext short", need, n_free, short_ext);
      ek->post_want(w, b);
      if (news) ek->sync();  // the other engines see it at their next tick, not ours
    }
  }
  // Every ELASTIC_TICK_MS (from step(), or from the server's broker thread while the engine is idle): publish what we
  // hold, retry a posted want, and give back what others want when we are above our minimum.
  void ek_tick(bool force = false) {
    if (!ek) return;
    const double t = kvl::now_s();
    if (!force && t - ek_last_tick < ek_tick_s) return;
    ek_last_tick = t;
    ek_now = t;
    const double eg = kvl::ElasticKV::gib(ek->ext_bytes) / ek->E;  // GiB a block
    std::unordered_set<int> act;
    for (auto& r : running) act.insert(r.blocks.begin(), r.blocks.end());
    long cached = 0;
    for (auto& [id, n] : cache.nodes) cached += block_ref[n.block] == 1;
    int cold_ext = 0;
    for (int e = 1; e < ek->n_ext; e++) cold_ext += ek->on[e] && t - ek->touch[e] >= ek->cold_s;
    ek->me.active = act.size() * eg;
    ek->me.cached = cached * eg;
    ek->me.free = n_free * eg;
    ek->me.cold = std::min(cold_ext, std::max(0, ek->n_on - ek->min_ext)) * ek->E * eg;
    if (ek->me.want > 0 && waiting.empty()) {  // nothing waits any more
      ek->wait_s += t - ek_want_t;
      ek->post_want(0, "");
    }
    if (ek->me.want > 0) {  // others may have given back since
      const int k = (int)std::ceil(ek->me.want / kvl::ElasticKV::gib(ek->ext_bytes) - 1e-9);
      const int got = ek_grow(k, "want");
      if (got > 0) {
        const double left = (k - got) * kvl::ElasticKV::gib(ek->ext_bytes);
        if (left <= 0) ek->wait_s += t - ek_want_t;
        ek->post_want(left, left > 0 ? ek->me.reason : "");
      }
    }
    const double want_others = ek->sync();
    if (want_others > 0 && ek->n_on > ek->min_ext) {
      const int k = std::min(ek_shrink_max, (int)std::ceil(want_others / kvl::ElasticKV::gib(ek->ext_bytes) - 1e-9));
      if (ek_shrink(k, true, "others' want") > 0) {
        ek->me.free = n_free * eg;
        ek->sync();
      }
    }
  }

  // The block to prefer for logical page i of a sequence: right after page i - 1, within groups of 4.
  static int next_block_hint(const std::vector<int>& blocks) {
    return !blocks.empty() && blocks.size() % 4 ? blocks.back() + 1 : -1;
  }

  int fanout_min = knob::i(KN::FANOUT_MIN);  // shared tokens worth waiting for
  bool wait_for_leader(const Seq& s, int P, int cached_blocks) {
    if (s.req.mongrel_kv) return false;
    for (auto& r : running) {
      if (!r.prefilling() || r.req.mongrel_kv) continue;
      const int rp = (int)r.tokens.size();
      int c = 0;
      while ((c + 1) * KV_BLOCK < P && (c + 1) * KV_BLOCK <= rp &&
             std::equal(s.tokens.begin() + c * KV_BLOCK, s.tokens.begin() + (c + 1) * KV_BLOCK, r.tokens.begin() + c * KV_BLOCK))
        c++;
      const int ct = c * KV_BLOCK;
      if (ct < fanout_min || c <= cached_blocks + 2 || r.computed >= ct) continue;
      r.add_snap(ct);
      if (debug) fprintf(stderr, "fan-out: id%llu waits for id%llu to snapshot at %d\n", (unsigned long long)s.req.id,
                         (unsigned long long)r.req.id, ct);
      return true;
    }
    return false;
  }

  // Branch points: the trie's KV for a prompt only resumes where a GDN state snapshot exists, and snapshots are taken
  // near prompt ends. Two agents with one system prompt and different questions shared 0 cached tokens (examples/,
  // 2026-11-01). A sequence whose KV match runs >= SNAP_BRANCH_MIN tokens past its deepest snapshot snapshots at the
  // branch point (the next sibling resumes there), and front-end hints of at least that many tokens are honoured.
  int branch_min = (int)knob::strict(KN::SNAP_BRANCH_MIN);  // 0: off
  // MID_SNAP (q27-single session 7, IDEAS #78): a lone prompt's last snapshot point no longer ends a step. The chunk
  // that reaches it runs on to the prompt's end and the model writes the state at the point mid-step
  // (Model::set_mid_snap); before, the 16-47 rows after it paid a step of their own (M5 Pro 27B 2k: ~195 ms of a
  // 4.0 s TTFT; M6 ~150 ms). Lone sequence only (no decoders, no MTP), so multi-agent steps are unchanged.
  int mid_snap = knob::i(KN::MID_SNAP);
  // Decode snapshots (2026-11-02): a sequence whose request has gen_snap (the front end sets it with thinking off)
  // snapshots while it decodes: whenever a step ends on a block boundary at least SNAP_GEN / 2
  // positions after its last one, and (SNAP_GEN_FORCE) optionally by shortening blocks to land every SNAP_GEN. Before this, a turn's
  // own answer was never cached: the next turn resumed at the previous prompt's end (or, once that snapshot was
  // evicted, the document's) and re-read the answer and tool output (M5 Pro, 16 agents x 4k, 250-word answers: 31%
  // of follow-up prompt tokens cached with 32 snapshots).
  int snap_gen = (int)knob::strict(KN::SNAP_GEN) / KV_BLOCK * KV_BLOCK;
  // SNAP_CAPTURE (q27-gap 25 Nov, opt-in): decode snapshots land only where a step happens to end on a block boundary,
  // so with 8-token blocks a turn's newest one sits ~200-600 tokens before its end, and every follow-up re-reads that
  // much (M5 Pro 27B, 8 x 16k, round 3: 3,252 rows, a 8.9 s first token). Instead, a verify block that would commit
  // across the next boundary gets a reserved slot and the GDN replay writes the state at the boundary into it
  // (Model::set_replay_snap); after the step, if the commit reached the boundary, the slot becomes that node's snapshot
  // (the drafter's context ring is copied from the sequence's slot at the next step's start: drafts only), else it
  // goes back. The state is the replay's own, so no output changes. Greedy, grammar-free chains and token trees.
  bool snap_capture = knob::i(KN::SNAP_CAPTURE) > 0;
  // SNAP_CAPTURE_GAP (q27-gap2): capture spacing; default SNAP_GEN / 2 (a boundary 32 tokens past the last snapshot was
  // skipped, so a follow-up re-read up to 64 rows more than its new text: 8 x 16k rounds 2-3 resumed 32-64 rows short).
  int cap_gap = knob::i(KN::SNAP_CAPTURE_GAP) > 0 ? (knob::i(KN::SNAP_CAPTURE_GAP) + KV_BLOCK - 1) / KV_BLOCK * KV_BLOCK : snap_gen / 2;
  std::vector<std::pair<int, int>> cap_dcopy;  // drafter-only ring copies (src slot, dst slot) for the next step
  uint64_t stat_cap_armed = 0, stat_cap_taken = 0, stat_cap_missed = 0, stat_cap_noslot = 0;
  uint64_t stat_cap_check_same = 0, stat_cap_check_diff = 0;  // SNAP_CAPTURE_CHECK
  void cap_release(Seq& s) {
    if (s.cap_slot >= 0) free_slots.push_back(s.cap_slot);
    s.cap_slot = s.cap_at = -1;
  }
  // After the step's commit and delivery: register or release s's replay snapshot.
  void cap_resolve(Seq& s) {
    if (s.cap_slot < 0) return;
    const int b = s.cap_at, slot = s.cap_slot;
    s.cap_slot = s.cap_at = -1;
    // every position below b holds a delivered token (a stop token inside the block ends the valid rows there)
    static const int cap_shift = knob::i(KN::SNAP_CAPTURE_SHIFT);  // negative control: the stored row is b + shift
    if (b + std::max(0, cap_shift) > std::min(s.computed, (int)s.tokens.size() - 1)) { free_slots.push_back(slot); stat_cap_missed++; return; }
    const int nb = b / KV_BLOCK;
    int parent = -1;
    for (int i = 0; i < nb; i++) {
      int id = cache.find(parent, s.tokens.data() + i * KV_BLOCK);
      if (id < 0) {
        id = cache.insert(parent, s.tokens.data() + i * KV_BLOCK, s.blocks[i]);
        block_ref[s.blocks[i]]++;
      }
      cache.nodes[id].last_used = ++clock;
      parent = id;
    }
    auto& node = cache.nodes[parent];
    if (node.snapshot >= 0) { free_slots.push_back(slot); mark_session(s, parent, nb); return; }  // one exists already
    // SNAP_CAPTURE_CHECK (tests): when the block committed exactly to the boundary, the stored state must equal the
    // sequence's own end-of-step state byte for byte (the store at row k is the replay's state at its end).
    static const bool cap_check = knob::i(KN::SNAP_CAPTURE_CHECK) > 0;
    if (cap_check && s.computed == b) {
      const int r = m.slot_compare(slot, s.slot);
      if (r == 0) stat_cap_check_same++;
      else if (r > 0) stat_cap_check_diff++;
    }
    node.snapshot = slot;
    node.dsnap = 1;
    snapshot_count++;
    mark_session(s, parent, nb);
    s.last_snap = b;
    stat_cap_taken++;
    if (drafter) cap_dcopy.push_back({s.slot, slot});
  }
  // Positions to the next decode snapshot boundary for s (0: none).
  // Landing on the boundary (shortening the block that would cross it) only with SNAP_GEN_FORCE=N > 0 and N or more
  // decoders. Off by default: it cost a lone stream 2-6% (M5 Pro fixed prompts, 4k: 76.0 -> 71.6 tok/s) and the
  // Studio fleet 4-6% (conc 16k x16: 571 -> 535 tok/s at 128, 549 at 256), while snapshots taken only when a step
  // happens to end on a block boundary (at most every SNAP_GEN / 2 positions) cost nothing measurable (569 / 577).
  int snap_force = knob::i(KN::SNAP_GEN_FORCE);
  int cur_ndec = 0;  // decoders in the step being planned
  int gen_need(const Seq& s) const {
    if (!s.req.gen_snap || snap_gen <= 0 || !s.decoding() || snap_force <= 0 || cur_ndec < snap_force) return 0;
    return (s.computed / snap_gen + 1) * snap_gen - s.computed;
  }
  // A snapshot made redundant by a deeper one on the same unbranched chain (an agent's earlier turn ends, or the end
  // of its document once a turn has extended it). When a slot is needed these go first, least recently used first:
  // LRU over leaves took agents' newest snapshots (leaves) while their older inner ones survived, so follow-ups
  // resumed from the document's end. Branch points (2+ children) are never redundant: other agents share them.
  int redundant_victim(int keep) {
    // SNAP_KEEP_GAP: below a snapshot taken within K tokens of its turn's end, the newest snapshot at least K tokens
    // before that end is the chain's resume point for a follow-up that leaves the chain near the reply's end: kept.
    std::unordered_set<int> kept;
    if (keep_gap > 0)
      for (auto& [id, n] : cache.nodes) {
        if (n.snapshot < 0 || n.gap_end < 0) continue;
        for (int x = n.parent; x >= 0;) {
          auto& a = cache.nodes.at(x);
          if (a.snapshot >= 0 && a.depth * KV_BLOCK <= n.gap_end - keep_gap) { kept.insert(x); break; }
          x = a.parent;
        }
      }
    // SNAP_TAIL: a running sequence whose newest decode snapshot is not yet confirmed (it ends in whitespace the template
    // may strip) keeps the deepest snapshot below its stable end out of this rule until a later token confirms the newer one.
    tail_held(kept);
    int victim = -1;
    uint64_t best = UINT64_MAX;
    auto walk_up = [&](const PrefixCache::Node& n) {
      for (int x = n.parent; x >= 0;) {
        auto& a = cache.nodes.at(x);
        if (a.children != 1) break;
        // SNAP_DSNAP_FIRST: redundant decode snapshots (mid-reply points, SNAP_GEN / SNAP_CAPTURE) go before redundant
        // turn starts / ends, least recently used first within each class.
        const uint64_t k = a.last_used + (dsnap_first && !a.dsnap ? 1ull << 62 : 0);
        if (a.snapshot >= 0 && !a.pin_snap && !a.sess && !(keep_pe && a.pe) && !kept.count(x) && x != keep && !pending_nodes.count(x) && !held_wait(x) && k < best) { best = k; victim = x; }
        x = a.parent;
      }
    };
    for (auto& [id, n] : cache.nodes)
      if (n.snapshot >= 0) walk_up(n);
    // SNAP_KEEP_LIVE: `keep` is about to hold a snapshot (snapshot_at), so the ones above it on its chain are redundant.
    if (keep_live && keep >= 0 && cache.nodes.count(keep) && cache.nodes.at(keep).snapshot < 0) walk_up(cache.nodes.at(keep));
    return victim;
  }
  int keep_gap = knob::i(KN::SNAP_KEEP_GAP);
  // SNAP_DSNAP_FIRST (q27fleet 29 Nov, default on; host-only): with SNAP_CAPTURE a turn leaves a decode snapshot every
  // SNAP_GEN / 2 tokens of its reply, so the slot pool fills with redundant mid-reply points, and LRU over the redundant
  // set took the OLDEST ones first: an agent's primed context with one earlier turn below it (agents_m6's fleet restarts
  // every cell from the primes, so 8 of 24 agents on the M5 Pro re-prefilled ~9.3k each at the 24-agent cell). A
  // redundant mid-reply point is resumed only by a request that leaves the chain inside that reply, a turn boundary by
  // any retry / fork / restart: the mid-reply ones go first.
  bool dsnap_first = knob::i(KN::SNAP_DSNAP_FIRST) > 0;
  // ---- SNAP_TAIL (fn-decode c44, default on; host-only) ----
  // The end-of-turn miss (Mechanism A, fnL-d1 24 Nov): the Qwen3.8 template strips an earlier reply's trailing whitespace,
  // so when a reply ends in whitespace the next prompt leaves the cached chain a token or two before the reply's end. If
  // the chain's newest snapshot lies past that point (a turn ending on a block boundary donates its slot there) and the
  // shallower ones went as redundant, the follow-up re-reads its whole context (17k tokens at 160 x 16k). With
  // tail_trim set, each sequence tracks stable_end, the deepest position the next prompt reproduces (tail_note); the turn
  // does not donate an end snapshot past it, drops decode snapshots past it at finish (they can never be resumed), and,
  // while its newest decode snapshot is unconfirmed, the snapshot below it is held out of redundant eviction. Nothing
  // changes for a reply whose tail is stable, and no slot is held after a turn ends. Cost when it hits: the follow-up
  // re-reads from the deepest snapshot below stable_end (<= SNAP_GEN + the stripped tail) instead of its context.
  // tail_class[id] (from the vocab op; empty = off): bit 1 the token's text ends in whitespace, bit 2 it is all whitespace,
  // bit 4 it starts with whitespace (str.isspace, as the front end's strip).
  bool snap_tail = knob::on(KN::SNAP_TAIL);
  std::vector<uint8_t> tail_class;
  uint64_t stat_tail_refused = 0, stat_tail_dropped = 0, stat_tail_held = 0, stat_tail_short = 0;
  bool tail_on(const Seq& s) const { return snap_tail && s.req.tail_trim && s.req.gen_snap && !tail_class.empty(); }
  void tail_note(Seq& s, int t) {
    const int pos = (int)s.tokens.size() - 1;
    if (std::find(s.req.stop_ids.begin(), s.req.stop_ids.end(), t) != s.req.stop_ids.end()) {
      if (!s.tail_lead && s.stable_end == pos) s.stable_end = pos + 1;  // the turn end is reproduced after an untrimmed reply
      return;
    }
    const int c = t >= 0 && t < (int)tail_class.size() ? tail_class[t] : 0;
    if (s.generated == 1 && (c & 4)) s.tail_lead = true;
    if (s.tail_lead || (c & 2)) return;  // leading whitespace: nothing of the reply is reproduced; all-whitespace: unknown yet
    s.stable_end = (c & 1) ? pos : pos + 1;  // content: every earlier token stays; a whitespace-ending one itself changes
  }
  // Held snapshots: per running tail_trim sequence whose newest decode snapshot is unconfirmed, the deepest one at or
  // below its stable end (redundant_victim and consumed_victim skip them).
  void tail_held(std::unordered_set<int>& held) {
    if (!snap_tail || tail_class.empty()) return;
    for (auto& r : running)
      if (r.req.tail_trim && r.req.gen_snap && r.last_snap > r.stable_end)
        if (int h = deepest_snapshot(r, r.stable_end); h >= 0) held.insert(h), stat_tail_held++;
  }
  // The deepest snapshot node on s's chain at or below position `upto` (-1: none).
  int deepest_snapshot(const Seq& s, int upto) const {
    int best = -1;
    for (int i = 0, parent = -1; i < upto / KV_BLOCK && (i + 1) * KV_BLOCK <= (int)s.tokens.size(); i++) {
      const int id = cache.find(parent, s.tokens.data() + i * KV_BLOCK);
      if (id < 0) break;
      if (cache.nodes.at(id).snapshot >= 0) best = id;
      parent = id;
    }
    return best;
  }
  // At a turn's end: drop the snapshots on its chain past stable_end (decode snapshots of a tail the next prompt strips).
  void tail_finish(Seq& s) {
    int dropped = 0, deepest = -1;
    for (int i = 0, parent = -1; (i + 1) * KV_BLOCK <= std::min(s.computed, (int)s.tokens.size()); i++) {
      const int id = cache.find(parent, s.tokens.data() + i * KV_BLOCK);
      if (id < 0) break;
      auto& n = cache.nodes.at(id);
      if (n.snapshot >= 0 && (i + 1) * KV_BLOCK > s.stable_end && n.children <= 1 && !n.pin_snap && !pending_nodes.count(id))
        drop_snapshot(id, /*spill=*/false), dropped++, stat_tail_dropped++;  // never resumable: not worth the SSD tier
      parent = id;
    }
    // Short: a snapshot could have been taken past stable_end. Snapshots sit only where every computed position holds a
    // delivered token (min(computed, tokens - 1)); verify rows computed past the last delivered token (MTP at a length
    // cut) are not a short tail (eng-c44 t1 logged 117 such "short tails" against serve.py's 30 trims).
    if (std::min(s.computed, (int)s.tokens.size() - 1) > s.stable_end) {
      stat_tail_short++;
      deepest = deepest_snapshot(s, s.stable_end);
      if (deepest >= 0 && !s.req.session.empty()) mark_session(s, deepest, cache.nodes.at(deepest).depth);
      if (adm_log)
        fprintf(stderr, "adm-tail: id%llu P %zu end %d stable %d%s | dropped %d snapshots past it | resume point %d | totals: "
                "%llu short tails, %llu donations refused, %llu dropped\n", (unsigned long long)s.req.id, s.req.prompt.size(),
                s.computed, s.stable_end, s.tail_lead ? " (leading whitespace)" : "", dropped,
                deepest >= 0 ? cache.nodes.at(deepest).depth * KV_BLOCK : -1, (unsigned long long)stat_tail_short,
                (unsigned long long)stat_tail_refused, (unsigned long long)stat_tail_dropped);
    }
  }
  // SNAP_KEEP_GAP: a finished turn (end = e tokens) marks the deepest snapshot on its chain that lies within K of e.
  void mark_gap(const Seq& s, int e) {
    int mark = -1;
    for (int i = 0, parent = -1; i < e / KV_BLOCK; i++) {
      const int id = cache.find(parent, s.tokens.data() + i * KV_BLOCK);
      if (id < 0) break;
      if (cache.nodes[id].snapshot >= 0 && (i + 1) * KV_BLOCK > e - keep_gap) mark = id;
      cache.nodes[id].gap_end = -1;  // one mark per chain, the newest turn's: older turn ends stay evictable
      parent = id;
    }
    if (mark >= 0) cache.nodes[mark].gap_end = e;
  }

  int admit_reserve = (int)knob::strict(KN::ADMIT_RESERVE);  // generated tokens to budget per turn
  bool fits(const Seq& s, const std::vector<int>& path, int depth) {
    long avail = (long)n_free;
    for (auto& [id, n] : cache.nodes)
      if (block_ref[n.block] == 1 && !n.pin) avail++;  // held by the trie alone (pinned contexts stay)
    for (int i = 0; i < depth; i++)
      if (block_ref[cache.nodes[path[i]].block] == 1 && !cache.nodes[path[i]].pin) avail--;  // the prefix this sequence will reuse
    long need = std::max(0, s.target_blocks(admit_reserve) - depth);
    for (auto& r : running) need += r.target_blocks(admit_reserve) - (long)r.blocks.size();
    return need <= avail;
  }

  // Preempt running sequence i when the pool runs dry: give back its blocks and slot and queue it first in line. Its
  // prompt's snapshot stays in the prefix cache (and goes to the SSD tier if evicted), so on re-admission it restores
  // that and recomputes only the tail: the prompt's last few tokens plus what it has generated so far.
  // The sequence to preempt among those not yet planned this step (indices after `planned`): lowest priority, and
  // among equals the newest (the old rule: the last one).
  size_t victim(size_t planned) const {
    size_t v = running.size() - 1;
    for (size_t j = running.size() - 1; j > planned; j--)
      if (running[j].req.priority < running[v].req.priority) v = j;
    return v;
  }
  void preempt(size_t i) {
    if (running[i].req.mongrel_kv) {
      // Never silently discard an externally injected MongrelKV state/prefix or re-read an evicted cache file.
      finish(i, "error: MongrelKV request cannot be preempted below immutable injected prefix");
      return;
    }
    cap_release(running[i]);
    Seq s = std::move(running[i]);
    running.erase(running.begin() + i);
    if (debug || knob::raw(KN::SPILL_DEBUG))
      fprintf(stderr, "preempt id%llu at %d tokens (%d generated)\n", (unsigned long long)s.req.id, s.computed, s.generated);
    for (int b : s.blocks) unref_block(b);
    free_slots.push_back(s.slot);
    s.blocks.clear();
    s.slot = -1;
    s.pend.clear();
    s.mtp_fold = false;
    s.snap_pts.clear();
    if (s.generated > 0) {
      s.tokens.resize(s.computed + 1);  // drop draft placeholders; keep the staged token
      s.resumed = true;
    }
    s.computed = 0;
    stat_preempted++;
    waiting.push_front(std::move(s));
  }

  // Admit waiting requests: match the prefix cache, take a slot, plan the snapshot point.
  // INFERD_DEBUG=adm: a request admitted with more than 1,024 rows to compute (a follow-up that did not resume near its
  // end): where its prompt leaves the trie (the first diverging token vs the nearest cached chain), the deepest snapshot on
  // the matched path, and the snapshots evict() has dropped so far. Divergence = the cached chain continues past the
  // matched depth with other tokens (template / tokenization); eviction = the chain matches on but has no snapshot left.
  void adm_miss(const Seq& s, int P, const std::vector<int>& path, int best_depth) {
    const int mb = (int)path.size(), parent = mb ? path.back() : -1;
    int nsnap = 0, last_snap = 0;
    for (int i = 0; i < mb; i++)
      if (cache.nodes.at(path[i]).snapshot >= 0) nsnap++, last_snap = (i + 1) * KV_BLOCK;
    // the next block: the longest common prefix with any cached child of the last matched node (or of the root)
    int kids = 0, common = 0, child_depth = 0;
    const int base = mb * KV_BLOCK;
    if (base + KV_BLOCK <= P)
      for (auto& [id, n] : cache.nodes) {
        if (n.parent != parent) continue;
        kids++;
        int c = 0;
        while (c < KV_BLOCK && n.tokens[c] == s.tokens[base + c]) c++;
        if (c > common || !child_depth) {
          common = std::max(common, c);
          int d = 1, cur = id;  // how far that cached chain runs below the divergence (first child each level)
          for (bool more = true; more && d < 4096;) {
            more = false;
            for (auto& [id2, n2] : cache.nodes) if (n2.parent == cur) { cur = id2; d++; more = true; break; }
          }
          child_depth = std::max(child_depth, d);
        }
      }
    fprintf(stderr, "[%.3f s] adm-miss: id%llu P %d computed %d | trie match %d tokens (%d blocks), next block: %d cached "
            "children, best common prefix %d of %d (first diverging token at %d) | snapshots on the matched path %d, deepest at "
            "%d, used %d | session %s | snapshots dropped so far: %llu inner, %llu with their leaf, %llu decode snapshots refused | by rule: redundant %llu consumed %llu fallback %llu slot-lru %llu\n",
            std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(),
            (unsigned long long)s.req.id, P, s.computed, base, mb, kids, common, KV_BLOCK, kids ? base + common : base, nsnap,
            last_snap, best_depth * KV_BLOCK, s.req.session.empty() ? "-" : "yes",
            (unsigned long long)adm_drop_slot, (unsigned long long)adm_drop_leaf, (unsigned long long)stat_snap_refused,
            (unsigned long long)stat_ev_red, (unsigned long long)stat_ev_cons, (unsigned long long)stat_ev_fb, (unsigned long long)stat_slot_lru);
    if (kids && child_depth) fprintf(stderr, "  adm-miss: the diverging cached chain runs %d more blocks below\n", child_depth);
  }
  void admit(std::vector<std::pair<int, int>>& restores, std::vector<int>& zeros) {
    // ADMIT_LOOKAHEAD (engine-pf 2026-11-02, Codex review S05): when the request at the head cannot be admitted yet (KV
    // budget, a slot, or it waits for a fan-out leader), up to this many requests behind it may be admitted if they
    // fit; a waiting request bypassed ADMIT_AGE times blocks further bypassing (aging), so a large head is not starved.
    size_t qi = 0;
    compute_wait_hold();
    auto blocked = [&]() {  // the candidate at qi cannot be admitted now: try the next one, or stop
      if (qi + 1 < waiting.size() && (int)qi < admit_lookahead) {
        for (size_t j = 0; j <= qi; j++) if (waiting[j].bypassed >= admit_age) return false;
        qi++;
        return true;
      }
      return false;
    };
    while (qi < waiting.size() && (int)running.size() < max_running) {
      Seq& s = waiting[qi];
      int P = (int)s.tokens.size();
      const long mk_pfx = s.req.mongrel_kv ? (long)s.req.mongrel_kv_prefix_tokens : 0L;
      const long eff_prompt = (long)s.req.prompt.size() + mk_pfx;
      // The original contract, prompt + output limit (after a preemption P also holds the output so far: Codex R05),
      // against the exact limit (Codex R02: the block-rounded test admitted more than the block table holds).
      const long limit = ctx_limit > 0 ? std::min<long>(ctx_limit, (long)(mcap.max_blocks - 1) * KV_BLOCK) : (long)(mcap.max_blocks - 1) * KV_BLOCK;
      // A prompt that fits but whose max_tokens would pass the window gets the room that is left (generation stops
      // there with "length"), as llama.cpp and most OpenAI-style servers do: refusing it failed every feedback round of
      // languages-benchmark at a 30k cap in a 32k window (2026-11-02). CLAMP_MAX_TOKENS=0 restores the refusal.
      static const bool clamp = knob::on(KN::CLAMP_MAX_TOKENS);
      if (clamp && eff_prompt < limit && eff_prompt + std::max(0, s.req.max_tokens) > limit)
        s.req.max_tokens = (int)(limit - eff_prompt);
      const long total = eff_prompt + std::max(0, s.req.max_tokens);
      // A prompt the whole KV pool cannot hold (q4-gap, 16 Dec 2026): refused here with the pool's size, where it was
      // admitted and then never placed (a 32 GB M6, exact, Qwen4 GGUF: a 368-block pool against a 20,480-token max_ctx,
      // every 16k request came back as an empty reply with no error). Requests that fit are untouched.
      const long pool_tok = ((long)(ek ? ek->max_ext * ek->E : mcap.n_blocks) - 1) * KV_BLOCK;
      if (total <= limit && eff_prompt >= pool_tok) {
        const std::string msg = "error: context too long (the prompt is " + std::to_string(eff_prompt) +
                                " tokens; this server's KV pool holds " + std::to_string(pool_tok) + ")";
        emit(Event{s.req.id, {}, true, msg, (int)eff_prompt, 0, 0});
        release_wait_hold(waiting[qi]);
        waiting.erase(waiting.begin() + qi);
        continue;
      }
      if (clamp && total <= limit && total > pool_tok) s.req.max_tokens = (int)(pool_tok - eff_prompt);
      const char* why = total > limit ? "error: context too long"
                        : mi.exact_ctx_limited && !qwen4_long && total > qwen4_exact ? "error: context too long (Flash-Next with QSA=0: 2,048 tokens without the sparse indexer; FN_ALLOW_LONG=1 runs it inexactly)"
                        : (s.req.mongrel_kv && !mongrel_kv_hydrate) ? "error: unsupported_mongrel_kv_runtime: engine has no MongrelKV hydrator enabled"
                        : nullptr;
      if (why) {
        emit(Event{s.req.id, {}, true, why, (int)eff_prompt, 0, 0});
        release_wait_hold(waiting[qi]);
        waiting.erase(waiting.begin() + qi);
        continue;
      }
      // Walk the trie over the prompt's full blocks (never the whole prompt: the last token must be computed
      // to produce logits).
      int best_node = -1, best_depth = 0;
      std::vector<int> path;
      auto walk = [&]() {
        int parent = -1, depth = 0;
        best_node = -1, best_depth = 0;
        path.clear();
        if (s.req.mongrel_kv) return;  // Isolated from PrefixCache: never matches standard text-prefix trie blocks.
        // (A saved context may match whole: it computes nothing and samples nothing.)
        while ((depth + 1) * KV_BLOCK < P + (int)s.req.prefill_only) {
          int id = cache.find(parent, s.tokens.data() + depth * KV_BLOCK);
          if (id < 0) break;
          path.push_back(id);
          parent = id;
          depth++;
          if (stateless || cache.nodes[id].snapshot >= 0) { best_node = id; best_depth = depth; }
        }
      };
      walk();
      // A context save whose chain is cached already (or was just restored from SSD): register / pin it, no compute.
      auto ctx_hit = [&] { return s.req.prefill_only && best_node >= 0 && best_depth * KV_BLOCK == P; };
      if (ctx_hit()) {
        s.cached = P;
        ctx_finish(s, best_node);
        release_wait_hold(waiting[qi]);
        waiting.erase(waiting.begin() + qi);
        continue;
      }
      // KV budget: admit only when the blocks this turn will need fit beside what the running sequences will still
      // take, counting free blocks plus prefix-cache blocks nobody is using (evictable, to the SSD tier when on).
      // Without it, admission was by count alone: on the 32 GB M6 (3 GiB pool, ~96k tokens) four 33k agents were
      // all admitted, each grew until the pool was empty, and no running sequence could free a block for another:
      // 0.02 tok/s and two-hour timeouts (2026-10-31). The rest wait, their contexts parked in the trie or on SSD.
      if (ek) ek_admit(s, best_depth);  // elastic: grow from the shared budget before our own cache is evicted
      if (!running.empty() && !fits(s, path, best_depth)) { adm_why = "fit"; if (blocked()) continue; break; }
      // A slot for the sequence, sparing the snapshot it will start from. (Until 2026-10-30 these evictions could take
      // the matched or just-restored snapshot itself, often the only leaf with one: on the M5 Pro 16:16 fleet, agents
      // primed moments earlier re-prefilled their 16k contexts, 190k new tokens per cell instead of ~60k.)
      if (free_slots.empty()) {
        if (!evict(0, 1, best_node)) { adm_why = "evict"; if (blocked()) continue; break; }
        walk();
      }
      if (spill && !s.req.mongrel_kv) {
        size_t before = spill->n_restored;
        restore_spilled(s, path, best_depth);
        if (spill->n_restored != before) walk();
        if (free_slots.empty()) {  // the restore took the last free slot: make room again, sparing what it restored
          if (!evict(0, 1, best_node)) { adm_why = "evict"; if (blocked()) continue; break; }
          walk();
        }
      }
      // Fan-out: when this prompt shares a long prefix with a sequence still prefilling it, have that leader
      // snapshot at the end of the shared part and wait for it, so the prefix is computed once (8 agents on one
      // 32k document: 188 s -> one prefill). FANOUT_MIN=0 turns it off.
      if (ctx_hit()) {
        s.cached = P;
        ctx_finish(s, best_node);
        release_wait_hold(waiting[qi]);
        waiting.erase(waiting.begin() + qi);
        continue;
      }
      if (s.req.embeds_skip > 0) {  // lazy image rows: every omitted row must lie inside the prefix we resume from
        const int resume = best_node >= 0 ? best_depth * KV_BLOCK : 0;
        bool missing = false;
        for (int p = resume; p < (int)s.ext_idx.size() && !missing; p++) missing = s.ext_idx[p] == -2;
        if (missing) {
          emit(Event{s.req.id, {}, true, "error: embeds needed (cached prefix " + std::to_string(resume) + ")", P, 0, 0});
          release_wait_hold(waiting[qi]);
          waiting.erase(waiting.begin() + qi);
          continue;
        }
      }
      if (!s.req.mongrel_kv && fanout_min > 0 && wait_for_leader(s, P, best_depth)) { adm_why = "leader"; if (blocked()) continue; break; }
      s.slot = free_slots.back();
      free_slots.pop_back();
      const int was_cached = s.cached;
      if (s.req.mongrel_kv) {
        const int n_pfx_blocks = (s.req.mongrel_kv_prefix_tokens + KV_BLOCK - 1) / KV_BLOCK;
        bool blk_ok = true;
        for (int bi = 0; bi < n_pfx_blocks; ++bi) {
          const int b = alloc_block(next_block_hint(s.blocks));
          if (b < 0) { blk_ok = false; break; }
          s.blocks.push_back(b);
        }
        if (!blk_ok) {
          for (int b : s.blocks) unref_block(b);
          s.blocks.clear();
          free_slots.push_back(s.slot);
          s.slot = -1;
          if (running.empty()) {
            emit(Event{s.req.id, {}, true, "error: KV pool exhausted", (int)eff_prompt, 0, 0});
            release_wait_hold(waiting[qi]);
            waiting.erase(waiting.begin() + qi);
            continue;
          }
          adm_why = "fit";
          if (blocked()) continue;
          break;
        }
        // Always scrub slot state before hydrating so no prior-tenant state can leak.
        m.slot_regions(s.slot, [](char* p, size_t n) { if (p && n) std::memset(p, 0, n); });
        int actual_end_pos = 0;
        std::vector<int> pfx_toks;
        std::string herr = mongrel_kv_hydrate(s, m, actual_end_pos, pfx_toks);
        if (herr.empty() && (actual_end_pos != s.req.mongrel_kv_prefix_tokens || (int)pfx_toks.size() != actual_end_pos)) {
          herr = "error: MongrelKV hydrated prefix length disagrees with request metadata";
        }
        if (!herr.empty()) {
          // F2: Synchronously scrub any dirty slot and block state on failure before returning to free pools.
          m.slot_regions(s.slot, [](char* p, size_t n) { if (p && n) std::memset(p, 0, n); });
          for (int b : s.blocks) {
            m.block_regions(b, [](char* p, size_t n) { if (p && n) std::memset(p, 0, n); });
            unref_block(b);
          }
          s.blocks.clear();
          free_slots.push_back(s.slot);
          s.slot = -1;
          const std::string emsg = herr.rfind("error: ", 0) == 0 ? herr : "error: " + herr;
          emit(Event{s.req.id, {}, true, emsg, (int)eff_prompt, 0, 0});
          release_wait_hold(waiting[qi]);
          waiting.erase(waiting.begin() + qi);
          continue;
        }
        if (!pfx_toks.empty()) {
          s.tokens.insert(s.tokens.begin(), pfx_toks.begin(), pfx_toks.end());
          s.req.prompt = s.tokens;
          P = (int)s.tokens.size();
        }
        s.computed = s.cached = actual_end_pos;
      } else if (best_node >= 0) {
        for (int i = 0; i < best_depth; i++) {
          auto& n = cache.nodes[path[i]];
          n.last_used = ++clock;
          if (ek) ek->touch[n.block / ek->E] = ek_now;
          block_ref[n.block]++;
          s.blocks.push_back(n.block);
        }
        if (cache.nodes[best_node].snapshot >= 0) {
          restores.push_back({cache.nodes[best_node].snapshot, s.slot});
          // Protect best_node's snapshot slot from eviction/overwrite by later requests admitted in this same step
          // (especially synchronous host-side MongrelKV hydration) until copy_slot completes on the GPU.
          pending_nodes.insert(best_node);
        }
        s.computed = s.cached = best_depth * KV_BLOCK;
        if (s.resumed) s.cached = was_cached;  // report the first admission's hit, not the resume's
        if (s.req.embeds_skip > 0 && s.lazy_pin < 0) {  // its omitted image rows live in this prefix: keep it
          pin_chain(best_node, 1);
          s.lazy_pin = best_node;
        }
        if (!s.req.session.empty()) mark_session(s, best_node, best_depth);  // until its own turn snapshots deeper
      } else {
        zeros.push_back(s.slot);
      }
      adm_new++;
      if (adm_log && !s.req.prefill_only && P - s.computed > 1024) adm_miss(s, P, path, best_depth);
      if (adm_log && !s.req.prefill_only)  // every admission's resume point (q27-gap: follow-up re-read rows)
        fprintf(stderr, "[%.3f s] adm-resume: id%llu P %d resume %d re-read %d\n",
                std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(),
                (unsigned long long)s.req.id, P, s.computed, P - s.computed);
      static const bool sdebug = knob::present(KN::SPILL_DEBUG);
      if (sdebug)
        fprintf(stderr, "admit id%llu: %d tokens, cached %d, %d running, %zu free slots, %zu free blocks\n",
                (unsigned long long)s.req.id, P, s.computed, (int)running.size(), free_slots.size(), n_free);
      int sp = s.req.prefill_only ? P : (P - snap_margin) / KV_BLOCK * KV_BLOCK;
      if (sp > s.computed && !s.req.no_cache) s.add_snap(sp), s.pe_pos = sp;
      if (branch_min > 0 && !s.req.no_cache) {
        const int kv = (int)path.size() * KV_BLOCK;  // the trie's KV runs this far, its state only to s.computed
        if (kv - s.computed >= branch_min && kv < sp) s.add_snap(kv);
        for (int h : s.req.snap_hints) {
          const int a = h / KV_BLOCK * KV_BLOCK;
          if (a >= branch_min && a > s.computed && a < sp) s.add_snap(a);
        }
      }
      for (size_t j = 0; j < qi; j++) waiting[j].bypassed++;
      release_wait_hold(s);
      running.push_back(std::move(s));
      waiting.erase(waiting.begin() + qi);
      qi = 0;  // the head again: what blocked it may have changed
    }
  }

  // After a step: snapshot sequences that just reached their snapshot point, and enter their blocks in the trie.
  void take_snapshots(Seq& s, std::vector<std::pair<int, int>>& snaps) {
    const int sa = s.next_snap();
    if (sa < 0 || s.computed != sa) return;
    s.snap_pts.erase(s.snap_pts.begin());
    snapshot_at(s, sa, snaps);
    if (keep_pe && sa == s.pe_pos) mark_pe(s, sa);
  }
  // SNAP_KEEP_PE (fn-decode c38): flag the node at s's prompt end (if it holds a snapshot) and clear the flag on its
  // ancestors, so each chain keeps exactly its newest prompt-end snapshot out of redundant eviction. Without it,
  // redundant_victim drops a prompt-end snapshot as soon as a decode snapshot sits deeper on the same single-child
  // chain, and a follow-up whose re-rendered reply diverges before that decode snapshot (re-tokenised text) finds no
  // state on its path: the whole context re-prefills (fnadm 23 Nov: 16,992 rows for one of 64 agents).
  bool keep_pe = knob::i(KN::SNAP_KEEP_PE) > 0;
  bool slot_lru = knob::on(KN::SNAP_SLOT_LRU);
  uint64_t stat_slot_lru = 0;
  uint64_t stat_ev_red = 0, stat_ev_cons = 0, stat_ev_fb = 0;  // evict(): snapshots dropped by rule (redundant, consumed, any-snapshot fallback)  // evict(): inner snapshots taken before a newer leaf (SNAP_SLOT_LRU)
  void mark_pe(const Seq& s, int sa) {
    int id = -1;
    for (int i = 0, parent = -1; i < sa / KV_BLOCK; i++) {
      id = cache.find(parent, s.tokens.data() + i * KV_BLOCK);
      if (id < 0) return;
      if (i + 1 < sa / KV_BLOCK) cache.nodes[id].pe = 0;
      parent = id;
    }
    if (id >= 0 && cache.nodes[id].snapshot >= 0) cache.nodes[id].pe = 1;
  }
  // Enter s's blocks up to block-aligned position sa (where its slot's state now is) in the trie and snapshot there:
  // a copy into a free slot (snaps, encoded by the caller), or with donate the sequence's own slot (it is finishing).
  // Returns true when the slot was donated.
  // opportunistic: a decode snapshot (evict()'s SNAP_KEEP_LIVE rule (3)).
  bool snapshot_at(Seq& s, int sa, std::vector<std::pair<int, int>>& snaps, bool donate = false, bool opportunistic = false) {
    int nb = sa / KV_BLOCK, parent = -1;
    for (int i = 0; i < nb; i++) {
      int id = cache.find(parent, s.tokens.data() + i * KV_BLOCK);
      const bool fresh = id < 0;
      if (fresh) {
        id = cache.insert(parent, s.tokens.data() + i * KV_BLOCK, s.blocks[i]);
        block_ref[s.blocks[i]]++;
      }
      cache.nodes[id].last_used = ++clock;
      // Its KV / snapshot is written by this step's command buffer (Codex R01). SNAP_KEEP_LIVE: only the nodes this call
      // enters and the one it snapshots; the chain above them was written by earlier steps (or is pending already), so
      // the sequence may drop its own shallower snapshots to make room.
      if (!donate && (!keep_live || fresh || i + 1 == nb)) pending_nodes.insert(id);
      parent = id;
    }
    if (parent < 0) return false;
    auto& node = cache.nodes[parent];
    if (stateless) {  // the blocks are the whole resume state: mark the point for the SSD tier, take no slot
      if (node.snapshot == -1) node.snapshot = kNoState;
      mark_session(s, parent, nb);
      return false;
    }
    if (node.snapshot >= 0) { mark_session(s, parent, nb); return false; }  // an identical prefix already has one
    if (donate) {
      node.snapshot = s.slot;
      node.dsnap = 0;
      snapshot_count++;
      mark_session(s, parent, nb);
      return true;
    }
    if (free_slots.empty() && !evict(0, 1, parent, opportunistic)) return false;
    if (!cache.nodes.count(parent)) return false;  // evicted while making room
    node.dsnap = opportunistic;
    node.snapshot = free_slots.back();
    free_slots.pop_back();
    snapshot_count++;
    snaps.push_back({s.slot, node.snapshot});
    pending_snaps.push_back(parent);
    mark_session(s, parent, nb);
    return false;
  }
  // ---- Agent contexts and sessions (docs/CONTEXTS.md) ----
  // A context is a named, block-aligned token prefix computed once (prefill_only), with a snapshot at its end. Pinned,
  // its chain is exempt from eviction (KV blocks counted out of the admission budget, snapshot never dropped); with
  // the SSD tier it can also be written out (persist "ssd") or moved there (offload), and a launch restores it. A
  // session is an agent's name: the deepest snapshot its latest turn took is marked, and eviction takes every
  // unmarked prefix first (the SSD tier, when on, receives it before it leaves memory).
  struct Context {
    std::vector<int> tokens;  // whole KV blocks
    int node = -1;            // the pinned terminal node, when pinned
    bool pinned = false;
    int cached = 0;           // tokens that were already cached when it was saved
    uint64_t h = 0;           // its chain's prefix hash (the SSD tier's key)
  };
  std::unordered_map<std::string, Context> contexts;
  // A session's latest snapshot node (several sessions may mark the same node: Node::sess counts them) and the SSD
  // entry its latest snapshot was written to. Ownership is derived from these records (Codex review 2026-11-03, R06:
  // a node -> one session reverse map lost every owner but the last, and drops deleted entries others still used).
  struct Session { int node = -1, depth = 0; uint64_t ssd = 0, turns = 0; };
  std::unordered_map<std::string, Session> sessions;
  // Whether an SSD entry h (whose chain ends at trie node `node`, or -1: looked up from the entry) is owned by a named
  // context or session other than skip_ctx / skip_sess; drops delete an entry only when nobody else owns it (R06).
  bool ssd_shared(uint64_t h, int node, const std::string* skip_ctx, const std::string* skip_sess) const {
    for (auto& [n, c] : contexts)
      if ((!skip_ctx || n != *skip_ctx) && c.h == h) return true;
    if (node < 0 && spill)
      if (auto it = spill->entries.find(h); it != spill->entries.end()) node = find_chain(it->second.tokens, it->second.depth);
    for (auto& [n, se] : sessions) {
      if (skip_sess && n == *skip_sess) continue;
      if (se.ssd == h) return true;
      if (node >= 0 && se.node == node && cache.nodes.count(node) && cache.nodes.at(node).sess > 0) return true;
    }
    return false;
  }
  // Pins may hold at most PIN_MAX_SLOTS snapshot slots (default: half of the slots beyond max_running, at least 1) and
  // PIN_MAX_FRAC of the KV pool (0.5): the rest must keep serving running agents and the ordinary prefix cache.
  int pin_max_slots() const {
    return knob::raw(KN::PIN_MAX_SLOTS) ? (int)knob::strict(KN::PIN_MAX_SLOTS) : std::max(1, (mcap.n_slots - max_running) / 2);
  }
  double pin_max_frac = knob::strictf(KN::PIN_MAX_FRAC);

  void pin_chain(int id, int d) {
    cache.nodes.at(id).pin_snap += d;
    for (int x = id; x >= 0; x = cache.nodes.at(x).parent) cache.nodes.at(x).pin += d;
  }
  // The trie node ending tokens[0, depth * KV_BLOCK), or -1.
  int find_chain(const std::vector<int>& t, int depth) const {
    int parent = -1;
    for (int i = 0; i < depth; i++) {
      parent = cache.find(parent, t.data() + (size_t)i * KV_BLOCK);
      if (parent < 0) return -1;
    }
    return parent;
  }
  static uint64_t tokens_hash(const std::vector<int>& t, int depth) {
    uint64_t h = SpillTier::kSeed;
    for (int i = 0; i < depth; i++) h = SpillTier::extend(h, t.data() + (size_t)i * KV_BLOCK);
    return h;
  }
  uint64_t node_hash(int id) const {
    std::vector<int> chain;
    for (int x = id; x >= 0; x = cache.nodes.at(x).parent) chain.push_back(x);
    uint64_t h = SpillTier::kSeed;
    for (auto it = chain.rbegin(); it != chain.rend(); ++it) h = SpillTier::extend(h, cache.nodes.at(*it).tokens.data());
    return h;
  }
  void mark_session(const Seq& s, int id, int depth) {
    if (s.req.session.empty()) return;
    Session& se = sessions[s.req.session];
    if (se.node == id) return;
    if (se.node >= 0 && cache.nodes.count(se.node) && cache.nodes[se.node].sess > 0) cache.nodes[se.node].sess--;
    se.node = id;
    se.depth = depth;
    se.turns++;
    cache.nodes.at(id).sess++;
  }
  // Free the unshared tail of the chain ending at `id`: upward while a node is a leaf that no pin, session, running
  // sequence (block_ref 1: the trie's own reference) or in-flight step uses. A node that must stay loses only its
  // snapshot (when it is not pinned there).
  void drop_chain(int id) {
    for (int x = id; x >= 0;) {
      auto& n = cache.nodes.at(x);
      const bool busy = pending_nodes.count(x) != 0;
      if (n.children || n.pin || n.sess || busy || block_ref[n.block] != 1) {
        if (x == id && n.snapshot >= 0 && !n.pin_snap && !n.sess && !busy) {
          free_slots.push_back(n.snapshot);
          n.snapshot = -1;
          n.dsnap = 0;
          snapshot_count--;
        }
        return;
      }
      const int p = n.parent;
      if (n.snapshot >= 0) { free_slots.push_back(n.snapshot); snapshot_count--; }
      unref_block(n.block);
      cache.erase(x);
      x = p;
    }
  }
  static std::string jstr(const std::string& v) { return srv::jstr(v); }  // src/core/srv_proto.h
  std::string ctx_json(const std::string& name, const Context& c) const {
    const int depth = (int)c.tokens.size() / KV_BLOCK;
    const int id = find_chain(c.tokens, depth);
    const bool gpu = id >= 0 && cache.nodes.at(id).snapshot != -1;
    const bool ssd = spill && spill->has(tokens_hash(c.tokens, depth));
    char b[256];
    snprintf(b, sizeof b, ",\"tokens\":%zu,\"cached\":%d,\"pinned\":%s,\"gpu\":%s,\"ssd\":%s,\"kv_mib\":%.1f}", c.tokens.size(),
             c.cached, c.pinned ? "true" : "false", gpu ? "true" : "false", ssd ? "true" : "false",
             depth * (double)m.layout().block_bytes() / 1048576.0);
    return "{\"name\":" + jstr(name) + b;
  }
  // A context save finished (or was already cached): register it under its name, pin it, write it to the SSD tier.
  void ctx_finish(const Seq& s, int id) {
    const int depth = (int)s.tokens.size() / KV_BLOCK;
    if (id < 0) id = find_chain(s.tokens, depth);
    std::string why = "stop";
    if (id < 0 || cache.nodes.at(id).snapshot == -1)
      why = "error: no snapshot slot for the context (more snapshots, or fewer pinned contexts)";
    Context c;
    c.tokens = s.tokens;
    c.cached = std::min(s.cached, (int)s.tokens.size());
    const std::string& name = s.req.ctx_name;
    if (why == "stop" && !name.empty()) {
      auto old = contexts.find(name);
      const bool same = old != contexts.end() && old->second.pinned && old->second.node == id;
      bool pinned_now = false;
      if (s.req.ctx_pin && same) {
        c.pinned = true;
        c.node = id;
      } else if (s.req.ctx_pin) {
        int slots = 0;
        long blocks = 0, add = 0;
        for (auto& [k, x] : contexts) slots += x.pinned && !(k == name);
        for (auto& [k, n] : cache.nodes) blocks += n.pin > 0;
        for (int x = id; x >= 0; x = cache.nodes.at(x).parent) add += cache.nodes.at(x).pin == 0;
        if (slots >= pin_max_slots())
          why = "error: pinned context limit reached (" + std::to_string(slots) + " snapshot slots; PIN_MAX_SLOTS)";
        else if (blocks + add > (long)(pin_max_frac * (ek ? ek->max_ext * ek->E : mcap.n_blocks)))
          why = "error: pinned contexts would hold more than PIN_MAX_FRAC of the KV pool";
        else {
          pin_chain(id, 1);
          c.pinned = true;
          c.node = id;
          pinned_now = true;
        }
      }
      // persist "ssd" is acknowledged only once the chain is on the tier (R05): a failed write (quota, I/O) or no tier
      // fails the save, which is rolled back (this pin undone, any earlier context of the name kept); memory stays.
      if (why == "stop" && s.req.ctx_ssd && !spill_chain(id, 1)) {
        why = spill ? "error: SSD write failed (quota or I/O); the context was not saved"
                    : "error: persist ssd needs the SSD tier (SPILL_DIR)";
        if (pinned_now) pin_chain(id, -1);
        c.pinned = false;
        c.node = -1;
      }
      if (why == "stop") {
        if (old != contexts.end() && old->second.pinned && !same && cache.nodes.count(old->second.node))
          pin_chain(old->second.node, -1);
        c.h = tokens_hash(c.tokens, depth);
        contexts[name] = c;
      }
    }
    Event e{s.req.id, {}, true, why, (int)s.tokens.size(), 0, c.cached};
    e.extra = ",\"ctx\":" + ctx_json(name, c);
    emit(e);
  }
  std::string ctx_drop(const std::string& name) {
    auto it = contexts.find(name);
    if (it == contexts.end()) return "error: unknown context";
    Context& c = it->second;
    const int depth = (int)c.tokens.size() / KV_BLOCK;
    if (c.pinned && cache.nodes.count(c.node)) pin_chain(c.node, -1);
    const int id = find_chain(c.tokens, depth);
    const uint64_t h = tokens_hash(c.tokens, depth);
    const bool shared = ssd_shared(h, id, &name, nullptr);  // before drop_chain may erase the node
    if (id >= 0) drop_chain(id);
    if (spill && spill->has(h) && spill->pinned != h && !shared) spill->drop(h);
    contexts.erase(it);
    return "ok";
  }
  // Move a context to the SSD tier and out of memory (unpinned; the next launch or save restores it).
  std::string ctx_offload(const std::string& name) {
    auto it = contexts.find(name);
    if (it == contexts.end()) return "error: unknown context";
    if (!spill) return "error: no SSD tier (SPILL_DIR)";
    Context& c = it->second;
    const int depth = (int)c.tokens.size() / KV_BLOCK;
    const int id = find_chain(c.tokens, depth);
    if (id < 0 || cache.nodes.at(id).snapshot == -1)
      return spill->has(tokens_hash(c.tokens, depth)) ? "ok" : "error: context is neither in memory nor on SSD";
    if (!spill_chain(id, 1)) return "error: SSD write failed (quota or I/O); the context stays in memory";
    if (c.pinned) pin_chain(id, -1);
    c.pinned = false;
    c.node = -1;
    drop_chain(id);
    return "ok";
  }
  // offload: move the session's latest snapshot to the SSD tier and out of memory. It succeeds only if the entry is on
  // the tier; on a failed write the session keeps its memory state (R05). Drop (offload false) deletes the session's
  // entries unless another context or session owns them too (R06).
  std::string session_drop(const std::string& name, bool offload) {
    if (offload && !spill) return "error: no SSD tier (SPILL_DIR)";
    auto it = sessions.find(name);
    if (it == sessions.end()) return offload ? "error: unknown session" : "ok";
    Session& se = it->second;
    const bool live = se.node >= 0 && cache.nodes.count(se.node) && cache.nodes[se.node].sess > 0;
    if (offload) {
      if (live) {
        if (!spill_chain(se.node, 1)) return "error: SSD write failed (quota or I/O); the session stays in memory";
        cache.nodes[se.node].sess--;
        drop_chain(se.node);
      } else if (!se.ssd || !spill->has(se.ssd)) {
        return "error: session is neither in memory nor on SSD";
      }
      se.node = -1;
      return "ok";
    }
    if (live) {
      if (spill)
        if (uint64_t h = node_hash(se.node); spill->has(h) && spill->pinned != h && !ssd_shared(h, se.node, nullptr, &name))
          spill->drop(h);
      cache.nodes[se.node].sess--;
      drop_chain(se.node);
    }
    if (spill && se.ssd && spill->has(se.ssd) && spill->pinned != se.ssd && !ssd_shared(se.ssd, -1, nullptr, &name))
      spill->drop(se.ssd);
    sessions.erase(it);
    return "ok";
  }
  // Memory and cache occupancy for GET /v1/contexts and the benchmarks.
  std::string stats_json() const {
    long trie = 0, trie_only = 0, pinned = 0, sess_snaps = 0;
    for (auto& [id, n] : cache.nodes) {
      trie++;
      trie_only += block_ref[n.block] == 1;
      pinned += n.pin > 0;
      sess_snaps += n.sess > 0 && n.snapshot != -1;
    }
    std::unordered_set<int> act;
    for (auto& r : running) act.insert(r.blocks.begin(), r.blocks.end());
    const double bm = m.layout().block_bytes() / 1048576.0;
    char b[768];
    snprintf(b, sizeof b, "{\"kv_blocks\":%d,\"kv_free\":%zu,\"kv_running\":%zu,\"kv_cached\":%ld,\"kv_cached_only\":%ld,"
             "\"kv_pinned\":%ld,\"block_tokens\":%d,\"block_mib\":%.3f,\"slots\":%d,\"free_slots\":%zu,\"snapshots\":%d,"
             "\"session_snapshots\":%ld,\"sessions\":%zu,\"running\":%zu,\"waiting\":%zu,\"preempted\":%llu",
             mcap.n_blocks, n_free, act.size(), trie, trie_only, pinned, KV_BLOCK, bm, mcap.n_slots, free_slots.size(),
             snapshot_count, sess_snaps, sessions.size(), running.size(), waiting.size(), (unsigned long long)stat_preempted);
    std::string o = b;
    snprintf(b, sizeof b, ",\"spec_sampling\":{\"candidates\":%d,\"rows\":%llu,\"host_rows\":%llu,\"not_speculated\":%llu}",
             mspec.vtop_k, (unsigned long long)stat_spec_sampled_rows, (unsigned long long)stat_spec_host_rows,
             (unsigned long long)stat_spec_refused);
    o += b;
    if (spill) {
      snprintf(b, sizeof b, ",\"ssd\":{\"entries\":%zu,\"gib\":%.2f,\"quota_gib\":%.1f,\"spilled\":%llu,\"restored\":%llu,"
               "\"spill_s\":%.2f,\"restore_s\":%.2f}", spill->entries.size(), spill->used / 1073741824.0,
               spill->quota / 1073741824.0, (unsigned long long)spill->n_spilled, (unsigned long long)spill->n_restored,
               spill->spill_s, spill->restore_s);
      o += b;
    }
    if (ek) o += ",\"elastic\":" + ek->stats_json();
    o += std::string(",\"mongrel_kv\":") + (mongrel_kv_hydrate ? "true" : "false");
    o += ",\"contexts\":[";
    bool first = true;
    for (auto& [k, c] : contexts) { o += (first ? "" : ",") + ctx_json(k, c); first = false; }
    return o + "]}";
  }


  // A processed request's token (Request::processed): the row's logits in float, processed in vLLM's order
  // (lproc::apply), then the same contract as sampling::sample (argmax at temperature 0; min_p cuts below
  // p_max * min_p before top_k/top_p).
  int sample_processed(const uint16_t* lg, Seq& s) {
    const int V = mi.vocab;
    const Request& r = s.req;
    static thread_local std::vector<float> x;
    x.resize(V);
    for (int i = 0; i < V; i++) x[i] = sampling::bf16(lg[i]);
    lproc::apply(x.data(), V, r.proc, s.pst, s.generated, r.stop_ids.data(), (int)r.stop_ids.size());
    if (r.grammar) {  // the grammar's sampler takes bf16: round the processed logits back (nearest even)
      static thread_local std::vector<uint16_t> h;
      h.resize(V);
      for (int i = 0; i < V; i++) {
        uint32_t u;
        memcpy(&u, &x[i], 4);
        h[i] = std::isnan(x[i]) ? 0x7fc0 : (uint16_t)((u + 0x7fff + ((u >> 16) & 1)) >> 16);
      }
      return r.grammar->sample(h.data(), V, r.temperature, r.top_p, r.top_k, s.rng, r.stop_ids);
    }
    return lproc::pick(x.data(), V, r.temperature, r.top_p, r.top_k, r.proc.min_p, s.rng);
  }

  // Logprobs of token t under the raw logits row lg (log-softmax over the whole vocabulary), plus the top n, as JSON
  // members for its token event: ,"lp":[LP,[id,LP,...]]. -inf is written as -9999 (vLLM's convention).
  std::string logprob_json(const uint16_t* lg, int t, int n) const {
    return lproc::logprob_json([lg](int i) { return sampling::bf16(lg[i]); }, mi.vocab, t, n);
  }

  int sample(const uint16_t* lg, Seq& s) {  // src/core/sampling.h: the one contract (top_k 0 = the whole vocabulary)
    const int V = mi.vocab;
    if (s.req.processed()) return sample_processed(lg, s);
    if (s.req.grammar)
      return s.req.grammar->sample(lg, V, s.req.temperature, s.req.top_p, s.req.top_k, s.rng, s.req.stop_ids);
    return sampling::sample(lg, V, s.req.temperature, s.req.top_p, s.req.top_k, s.rng);
  }

  // A failed GPU step ends every running sequence with this reason, so the client is told why (0.7.4, family E2: the
  // stream used to end with a bare "error"). The front end turns an out-of-memory one into a retryable 503.
  static std::string step_error(const std::string& err) { return "error: GPU step failed: " + err.substr(0, 300); }
  void finish(size_t i, const std::string& reason) {
    Seq& s = running[i];
    lazy_unpin(s);
    cap_release(s);  // SNAP_CAPTURE: an unresolved reservation (a failed step) goes back
    if (s.req.prefill_only && reason == "stop") ctx_finish(s, -1);  // a context save: register / pin, then its event
    else {  // "spec": whether the request was admitted to speculative decoding (sampling contract, R03)
      Event ev{s.req.id, {}, true, reason, (int)s.req.prompt.size(), s.generated, s.cached};
      if (!s.req.prefill_only)
        ev.extra = std::string(s.spec_at_submit ? ",\"spec\":1" : ",\"spec\":0") +
                   (s.spec_host_rows ? ",\"spec_host\":" + std::to_string(s.spec_host_rows) : "") +
                   (reason == "stop" && s.stop_tok >= 0 ? ",\"stop_tok\":" + std::to_string(s.stop_tok) : "");
      emit(ev);
    }
    // A turn that ends on a block boundary hands its slot to the trie as the snapshot there (no copy): the next turn
    // resumes at the end of this one's output. Only when every computed position holds a delivered token (a stop token
    // inside an accepted block leaves state past it).
    bool donated = false;
    const bool tail = tail_on(s) && (reason == "stop" || reason == "length") && s.decoding();
    if (s.req.gen_snap && snap_gen > 0 && (reason == "stop" || reason == "length") && s.decoding() && s.computed > 0 &&
        s.computed % KV_BLOCK == 0 && (int)s.tokens.size() == s.computed + 1 && s.slot >= 0) {
      if (tail && s.computed > s.stable_end) stat_tail_refused++;  // SNAP_TAIL: the next prompt leaves the chain before it
      else {
        std::vector<std::pair<int, int>> none;
        donated = snapshot_at(s, s.computed, none, true);
      }
    }
    if (tail) tail_finish(s);
    if (keep_gap > 0 && (reason == "stop" || reason == "length") && s.decoding()) mark_gap(s, s.computed);
    for (int b : s.blocks) unref_block(b);
    if (!donated) free_slots.push_back(s.slot);
    running.erase(running.begin() + i);
  }

  // Emit generated tokens for sequence i, stopping at a stop token or max_tokens. Returns true when finished
  // (the finish reason goes to `why`).
  // rows: each token's logits row (logprobs requests only; may be null otherwise).
  bool deliver(Seq& s, const int* t, int n, std::string& why, const int* rows = nullptr) {
    for (int k = 0; k < n; k++) {
      s.tokens.push_back(t[k]);
      s.generated++;
      if (s.req.tail_trim && !tail_class.empty()) tail_note(s, t[k]);
      stat_x1_tokens++;
      if (std::find(s.req.stop_ids.begin(), s.req.stop_ids.end(), t[k]) != s.req.stop_ids.end()) {
        s.stop_tok = t[k];
        why = "stop";
        return true;
      }
      Event ev{s.req.id, {t[k]}};
      if (s.req.proc.logprobs >= 0 && rows)
        ev.extra = logprob_json(step_res.row_logits(rows[k]), t[k], s.req.proc.logprobs);
      emit(ev);
      s.pst.note(s.req.proc, t[k]);
      if (s.generated >= s.req.max_tokens) { why = "length"; return true; }
    }
    return false;
  }

  // Decode snapshots: a sequence whose last committed step ended on a boundary snapshots at the next step's start.
  void note_gen_snap(Seq& s) {
    if (s.req.gen_snap && snap_gen > 0 && s.decoding() && s.computed % KV_BLOCK == 0 &&
        (s.computed % snap_gen == 0 || s.computed - s.last_snap >= snap_gen / 2))
      s.snap_due = true;
  }

  // Lookahead (X1 stage 3). May the next step be submitted now, before the flight (if any) is read? Only when every
  // running sequence is a greedy decoder whose rows need nothing from the host, nothing waits for admission, and the
  // row the step would compute is not the first of a KV block: block boundaries (allocation, decode snapshots, the
  // end-of-turn slot donation) are always taken with nothing in flight, so a sequence that stops on the flight's pick
  // never has a snapshot point behind the extra row the lookahead step computed for it.
  bool look_ok() const {
    if (!look || !waiting.empty() || running.empty() || (int)running.size() > mcap.max_seqs) return false;
    if (flight.live && flight.ids.size() != running.size()) return false;
    for (size_t j = 0; j < running.size(); j++) {
      const Seq& s = running[j];
      if (flight.live && flight.ids[j] != s.req.id) return false;
      if (!s.decoding() || (int)s.tokens.size() != s.computed + 1 || s.snap_due || s.req.prefill_only || !pick_ok(s.req) ||
          s.req.proc.logprobs >= 0 || !s.ext_idx.empty() || !s.req.mrope.empty())
        return false;
      const int p = s.computed + (flight.live ? 1 : 0);  // the position the next step computes for s
      if (p % KV_BLOCK == 0 || p / KV_BLOCK >= (int)s.blocks.size()) return false;
      if (s.generated + (flight.live ? 2 : 1) > s.req.max_tokens) return false;  // its pick would be past max_tokens
    }
    return true;
  }
  // Wait for a flight and commit its picks: one token per running sequence. `next`: a step already submitted behind
  // it (each sequence's next row); when a sequence finishes on this flight's pick, `next` is waited for too, the
  // finished sequences' rows in it are dropped and the others' picks committed. Returns false when the step failed
  // (every sequence finished with an error).
  bool commit_flight(Flight& f, Flight* next) {
    f.rec->wait();
    ops::StepTimes tm;
    const bool timed = x1prof.every > 0 && running.size() == 1 && f.rec->times(tm);
    std::string err = f.rec->error();
    f.live = false;
    if (!err.empty() && next) { next->rec->wait(); next->rec->error(); next->live = false; }
    if (!err.empty()) {
      fprintf(stderr, "step failed: %s\n", err.c_str());
      for (int i = (int)running.size() - 1; i >= 0; i--) finish(i, step_error(err));
      return false;
    }
    const int n = (int)running.size();
    std::vector<std::string> why(n);
    std::vector<char> fin(n, 0);
    bool any = false;
    const int* pk = m.picks(f.ring);
    for (int j = 0; j < n; j++) {
      Seq& s = running[j];
      const int t = pk[j];
      s.computed++;
      s.resumed = false;  // fn-look: as the plain path's commit (a no-op today: resumes finish on a plain step)
      s.pick_out = j, s.pick_step = f.step;
      stat_picks++;
      fin[j] = deliver(s, &t, 1, why[j]);
      any |= fin[j] != 0;
      cap_resolve(s);  // fn-look: parity with the plain path (SNAP_CAPTURE slots exist only for verify blocks)
      if (!fin[j]) note_gen_snap(s);
    }
    if (timed) {
      const auto now = std::chrono::steady_clock::now();
      if (x1prof.last_ok) {
        typedef X1Prof P;
        x1prof.v[P::PERIOD].push_back(std::chrono::duration<double, std::milli>(now - x1prof.last_ret).count());
        x1prof.v[P::BUSY].push_back(tm.busy * 1e3), x1prof.v[P::SPAN].push_back((tm.gpu1 - tm.gpu0) * 1e3);
        x1prof.v[P::ENC].push_back((tm.submit - tm.begin) * 1e3), x1prof.v[P::SUBS].push_back(tm.subs);
        for (int i : {P::GAP, P::PLAN, P::S2G, P::WAKE, P::POST}) x1prof.v[i].push_back(0);  // not separable: they overlap the GPU
        x1prof.v[P::TOK].push_back(1);
        if ((int)x1prof.v[0].size() >= x1prof.every) x1prof.report("lookahead");
      }
      x1prof.last_ret = now, x1prof.last_ok = true;
    }
    if (any && next) {  // a sequence finished: its row in `next` is dropped, the others' rows are committed
      next->rec->wait();
      err = next->rec->error();
      next->live = false;
      stat_drain++;
      if (!err.empty()) {
        fprintf(stderr, "step failed: %s\n", err.c_str());
        for (int i = n - 1; i >= 0; i--) finish(i, fin[i] ? why[i] : step_error(err));
        return false;
      }
      const int* pn = m.picks(next->ring);
      for (int j = 0; j < n; j++) {
        if (fin[j]) continue;
        Seq& s = running[j];
        const int t = pn[j];
        s.computed++;
        s.resumed = false;
        s.pick_out = j, s.pick_step = next->step;
        stat_picks++;
        fin[j] = deliver(s, &t, 1, why[j]);
        cap_resolve(s);
        if (!fin[j]) note_gen_snap(s);
      }
    }
    for (int i = n - 1; i >= 0; i--)
      if (fin[i]) finish(i, why[i]);
    return true;
  }
  // Wait for the step in flight and commit it: afterwards every sequence is in the state the plain path expects (its
  // staged token known to the host). Called before anything but a lookahead step touches the running set.
  void drain() {
    if (!flight.live) return;
    stat_drain++;
    commit_flight(flight, nullptr);
    flight.rec.reset();
  }
  // One lookahead step: record and submit the next row of every running sequence (fed from the flight's picks, or from
  // the host-known staged token when nothing is in flight), then wait for and commit the flight.
  bool look_step() {
    const bool blind = flight.live;
    const int n = (int)running.size();
    std::vector<core::SeqStep> work;
    look_tok.resize(n);
    Flight next;
    for (int j = 0; j < n; j++) {
      Seq& s = running[j];
      const int p = s.computed + (blind ? 1 : 0);
      look_tok[j] = {p >= 2 ? s.tokens[p - 2] : 0, p >= 1 ? s.tokens[p - 1] : 0, blind ? 0 : s.tokens[p]};
      core::SeqStep sw{s.slot, &s.blocks, p, &look_tok[j][2], 1, false};
      sw.rope_delta = s.req.rope_delta;
      sw.feed = blind ? j : (s.pick_out >= 0 && s.pick_step == step_no ? s.pick_out : -1);
      work.push_back(sw);
      next.ids.push_back(s.req.id);
    }
    step_host.assign(work);
    step_no++;
    pick_cur ^= 1;
    look_stage ^= 1;
    step_host.pick = pick_cur;
    step_host.stage = look_stage;
    step_host.blind = blind;
    StepHooks& hk = m.hooks();
    const int saved_split = hk.split();
    hk.set_split(0);  // one submission: the host's recording overlaps the flight, and error() stays per step
    hk.set_no_split(false);
    const int T = m.set_batch(step_host);
    next.rec = be.begin_step();
    m.encode_step(*next.rec, T, n);
    next.rec->submit();
    hk.set_split(saved_split);
    next.ring = pick_cur, next.step = step_no, next.live = true;
    stat_look++;
    if (flight.live && !commit_flight(flight, &next)) return true;
    flight = std::move(next);  // not live any more when commit_flight drained it
    return true;
  }

  // One engine step. Returns false when there was nothing to do.
  bool step() {
    if (spill && spill->async)  // SPILL_ASYNC: blocks the writer has finished with (before a lookahead step too)
      async_unpin(false);
    if (ek) { ek_now = kvl::now_s(); ek_tick(); }  // elastic KV: publish, retry a want, give back what others want
    if (look) {
      if (look_ok()) return look_step();
      drain();
    }
    const auto x1_in = std::chrono::steady_clock::now();
    std::vector<std::pair<int, int>> restores, snaps, gsnaps;
    std::vector<int> zeros;
    // Decode snapshots due from the last step: the slots still hold the state at that boundary; copied in this step's
    // first blit, before anything computes.
    for (auto& r : running)
      if (r.snap_due) {
        r.snap_due = false;
        if (r.computed % KV_BLOCK == 0 && (int)r.tokens.size() == r.computed + 1) {
          snapshot_at(r, r.computed, gsnaps, false, /*opportunistic=*/true);
          r.last_snap = r.computed;
        }
      }
    adm_why = "";
    adm_new = 0;
    h_admit = h_evict = h_spill = 0;
    {
      HostTimer ht(h_admit);
      admit(restores, zeros);
    }
    if (running.empty()) { x1prof.last_ok = false; return false; }
    // Priority also orders the work (PREFILL_PRIORITY, default on): prefill is planned in running order, so a stable
    // sort by priority (highest first) serves an agent's prompt before lower-priority ones that arrived earlier. Within
    // one priority arrival order is kept, so preemption (lowest priority, then newest) picks the same victim.
    if (prefill_priority && running.size() > 1 &&
        std::any_of(running.begin(), running.end(), [&](const Seq& r) { return r.req.priority != running[0].req.priority; }))
      std::stable_sort(running.begin(), running.end(), [](const Seq& a, const Seq& b) { return a.req.priority > b.req.priority; });

    // Plan: decoding sequences first (a draft block of d->block rows for greedy ones, else 1 row), then
    // prefill chunks under the remaining token budget.
    std::vector<core::SeqStep> work;
    int ms_row = 0;  // MID_SNAP: this step's lone prompt snapshots after ms_row of its rows
    std::vector<std::pair<uint64_t, int>> ms_plan;  // MID_SNAP=2: (request id, rows before its point), any step
    std::vector<int> who, counts;
    int budget = step_tokens;
    // PREFILL_STEP (server): while nothing decodes, prefill chunks may fill a larger step (the model's activations are
    // sized for it). Flash-Next reads ~64 GB of expert weights per step whatever its rows, so 8,192-row steps
    // prefill a lone 32k prompt at 4.1k tok/s against 3.6k at 2,048 (2026-11-02 night).
    bool prio = false;  // PREFILL_PRIO: decoders' rows do not come out of the prefill budget
    {
      int ndec = 0;
      bool pf = false;
      for (auto& r : running) { ndec += r.decoding(); pf |= !r.decoding(); }
      if (prefill_step > step_tokens && !ndec) budget = prefill_step;
      if (pf && ndec > 0 && ndec <= prefill_prio) {
        prio = true;
        budget = std::max(step_tokens, prefill_step);
      }
    }
    // Speculation block size by load: a verify row costs a target row of compute, so as more sequences decode
    // together the extra drafts stop paying for themselves. SPEC_BLOCKS="n1:L1,n2:L2,..." overrides.
    int n_dec = 0;
    for (auto& r : running) n_dec += r.decoding() && r.spec_ok;
    cur_ndec = n_dec;
    const auto t_plan = std::chrono::steady_clock::now();
    int L = drafter ? drafter->max_block() : 1;
    int tune_key = -1, tune_i = -1;
    // Wide blocks (8) for up to spec_wide agents; above that the block-5 tuning measured on the Studio (5 rows, or 4
    // when that saves a W4A8 tile) until block 8 is re-tuned under load.
    if (d) L = std::min(L, max_block_for(n_dec));
    if (d && L > 5 && n_dec > spec_wide) L = 5;
    // No neural accelerators (M3/M4): verify rows cost much more there (M3 Ultra, one stream: 5 rows 37 ms, 8 rows 57 ms;
    // spec_test block 5 vs 8: 91.8 vs 83.6 and 86.3 vs 70.5 tok/s), so start at 5; SPEC_AUTO still tries 4/5/8.
    // With SG_TILES a row tile is 8 rows (M3 Max, 2026-11-15, spec_test tok/s at blocks 4/5/8: one stream
    // 43.4/44.9/55.1, two 58.0/49.8/61.9, four 78.6/68.5/67.9, eight 97.4/97.1/77.4): start at 8 for one or two
    // decoders and at 4 above; SPEC_AUTO tries 2/3/4/5/8.
    if (d && sg_policy()) L = std::min(L, n_dec <= 2 ? 8 : 4);
    else if (d && L > 5 && !dc.tensor_units) L = 5;
    if (!dc.tensor_units) tuner.far_every = 4;
    for (auto [n, l] : spec_blocks) if (n_dec > n) L = l;
    if (mtp && spec_blocks.empty()) {  // the drafter's own wide rule (Qwen4-35B-A3B: 2 rows above 2 decoders), else MTP_WIDE
      const int wn = mtp->wide_n >= 0 ? mtp->wide_n : mtp_wide;
      if (wn > 0 && n_dec > wn) L = std::min(L, mtp->wide_n >= 0 ? mtp->wide_L : 3);
    }
    if (mtp) L = std::max(2, std::min(L, mtp->block));
    if (q4_rows) L = std::min(L, q4_rows);
    // Without SPEC_BLOCKS: drop to L-1 when that saves a 32-row W4A8 tile in every linear layer (a tile pass costs
    // ~13-17 ms; the last draft position ~13% of the accepted tokens). 8 agents: 40 -> 32 rows, 16: 80 -> 64.
    // At 16k this took 8 agents 375 -> 406 tok/s total and 16 agents 464 -> 488.
    if (spec_blocks.empty() && d && dc.w4a8 && L == std::min(d->block, 5) && L > 2 && n_dec * L < dc.w4a8_max &&
        (n_dec * L + 31) / 32 > (n_dec * (L - 1) + 31) / 32)
      L--;
    // Token trees (TREE) for up to tree_seqs greedy decoders (DFlash2 only), in place of the tuner's chain block.
    bool any_greedy = false;
    for (auto& r : running) any_greedy |= r.decoding() && r.spec_ok && r.req.temperature <= 0 && r.req.proc.logprobs < 0;
    const bool tree_ok = d && tree_n > 1 && n_dec >= 1 && n_dec <= tree_seqs && any_greedy && mspec.trees;
    int tree_nodes = tree_ok ? tree_n : 0;
    if (tree_nodes) {  // every verify row needs an output row (SpecCaps::max_out): trees only when theirs fit
      int out_rows = 0;
      for (auto& r : running)
        if (r.decoding()) out_rows += !r.spec_ok ? 1 : r.req.temperature <= 0 ? tree_nodes : d->block;
      if (out_rows > mspec.max_out) tree_nodes = 0;
    }
    if (spec_auto && spec_blocks.empty() && d && n_dec > 0 && !tree_nodes) {
      double ctx = 0;
      for (auto& r : running)
        if (r.decoding() && r.spec_ok) ctx += r.computed;
      tune_key = BlockTuner::key(n_dec, ctx / n_dec);
      int maxL = max_block_for(n_dec);
      // SPEC_TUNE_WIDE: blocks up to the verify scratch the server sized, while the pooled draft acceptance is at least
      // SPEC_TUNE_WIDE_Q (12 / 16 pay only near 0.95+; below that their probes and near-tie picks cost round 1)
      if (tuner.mode == 3 && tuner.wide3 && tuner.qbar() >= tuner.wide_q) {
        maxL = d->block;
        while (maxL > 8 && n_dec * (maxL <= 12 ? 12 : 16) > d->max_rows) maxL = maxL > 12 ? 12 : 8;
      }
      tune_i = tuner.choose(tune_key, n_dec, maxL, L);
      L = std::min(d->block, tuner.cand[tune_i]);
    }
    if (q4_rows) L = std::min(L, q4_rows);
    // Guard: chain blocks within the verify scratch (core::SpecSizing::cap already covers the policy; SPEC_BLOCKS may not)
    if (d && !tree_nodes && n_dec > 0)
      while (L > 2 && n_dec * (L <= 5 ? 5 : L <= 8 ? 8 : L <= 12 ? 12 : 16) > d->max_rows) L--;
    // Token trees for a few greedy decoders (the drafter then drafts its full block for every sequence).
    const bool use_tree = tree_nodes > 1;
    auto tree_for = [&](const Seq& s) {  // logprobs requests verify chains (row k scores committed token k)
      return use_tree && s.spec_ok && s.req.temperature <= 0 && !s.req.grammar && s.req.proc.logprobs < 0;
    };
    // The drafter drafts its whole block and the tree takes what it needs: a tree of n nodes is at most n - 1 deep.
    if (use_tree) L = std::min(d->block, tree_nodes);
    for (auto& r : running) r.cdraft.clear(), r.fill = 0;
    if (mtp && copy_on && (!copy_solo || n_dec == 1)) {  // context-copy chains (src/core/copydraft.h)
      static const int ng = knob::i(KN::COPY_NG);
      // COPY_SAMPLED: copy chains for sampled sequences too. spec_accept_s treats every draft as a point mass (accept d
      // with the target's p(d), else sample p without d), whoever proposed it, and the chain is a function of the
      // committed tokens only, so each row is still drawn from its own p. That p comes from a longer verify block and
      // moves by rounding, as between other block lengths (docs/EXPERIMENTS.md, "Context-copy chains for sampled
      // requests", 4 Dec 2026). Off by default: measured on one machine.
      static const bool copy_sampled = knob::on(KN::COPY_SAMPLED);
      for (auto& r : running) {
        if (!r.decoding() || !r.spec_ok || (r.req.temperature > 0 && !copy_sampled)) continue;
        r.copy.ng = ng;
        int match = 0;
        const int n = r.copy.propose(r.tokens, r.computed, std::min(copy_k, kMaxBlock - 1), r.cdraft, match);
        bool use = copy_on == 1 ? n >= L - 1 : n > L - 1;
        if (use && copy_check)
          use = r.mtp_fold ? r.cdraft[0] == mtp->d1()[r.slot] : match >= copy_trust;
        if (use && copy_on == 1) {  // adaptive: the length with the best expected tokens per ms, or MTP
          const int k = (r.req.temperature > 0 ? copy_pol_s : copy_pol).choose(match, n, L);
          use = k > 0;
          if (use) r.cdraft.resize(k);
        }
        r.cmatch = match;
        if (!use) r.cdraft.clear();
      }
    }
    if (d && copy_df > 0 && L > 2) {  // COPY_DF: DFlash2 context-copy chains (same rows as the chain they replace)
      static const int ng = knob::i(KN::COPY_NG);
      for (auto& r : running) {
        if (!r.decoding() || !r.spec_ok || r.req.temperature > 0 || r.req.grammar || r.req.proc.logprobs >= 0 || tree_for(r)) continue;
        r.copy.ng = ng;
        int match = 0;
        const int n = r.copy.propose(r.tokens, r.computed, L - 1, r.cdraft, match);
        // and only while the copy chain's learnt acceptance at this match length (CopyPolicy buckets, from earlier copy
        // cycles) beats the drafter's recent tokens per cycle at the same rows (quick64, 12 Dec: copy cycles committed
        // 4.0-4.5 tokens against the chain's ~4.2, so a fixed match rule alone was a coin toss on agent turns)
        if (n < L - 1 || match < copy_df || copy_pol.choose(match, L - 1, L) <= 0) r.cdraft.clear();
        r.cmatch = match;
      }
    }
    auto rows_for = [&](const Seq& s) {
      int r = tree_for(s) ? tree_nodes : s.spec_ok ? (s.cdraft.empty() ? L + s.fill : 1 + (int)s.cdraft.size()) : 1;
      // land on the next decode snapshot boundary (a tree commits up to kMaxBlock tokens: a chain of `need` rows then)
      if (d && s.spec_ok && s.cdraft.empty())
        if (const int need = gen_need(s); need > 0 && need < (tree_for(s) ? kMaxBlock : r)) r = tree_for(s) ? std::min(need, L) : need;
      return r;
    };
    if (mtp) {  // every verify row needs an output row (SpecCaps::max_out): drop the longest copy chains until they fit
      int out_rows = 0;
      for (auto& r : running) if (r.decoding()) out_rows += r.spec_ok ? rows_for(r) : 1;
      while (out_rows > mspec.max_out) {
        Seq* lg = nullptr;
        for (auto& r : running) if (!r.cdraft.empty() && (!lg || r.cdraft.size() > lg->cdraft.size())) lg = &r;
        if (!lg) break;
        out_rows -= (int)lg->cdraft.size() + 1 - L;
        lg->cdraft.clear();
      }
    }
    // SPEC_FILL: on a decode-only chain step the spare rows of the last GEMM row tile become extra verify rows.
    if (spec_fill > 0 && d && !use_tree && n_dec > 0) {
      int T0 = 0;
      bool pure = true;
      for (auto& r : running) {
        pure &= r.decoding();
        T0 += rows_for(r);
      }
      auto inst = [](int l) { return l <= 5 ? 5 : l <= 8 ? 8 : l <= 12 ? 12 : 16; };  // draft_attn's row instance
      int lcap = std::max(inst(L), spec_fill);
      if (n_dec * inst(lcap) > d->max_rows) lcap = inst(L);  // the drafter's scratch holds an instance per sequence
      lcap = std::min(lcap, d->block);
      int spare = pure ? std::min({dc.fill_rows(T0), mcap.max_tokens, mspec.max_out, mspec.tape_rows}) - T0 : 0;
      std::vector<Seq*> el;
      if (spare > 0)
        for (auto& r : running)
          if (r.spec_ok && rows_for(r) == L && r.cdraft.empty()) el.push_back(&r);
      if (spec_fill_prio) std::stable_sort(el.begin(), el.end(), [](const Seq* a, const Seq* b) { return a->acc > b->acc; });
      for (bool any = true; any && spare > 0;) {
        any = false;
        for (Seq* r : el) {
          const int need = gen_need(*r);  // rows that can still commit: the output allowance, the block table, a snapshot
          const int cap = std::min({lcap, r->req.max_tokens - r->generated, (mcap.max_blocks - 1) * KV_BLOCK - r->computed,
                                    need > 0 ? need : lcap});
          if (spare > 0 && L + r->fill < cap) r->fill++, spare--, any = true;
        }
      }
    }
    if (!prio)
      for (size_t i = 0; i < running.size(); i++)
        if (running[i].decoding()) budget -= rows_for(running[i]);
    // pf082m (22 Dec, IDEAS #167): PREFILL_MIN may not raise a step past the prompt budget the model was sized for
    // (max(step_tokens, PREFILL_STEP); the server adds max_running x 16 rows for decoders on top), or a user value
    // could plan a step larger than the activations. At the default (0) and at any value up to that bound: unchanged.
    if (prefill_min > 0) budget = std::max(budget, std::min(prefill_min, std::max(step_tokens, prefill_step)));
    // ROW_CLASS: with decoders and prompts both present, alternate a decode-only step with a step of ONE prompt's chunk
    // (the first prefilling sequence in running order), cut with the budget it has when nothing decodes (the alone cut)
    bool cls_dec = false, cls_pf = false;
    int cls_seq = -1;
    if (row_class) {
      bool any_dec = false;
      for (size_t i = 0; i < running.size(); i++) {
        any_dec |= running[i].decoding();
        if (cls_seq < 0 && !running[i].decoding() && running[i].prefilling()) cls_seq = (int)i;
      }
      if (any_dec && cls_seq >= 0) { cls_turn = !cls_turn; cls_dec = cls_turn; cls_pf = !cls_turn; }
      else if (cls_seq >= 0) cls_pf = true;
      if (cls_pf) budget = prefill_step > step_tokens ? prefill_step : step_tokens;
    }
    // Short prompts first (PREFILL_SHORT tokens, 0 off; agent-contexts prototype): in arrival order a few long prefills
    // took every step's budget and short agents admitted beside them waited for all of it (agent scenario e: helpers'
    // first token ~100 s behind three 16k researchers). Prefills with at most PREFILL_SHORT tokens left get first claim
    // on the budget; long ones take what remains, so they are delayed by at most the short work actually present.
    auto chunk_want = [&](const Seq& r) {
      int w = (int)r.tokens.size() - r.computed;
      if (r.next_snap() > r.computed) w = std::min(w, r.next_snap() - r.computed);
      return w;
    };
    int short_left = 0;
    if (prefill_short > 0)
      for (auto& r : running)
        if (!r.decoding() && r.prefilling() && (int)r.tokens.size() - r.computed <= prefill_short) short_left += chunk_want(r);
    if (cls_pf) short_left = 0;  // ROW_CLASS: the lone prompt's cut
    for (size_t i = 0; i < running.size(); i++) {
      Seq& s = running[i];
      int n, ms_cand = 0;
      bool spec = false;
      if (cls_dec && !s.decoding()) continue;  // ROW_CLASS
      if (cls_pf && (s.decoding() || (int)i != cls_seq)) continue;
      if (!s.decoding()) {
        if (budget <= 0) continue;
        const bool sh = !cls_pf && prefill_short > 0 && (int)s.tokens.size() - s.computed <= prefill_short;
        // long ones keep >= 1/4. short_left never goes below 0 (below): a MID_SNAP run-on takes a short prompt past the
        // chunk it was counted for, and a negative short_left once gave the next long prompt MORE than the budget
        // (avail > budget: a 2,138-row step on a 2,112-row model, then the mid-step snapshot's abort; 30 Nov 2026).
        const int avail = std::min(budget, sh ? budget : budget - std::min(short_left, budget * 3 / 4));
        if (avail <= 0) continue;
        n = std::min(avail, chunk_want(s));
        if (mid_snap == 1 && (running.size() == 1 || cls_pf) && !mtp && (!drafter || d) && s.pend.empty() && s.snap_pts.size() == 1 &&
            n == s.next_snap() - s.computed && n >= 3) {
          const int rest = (int)s.tokens.size() - s.computed;
          if (rest > n && rest <= avail && m.mid_snap_ok(rest)) ms_cand = n, n = rest;
        }
        // MID_SNAP=2 (midsnap lane): the same for any prefill in any step (beside decoders and other prefills, MTP
        // models too): a chunk whose prompt-end snapshot point is its last one runs on to the prompt's end and the
        // model writes the state at the point mid-step, so the 16-47 rows after it share this step instead of paying a
        // step of their own. rows: the step's rows planned so far plus this chunk (a lower bound on T).
        if (mid_snap >= 2 && s.pend.empty() && s.snap_pts.size() == 1 && n == s.next_snap() - s.computed && n >= 3) {
          const int rest = (int)s.tokens.size() - s.computed;
          int planned = rest;
          for (int c : counts) planned += c;
          if (rest > n && rest <= avail && m.mid_snap_ok(planned, rest, n)) ms_cand = n, n = rest;
        }
        budget -= n;
        if (sh) short_left = std::max(0, short_left - n);
      } else {
        spec = s.spec_ok && !(mtp && mtp->max_dec > 0 && n_dec > mtp->max_dec);  // MtpDrafter::max_dec
        n = spec ? rows_for(s) : 1;
        if (!spec) s.cdraft.clear();
        // A verify block must stay inside the block table (Codex review R02): near the end, decode one row.
        if (spec && s.computed + n > (mcap.max_blocks - 1) * KV_BLOCK) { n = 1; spec = false; s.cdraft.clear(); }
      }
      // Make sure the KV blocks cover the new positions.
      int need = (s.computed + n + KV_BLOCK - 1) / KV_BLOCK;
      if (need > mcap.max_blocks) {  // cannot happen after the admission and width checks; never write past the table
        finish(i, "error: context too long");
        i--;
        continue;
      }
      bool ok = true;
      while ((int)s.blocks.size() < need) {
        int b = alloc_block(next_block_hint(s.blocks));
        if (b < 0 && running.size() > i + 1) {  // out of blocks: preempt the newest sequence not yet planned
          preempt(victim(i));
          continue;
        }
        if (b < 0) { ok = false; break; }
        s.blocks.push_back(b);
      }
      if (!ok && running.size() == 1) {  // alone, and evicting the whole prefix cache did not make room
        finish(i, "error: KV pool exhausted");
        break;
      }
      if (!ok) { if (s.decoding()) budget += n; continue; }
      if (spec) s.tokens.resize(s.computed + n, 0);  // the staged token, then placeholders the drafter fills
      if (spec && !s.cdraft.empty()) std::copy(s.cdraft.begin(), s.cdraft.end(), s.tokens.begin() + s.computed + 1);
      who.push_back((int)i);
      counts.push_back(n);
      core::SeqStep sw{s.slot, &s.blocks, s.computed, s.tokens.data() + s.computed, n, spec};
      sw.tree = spec && tree_for(s) && n == tree_nodes && !(gen_need(s) > 0 && gen_need(s) < kMaxBlock);
      if (spec && s.req.temperature > 0) {
        sw.temp = s.req.temperature;
        sw.top_p = s.req.top_p;
        // truncation opt-in: the K candidates stand in for "no limit" (or a larger top_k)
        sw.top_k = s.req.spec_truncate && (s.req.top_k <= 0 || s.req.top_k > mspec.vtop_k) ? mspec.vtop_k : s.req.top_k;
        sw.seed = (uint32_t)s.rng();
      }
      sw.mrope = s.req.mrope.data();
      sw.mrope_len = (int)s.req.mrope.size() / 3;
      sw.rope_delta = s.req.rope_delta;
      sw.emb = s.req.embeds.data();
      sw.ext_idx = s.ext_idx.data();
      sw.ext_len = (int)s.ext_idx.size();
      // The staged token of a lone decode row is the previous step's pick: the model reads it from the ring.
      if (picks && !spec && n == 1 && s.decoding() && s.pick_out >= 0 && s.pick_step == step_no) sw.feed = s.pick_out;
      work.push_back(sw);
      if (ms_cand && mid_snap >= 2) ms_plan.push_back({s.req.id, ms_cand});
      else if (ms_cand) ms_row = ms_cand;
    }
    if (work.empty()) { x1prof.last_ok = false; return false; }
    // Verify blocks first: the GDN tapes hold only the first rows of a step (Qwen35::enable_spec). Rows are
    // independent of their position in the step, so this changes no output.
    if ((d || mtp) && mspec.tape_rows < mcap.max_tokens) {  // mtp: MTP_TAPES (q4opt)
      std::vector<size_t> ord(work.size());
      for (size_t j = 0; j < ord.size(); j++) ord[j] = j;
      std::stable_partition(ord.begin(), ord.end(), [&](size_t j) { return work[j].spec; });
      std::vector<core::SeqStep> w2;
      std::vector<int> who2, counts2;
      for (size_t j : ord) { w2.push_back(work[j]); who2.push_back(who[j]); counts2.push_back(counts[j]); }
      work.swap(w2);
      who.swap(who2);
      counts.swap(counts2);
    }

    step_host.assign(work);  // core::StepHost, uploaded into the model's device tables
    step_no++;
    if (picks) {  // this step writes the other ring entry when a row will take its pick, or a row is fed from the last
      bool want = false;
      for (size_t j = 0; j < who.size(); j++) {
        const Seq& s = running[who[j]];
        want |= work[j].feed >= 0;
        want |= !work[j].spec && s.computed + counts[j] == (int)s.tokens.size() && !s.req.prefill_only && pick_ok(s.req);
      }
      pick_cur ^= 1;
      if (want) step_host.pick = pick_cur;
    }
    int T = m.set_batch(step_host);
    int ms_dst = -1;  // MID_SNAP: the snapshot slot written mid-step, rows before the point ms_row
    // A planned mid-step point is re-checked against the step's final rows T (planning saw a lower bound): the backend
    // may refuse a T it cannot hold (Qwen35: T <= max_tokens). Refused, the point is dropped with a log line (the prefix
    // cache just lacks that snapshot; the step's outputs are unchanged) instead of the backend aborting the engine.
    auto ms_refused = [&](const Seq& s, int row, int rows) {
      static int logged = 0;
      if (logged++ < 8)
        fprintf(stderr, "step: mid-step snapshot dropped (request %llu, row %d of %d, step rows %d): the model refused the point\n",
                (unsigned long long)s.req.id, row, rows, T);
      stat_ms_dropped++;
    };
    if (ms_row > 0 && !m.mid_snap_ok(T)) {
      Seq& s = running[who[0]];
      s.snap_pts.erase(s.snap_pts.begin());
      ms_refused(s, ms_row, counts[0]);
      ms_row = 0;
    }
    if (ms_row > 0) {
      if (work.size() != 1) { fprintf(stderr, "step: mid-step snapshot beside other sequences\n"); abort(); }
      Seq& s = running[who[0]];
      s.snap_pts.erase(s.snap_pts.begin());
      std::vector<std::pair<int, int>> ms;
      snapshot_at(s, s.computed + ms_row, ms);  // trie entry now; no slot when an identical prefix has one
      if (!ms.empty()) {
        ms_dst = ms[0].second;
        m.set_mid_snap(s.slot, ms_row, ms_dst);
      }
    }
    // MID_SNAP=2: each planned point gets its trie entry now and, unless an identical prefix already holds a snapshot,
    // a slot the model writes mid-step (j: the sequence's index in this step's StepHost, after the reordering above).
    std::vector<Model::MidSnap> mss;
    for (auto [id, row] : ms_plan) {
      size_t j = 0;
      while (j < who.size() && running[who[j]].req.id != id) j++;
      if (j == who.size() || work[j].spec || counts[j] <= row) { fprintf(stderr, "step: mid-step snapshot lost its sequence\n"); abort(); }
      Seq& s = running[who[j]];
      s.snap_pts.erase(s.snap_pts.begin());
      if (!m.mid_snap_ok(T, counts[j], row)) { ms_refused(s, row, counts[j]); continue; }
      const int sa = s.computed + row;
      std::vector<std::pair<int, int>> ms;
      snapshot_at(s, sa, ms);
      if (keep_pe && sa == s.pe_pos) mark_pe(s, sa);  // as take_snapshots does for a point that ends a step
      if (!ms.empty()) mss.push_back({(int)j, row, ms[0].second});
    }
    if (!mss.empty()) m.set_mid_snaps(mss.data(), (int)mss.size());
    int n_tree = 0;  // token-tree sequences in this step
    for (auto& w : work) n_tree += w.tree;
    // SNAP_CAPTURE: arm a replay snapshot for each greedy chain whose block may commit across its next block boundary
    if (snap_capture && d && snap_gen > 0 && m.replay_snap_ok())
      for (size_t j = 0; j < work.size(); j++) {
        Seq& s = running[who[j]];
        if (!work[j].spec || !s.req.gen_snap || s.req.temperature > 0 || s.req.grammar || s.req.no_cache) continue;
        const int b = (s.computed / KV_BLOCK + 1) * KV_BLOCK, k = b - s.computed;
        if (k >= work[j].n || b - s.last_snap < cap_gap) continue;  // a block ending on b: SNAP_GEN's snap_due (cap_gap)
        static const int cap_shift0 = knob::i(KN::SNAP_CAPTURE_SHIFT);
        if (k + cap_shift0 < 1) continue;  // the negative control needs a row to store after
        if (free_slots.empty() && !evict(0, 1, -1, /*opportunistic=*/true)) { stat_cap_noslot++; continue; }
        if (free_slots.empty()) { stat_cap_noslot++; continue; }
        s.cap_slot = free_slots.back();
        free_slots.pop_back();
        s.cap_at = b;
        static const int cap_shift = knob::i(KN::SNAP_CAPTURE_SHIFT);  // negative control only
        m.set_replay_snap((int)j, k + cap_shift, s.cap_slot);
        stat_cap_armed++;
      }
    StepHooks& hk = m.hooks();
    if (debug) {
      fprintf(stderr, "step: T=%d S=%zu restores=%zu zeros=%zu", T, work.size(), restores.size(), zeros.size());
      if (ms_row > 0) fprintf(stderr, " mid-snap@%d->%d", ms_row, ms_dst);
      for (auto& x : mss) fprintf(stderr, " mid-snap[%d]@%d->%d", x.seq, x.row, x.dst);
      fprintf(stderr, " |");
      for (size_t j = 0; j < work.size(); j++)
        fprintf(stderr, " [id%llu pos%d n%d%s]", (unsigned long long)running[who[j]].req.id, work[j].pos0, work[j].n,
                work[j].spec ? " spec" : "");
      fprintf(stderr, "\n");
    }
    // INFERD_DEBUG=adm: this step's shape while anything prefills or waits (printed with its time after the wait)
    char adm_line[320] = "";
    if (adm_log) {
      int nd = 0, vr = 0, np = 0, pr = 0, cmin = 1 << 30, cmax = 0;
      for (size_t j = 0; j < work.size(); j++) {
        if (running[who[j]].decoding()) { nd++; vr += work[j].n; }
        else { np++; pr += work[j].n; cmin = std::min(cmin, work[j].n); cmax = std::max(cmax, work[j].n); }
      }
      int npf = 0;
      for (auto& r : running) npf += !r.decoding();
      if (np || !waiting.empty() || adm_new)
        snprintf(adm_line, sizeof adm_line, "adm: T=%d dec %d seqs %d rows | pf %d seqs %d rows (chunk %d..%d) | "
                 "running %zu (prefilling %d) waiting %zu new %d%s%s | prio %d budget %d restores %zu",
                 T, nd, vr, np, pr, np ? cmin : 0, cmax, running.size(), npf, waiting.size(), adm_new,
                 *adm_why ? " why " : "", adm_why, (int)prio, budget, restores.size());
      if (adm_line[0] && !mss.empty())  // MID_SNAP=2: points written mid-step this step
        snprintf(adm_line + strlen(adm_line), sizeof adm_line - strlen(adm_line), " mid-snaps %zu", mss.size());
    }
    // X1_PROF: this step is one decoding sequence alone (no admission work, no prefill rows).
    const bool x1_lone = x1prof.every > 0 && work.size() == 1 && running.size() == 1 && running[who[0]].decoding() &&
                         restores.empty() && zeros.empty() && gsnaps.empty();
    const auto x1_rec = std::chrono::steady_clock::now();
    std::unique_ptr<ops::StepRecorder> rp = be.begin_step();
    ops::StepRecorder& rec = *rp;
    std::vector<int> dblk(who.size(), -1);   // tree steps: each sequence's block index in the drafter's rows
    if (!restores.empty() || !zeros.empty() || !gsnaps.empty() || !cap_dcopy.empty()) {  // one copy pass, before anything computes
      for (auto [src, dst] : cap_dcopy) drafter->copy_slot(rec, src, dst);  // SNAP_CAPTURE: drafter rings (first: src may be reused below)
      for (auto [src, dst] : gsnaps) { m.copy_slot(rec, src, dst); if (drafter) drafter->copy_slot(rec, src, dst); }
      for (auto [src, dst] : restores) { m.copy_slot(rec, src, dst); if (drafter) drafter->copy_slot(rec, src, dst); }
      for (int z : zeros) { m.zero_slot(rec, z); if (drafter) drafter->zero_slot(rec, z); }
      rec.end_pass();
    }
    cap_dcopy.clear();
    if (d) {
      // Drafter: enter last step's committed rows into its context, then draft every greedy decoding sequence.
      std::vector<spec::CtxRow> ctx;
      std::vector<spec::BlockSeq> blocks;
      for (size_t j = 0; j < who.size(); j++) {
        Seq& s = running[who[j]];
        ctx.insert(ctx.end(), s.pend.begin(), s.pend.end());
        s.pend.clear();
        if (work[j].spec && !s.cdraft.empty()) continue;  // COPY_DF: the copy chain is already in the verify rows
        if (work[j].spec) dblk[j] = (int)blocks.size();
        if (work[j].spec)  // the last field: rows to draft (SPEC_FILL sequences verify more than L)
          blocks.push_back({s.slot, s.computed, s.tokens[s.computed], step_host.seq_row0[j], work[j].tree, work[j].n,
                            work[j].tree ? 0 : std::max(L, work[j].n)});
      }
      d->encode_context(rec, ctx, 0);  // one compute pass: context, blocks, GPU trees
      d->encode_block(rec, blocks, L);
      if (n_tree && tree_gpu) {
        std::vector<std::array<int, 4>> ts;
        for (size_t j = 0; j < who.size(); j++)
          if (work[j].tree) ts.push_back({dblk[j] * L, step_host.seq_row0[j], work[j].pos0, work[j].n});
        d->encode_tree(rec, ts, tree_params, L);
      }
      {  // the drafts are in the verify rows now: the model's host-derived inputs for them (Qwen4 PLE n-gram ids)
        std::vector<std::array<int, 2>> h2;
        int maxn = 1;
        for (size_t j = 0; j < who.size(); j++) {
          const Seq& s = running[who[j]];
          const int p0 = work[j].pos0;
          h2.push_back({p0 >= 1 ? s.tokens[p0 - 1] : 0, p0 >= 2 ? s.tokens[p0 - 2] : 0});
          maxn = std::max(maxn, counts[j]);
        }
        m.drafts_written(rec, h2, maxn);
      }
      rec.end_pass();
      const bool host_tree = n_tree && !tree_gpu;
      if (hk.split() || host_tree) rec.flush();  // draft on the GPU while the target step is encoded (host trees wait on it)
    }
    bool any_spec = false;
    // Tree steps keep the verify in one command buffer, committed only once the trees are in its input rows.
    const int saved_split = hk.split();
    if (n_tree && !tree_gpu) hk.set_split(0);
    if (mtp) {
      // MTP head: draft L - 1 tokens per speculated sequence into its verify rows, then the PLE n-gram ids of those
      // rows from the drafts. Context rows' next tokens: the prompt's for prefill rows (the GPU fills verify rows').
      std::vector<MtpDrafter::DraftSeq> ds;
      std::vector<std::array<int, 2>> h2;
      int maxn = 1;
      bool folded = mtp->fold;
      last_prompt.assign(who.size(), 0);
      for (size_t j = 0; j < who.size(); j++) {
        Seq& s = running[who[j]];
        const int r0 = step_host.seq_row0[j], p0 = work[j].pos0;
        if (work[j].spec && s.cdraft.empty()) ds.push_back({s.slot, &s.blocks, s.computed, s.tokens[s.computed], r0});
        if (work[j].spec && s.cdraft.empty()) folded &= s.mtp_fold;
        last_prompt[j] = !work[j].spec && s.computed + counts[j] == (int)s.tokens.size() && s.req.temperature <= 0;
        any_spec |= work[j].spec;
        maxn = std::max(maxn, counts[j]);
        h2.push_back({p0 >= 1 ? s.tokens[p0 - 1] : 0, p0 >= 2 ? s.tokens[p0 - 2] : 0});
        int* next = mtp->next_rows();
        for (int k = 0; k < counts[j]; k++) {
          const int p = p0 + k;
          next[r0 + k] = !work[j].spec && p + 1 < (int)s.tokens.size() ? s.tokens[p + 1] : 0;
        }
      }
      static const bool skip_draft = knob::on(KN::MTP_SKIP_DRAFT);  // test: junk drafts
      if (!skip_draft) mtp->encode_draft(rec, ds, L - 1, folded);  // one compute pass: drafts and n-gram ids
      mtp->ids_fix(rec, h2, maxn, any_spec);
      if (mtp->ids_check) mtp->ids_all(rec, (int)who.size(), maxn);
      rec.end_pass();
      if (any_spec) m.mtp_drafts_written(rec);
      if (hk.split() && any_spec) rec.flush();
    }
    {
      static const bool split_pf = knob::on(KN::FN_SPLIT_PF);
      bool pf = false;
      for (auto& w : work) pf |= !w.spec && w.n > 1;
      hk.set_no_split(pf && !split_pf);
    }
    if (const int n_out = m.result(T, (int)work.size()).n_out; n_out > mspec.max_out) {  // would write logits past their buffer (see the server's enable_spec)
      fprintf(stderr, "step: %d output rows > %d\n", n_out, mspec.max_out);
      abort();
    }
    // Host-built trees: wait for the drafter, build each tree and write it into the target's input rows.
    auto install_trees = [&] {
      rec.wait_flushed();  // host point: the drafter's flushed work
      for (size_t j = 0; j < who.size(); j++) {
        if (!work[j].tree) continue;
        Seq& s = running[who[j]];
        const int r = dblk[j];
        const DraftOut o = d->draft_out(r * L, L);
        Tree t;
        build_tree(o, s.tokens[s.computed], tree_params, t);
        m.set_tree((int)j, s.computed, t);
      }
    };
    // A step that takes the Neural Engine split runs while it is encoded, so its trees go in first. Installed after
    // encode_step as below, the tree rows of a lone decoder that shared a split step with another sequence's prompt
    // chunk were verified as the previous step's tokens, and tree_accept then committed wrong tokens (an end of turn
    // after 2-3 tokens on the M4 Pro and M6, repeated tokens on an M3 Max; found 2026-11-15).
    const bool host_trees = n_tree && !tree_gpu;
    const bool trees_first = host_trees && hk.ane_rows(T);
    if (trees_first) install_trees();
    m.encode_step(rec, T, (int)work.size());
    static const int ctx_skip_k = knob::i(KN::MTP_CTX_SKIP);
    // MTP_CTX_SKIP=3: every sequence of the step is a prompt chunk that stops short of its prompt's end, so no draft or
    // fold reads this step's MTP rows soon (the prompt's last chunk still runs the context pass and the fold)
    auto mid_prompt_step = [&] {
      for (size_t j = 0; j < who.size(); j++) {
        const Seq& s = running[who[j]];
        if (work[j].spec || counts[j] < 2 || s.computed + counts[j] >= (int)s.tokens.size()) return false;
      }
      return !who.empty();
    };
    const bool ctx_skip = mtp && (ctx_skip_k >= 0 ? ctx_skip_k == 1 : mtp->ctx_skip);
    const bool skip_ctx = (ctx_skip && mtp && !any_spec && mtp->max_dec > 0 && cur_ndec > mtp->max_dec && T == (int)work.size()) ||
                          (ctx_skip_k == 2 && !any_spec && T > (int)work.size()) ||  // 2: diagnostic (q4opt), prefill steps too
                          (ctx_skip_k == 3 && !any_spec && mid_prompt_step());  // 3 (pf082m): prompt chunks that end no prompt
    if (mtp && !skip_ctx) {
      mtp->encode_context(rec, T, (int)work.size(), any_spec, last_prompt);
      rec.end_pass();
    }
    if (d) {
      // Prefill rows are all committed: enter them into the drafter context now, so snapshots include them.
      std::vector<spec::CtxRow> ctx;
      for (size_t j = 0; j < who.size(); j++) {
        Seq& s = running[who[j]];
        if (!s.spec_ok || work[j].spec) continue;
        int r0 = step_host.seq_row0[j];
        for (int k = 0; k < counts[j]; k++) ctx.push_back({r0 + k, s.computed + k, s.slot});
      }
      if (ms_dst >= 0) {  // MID_SNAP: the snapshot's ring holds the rows before the point (sets 0 and 1: the step's
                          // opening append was empty, planning checked s.pend)
        const size_t k = std::min(ctx.size(), (size_t)ms_row);
        d->encode_context(rec, std::vector<spec::CtxRow>(ctx.begin(), ctx.begin() + k), 0);
        rec.end_pass();
        drafter->copy_slot(rec, running[who[0]].slot, ms_dst);
        rec.end_pass();
        ctx.erase(ctx.begin(), ctx.begin() + k);
      }
      if (!mss.empty()) {  // MID_SNAP=2: each snapshot's ring holds its sequence's rows before the point. Those rows go
                           // in first (set 2: set 0 may hold this step's opening append), the rings are copied, then the rest.
        std::vector<spec::CtxRow> pre, post;
        for (size_t j = 0, at = 0; j < who.size(); j++) {
          Seq& s = running[who[j]];
          if (!s.spec_ok || work[j].spec) continue;
          int cut = 0;
          for (auto& x : mss) if (x.seq == (int)j) cut = x.row;
          for (int k = 0; k < counts[j]; k++, at++) (k < cut ? pre : post).push_back(ctx[at]);
        }
        d->encode_context(rec, pre, 2);
        rec.end_pass();
        for (auto& x : mss) drafter->copy_slot(rec, running[who[x.seq]].slot, x.dst);
        rec.end_pass();
        ctx.swap(post);
      }
      d->encode_context(rec, ctx, 1);
      rec.end_pass();
    }
    // Snapshots are decided after planning: a sequence snapshots when this step ends exactly at its point.
    for (size_t j = 0; j < who.size(); j++) {
      Seq& s = running[who[j]];
      if (work[j].spec) continue;
      s.computed += counts[j];
      take_snapshots(s, snaps);
      s.computed -= counts[j];
    }
    if (!snaps.empty()) {  // one copy pass
      for (auto [src, dst] : snaps) { m.copy_slot(rec, src, dst); if (drafter) drafter->copy_slot(rec, src, dst); }
      rec.end_pass();
    }
    hk.set_split(saved_split);
    if (host_trees && !trees_first) install_trees();
    rec.submit();
    rec.wait();
    const auto x1_wake = std::chrono::steady_clock::now();
    ops::StepTimes x1_t;
    const bool x1_ok = x1_lone && rec.times(x1_t);  // before error(): it clears the step's early submissions
    struct X1Done {  // at every return below
      Scheduler& sc;
      bool ok;
      const ops::StepTimes& t;
      std::chrono::steady_clock::time_point in, rec, wake;
      size_t tok0;
      ~X1Done() {
        const auto now = std::chrono::steady_clock::now();
        auto ms = [](auto d) { return std::chrono::duration<double, std::milli>(d).count(); };
        X1Prof& p = sc.x1prof;
        if (ok && p.last_ok) {
          typedef X1Prof P;
          const double gap = ms(in - p.last_ret), plan = ms(rec - in), post = ms(now - wake);
          const double s2g = (t.gpu0 - t.begin) * 1e3, span = (t.gpu1 - t.gpu0) * 1e3, wk = (t.wake - t.gpu1) * 1e3;
          p.v[P::GAP].push_back(gap), p.v[P::PLAN].push_back(plan), p.v[P::ENC].push_back((t.submit - t.begin) * 1e3);
          p.v[P::S2G].push_back(s2g), p.v[P::SPAN].push_back(span), p.v[P::BUSY].push_back(t.busy * 1e3);
          p.v[P::WAKE].push_back(wk), p.v[P::POST].push_back(post), p.v[P::PERIOD].push_back(ms(now - p.last_ret));
          p.v[P::SUBS].push_back(t.subs), p.v[P::TOK].push_back((double)(sc.stat_x1_tokens - tok0));
          if ((int)p.v[0].size() >= p.every) p.report("lone decoder");
        }
        p.last_ret = now;
        p.last_ok = ok;
      }
    } x1_done{*this, x1_ok, x1_t, x1_in, x1_rec, x1_wake, stat_x1_tokens};
    if (debug) fprintf(stderr, "[%.3f s] ", std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count());
    if (debug)
      fprintf(stderr, "  step %.1f ms since planning (last command buffer GPU %.1f ms)\n",
              std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_plan).count(), rec.gpu_ms());
    if (debug) rec.report_parts(stderr);
    if (adm_log && adm_line[0])
      fprintf(stderr, "[%.3f s] %s | %.1f ms (GPU %.1f) | host: admit %.1f, evict %.1f (spill %.1f) ms\n", std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(),
              adm_line, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_plan).count(), rec.gpu_ms(),
              h_admit, h_evict, h_spill);
    const std::string err = rec.error();  // every submission of the step (empty: none)
    if (!err.empty()) {  // snapshots published this step hold no valid state: drop them (Codex review R01)
      for (int id : pending_snaps)
        if (cache.nodes.count(id) && cache.nodes[id].snapshot >= 0) {
          free_slots.push_back(cache.nodes[id].snapshot);
          cache.nodes[id].snapshot = -1;
          cache.nodes[id].dsnap = 0;
          snapshot_count--;
        }
    }
    if (!err.empty() && stateless) {  // every node is a resume point: drop those this step was writing (and their subtrees)
      std::vector<int> bad(pending_nodes.begin(), pending_nodes.end());
      std::sort(bad.begin(), bad.end(), std::greater<int>());  // children have larger ids than their parents
      for (int id : bad) drop_subtree(id);
    }
    pending_nodes.clear();
    pending_snaps.clear();
    if (!err.empty()) {
      fprintf(stderr, "step failed: %s\n", err.c_str());
      for (int i = (int)running.size() - 1; i >= 0; i--) finish(i, step_error(err));
      return true;
    }

    if (mtp && mtp->ids_check) {  // MTP_IDS_CHECK: the GPU n-gram ids against the host's hash (MtpDrafter::report_ids)
      std::vector<MtpDrafter::IdsRows> rows;
      for (size_t j = 0; j < who.size(); j++) {
        const Seq& s = running[who[j]];
        const int p0 = work[j].pos0;
        rows.push_back({step_host.seq_row0[j], p0, counts[j], p0 >= 2 ? s.tokens[p0 - 2] : 0, p0 >= 1 ? s.tokens[p0 - 1] : 0});
      }
      mtp->report_ids(rows);
    }
    // Commit: speculative blocks keep their accepted prefix plus the bonus token; everything else keeps all rows
    // and samples one token after its last row.
    std::vector<std::pair<int, std::string>> done;
    std::vector<uint64_t> rollback;
    step_res = m.result(T, (int)work.size());
    const core::StepResult& res = step_res;
    for (size_t j = 0; j < who.size(); j++) {
      if (work[j].feed < 0) continue;
      stat_feeds++;
      const Seq& s = running[who[j]];
      const int fed = res.tokens[step_host.seq_row0[j]], host = s.tokens[work[j].pos0];
      if (x1_check && fed != host) { fprintf(stderr, "x1: fed token %d != host token %d (id%llu, position %d)\n", fed, host, (unsigned long long)s.req.id, work[j].pos0); abort(); }
    }
    for (size_t j = 0; j < who.size(); j++) {
      Seq& s = running[who[j]];
      std::string why;
      if (work[j].spec) {
        int c = res.commit[j], r0 = step_host.seq_row0[j];
        const int* tp = res.path ? res.path + j * kMaxBlock : nullptr;
        if (d) for (int k = 0; k < c; k++) s.pend.push_back({r0 + (work[j].tree ? tp[k] : k), s.computed + k, s.slot});
        if (work[j].tree) {
          tree_cycles++;
          tree_committed += c;
          tree_hist[std::min(c, kMaxBlock)]++;
          if (debug && tree_cycles % 64 == 0) {
            fprintf(stderr, "tree: %llu cycles, %.2f tokens per cycle, hist", (unsigned long long)tree_cycles,
                    (double)tree_committed / tree_cycles);
            for (int k = 1; k <= kMaxBlock; k++) if (tree_hist[k]) fprintf(stderr, " %d:%llu", k, (unsigned long long)tree_hist[k]);
            fprintf(stderr, "\n");
          }
        }
        s.mtp_fold = mtp && mtp->fold;
        s.tokens.resize(s.computed + 1);  // drop the placeholders; keep the staged token
        s.computed += c;
        stat_cycles++;
        stat_committed += c;
        if (adm_log) {
          adm_cyc++; adm_tok += c;
          if (!s.cdraft.empty()) { adm_ccyc++; adm_ctok += c; }
          else if (counts[j] > 1 && !work[j].tree) { adm_hist[0][std::min(counts[j], 16)]++; adm_hist[1][std::min(c, 16)]++; }
          if (adm_cyc >= 5000) {  // a window: a 160-agent round is ~15-25k cycles (map windows to rounds by time)
            fprintf(stderr, "[%.3f s] adm-spec: %llu cycles %.2f tok/cycle; copy %llu cycles %.2f tok/cycle; MTP rows/cycle",
                    std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(),
                    (unsigned long long)adm_cyc, (double)adm_tok / adm_cyc, (unsigned long long)adm_ccyc,
                    adm_ccyc ? (double)adm_ctok / adm_ccyc : 0.0);
            for (int k = 0; k <= 16; k++) if (adm_hist[0][k]) fprintf(stderr, " %d:%llu", k, (unsigned long long)adm_hist[0][k]);
            fprintf(stderr, "; MTP committed");
            for (int k = 0; k <= 16; k++) if (adm_hist[1][k]) fprintf(stderr, " %d:%llu", k, (unsigned long long)adm_hist[1][k]);
            fprintf(stderr, "\n");
            adm_cyc = adm_tok = adm_ccyc = adm_ctok = 0;
            memset(adm_hist, 0, sizeof adm_hist);
          }
        }
        const bool dcopy = d && !s.cdraft.empty();  // COPY_DF: not a drafter cycle (tuner, acceptance EMA)
        if (!s.cdraft.empty()) {
          stat_copy_cycles++;
          stat_copy_committed += c;
          (s.req.temperature > 0 ? copy_pol_s : copy_pol).copy_done(s.cmatch, (int)s.cdraft.size(), c);
          s.cdraft.clear();
        } else if (d && copy_df > 0 && counts[j] == L && !work[j].tree && s.req.temperature <= 0) {
          copy_pol.mtp_done(c);  // COPY_DF: the drafter chain's tokens per cycle, the baseline copy chains must beat
        } else if (mtp && counts[j] == L) {
          copy_pol.mtp_done(c);  // every sequence, as before COPY_SAMPLED: the greedy table's MTP baseline is unchanged
          if (s.req.temperature > 0) copy_pol_s.mtp_done(c);
        }
        if (counts[j] > 1 && !work[j].tree && !dcopy) tuner.accepted(counts[j], c);
        if (counts[j] > 1 && !work[j].tree && !dcopy) s.acc += ((float)c / counts[j] - s.acc) / 16;
        if (s.fill > 0 && counts[j] == L + s.fill) {
          stat_fill_cycles++;
          stat_fill_rows += s.fill;
          stat_fill_committed += std::max(0, c - L);
        }
        if (debug) {
          fprintf(stderr, "  id%llu commit %d:", (unsigned long long)s.req.id, c);
          for (int k = 0; k < c; k++) fprintf(stderr, " %d", res.emit[j * res.emit_stride + k]);
          fprintf(stderr, " | drafts:");
          for (int k = 0; k < counts[j]; k++) fprintf(stderr, " %d", res.tokens[r0 + k]);
          fprintf(stderr, "\n");
        }
        if (s.req.temperature > 0 && res.vhost[j] >= 0) {
          // The row's nucleus lay beyond the GPU's K candidates (top_k off): its token is sampled here, from the full
          // logits, under the same contract (exact). The emitted placeholder is replaced; MTP folded from it, so not.
          const int row = res.vhost[j];
          res.emit[j * res.emit_stride + row] =
              sampling::sample(res.row_logits(res.out_base[j] + row),
                               mi.vocab, s.req.temperature, s.req.top_p, s.req.top_k, s.rng);
          s.mtp_fold = false;
          s.spec_host_rows++;
          stat_spec_host_rows++;
        }
        if (s.req.temperature > 0) stat_spec_sampled_rows += c;
        std::vector<int> lp_rows;  // logprobs: committed token k is scored by verify row k (chains only, tree_for)
        if (s.req.proc.logprobs >= 0)
          for (int k = 0; k < c; k++) lp_rows.push_back(res.out_base[j] + (work[j].tree ? tp[k] : k));
        if (s.req.grammar) {  // structured output: the committed tokens must pass the grammar (src/core/grammar.h)
          const int* e = res.emit + j * res.emit_stride;
          const bool sampled = s.req.temperature > 0;
          const int ok = s.req.grammar->advance(e, c, s.req.stop_ids, sampled);
          if (sampled && s.req.grammar->active) s.spec_ok = false;  // from here one token per step, Matcher::sample
          if (ok < c) {  // token `ok` is rejected (sampled: or follows </think>): its row, under the grammar, decides
            std::vector<int> fix(e, e + ok);
            fix.push_back(sample(res.row_logits(res.out_base[j] + ok), s));
            stat_grammar_fix++;
            s.mtp_fold = false;  // the GPU folded its next draft from the token just replaced
            if (deliver(s, fix.data(), (int)fix.size(), why, lp_rows.data())) done.push_back({who[j], why});
            else if (ok < c - 1) rollback.push_back(s.req.id);  // drafts past `ok` are in the state: re-prefill
            continue;
          }
        }
        if (deliver(s, res.emit + j * res.emit_stride, c, why, lp_rows.data())) done.push_back({who[j], why});
        continue;
      }
      s.computed += counts[j];
      s.mtp_fold = mtp && mtp->fold && !last_prompt.empty() && last_prompt[j];
      if (s.prefilling()) continue;
      s.resumed = false;
      if (s.req.prefill_only) { done.push_back({who[j], "stop"}); continue; }  // a context: computed, nothing to sample
      int out = res.out_base[j];
      const bool gp = res.pick && pick_ok(s.req);
      int t = gp ? res.pick[out]
              : (drafter && s.req.temperature <= 0 && !s.req.grammar && !s.req.processed())
                  ? res.pred[out]
                  : sample(res.row_logits(out), s);
      if (gp) {
        s.pick_out = out, s.pick_step = step_no;
        stat_picks++;
        if (x1_check) {
          const int h = sampling::sample(res.row_logits(out), mi.vocab, 0, 1, 0, s.rng);  // greedy: the rng is not drawn
          if (h != t) { fprintf(stderr, "x1: pick %d != host argmax %d (id%llu, position %d)\n", t, h, (unsigned long long)s.req.id, s.computed); abort(); }
        }
      }
      if (deliver(s, &t, 1, why, &out)) done.push_back({who[j], why});
    }
    for (size_t j = 0; j < who.size(); j++) cap_resolve(running[who[j]]);  // SNAP_CAPTURE (before finish / rollback)
    // Decode-only steps (no prefill rows, no restores or snapshot copies) time the block choice.
    if (tune_i >= 0 && restores.empty() && snaps.empty() && zeros.empty()) {
      bool pure = true;
      for (size_t j = 0; j < who.size(); j++) pure &= work[j].spec;
      if (pure) {
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_plan).count();
        // SPEC_FILL rows add tokens that the block's score (decoders x E(L) / ms) does not count: scale the time so
        // that the score is the step's expected tokens per ms.
        double e = 0;
        bool filled = false;
        for (size_t j = 0; j < who.size(); j++) e += tuner.expect(counts[j]), filled |= counts[j] > L;
        if (filled) ms *= who.size() * tuner.expect(L) / e;
        double cyc = 0;  // SPEC_TUNE=2: this step's committed tokens
        for (size_t j = 0; j < who.size(); j++) cyc += step_res.commit[j];
        tuner.timed(tune_key, tune_i, ms, cyc, (int)who.size());
        if (tuner.mode == 3 && (debug || adm_log) && tuner.costs[tuner.ck_last].steps % 16 == 0) {
          const int ck = tuner.ck_last;
          fprintf(stderr, "tuner3: %d decoders, ctx bucket %d, step %llu: q %.3f, block E/ms(src)", n_dec, ck % 8,
                  (unsigned long long)tuner.costs[ck].steps, tuner.qbar());
          for (int i = 0; i < BlockTuner::kC; i++) {
            double t = 0;
            const int s = tuner.cost3(ck, i, t);
            fprintf(stderr, " %d:%.2f/%.0f(%c)", tuner.cand[i], tuner.expect3(tuner.cand[i]), t, "-mb"[s]);
          }
          fprintf(stderr, "; ran %d, %.0f ms, %.0f tokens\n", tuner.cand[tune_i], ms, cyc);
        }
        if (debug && tuner.cells[tune_key].steps % 64 == 0) {
          auto& c = tuner.cells[tune_key];
          const int* tc = tuner.cand;
          fprintf(stderr, "tuner: %d decoders, key %d: block %d/%d/%d/%d/%d %.1f/%.1f/%.1f/%.1f/%.1f ms, "
                  "E %.2f/%.2f/%.2f/%.2f/%.2f, chose %d\n", n_dec, tune_key, tc[0], tc[1], tc[2], tc[3], tc[4],
                  c.t[0], c.t[1], c.t[2], c.t[3], c.t[4], tuner.expect(tc[0]), tuner.expect(tc[1]), tuner.expect(tc[2]),
                  tuner.expect(tc[3]), tuner.expect(tc[4]), [&] {
                    int b = 0;  // the best candidate (this step itself is always a re-test step: steps % 16 == 0)
                    for (int i = 1; i < BlockTuner::kC; i++)
                      if (c.n[i] && (!c.n[b] || tuner.expect(tuner.cand[i]) / c.t[i] > tuner.expect(tuner.cand[b]) / c.t[b])) b = i;
                    return tuner.cand[b];
                  }());
        }
      }
    }
    for (size_t j = 0; j < who.size(); j++) {  // decode snapshots: a step that ended on a boundary (finishers: finish)
      Seq& s = running[who[j]];
      if (s.req.gen_snap && snap_gen > 0 && s.decoding() && s.computed % KV_BLOCK == 0 &&
          (s.computed % snap_gen == 0 || s.computed - s.last_snap >= snap_gen / 2))
        s.snap_due = true;
    }
    std::sort(done.begin(), done.end(), [](auto& a, auto& b) { return a.first > b.first; });
    for (auto& [i, why] : done) finish(i, why);
    for (uint64_t id : rollback)  // structured output: re-queue to recompute the state up to the last valid token
      for (size_t i = 0; i < running.size(); i++)
        if (running[i].req.id == id) {
          Seq& s = running[i];
          s.snap_due = false;
          s.computed = (int)s.tokens.size() - 1;  // preempt keeps tokens[0, computed] (the last is staged)
          preempt(i);
          stat_preempted--;
          stat_grammar_rollback++;
          break;
        }
    return true;
  }
};

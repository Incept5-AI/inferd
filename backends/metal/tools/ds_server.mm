// ds_server: DeepSeek-V4.1-Flash behind inferd's engine socket protocol (tools/server.mm's header), so the unmodified
// front end (frontend/serve.py) and benchmarks drive it. 2026-11-20, first serving version: src/dsv41_model.h with
// continuous batching (every running sequence decodes one row per step; prompts are prefilled in chunks beside them,
// up to step_tokens rows a step), greedy or host-sampled tokens (temperature / top_p / top_k / seed), stop ids,
// max_tokens, cancel, the logits processing fields and logprobs of src/core/logits_proc.h. No structured output or
// contexts: such requests answer an error. Images (ds-vision, 8 Dec): prompt ids >= V with "embeds" rows (Item::emb). "vocab" is accepted and ignored, other ops answer an error.
// p20-ds (21 Nov): greedy steps take GPU picks (no logits copy); DS_CONE marks a prompt's last chunk (prompt_end);
// DS_DSPARK=K: a greedy request decoding alone runs DSpark rounds (draft, verify up to K drafts, keep the matching
// prefix + the target's token): its output is identical to plain decoding.
// usage: ds_server MODEL_DIR SOCKET TABLES_JSON [max_running=32] [step_tokens=2048] [max_ctx=131072]
#include <poll.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <unistd.h>
#include <array>
#include <deque>
#include <list>
#include <memory>
#include <random>
#include "../src/dsv41_model.h"
#include "../src/core/logits_proc.h"
#include "../src/core/srv_proto.h"
#include "../src/core/server_loop.h"
#include "../src/models/dsv41/dspark.h"

// The protocol fields (id, prompt, reply `gen`, sampling, stop ids in arrival order, stop_tok, cached) are
// srv::Stream's (src/core/srv_proto.h, dialect srv::kDs: max_tokens 16 when the request has none).
struct Req : srv::Stream {
  double cp_p = -1;  // DS_COPY_POLICY: this request's copy-draft acceptance per token (EMA; < 0 = DS_COPY_P0 on first use)
  bool bad = false;  // ended by an invalid pick (non-finite logits): its state is not reused
  int done_pref = 0;
  std::unique_ptr<DsSeq> seq;
  bool finished = false;
  uint64_t adm = 0;  // admission order (DS_CLASS: prefilling requests take turns in it)
  uint64_t dround = 0;  // DS_CLASS: the decode round this request last took a step in
  std::unique_ptr<DsSnap> snap;  // the state at this prompt's end (kept with the sequence for the next turn)
  // packimg (17 Dec): a second snapshot at the start of the prompt's last user turn (<｜User｜>), as the Spark engine
  // takes. Everything before it (a document pack, earlier turns) is what a different question re-sends; without it the
  // only snapshot was the prompt's end, which no other question shares, and every question re-prefilled the pack
  // (Mac, whole-manual pack of 241.8k tokens: TTFT ~185 s, cached 0). -1: none.
  int snap_mid = -1;
  std::unique_ptr<DsSnap> msnap;
  // vLLM's logits processing and logprobs (Stream::proc, src/core/logits_proc.h): such a request samples on the host
  // from its logits row on every token (no GPU picks, no DSpark rounds).
  bool plain_greedy() const { return temperature <= 0 && !proc.needs_row(); }
  // DS_SPEC_SAMPLE: a sampled request (no logits processing / logprobs) may take drafted rounds (spec_pick)
  bool spec_sampled() const { return temperature > 0 && !proc.needs_row(); }
};
// Finished sequences kept for prefix reuse (an agent's next turn re-sends the whole conversation): LRU.
struct Cached { std::unique_ptr<DsSeq> seq; std::unique_ptr<DsSnap> snap; uint64_t used = 0; std::unique_ptr<DsSnap> msnap; };
static constexpr int kDsUserTok = 128803;  // <｜User｜>
static constexpr int kDsMidSnapMin = 1024;  // a mid-prompt snapshot only past this many tokens (a short chat gains none)

// The host sampler is srv::sample (src/core/srv_proto.h, S4; ds keeps its own arithmetic: same seeds, same tokens).
static int sample(const float* lg, int V, Req& r) { return srv::sample(srv::kDs, lg, V, r); }

// DS_SPEC_SAMPLE (ds-mac, 15 Dec): speculative sampling for DSpark / copy drafts. The target p at a verified row is the
// plain sampler's distribution (kDs: the best top_k by logit, weights exp((l - max) / T), the shortest prefix reaching
// top_p, renormalised). Drafts are deterministic (q = a point mass on d), so min(1, p/q) accepts d with probability p(d),
// and a rejection draws from the residual norm(max(0, p - q)) = p without d. A draft outside the nucleus has p(d) = 0:
// always rejected, the residual is p itself. Lossless: P(x) = p(d)[x = d] + (1 - p(d)) p(x)[x != d] / (1 - p(d)) = p(x).
struct SpecDist {
  std::vector<int> id;     // the kept ids (empty: all of V, weights indexed by id)
  std::vector<double> w;   // their weights (same order as id, or by id)
  double tot = 0;          // the kept mass
  double weight(int t) const {
    if (id.empty()) return t >= 0 && t < (int)w.size() ? w[t] : 0.0;
    for (size_t i = 0; i < id.size(); i++) if (id[i] == t) return w[i];
    return 0.0;
  }
};
static void spec_dist(const float* lg, int V, const Req& r, SpecDist& D) {
  const double T = r.temperature;
  D.id.clear(); D.w.clear(); D.tot = 0;
  float mx = lg[0];
  for (int v = 1; v < V; v++) mx = std::max(mx, lg[v]);
  const int k = r.top_k > 0 ? std::min(r.top_k, V) : V;
  if (k == V && r.top_p >= 1.f) {  // the whole vocabulary: no sort
    D.w.resize(V);
    for (int v = 0; v < V; v++) { D.w[v] = std::exp((lg[v] - mx) / T); D.tot += D.w[v]; }
    return;
  }
  std::vector<int> idx(V);
  for (int v = 0; v < V; v++) idx[v] = v;
  auto by = [&](int a, int b) { return lg[a] > lg[b]; };
  double s = 0;
  if (k < V) {
    std::partial_sort(idx.begin(), idx.begin() + k, idx.end(), by);
    for (int i = 0; i < k; i++) s += std::exp((lg[idx[i]] - mx) / T);
  } else {
    for (int v = 0; v < V; v++) s += std::exp((lg[v] - mx) / T);
  }
  int n = k;
  if (r.top_p < 1.f) {  // the nucleus: sorted prefixes of growing size until the cumulative mass reaches top_p
    for (int m : {64, 1024, k}) {
      m = std::min(m, k);
      if (k == V) std::partial_sort(idx.begin(), idx.begin() + m, idx.end(), by);  // the top m of V (k < V: sorted)
      double cum = 0;
      int got = -1;
      for (int i = 0; i < m; i++) { cum += std::exp((lg[idx[i]] - mx) / T) / s; if (cum >= r.top_p) { got = i + 1; break; } }
      if (got > 0) { n = got; break; }
      if (m == k) break;
    }
  }
  D.id.assign(idx.begin(), idx.begin() + n);
  D.w.resize(n);
  for (int i = 0; i < n; i++) { D.w[i] = std::exp((lg[idx[i]] - mx) / T); D.tot += D.w[i]; }
}
// One verified row of a sampled request: draft d (< 0: none, a plain draw from p). Returns the token; *acc says whether
// it is the accepted draft.
static int spec_pick(const float* lg, int V, Req& r, int d, bool* acc) {
  SpecDist D;
  spec_dist(lg, V, r, D);
  *acc = false;
  const double pd = d >= 0 ? D.weight(d) : 0.0;
  if (d >= 0 && pd > 0 && std::uniform_real_distribution<double>(0, 1)(r.rng) * D.tot < pd) { *acc = true; return d; }
  const double tot = D.tot - pd;  // the residual's mass (p without d)
  double u = std::uniform_real_distribution<double>(0, tot)(r.rng);
  const int n = D.id.empty() ? V : (int)D.id.size();
  int last = -1;
  for (int i = 0; i < n; i++) {
    const int t = D.id.empty() ? i : D.id[i];
    if (t == d || D.w[i] <= 0) continue;
    last = t;
    u -= D.w[i];
    if (u <= 0) return t;
  }
  return last;  // rounding: the last kept id
}

int main(int argc, char** argv) {
  knob::init(argc, argv, "ds_server");  // --preset, --print-config (printed once loaded)
  if (argc < 4) { fprintf(stderr, "usage: ds_server MODEL SOCKET TABLES [max_running=32] [step_tokens=2048] [max_ctx=131072]\n"); return 1; }
  knob::print_startup(stderr, "ds_server");  // the preset's differences from exact and every knob the environment sets
  signal(SIGPIPE, SIG_IGN);
  const int max_running = argc > 4 ? atoi(argv[4]) : 32, step_tokens = argc > 5 ? atoi(argv[5]) : 2048;
  const int max_ctx = argc > 6 ? atoi(argv[6]) : 131072;
  const bool no_prefetch = knob::present(KN::DS_NO_PREFETCH);  // Engram prefetch of the next prompt chunk (default on)
  const int seq_cap = knob::i(KN::DS_SEQ_CAP, max_ctx);  // room for later turns
  int cache_n = knob::i(KN::DS_CACHE_SEQS, 2 * max_running);  // finished sequences kept (sized to the budget below)
  // DS_CLASS (default 1; IDEAS #76): no mixed steps. A step holds either every decode row, or ONE request's prompt chunk
  // (prefilling requests take turns), cut where it is cut when the request is alone: up to step_tokens rows from its
  // own position. The model's kernels route by a step's rows, so in a mixed step a decode row beside a chunk ran the
  // prefill kernels (ds_batch_test --mixed: 24 of 24 steps differ from alone) and a chunk's cut depended on the other
  // requests. With one class a step, every step a request takes part in is a step it would run alone (decode steps of
  // up to DS_ROWS rows are batch invariant: ds_batch_test), so a served reply equals the same request sent alone.
  // DS_DEC_PER_PF decode steps run between two chunk steps while both kinds wait. 0: one mixed step (the old rule).
  const bool cls = knob::i(KN::DS_CLASS) > 0;
  const int dec_per_pf = std::max(0, knob::i(KN::DS_DEC_PER_PF));  // 0 (ds-mac): prompt chunks first, decode waits
  unsigned long long steps_dec = 0, steps_pf = 0, steps_mix = 0;
  // More decoding requests than DS_ROWS: a decode round is several steps of at most DS_ROWS rows (each request one
  // row a round), so every decode step stays on the batch-invariant row kernels whatever the number of requests.
  // Opt-in (env DS_DEC_SPLIT=1) until a served run with more decoders than DS_ROWS has exercised it.
  // DS_CLASS_PACK (config.h, default 1 under DS_CLASS): a chunk step takes further prefilling requests' chunks after
  // the turn's, in turn order, while each is cut exactly as when alone (up to step_tokens rows from its own position),
  // is longer than max(32, DS_GATHER_ROWS) = 64 rows, and the step stays within step_tokens rows. The 64-row floor:
  // alone, a chunk of <= DS_GATHER_ROWS rows runs the routed experts on the gather GEMVs; packed it would run the expert
  // GEMM and get other bits (ds_batch_test --ragged: 33 / 64 rows differ, 65..1000 equal). Wins back the chunk steps of
  // many short follow-up turns (quick64 16 agents 131.8 -> 139.2 tok/s). 0 = one request's chunk a step.
  const bool pack = cls && knob::i(KN::DS_CLASS_PACK) > 0;
  unsigned long long packed_chunks = 0;
  const bool dec_split = knob::i(KN::DS_DEC_SPLIT, 0) > 0;
  const int dec_cap = cls && dec_split && knob::i(KN::DS_ROWS) > 0 ? std::min(knob::i(KN::DS_ROWS), 32) : 1 << 30;
  setenv("RESIDENCY", "1", 0);  // 279 GiB of weights: without a residency set every command buffer re-wires its layer
  @autoreleasepool {
    Gpu g("build/core.metallib");
    Checkpoint ck(argv[1], ds_names(argv[1]));  // EXL3 packs: release names (models/dsv41/exl3.h)
    Dsv41 m(g, ck);
    const double t0 = CFAbsoluteTimeGetCurrent();
    m.load(argv[3], step_tokens + max_running);
    const int dspark_k = knob::i(KN::DS_DSPARK);
    std::unique_ptr<DsDraft> dr;
    if (dspark_k > 0) { dr = std::make_unique<DsDraft>(m); dr->load(); }
    size_t sp_rounds = 0, sp_acc = 0;
    const int sp_mode = knob::i(KN::DS_DSPARK_AUTO);
    const bool sp_auto = sp_mode != 0;
    DsDepth sp_depth(sp_mode, knob::i(KN::DS_DSPARK_AUTO_KMAX));
    unsigned long long sp_last = ~0ull;
    size_t sp_hk[9] = {};
    // DS_EARLY (default 1): drafts behind the verify. A round's verify step encodes the next
    // round's drafter pass right behind its picks (DsDraft::encode_chain); the next round takes those drafts when it is
    // the same request at the position the chain drafted for.
    const bool sp_early = knob::i(KN::DS_EARLY) > 0;
    uint64_t ch_id = 0;
    int ch_pos = -1, ch_d[8];
    size_t sp_chained = 0, sp_early_bad = 0;
    const int dspark_seqs = dr ? knob::i(KN::DS_DSPARK_SEQS) : 1;  // drafted rounds of up to this many requests
    const int multi_k = knob::i(KN::DS_DSPARK_MULTI_K);
    const bool batch_dr = knob::i(KN::DS_DSPARK_BATCH) > 0;  // one command buffer for the round's passes / keeps
    // DS_COPY_DRAFT (ds-mac, 15 Dec; TensorFold's "DSpark + copies"): context-copy drafts. The last tokens of the request
    // (its prompt and the reply so far, ending in the anchor) are matched against earlier positions of the same text; the
    // tokens that followed the longest recent match (at least DS_COPY_MIN tokens long) are proposed as drafts, up to
    // DS_COPY_DRAFT of them (<= 7: an item stays a decode-shaped row-kernel step). A round takes them instead of DSpark's
    // when there are more of them. Verified like DSpark's, so the output is the same.
    const int verify_rows = std::max(1, std::min(knob::i(KN::DS_VERIFY_ROWS), Dsv41::kVerifyMax + 1));
    const int mid_rows = knob::i(KN::DS_MID_DEC) > 0 ? knob::i(KN::DS_MID_DEC) : 8;
    const int copy_max = std::min(knob::i(KN::DS_COPY_DRAFT), std::max(mid_rows, verify_rows) - 1), copy_min = std::max(1, knob::i(KN::DS_COPY_MIN));
    size_t cp_rounds = 0, cp_acc = 0, cp_drafted = 0;
    const int copy_hybrid_mode = knob::i(KN::DS_COPY_HYBRID);
    const bool copy_hybrid = copy_hybrid_mode > 0;
    const bool spec_sample = knob::i(KN::DS_SPEC_SAMPLE) > 0;
    size_t ss_rounds = 0, ss_acc = 0, ss_drafted = 0;  // sampled drafted request rounds, drafts accepted / proposed
    auto spec_ok = [&](const Req& r) { return r.plain_greedy() || (spec_sample && r.spec_sampled()); };
    size_t hy_rounds = 0, hy_drafted = 0, hy_acc = 0;
    int hy_k = 0;
    // DS_COPY_POLICY 1: take the copy drafts when their expected accepted tokens (sum of p^i, p the request's copy
    // acceptance EMA) beat DSpark's at depth k (DS_COPY_DSPARK_P per draft, the measured ~0.65); 0: when c > k
    const int copy_policy = knob::i(KN::DS_COPY_POLICY);
    const double dsp_p = knob::f(KN::DS_COPY_DSPARK_P, 0.65);
    auto copy_pick = [&](const Req& r, int c, int k) -> bool {
      if (c < 1) return false;
      if (copy_policy <= 0) return c > k;
      const double p = r.cp_p < 0 ? knob::f(KN::DS_COPY_P0, 0.7) : r.cp_p;
      double ec = 0, t = 1;
      for (int i = 0; i < c; i++) { t *= p; ec += t; }
      double ed = 0; t = 1;
      for (int i = 0; i < k; i++) { t *= dsp_p; ed += t; }
      return ec > ed;
    };
    // DS_COPY_POLICY 1 also caps a copy round's depth where another row stops paying: the prefix probability p^d >= 0.3
    // (p = the request's acceptance EMA, starting at DS_COPY_P0), so a request's first copies are short and grow as they
    // are accepted (a failed 15-row verify costs ~2.5x a 5-row one)
    const double copy_p0 = knob::f(KN::DS_COPY_P0, 0.7);
    auto copy_cap = [&](Req& r, int c) -> int {
      if (copy_policy <= 0 || c <= 1) return c;
      if (r.cp_p < 0) r.cp_p = copy_p0;
      const double p = std::min(r.cp_p, 0.999);
      const int d = std::max(1, (int)std::floor(std::log(0.3) / std::log(p)));
      return std::min(c, d);
    };
    auto copy_note = [&](Req& r, int a, int k) {
      const double obs = a >= k ? 1.0 : (double)a / (a + 1);
      if (r.cp_p < 0) r.cp_p = knob::f(KN::DS_COPY_P0, 0.7);
      r.cp_p = 0.7 * r.cp_p + 0.3 * obs;
    };
    // ext / next: tokens appended after the reply so far (DS_COPY_HYBRID: DSpark's drafts), matched and copied as part
    // of the text
    auto copy_propose = [&](const Req& r, int kmax, int* out, const int* ext = nullptr, int next = 0) -> int {
      if (copy_max <= 0 || kmax <= 0) return 0;
      const int np = (int)r.prompt.size(), ng = (int)r.gen.size(), n = np + ng + next;
      auto at = [&](int i) { return i < np ? r.prompt[i] : i < np + ng ? r.gen[i - np] : ext[i - np - ng]; };
      const int last = at(n - 1);
      int best_j = -1, best_l = 0;
      for (int j = n - 2; j >= 0 && best_l < 64; j--) {
        if (at(j) != last) continue;
        int l = 1;
        while (l < 64 && j - l >= 0 && at(j - l) == at(n - 1 - l)) l++;
        if (l > best_l) { best_l = l; best_j = j; }
      }
      if (best_j < 0 || best_l < copy_min) return 0;
      int c = 0;
      for (int i = best_j + 1; i < n && c < kmax; i++) {
        const int t = at(i);
        if (t < 0 || t >= m.V) break;  // image keys are no drafts
        out[c++] = t;
      }
      return c;
    };
    const int live_max = knob::i(KN::DS_LIVE_REUSE);  // live resumes only while fewer requests than this are admitted
    const bool live_reuse = live_max > 0;
    const int live_min = std::max(1, knob::i(KN::DS_LIVE_MIN));  // tokens a live resume must save over the snapshot
    int active = 0;  // admitted and not yet retired
    size_t live_hits = 0;
    size_t sp_mrounds = 0, sp_macc = 0, sp_mrows = 0, sp_msteps = 0;  // per request taking part in a drafted round of 2+
    // a drafted round of 2+ requests must stay a decode-shaped step on the row kernels: each item <= DS_MID_DEC rows
    // (8; above it the step is not decode-shaped and the row cap drops to 8) and all items <= min(DS_ROWS, 32) rows
    const int multi_item = knob::i(KN::DS_MID_DEC) > 0 ? knob::i(KN::DS_MID_DEC) : 8;
    const int multi_rows = knob::i(KN::DS_ROWS) > 0 ? std::min(knob::i(KN::DS_ROWS), 32) : 0;
    // Finished sequences kept for their prefixes: 2 x max_running by default, but on a Mac whose GPU budget cannot hold
    // them (a 256 GB Mac with an EXL3 pack: 64 agents x 32k + 128 kept ran out of GPU memory, ds-256 probe run 1882) as
    // many as fit after the running ones, with 2 GiB to spare. DS_CACHE_SEQS set by hand is taken as it is.
    if (!knob::user_set(KN::DS_CACHE_SEQS)) {
      const double budget = (double)g.dev.recommendedMaxWorkingSetSize, used = (double)g.dev.currentAllocatedSize;
      const double per = (double)m.req_bytes(seq_cap), kept = (double)m.req_bytes(seq_cap, true);
      const double spare = budget - used - 2.0 * 1073741824.0 - max_running * per;
      const int fit = kept > 0 ? (int)(spare / kept) : cache_n;
      if (fit < cache_n) cache_n = std::max(0, fit);
      printf("ds_server: GPU budget %.1f GiB, %.1f allocated after load, %.3f GiB a running request / %.3f a kept one of %d "
             "tokens: %d finished sequences kept (default %d)%s\n", budget / 1073741824.0, used / 1073741824.0, per / 1073741824.0,
             kept / 1073741824.0, seq_cap, cache_n, 2 * max_running,
             spare < 0 ? "; WARNING: the running sequences alone exceed the budget (lower --agents or --context)" :
             cache_n < max_running ? "; fewer than --agents: agents' later turns may re-prefill" : "");
    }
    printf("ds_server: deepseek_v41 loaded in %.1f s; max_running %d, step_tokens %d, max_ctx %d\n",
           CFAbsoluteTimeGetCurrent() - t0, max_running, step_tokens, max_ctx);
    fflush(stdout);
    knob::print_if_requested();
    const int ls = srv::listen_unix(argv[2], 1, true, "ds_server: socket");
    if (ls < 0) return 1;
    printf("ds_server: listening on %s\n", argv[2]);
    fflush(stdout);
    std::vector<float> logits;
    while (true) {
      int fd = accept(ls, nullptr, nullptr);
      if (fd < 0) continue;
      const size_t max_out = (size_t)knob::strict(KN::INFERD_OUT_MIB) << 20;
      const double out_stall = knob::strictf(KN::INFERD_OUT_STALL_S);
      // Input bounds (R02; server.mm's since S7, this server's since srvloop S8): one request line (INFERD_MAX_LINE_MIB,
      // default a max_ctx prompt, srv::default_line_mib) and the lines waiting for the loop (INFERD_INBOX_MIB). An oversized
      // line is answered to the id at its tail, a "gen" that would overfill the inbox "error: overloaded" (srv::Conn).
      srv::Bounds bounds;
      bounds.name = "ds_server";
      {
        const long long mib = srv::default_line_mib(max_ctx);
        bounds.max_line = (size_t)knob::strict(KN::INFERD_MAX_LINE_MIB, mib) << 20;
        bounds.max_inbox = (size_t)knob::strict(KN::INFERD_INBOX_MIB, std::max<long long>(512, mib)) << 20;
      }
      std::list<Cached> cache;
      uint64_t tick = 0, adm_seq = 0, last_adm = 0;  // last_adm: the request whose chunk ran last (DS_CLASS)
      int dec_run = 1 << 20;  // decode rounds since the last chunk step (a first chunk never waits)
      uint64_t dround = 1;
      bool round_open = false;  // a decode round's later steps come before any chunk step
      auto retire = [&](Req& r) {  // keep the sequence (and its prompt-end snapshot) for the next turn, LRU-bounded
        if (r.seq) active--;
        if (r.seq && r.snap && cache_n > 0 && !r.bad) {
          m.park_seq(*r.seq);  // its cone ring is not needed while it waits (Dsv41::park_seq)
          cache.push_back(Cached{std::move(r.seq), std::move(r.snap), ++tick, std::move(r.msnap)});
          while ((int)cache.size() > cache_n) {
            auto lru = std::min_element(cache.begin(), cache.end(), [](const Cached& a, const Cached& b) { return a.used < b.used; });
            m.free_seq(*lru->seq); m.free_snap(*lru->snap); if (lru->msnap) m.free_snap(*lru->msnap); cache.erase(lru);
          }
        } else if (r.seq) { m.free_seq(*r.seq); if (r.snap) m.free_snap(*r.snap); if (r.msnap) m.free_snap(*r.msnap); }
      };
      // The request loop is srv::serve (src/core/server_loop.h, S6): input / output, parsing, control ops, cancels (before
      // admission, as here: Engine::cancel_first), admission order, stop / length, done and cancel lines. This server
      // supplies the model side through srv::Engine: the prefix-reuse cache (admit / retire), the rounds (DSpark alone,
      // DS_CLASS steps, packing, Engram prefetch, GPU picks or its own sampler), the token check before each token.
      srv::Engine e;
      e.d = &srv::kDs, e.name = "ds_server", e.V = m.V, e.cap = max_ctx, e.max_running = max_running;
      e.hidden = m.H;  // ds-vision: image-span rows ("embeds", one bf16 row of H per prompt id >= V; Dsv41::Item::emb)
      // the embeds rows of r's image keys from prompt position p0 on (null: r has none)
      auto emb_at = [&](const Req& r, int p0) -> const uint16_t* {
        if (r.embeds.empty() && r.embeds_skip == 0) return nullptr;
        size_t k = 0;
        for (int p = 0; p < p0; p++) k += r.prompt[p] >= m.V;
        if (k < (size_t)r.embeds_skip) return nullptr;  // cannot happen: admission checked the resumed prefix covers them
        return r.embeds.data() + (k - (size_t)r.embeds_skip) * (size_t)m.H;
      };
      // a prompt chunk of k rows from done_pref, cut so that it ends at the mid-prompt snapshot point when it would cross it
      auto mid_cut = [](const Req& r, int k) {
        return r.snap_mid > r.done_pref && r.done_pref + k > r.snap_mid ? r.snap_mid - r.done_pref : k;
      };
      e.bounds = bounds;
      e.cancel_first = true;  // a cancelled request leaves before admission (its place is free for a waiting one)
      e.make = [] { return new Req; };
      e.destroy = [](srv::Stream* s) { delete static_cast<Req*>(s); };
      e.fed = [](const srv::Stream&) { return 0; };  // no context rule while decoding (kDs: max_ctx checked at admission)
      e.next = [](srv::Stream&, int) {};             // the next round feeds gen.back()
      e.finished = [](srv::Stream& s) { static_cast<Req&>(s).finished = true; };
      e.release = [&](srv::Stream& s) { retire(static_cast<Req&>(s)); };  // finished or cancelled
      e.drop = [](srv::Stream&) {};  // the client went away: nothing kept (its sequence goes with the request)
        // One pool an iteration (IDEAS #98): with only main()'s pool, every autoreleased GPU object of a step (command
        // buffers and what they retain, MTLBuffer.contents' owners) lived until exit, so a replaced or freed buffer
        // (sequence caches, snapshots, regrown scratch) was never returned. Allocation lifetime only.
      e.iter = [](const std::function<void()>& body) { @autoreleasepool { body(); } };
      e.admit = [&](srv::Stream& st, const srv::Tok& atok) {
        Req* r = &static_cast<Req&>(st);
        // prefix reuse: the cached sequence whose prompt-end snapshot is the longest prefix of this prompt
        auto best = cache.end();
        bool best_mid = false;  // the match is the entry's mid-prompt snapshot (msnap), not its prompt-end one
        auto best_pos = [&] { return best == cache.end() ? -1 : best_mid ? best->msnap->pos : best->snap->pos; };
        for (auto it = cache.begin(); it != cache.end(); ++it) {
          if (it->seq->cap < (int)r->prompt.size() + r->max_tokens + 8) continue;
          for (int mid = 0; mid < 2; mid++) {
            const DsSnap* sp = mid ? it->msnap.get() : it->snap.get();
            if (!sp) continue;
            const DsSnap& sn = *sp;
            if (sn.pos <= 0 || sn.pos >= (int)r->prompt.size()) continue;
            if (!std::equal(sn.hist.begin(), sn.hist.begin() + sn.pos, r->prompt.begin())) continue;
            if (best == cache.end() || sn.pos > best_pos()) best = it, best_mid = mid;
          }
        }
        // DS_LIVE_REUSE (ds-mac, 15 Dec): a cached sequence's live state (its prompt and the reply it decoded, every fed
        // token) also counts when it is a prefix of this prompt: an agent's next turn re-sends the reply, and resuming
        // after it skips re-prefilling the reply (quick64 rounds 2-3: ~540 tokens an agent). The reply's rows are the ones
        // its decode steps computed (as when the turn ran), so no restore is needed; the prompt-end snapshot stays the
        // fallback when the re-sent text tokenises differently.
        auto live = cache.end();
        if (live_reuse && active < live_max)
          for (auto it = cache.begin(); it != cache.end(); ++it) {
            const DsSeq& sq = *it->seq;
            if (sq.pos <= 0 || sq.pos >= (int)r->prompt.size() || (int)sq.hist.size() != sq.pos || sq.dec_stale ||
                sq.cap < (int)r->prompt.size() + r->max_tokens + 8)
              continue;
            if (it->snap->pos + live_min > sq.pos) continue;  // too little decoded beyond the snapshot to pay (DS_LIVE_MIN)
            if (!std::equal(sq.hist.begin(), sq.hist.end(), r->prompt.begin())) continue;
            if (live == cache.end() || sq.pos > live->seq->pos) live = it;
          }
        // lazy image rows: the prefix this request resumes from must hold every row it left out
        if (r->embeds_skip > 0) {
          const bool use_live = live != cache.end() && (best == cache.end() || live->seq->pos > best_pos());
          const int resume = use_live ? live->seq->pos : best != cache.end() ? best_pos() : 0;
          int k = 0;
          for (int p = 0; p < resume; p++) k += r->prompt[p] >= m.V;
          if (k < r->embeds_skip) {
            atok.end(*r, "error: embeds needed (cached prefix " + std::to_string(resume) + ")");
            return true;  // admitted and ended at once: no sequence taken, nothing cached is touched
          }
        }
        if (live != cache.end() && (best == cache.end() || live->seq->pos > best_pos())) {
          r->seq = std::move(live->seq);
          r->done_pref = r->cached = r->seq->pos;
          r->snap = std::move(live->snap);  // reused for this prompt's own end
          r->msnap = std::move(live->msnap);
          cache.erase(live);
          live_hits++;
        } else if (best != cache.end()) {
          r->seq = std::move(best->seq);
          m.restore(*r->seq, best_mid ? *best->msnap : *best->snap);
          r->done_pref = r->cached = best_pos();
          r->snap = std::move(best->snap);  // reused for this prompt's own end
          r->msnap = std::move(best->msnap);  // and its own mid point
          cache.erase(best);
        } else {
          r->seq = std::make_unique<DsSeq>();
          m.init_seq(*r->seq, std::max((int)r->prompt.size() + r->max_tokens + 8, std::min(max_ctx, seq_cap)));
          if (dr) dr->init_seq(*r->seq);
        }
        // the start of the last user turn, when it lies past what is already computed (and the prompt is long) - for
        // prompts with images only: cutting a text prompt's prefill there changes its bits (cut-exercising served --ref
        // vs 0.7.8, 17 Dec: a 16k document + question answered differently), and text replies must stay identical
        bool has_img = false;
        static const bool mid_on = knob::i(KN::DS_MID_SNAP) != 0;
        if (mid_on) for (int t : r->prompt) if (t >= m.V) { has_img = true; break; }
        if (has_img)
        for (int p = (int)r->prompt.size() - 1; p >= 0; p--)
          if (r->prompt[p] == kDsUserTok) {
            if (p > r->done_pref && p >= kDsMidSnapMin) r->snap_mid = p;
            break;
          }
        r->adm = ++adm_seq;
        active++;
        return true;
      };
      e.round = [&](std::vector<srv::Stream*>& streams, const srv::Tok& tok) {
        std::vector<Req*> running;
        for (srv::Stream* x : streams)
          if (static_cast<Req*>(x)->seq) running.push_back(static_cast<Req*>(x));  // an admission may end a request at once (lazy image rows refused): it has no sequence
        // emit one generated token of r (stop ids and max_tokens end it)
        auto emit = [&](Req& r, int t, const float* row = nullptr) {  // row: t's logits row (logprobs)
          if (t < 0 || t >= m.V) {  // an all-NaN row argmaxes to -1: end this request, never feed the id back (Engram tmap[-1])
            fprintf(stderr, "ds_server: request %llu: invalid token %d after %zu (non-finite logits); ended\n", (unsigned long long)r.id, t, r.gen.size());
            r.bad = true;
            tok.end(r, "error: invalid token (non-finite logits)");  // its done line; finished (e.finished)
            return;
          }
          // a stop id is not a token of the reply: it goes in the done event (as tools/server.mm); src/core/srv_proto.h.
          // The done line (stop / length) is srv::serve's; finished (e.finished).
          tok.put(r, t, row, m.V);
        };
        if (dr && running.size() == 1 && tok.waiting == 0) {  // DSpark round: one greedy request decoding alone
          Req& r = *running.front();
          const int kmax = std::min({dspark_k, dr->W, r.max_tokens - (int)r.gen.size() - 1});
          if ((uint64_t)r.id != sp_last) { sp_last = r.id; sp_depth.new_request(); }
          const int k0 = sp_auto && kmax > 0 ? sp_depth.choose(kmax) : kmax;
          const int k = k0;
          if (r.done_pref == (int)r.prompt.size() && spec_ok(r) && (kmax > 0 || copy_max > 0)) {
            const bool smp = !r.plain_greedy();  // DS_SPEC_SAMPLE: the verify returns its rows' logits; spec_pick decides
            const double ta = CFAbsoluteTimeGetCurrent();
            DsSeq& s = *r.seq;
            const int anchor = r.gen.back(), P = s.pos;
            int d[16], pk[16];
            int dc[16];
            const int c = copy_cap(r, copy_propose(r, std::min(copy_max, r.max_tokens - (int)r.gen.size() - 1), dc));
            const bool cp = copy_pick(r, c, k);  // a copy round: its drafts instead of DSpark's
            int k = cp ? c : k0;
            if (cp) memcpy(d, dc, sizeof dc);
            else if (k > 0) {
              if (ch_id == (uint64_t)r.id && ch_pos == P) { memcpy(d, ch_d, sizeof ch_d); sp_chained++; } else dr->draft(s, anchor, P, d);
              sp_depth.note(r.gen.size(), d, dr->W);
            }
            // DS_COPY_HYBRID (ds-mac): after DSpark's k drafts, the copy continuation of (text + those drafts), so a round
            // that would accept all of DSpark's drafts can go on into a copied span (verified the same way)
            if (!cp && k > 0 && copy_hybrid && copy_max > 0) {
              int room = std::min({copy_max, verify_rows - 1, r.max_tokens - (int)r.gen.size() - 1}) - k;
              // DS_COPY_HYBRID 2 (dsopt): only while the request's copy acceptance EMA (copy rounds and hybrid tails) is at
              // least DS_COPY_P0's 0.5 floor, and no deeper than copy_cap allows (p^d >= 0.3): on fresh text the tails
              // stop, so its rounds keep DSpark's early chain and row count
              if (copy_hybrid_mode >= 2) {
                if (r.cp_p < 0) r.cp_p = copy_p0;
                room = r.cp_p < 0.5 ? 0 : std::min(room, copy_cap(r, room));
              }
              if (room > 0) {
                int ex[16];
                const int ce = copy_propose(r, room, ex, d, k);
                for (int j = 0; j < ce; j++) d[k + j] = ex[j];
                if (ce > 0) { hy_rounds++; hy_drafted += ce; hy_k = k; }
                k += ce;
              }
            }
            ch_pos = -1;
            std::vector<Dsv41::Item> vi{{&s, {anchor}, true}};
            for (int j = 0; j < k; j++) vi[0].toks.push_back(d[j]);
            const bool chain = sp_early && k > 0 && !cp && k <= dr->W && !smp;  // the chain assumes the greedy bonus token
            if (chain) { dr->reserve(); m.after_picks = [&](Enc& e) { dr->encode_chain(e, s, P, k); }; }
            if (smp && logits.size() < (size_t)(k + 1) * m.V) logits.resize((size_t)(k + 1) * m.V);
            m.step(vi, smp ? logits.data() : nullptr, pk);
            m.after_picks = nullptr;
            int a = 0, last;
            if (!smp) {
              while (a < k && d[a] == pk[a]) a++;
              last = pk[a];
            } else {
              for (;;) {
                bool acc = false;
                const int t = spec_pick(logits.data() + (size_t)a * m.V, m.V, r, a < k ? d[a] : -1, &acc);
                if (!acc) { last = t; break; }
                a++;
              }
              ss_rounds++; ss_acc += a; ss_drafted += k;
            }
            if (chain) {
              const int* er = dr->early_res.ptr<int>();
              if (er[0] == a && er[1] == pk[a]) { ch_id = r.id; ch_pos = P + a + 1; memcpy(ch_d, dr->drafts.ptr<int>(), (size_t)dr->W * 4); }
              else sp_early_bad++;
            }
            m.verify_keep(s, P, a + 1);
            if (!chain) dr->ingest(s, 0, P, a + 1);
            const int kd = hy_k > 0 ? hy_k : k;  // DSpark's own depth (a hybrid round's copy tail aside)
            if (hy_k > 0 && k > hy_k) {
              hy_acc += std::max(0, a - hy_k);
              if (copy_hybrid_mode >= 2 && a >= hy_k) copy_note(r, a - hy_k, k - hy_k);  // the tail was reached: its acceptance
            }
            hy_k = 0;
            if (cp) { cp_rounds++; cp_acc += a; cp_drafted += k; copy_note(r, a, k); }
            else {
              const int ad = std::min(a, kd);
              sp_rounds++; sp_acc += ad; sp_hk[std::min(kd, 8)]++;
              sp_depth.update(kd, ad, CFAbsoluteTimeGetCurrent() - ta);
            }
            for (int j = 0; j <= a && !r.finished; j++) emit(r, j < a ? d[j] : last);
            if (!r.finished) sp_depth.resolve(r.gen);
            if (r.finished) {
              printf("ds_server: dspark %zu rounds, %zu drafts accepted (%.2f tokens a round, all requests so far)\n", sp_rounds,
                     sp_acc, sp_rounds ? 1.0 + (double)sp_acc / sp_rounds : 0.0);
              printf("ds_server: dspark depth histogram (all requests so far):");
              for (int j = 0; j <= 8; j++) printf(" %zu", sp_hk[j]);
              if (sp_early) printf("; early: %zu rounds took chained drafts, %zu chains disagreed", sp_chained, sp_early_bad);
              printf("\n");
              fflush(stdout);
            }
            return;  // released by srv::serve after the round (retire)
          }
        }
        // DS_DSPARK_SEQS (ds-mac, 15 Dec): a drafted round for 2..dspark_seqs greedy requests that all decode, with nobody
        // prefilling or waiting. Each request drafts its own block from its own context; one verify step takes every
        // request's anchor + drafts as all_rows items. The step is decode-shaped (each item <= kVerifyMax + 1 rows) and
        // stays within the row kernels' cap, whose per-row bits do not depend on the other rows (DS_ROWS, IDEAS #76), so
        // each request keeps exactly the tokens it would decode plainly.
        if (dr && dspark_seqs > 1 && running.size() >= 2 && (int)running.size() <= dspark_seqs && tok.waiting == 0 &&
            multi_rows > 0) {
          bool ok = true;
          bool smp = false;  // DS_SPEC_SAMPLE: a sampled request in the round (the verify then returns its rows' logits)
          for (Req* r : running) {
            ok = ok && r->done_pref == (int)r->prompt.size() && spec_ok(*r) && !r->finished;
            smp = smp || !r->plain_greedy();
          }
          const int n = (int)running.size(), cap = multi_rows;
          int kq = std::min({multi_k, dr->W, Dsv41::kVerifyMax, dspark_k, multi_item - 1});
          while (kq > 0 && n * (kq + 1) > cap) kq--;  // every request's block fits the row kernels' cap
          if (ok && kq > 0) {
            std::vector<int> kk(n), P(n), anchor(n);
            std::vector<std::array<int, 16>> d(n);
            std::vector<Dsv41::Item> vi;
            int any = 0;
            std::vector<DsSeq*> dsq;
            std::vector<int> dan, dP, dix;
            std::vector<char> iscp(n, 0);
            for (int i = 0; i < n; i++) {
              Req& r = *running[i];
              DsSeq& s = *r.seq;
              anchor[i] = r.gen.back(); P[i] = s.pos;
              kk[i] = std::max(0, std::min(kq, r.max_tokens - (int)r.gen.size() - 1));
              const int c = copy_cap(r, copy_propose(r, std::min({copy_max, std::max(multi_item, verify_rows) - 1, r.max_tokens - (int)r.gen.size() - 1}), d[i].data()));
              iscp[i] = copy_pick(r, c, kk[i]);
              if (iscp[i]) kk[i] = c;
              else if (kk[i] > 0) {
                if (batch_dr) { dsq.push_back(&s); dan.push_back(anchor[i]); dP.push_back(P[i]); dix.push_back(i); }
                else dr->draft(s, anchor[i], P[i], d[i].data());
              }
            }
            if (!dsq.empty()) {  // DS_DSPARK_BATCH: every request's pass in one command buffer (the same drafts)
              std::vector<std::array<int, 8>> dout(dsq.size());
              dr->draft_many(dsq.data(), dan.data(), dP.data(), reinterpret_cast<int(*)[8]>(dout.data()), (int)dsq.size());
              for (size_t j = 0; j < dsq.size(); j++) std::copy(dout[j].begin(), dout[j].end(), d[dix[j]].begin());
            }
            {  // copy rounds may be deeper than kq: trim the deepest until every request's rows fit the row kernels' cap
              int tot = 0;
              for (int i = 0; i < n; i++) tot += kk[i] + 1;
              while (tot > cap) {
                int w = 0;
                for (int i = 1; i < n; i++) if (kk[i] > kk[w]) w = i;
                if (kk[w] == 0) break;
                kk[w]--; tot--;
              }
            }
            for (int i = 0; i < n; i++) {
              vi.push_back({running[i]->seq.get(), {anchor[i]}, true});
              for (int j = 0; j < kk[i]; j++) vi.back().toks.push_back(d[i][j]);
              any += kk[i];
            }
            if (any > 0) {
              ch_pos = -1;
              std::vector<int> pk(65);  // every verified row of the step (<= 64 head rows; copy rounds may be deeper than kq)
              int rows = 0;
              for (int i = 0; i < n; i++) rows += kk[i] + 1;
              if (smp && logits.size() < (size_t)rows * m.V) logits.resize((size_t)rows * m.V);
              m.step(vi, smp ? logits.data() : nullptr, pk.data());
              sp_msteps++;
              std::vector<int> acc(n), t0s(n);
              std::vector<DsSeq*> sqs(n);
              for (int i = 0, r0 = 0, t0 = 0; i < n; r0 += kk[i] + 1, t0 += m.rows_out[i], i++) {  // r0: pick rows; t0: tap rows
                Req& rq = *running[i];
                int a = 0;
                if (rq.plain_greedy()) {
                  while (a < kk[i] && d[i][a] == pk[r0 + a]) a++;
                } else {
                  for (;;) {
                    bool ac = false;
                    const int t = spec_pick(logits.data() + (size_t)(r0 + a) * m.V, m.V, rq, a < kk[i] ? d[i][a] : -1, &ac);
                    if (!ac) { pk[r0 + a] = t; break; }  // the row's token is now the sampled one
                    a++;
                  }
                  ss_rounds++; ss_acc += a; ss_drafted += kk[i];
                }
                acc[i] = a + 1; t0s[i] = t0; sqs[i] = running[i]->seq.get();
                if (!batch_dr) { m.verify_keep(*sqs[i], P[i], a + 1); dr->ingest(*sqs[i], t0, P[i], a + 1); }
              }
              if (batch_dr) dr->keep_ingest_many(sqs.data(), t0s.data(), P.data(), acc.data(), n);
              for (int i = 0, r0 = 0; i < n; r0 += kk[i] + 1, i++) {
                Req& r = *running[i];
                const int a = acc[i] - 1;
                sp_mrounds++; sp_macc += a; sp_mrows += kk[i] + 1;
                if (iscp[i]) { cp_rounds++; cp_acc += a; cp_drafted += kk[i]; copy_note(r, a, kk[i]); }
                for (int j = 0; j <= a && !r.finished; j++) emit(r, j < a ? d[i][j] : pk[r0 + a]);
              }
              return;
            }
          }
        }
        // one step: decode rows first, then prefill chunks up to the budget
        std::vector<Dsv41::Item> items;
        std::vector<Req*> who;
        int budget = step_tokens;
        // DS_CLASS: this step's class. 0 = the decode rows, 1 = one request's prompt chunk, 2 = mixed (DS_CLASS=0).
        int n_dec = 0, n_pf = 0;
        for (auto& r : running) (r->done_pref == (int)r->prompt.size() ? n_dec : n_pf)++;
        const int pass = !cls ? 2 : n_pf == 0 || (round_open && n_dec > dec_cap) ? 0 : n_dec == 0 ? 1 : dec_run >= dec_per_pf ? 1 : 0;
        // the prefilling request after the one served last, in admission order (skip: one that ends its prompt now)
        auto pf_turn = [&](uint64_t last, const Req* skip) {
          Req *first = nullptr, *next = nullptr;
          for (auto& r : running) {
            if (r->done_pref == (int)r->prompt.size() || r == skip) continue;
            if (!first || r->adm < first->adm) first = r;
            if (r->adm > last && (!next || r->adm < next->adm)) next = r;
          }
          return next ? next : first;
        };
        Req* turn = pass == 1 ? pf_turn(last_adm, nullptr) : nullptr;
        if (pass == 0 && n_dec > dec_cap) {  // the next dec_cap requests of this round (admission order)
          int left = 0;
          for (auto& r : running) left += r->done_pref == (int)r->prompt.size() && r->dround < dround;
          if (left == 0) { dround++; left = n_dec; }
          for (auto& r : running)
            if (r->done_pref == (int)r->prompt.size() && r->dround < dround && (int)items.size() < dec_cap) {
              items.push_back({r->seq.get(), {r->gen.back()}}); who.push_back(r); r->dround = dround;
            }
          round_open = left > (int)items.size();
        } else if (pass != 1) {
          round_open = false;
          for (auto& r : running)
            if (r->done_pref == (int)r->prompt.size()) { items.push_back({r->seq.get(), {r->gen.back()}}); who.push_back(r); budget--; }
        }
        if (pass == 1) budget = step_tokens;
        if (pass != 0)
        for (auto& r : running) {
          if (r->done_pref == (int)r->prompt.size() || budget <= 0) continue;
          if (pass == 1 && r != turn) continue;
          const int k = mid_cut(*r, std::min(budget, (int)r->prompt.size() - r->done_pref));
          items.push_back({r->seq.get(), std::vector<int>(r->prompt.begin() + r->done_pref, r->prompt.begin() + r->done_pref + k), false,
                           r->done_pref + k == (int)r->prompt.size() || r->done_pref + k == r->snap_mid, emb_at(*r, r->done_pref)});
          who.push_back(r);
          budget -= k;
        }
        // A step whose rows after the cone would pass the scratch (step rows + one cone) loses its last prompt chunks
        // to the next step, instead of Dsv41::step aborting the server. With this loop's plan it cannot happen (only
        // the request that follows a prompt end in a step can be mid-prompt, so a step holds at most one stale
        // prompt-end chunk: at most 2541 + 2047 rows of 4597); the check is for plans that change.
        while (items.size() > 1 && !m.fits(items) && who.back()->done_pref < (int)who.back()->prompt.size()) {
          fprintf(stderr, "ds_server: step of %zu items would have %d rows after the cone (max %d): request %llu's chunk of %zu rows waits a step\n",
                  items.size(), m.rows_after(items), m.max_rows, (unsigned long long)who.back()->id, items.back().toks.size());
          items.pop_back(); who.pop_back();
        }
        uint64_t turn_last = turn ? turn->adm : 0;  // the last request served by this chunk step
        // A chunk packs only above every row threshold a step routes by: alone, a chunk of <= DS_GATHER_ROWS (64) rows
        // takes the routed experts' gather GEMVs and packed it would take the expert GEMM (pack1 ragl: 33 and 64 rows
        // differ, 128 / 255 / 511 / 1000 equal); the row kernels (DS_ROWS <= 32) sit below that.
        const int pack_min = std::max(32, m.gather_rows);
        if (pass == 1 && pack && turn && items.size() == 1 && (int)items[0].toks.size() > pack_min) {
          int used = (int)items[0].toks.size();
          std::vector<Req*> pf;  // the other prefilling requests, in turn order after `turn`
          for (auto& r : running) if (r->done_pref < (int)r->prompt.size() && r != turn) pf.push_back(r);
          std::sort(pf.begin(), pf.end(), [&](Req* a, Req* b) {
            const bool wa = a->adm < turn->adm, wb = b->adm < turn->adm;  // those before `turn` come after the wrap
            return wa != wb ? wb : a->adm < b->adm;
          });
          for (Req* r : pf) {
            const int k = mid_cut(*r, std::min(step_tokens, (int)r->prompt.size() - r->done_pref));  // its cut when alone
            if (k <= pack_min || used + k > step_tokens) break;  // turn order is kept: stop at the first that does not fit
            items.push_back({r->seq.get(), std::vector<int>(r->prompt.begin() + r->done_pref, r->prompt.begin() + r->done_pref + k), false,
                             r->done_pref + k == (int)r->prompt.size() || r->done_pref + k == r->snap_mid, emb_at(*r, r->done_pref)});
            who.push_back(r);
            if (!m.fits(items)) { items.pop_back(); who.pop_back(); break; }
            used += k; turn_last = r->adm; packed_chunks++;
          }
        }
        if (items.empty()) return;
        logits.resize(items.size() * (size_t)m.V);
        if (!no_prefetch && cls && pass == 1 && items.size() > 1) m.pf_next.clear();  // packed: no prediction
        else if (!no_prefetch && cls) {  // Engram rows of the next step's chunk, when the next step is a chunk step
          // After this step: the chunk's request has moved on (or decodes); a decode step leaves the prompts as they are.
          const bool ends = turn && turn->done_pref + (int)items[0].toks.size() == (int)turn->prompt.size();
          const int nd1 = n_dec + (ends ? 1 : 0), np1 = n_pf - (ends ? 1 : 0);
          const int run1 = pass == 1 ? 0 : round_open ? -1 : dec_run + 1;  // -1: the next step is this round's
          std::vector<Dsv41::EgPrefetch> next;
          if (np1 > 0 && !round_open && (nd1 == 0 || run1 >= dec_per_pf)) {
            Req* nx = pf_turn(pass == 1 ? turn->adm : last_adm, ends ? turn : nullptr);
            if (nx) {
              const int p0 = nx->done_pref + (nx == turn ? (int)items[0].toks.size() : 0);
              const int k = std::min(step_tokens, (int)nx->prompt.size() - p0);
              Dsv41::EgPrefetch q;
              q.s = nx->seq.get(); q.p0 = p0;
              q.toks.assign(nx->prompt.begin() + p0, nx->prompt.begin() + p0 + k);
              for (int p = p0 - 3; p < p0 + k; p++) q.ctx.push_back(p >= 0 ? nx->prompt[p] : 0);
              next.push_back(std::move(q));
            }
          }
          m.pf_next = std::move(next);
        } else if (!no_prefetch) {  // Engram rows of the chunk each prefilling request takes next (the step after this one)
          std::vector<Dsv41::EgPrefetch> next;
          int nb = step_tokens;
          for (auto& r : running) if (r->done_pref == (int)r->prompt.size()) nb--;  // decoding requests' rows
          for (size_t i = 0; i < items.size() && nb > 0; i++) {
            Req& r = *who[i];
            if (r.done_pref >= (int)r.prompt.size()) continue;
            const int p0 = r.done_pref + (int)items[i].toks.size(), left = (int)r.prompt.size() - p0;
            if (left <= 0) { nb--; continue; }  // it decodes next
            const int k = std::min(nb, left);
            Dsv41::EgPrefetch q;
            q.s = r.seq.get(); q.p0 = p0;
            q.toks.assign(r.prompt.begin() + p0, r.prompt.begin() + p0 + k);
            for (int p = p0 - 3; p < p0 + k; p++) q.ctx.push_back(p >= 0 ? r.prompt[p] : 0);
            next.push_back(std::move(q));
            nb -= k;
          }
          m.pf_next = std::move(next);
        }
        bool greedy = true;
        for (Req* q : who) greedy = greedy && q->plain_greedy();
        std::vector<int> picks(items.size());
        if (greedy) m.step(items, nullptr, picks.data());  // GPU argmax, no logits copy
        else m.step(items, logits.data());
        (pass == 0 ? steps_dec : pass == 1 ? steps_pf : steps_mix)++;
        if (pass == 1) { dec_run = 0; last_adm = turn_last; } else if (pass == 0 && !round_open && dec_run < (1 << 20)) dec_run++;
        // DS_DSPARK_SEQS > 1: a plain decode step of at most that many requests also gives the drafter their new rows, so
        // a later drafted round drafts from a complete context (drafts only; the step's tokens are already chosen)
        if (dr && dspark_seqs > 1 && pass != 1 && n_dec <= dspark_seqs) {
          std::vector<DsSeq*> iq;
          std::vector<int> ir, ip;
          for (size_t i = 0, r0 = 0; i < items.size(); r0 += m.rows_out[i], i++) {
            Req& q = *who[i];
            if (q.done_pref < (int)q.prompt.size() || m.rows_out[i] != 1) continue;
            iq.push_back(q.seq.get()); ir.push_back((int)r0); ip.push_back(q.seq->pos - 1);
          }
          if (!iq.empty()) dr->ingest_many(iq.data(), ir.data(), ip.data(), (int)iq.size());  // one wait (same kernels)
        }
        if (dr)  // DSpark context: the last rows of every prompt chunk (taps rows follow the items' rows at the step's end)
          for (size_t i = 0, r0 = 0; i < items.size(); r0 += m.rows_out[i], i++) {
            Req& q = *who[i];
            if (q.done_pref >= (int)q.prompt.size() || (m.cone_mid > 0 && !items[i].prompt_end)) continue;
            const int n = m.rows_out[i], kk = std::min(n, 128), end = q.done_pref + (int)items[i].toks.size();
            dr->ingest(*q.seq, (int)r0 + n - kk, end - kk, kk);
          }
        for (size_t i = 0; i < items.size(); i++) {
          Req& r = *who[i];
          if (r.done_pref < (int)r.prompt.size()) {
            r.done_pref += (int)items[i].toks.size();
            if (r.done_pref == r.snap_mid) {  // the start of the last user turn: the state a different question resumes from
              if (!r.msnap) r.msnap = std::make_unique<DsSnap>();
              m.snapshot(*r.seq, *r.msnap);
            }
            if (r.done_pref < (int)r.prompt.size()) continue;
            if (!r.snap) r.snap = std::make_unique<DsSnap>();
            m.snapshot(*r.seq, *r.snap);  // the prompt's end: where the next turn of this conversation resumes
          }
          emit(r, greedy ? picks[i] : sample(logits.data() + i * (size_t)m.V, m.V, r),
               greedy ? nullptr : logits.data() + i * (size_t)m.V);
        }
      };
      e.gone = [&] {
        printf("ds_server: client disconnected; steps so far: %llu decode, %llu prompt chunk, %llu mixed (DS_CLASS %d, DS_DEC_PER_PF %d; %llu chunks packed beside another)\n",
               steps_dec, steps_pf, steps_mix, (int)cls, dec_per_pf, packed_chunks);
        if (copy_max > 0)
          printf("ds_server: copy drafts: %zu request rounds, %zu of %zu drafts accepted\n", cp_rounds, cp_acc, cp_drafted);
        if (spec_sample)
          printf("ds_server: DS_SPEC_SAMPLE: %zu sampled drafted request rounds, %zu of %zu drafts accepted\n", ss_rounds, ss_acc, ss_drafted);
        if (copy_hybrid)
          printf("ds_server: DSpark + copy tails: %zu rounds, %zu of %zu tail drafts accepted\n", hy_rounds, hy_acc, hy_drafted);
        if (live_reuse) printf("ds_server: DS_LIVE_REUSE: %zu turns resumed after the previous reply\n", live_hits);
        if (sp_msteps)
          printf("ds_server: dspark rounds of 2+ requests: %zu steps, %zu request rounds, %zu drafts accepted of %zu verified rows (%.2f tokens a request round)\n",
                 (size_t)sp_msteps, sp_mrounds, sp_macc, sp_mrows, sp_mrounds ? 1.0 + (double)sp_macc / sp_mrounds : 0.0);
        fflush(stdout);
      };
      srv::serve(e, fd, max_out, out_stall);
    }
  }
  return 0;
}

// Host test of the scheduler's snapshot eviction and SNAP_KEEP_GAP (fn-decode c39), on the REAL Scheduler
// (src/core/scheduler.h, unmodified) driven through step() with a stub model and backend: no GPU, no weights.
//
// The stub model keeps each state slot as the list of tokens folded into it (copy_slot copies it, zero_slot clears
// it, encode_step appends a step's rows and checks that the slot was at the step's first position), and samples the
// next token of a scripted conversation, so the test also checks that every restore and snapshot holds the state of
// exactly the tokens on its trie chain.
//
// Scenario (fresh Scheduler per run, 256 KV blocks, no drafter, gen_snap on, SNAP_GEN 128, other knobs at defaults):
//   1. agent A: a 1,290-token prompt (prompt-end snapshot at 1,248), a 310-token reply ending on a block boundary
//      (1,600 = 50 blocks): decode snapshots mid-reply (1,312 .. 1,536) and the slot donated at finish() at 1,600.
//   2. agent C (14-slot runs): a second chain whose turn fills the remaining slots.
//   3. agent B: every slot is taken, so its admission and snapshots evict through redundant_victim().
//   4. A's follow-up: either prompt + reply minus the reply's last 2 tokens (the Qwen3.8 template's |trim) + 100 new
//      tokens ("trimmed"), or prompt + the full reply + 100 new tokens ("exact").
// Regression test (fn-decode §33, main 24 Nov): run by tools/release_gate.sh and the landing gate. The fleet cases force the
// follow-up cache miss (Mechanism B) with SNAP_KEEP_LIVE=0 and require 0 misses with the default rule, at 64 agents (128
// snapshot slots) and at the Studio's 160-agent shape (288, and the 1-per-agent edge). ~17 s, host only.
// Asserts (14 slots): SNAP_KEEP_GAP=0 trimmed resumes far back (the bug, reproduced), SNAP_KEEP_GAP=64 trimmed
// resumes at a snapshot >= 64 tokens before the reply's end and close to it, exact resumes at 1,600 in both settings.
// Every run, after every step: slot accounting (free + snapshots + running == slots, every slot id exactly once,
// snapshot_count right) and slot contents. 4-slot runs (A and B only) are printed, not asserted: see main().
//   clang++ -std=c++20 -g -O1 -fsanitize=address,undefined -Isrc tools/snapgap_test.cc -o build/snapgap_test && build/snapgap_test
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

#include "core/scheduler.h"

static int fails = 0, total = 0;
#define CHECK(c, ...) do { total++; if (!(c)) { fails++; printf("FAIL (line %d): ", __LINE__); printf(__VA_ARGS__); printf("\n"); } } while (0)

// ---- the scripted conversation: token values carry their script key (tok / kKeySpan) ----
constexpr int kVocab = 65536, kKeySpan = 256, kStop = kVocab - 1;  // key 255 is reserved for the stop token
static std::map<int, std::vector<int>> g_scripts;                   // key -> tokens at absolute positions
static int tok(int key, int p) { return key * kKeySpan + 1 + (p * 131 + key * 7919) % 250; }
static void extend(std::vector<int>& v, int key, int upto) { for (int p = (int)v.size(); p < upto; p++) v.push_back(tok(key, p)); }

// ---- stub backend ----
struct StubRec final : ops::StepRecorder {
  std::vector<std::function<void()>> ops;
  void run() { for (auto& f : ops) f(); ops.clear(); }
  void end_pass() override {}
  void flush() override { run(); }
  void wait_flushed() override {}
  void submit() override { run(); }
  void wait() override {}
  std::string error() override { return ""; }
  double gpu_ms() const override { return 0; }
  void report_parts(FILE*) const override {}
};
struct StubBackend final : ops::Backend {
  ops::Formats f;
  const char* name() const override { return "stub"; }
  ops::Buffer alloc(size_t, ops::Usage) override { return {}; }
  void release(ops::Buffer&) override {}
  void upload(const ops::Buffer&, size_t, const void*, size_t) override {}
  ops::MemInfo mem() const override { return {}; }
  const ops::Formats& formats() const override { return f; }
  core::DeviceCaps caps() const override { return {}; }
  std::unique_ptr<ops::StepRecorder> begin_step() override { return std::make_unique<StubRec>(); }
};
struct StubHooks final : StepHooks {
  int split() const override { return 0; }
  void set_split(int) override {}
  void set_no_split(bool) override {}
  int ane_rows(int) const override { return 0; }
};

// ---- stub model ----
struct StubModel final : Model {
  core::Capacity cap;
  core::CacheLayout L;
  StubHooks hk;
  std::vector<std::vector<int>> state;  // per slot: the tokens folded into it
  core::StepHost h;                     // the planned step (copied at set_batch)
  std::vector<uint16_t> logits;
  std::vector<int> pred, out_base, commit, emit;
  std::string err;
  StubModel(int slots, int blocks, int max_seqs = 8) {
    cap.max_tokens = 4096, cap.max_seqs = max_seqs, cap.n_slots = slots, cap.n_blocks = blocks, cap.max_blocks = 128;
    state.resize(slots);
    core::CacheSpec kv;
    kv.name = "L0.k", kv.pool = 0, kv.row_elems = 8;
    L.specs.push_back(kv);
    core::CacheSpec st;  // recurrent state: the model is not stateless, so resumes need a snapshot slot
    st.kind = core::CacheKind::SlotRecurrent, st.name = "gdn0.ssm", st.per_slot = 64;
    L.specs.push_back(st);
  }
  core::ModelInfo info() const override { core::ModelInfo i; i.family = "qwen35"; i.vocab = kVocab; i.hidden = 16; return i; }
  const core::CacheLayout& layout() const override { return L; }
  void block_regions(int, const core::RegionFn&) override {}
  void slot_regions(int, const core::RegionFn&) override {}
  core::DeviceCaps caps() const override { return {}; }
  core::Capacity capacity() const override { return cap; }
  size_t slot_bytes() const override { return L.slot_bytes(); }
  void alloc_kv(int) override {}
  void copy_slot(ops::StepRecorder& r, int src, int dst) override {
    static_cast<StubRec&>(r).ops.push_back([this, src, dst] { state[dst] = state[src]; });
  }
  void zero_slot(ops::StepRecorder& r, int s) override { static_cast<StubRec&>(r).ops.push_back([this, s] { state[s].clear(); }); }
  void copy_page(ops::StepRecorder&, int, int) override {}
  void enable_spec(const std::vector<int>&, int, int) override {}
  void set_verify(bool) override {}
  core::SpecCaps spec_caps() const override { core::SpecCaps c; c.max_out = 1024; return c; }
  // Plan: one output row per sequence (no drafter), whose argmax is the script's next token.
  int set_batch(const core::StepHost& sh) override {
    h = sh;
    const int S = h.S(), n_out = (int)h.logit_rows.size();
    logits.assign((size_t)n_out * kVocab, 0);
    pred.assign(n_out, 0), out_base.assign(S, 0), commit.assign(S, 0), emit.assign((size_t)S * kMaxBlock, 0);
    for (int o = 0; o < n_out; o++) {
      const int r = h.logit_rows[o], t = h.tokens[r], p = h.row_pos[r];
      out_base[h.row_seq[r]] = o;
      auto it = g_scripts.find(t / kKeySpan);
      int next = kStop;
      if (it == g_scripts.end() || p >= (int)it->second.size() || it->second[p] != t) err = "row token not in its script";
      else if (p + 1 < (int)it->second.size()) next = it->second[p + 1];
      pred[o] = next;
      logits[(size_t)o * kVocab + next] = 0x3F80;  // bf16 1.0; every other logit 0
    }
    return h.T();
  }
  void set_tree(int, int, const Tree&) override {}
  void encode_step(ops::StepRecorder& r, int, int) override {
    static_cast<StubRec&>(r).ops.push_back([this, hh = h] {
      for (int j = 0; j < hh.S(); j++) {
        auto& st = state[hh.seq_slot[j]];
        if ((int)st.size() != hh.seq_ctx0[j] && err.empty())
          err = "slot " + std::to_string(hh.seq_slot[j]) + " holds " + std::to_string(st.size()) + " tokens, step starts at " +
                std::to_string(hh.seq_ctx0[j]);
        st.insert(st.end(), hh.toks(j), hh.toks(j) + hh.n(j));
      }
    });
  }
  core::StepResult result(int T, int S) const override {
    core::StepResult r;
    r.T = T, r.S = S, r.n_out = (int)pred.size(), r.vocab = kVocab;
    r.pred = pred.data(), r.out_base = out_base.data(), r.commit = commit.data();
    r.emit = const_cast<int*>(emit.data()), r.logits = logits.data();
    return r;
  }
  StepHooks& hooks() override { return hk; }
};

// ---- helpers over the real Scheduler ----
static std::vector<int> chain_tokens(const Scheduler& sc, int id) {
  std::vector<int> ids;
  for (int x = id; x >= 0; x = sc.cache.nodes.at(x).parent) ids.push_back(x);
  std::vector<int> t;
  for (auto it = ids.rbegin(); it != ids.rend(); ++it) {
    const auto& n = sc.cache.nodes.at(*it);
    t.insert(t.end(), n.tokens.begin(), n.tokens.end());
  }
  return t;
}
// Slot accounting and state contents: every slot exactly once among free / snapshot / running, the counter right,
// every snapshot's slot holding its chain's tokens, every running sequence's slot its computed tokens.
static void invariants(Scheduler& sc, StubModel& m, const char* where) {
  const int S = sc.mcap.n_slots;
  std::vector<int> seen(S, 0);
  int snaps = 0;
  for (int s : sc.free_slots) seen[s]++;
  for (auto& [id, n] : sc.cache.nodes)
    if (n.snapshot >= 0) {
      snaps++, seen[n.snapshot]++;
      CHECK(m.state[n.snapshot] == chain_tokens(sc, id), "%s: snapshot at %d: its slot holds %zu tokens of another history",
            where, n.depth * KV_BLOCK, m.state[n.snapshot].size());
    }
  for (auto& r : sc.running) {
    seen[r.slot]++;
    CHECK(std::equal(r.tokens.begin(), r.tokens.begin() + r.computed, m.state[r.slot].begin(), m.state[r.slot].end()),
          "%s: running sequence's slot does not hold its computed tokens", where);
  }
  for (int s = 0; s < S; s++) CHECK(seen[s] == 1, "%s: slot %d appears %d times", where, s, seen[s]);
  CHECK(snaps == sc.snapshot_count, "%s: %d snapshots in the trie, snapshot_count %d", where, snaps, sc.snapshot_count);
  CHECK((int)sc.free_slots.size() + sc.snapshot_count + (int)sc.running.size() == S,
        "%s: free %zu + snapshots %d + running %zu != %d slots", where, sc.free_slots.size(), sc.snapshot_count,
        sc.running.size(), S);
  CHECK(m.err.empty(), "%s: model: %s", where, m.err.c_str());
}
// Each chain (root -> leaf) with its snapshot positions; * = gap_end mark (SNAP_KEEP_GAP), p = pe mark.
static void print_trie(const Scheduler& sc) {
  for (auto& [id, n] : sc.cache.nodes) {
    if (n.children) continue;
    std::vector<int> ids;
    for (int x = id; x >= 0; x = sc.cache.nodes.at(x).parent) ids.push_back(x);
    const int key = sc.cache.nodes.at(ids.back()).tokens[0] / kKeySpan;
    printf("    chain key %d, %d blocks (%d tokens), snapshots at:", key, n.depth, n.depth * KV_BLOCK);
    for (auto it = ids.rbegin(); it != ids.rend(); ++it) {
      const auto& a = sc.cache.nodes.at(*it);
      if (a.snapshot >= 0)
        printf(" %d%s%s", a.depth * KV_BLOCK, a.gap_end >= 0 ? "*" : "", a.pe ? "p" : "");
    }
    printf("\n");
  }
  printf("    free slots %zu, snapshots %d; dropped so far: %llu inner (redundant / oldest), %llu with their leaf\n",
         sc.free_slots.size(), sc.snapshot_count, (unsigned long long)sc.adm_drop_slot, (unsigned long long)sc.adm_drop_leaf);
}

struct Done { int cached = -1, completion = 0; std::string reason; };
static Request req(uint64_t id, const std::vector<int>& prompt) {
  Request r;
  r.id = id, r.prompt = prompt, r.max_tokens = 2000, r.stop_ids = {kStop}, r.gen_snap = true;
  return r;
}
static void run_to_idle(Scheduler& sc, StubModel& m, const char* where) {
  for (int n = 0; !sc.idle(); n++) {
    if (n > 100000) { CHECK(false, "%s: did not finish", where); return; }
    sc.step();
    invariants(sc, m, where);
  }
}

// Constants of the scenario.
constexpr int kA = 1, kB = 2, kTrim = 3, kExact = 4, kC = 5;
constexpr int P_A = 1290, E_A = 1600;  // A's prompt, and its reply's end (50 blocks: R = 310)
constexpr int P_B = 700, E_B = 1024;
constexpr int kNew = 100, kTrimmed = 2;

// One fresh Scheduler: A's turn, (C's turn,) B's turn, then A's follow-up. Returns the follow-up's resume position.
static int scenario(int keep_gap, bool exact, int slots, bool with_c) {
  setenv("SNAP_KEEP_GAP", std::to_string(keep_gap).c_str(), 1);
  printf("\n== %d slots%s, SNAP_KEEP_GAP=%d, follow-up %s ==\n", slots, with_c ? ", agents A, C, B" : ", agents A, B", keep_gap,
         exact ? "extends the full reply exactly" : "drops the reply's last 2 tokens (template |trim)");
  StubModel m(slots, 256);
  StubBackend be;
  Scheduler sc(m, be, /*max_running=*/4, /*step_tokens=*/512);
  CHECK(sc.keep_gap == keep_gap && !sc.stateless && sc.redundant_evict && sc.snap_gen == 128, "scheduler knobs as set");
  std::map<uint64_t, Done> done;
  sc.emit = [&](const Event& e) {
    if (e.done) done[e.id] = {e.cached_tokens, e.completion_tokens, e.reason};
  };

  // 1-2. Agent A: prompt, reply to 1,600 (a block boundary), then the stop token.
  std::vector<int> a;
  extend(a, kA, E_A);
  g_scripts.clear();
  g_scripts[kA] = a;
  sc.submit(req(1, std::vector<int>(a.begin(), a.begin() + P_A)));
  run_to_idle(sc, m, "A");
  CHECK(done[1].reason == "stop" && done[1].completion == E_A - P_A + 1, "A: %d tokens, %s", done[1].completion, done[1].reason.c_str());
  printf("  after A's turn (prompt %d, reply to %d):\n", P_A, E_A);
  print_trie(sc);

  // Agent C (same shape as B): a second chain with redundant snapshots, newer than A's, taken while slots were free.
  if (with_c) {
    std::vector<int> c;
    extend(c, kC, E_B);
    g_scripts[kC] = c;
    sc.submit(req(4, std::vector<int>(c.begin(), c.begin() + P_B)));
    run_to_idle(sc, m, "C");
    CHECK(done[4].reason == "stop", "C finished");
    printf("  after C's turn (prompt %d, reply to %d):\n", P_B, E_B);
    print_trie(sc);
  }
  // 3. Agent B: with every slot taken, its snapshots evict (redundant_victim first).
  std::vector<int> b;
  extend(b, kB, E_B);
  g_scripts[kB] = b;
  sc.submit(req(2, std::vector<int>(b.begin(), b.begin() + P_B)));
  run_to_idle(sc, m, "B");
  CHECK(done[2].reason == "stop", "B finished");
  printf("  after B's turn (prompt %d, reply to %d):\n", P_B, E_B);
  print_trie(sc);

  // 4. A's follow-up.
  const int key = exact ? kExact : kTrim;
  std::vector<int> f(a.begin(), a.begin() + (exact ? E_A : E_A - kTrimmed));
  const int P_F = (int)f.size() + kNew;
  extend(f, key, P_F);
  std::vector<int> fs = f;
  extend(fs, key, P_F + 8);  // a short reply
  g_scripts[key] = fs;
  sc.submit(req(3, f));
  run_to_idle(sc, m, "follow-up");
  const int resume = done[3].cached;
  printf("  follow-up: %d prompt tokens (shares %d with A's chain): resumed at %d, recomputed %d\n", P_F,
         exact ? E_A : E_A - kTrimmed, resume, P_F - resume);
  print_trie(sc);
  return resume;
}

// ---- Fleet (fn-decode §33, Mechanism B): N agents with unique long prompts primed at once, then rounds of follow-ups ----
// Mirrors quick64 at 64 x 16k on the Studio (scaled down): every agent's prompt is its own (a nonce at the start), all N
// are submitted together, prefill runs in step_tokens chunks while the agents that finished their prompt decode beside
// it (primes arriving while others decode), each turn's reply ends at max_tokens ("length", so a finish lands on a
// block boundary only for some agents and donation is not guaranteed), and slots = N running + `snaps` snapshot slots
// (the server's max_running + snapshots). Each follow-up = the previous turn's prompt + its reply + new tokens (exact,
// as with INFERD_GEN_IDS=1). A follow-up "misses" when it resumes before its previous turn's prompt-end snapshot point:
// on the Studio that was a ~16k re-prefill beside 63 decoders.
struct FleetResult { int misses = 0, followups = 0, worst_gap = 0; unsigned long long drop_inner = 0, drop_leaf = 0, refused = 0; };
static int g_prime_mode = 0;  // 0: every prime reply 64 tokens (quick64); 1: 8-64 tokens (early finishers)
static int prime_len(int i) { return g_prime_mode ? 8 + (i * 23) % 57 : 64; }
static FleetResult fleet(int n, int snaps, int rounds, int step_tokens, const char* label, bool verbose = false, int late = 0,
                         int late_steps = 1) {
  printf("\n== fleet %s: %d agents, %d running + %d snapshot slots, step %d tokens, %d follow-up rounds, %d late by %d steps ==\n",
         label, n, n, snaps, step_tokens, rounds, late, late_steps);
  g_prime_mode = getenv("FLEET_PRIME") ? atoi(getenv("FLEET_PRIME")) : 0;
  if (getenv("FLEET_SNAP_GEN")) setenv("SNAP_GEN", getenv("FLEET_SNAP_GEN"), 1);
  StubModel m(n + snaps, 16384, n);
  StubBackend be;
  Scheduler sc(m, be, /*max_running=*/n, step_tokens);
  g_scripts.clear();
  std::map<uint64_t, Done> done;
  std::map<uint64_t, std::vector<int>> gen;
  sc.emit = [&](const Event& e) {
    auto& g = gen[e.id];
    g.insert(g.end(), e.tokens.begin(), e.tokens.end());
    if (e.done) done[e.id] = {e.cached_tokens, e.completion_tokens, e.reason};
  };
  std::vector<std::vector<int>> conv(n);  // agent i's conversation so far (prompt + reply of its last turn)
  std::vector<int> pe(n, 0);              // its last turn's prompt-end snapshot point
  FleetResult res;
  for (int k = 0; k <= rounds; k++) {
    std::vector<uint64_t> ids(n);
    std::vector<Request> reqs(n);
    for (int i = 0; i < n; i++) {
      // One script per agent (key 1 + i): every turn's prompt is a prefix of it (its replies are the script's own next
      // tokens), so follow-ups extend the cached chain exactly and up to 254 agents fit the stub's key space.
      const int key = 1 + i;
      std::vector<int> p = conv[i];
      const int add = k == 0 ? 520 + (i * 37) % 64 : 40 + (i * 13) % 24;  // primes 520-583 tokens, new turns 40-63
      extend(p, key, (int)p.size() + add);
      if (k == 0) { std::vector<int> script; extend(script, key, 4000); g_scripts[key] = script; }
      Request r = req(ids[i] = 1000 * (k + 1) + i, p);
      r.max_tokens = k == 0 ? prime_len(i) : 48 + (i * 29) % 80;  // replies cut by max_tokens
      reqs[i] = r;
      conv[i] = p;
    }
    // Follow-ups: the last `late` agents' requests arrive `late_steps` steps after the others (HTTP stragglers: on the
    // Studio 58 of 64 were admitted in one step and 5 the step after, once the 58 had taken their prompt-end snapshots).
    const int n_late = k > 0 ? late : 0;
    for (int i = 0; i < n - n_late; i++) sc.submit(reqs[i]);
    for (int s = 0; s < late_steps && n_late; s++) { sc.step(); invariants(sc, m, label); }
    for (int i = n - n_late; i < n; i++) sc.submit(reqs[i]);
    run_to_idle(sc, m, label);
    int rmiss = 0, rworst = 0;
    for (int i = 0; i < n; i++) {
      const Done& d = done[ids[i]];
      CHECK(d.reason == "length", "%s: round %d agent %d finished with %s", label, k, i, d.reason.c_str());
      if (k > 0) {
        res.followups++;
        const int gap = pe[i] - d.cached;
        if (gap > 0) {
          rmiss++, rworst = std::max(rworst, (int)conv[i].size() - d.cached);
          if (verbose) printf("  round %d agent %d: resumed at %d, previous prompt end %d (recomputed %zu)\n", k, i, d.cached, pe[i],
                              conv[i].size() - d.cached);
        }
      }
      pe[i] = ((int)conv[i].size() - 16) / KV_BLOCK * KV_BLOCK;
      conv[i].insert(conv[i].end(), gen[ids[i]].begin(), gen[ids[i]].end());
    }
    printf("  %s %d: %d of %d agents missed their cached context (largest re-prefill %d tokens); dropped so far %llu inner, %llu with their leaf\n",
           k ? "round" : "prime", k, rmiss, k ? n : 0, rworst, (unsigned long long)sc.adm_drop_slot, (unsigned long long)sc.adm_drop_leaf);
    res.misses += rmiss, res.worst_gap = std::max(res.worst_gap, rworst);
  }
  res.drop_inner = sc.adm_drop_slot, res.drop_leaf = sc.adm_drop_leaf, res.refused = sc.stat_snap_refused;
  return res;
}

int main() {
  // Only the knobs this test sets: the rest at their registry defaults.
  for (const char* k : {"SNAP_KEEP_GAP", "SNAP_KEEP_PE", "SNAP_KEEP_LIVE", "SNAP_REDUNDANT", "SNAP_GEN", "SNAP_GEN_FORCE", "SNAP_BRANCH_MIN",
                        "MID_SNAP", "FANOUT_MIN", "PREFIX_ANY", "INFERD_DEBUG", "SPILL_DIR", "EVICT_BATCH", "ADMIT_RESERVE"})
    unsetenv(k);

  // FLEET_SWEEP=1: the misses table only (no asserts): agents x snapshot slots x step x late arrivals, old rule vs c43.
  if (getenv("FLEET_SWEEP")) {
    const int n = getenv("FLEET_N") ? atoi(getenv("FLEET_N")) : 160;
    printf("SWEEP agents %d | snapshots | step | late | old misses (r1/r2/r3 total, leaf drops) | c43 misses\n", n);
    for (int snaps : {n / 2, (n * 3) / 4, n, (n * 5) / 4, (n * 3) / 2, (n * 9) / 5, 2 * n})
      for (int st : {256, 1024})
        for (int late : {0, 6, 16}) {
          FleetResult r[2];
          for (int kl = 0; kl < 2; kl++) {
            setenv("SNAP_KEEP_LIVE", kl ? "1" : "0", 1);
            r[kl] = fleet(n, snaps, 3, st, kl ? "c43" : "old", false, late);
          }
          unsetenv("SNAP_KEEP_LIVE");
          printf("SWEEP %d | %d (%.2f / agent) | %d | %d | %d of %d (%llu leaf) | %d of %d (%llu leaf, %llu refused)\n", n, snaps,
                 (double)snaps / n, st, late, r[0].misses, r[0].followups, r[0].drop_leaf, r[1].misses, r[1].followups,
                 r[1].drop_leaf, r[1].refused);
          fflush(stdout);
        }
    return 0;
  }
  // Main case: 14 slots. A's turn fills 7 (6 snapshots + its donated slot), C's the other 7, so B's 7 slot needs
  // (admission, prompt end, 5 decode snapshots) all go through redundant_victim.
  const int off_trim = scenario(0, false, 14, true);
  const int on_trim = scenario(64, false, 14, true);
  const int off_exact = scenario(0, true, 14, true);
  const int on_exact = scenario(64, true, 14, true);
  // Recorded, not asserted (beyond the invariants): 4 slots and one other agent. A sequence's snapshot_at marks its
  // whole chain pending before it evicts, so neither A nor B can drop their own chain's redundant snapshots; B's
  // pressure then falls on A's leaf too, and even the exact follow-up re-prefills. The knob cannot help there.
  const int t_off_trim = scenario(0, false, 4, false);
  const int t_on_trim = scenario(64, false, 4, false);
  const int t_off_exact = scenario(0, true, 4, false);
  const int t_on_exact = scenario(64, true, 4, false);
  printf("\n4 slots (recorded): trimmed =0: %d, =64: %d | exact =0: %d, =64: %d\n", t_off_trim, t_on_trim, t_off_exact, t_on_exact);

  // Fleet (Mechanism B): with as many snapshot slots as the Studio gives 64 agents (128 for 64 running), every follow-up
  // must find its own chain's snapshot. Several prefill chunk sizes change who primes beside whom.
  for (int st : {128, 256, 512, 1024})
  for (int late : {0, 6}) {
    char lab[64];
    snprintf(lab, sizeof lab, "64 agents, step %d, %d late", st, late);
    FleetResult f = fleet(64, 128, 2, st, lab, getenv("FLEET_VERBOSE") != nullptr, late);
    CHECK(f.misses == 0, "%s: %d of %d follow-ups missed their cached context (largest re-prefill %d)", lab, f.misses, f.followups, f.worst_gap);
  }
  // The bug, reproduced: the old eviction rule (SNAP_KEEP_LIVE=0) loses late arrivals' chains.
  {
    setenv("SNAP_KEEP_LIVE", "0", 1);
    FleetResult f = fleet(64, 128, 2, 1024, "64 agents, step 1024, 6 late, SNAP_KEEP_LIVE=0", false, 6);
    unsetenv("SNAP_KEEP_LIVE");
    CHECK(f.misses > 0, "SNAP_KEEP_LIVE=0: expected the old rule to miss (got %d of %d)", f.misses, f.followups);
  }
  for (int ls : {2, 3}) {
    char lab[64];
    snprintf(lab, sizeof lab, "64 agents, step 1024, 6 late by %d steps", ls);
    FleetResult f = fleet(64, 128, 2, 1024, lab, false, 6, ls);
    CHECK(f.misses == 0, "%s: %d of %d follow-ups missed", lab, f.misses, f.followups);
  }
  // The 160-agent shape (fn-decode §33, main 24 Nov): 160 running; the Studio preset's 288 snapshot slots and the 1-per-agent
  // edge, where the old rule still loses chains (1-15 of 480 in the sweep) and c43 must not.
  {
    setenv("SNAP_KEEP_LIVE", "0", 1);
    FleetResult f = fleet(160, 160, 3, 1024, "160 agents, 160 snapshot slots, step 1024, 6 late, SNAP_KEEP_LIVE=0", false, 6);
    unsetenv("SNAP_KEEP_LIVE");
    CHECK(f.misses > 0, "160 x 160 slots, SNAP_KEEP_LIVE=0: expected the old rule to miss (got %d of %d)", f.misses, f.followups);
  }
  for (int snaps : {160, 288})
    for (int late : {0, 16}) {
      char lab[96];
      snprintf(lab, sizeof lab, "160 agents, %d snapshot slots, step 1024, %d late", snaps, late);
      FleetResult f = fleet(160, snaps, 3, 1024, lab, false, late);
      CHECK(f.misses == 0, "%s: %d of %d follow-ups missed", lab, f.misses, f.followups);
    }
  // Recorded, not asserted: fewer snapshot slots than agents (the Studio's 160 agents have 128 + 160 slots).
  for (int st : {256, 1024}) {
    char lab[64];
    snprintf(lab, sizeof lab, "80 agents, 64 snapshot slots, step %d", st);
    FleetResult f = fleet(80, 64, 2, st, lab, getenv("FLEET_VERBOSE") != nullptr);
    printf("  recorded: %s: %d of %d follow-ups missed (largest re-prefill %d)\n", lab, f.misses, f.followups, f.worst_gap);
  }

  printf("14 slots: resume positions: trimmed follow-up  SNAP_KEEP_GAP=0: %d, =64: %d | exact follow-up  =0: %d, =64: %d\n",
         off_trim, on_trim, off_exact, on_exact);
  // The bug, reproduced: with the knob off the trimmed follow-up finds no state on its path near the reply's end.
  CHECK(off_trim <= P_A - 16 - KV_BLOCK * 8, "SNAP_KEEP_GAP=0: trimmed follow-up resumed at %d (expected far back: the bug)", off_trim);
  // The knob: a snapshot at least 64 tokens before the reply's end, within a few blocks of it (or the prompt end).
  CHECK(on_trim > 0 && on_trim <= E_A - 64 && (on_trim >= E_A - 64 - 4 * KV_BLOCK || on_trim == (P_A - 16) / KV_BLOCK * KV_BLOCK),
        "SNAP_KEEP_GAP=64: trimmed follow-up resumed at %d (want <= %d and close to it)", on_trim, E_A - 64);
  // No miss, no change.
  CHECK(off_exact == E_A && on_exact == E_A, "exact follow-up resumed at %d / %d (want %d in both)", off_exact, on_exact, E_A);
  printf("%s: %d/%d checks passed\n", fails ? "FAILED" : "ok", total - fails, total);
  return fails ? 1 : 0;
}

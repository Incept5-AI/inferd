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
#include <algorithm>
#include <filesystem>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

#include "core/scheduler.h"
#include "stub_model.h"  // the stub backend and model (shared with schedloop_test)

static int fails = 0, total = 0;
#define CHECK(c, ...) do { total++; if (!(c)) { fails++; printf("FAIL (line %d): ", __LINE__); printf(__VA_ARGS__); printf("\n"); } } while (0)

// ---- the scripted conversation: token values carry their script key (tok / kKeySpan) ----
constexpr int kVocab = 131072, kKeySpan = 256, kStop = kVocab - 1;  // key 511 is reserved for the stop token
constexpr int kWs = 252;  // a key's whitespace token (key * kKeySpan + kWs; tok() never makes it): SNAP_TAIL cases
static int ws_tok(int key) { return key * kKeySpan + kWs; }
static std::map<int, std::vector<int>> g_scripts;                   // key -> tokens at absolute positions
static int tok(int key, int p) { return key * kKeySpan + 1 + (p * 131 + key * 7919) % 250; }
static void extend(std::vector<int>& v, int key, int upto) { for (int p = (int)v.size(); p < upto; p++) v.push_back(tok(key, p)); }

// ---- stub backend and model (tools/stub_model.h): the model's next token is the script's ----
static int script_next(int t, int p, std::string& err) {
  auto it = g_scripts.find(t / kKeySpan);
  int next = kStop;
  if (it == g_scripts.end() || p >= (int)it->second.size() || it->second[p] != t) err = "row token not in its script";
  else if (p + 1 < (int)it->second.size()) next = it->second[p + 1];
  return next;
}
struct ScriptModel final : StubModel {
  ScriptModel(int slots, int blocks, int max_seqs = 8) : StubModel(slots, blocks, max_seqs, kVocab, script_next) {}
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
static unsigned long long g_steps = 0;  // scheduler steps run through run_to_idle / fleet's late steps
static void run_to_idle(Scheduler& sc, StubModel& m, const char* where) {
  for (int n = 0; !sc.idle(); n++) {
    if (n > 100000) { CHECK(false, "%s: did not finish", where); return; }
    sc.step();
    g_steps++;
    invariants(sc, m, where);
  }
}

// Constants of the scenario.
constexpr int kA = 1, kB = 2, kTrim = 3, kExact = 4, kC = 5;
constexpr int P_A = 1290, E_A = 1600;  // A's prompt, and its reply's end (50 blocks: R = 310)
constexpr int P_B = 700, E_B = 1024;
constexpr int kNew = 100, kTrimmed = 2;

// One fresh Scheduler: A's turn, (C's turn,) B's turn, then A's follow-up. Returns the follow-up's resume position.
// tail (SNAP_TAIL, fn-decode c44): A's reply ends in `tail` whitespace tokens before E (ws_tok), its request is flagged
// tail_trim and the scheduler has the whitespace classes; a trimmed follow-up then drops exactly those tokens.
// e_a: where A's reply ends (default E_A, a block boundary: its slot is donated there unless SNAP_TAIL refuses).
static int scenario(int keep_gap, bool exact, int slots, bool with_c, int tail = 0, int e_a = E_A) {
  setenv("SNAP_KEEP_GAP", std::to_string(keep_gap).c_str(), 1);
  const int kTrimmedHere = tail ? tail : kTrimmed;
  printf("\n== %d slots%s, SNAP_KEEP_GAP=%d, follow-up %s%s, A's reply ends at %d ==\n", slots, with_c ? ", agents A, C, B" : ", agents A, B",
         keep_gap, exact ? "extends the full reply exactly" : "drops the reply's last tokens (template |trim): ",
         exact ? "" : std::to_string(kTrimmedHere).c_str(), e_a);
  if (tail) printf("   tail_trim: the last %d tokens of A's reply are whitespace (SNAP_TAIL=%s)\n", tail,
                   knob::raw(KN::SNAP_TAIL) ? knob::raw(KN::SNAP_TAIL) : "default");
  ScriptModel m(slots, 256);
  StubBackend be;
  Scheduler sc(m, be, /*max_running=*/4, /*step_tokens=*/512);
  if (tail) {
    sc.tail_class.assign(kVocab, 0);
    sc.tail_class[ws_tok(kA)] = 3;
  }
  CHECK(sc.keep_gap == keep_gap && !sc.stateless && sc.redundant_evict && sc.snap_gen == 128, "scheduler knobs as set");
  std::map<uint64_t, Done> done;
  sc.emit = [&](const Event& e) {
    if (e.done) done[e.id] = {e.cached_tokens, e.completion_tokens, e.reason};
  };

  // 1-2. Agent A: prompt, reply to 1,600 (a block boundary), then the stop token.
  std::vector<int> a;
  extend(a, kA, e_a);
  for (int i = 0; i < tail; i++) a[e_a - 1 - i] = ws_tok(kA);
  g_scripts.clear();
  g_scripts[kA] = a;
  {
    Request ra = req(1, std::vector<int>(a.begin(), a.begin() + P_A));
    ra.tail_trim = tail > 0;
    sc.submit(ra);
  }
  run_to_idle(sc, m, "A");
  CHECK(done[1].reason == "stop" && done[1].completion == e_a - P_A + 1, "A: %d tokens, %s", done[1].completion, done[1].reason.c_str());
  printf("  after A's turn (prompt %d, reply to %d):\n", P_A, e_a);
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
  std::vector<int> f(a.begin(), a.begin() + (exact ? e_a : e_a - kTrimmedHere));
  const int P_F = (int)f.size() + kNew;
  extend(f, key, P_F);
  std::vector<int> fs = f;
  extend(fs, key, P_F + 8);  // a short reply
  g_scripts[key] = fs;
  sc.submit(req(3, f));
  run_to_idle(sc, m, "follow-up");
  const int resume = done[3].cached;
  printf("  follow-up: %d prompt tokens (shares %d with A's chain): resumed at %d, recomputed %d\n", P_F,
         exact ? e_a : e_a - kTrimmedHere, resume, P_F - resume);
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
struct FleetResult {
  int misses = 0, followups = 0, worst_gap = 0, worst_reread = 0;
  unsigned long long drop_inner = 0, drop_leaf = 0, refused = 0, sig = 0, tail_short = 0, tail_refused = 0, tail_dropped = 0;
  unsigned long long ev_red = 0, ev_cons = 0, ev_fb = 0, ev_cons_other = 0;  // evict() drops by rule (redundant, consumed (of
                                                                             // which another chain's), fallback)
  unsigned long long n_mid = 0, steps = 0;  // MID_SNAP=2: mid-step snapshots written; scheduler steps run
};
static bool g_tail_neutral = false;  // fleet(): every request tail_trim with a class table that marks no token it uses
static const char* g_fleet_keep_gap = nullptr;  // fleet() / fleet_tail(): SNAP_KEEP_GAP for the run (nullptr: the default)
static int g_prime_mode = 0;  // 0: every prime reply 64 tokens (quick64); 1: 8-64 tokens (early finishers)
static int prime_len(int i) { return g_prime_mode ? 8 + (i * 23) % 57 : 64; }
static FleetResult fleet(int n, int snaps, int rounds, int step_tokens, const char* label, bool verbose = false, int late = 0,
                         int late_steps = 1) {
  printf("\n== fleet %s: %d agents, %d running + %d snapshot slots, step %d tokens, %d follow-up rounds, %d late by %d steps ==\n",
         label, n, n, snaps, step_tokens, rounds, late, late_steps);
  // scenario() leaves its last SNAP_KEEP_GAP (64) set: fleets run at the default (0) unless a case pins it
  if (g_fleet_keep_gap) setenv("SNAP_KEEP_GAP", g_fleet_keep_gap, 1);
  else unsetenv("SNAP_KEEP_GAP");
  g_prime_mode = knob::i(KN::FLEET_PRIME, 0);
  if (knob::raw(KN::FLEET_SNAP_GEN)) setenv("SNAP_GEN", knob::raw(KN::FLEET_SNAP_GEN), 1);
  ScriptModel m(n + snaps, 16384, n);
  StubBackend be;
  Scheduler sc(m, be, /*max_running=*/n, step_tokens);
  if (g_tail_neutral) {
    sc.tail_class.assign(kVocab, 0);
    sc.tail_class[ws_tok(1)] = 3;  // never generated in this scenario
  }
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
  const unsigned long long steps0 = g_steps;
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
      r.tail_trim = g_tail_neutral;
      reqs[i] = r;
      conv[i] = p;
    }
    // Follow-ups: the last `late` agents' requests arrive `late_steps` steps after the others (HTTP stragglers: on the
    // Studio 58 of 64 were admitted in one step and 5 the step after, once the 58 had taken their prompt-end snapshots).
    const int n_late = k > 0 ? late : 0;
    for (int i = 0; i < n - n_late; i++) sc.submit(reqs[i]);
    for (int s = 0; s < late_steps && n_late; s++) { sc.step(); g_steps++; invariants(sc, m, label); }
    for (int i = n - n_late; i < n; i++) sc.submit(reqs[i]);
    run_to_idle(sc, m, label);
    int rmiss = 0, rworst = 0;
    for (int i = 0; i < n; i++) {
      const Done& d = done[ids[i]];
      CHECK(d.reason == "length", "%s: round %d agent %d finished with %s", label, k, i, d.reason.c_str());
      res.sig = res.sig * 1000003ull + (unsigned long long)d.cached * 31 + gen[ids[i]].size();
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
  res.ev_red = sc.stat_ev_red, res.ev_cons = sc.stat_ev_cons, res.ev_fb = sc.stat_ev_fb, res.ev_cons_other = sc.stat_ev_cons_other;
  res.n_mid = m.n_mid, res.steps = g_steps - steps0;
  return res;
}

// ---- One server, fleets in turn (splash-q4 rp16, 6 Dec) ----
// quick64 on one inferd ran 1, 2, 4, 8, then 16 agents (16 running + 16 snapshot slots); each fleet's chains stay cached
// (stale) after it. The 16-agent rounds then re-prefilled 2-8 contexts a round when the consumed rule took other running
// agents' only resume points. Agents of each fleet use their own scripts (keys never reused), so earlier fleets' chains
// are never matched again. Misses are counted in the last fleet only.
// shared > 0: every agent's context starts with the same `shared` tokens (a system prompt; key 500), so the trie branches
// there and running chains share that prefix's snapshot.
static FleetResult fleet_seq(const std::vector<int>& sizes, int run, int snaps, int rounds, int step_tokens, const char* label,
                             int shared = 0) {
  printf("\n== fleet_seq %s: fleets", label);
  for (int z : sizes) printf(" %d", z);
  printf(" on one scheduler, %d running + %d snapshot slots, step %d, %d follow-up rounds ==\n", run, snaps, step_tokens, rounds);
  if (g_fleet_keep_gap) setenv("SNAP_KEEP_GAP", g_fleet_keep_gap, 1);  // as fleet()
  else unsetenv("SNAP_KEEP_GAP");
  ScriptModel m(run + snaps, 16384, run);
  StubBackend be;
  Scheduler sc(m, be, /*max_running=*/run, step_tokens);
  g_scripts.clear();
  std::map<uint64_t, Done> done;
  std::map<uint64_t, std::vector<int>> gen;
  sc.emit = [&](const Event& e) {
    auto& g = gen[e.id];
    g.insert(g.end(), e.tokens.begin(), e.tokens.end());
    if (e.done) done[e.id] = {e.cached_tokens, e.completion_tokens, e.reason};
  };
  FleetResult res;
  int key0 = 1;
  uint64_t idn = 0;
  for (size_t f = 0; f < sizes.size(); f++) {
    const int n = sizes[f];
    const bool last = f + 1 == sizes.size();
    std::vector<std::vector<int>> conv(n);
    std::vector<int> pe(n, 0);
    for (int i = 0; i < n; i++) {
      std::vector<int> script;
      extend(script, 500, shared);
      extend(script, key0 + i, 4000);
      g_scripts[key0 + i] = script;
      if (shared) g_scripts[500] = std::vector<int>(script.begin(), script.begin() + shared);
      conv[i] = std::vector<int>(script.begin(), script.begin() + shared);
    }
    for (int k = 0; k <= rounds; k++) {
      std::vector<uint64_t> ids(n);
      for (int i = 0; i < n; i++) {
        std::vector<int> p = conv[i];
        const int add = k == 0 ? 520 + (i * 37) % 64 : 40 + (i * 13) % 24;
        extend(p, key0 + i, (int)p.size() + add);
        Request r = req(ids[i] = 100000 + ++idn, p);
        r.max_tokens = k == 0 ? 64 : 48 + (i * 29) % 80;
        conv[i] = p;
        sc.submit(r);
      }
      run_to_idle(sc, m, label);
      int rmiss = 0;
      for (int i = 0; i < n; i++) {
        const Done& d = done[ids[i]];
        CHECK(d.reason == "length", "%s: fleet %d round %d agent %d finished with %s", label, n, k, i, d.reason.c_str());
        res.sig = res.sig * 1000003ull + (unsigned long long)d.cached * 31 + gen[ids[i]].size();
        if (k > 0 && pe[i] - d.cached > 0) rmiss++;
        pe[i] = ((int)conv[i].size() - 16) / KV_BLOCK * KV_BLOCK;
        conv[i].insert(conv[i].end(), gen[ids[i]].begin(), gen[ids[i]].end());
      }
      if (k > 0) printf("  fleet %d round %d: %d of %d agents missed their cached context\n", n, k, rmiss, n);
      if (last && k > 0) res.misses += rmiss, res.followups += n;
    }
    key0 += n;
  }
  res.drop_inner = sc.adm_drop_slot, res.drop_leaf = sc.adm_drop_leaf, res.refused = sc.stat_snap_refused;
  res.ev_red = sc.stat_ev_red, res.ev_cons = sc.stat_ev_cons, res.ev_fb = sc.stat_ev_fb, res.ev_cons_other = sc.stat_ev_cons_other;
  return res;
}

// ---- Fleet with whitespace tails (SNAP_TAIL, fn-decode c44; the fnL-d1 miss, Mechanism A) ----
// As fleet(), but every turn's reply (cut by max_tokens, "length") may end in whitespace tokens that the template strips
// from the next prompt: agents i % 4 == 0 end in 2 whitespace tokens with the last computed position on a block boundary
// (the end-of-turn slot is donated past the divergence: fnL-d1's id473), i % 4 == 1 in 3 with a decode snapshot due inside
// them (the held case), i % 4 == 2 in 2 anywhere, i % 4 == 3 in none. The follow-up is the previous prompt + the reply
// minus its whitespace + new tokens; its new tokens come from the agent's other script (keys 1 + i and 1 + n + i
// alternate by round: the stub predicts from a row token's own script). A follow-up misses when it resumes before its
// previous prompt end; reread = what it recomputes of the previous turn's kept reply (bounded by SNAP_GEN with the fix).
static FleetResult fleet_tail(int n, int snaps, int rounds, int step_tokens, const char* label) {
  printf("\n== fleet_tail %s: %d agents, %d running + %d snapshot slots, step %d tokens, %d follow-up rounds, SNAP_TAIL=%s ==\n",
         label, n, n, snaps, step_tokens, rounds, knob::raw(KN::SNAP_TAIL) ? knob::raw(KN::SNAP_TAIL) : "default");
  if (g_fleet_keep_gap) setenv("SNAP_KEEP_GAP", g_fleet_keep_gap, 1);  // as fleet()
  else unsetenv("SNAP_KEEP_GAP");
  ScriptModel m(n + snaps, 16384, n);
  StubBackend be;
  Scheduler sc(m, be, /*max_running=*/n, step_tokens);
  sc.tail_class.assign(kVocab, 0);
  g_scripts.clear();
  for (int i = 0; i < n; i++)
    for (int key : {1 + i, 1 + n + i}) {
      std::vector<int> script;
      extend(script, key, 4000);
      g_scripts[key] = script;
      sc.tail_class[ws_tok(key)] = 3;
    }
  std::map<uint64_t, Done> done;
  std::map<uint64_t, std::vector<int>> gen;
  sc.emit = [&](const Event& e) {
    auto& g = gen[e.id];
    g.insert(g.end(), e.tokens.begin(), e.tokens.end());
    if (e.done) done[e.id] = {e.cached_tokens, e.completion_tokens, e.reason};
  };
  std::vector<std::vector<int>> conv(n);
  std::vector<int> pe(n, 0), kept_end(n, 0), nws(n, 0);
  FleetResult res;
  for (int k = 0; k <= rounds; k++) {
    std::vector<uint64_t> ids(n);
    for (int i = 0; i < n; i++) {
      const int key = k % 2 ? 1 + n + i : 1 + i;
      std::vector<int> p = conv[i];
      extend(p, key, (int)p.size() + (k == 0 ? 520 + (i * 37) % 64 : 40 + (i * 13) % 24));
      int mt = k == 0 ? 64 : 48 + (i * 29) % 80;
      const int cls = knob::raw(KN::TAIL_NOWS) ? 3 : i % 4, ws = cls == 1 ? 3 : cls == 3 ? 0 : 2;  // TAIL_NOWS: control, no tails
      // computed at the finish = end - 1: on a block boundary (cls 0), or the decode snapshot boundary at end - 2 (cls 1)
      if (cls == 0) mt += (KV_BLOCK - ((int)p.size() + mt - 1) % KV_BLOCK) % KV_BLOCK;
      if (cls == 1) mt += (KV_BLOCK - ((int)p.size() + mt - 2) % KV_BLOCK) % KV_BLOCK;
      const int end = (int)p.size() + mt;
      auto& sc_key = g_scripts[key];
      for (int j = 0; j < ws; j++) sc_key[end - 1 - j] = ws_tok(key);
      Request r = req(ids[i] = 1000 * (k + 1) + i, p);
      r.max_tokens = mt;
      r.tail_trim = true;
      conv[i] = p;
      nws[i] = ws;
      sc.submit(r);
    }
    run_to_idle(sc, m, label);
    int rmiss = 0, rworst = 0;
    for (int i = 0; i < n; i++) {
      const Done& d = done[ids[i]];
      CHECK(d.reason == "length", "%s: round %d agent %d finished with %s", label, k, i, d.reason.c_str());
      res.sig = res.sig * 1000003ull + (unsigned long long)d.cached * 31 + gen[ids[i]].size();
      if (k > 0) {
        res.followups++;
        if (pe[i] - d.cached > 0) {
          rmiss++, rworst = std::max(rworst, (int)conv[i].size() - d.cached);
          if (knob::raw(KN::FLEET_VERBOSE)) printf("  round %d agent %d (class %d): resumed at %d, previous prompt end %d, kept reply end %d\n",
                                             k, i, i % 4, d.cached, pe[i], kept_end[i]);
        }
        res.worst_reread = std::max(res.worst_reread, kept_end[i] - d.cached);
      }
      pe[i] = ((int)conv[i].size() - 16) / KV_BLOCK * KV_BLOCK;
      const auto& g = gen[ids[i]];
      CHECK((int)g.size() >= nws[i] && std::all_of(g.end() - nws[i], g.end(), [&](int t) { return sc.tail_class[t] == 3; }),
            "%s: round %d agent %d: the reply does not end in its %d whitespace tokens", label, k, i, nws[i]);
      conv[i].insert(conv[i].end(), g.begin(), g.end() - nws[i]);  // the template's |trim
      kept_end[i] = (int)conv[i].size();
    }
    printf("  %s %d: %d of %d agents missed their cached context (largest re-prefill %d tokens); dropped so far %llu inner, %llu "
           "with their leaf; SNAP_TAIL: %llu short tails, %llu donations refused, %llu snapshots dropped\n", k ? "round" : "prime", k,
           rmiss, k ? n : 0, rworst, (unsigned long long)sc.adm_drop_slot, (unsigned long long)sc.adm_drop_leaf,
           (unsigned long long)sc.stat_tail_short, (unsigned long long)sc.stat_tail_refused, (unsigned long long)sc.stat_tail_dropped);
    res.misses += rmiss, res.worst_gap = std::max(res.worst_gap, rworst);
  }
  res.drop_inner = sc.adm_drop_slot, res.drop_leaf = sc.adm_drop_leaf, res.refused = sc.stat_snap_refused;
  res.ev_red = sc.stat_ev_red, res.ev_cons = sc.stat_ev_cons, res.ev_fb = sc.stat_ev_fb, res.ev_cons_other = sc.stat_ev_cons_other;
  res.tail_short = sc.stat_tail_short, res.tail_refused = sc.stat_tail_refused, res.tail_dropped = sc.stat_tail_dropped;
  return res;
}


// ---- SPILL_ASYNC on a pool that holds about one context (m6 lane 28 Nov) ----
// quick64 16 x 16k on the M6 with --agents 16 left 890 KV blocks: each prompt's admission evicted the previous agent's
// chain to the SSD tier, SPILL_ASYNC kept those blocks pinned until the next step's poll(), alloc_block found nothing
// free and the lone sequence failed with "KV pool exhausted" (every other prime). Here: 4 agents with 1,290-token prompts
// and 200-token replies (47 blocks each) queue behind max_running 1 on a 64-block pool with the tier on. Every turn must
// finish ("stop"), with SPILL_ASYNC=1 as with the synchronous tier.
static int async_tight(bool async, unsigned long long& waits, unsigned long long& spilled, int blocks = 64) {
  setenv("SPILL_ASYNC", async ? "1" : "0", 1);
  char dir[] = "/tmp/snapgap-spill-XXXXXX";
  if (!mkdtemp(dir)) { CHECK(false, "mkdtemp"); return 0; }
  printf("\n== SPILL_ASYNC=%d, %d KV blocks, max_running 1, 4 agents x (1,290 + 200) tokens, SSD tier in %s ==\n", (int)async, blocks, dir);
  int ok = 0;
  {
    ScriptModel m(4, blocks);
    StubBackend be;
    Scheduler sc(m, be, /*max_running=*/1, /*step_tokens=*/512);
    SpillTier tier(m, nullptr, dir, 1.0);
    sc.spill = &tier;
    CHECK(tier.async == async, "SPILL_ASYNC=%d read by the tier", (int)async);
    std::map<uint64_t, Done> done;
    sc.emit = [&](const Event& e) { if (e.done) done[e.id] = {e.cached_tokens, e.completion_tokens, e.reason}; };
    for (int k = 0; k < 4; k++) {
      std::vector<int> v;
      extend(v, 20 + k, 1490);
      g_scripts[20 + k] = v;
      sc.submit(req(100 + k, std::vector<int>(v.begin(), v.begin() + 1290)));
    }
    run_to_idle(sc, m, async ? "async tight" : "sync tight");
    for (int k = 0; k < 4; k++) {
      printf("  agent %d: %s, %d tokens\n", k, done[100 + k].reason.c_str(), done[100 + k].completion);
      ok += done[100 + k].reason == "stop" && done[100 + k].completion == 201;
    }
    printf("  SSD tier: %llu spilled; %llu block allocations waited for the writer\n", (unsigned long long)tier.n_spilled,
           (unsigned long long)sc.stat_async_waits);
    waits = sc.stat_async_waits, spilled = sc.cache.nodes.size();  // blocks still cached in memory at the end
    printf("  trie: %zu blocks cached in memory at the end\n", sc.cache.nodes.size());
    CHECK(sc.async_pinned == 0 || async, "no pins without SPILL_ASYNC");
    CHECK(tier.n_spilled > 0, "SPILL_ASYNC=%d tight pool: the tier took evicted chains (%llu)", (int)async, (unsigned long long)tier.n_spilled);
    sc.spill = nullptr;
  }
  std::filesystem::remove_all(dir);
  unsetenv("SPILL_ASYNC");
  return ok;
}


// ---- MID_SNAP=2 step cap (30 Nov 2026: Mac Studio, 27B + DFlash2, --agents 4, abort in Qwen35::fill_mid_snaps) ----
// A short prompt (77 tokens, prompt-end point at 32) planned before a long one: MID_SNAP=2 ran the short prompt on to its
// end (77 rows) but short_left had counted only its 32-row chunk, went negative, and the long prompt was then given MORE
// than the remaining budget. The step exceeded the model's capacity (2,138 rows on a 2,112-row 27B) and the armed point
// failed the backend's re-check (T <= max_tokens): abort(). Here: no step may exceed step_tokens + decoders' rows, and no
// point may be armed in a step over the capacity (the stub checks both, as Qwen35 does).
static void midsnap_step_cap() {
  setenv("MID_SNAP", "2", 1);
  const int step = 2048, n = 4;
  ScriptModel m(n + 8, 4096, n);
  m.t_cap = step + n * kMaxBlock;  // as tools/server.mm sizes Qwen35 (PREFILL_STEP 0)
  StubBackend be;
  Scheduler sc(m, be, n, step);
  g_scripts.clear();
  std::vector<int> s1, s2, s3;
  extend(s1, 1, 4000), extend(s2, 2, 8000), extend(s3, 3, 4000);
  g_scripts[1] = s1, g_scripts[2] = s2, g_scripts[3] = s3;
  // A long prompt (3,000 tokens) and two short ones (77 tokens: prompt-end point 32). The short ones plan first (in the
  // crash, a re-queued long prompt sat behind them; here priority). Before the fix: one step of 77 + 77 + 1,984 = 2,138.
  std::vector<int> p1(s1.begin(), s1.begin() + 77), p2(s2.begin(), s2.begin() + 3000), p3(s3.begin(), s3.begin() + 77);
  Request a = req(1, p1), b = req(2, p2), c = req(3, p3);
  a.max_tokens = b.max_tokens = c.max_tokens = 8;
  a.priority = c.priority = 1;
  int done = 0;
  sc.emit = [&](const Event& e) { if (e.done) done++; };
  sc.submit(b);
  sc.submit(a), sc.submit(c);
  run_to_idle(sc, m, "midsnap step cap");
  CHECK(m.err.empty(), "MID_SNAP=2 step cap: %s", m.err.c_str());
  CHECK(m.t_max <= step + n, "MID_SNAP=2 step cap: a step of %d rows (prefill budget %d + %d decoders at most)", m.t_max, step, n);
  CHECK(done == 3, "MID_SNAP=2 step cap: %d of 3 requests finished", done);
  CHECK(m.n_mid > 0, "MID_SNAP=2 step cap: no mid-step snapshot written (the scenario no longer reaches the run-on)");
  printf("  MID_SNAP=2 step cap: largest step %d rows (capacity %d), %llu mid-step snapshots, %llu dropped\n", m.t_max, m.t_cap,
         (unsigned long long)m.n_mid, (unsigned long long)sc.stat_ms_dropped);
  unsetenv("MID_SNAP");
}

int main() {
  // Only the knobs this test sets: the rest at their registry defaults.
  for (const char* k : {"SNAP_KEEP_GAP", "SNAP_KEEP_PE", "SNAP_KEEP_LIVE", "SNAP_TAIL", "SNAP_REDUNDANT", "SNAP_GEN", "SNAP_GEN_FORCE", "SNAP_BRANCH_MIN",
                        "MID_SNAP", "FANOUT_MIN", "PREFIX_ANY", "INFERD_DEBUG", "SPILL_DIR", "EVICT_BATCH", "ADMIT_RESERVE"})
    unsetenv(k);

  midsnap_step_cap();  // the MID_SNAP=2 run-on must not push a step past the model's capacity

  // SPILL_ASYNC on a tight pool (m6 lane 28 Nov): every turn finishes, async as sync; the async run had to wait.
  {
    unsigned long long w_sync = 0, w_async = 0, s_sync = 0, s_async = 0;
    const int ok_sync = async_tight(false, w_sync, s_sync), ok_async = async_tight(true, w_async, s_async);
    // A pool that holds three chains: the fourth agent's admission must evict one chain, not every chain (blocks released
    // to the writer stay allocated until it is done, so evict() used to go on to the next chain).
    unsigned long long w3s = 0, w3a = 0, s3s = 0, s3a = 0;
    const int ok3s = async_tight(false, w3s, s3s, 160), ok3a = async_tight(true, w3a, s3a, 160);
    CHECK(ok3s == 4 && ok3a == 4, "160 blocks: %d / %d of 4 turns finished (sync / async)", ok3s, ok3a);
    CHECK(s3a == s3s, "160 blocks: SPILL_ASYNC=1 keeps %llu trie blocks in memory, the synchronous tier %llu (over-eviction)", s3a, s3s);
    CHECK(ok_sync == 4, "SPILL_ASYNC=0 tight pool: %d of 4 turns finished", ok_sync);
    CHECK(ok_async == 4, "SPILL_ASYNC=1 tight pool: %d of 4 turns finished (KV pool exhausted behind pinned blocks?)", ok_async);
    CHECK(w_sync == 0 && w_async > 0, "writer waits: sync %llu (want 0), async %llu (want > 0: the case was reached)", w_sync, w_async);
    if (knob::raw(KN::ASYNC_ONLY)) { printf("%s: %d/%d checks passed\n", fails ? "FAILED" : "ok", total - fails, total); return fails ? 1 : 0; }
  }

  // TAIL_ONLY=N[,SNAPS]: one SNAP_TAIL fleet (no asserts), for diagnosis (FLEET_VERBOSE=1 lists the misses).
  if (const char* t = knob::raw(KN::TAIL_ONLY)) {
    const int n = atoi(t), snaps = strchr(t, ',') ? atoi(strchr(t, ',') + 1) : n;
    FleetResult r = fleet_tail(n, snaps, 3, 1024, "TAIL_ONLY");
    printf("TAIL_ONLY %d x %d: misses %d of %d, worst reread %d\n", n, snaps, r.misses, r.followups, r.worst_reread);
    return 0;
  }
  // FLEET_SWEEP=1: the misses table only (no asserts): agents x snapshot slots x step x late arrivals, old rule vs c43.
  if (knob::raw(KN::FLEET_SWEEP)) {
    const int n = knob::i(KN::FLEET_N, 160);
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
  // The negative controls reproduce the old rule: SNAP_DSNAP_FIRST (q27fleet) also moves these resume points (the trimmed
  // follow-up's mid-reply decode snapshot now goes before the prompt end), so it is off where a control expects the miss.
  setenv("SNAP_DSNAP_FIRST", "0", 1);
  const int off_trim = scenario(0, false, 14, true);
  unsetenv("SNAP_DSNAP_FIRST");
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
    FleetResult f = fleet(64, 128, 2, st, lab, knob::raw(KN::FLEET_VERBOSE) != nullptr, late);
    CHECK(f.misses == 0, "%s: %d of %d follow-ups missed their cached context (largest re-prefill %d)", lab, f.misses, f.followups, f.worst_gap);
  }
  // MID_SNAP=2 (midsnap lane): prompt-end snapshots written mid-step in mixed steps (the stub writes the slot after the
  // point's rows, as Qwen35 does). Every snapshot must still hold exactly its chain's tokens (invariants() after every
  // step), no follow-up may miss, and resume points / replies must equal MID_SNAP=1's (sig), in fewer steps.
  for (int st : {256, 1024})
    for (int late : {0, 6}) {
      char lab[80];
      snprintf(lab, sizeof lab, "MID_SNAP=2, 64 agents, step %d, %d late", st, late);
      setenv("MID_SNAP", "1", 1);  // the reference pins 1 (MID_SNAP=2 is the default since 0.5.3)
      FleetResult a = fleet(64, 128, 2, st, "MID_SNAP=1 reference", false, late);
      setenv("MID_SNAP", "2", 1);
      FleetResult b = fleet(64, 128, 2, st, lab, false, late);
      unsetenv("MID_SNAP");
      CHECK(b.misses == 0, "%s: %d of %d follow-ups missed", lab, b.misses, b.followups);
      CHECK(b.n_mid > 0, "%s: no mid-step snapshot was written", lab);
      CHECK(a.sig == b.sig, "%s: resume points / replies differ from MID_SNAP=1 (sig %llx vs %llx)", lab, b.sig, a.sig);
      CHECK(b.steps < a.steps, "%s: %llu steps, MID_SNAP=1 %llu (expected fewer)", lab, b.steps, a.steps);
      printf("  %s: %llu mid-step snapshots, %llu steps (MID_SNAP=1: %llu)\n", lab, b.n_mid, b.steps, a.steps);
    }
  // The bug, reproduced: the old eviction rule (SNAP_KEEP_LIVE=0) loses late arrivals' chains.
  // SNAP_KEEP_GAP=64 pinned: this control was written (c43) when every fleet ran at 64 (scenario() left it set; fixed
  // 6 Dec). At the real default (0) the old rule loses no chain at 64 x 128 (0 misses in every SNAP_OWN_CONSUMED mode), so
  // the control reproduces the bug in the shape where it was found; the 160 x 160 control below runs at the default.
  {
    setenv("SNAP_KEEP_LIVE", "0", 1);
    g_fleet_keep_gap = "64";
    FleetResult f = fleet(64, 128, 2, 1024, "64 agents, step 1024, 6 late, SNAP_KEEP_LIVE=0, SNAP_KEEP_GAP=64", false, 6);
    g_fleet_keep_gap = nullptr;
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
  // splash-q4 rp16 (6 Dec): stale chains from earlier fleets on one server; SNAP_OWN_CONSUMED must not lose the 16 agents'
  // resume points (the old rule, SNAP_OWN_CONSUMED=0, missed 13 and 20-22 of 48 here, and re-prefilled on the M5 Pro).
  // Asserted without a shared prefix. With one (1,024 tokens, a system prompt) every rule misses 2-3 of 48 already on a
  // fresh {16} (the branch point's snapshot takes the 17th slot of 16 + 16): recorded.
  for (int shared : {0, 1024})
  for (const std::vector<int>& sz : std::vector<std::vector<int>>{{16}, {8, 16}, {1, 2, 4, 8, 16}})
  for (int st : {256, 1024}) {
    char lab[128];
    std::string zs;
    for (int z : sz) zs += (zs.empty() ? "" : "/") + std::to_string(z);
    snprintf(lab, sizeof lab, "%s agents, 16 + 16 slots, step %d, shared prefix %d", zs.c_str(), st, shared);
    FleetResult f = fleet_seq(sz, 16, 16, 3, st, lab, shared);
    printf("  FLEET_SEQ %s: %d of %d follow-ups of the 16-agent fleet missed (refused %llu; consumed %llu, another chain's %llu; leaf drops %llu)\n",
           lab, f.misses, f.followups, f.refused, f.ev_cons, f.ev_cons_other, f.drop_leaf);
    if (!shared) CHECK(f.misses == 0, "FLEET_SEQ %s: %d of %d follow-ups missed", lab, f.misses, f.followups);
  }
  // Recorded, not asserted: fewer snapshot slots than agents (the Studio's 160 agents have 128 + 160 slots).
  for (int st : {256, 1024}) {
    char lab[64];
    snprintf(lab, sizeof lab, "80 agents, 64 snapshot slots, step %d", st);
    FleetResult f = fleet(80, 64, 2, st, lab, knob::raw(KN::FLEET_VERBOSE) != nullptr);
    printf("  recorded: %s: %d of %d follow-ups missed (largest re-prefill %d)\n", lab, f.misses, f.followups, f.worst_gap);
  }

  // ---- SNAP_TAIL (fn-decode c44): the end-of-turn miss (Mechanism A, fnL-d1) ----
  // (a) A's reply ends in 2 whitespace tokens with its slot donated at 1,600 (past the divergence at 1,598): the follow-up
  //     resumes at the deepest snapshot at or below 1,598, not at the prompt's start; SNAP_TAIL=0 reproduces the miss.
  setenv("SNAP_TAIL", "0", 1);
  setenv("SNAP_DSNAP_FIRST", "0", 1);  // the old rule (see off_trim)
  const int ta_off = scenario(0, false, 14, true, 2);
  unsetenv("SNAP_DSNAP_FIRST");
  unsetenv("SNAP_TAIL");
  const int ta_on = scenario(0, false, 14, true, 2);
  const int ta_exact = scenario(0, true, 14, true, 2);  // a client that sends the reply back untrimmed
  // (b) the held case: 3 whitespace tokens with a decode snapshot due inside them (1,536), reply end 1,538.
  setenv("SNAP_TAIL", "0", 1);
  setenv("SNAP_DSNAP_FIRST", "0", 1);
  const int tb_off = scenario(0, false, 14, true, 3, 1538);
  unsetenv("SNAP_DSNAP_FIRST");
  unsetenv("SNAP_TAIL");
  const int tb_on = scenario(0, false, 14, true, 3, 1538);
  printf("\nSNAP_TAIL scenario: (a) 2-token tail, end 1600: off %d, on %d (untrimmed follow-up %d) | (b) 3-token tail, end 1538: off %d, on %d\n",
         ta_off, ta_on, ta_exact, tb_off, tb_on);
  CHECK(ta_off <= P_A - 16 - KV_BLOCK * 8, "SNAP_TAIL=0: the 2-token tail follow-up resumed at %d (expected the miss)", ta_off);
  CHECK(ta_on <= E_A - 2 && ta_on >= E_A - 2 - 128 - KV_BLOCK, "SNAP_TAIL: 2-token tail follow-up resumed at %d (want <= %d, within SNAP_GEN)", ta_on, E_A - 2);
  CHECK(ta_exact >= ta_on && ta_exact <= E_A, "SNAP_TAIL: untrimmed follow-up resumed at %d", ta_exact);
  CHECK(tb_off <= P_A - 16 - KV_BLOCK * 8, "SNAP_TAIL=0: the held case resumed at %d (expected the miss)", tb_off);
  CHECK(tb_on <= 1535 && tb_on >= 1535 - 128 - KV_BLOCK, "SNAP_TAIL: held case resumed at %d (want <= 1535, within SNAP_GEN)", tb_on);
  // (c) fleets with whitespace tails: 0 misses with SNAP_TAIL, the miss reproduced without it (160-agent shape).
  // 160 x 160 (1 snapshot slot per agent) is the capacity edge: there the stub's tails cost 2-3 chains whole (resumed at 0, any
  // class, also with every SNAP_TAIL part but the drop ablated) where the same fleet without tails loses none; recorded, the
  // miss without SNAP_TAIL asserted. The Studio preset (288) must be clean (so was 240 when checked: TAIL_ONLY=160,240).
  for (auto [n, snaps] : {std::pair{64, 128}, std::pair{160, 160}, std::pair{160, 288}}) {
    char lab[96];
    snprintf(lab, sizeof lab, "%d agents, %d snapshot slots, step 1024", n, snaps);
    FleetResult on = fleet_tail(n, snaps, 3, 1024, lab);
    setenv("SNAP_TAIL", "0", 1);
    FleetResult off = fleet_tail(n, snaps, 3, 1024, lab);
    unsetenv("SNAP_TAIL");
    printf("  SNAP_TAIL fleet %s: misses on %d / off %d of %d; largest reread of the kept reply on %d (off %d); on: %llu short tails, "
           "%llu donations refused, %llu dropped\n", lab, on.misses, off.misses, on.followups, on.worst_reread, off.worst_reread,
           on.tail_short, on.tail_refused, on.tail_dropped);
    printf("    by rule (on): redundant %llu, consumed %llu (another chain's %llu), fallback %llu, decode snapshots refused %llu, admission drops %llu inner / %llu leaf\n",
           on.ev_red, on.ev_cons, on.ev_cons_other, on.ev_fb, on.refused, on.drop_inner, on.drop_leaf);
    printf("    by rule (off): redundant %llu, consumed %llu (another chain's %llu), fallback %llu, decode snapshots refused %llu, admission drops %llu inner / %llu leaf\n",
           off.ev_red, off.ev_cons, off.ev_cons_other, off.ev_fb, off.refused, off.drop_inner, off.drop_leaf);
    if (snaps == n) {
      // The edge's bound is absolute (q4-single 6 Dec): the ratio on x 20 <= off held only while the off arm lost 152 of
      // 480 to the old consumed rule; SNAP_OWN_CONSUMED took the off arm to 36 and left the on arm at 5-10. The bound
      // is the old rule's on arm (SNAP_OWN_CONSUMED=0, 5) + 2, and never worse than SNAP_TAIL=0.
      const char* oc = knob::raw(KN::SNAP_OWN_CONSUMED);
      const std::string oc_saved = oc ? oc : "";
      setenv("SNAP_OWN_CONSUMED", "0", 1);
      FleetResult old_on = fleet_tail(n, snaps, 3, 1024, lab);
      if (oc) setenv("SNAP_OWN_CONSUMED", oc_saved.c_str(), 1);
      else unsetenv("SNAP_OWN_CONSUMED");
      printf("  SNAP_TAIL fleet %s (edge): on %d, off %d, old consumed rule on %d of %d\n", lab, on.misses, off.misses, old_on.misses,
             on.followups);
      CHECK(off.misses > 0 && on.misses <= old_on.misses + 2 && on.misses <= off.misses,
            "SNAP_TAIL fleet %s (edge): on %d vs off %d misses (old consumed rule on %d; bound %d)", lab, on.misses, off.misses,
            old_on.misses, old_on.misses + 2);
      continue;
    }
    CHECK(on.misses == 0, "SNAP_TAIL fleet %s: %d of %d follow-ups missed", lab, on.misses, on.followups);
    CHECK(on.worst_reread <= 128 + KV_BLOCK, "SNAP_TAIL fleet %s: a follow-up re-read %d tokens of its kept reply", lab, on.worst_reread);
    CHECK(off.misses > 0, "SNAP_TAIL=0 fleet %s: expected the miss (got 0 of %d)", lab, off.followups);
  }
  // (d) bit-neutral where nothing is stripped: tail_trim on every request with a class table changes no resume point,
  //     reply or eviction count (the default fleets, no whitespace tokens).
  for (auto [n, snaps, st] : {std::tuple{64, 128, 1024}, std::tuple{160, 160, 1024}}) {
    FleetResult a = fleet(n, snaps, 2, st, "neutral: tail_trim off", false, 6);
    g_tail_neutral = true;
    FleetResult b = fleet(n, snaps, 2, st, "neutral: tail_trim on", false, 6);
    g_tail_neutral = false;
    CHECK(a.sig == b.sig && a.misses == b.misses && a.drop_inner == b.drop_inner && a.drop_leaf == b.drop_leaf && a.refused == b.refused,
          "SNAP_TAIL not neutral at %d x %d step %d: sig %llx / %llx, misses %d / %d, drops %llu+%llu / %llu+%llu", n, snaps, st, a.sig, b.sig,
          a.misses, b.misses, a.drop_inner, a.drop_leaf, b.drop_inner, b.drop_leaf);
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

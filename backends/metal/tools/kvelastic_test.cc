// Host test of elastic KV (ELASTIC_KV, issue #24): the REAL Scheduler (src/core/scheduler.h) with an ElasticKV and the
// ledger (src/core/kv_ledger.h) on a temporary file, driven through step() on the stub model (tools/stub_model.h): no
// GPU. The backend's map / unmap is a flag per extent, and every step checks that each block in its block tables lies
// in a committed extent (a block in an unmapped extent would read zeros and drop its writes on the GPU).
//
//   1. Same output: one agent's turns on a fixed pool and on an elastic pool that starts at one extent and grows;
//      every generated token identical (the stub's state check also proves every restore held the right tokens).
//   2. Two engines, one ledger, budget 10 extents: A grows on a workload, goes idle; B's workload then takes what A
//      holds above its minimum (empty extents first, then cold ones); the budget is never exceeded, neither engine goes
//      below its minimum, A then resumes an earlier session (recomputed where its chain was reclaimed) with the right
//      tokens, and B gives back in turn.
//   3. A shrink never takes an extent holding a running sequence's blocks or a pinned context.
//
//   clang++ -std=c++20 -O2 -Isrc tools/kvelastic_test.cc -o build/kvelastic_test && build/kvelastic_test
#include <cstdio>
#include <cstdlib>
#include <map>
#include <string>
#include <unistd.h>
#include <vector>

#include "../tools/stub_model.h"

static int g_fail = 0;
#define CHECK(c, ...) do { if (!(c)) { g_fail++; printf("FAIL %s:%d: ", __FILE__, __LINE__); printf(__VA_ARGS__); printf("\n"); } } while (0)

constexpr int kVocab = 4096, kBlocks = 160, kE = 8;  // 20 extents of 8 blocks (256 tokens)
static int predict(int t, int p, std::string&) { return 16 + (int)(((unsigned)t * 2654435761u + (unsigned)p * 40503u) % (kVocab - 32)); }

struct Engine {
  StubModel m{64, kBlocks, 8, kVocab, predict};
  StubBackend be;
  kvl::ElasticKV ek;
  std::vector<char> mapped = std::vector<char>(kBlocks / kE, 0);
  std::unique_ptr<Scheduler> sc;
  std::map<uint64_t, std::vector<int>> out;
  std::map<uint64_t, int> cached;
  uint64_t maps = 0, unmaps = 0;
  Engine(kvl::Ledger* L, const std::string& key, double min_gib, double max_gib, bool elastic, double budget = 1000) {
    sc = std::make_unique<Scheduler>(m, be, /*max_running=*/4, /*step_tokens=*/256);
    sc->emit = [this](const Event& e) {
      if (!e.done && !e.tokens.empty()) out[e.id].insert(out[e.id].end(), e.tokens.begin(), e.tokens.end());
      if (e.done) cached[e.id] = e.cached_tokens;
    };
    m.on_batch = [this] {  // runs in set_batch: every block a step reads or writes must be mapped
      if (!sc->ek) return;
      for (auto* bl : sc->step_host.seq_blocks)  // this step's tables (m.h is still the previous step's here: stale pointers)
        for (int b : *bl) CHECK(mapped[b / kE], "block %d in unmapped extent %d", b, b / kE);
    };
    if (!elastic) return;
    ek.ledger = L;
    ek.key = key;
    ek.me.model = key;
    ek.me.fixed = 0;
    ek.cold_s = 0;  // the test's notion of cold: anything not in use
    ek.budget = budget;
    ek.setup(kBlocks, kE, (size_t)1 << 30, min_gib, max_gib);  // 1 GiB an extent (bookkeeping only)
    ek.commit = [this](int e, bool on) {
      CHECK(mapped[e] != on, "extent %d mapped twice / unmapped twice", e);
      mapped[e] = on;
      (on ? maps : unmaps)++;
      return true;
    };
    int need = ek.min_ext;
    need -= ek.commit_lowest(ek.grantable(need));
    CHECK(need == 0, "%s: minimum not granted", key.c_str());
    ek.sync();
    sc->ek_attach(&ek);
    sc->ek_grow_backoff = 0;  // the test's clock: no pause after a refused grow
  }
  void submit(uint64_t id, const std::vector<int>& prompt, int max_tokens, const std::string& session = "") {
    Request r;
    r.id = id, r.prompt = prompt, r.max_tokens = max_tokens, r.gen_snap = true, r.session = session;
    sc->submit(r);
  }
  void run() {
    for (int n = 0; !sc->idle(); n++) {
      if (n > 200000) { CHECK(false, "did not finish"); return; }
      sc->step();
      CHECK(m.err.empty(), "model: %s", m.err.c_str());
      if (!m.err.empty()) return;
    }
  }
  void tick() { if (sc->ek) sc->ek_tick(true); }
};

static std::vector<int> prompt_of(int seed, int n) {
  std::vector<int> p;
  for (int i = 0; i < n; i++) p.push_back(16 + (int)(((unsigned)seed * 7919u + (unsigned)i * 104729u) % (kVocab - 32)));
  return p;
}
// A conversation: turn k's prompt = turn k-1's prompt + its reply + 40 new tokens.
static std::vector<int> next_turn(const std::vector<int>& prev, const std::vector<int>& reply, int seed) {
  std::vector<int> p = prev;
  p.insert(p.end(), reply.begin(), reply.end());
  auto add = prompt_of(seed, 40);
  p.insert(p.end(), add.begin(), add.end());
  return p;
}

static void test_same_output() {
  printf("== 1. same output, fixed vs elastic (1 extent -> grows) ==\n");
  std::string path = "/tmp/kvelastic_test_" + std::to_string(getpid()) + "_1.json";
  kvl::Ledger L(path);
  Engine fx(nullptr, "fixed", 0, 0, false), el(&L, "el", 1, 20, true);
  for (Engine* e : {&fx, &el}) {
    std::vector<int> p = prompt_of(1, 700);
    for (int turn = 0; turn < 4; turn++) {
      const uint64_t id = 100 + turn;
      e->submit(id, p, 120, "agent1");
      e->run();
      p = next_turn(p, e->out[id], 50 + turn);
    }
    // three agents at once
    for (int a = 0; a < 3; a++) e->submit(200 + a, prompt_of(10 + a, 900), 200);
    e->run();
  }
  CHECK(fx.out == el.out, "outputs differ between the fixed and the elastic pool");
  CHECK(fx.cached == el.cached, "cache hits differ between the fixed and the elastic pool (same capacity in reach)");
  printf("  fixed and elastic: %zu requests, identical tokens and cache hits: %s; elastic committed %d of %d extents, "
         "%llu grows\n", fx.out.size(), fx.out == el.out && fx.cached == el.cached ? "yes" : "NO", el.ek.n_on, el.ek.n_ext,
         (unsigned long long)el.ek.grows);
  CHECK(el.ek.grows > 0 && el.ek.n_on > 1, "the elastic pool never grew");
  unlink(path.c_str());
}

static void test_two_engines() {
  printf("== 2. two engines, one ledger, budget 10 extents ==\n");
  std::string path = "/tmp/kvelastic_test_" + std::to_string(getpid()) + "_2.json";
  kvl::Ledger L(path);
  Engine A(&L, "A", 2, 20, true, 10), B(&L, "B", 2, 20, true, 10);
  auto budget_ok = [&](const char* where) {
    kvl::View v;
    L.with("", [&](kvl::View& x) { v = x; return false; });
    CHECK(v.committed_sum() <= 10 + 1e-6, "%s: %.1f GiB committed of 10", where, v.committed_sum());
    CHECK(A.ek.n_on >= A.ek.min_ext && B.ek.n_on >= B.ek.min_ext, "%s: an engine below its minimum", where);
    CHECK(A.ek.n_on + B.ek.n_on <= 10, "%s: %d + %d extents committed", where, A.ek.n_on, B.ek.n_on);
  };
  // A: four agents, two turns each
  std::vector<std::vector<int>> pa(4);
  for (int a = 0; a < 4; a++) pa[a] = prompt_of(30 + a, 500);
  for (int turn = 0; turn < 2; turn++) {
    for (int a = 0; a < 4; a++) A.submit(1000 + turn * 10 + a, pa[a], 100, "a" + std::to_string(a));
    A.run();
    budget_ok("A's turn");
    for (int a = 0; a < 4; a++) pa[a] = next_turn(pa[a], A.out[1000 + turn * 10 + a], 60 + turn * 10 + a);
  }
  A.tick(); B.tick();
  printf("  after A's workload: A %d ext, B %d ext\n", A.ek.n_on, B.ek.n_on);
  CHECK(A.ek.n_on > A.ek.min_ext, "A did not grow");
  // B: the same shape of work; it must get A's capacity (A idle: its extents are cold)
  std::vector<std::vector<int>> pb(4);
  for (int a = 0; a < 4; a++) pb[a] = prompt_of(70 + a, 500);
  for (int turn = 0; turn < 2; turn++) {
    for (int a = 0; a < 4; a++) B.submit(2000 + turn * 10 + a, pb[a], 100, "b" + std::to_string(a));
    for (int n = 0; !B.sc->idle(); n++) {  // A answers wants between B's steps (its broker thread in the server)
      if (n > 200000) { CHECK(false, "B did not finish"); break; }
      B.sc->step();
      if (n % 4 == 0) A.tick(), B.tick();
      CHECK(B.m.err.empty(), "B: %s", B.m.err.c_str());
      if (!B.m.err.empty()) break;
    }
    budget_ok("B's turn");
    for (int a = 0; a < 4; a++) pb[a] = next_turn(pb[a], B.out[2000 + turn * 10 + a], 90 + turn * 10 + a);
  }
  A.tick(); B.tick();
  printf("  after B's workload: A %d ext (released %llu: %llu cold, %llu blocks evicted), B %d ext (grew %llu, %llu wants)\n",
         A.ek.n_on, (unsigned long long)A.ek.ext_released, (unsigned long long)A.ek.ext_released_cold,
         (unsigned long long)A.ek.blocks_evicted, B.ek.n_on, (unsigned long long)B.ek.ext_grown, (unsigned long long)B.ek.wants);
  CHECK(A.ek.ext_released > 0, "A gave nothing back");
  CHECK(B.ek.n_on > 5, "B did not get A's capacity (%d extents)", B.ek.n_on);
  // A resumes agent a0's session: the reply must be what a fresh pool would give
  std::vector<int> p = pa[0];
  A.submit(3000, p, 100, "a0");
  for (int n = 0; !A.sc->idle(); n++) {
    if (n > 200000) { CHECK(false, "A's resume did not finish"); break; }
    A.sc->step();
    if (n % 4 == 0) B.tick(), A.tick();
  }
  Engine ref(nullptr, "ref", 0, 0, false);
  ref.submit(3000, p, 100);
  ref.run();
  CHECK(A.out[3000] == ref.out[3000], "A's resumed turn differs from a fresh computation");
  printf("  A resumed a0: %zu tokens, cached %d of %zu prompt tokens (recomputed %zu), same as a fresh pool: %s\n",
         A.out[3000].size(), A.cached[3000], p.size(), p.size() - A.cached[3000], A.out[3000] == ref.out[3000] ? "yes" : "NO");
  budget_ok("A's resume");
  CHECK(B.ek.ext_released > 0 || A.ek.n_on > A.ek.min_ext, "B never gave back to A");
  printf("  ledger: %s\n", A.ek.last.to_json().c_str());
  unlink(path.c_str());
}

static void test_never_live() {
  printf("== 3. a shrink never takes running or pinned blocks ==\n");
  std::string path = "/tmp/kvelastic_test_" + std::to_string(getpid()) + "_3.json";
  kvl::Ledger L(path);
  Engine A(&L, "A", 1, 20, true);
  // a pinned context, then a long request left running
  Request r;
  r.id = 1, r.prompt = prompt_of(5, 600), r.max_tokens = 0, r.prefill_only = true, r.ctx_name = "doc", r.ctx_pin = true;
  A.sc->submit(r);
  A.run();
  A.submit(2, prompt_of(6, 1200), 4000);
  for (int i = 0; i < 40; i++) A.sc->step();
  std::set<int> live;
  for (auto& s : A.sc->running) live.insert(s.blocks.begin(), s.blocks.end());
  for (auto& [id, n] : A.sc->cache.nodes) if (n.pin) live.insert(n.block);
  const int before = A.ek.n_on;
  const int rel = A.sc->ek_shrink(100, true, "test");
  for (int b : live) CHECK(A.mapped[b / kE], "live block %d's extent was released", b);
  printf("  %zu live blocks over %d extents; shrink released %d of %d (only extents without live blocks)\n", live.size(),
         before, rel, before);
  A.run();
  Engine ref(nullptr, "ref", 0, 0, false);
  ref.submit(2, prompt_of(6, 1200), 4000);
  ref.run();
  CHECK(A.out[2] == ref.out[2], "the running sequence's output changed across the shrink");
  unlink(path.c_str());
}

int main() {
  setenv("SNAP_GEN", "128", 0);
  test_same_output();
  test_two_engines();
  test_never_live();
  printf(g_fail ? "kvelastic_test: %d FAILED\n" : "kvelastic_test: ok\n", g_fail);
  return g_fail ? 1 : 0;
}

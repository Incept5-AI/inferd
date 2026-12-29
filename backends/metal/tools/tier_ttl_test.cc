// Host test of src/core/tier_ttl.h (0.8.3, IDEAS #172) with a fake clock: the age rules (unpinned TTL, pins by length,
// the pinned TTL, 0 = off), the sweep timer, expire() over a tier index beside a size cap (the DGX Spark tiers'
// least-recently-used trim, as in fn_model.cu / ds_model.cu tier_trim), the start-up removal of other builds' files
// with the engines' own name rules (fn_foreign / ds_foreign), touch / mtime, and the knob registry's defaults.
// Plain C++17 (the CUDA engine's dialect) so it builds on the Mac and on the DGX Spark:
//   clang++ -std=c++20 -O1 -g -fsanitize=address,undefined -Isrc tools/tier_ttl_test.cc -o build/tier_ttl_test
//   g++ -std=c++17 -O2 -DTIER_TTL_NO_REGISTRY -I../../metal/src ../../metal/tools/tier_ttl_test.cc (backends/cuda/engine:
//   build.sh tier_ttl_test; it adds the CUDA engine's environment reader, src/tier_env.h)
#include <sys/stat.h>
#include <unistd.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <set>
#include <string>
#include <vector>

#include "core/tier_ttl.h"
#ifndef TIER_TTL_NO_REGISTRY
#include "core/config.h"
#else
#include "../../cuda/engine/src/tier_env.h"
#endif

static int fails = 0, total = 0;
#define CHECK(c, msg) do { total++; if (!(c)) { fails++; printf("FAIL: %s (line %d)\n", msg, __LINE__); } } while (0)

static double g_now = 1.7e9;
static double fake_now() { return g_now; }
static const double H = 3600, D = 86400;

// A tier index shaped like the Spark engines': id -> entry with a token count, LRU clock, last use and a file.
struct Ent {
  long L = 0, used = 0;
  double last = 0;
  size_t bytes = 0;
};
struct FakeTier {
  std::string dir;
  std::map<uint64_t, Ent> tier;
  size_t disk_used = 0, cap = 0;
  long clock = 0;
  tier_ttl::Policy pol;
  std::string path(uint64_t id) const { return dir + "/" + std::to_string(id) + ".ent"; }
  void put(uint64_t id, long L, size_t bytes) {
    auto it = tier.find(id);
    if (it != tier.end()) return hit(id);
    Ent e;
    e.L = L, e.bytes = bytes, e.used = ++clock, e.last = tier_ttl::now();
    std::ofstream(path(id)) << std::string(bytes, 'x');
    tier_ttl::touch(path(id), e.last);
    tier[id] = e;
    disk_used += bytes;
    trim();
  }
  void hit(uint64_t id) {
    Ent& e = tier.at(id);
    e.used = ++clock, e.last = tier_ttl::now();
    tier_ttl::touch(path(id), e.last);
  }
  void drop(uint64_t id) {  // the engines' tier_drop: accounting first, then the file
    auto it = tier.find(id);
    disk_used -= it->second.bytes;
    tier.erase(it);
    unlink(path(id).c_str());
  }
  void trim() {  // tier_trim: least recently used first above the cap (pins do not change the cap's order)
    while (disk_used > cap && !tier.empty()) {
      auto v = tier.begin();
      for (auto it = tier.begin(); it != tier.end(); ++it)
        if (it->second.used < v->second.used) v = it;
      drop(v->first);
    }
  }
  size_t expire(double t) {
    size_t freed = 0;
    return tier_ttl::expire(
        tier, pol, t, [&](uint64_t, const Ent& e) { return std::make_pair(pol.pinned_len(e.L), e.last); },
        [](const Ent& e) { return e.bytes; }, [&](uint64_t id) { drop(id); }, &freed);
  }
  // restart: the index from the files' mtimes (the engines' tier_init)
  void reload() {
    for (auto& [id, e] : tier) e.last = tier_ttl::mtime(path(id));
  }
};

static bool exists(const std::string& p) {
  struct stat sb;
  return stat(p.c_str(), &sb) == 0;
}
static void file(const std::string& p, size_t n, double mtime) {
  std::ofstream(p) << std::string(n, 'y');
  tier_ttl::touch(p, mtime);
}

int main() {
  tier_ttl::clock_fn = fake_now;
  char tmpl[] = "/tmp/tier_ttl_test.XXXXXX";
  const std::string base = mkdtemp(tmpl);

  {  // 1. the rules
    tier_ttl::Policy p;
    CHECK(p.ttl_s == 24 * H && p.pin_ttl_s == 0 && p.foreign_s == 7 * D && p.sweep_s == 300 && p.pin_min == 0,
          "defaults: 24 h, pins never, 7 days, 300 s");
    CHECK(!p.expired(false, 0, 24 * H) && p.expired(false, 0, 24 * H + 1), "unpinned: past 24 h");
    CHECK(!p.expired(true, 0, 1e6 * H), "pinned: never by default");
    CHECK(!p.pinned_len(1 << 20), "SNAP_PIN_MIN unset: nothing pinned");
    p.pin_min = 100000;
    CHECK(p.pinned_len(100000) && !p.pinned_len(99999), "pinned at SNAP_PIN_MIN tokens and above");
    p.pin_ttl_s = 72 * H;
    CHECK(!p.expired(true, 0, 72 * H) && p.expired(true, 0, 72 * H + 1), "SNAP_PIN_TTL_H");
    p.ttl_s = 0, p.pin_ttl_s = 0;
    CHECK(!p.any() && !p.expired(false, 0, 1e9), "SNAP_TTL_H=0 and no pin TTL: no age limit");
    tier_ttl::Policy q = tier_ttl::Policy::make(0.01, 0, 7, 5, 0);
    CHECK(std::fabs(q.ttl_s - 36) < 1e-9 && q.sweep_s == 5, "fractional hours (a 36 s TTL for served checks)");
  }
#ifdef TIER_TTL_NO_REGISTRY  // the CUDA engine's reader (backends/cuda/engine/src/tier_env.h; the Mac's is its registry)
  {  // 1b. the environment, as the DGX Spark engines read it
    auto put = [](const char* k, const char* v) { setenv(k, v, 1); };
    put("SNAP_TTL_H", "48"), put("SNAP_PIN_TTL_H", "100"), put("SNAP_FOREIGN_DAYS", "0"), put("SNAP_SWEEP_S", "60");
    put("SNAP_PIN_MIN", "50000");
    tier_ttl::Policy e = tier_ttl::policy_from_env();
    CHECK(e.ttl_s == 48 * H && e.pin_ttl_s == 100 * H && e.foreign_s == 0 && e.sweep_s == 60 && e.pin_min == 50000,
          "policy_from_env: the five knobs");
    put("SNAP_TTL_H", "soon");
    CHECK(tier_ttl::policy_from_env().ttl_s == 24 * H, "a bad value falls back to the default (logged)");
    put("SNAP_TTL_H", "0.01");
    CHECK(std::fabs(tier_ttl::policy_from_env().ttl_s - 36) < 1e-9, "fractional hours");
    for (const char* k : {"SNAP_TTL_H", "SNAP_PIN_TTL_H", "SNAP_FOREIGN_DAYS", "SNAP_SWEEP_S", "SNAP_PIN_MIN"}) unsetenv(k);
  }
#endif
  {  // 2. the timer
    tier_ttl::Policy p;
    tier_ttl::Sweeper sw;
    CHECK(!sw.due(p, 1000) && !sw.due(p, 1299) && sw.due(p, 1300) && !sw.due(p, 1500) && sw.due(p, 1600), "every 300 s");
    p.sweep_s = 0;
    tier_ttl::Sweeper s0;
    CHECK(!s0.due(p, 1000) && !s0.due(p, 1e9), "SNAP_SWEEP_S=0: start only");
  }
  {  // 3. expiry with pins and the size cap
    FakeTier t;
    t.dir = base + "/idx";
    mkdir(t.dir.c_str(), 0700);
    t.cap = 1000;
    t.pol.pin_min = 5000;  // entries of >= 5000 tokens are pinned (a pack); agent turns below
    g_now = 1.7e9;
    t.put(1, 5000, 200);  // pack (pinned)
    t.put(2, 4096, 200);  // agent turn
    t.put(3, 4096, 200);
    g_now += 10 * H;
    t.put(4, 4096, 200);
    g_now += 13 * H;
    t.hit(2);             // 2 used at t0 + 23 h
    g_now += 2 * H;       // t0 + 25 h: 3 is 25 h idle, 4 is 15 h, 2 is 2 h, 1 (pinned) 25 h
    CHECK(t.expire(g_now) == 1 && !t.tier.count(3) && t.tier.count(1) && t.tier.count(2) && t.tier.count(4),
          "only the idle unpinned entry expires");
    CHECK(t.disk_used == 600 && !exists(t.path(3)) && exists(t.path(1)), "its bytes and file go, the rest stay");
    // cap inside the TTL: least recently used first, pinned or not
    g_now += H;
    t.put(5, 4096, 300);
    t.put(6, 4096, 300);  // 1200 > 1000: the oldest (1, the pack, used at t0) goes first
    CHECK(!t.tier.count(1) && t.disk_used <= t.cap, "the cap still evicts least recently used, pins included (today's rule)");
    // expiry relieves the cap: nothing over the TTL stays just because there is room
    g_now += 30 * H;
    const size_t n_idle = t.tier.size();
    CHECK(n_idle > 0 && t.expire(g_now) == n_idle, "expire everything idle");
    CHECK(t.tier.empty() && t.disk_used == 0, "all idle unpinned entries gone, nothing counted");
    // restart: mtime is the last use
    t.put(7, 4096, 10);
    t.put(8, 4096, 10);
    g_now += 20 * H;
    t.hit(8);
    g_now += 5 * H;  // 7: 25 h since its write, 8: 5 h since its hit
    for (auto& [id, e] : t.tier) e.last = 0;
    t.reload();
    CHECK(std::fabs(t.tier[8].last - (g_now - 5 * H)) < 1e-3, "a hit's touch is what the next start reads");
    CHECK(t.expire(g_now) == 1 && t.tier.count(8) && !t.tier.count(7), "after a restart: the written-only entry expires");
    // pinned TTL
    t.put(9, 6000, 10);
    t.pol.pin_ttl_s = 48 * H;
    g_now += 47 * H;
    CHECK(t.tier.count(9) && (t.expire(g_now), t.tier.count(9)), "pinned inside SNAP_PIN_TTL_H");
    g_now += 2 * H;
    CHECK((t.expire(g_now), !t.tier.count(9)), "pinned past SNAP_PIN_TTL_H");
  }
  {  // 4. other builds' files at start (the Flash-Next / Qwen4 rule)
    const std::string d = base + "/fn";
    mkdir(d.c_str(), 0700);
    const uint64_t own = 0xc5eed366c2d0755eull;
    g_now = 1.8e9;
    file(d + "/c5eed366c2d0755e-0000000000000001.fntier", 100, g_now - 30 * D);      // own: never by this rule
    file(d + "/fa736e8d8bf4e0f8-0000000000000002.fntier", 1000, g_now - 8 * D);      // other sig, 8 days: removed
    file(d + "/26a0fa5679a81611-0000000000000003.fntier", 2000, g_now - 6 * D);      // other sig, 6 days: kept
    file(d + "/c5eed366c2d0755e-0000000000000004.fntier.tmp", 50, g_now - 8 * D);    // leftover tmp: removed
    file(d + "/notes.txt", 10, g_now - 100 * D);                                      // not a tier file
    CHECK(symlink((d + "/26a0fa5679a81611-0000000000000003.fntier").c_str(),
                  (d + "/bb7a1daf35d170c6-0000000000000005.fntier").c_str()) == 0, "a symlink to a foreign file");
    tier_ttl::Policy p;
    auto r = tier_ttl::sweep_foreign(d, p, g_now, [&](const std::string& f) { return tier_ttl::fn_foreign(f, own); });
    CHECK(r.removed == 2 && r.removed_bytes == 1050 && r.kept == 1 && r.kept_bytes == 2000, "two removed (1050 B), one kept");
    CHECK(exists(d + "/c5eed366c2d0755e-0000000000000001.fntier") && exists(d + "/notes.txt"), "own and other files untouched");
    CHECK(!exists(d + "/fa736e8d8bf4e0f8-0000000000000002.fntier") && exists(d + "/26a0fa5679a81611-0000000000000003.fntier"),
          "8-day foreign file removed, 6-day kept");
    struct stat sb;
    CHECK(lstat((d + "/bb7a1daf35d170c6-0000000000000005.fntier").c_str(), &sb) == 0, "a symlink is never removed");
    p.foreign_s = 0;
    auto r0 = tier_ttl::sweep_foreign(d, p, g_now + 1000 * D, [&](const std::string& f) { return tier_ttl::fn_foreign(f, own); });
    CHECK(r0.removed == 0 && r0.kept == 1, "SNAP_FOREIGN_DAYS=0: left alone (counted)");
  }
  {  // 5. the DeepSeek rule: this rank's unreadable files and its .tmp files; never the other rank's
    const std::string d = base + "/ds";
    mkdir(d.c_str(), 0700);
    g_now = 1.8e9;
    file(d + "/00000000000000aa.r0.dstier", 100, g_now - 30 * D);      // readable (not in bad): kept
    file(d + "/00000000000000bb.r0.dstier", 200, g_now - 30 * D);      // unreadable on rank 0: removed
    file(d + "/00000000000000cc.r0.dstier.tmp", 300, g_now - 30 * D);  // rank 0 leftover: removed
    file(d + "/00000000000000dd.r1.dstier.tmp", 400, g_now - 30 * D);  // rank 1's: not rank 0's business
    file(d + "/00000000000000ee.r1.dstier", 500, g_now - 30 * D);
    std::set<std::string> bad = {"00000000000000bb.r0.dstier"};
    auto r = tier_ttl::sweep_foreign(d, tier_ttl::Policy(), g_now, [&](const std::string& f) { return tier_ttl::ds_foreign(f, 0, bad); });
    CHECK(r.removed == 2 && r.removed_bytes == 500 && r.kept == 0, "rank 0: two removed");
    CHECK(exists(d + "/00000000000000aa.r0.dstier") && exists(d + "/00000000000000dd.r1.dstier.tmp") &&
          exists(d + "/00000000000000ee.r1.dstier"), "readable and rank 1's files untouched");
  }
  {  // 6. touch / mtime
    const std::string f = base + "/t";
    file(f, 1, 1234567890.25);
    CHECK(std::fabs(tier_ttl::mtime(f) - 1234567890.25) < 1e-3, "touch sets the mtime (sub-second)");
    CHECK(tier_ttl::mtime(base + "/missing") == 0, "missing file: 0");
  }
#ifndef TIER_TTL_NO_REGISTRY
  {  // 7. the Mac registry rows carry the same defaults (docs/KNOBS.md is generated from them)
    CHECK(knob::def(KN::SNAP_TTL_H).dflt == tier_ttl::DEFAULT_TTL_H, "SNAP_TTL_H default");
    CHECK(knob::def(KN::SNAP_PIN_TTL_H).dflt == tier_ttl::DEFAULT_PIN_TTL_H, "SNAP_PIN_TTL_H default");
    CHECK(knob::def(KN::SNAP_FOREIGN_DAYS).dflt == tier_ttl::DEFAULT_FOREIGN_DAYS, "SNAP_FOREIGN_DAYS default");
    CHECK(knob::def(KN::SNAP_SWEEP_S).dflt == tier_ttl::DEFAULT_SWEEP_S, "SNAP_SWEEP_S default");
  }
#endif
  std::string cmd = "rm -rf '" + base + "'";
  if (system(cmd.c_str()) != 0) printf("could not remove %s\n", base.c_str());
  printf("tier_ttl_test: %d/%d passed\n", total - fails, total);
  return fails != 0;
}

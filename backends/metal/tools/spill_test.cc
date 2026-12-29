// Host test of the SSD tier (src/core/spill.h) with stub model buffers: round trip, checksums, quota accounting with token
// files, persistence/recovery, malformed names, the directory lock and content identity (Codex review 2026-11-02, S07);
// failed writes (quota exhaustion, a read-only directory, a disabled tier, a short write) are reported as failures and
// leave no entry, files or quota behind, so callers that acknowledge persistence can trust the status (2026-11-03, R05).
//   clang++ -std=c++20 -g -O1 -fsanitize=address,undefined -Isrc tools/spill_test.cc -o build/spill_test && build/spill_test
#include <sys/resource.h>
#include <sys/statvfs.h>
#include <cmath>
#include <sys/wait.h>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "core/cache.h"  // KV_BLOCK, CacheLayout (plain C++: core/ builds without Metal)
#include "core/spec.h"   // core::DrafterSlots (the stub drafter below)
#include "core/model.h"  // ModelInfo, core::CacheView (what the tier takes of a model)
struct Buf {
  std::vector<char> b;
  template <class T> T* ptr() { return (T*)b.data(); }
};
// The host stand-in for CacheStore (src/cache_store.h): the same layout walk over host buffers.
struct HostStore {
  core::CacheLayout L;
  size_t nsr = 0;  // rows per plane
  std::vector<Buf*> data, scales;
  template <class F> void block_regions(int b, F&& f) const {
    L.walk_block(b, nsr, [&](int s, bool sc, size_t off, size_t n) { f((sc ? scales : data)[s]->b.data() + off, n); });
  }
  template <class F> void slot_regions(int s, F&& f) const {
    L.walk_slot(s, [&](int i, size_t off, size_t n) { f(data[i]->b.data() + off, n); });
  }
};
struct Cfg {
  int hkv = 2, dh = 8, conv_k = 4, lhv = 2, ldv = 4, ldk = 4;
  int conv_dim() const { return 16; }
};
struct StubModel final : core::CacheView {
  Cfg cfg;
  bool kv8 = false;
  std::vector<Buf> kc, vc, ks, vs, conv_state, ssm_state;
  static constexpr int NS = 8 * KV_BLOCK;  // 8 blocks
  size_t kv_elem() const { return 2; }
  bool kv4 = false;
  int kv4_rot = 0;
  bool state_bf16 = false;
  size_t kv_bytes(size_t elems) const { return elems * kv_elem(); }
  size_t kv_ns() const { return NS; }
  size_t ssm_bytes() const { return (size_t)cfg.lhv * cfg.ldv * cfg.ldk * 4; }
  HostStore cache;
  StubModel() {
    for (int l = 0; l < 2; l++) {
      kc.push_back({std::vector<char>((size_t)cfg.hkv * NS * cfg.dh * 2)});
      vc.push_back({std::vector<char>((size_t)cfg.hkv * NS * cfg.dh * 2)});
    }
    for (int l = 0; l < 3; l++) {
      conv_state.push_back({std::vector<char>(4 * (size_t)(cfg.conv_k - 1) * cfg.conv_dim() * 2)});
      ssm_state.push_back({std::vector<char>(4 * ssm_bytes())});
    }
    // The layout ModelConfig::cache_layout gives this geometry (bf16 KV, fp32 state).
    cache.nsr = NS;
    for (int l = 0; l < 2; l++)
      for (int side = 0; side < 2; side++) {
        core::CacheSpec c;
        c.name = "L" + std::to_string(l) + (side ? ".v" : ".k"), c.pool = l, c.side = side, c.planes = cfg.hkv,
        c.row_elems = cfg.dh;
        cache.L.specs.push_back(c);
        cache.data.push_back(side ? &vc[l] : &kc[l]);
        cache.scales.push_back(nullptr);
      }
    for (int l = 0; l < 3; l++)
      for (int k = 0; k < 2; k++) {
        core::CacheSpec c;
        c.kind = core::CacheKind::SlotRecurrent, c.name = "gdn" + std::to_string(l) + (k ? ".ssm" : ".conv");
        c.per_slot = k ? ssm_bytes() : (size_t)(cfg.conv_k - 1) * cfg.conv_dim() * 2;
        cache.L.specs.push_back(c);
        cache.data.push_back(k ? &ssm_state[l] : &conv_state[l]);
        cache.scales.push_back(nullptr);
      }
  }
  // core::CacheView: what the tier uses of a model.
  core::ModelInfo info() const override {
    core::ModelInfo i;
    i.kv8 = kv8, i.kv4 = kv4, i.kv4_rot = kv4_rot, i.state_bf16 = state_bf16;
    return i;
  }
  const core::CacheLayout& layout() const override { return cache.L; }
  void block_regions(int b, const core::RegionFn& f) override { cache.block_regions(b, f); }
  void slot_regions(int s, const core::RegionFn& f) override { cache.slot_regions(s, f); }
  StubModel(const StubModel&) = delete;  // cache points into this object's buffers
  void fill(int seed) {
    for (auto* v : {&kc, &vc, &conv_state, &ssm_state})
      for (auto& b : *v)
        for (size_t i = 0; i < b.b.size(); i++) b.b[i] = (char)(i * 31 + seed);
  }
  void wipe() {
    for (auto* v : {&kc, &vc, &conv_state, &ssm_state})
      for (auto& b : *v) memset(b.b.data(), 0, b.b.size());
  }
};
struct Drafter : core::DrafterSlots {  // DFlash2's rings, as src/spec/dflash2.h reports them to the tier
  int ring = 1, Hkv = 1, D = 1, nl = 0;
  std::vector<Buf> kr, vr;
  size_t slot_ring_bytes() const { return (size_t)ring * Hkv * D * 2; }
  size_t slot_state_bytes() const override { return (size_t)nl * 2 * slot_ring_bytes(); }
  void slot_regions(int slot, const std::function<void(char*, size_t)>& f) override {
    const size_t rb = slot_ring_bytes();
    for (int l = 0; l < nl; l++) {
      f(kr[l].ptr<char>() + (size_t)slot * rb, rb);
      f(vr[l].ptr<char>() + (size_t)slot * rb, rb);
    }
  }
};
#include "../src/core/spill.h"

extern "C" const char* __asan_default_options() { return "exitcode=99"; }
// LeakSanitizer's documented off switch (called at its exit-time check; unused without LSan): on in the lock test's child.
static volatile int g_lsan_off = 0;
extern "C" int __lsan_is_turned_off() { return g_lsan_off; }

static int fails = 0, total = 0;
#define CHECK(c, msg) do { total++; if (!(c)) { fails++; printf("FAIL: %s (line %d)\n", msg, __LINE__); } } while (0)

static std::vector<int> toks(int nblocks, int seed) {
  std::vector<int> t((size_t)nblocks * KV_BLOCK);
  for (size_t i = 0; i < t.size(); i++) t[i] = (int)(i * 7 + seed);
  return t;
}
static uint64_t chain_hash(const std::vector<int>& t) {
  uint64_t h = SpillTier::kSeed;
  for (size_t i = 0; i < t.size() / KV_BLOCK; i++) h = SpillTier::extend(h, t.data() + i * KV_BLOCK);
  return h;
}
static bool same_block(StubModel& a, StubModel& b, int blk_a, int blk_b) {
  const size_t per = (size_t)KV_BLOCK * a.cfg.dh * 2;
  for (size_t l = 0; l < a.kc.size(); l++)
    for (int h = 0; h < a.cfg.hkv; h++) {
      size_t oa = ((size_t)h * StubModel::NS + (size_t)blk_a * KV_BLOCK) * a.cfg.dh * 2;
      size_t ob = ((size_t)h * StubModel::NS + (size_t)blk_b * KV_BLOCK) * a.cfg.dh * 2;
      if (memcmp(a.kc[l].b.data() + oa, b.kc[l].b.data() + ob, per) || memcmp(a.vc[l].b.data() + oa, b.vc[l].b.data() + ob, per))
        return false;
    }
  return true;
}
static void flip_byte(const std::string& p, long off) {
  FILE* f = fopen(p.c_str(), "r+b");
  fseek(f, off, SEEK_SET);
  int c = fgetc(f);
  fseek(f, off, SEEK_SET);
  fputc(c ^ 0x5a, f);
  fclose(f);
}

// SPILL_ASYNC=1 runs every case through the writer thread: a spill counts once its files are on disk (wait_all, then
// poll: a failed write drops the entry), which is what the synchronous checks below assume.
static bool do_spill(SpillTier& st, uint64_t h, const std::vector<int>& t, const std::vector<int>& blocks, int slot) {
  if (!st.spill(h, t, blocks, slot)) return false;
  if (!st.async) return true;
  st.take_pins();
  st.wait_all();
  st.poll();
  return st.entries.count(h) != 0;
}

static double g_fake_now = 1.0e9;  // tier_ttl's clock in section 8
static double fake_now() { return g_fake_now; }

int main() {
  // 0.8.3 clean-up knobs: the quota as given (no free-space cap) and no sibling sweep, except where a case sets them;
  // the sibling sweep must never look beyond this test's own directory.
  setenv("SPILL_FREE_PCT", "100", 1);
  setenv("SPILL_FREE_FLOOR_GIB", "0", 1);
  setenv("SNAP_FOREIGN_DAYS", "0", 1);
  char tmpl[] = "/tmp/spill_test.XXXXXX";
  std::string base = mkdtemp(tmpl);
  StubModel m, ref;
  m.fill(3), ref.fill(3);
  const auto t3 = toks(3, 1);
  const uint64_t h3 = chain_hash(t3);

  {  // 1. round trip, non-persistent
    unsetenv("SPILL_PERSIST");
    SpillTier st(m, nullptr, base, 1.0, "id A");
    CHECK(do_spill(st, h3, t3, {0, 1, 2}, 1), "spill");
    CHECK(st.used == 3 * st.bfile() + st.sfile(), "quota counts block and state files with trailers");
    CHECK(SpillTier::file_size(st.path('b', st.entries[h3].bh[0])) == st.block_bytes() + SpillTier::kTrailer, "trailer");
    m.wipe();
    CHECK(st.load(st.entries.at(h3), {4, 5, 6}, 2), "load");
    CHECK(same_block(m, ref, 4, 0) && same_block(m, ref, 6, 2), "restored KV equals spilled KV");
    CHECK(!memcmp(m.ssm_state[1].b.data() + 2 * m.ssm_bytes(), ref.ssm_state[1].b.data() + 1 * m.ssm_bytes(),
                  m.ssm_bytes()), "restored state equals spilled state");
    // 2. a corrupted block file fails the restore and drops the entry
    flip_byte(st.path('b', st.entries[h3].bh[1]), 5);
    CHECK(!st.load(st.entries.at(h3), {4, 5, 6}, 2), "corrupt block rejected");
    CHECK(st.entries.empty() && st.n_corrupt == 1 && st.used == 0, "corrupt entry dropped, quota released");
    // a corrupted state file / truncated file
    m.fill(3);
    CHECK(do_spill(st, h3, t3, {0, 1, 2}, 1), "re-spill");
    flip_byte(st.path('s', h3), 0);
    CHECK(!st.load(st.entries.at(h3), {-1, -1, -1}, 2), "corrupt state rejected");
    CHECK(st.entries.empty(), "dropped");
    CHECK(do_spill(st, h3, t3, {0, 1, 2}, 1), "re-spill 2");
    CHECK(truncate(st.path('s', h3).c_str(), (off_t)st.state_bytes()) == 0, "truncate the state file");  // trailer cut off
    CHECK(!st.load(st.entries.at(h3), {-1, -1, -1}, 2), "truncated state rejected");
  }
  {  // 3. lock: a second engine on the same SPILL_DIR is refused (in a child: the tier exits)
    SpillTier st(m, nullptr, base, 1.0, "id A");
    fflush(stdout);
    pid_t pid = fork();
    if (pid == 0) {
      // The refusal is SpillTier's exit(1). Under LeakSanitizer (Linux ASan; not on macOS) that exit runs a leak check,
      // which in a fork of a threaded process reports the parent's writer-thread memory and turns the status into 23:
      // the check is off in this child (lsan_off_in_child below), so the status is the tier's own.
      g_lsan_off = 1;
      if (!freopen("/dev/null", "w", stderr)) _exit(2);
      SpillTier other(m, nullptr, base, 1.0, "id A");
      _exit(0);
    }
    int ws = 0;
    waitpid(pid, &ws, 0);
    if (!(WIFEXITED(ws) && WEXITSTATUS(ws) == 1))
      printf("  second tier: %s %d\n", WIFEXITED(ws) ? "exit status" : "signal", WIFEXITED(ws) ? WEXITSTATUS(ws) : WTERMSIG(ws));
    CHECK(WIFEXITED(ws) && WEXITSTATUS(ws) == 1, "second tier on the same directory refused");
  }
  {  // 4. persistence: token files counted, recovery, identity change, corrupt token file, junk names
    setenv("SPILL_PERSIST", "1", 1);
    m.fill(3);
    {
      SpillTier st(m, nullptr, base, 1.0, "id P");
      CHECK(do_spill(st, h3, t3, {0, 1, 2}, 1), "persistent spill");
      CHECK(st.used == 3 * st.bfile() + st.sfile() + st.tfile(3), "quota counts the token file");
      CHECK(SpillTier::file_size(st.path('t', h3)) == st.tfile(3), "token file size");
    }
    {
      FILE* f = fopen((base + "/inferd-spill/tzzzzzzzzzzzzzzzz").c_str(), "w");  // non-hex: used to throw in stoull
      fclose(f);
      f = fopen((base + "/inferd-spill/b0123").c_str(), "w");
      fclose(f);
      SpillTier st(m, nullptr, base, 1.0, "id P");
      CHECK(st.n_recovered == 1 && st.used == 3 * st.bfile() + st.sfile() + st.tfile(3), "recovered with the same quota");
      m.wipe();
      CHECK(st.load(st.entries.at(h3), {4, 5, 6}, 2) && same_block(m, ref, 5, 1), "recovered entry restores");
    }
    flip_byte(base + "/inferd-spill/t" + [&] { char b[17]; snprintf(b, 17, "%016llx", (unsigned long long)h3); return std::string(b); }(), 4);
    {
      SpillTier st(m, nullptr, base, 1.0, "id P");
      CHECK(st.n_recovered == 0 && st.used == 0, "corrupt token file not recovered, its files removed");
      m.fill(3);
      CHECK(do_spill(st, h3, t3, {0, 1, 2}, 1), "spill again");
    }
    {
      SpillTier st(m, nullptr, base, 1.0, "id P, weights replaced");
      CHECK(st.n_recovered == 0 && st.entries.empty(), "a different identity empties the tier");
    }
    // quota: a budget that fits the blocks + state but not the token file refuses the spill
    {
      SpillTier probe(m, nullptr, base, 1.0, "q");
      const double gib = (3 * probe.bfile() + probe.sfile() + SpillTier::kTrailer) / (double)(1ull << 30);
      probe.~SpillTier();
      new (&probe) SpillTier(m, nullptr, base, gib, "q2");
      CHECK(!do_spill(probe, h3, t3, {0, 1, 2}, 1) && probe.used == 0, "token file bytes count against the quota");
    }
    unsetenv("SPILL_PERSIST");
  }
  {  // 5. content identity
    std::string d = base + "/model";
    std::filesystem::create_directories(d);
    auto write = [&](const std::string& n, const std::string& s) { FILE* f = fopen((d + "/" + n).c_str(), "wb"); fwrite(s.data(), 1, s.size(), f); fclose(f); };
    std::string hdr = R"({"w":{"dtype":"U8","shape":[200000],"data_offsets":[0,200000]}})";
    uint64_t hl = hdr.size();
    std::string file(8, '\0');
    memcpy(file.data(), &hl, 8);
    file += hdr + std::string(200000, 'x');
    write("config.json", "{\"a\":1}");
    write("model.safetensors", file);
    std::string a = SpillTier::content_id(d);
    CHECK(a == SpillTier::content_id(d), "content id is stable");
    struct stat sb;
    stat((d + "/model.safetensors").c_str(), &sb);
    file[8 + hdr.size() + 199999] = 'y';  // last byte of the data: in the final sampled window
    write("model.safetensors", file);
#ifdef __APPLE__
    struct timespec ts[2] = {sb.st_atimespec, sb.st_mtimespec};
#else
    struct timespec ts[2] = {sb.st_atim, sb.st_mtim};  // POSIX 2008 names (Linux)
#endif
    utimensat(AT_FDCWD, (d + "/model.safetensors").c_str(), ts, 0);  // same size and mtime: only the content differs
    CHECK(a != SpillTier::content_id(d), "replaced data at the same size and mtime changes the id");
    write("config.json", "{\"a\":2}");
    CHECK(a != SpillTier::content_id(d), "config change changes the id");
  }
  {  // 6. Sum64 is independent of chunking
    std::vector<char> data(1000);
    for (size_t i = 0; i < data.size(); i++) data[i] = (char)(i * 13);
    Sum64 one, many;
    one.add(data.data(), data.size());
    for (size_t i = 0; i < data.size();) { size_t c = std::min<size_t>(1 + i % 37, data.size() - i); many.add(data.data() + i, c); i += c; }
    CHECK(one.done() == many.done(), "Sum64 chunking-independent");
  }
  {  // 7. R05: failed writes report false and leave nothing behind (entries, data files, quota)
    unsetenv("SPILL_PERSIST");
    m.fill(3);
    auto data_files = [&](const std::string& dir) {
      int n = 0;
      std::error_code ec;
      for (auto& f : std::filesystem::directory_iterator(dir, ec)) {
        const char c = f.path().filename().string()[0];
        n += c == 'b' || c == 's' || c == 't';
      }
      return n;
    };
    const auto t3b = toks(3, 2);
    const uint64_t h3b = chain_hash(t3b);
    {  // quota exhaustion: one chain fits; a second cannot evict the entry being restored (pinned) and is refused
      SpillTier probe(m, nullptr, base, 1.0, "q");
      const double gib = (3 * probe.bfile() + probe.sfile()) / (double)(1ull << 30);
      probe.~SpillTier();
      new (&probe) SpillTier(m, nullptr, base, gib, "q");
      CHECK(do_spill(probe, h3, t3, {0, 1, 2}, 1), "first chain fits the quota");
      probe.pinned = h3;
      CHECK(!do_spill(probe, h3b, t3b, {3, 4, 5}, 1), "quota exhausted: second chain refused");
      CHECK(probe.entries.size() == 1 && probe.has(h3) && !probe.has(h3b), "refused chain has no entry");
      CHECK(probe.used == 3 * probe.bfile() + probe.sfile() && data_files(probe.dir) == 4, "refused chain left no files or quota");
      probe.pinned = 0;
    }
    {  // a quota smaller than one chain
      SpillTier st(m, nullptr, base, 1e-9, "q");
      CHECK(!do_spill(st, h3, t3, {0, 1, 2}, 1) && st.entries.empty() && st.used == 0 && data_files(st.dir) == 0,
            "chain larger than the quota refused");
    }
    {  // disabled tier (SPILL_GIB=0): every write refused
      SpillTier st(m, nullptr, base, 0.0, "q");
      CHECK(!do_spill(st, h3, t3, {0, 1, 2}, 1) && st.entries.empty() && st.used == 0 && data_files(st.dir) == 0,
            "zero quota refuses every chain");
    }
    if (getuid() != 0) {  // permission error: a read-only tier directory (root ignores the mode)
      SpillTier st(m, nullptr, base, 1.0, "q");
      chmod(st.dir.c_str(), 0500);
      CHECK(!do_spill(st, h3, t3, {0, 1, 2}, 1), "read-only directory: spill fails");
      CHECK(st.entries.empty() && st.used == 0 && st.block_refs.empty(), "read-only directory: no entry or quota");
      chmod(st.dir.c_str(), 0700);
      CHECK(data_files(st.dir) == 0, "read-only directory: no files");
      CHECK(do_spill(st, h3, t3, {0, 1, 2}, 1), "writable again: spill works");
    }
    {  // short write: the state file is cut by RLIMIT_FSIZE after the block files were written; all are rolled back
      SpillTier st(m, nullptr, base, 1.0, "q");
      struct rlimit old, lim;
      getrlimit(RLIMIT_FSIZE, &old);
      signal(SIGXFSZ, SIG_IGN);
      lim = old;
      lim.rlim_cur = (rlim_t)std::min(st.bfile(), st.sfile()) - 1;
      setrlimit(RLIMIT_FSIZE, &lim);
      const bool ok = do_spill(st, h3, t3, {0, 1, 2}, 1);
      setrlimit(RLIMIT_FSIZE, &old);
      CHECK(!ok && st.entries.empty() && st.used == 0 && st.block_refs.empty(), "short write: spill fails, no entry");
      CHECK(data_files(st.dir) == 0, "short write: partial files removed");
    }
  }
  {  // 8. 0.8.3 clean-up (IDEAS #170 / #172) with a fake clock: TTL, pins, owners, the entry being restored, persistence
     // (mtime = last use across a restart), the free-space quota cap, the clean stop and the sibling sweep
    unsetenv("SPILL_PERSIST");
    tier_ttl::clock_fn = fake_now;
    const double H = 3600;
    m.fill(3);
    const auto ta = toks(2, 11), tb = toks(2, 12), tc = toks(2, 13), td = toks(2, 14);
    const uint64_t ha = chain_hash(ta), hb = chain_hash(tb), hc = chain_hash(tc), hd = chain_hash(td);
    {
      SpillTier st(m, nullptr, base, 1.0, "ttl");
      CHECK(st.pol.ttl_s == 24 * H && st.pol.pin_ttl_s == 0 && st.pol.sweep_s == 300, "registry defaults: 24 h, pins never, 300 s");
      CHECK(tier_ttl::DEFAULT_TTL_H == 24 && tier_ttl::DEFAULT_FOREIGN_DAYS == 7, "tier_ttl.h defaults match the registry rows");
      g_fake_now = 1.0e9;
      CHECK(do_spill(st, ha, ta, {0, 1}, 1), "spill a (t0)");
      CHECK(st.spill(hb, tb, {2, 3}, 1, 1) && (st.take_pins(), st.wait_all(), st.poll(), st.has(hb)), "spill b, prio 1 (t0)");
      CHECK(do_spill(st, hc, tc, {4, 5}, 1), "spill c (t0)");
      g_fake_now += 20 * H;
      CHECK(do_spill(st, hd, td, {6, 7}, 1), "spill d (t0 + 20 h)");
      CHECK(st.load(st.entries.at(hc), {-1, -1}, 2), "restore c at t0 + 20 h (a hit refreshes its last use)");
      g_fake_now += 5 * H;  // t0 + 25 h: a is 25 h idle, b is pinned, c / d 5 h
      const size_t before = st.used;
      st.pinned = 0;
      CHECK(st.expire(g_fake_now) == 1 && !st.has(ha) && st.has(hb) && st.has(hc) && st.has(hd), "only a expired");
      CHECK(st.used == before - (2 * st.bfile() + st.sfile()) && st.n_expired == 1, "expiry releases a's quota");
      CHECK(!std::filesystem::exists(st.path('s', ha)), "a's files removed");
      // owned (a context or session refers to it) = pinned; the entry being restored is never dropped
      g_fake_now += 30 * H;
      st.pinned = hd;
      CHECK(st.expire(g_fake_now, [&](uint64_t h) { return h == hc; }) == 0 && st.has(hc) && st.has(hd),
            "owned c and restoring d kept");
      st.pinned = 0;
      CHECK(st.expire(g_fake_now) == 2 && st.entries.size() == 1 && st.has(hb), "c and d expire once free");
      st.pol.pin_ttl_s = 72 * H;  // b is 55 h idle
      CHECK(st.expire(g_fake_now) == 0, "pinned b inside SNAP_PIN_TTL_H");
      g_fake_now += 24 * H;
      CHECK(st.expire(g_fake_now) == 1 && st.entries.empty() && st.used == 0 && st.block_refs.empty(),
            "pinned b past SNAP_PIN_TTL_H; tier empty, nothing counted");
      // ttl 0 = no age limit
      CHECK(do_spill(st, ha, ta, {0, 1}, 1), "spill a again");
      st.pol.ttl_s = 0, st.pol.pin_ttl_s = 0;
      g_fake_now += 1000 * H;
      CHECK(st.expire(g_fake_now) == 0 && st.has(ha), "SNAP_TTL_H=0: kept");
      // the timer
      st.pol = tier_ttl::Policy();
      tier_ttl::Sweeper sw;
      CHECK(!sw.due(st.pol, g_fake_now) && !sw.due(st.pol, g_fake_now + 299) && sw.due(st.pol, g_fake_now + 300) &&
            !sw.due(st.pol, g_fake_now + 301), "sweep every SNAP_SWEEP_S");
      // the cap still evicts inside the TTL: a quota of two chains takes a third by dropping the oldest
    }
    {
      SpillTier probe(m, nullptr, base, 1.0, "cap");
      const double gib = 2 * (2 * probe.bfile() + probe.sfile()) / (double)(1ull << 30);
      probe.~SpillTier();
      new (&probe) SpillTier(m, nullptr, base, gib, "cap");
      g_fake_now += H;
      CHECK(do_spill(probe, ha, ta, {0, 1}, 1) && do_spill(probe, hb, tb, {2, 3}, 1), "two chains fill the quota");
      CHECK(do_spill(probe, hc, tc, {4, 5}, 1) && !probe.has(ha) && probe.has(hb) && probe.has(hc), "cap drops the oldest inside the TTL");
      CHECK(probe.expire(g_fake_now) == 0, "and the TTL drops nothing then");
    }
    {  // persistence: the token file's mtime is the last use; a restart drops what is past the TTL
      setenv("SPILL_PERSIST", "1", 1);
      g_fake_now = 2.0e9;
      {
        SpillTier st(m, nullptr, base, 1.0, "persist ttl");
        CHECK(do_spill(st, ha, ta, {0, 1}, 1) && do_spill(st, hb, tb, {2, 3}, 1), "two persistent chains (t1)");
        tier_ttl::touch(st.path('t', ha), g_fake_now);
        tier_ttl::touch(st.path('t', hb), g_fake_now);
        g_fake_now += 23 * H;
        CHECK(st.load(st.entries.at(hb), {-1, -1}, 2), "restore b at t1 + 23 h");
        CHECK(std::fabs(tier_ttl::mtime(st.path('t', hb)) - g_fake_now) < 1e-3, "a hit touches b's token file");
      }
      g_fake_now += 2 * H;  // t1 + 25 h: a 25 h idle, b 2 h
      {
        SpillTier st(m, nullptr, base, 1.0, "persist ttl");
        CHECK(st.n_recovered == 1 && st.has(hb) && !st.has(ha) && st.n_expired == 1, "restart: a expired, b recovered");
        CHECK(!std::filesystem::exists(st.path('t', ha)) && st.used == 2 * st.bfile() + st.sfile() + st.tfile(2),
              "a's files gone, b alone counted");
        CHECK(st.stop_clean() == 0 && std::filesystem::exists(st.path('t', hb)), "clean stop keeps a persistent tier");
      }
      unsetenv("SPILL_PERSIST");
    }
    {  // clean stop of a non-persistent tier removes its files (IDEAS #170: _exit skipped the destructor)
      SpillTier st(m, nullptr, base, 1.0, "stop");
      CHECK(do_spill(st, ha, ta, {0, 1}, 1), "spill before stop");
      const size_t b = st.stop_clean();
      CHECK(b >= 2 * st.bfile() + st.sfile() && !std::filesystem::exists(st.dir) && st.entries.empty() && st.used == 0,
            "clean stop removed the tier's files");
    }
    {  // free-space cap: quota = min(SPILL_GIB, pct x free - floor)
      setenv("SPILL_FREE_PCT", "50", 1);
      setenv("SPILL_FREE_FLOOR_GIB", "1", 1);
      SpillTier st(m, nullptr, base, 1e6, "cap free");
      struct statvfs sv;
      statvfs(st.dir.c_str(), &sv);
      const double fr = (double)sv.f_bavail * sv.f_frsize, want = std::max(0.0, fr * 0.5 - (1ull << 30));
      CHECK(st.quota_capped() && std::fabs((double)st.quota - want) < 64.0 * (1 << 20), "quota capped at 50% of free less 1 GiB");
      setenv("SPILL_FREE_PCT", "0", 1);
      SpillTier* z = nullptr;
      st.~SpillTier();
      new (&st) SpillTier(m, nullptr, base, 1.0, "cap free");
      z = &st;
      CHECK(z->quota == 0 && !z->fits(1), "no free share: quota 0, the server turns the tier off");
      setenv("SPILL_FREE_PCT", "100", 1);
      setenv("SPILL_FREE_FLOOR_GIB", "0", 1);
    }
    {  // sibling sweep: other ports' stopped tiers beside SPILL_DIR, idle over SNAP_FOREIGN_DAYS, owner marker, lock free
      const std::string root = base + "/caches";
      auto mk = [&](const std::string& n, bool owner, double age_d) {
        const std::string t = root + "/" + n + "/inferd-spill";
        std::filesystem::create_directories(t);
        if (owner) std::ofstream(t + "/.inferd-owner") << "inferd SSD tier\n";
        std::ofstream(t + "/b0000000000000001") << std::string(1000, 'x');
        std::ofstream(root + "/" + n + "/inferd-spill.lock");
        for (auto& f : std::filesystem::directory_iterator(t)) tier_ttl::touch(f.path().string(), g_fake_now - age_d * 86400);
        tier_ttl::touch(t, g_fake_now - age_d * 86400);
      };
      g_fake_now = tier_ttl::real_now();  // directory mtimes are set by creating files below: use the real clock here
      mk("spill-9001", true, 10);   // idle 10 days: removed
      mk("spill-9002", true, 2);    // idle 2 days: kept
      mk("spill-9003", false, 30);  // no owner marker: never touched
      mk("spill-9004", true, 30);   // a running server holds its lock: kept
      mk("other-9005", true, 30);   // not a spill-* name: never touched
      int held = open((root + "/spill-9004/inferd-spill.lock").c_str(), O_RDWR);
      CHECK(held >= 0 && flock(held, LOCK_EX | LOCK_NB) == 0, "hold spill-9004's lock");
      setenv("SNAP_FOREIGN_DAYS", "7", 1);
      {
        SpillTier st(m, nullptr, root + "/spill-9000", 1.0, "siblings");
        CHECK(st.siblings.removed == 1 && st.siblings.removed_bytes >= 1000 && st.siblings.kept == 1, "one removed, one kept");
        CHECK(!std::filesystem::exists(root + "/spill-9001"), "spill-9001 removed (tier, lock, directory)");
        CHECK(std::filesystem::exists(root + "/spill-9002/inferd-spill/b0000000000000001"), "spill-9002 kept (2 days)");
        CHECK(std::filesystem::exists(root + "/spill-9003/inferd-spill/b0000000000000001"), "no owner marker: untouched");
        CHECK(std::filesystem::exists(root + "/spill-9004/inferd-spill/b0000000000000001"), "held lock: untouched");
        CHECK(std::filesystem::exists(root + "/other-9005/inferd-spill/b0000000000000001"), "other names: untouched");
      }
      setenv("SNAP_FOREIGN_DAYS", "0", 1);
      mk("spill-9006", true, 100);
      {
        SpillTier st(m, nullptr, root + "/spill-9000", 1.0, "siblings");
        CHECK(st.siblings.removed == 0 && std::filesystem::exists(root + "/spill-9006/inferd-spill"), "SNAP_FOREIGN_DAYS=0: left alone");
      }
      close(held);
    }
    tier_ttl::clock_fn = tier_ttl::real_now;
  }
  std::filesystem::remove_all(base);
  {  // P9: the layout walk gives the pre-P9 file order and sizes for every uniform Qwen layout (bf16 / KV8 / KV4, any
     // head count), so SSD caches written before P9 still load. The reference is spill.h's old block_regions, verbatim
     // in (buffer, offset, bytes) form.
    struct R { int pool, side, scale; size_t off, n; bool operator==(const R& o) const {
      return pool == o.pool && side == o.side && scale == o.scale && off == o.off && n == o.n; } };
    const struct { core::Precision p; bool kv8, kv4; } precs[] = {
        {core::Precision::BF16, false, false}, {core::Precision::I8, true, false}, {core::Precision::I4, true, true}};
    bool same = true;
    int cases = 0;
    for (auto pr : precs)
      for (int H : {1, 2, 4, 8})
        for (int dh : {64, 128, 256})
          for (int pools : {1, 3, 16}) {
            const int nb = 12;
            const size_t ns = (size_t)nb * KV_BLOCK;
            core::CacheLayout L;
            for (int p = 0; p < pools; p++)
              for (int side = 0; side < 2; side++) {
                core::CacheSpec c;
                c.pool = p, c.side = side, c.planes = H, c.row_elems = dh, c.prec = pr.p, c.scales = pr.kv8;
                L.specs.push_back(c);
              }
            const size_t elems = (size_t)KV_BLOCK * H * dh;
            const size_t kv_bytes = pr.kv4 ? elems / 2 : elems * (pr.kv8 ? 1 : 2), sc_bytes = pr.kv8 ? (size_t)KV_BLOCK * H * 4 : 0;
            same &= L.block_bytes() == (size_t)pools * 2 * (kv_bytes + sc_bytes);  // the manifest's "block %zu"
            for (int b : {0, 5, nb - 1}) {
              std::vector<R> want, got;
              const size_t kb = kv_bytes / H, sb = sc_bytes / H;
              for (int l = 0; l < pools; l++)
                for (int h = 0; h < H; h++) {
                  const size_t slot = h * ns + (size_t)b * KV_BLOCK;
                  want.push_back({l, 0, 0, slot * kb / KV_BLOCK, kb});
                  want.push_back({l, 1, 0, slot * kb / KV_BLOCK, kb});
                  if (sb) {
                    want.push_back({l, 0, 1, slot * 4, sb});
                    want.push_back({l, 1, 1, slot * 4, sb});
                  }
                }
              L.walk_block(b, ns, [&](int s, bool sc, size_t off, size_t n) {
                got.push_back({L.specs[s].pool, L.specs[s].side, (int)sc, off, n});
              });
              same &= want == got;
              cases++;
            }
          }
    CHECK(same, "P9 layout walk = pre-P9 spill block regions (uniform layouts)");
    // State: GDN layers' conv then ssm, layer by layer.
    std::vector<std::pair<char*, size_t>> want, got;
    for (size_t i = 0; i < m.conv_state.size(); i++) {
      const size_t cs = (size_t)(m.cfg.conv_k - 1) * m.cfg.conv_dim() * 2, ss = m.ssm_bytes();
      want.push_back({m.conv_state[i].b.data() + 3 * cs, cs});
      want.push_back({m.ssm_state[i].b.data() + 3 * ss, ss});
    }
    m.cache.slot_regions(3, [&](char* p, size_t n) { got.push_back({p, n}); });
    CHECK(want == got && cases == 324, "P9 slot walk = pre-P9 spill state regions");
  }
  printf("spill_test: %d/%d passed\n", total - fails, total);
  return fails != 0;
}

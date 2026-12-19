// Elastic KV (issue #24): a KV memory budget shared by several inferd engines on one Mac.
//
// Each engine keeps its own KV layout, prefix cache and snapshots; what they share is a budget in GiB, kept in a ledger
// file (KV_LEDGER, default ~/.inferd/kv-budget.json) that every engine rewrites under an flock on a side file
// (<ledger>.lock). There is no daemon: an engine whose pid is gone, or whose heartbeat is older than kStaleS, is dropped
// by the next writer and its lease returns to the pool.
//
// An engine commits its KV pool in extents (ElasticKV::E blocks each; the physical pages behind the fixed virtual block
// space come and go, src/cache_store.h). It may always keep `min` GiB, may grow to `max` GiB while the shared budget has
// room, and records what it holds (committed), uses (active: blocks of running sequences), caches (trie-only blocks),
// holds empty (free) and could give back cheaply (cold: whole extents of cache-only blocks untouched for cold_s). An
// engine that cannot grow posts `want`; engines above their minimum see it at their next tick and give back, in order,
// empty extents and then cold ones (never active or pinned blocks, never below their minimum).
//
// Plain C++ (core/): no Metal. The scheduler holds the block-level bookkeeping (src/core/scheduler.h, ek_*); this file
// holds the ledger, the extent set and the counters, so a host test can run two schedulers on one ledger.
#pragma once
#include <fcntl.h>
#include <signal.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <map>
#include <string>
#include <vector>

#include "json.h"

namespace kvl {

inline double now_s() {
  return std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count();
}

inline std::string jstr(const std::string& s) {  // a JSON string literal
  std::string o = "\"";
  for (unsigned char c : s) {
    if (c == '"' || c == '\\') o += '\\', o += (char)c;
    else if (c < 0x20) { char b[8]; snprintf(b, sizeof b, "\\u%04x", c); o += b; }
    else o += (char)c;
  }
  return o + "\"";
}

// One engine's record.
struct Inst {
  long pid = 0;
  std::string model, state = "serving";  // state: starting (weights loading; fixed is an estimate) | serving
  double fixed = 0;      // GiB outside the KV pool: weights, state slots, scratch, drafter (Metal's count)
  double min = 0, max = 0, committed = 0, active = 0, cached = 0, free = 0, cold = 0, want = 0;
  double want_since = 0, hb = 0;
  std::string reason;    // the engine's last wait / reclaim reason
};

struct View {
  double device = 0;     // Metal's GPU budget (recommendedMaxWorkingSetSize), GiB: one value for the machine
  double headroom = 0;   // kept free of every engine's allocations (the machine's, not each engine's)
  double budget = 0;     // the shared KV budget (KV_SHARED_GIB); 0: device - headroom - every engine's fixed
  std::map<std::string, Inst> inst;

  double fixed_sum() const { double s = 0; for (auto& [k, i] : inst) s += i.fixed; return s; }
  double committed_sum() const { double s = 0; for (auto& [k, i] : inst) s += i.committed; return s; }
  // The KV budget the engines share.
  double kv_budget() const { return budget > 0 ? budget : std::max(0.0, device - headroom - fixed_sum()); }
  // GiB nobody holds: within the KV budget and within the machine (every engine's fixed + committed + headroom).
  double unheld() const {
    const double a = kv_budget() - committed_sum();
    const double b = device > 0 ? device - headroom - fixed_sum() - committed_sum() : a;
    return std::min(a, b);
  }
  // GiB other engines want (posted, unmet), excluding `self`.
  double wanted(const std::string& self) const {
    double s = 0;
    for (auto& [k, i] : inst) if (k != self) s += i.want;
    return s;
  }

  std::string to_json() const {
    std::string o;
    char b[512];
    snprintf(b, sizeof b, "{\"version\":1,\"device_gib\":%.3f,\"headroom_gib\":%.3f,\"budget_gib\":%.3f,\"kv_budget_gib\":%.3f,"
             "\"unheld_gib\":%.3f,\"instances\":{", device, headroom, budget, kv_budget(), unheld());
    o += b;
    bool first = true;
    for (auto& [k, i] : inst) {
      o += (first ? "" : ",") + jstr(k) + ":{";
      first = false;
      snprintf(b, sizeof b, "\"pid\":%ld,\"fixed_gib\":%.3f,\"min_gib\":%.3f,\"max_gib\":%.3f,\"committed_gib\":%.3f,"
               "\"active_gib\":%.3f,\"cached_gib\":%.3f,\"free_gib\":%.3f,\"cold_gib\":%.3f,\"want_gib\":%.3f,"
               "\"want_since\":%.3f,\"heartbeat\":%.3f,", i.pid, i.fixed, i.min, i.max, i.committed, i.active, i.cached,
               i.free, i.cold, i.want, i.want_since, i.hb);
      o += b;
      o += "\"model\":" + jstr(i.model) + ",\"state\":" + jstr(i.state) + ",\"reason\":" + jstr(i.reason) + "}";
    }
    return o + "}}";
  }
  static View from_json(const std::string& s) {
    View v;
    if (s.empty()) return v;
    json::Value j = json::parse(s);
    v.device = j["device_gib"].n, v.headroom = j["headroom_gib"].n, v.budget = j["budget_gib"].n;
    for (auto& [k, x] : j["instances"].o) {
      Inst i;
      i.pid = (long)x["pid"].n;
      i.fixed = x["fixed_gib"].n, i.min = x["min_gib"].n, i.max = x["max_gib"].n, i.committed = x["committed_gib"].n;
      i.active = x["active_gib"].n, i.cached = x["cached_gib"].n, i.free = x["free_gib"].n, i.cold = x["cold_gib"].n;
      i.want = x["want_gib"].n, i.want_since = x["want_since"].n, i.hb = x["heartbeat"].n;
      i.model = x["model"].s, i.state = x["state"].s, i.reason = x["reason"].s;
      v.inst[k] = i;
    }
    return v;
  }
};

// The ledger file. with(fn) takes the lock, reads the view (dropping dead engines), runs fn, and writes the view back
// when fn returns true. A file that does not parse is replaced (with a warning): the engines rebuild it within a tick.
struct Ledger {
  static constexpr double kStaleS = 10;
  std::string path;
  bool ok = false;
  explicit Ledger(std::string p) : path(std::move(p)) {
    std::string dir = path.substr(0, path.find_last_of('/'));
    if (!dir.empty() && dir != path) mkdir(dir.c_str(), 0700);
    ok = true;
  }
  static bool alive(long pid) { return pid > 0 && (kill((pid_t)pid, 0) == 0 || errno == EPERM); }
  template <class F> bool with(const std::string& self, F&& fn) {
    const std::string lp = path + ".lock";
    int fd = open(lp.c_str(), O_RDWR | O_CREAT, 0600);
    if (fd < 0) return false;
    if (flock(fd, LOCK_EX) != 0) { close(fd); return false; }
    View v;
    {
      FILE* f = fopen(path.c_str(), "rb");
      if (f) {
        std::string s;
        char buf[8192];
        size_t n;
        while ((n = fread(buf, 1, sizeof buf, f)) > 0) s.append(buf, n);
        fclose(f);
        try { v = View::from_json(s); } catch (std::exception& e) {
          fprintf(stderr, "kv ledger %s: unreadable (%s), rebuilt\n", path.c_str(), e.what());
          v = View();
        }
      }
    }
    const double t = now_s();
    for (auto it = v.inst.begin(); it != v.inst.end();) {
      const bool stale = it->first != self && (!alive(it->second.pid) || t - it->second.hb > kStaleS);
      it = stale ? v.inst.erase(it) : std::next(it);
    }
    const bool write = fn(v);
    bool good = true;
    if (write) {
      const std::string tmp = path + ".tmp";
      FILE* f = fopen(tmp.c_str(), "wb");
      const std::string s = v.to_json() + "\n";
      good = f && fwrite(s.data(), 1, s.size(), f) == s.size();
      if (f) good = (fclose(f) == 0) && good;
      good = good && rename(tmp.c_str(), path.c_str()) == 0;
      chmod(path.c_str(), 0600);
    }
    flock(fd, LOCK_UN);
    close(fd);
    return good;
  }
};

// One engine's elastic pool: the extent set, its lease in the ledger, and the counters /v1/memory reports.
struct ElasticKV {
  int E = 512;                 // blocks per extent (the commit unit)
  int n_ext = 0;               // extents in the virtual block space
  size_t ext_bytes = 0;        // physical bytes of one extent (every paged cache, scales included)
  int min_ext = 1, max_ext = 0;
  std::vector<char> on;        // committed extents
  std::vector<double> touch;   // per extent: last time a block in it was allocated or a prefix through it reused
  int n_on = 0;
  // The backend's map / unmap of one extent (true on success). Set by the server (Model::kv_extent).
  std::function<bool(int, bool)> commit;
  Ledger* ledger = nullptr;    // nullptr: no other engine; the lease is max
  std::string key;             // this engine's ledger key (its socket path)
  Inst me;                     // what this engine last wrote
  double cold_s = 30;          // extents untouched this long count as cold (ELASTIC_COLD_S)
  double device = 0, headroom = 0, budget = 0;  // written into the ledger (the machine's values)
  View last;                   // the view at the last tick (stats)
  double grant_cache_t = 0;    // grow(): the ledger is read at most once per ELASTIC_GROW_MS when it said no

  // counters
  uint64_t grows = 0, ext_grown = 0, shrinks = 0, ext_released = 0, ext_released_cold = 0, denied = 0, wants = 0;
  uint64_t blocks_evicted = 0, chains_spilled = 0, ticks = 0;
  double grow_ms = 0, shrink_ms = 0, wait_s = 0;
  std::deque<std::string> events;  // the last 32, with reasons

  static double gib(size_t b) { return b / 1073741824.0; }
  double committed_gib() const { return n_on * gib(ext_bytes); }
  void event(const std::string& s) {
    char b[48];
    snprintf(b, sizeof b, "%.3f ", now_s());
    events.push_back(b + s);
    while (events.size() > 32) events.pop_front();
    // 0.8.1 (issue #24): every grow / reclaim also goes to the engine log, so the events after the last /v1/memory
    // sample survive a hang (the list above keeps only the last 32 and is lost with the process)
    fprintf(stderr, "elastic KV: %s%s\n", b, s.c_str());
  }
  void setup(int n_blocks_virtual, int extent_blocks, size_t extent_bytes, double min_gib, double max_gib) {
    E = extent_blocks;
    n_ext = n_blocks_virtual / E;
    ext_bytes = extent_bytes;
    min_ext = std::clamp((int)std::ceil(min_gib / gib(ext_bytes) - 1e-9), 1, n_ext);
    max_ext = std::clamp((int)std::floor(max_gib / gib(ext_bytes) + 1e-9), min_ext, n_ext);
    on.assign(n_ext, 0);
    touch.assign(n_ext, 0.0);
    me.pid = (long)getpid();
    me.min = min_ext * gib(ext_bytes);
    me.max = max_ext * gib(ext_bytes);
  }
  // Commit the lowest uncommitted extents, up to k (no ledger: the caller checked the lease). Returns how many.
  int commit_lowest(int k, std::vector<int>* got = nullptr) {
    int n = 0;
    for (int e = 0; e < n_ext && n < k; e++) {
      if (on[e]) continue;
      if (commit && !commit(e, true)) { event("commit of extent " + std::to_string(e) + " FAILED"); break; }
      on[e] = 1, n_on++, n++;
      touch[e] = now_s();
      if (got) got->push_back(e);
    }
    return n;
  }
  bool release(int e) {
    if (!on[e]) return false;
    if (commit && !commit(e, false)) { event("release of extent " + std::to_string(e) + " FAILED"); return false; }
    on[e] = 0, n_on--;
    return true;
  }
  // How many extents this engine may add now: up to max, within what nobody holds (the ledger, when there is one).
  int grantable(int k) {
    k = std::min(k, max_ext - n_on);
    if (k <= 0) return 0;
    if (!ledger) return k;
    int g = 0;
    ledger->with(key, [&](View& v) {
      fill_machine(v);
      const double room = v.unheld();
      g = std::clamp((int)std::floor(room / gib(ext_bytes) + 1e-9), 0, k);
      if (g > 0) {  // the grant is recorded before the pages are mapped: two engines can never pass the budget together
        Inst& r = v.inst[key];
        if (r.pid == 0) r = me;
        r.committed += g * gib(ext_bytes);
        r.hb = now_s();
        me.committed = r.committed;
      }
      last = v;
      return g > 0;
    });
    return g;
  }
  // Post (or clear) a want: GiB this engine could not get.
  void post_want(double w, const std::string& why) {
    if (!ledger) return;
    const bool was = me.want > 0;
    if (w > 0 && !was) wants++;
    me.want = w;
    if (w > 0 && !was) me.want_since = now_s();
    if (w <= 0) me.want_since = 0;
    me.reason = why;
  }
  void fill_machine(View& v) const {
    v.device = std::max(v.device, device);
    v.headroom = std::max(v.headroom, headroom);
    if (budget > 0) v.budget = budget;  // the first engine started with KV_SHARED_GIB sets it; a later one may change it
  }
  // Rewrite this engine's record (heartbeat, holdings) and read the others'. Returns the GiB others want from engines
  // above their minimum (0: nothing to give back).
  double sync() {
    ticks++;
    me.committed = committed_gib();
    me.hb = now_s();
    double want_others = 0;
    if (!ledger) return 0;
    ledger->with(key, [&](View& v) {
      fill_machine(v);
      v.inst[key] = me;
      // others' wants are met first from what nobody holds; only the rest is asked of the engines above their minimum
      want_others = std::max(0.0, v.wanted(key) - std::max(0.0, v.unheld()));
      last = v;
      return true;
    });
    return want_others;
  }
  void leave() {
    if (!ledger) return;
    ledger->with(key, [&](View& v) { v.inst.erase(key); return true; });
  }
  std::string stats_json() const {
    std::string o;
    char b[1024];
    snprintf(b, sizeof b, "{\"extent_blocks\":%d,\"extent_gib\":%.4f,\"extents\":%d,\"committed_extents\":%d,\"min_gib\":%.3f,"
             "\"max_gib\":%.3f,\"committed_gib\":%.3f,\"active_gib\":%.3f,\"cached_gib\":%.3f,\"free_gib\":%.3f,"
             "\"cold_gib\":%.3f,\"want_gib\":%.3f,\"reason\":%s,\"grows\":%llu,\"extents_grown\":%llu,\"shrinks\":%llu,"
             "\"extents_released\":%llu,\"extents_released_cold\":%llu,\"grows_denied\":%llu,\"wants\":%llu,"
             "\"blocks_evicted\":%llu,\"chains_spilled\":%llu,\"grow_ms\":%.2f,\"shrink_ms\":%.2f,\"ledger\":%s,",
             E, gib(ext_bytes), n_ext, n_on, me.min, me.max, committed_gib(), me.active, me.cached, me.free, me.cold, me.want,
             jstr(me.reason).c_str(), (unsigned long long)grows, (unsigned long long)ext_grown, (unsigned long long)shrinks,
             (unsigned long long)ext_released, (unsigned long long)ext_released_cold, (unsigned long long)denied,
             (unsigned long long)wants, (unsigned long long)blocks_evicted, (unsigned long long)chains_spilled, grow_ms,
             shrink_ms, ledger ? jstr(ledger->path).c_str() : "null");
    o = b;
    o += "\"shared\":" + (ledger ? last.to_json() : std::string("null")) + ",\"events\":[";
    for (size_t i = 0; i < events.size(); i++) o += (i ? "," : "") + jstr(events[i]);
    return o + "]}";
  }
};

}  // namespace kvl

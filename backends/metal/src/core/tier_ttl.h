// Age limits for the on-disk snapshot tiers (0.8.3): the DGX Spark's `.fntier` (Flash-Next / Qwen4, SNAP_DIR) and
// `.dstier` (DeepSeek, DS_SNAP_DIR) tiers and the Mac's SSD spill tier (SPILL_DIR). Plain C++17 with no knob registry
// and no CUDA, so the CUDA engine includes it from here and tools/tier_ttl_test.cc tests it with a fake clock.
//
// - SNAP_TTL_H (hours; DEFAULT_TTL_H): an unpinned entry not used for longer than this is removed. 0 = no age limit.
// - SNAP_PIN_TTL_H (hours; 0 = never): the same for pinned entries (Spark: at least SNAP_PIN_MIN tokens, when that is
//   set; Mac: named contexts and sessions).
// - SNAP_FOREIGN_DAYS (days; DEFAULT_FOREIGN_DAYS): at start, files of another build or configuration (which this
//   engine cannot restore and does not count against its cap) are removed once they have not been used for this long.
//   0 = left alone (the behaviour before 0.8.3).
// - SNAP_SWEEP_S (seconds; DEFAULT_SWEEP_S): how often a running engine looks for expired entries.
//
// "Used" is the file's mtime: a tier sets it when it writes an entry and again on every hit (touch), so it survives a
// restart and is the same clock for this engine's entries and for another build's files (a build that is still being
// served keeps touching its own files, so they never look idle). Expiry always goes through the tier's own drop path
// (accounting first, then unlink): nothing here unlinks a file the running engine still counts.
#pragma once
#include <dirent.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <unistd.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <ctime>
#include <functional>
#include <string>
#include <vector>

namespace tier_ttl {

// The defaults (change them here, and in the Mac registry rows of src/core/config.h, which
// tools/tier_ttl_test.cc checks against these).
constexpr double DEFAULT_TTL_H = 24;
constexpr double DEFAULT_PIN_TTL_H = 0;
constexpr double DEFAULT_FOREIGN_DAYS = 7;
constexpr double DEFAULT_SWEEP_S = 300;

// Wall clock in seconds since the epoch. Tests replace it (fake clock); the engines only call now().
inline double real_now() {
  struct timeval tv;
  gettimeofday(&tv, nullptr);
  return (double)tv.tv_sec + 1e-6 * tv.tv_usec;
}
inline double (*clock_fn)() = real_now;
inline double now() { return clock_fn(); }

struct Policy {
  double ttl_s = DEFAULT_TTL_H * 3600;          // unpinned entries; <= 0: no age limit
  double pin_ttl_s = DEFAULT_PIN_TTL_H * 3600;  // pinned entries; <= 0: no age limit
  double foreign_s = DEFAULT_FOREIGN_DAYS * 86400;  // other builds' files at start; <= 0: left alone
  double sweep_s = DEFAULT_SWEEP_S;             // running engine: seconds between sweeps; <= 0: start only
  long pin_min = 0;                             // Spark: entries of at least this many tokens are pinned (0: none)
  bool pinned_len(long tokens) const { return pin_min > 0 && tokens >= pin_min; }
  bool expired(bool pinned, double last_used, double t) const {
    const double lim = pinned ? pin_ttl_s : ttl_s;
    return lim > 0 && t - last_used > lim;
  }
  bool any() const { return ttl_s > 0 || pin_ttl_s > 0; }
  // The Mac reads the knobs through its registry (spill.h); the CUDA engine through tier_env.h (backends/cuda).
  static Policy make(double ttl_h, double pin_ttl_h, double foreign_days, double sweep_s, long pin_min) {
    Policy p;
    p.ttl_s = ttl_h * 3600, p.pin_ttl_s = pin_ttl_h * 3600, p.foreign_s = foreign_days * 86400, p.sweep_s = sweep_s;
    p.pin_min = pin_min;
    return p;
  }
  std::string describe() const {
    char b[200];
    snprintf(b, sizeof b, "ttl %s, pinned ttl %s, other builds' files %s%s, sweep every %.0f s",
             ttl_s > 0 ? fmt_h(ttl_s).c_str() : "off", pin_ttl_s > 0 ? fmt_h(pin_ttl_s).c_str() : "off",
             foreign_s > 0 ? "removed when idle over " : "left alone", foreign_s > 0 ? fmt_h(foreign_s).c_str() : "", sweep_s);
    return b;
  }
  static std::string fmt_h(double s) {
    char b[32];
    snprintf(b, sizeof b, "%g h", s / 3600);
    return b;
  }
};

// The timer a running engine polls between steps (and when idle): due() is true once every sweep_s.
struct Sweeper {
  double next = 0;
  bool due(const Policy& p, double t) {
    if (p.sweep_s <= 0 || !p.any()) return false;
    if (next == 0) next = t + p.sweep_s;  // the start-up pass has just run
    if (t < next) return false;
    next = t + p.sweep_s;
    return true;
  }
};

// mtime of a path in seconds (0 when it cannot be read).
inline double mtime(const std::string& path) {
  struct stat sb;
  if (stat(path.c_str(), &sb) != 0) return 0;
#ifdef __APPLE__
  return (double)sb.st_mtimespec.tv_sec + 1e-9 * sb.st_mtimespec.tv_nsec;
#else
  return (double)sb.st_mtim.tv_sec + 1e-9 * sb.st_mtim.tv_nsec;
#endif
}
// Mark a file used at time t (its mtime, and atime): what the next start reads as its last use.
inline void touch(const std::string& path, double t) {
  struct timeval tv[2];
  tv[0].tv_sec = tv[1].tv_sec = (time_t)t;
  tv[0].tv_usec = tv[1].tv_usec = (suseconds_t)((t - std::floor(t)) * 1e6);
  utimes(path.c_str(), tv);
}

// Expire entries of a tier's index. Map: id -> entry; info(entry) gives {pinned, last_used}; drop(id) is the tier's
// own removal (accounting, then unlink; it may erase the entry). Returns the number dropped and adds their bytes
// (bytes(entry)) to *freed.
template <class Map, class Info, class Bytes, class Drop>
size_t expire(Map& m, const Policy& p, double t, Info info, Bytes bytes, Drop drop, size_t* freed) {
  if (!p.any()) return 0;
  std::vector<typename Map::key_type> ids;
  for (auto& [id, e] : m) {
    const std::pair<bool, double> pl = info(id, e);
    if (p.expired(pl.first, pl.second, t)) ids.push_back(id);
  }
  size_t n = 0;
  for (auto& id : ids) {
    auto it = m.find(id);
    if (it == m.end()) continue;
    if (freed) *freed += bytes(it->second);
    drop(id);
    n++;
  }
  return n;
}

// Start-up removal of files another build or configuration left in a tier directory. is_foreign(name) says whether a
// directory entry is such a file (never one of this engine's own); it is removed when its mtime is more than
// foreign_s before t. Counts what it removed and what it left (younger, kept for a rollback).
struct ForeignSweep {
  size_t removed = 0, kept = 0;
  uint64_t removed_bytes = 0, kept_bytes = 0;
};
inline ForeignSweep sweep_foreign(const std::string& dir, const Policy& p, double t,
                                  const std::function<bool(const std::string&)>& is_foreign) {
  ForeignSweep r;
  DIR* d = opendir(dir.c_str());
  if (!d) return r;
  std::vector<std::string> names;
  while (dirent* e = readdir(d)) {
    const std::string f = e->d_name;
    if (f != "." && f != ".." && is_foreign(f)) names.push_back(f);
  }
  closedir(d);
  for (auto& f : names) {
    const std::string path = dir + "/" + f;
    struct stat sb;
    if (lstat(path.c_str(), &sb) != 0 || !S_ISREG(sb.st_mode)) continue;  // regular files only (no links, no dirs)
    const double mt = mtime(path);
    if (p.foreign_s > 0 && t - mt > p.foreign_s && unlink(path.c_str()) == 0) {
      r.removed++, r.removed_bytes += (uint64_t)sb.st_size;
    } else {
      r.kept++, r.kept_bytes += (uint64_t)sb.st_size;
    }
  }
  return r;
}

// The DGX Spark tiers' "other build" files (shared with tools/tier_ttl_test.cc, so the test checks the engines' rule).
inline bool ends_with(const std::string& f, const std::string& x) {
  return f.size() >= x.size() && f.compare(f.size() - x.size(), x.size(), x) == 0;
}
// Flash-Next / Qwen4 (.fntier, named <sig>-<id>.fntier): another signature's entries, and any leftover .fntier.tmp.
inline bool fn_foreign(const std::string& f, uint64_t own_sig) {
  char pre[24];
  snprintf(pre, sizeof pre, "%016llx-", (unsigned long long)own_sig);
  return (ends_with(f, ".fntier") && f.compare(0, 17, pre) != 0) || ends_with(f, ".fntier.tmp");
}
// DeepSeek (.dstier, named <id>.r<rank>.dstier; no signature, it reloads across builds): this rank's files that failed
// the layout check (`bad`, collected while indexing), and this rank's leftover .tmp files. Other ranks' files: never.
template <class Set>
inline bool ds_foreign(const std::string& f, int rank, const Set& bad) {
  return bad.count(f) || ends_with(f, ".r" + std::to_string(rank) + ".dstier.tmp");
}

}  // namespace tier_ttl

// SSD tier for the prefix cache (SPILL_DIR=<dir>, SPILL_GIB=<quota, default 64>). When the cache evicts a leaf that
// carries a GDN snapshot, the chain from the root is saved so a later prompt that extends it resumes in a fraction
// of a second instead of re-prefilling it. Content-addressed (2026-10-30): a KV block's contents depend only on the
// tokens up to its end, so each block is one file named by that prefix hash ("b<hash>": every attention layer's K, V
// and 8-bit scales), written once and shared by every chain through it; a snapshot's state (conv + GDN state and the
// drafter's context ring) is one file per chain ("s<hash>"). A spill writes the state plus only the blocks not on
// disk yet (each agent turn adds a few), a restore reads the state plus only the blocks memory no longer holds. Files
// are reference-counted by the entries using them and deleted oldest-entry-first above the quota. All copies run on
// the CPU between steps (shared-storage buffers, GPU idle). The index lives in memory. (The first version rewrote the
// whole chain per spill: a 16-agent fleet on the M5 Pro wrote 96 GiB of chains whose KV never left memory.)
// SPILL_PERSIST=1 keeps the directory across restarts: each entry also has a token file ("t<hash>", written last and
// renamed into place, so it implies a complete state file and blocks), and start-up rebuilds the index from the
// token files whose state and blocks are present at the right sizes. A MANIFEST holds the identity (model, drafter,
// KV precision, block and state geometry); any difference empties the directory. Otherwise it is emptied at start-up
// and on exit.
// Hardening (Codex review 2026-11-02, S07): every file ends in a 16-byte trailer with a checksum of its contents, written
// at spill time and verified on restore (token files on recovery), so a torn or corrupted file costs a re-prefill, never
// wrong KV/state; the quota counts token files and trailers; writes and reads loop over short transfers and EINTR; an
// exclusive flock on <SPILL_DIR>/inferd-spill.lock keeps a second engine out of the directory; and the manifest's
// identity includes content_id() of the model and drafter (config bytes, safetensors headers, sizes, mtimes and sampled
// data), so replaced weights at the same path empty the tier instead of restoring stale state. Durability contract:
// no fsync; a crash may leave torn files, which the checksums reject at restore (the entry is dropped).
// Clean-up (0.8.3, IDEAS #170 / #172; src/core/tier_ttl.h): the quota is capped at SPILL_FREE_PCT of the volume's free
// space less SPILL_FREE_FLOOR_GIB at start; an entry unused for SNAP_TTL_H hours is dropped (named contexts and sessions
// after SNAP_PIN_TTL_H, default never), at start and on the server's timer; a clean stop (SIGTERM) removes a
// non-persistent tier's files (stop_clean; before, _exit skipped the destructor and left them); and at start, other
// ports' stopped tiers beside this one (spill-*/inferd-spill, owner marker, lock free) idle for SNAP_FOREIGN_DAYS are
// removed (sweep_siblings).
#pragma once
#include <dirent.h>
#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <unistd.h>
#include <algorithm>
#include <cerrno>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <thread>
#include <unordered_map>
#include "config.h"
#include "tier_ttl.h"

// Portability (Spark lane: core/ builds on Linux for backend/cuda). macOS: st_mtimespec and F_NOCACHE, as before.
// Linux: st_mtim, and no per-fd uncached flag (POSIX_FADV_NOREUSE is advisory only; the tier's files are written and
// read in whole, so the page-cache cost is bounded by SPILL_GIB).
namespace spill_os {
#ifdef __APPLE__
inline long long mtime_sec_(const struct stat& s) { return s.st_mtimespec.tv_sec; }
inline long long mtime_nsec_(const struct stat& s) { return s.st_mtimespec.tv_nsec; }
inline void no_cache_(int fd) { fcntl(fd, F_NOCACHE, 1); }
#else
inline long long mtime_sec_(const struct stat& s) { return s.st_mtim.tv_sec; }
inline long long mtime_nsec_(const struct stat& s) { return s.st_mtim.tv_nsec; }
inline void no_cache_(int fd) { posix_fadvise(fd, 0, 0, POSIX_FADV_NOREUSE); }
#endif
}  // namespace spill_os
#include "model.h"  // core::CacheView: the model's cache layout and regions (plain C++ since P15)
#include "spec.h"   // core::DrafterSlots: the drafter's per-slot state

// Streaming 64-bit checksum (xxHash64-style: four lanes over 32-byte stripes, ~10 GB/s); the result does not depend
// on how the input is split into add() calls.
struct Sum64 {
  static constexpr uint64_t P1 = 11400714785074694791ull, P2 = 14029467366897019727ull, P3 = 1609587929392839161ull;
  uint64_t v[4] = {P1 + P2, P2, 0, 0 - P1}, total = 0;
  unsigned char tail[32];
  size_t nt = 0;
  static uint64_t rotl(uint64_t x, int r) { return (x << r) | (x >> (64 - r)); }
  void stripe(const unsigned char* p) {
    for (int i = 0; i < 4; i++) {
      uint64_t x;
      memcpy(&x, p + 8 * i, 8);
      v[i] = rotl(v[i] + x * P2, 31) * P1;
    }
  }
  void add(const void* data, size_t n) {
    const unsigned char* p = (const unsigned char*)data;
    total += n;
    if (nt) {
      size_t c = std::min(n, 32 - nt);
      memcpy(tail + nt, p, c);
      nt += c, p += c, n -= c;
      if (nt < 32) return;
      stripe(tail);
      nt = 0;
    }
    for (; n >= 32; p += 32, n -= 32) stripe(p);
    memcpy(tail, p, n);
    nt = n;
  }
  uint64_t done() const {
    uint64_t h = rotl(v[0], 1) + rotl(v[1], 7) + rotl(v[2], 12) + rotl(v[3], 18) + total;
    for (size_t i = 0; i < nt; i++) h = rotl(h ^ (tail[i] * P3), 11) * P1;
    h ^= h >> 33, h *= P2, h ^= h >> 29, h *= P3, h ^= h >> 32;
    return h;
  }
};

struct SpillTier {
  core::CacheView& m;
  core::DrafterSlots* d;  // the drafter's per-slot state (its context rings), or none
  std::string dir;
  size_t quota, used = 0;
  struct Entry {
    int depth;
    std::vector<int> tokens;      // depth * KV_BLOCK
    std::vector<uint64_t> bh;     // prefix hash at the end of each block
    uint64_t h;                   // prefix hash of the whole chain (the state file's name)
    uint64_t last;
    int prio = 0;  // 1: a named context or an agent session's latest turn (dropped after every prio-0 entry)
    double last_s = 0;  // wall-clock last use (tier_ttl::now(); with SPILL_PERSIST, the token file's mtime)
  };
  std::unordered_map<uint64_t, Entry> entries;   // prefix hash -> entry
  std::unordered_map<uint64_t, int> block_refs;  // block file -> entries using it
  uint64_t clock = 0, n_spilled = 0, n_restored = 0;
  double spill_s = 0, restore_s = 0;
  size_t bytes_w = 0, bytes_r = 0;

  // SPILL_ASYNC (q27-gap 25 Nov, opt-in, host-only): spill() does the index and quota work at once but leaves the file
  // writes to one writer thread. The state slot is copied to host memory first (the slot is reused at once); the KV
  // blocks are written from GPU memory in place, so the caller pins them (take_pins) until poll() reports the job done.
  // A restore or drop while any job is pending waits for the writer to drain. 16 x 16k round 1 spent ~3.3 s of one
  // step writing 14 GiB synchronously.
  bool async = knob::i(KN::SPILL_ASYNC) > 0;
  struct Job {
    uint64_t h = 0;
    std::vector<std::pair<std::string, std::vector<std::pair<const char*, size_t>>>> files;  // block files: regions in place
    std::string state_path;
    std::vector<char> state;  // the state slot's bytes, copied at spill time
    std::string tok_path;      // persist: the token file (written last, renamed into place)
    std::vector<int> tokens;
    std::vector<int> pins;     // memory blocks the caller pinned for this job
    bool ok = true;
  };
  std::mutex jmu;
  std::condition_variable jcv;
  std::deque<Job*> jq, jdone;
  size_t jpending = 0;  // queued or being written (guarded by jmu)
  std::vector<int> new_pins;  // blocks pinned by the last spill() (take_pins)
  std::thread writer;
  bool wstop = false;
  size_t async_max = (size_t)knob::i(KN::SPILL_ASYNC_MAX);  // queued jobs before spill() waits (each holds a state copy: 168 MiB on the 27B)
  double async_wait_s = 0;
  void writer_loop() {
    for (;;) {
      Job* j;
      {
        std::unique_lock<std::mutex> l(jmu);
        jcv.wait(l, [&] { return wstop || !jq.empty(); });
        if (jq.empty()) return;
        j = jq.front();
        jq.pop_front();
      }
      for (auto& [p, regs] : j->files)
        if (j->ok) j->ok = write_file(p, [&](auto f) { for (auto& [q, n] : regs) f(q, n); });
      if (j->ok) j->ok = write_file(j->state_path, [&](auto f) { f(j->state.data(), j->state.size()); });
      if (j->ok && !j->tok_path.empty()) {
        const std::string tmp = j->tok_path + ".tmp";
        j->ok = write_file(tmp, [&](auto f) { f((const char*)j->tokens.data(), j->tokens.size() * 4); }) &&
                rename(tmp.c_str(), j->tok_path.c_str()) == 0;
        if (!j->ok) unlink(tmp.c_str());
      }
      std::vector<char>().swap(j->state);
      {
        std::lock_guard<std::mutex> l(jmu);
        jdone.push_back(j);
        jpending--;
      }
      jcv.notify_all();
    }
  }
  void wait_all() {  // until every queued job is written (restores, drops, shutdown)
    if (!async) return;
    auto t0 = std::chrono::steady_clock::now();
    std::unique_lock<std::mutex> l(jmu);
    jcv.wait(l, [&] { return jpending == 0; });
    async_wait_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  }
  std::vector<int> take_pins() { std::vector<int> v; v.swap(new_pins); return v; }
  // Finished jobs: the blocks to unpin; a failed job's entry is dropped (its files may be torn).
  std::vector<int> poll() {
    std::deque<Job*> d;
    {
      std::lock_guard<std::mutex> l(jmu);
      d.swap(jdone);
    }
    std::vector<int> unpin;
    for (Job* j : d) {
      unpin.insert(unpin.end(), j->pins.begin(), j->pins.end());
      if (!j->ok && entries.count(j->h)) {
        fprintf(stderr, "spill: async write FAILED for a %zu-block chain: entry dropped\n", j->files.size());
        drop(j->h);
      }
      delete j;
    }
    return unpin;
  }

  bool persist = false;
  size_t n_recovered = 0;
  int lock_fd = -1;
  static constexpr size_t kTrailer = 16;  // "inferdS1" + Sum64 of the file's contents
  static constexpr char kMagic[9] = "inferdS1";
  size_t n_corrupt = 0;

  // Content identity of a checkpoint directory for the manifest: config.json's bytes, and per *.safetensors file (by
  // name) its size, mtime, header and four sampled 64 KiB windows of its data. Cheap (a few MiB read); catches
  // re-quantised or replaced weights at the same path, which the path alone did not (Codex review 2026-11-02, S07).
  static std::string content_id(const std::string& d) {
    Sum64 h;
    std::string cfg = slurp(d + "/config.json");
    h.add(cfg.data(), cfg.size());
    std::vector<std::string> names;
    if (DIR* dp = opendir(d.c_str())) {
      while (dirent* de = readdir(dp)) {
        std::string n = de->d_name;
        if (n.size() > 12 && n.compare(n.size() - 12, 12, ".safetensors") == 0) names.push_back(n);
      }
      closedir(dp);
    }
    std::sort(names.begin(), names.end());
    std::vector<char> buf(64 << 10);
    for (auto& n : names) {
      h.add(n.data(), n.size() + 1);
      int fd = open((d + "/" + n).c_str(), O_RDONLY | O_CLOEXEC);
      struct stat st;
      if (fd < 0 || fstat(fd, &st) != 0) { if (fd >= 0) close(fd); h.add("?", 1); continue; }
      const uint64_t meta[3] = {(uint64_t)st.st_size, (uint64_t)spill_os::mtime_sec_(st), (uint64_t)spill_os::mtime_nsec_(st)};
      h.add(meta, sizeof meta);
      uint64_t hlen = 0;
      if (pread(fd, &hlen, 8, 0) == 8 && hlen <= (100ull << 20) && hlen + 8 <= (uint64_t)st.st_size) {
        std::string hdr(hlen, '\0');
        if (pread(fd, hdr.data(), hlen, 8) == (ssize_t)hlen) h.add(hdr.data(), hdr.size());
        const uint64_t data = 8 + hlen, span = (uint64_t)st.st_size - data;
        for (int k = 0; k < 4 && span; k++) {
          uint64_t off = data + (span > buf.size() ? (span - buf.size()) * k / 3 : 0);
          ssize_t r = pread(fd, buf.data(), std::min<uint64_t>(buf.size(), span), off);
          if (r > 0) h.add(buf.data(), (size_t)r);
        }
      }
      close(fd);
    }
    char out[24];
    snprintf(out, sizeof out, "%016llx", (unsigned long long)h.done());
    return out;
  }

  // The tier lives in <SPILL_DIR>/inferd-spill, which it owns: only that subdirectory is ever cleared or removed, so a
  // mistaken SPILL_DIR (a home or project directory) cannot be deleted (Codex review F04, 2026-11-01).
  // Age limits (tier_ttl.h). pol is public so a test can set it before calling expire().
  tier_ttl::Policy pol = tier_ttl::Policy::make(knob::strictf(KN::SNAP_TTL_H), knob::strictf(KN::SNAP_PIN_TTL_H),
                                                knob::strictf(KN::SNAP_FOREIGN_DAYS), knob::strictf(KN::SNAP_SWEEP_S), 0);
  tier_ttl::Sweeper sweeper;
  size_t n_expired = 0, bytes_expired = 0;
  size_t quota_asked = 0;      // SPILL_GIB
  double free_at_start = -1;   // the volume's free bytes when the quota was set (-1: unknown)
  tier_ttl::ForeignSweep siblings;  // other ports' stopped tiers (sweep_siblings)

  SpillTier(core::CacheView& m, core::DrafterSlots* d, const std::string& base, double gib, const std::string& identity = "")
      : m(m), d(d), dir(base + "/inferd-spill"), quota((size_t)(gib * (1ull << 30))) {
    quota_asked = quota;
    persist = knob::on(KN::SPILL_PERSIST);
    if (async) writer = std::thread([this] { writer_loop(); });
    // One engine per tier: an exclusive lock beside the directory (inside it would be deleted by a clear), held for the
    // engine's lifetime (the kernel releases it if the process dies).
    std::error_code lec;
    std::filesystem::create_directories(base, lec);
    const std::string lock = base + "/inferd-spill.lock";
    lock_fd = open(lock.c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0600);
    if (lock_fd < 0 || flock(lock_fd, LOCK_EX | LOCK_NB) != 0) {
      fprintf(stderr, "spill: %s is in use by another inferd (cannot lock %s: %s)\n", dir.c_str(), lock.c_str(),
              strerror(errno));
      exit(1);
    }
    char geo[200];
    const core::ModelInfo mi = m.info();  // the cache precision options
    snprintf(geo, sizeof geo, "kv8 %d block %zu state %zu kv_block %d planes format 2 (checksummed) w4a8 %s", (int)mi.kv8,
             block_bytes(), state_bytes(), KV_BLOCK, knob::text(KN::W4A8, "default").c_str());
    if (mi.kv4) snprintf(geo + strlen(geo), sizeof geo - strlen(geo), " kv4 rot %d", mi.kv4_rot);  // (KV8 manifests unchanged)
    if (mi.state_bf16) snprintf(geo + strlen(geo), sizeof geo - strlen(geo), " state bf16");  // (fp32 manifests unchanged)
    const std::string manifest = identity + "\n" + geo + "\n";
    siblings = sweep_siblings(base, pol, tier_ttl::now());
    if (persist && slurp(dir + "/MANIFEST") == manifest) {
      cap_quota(dir_bytes(dir));
      recover();
      return;
    }
    // Only clear a directory this engine created (its owner marker), or an empty one (Codex review R07).
    std::error_code ec;
    if (std::filesystem::exists(dir) && !std::filesystem::exists(dir + "/.inferd-owner") &&
        !std::filesystem::is_empty(dir, ec)) {
      fprintf(stderr, "spill: %s exists, is not empty and has no .inferd-owner marker: refusing to clear it\n", dir.c_str());
      exit(1);
    }
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
    std::filesystem::permissions(dir, std::filesystem::perms::owner_all, ec);  // prompts and state: private
    std::ofstream(dir + "/.inferd-owner") << "inferd SSD tier\n";
    if (persist) {
      std::ofstream f(dir + "/MANIFEST");
      f << manifest;
    }
    cap_quota(0);
  }

  // SPILL_FREE_PCT / SPILL_FREE_FLOOR_GIB (IDEAS #170): quota = min(SPILL_GIB, own + pct x free - floor), where own is
  // what a persistent tier already holds (it is part of the used space, not of the free space).
  void cap_quota(size_t own) {
    struct statvfs sv;
    if (statvfs(dir.c_str(), &sv) != 0) return;
    free_at_start = (double)sv.f_bavail * (double)sv.f_frsize;
    const double pct = knob::strictf(KN::SPILL_FREE_PCT), floor_b = knob::strictf(KN::SPILL_FREE_FLOOR_GIB) * (1ull << 30);
    const double allow = std::max(0.0, free_at_start * pct / 100.0 - floor_b);
    quota = (size_t)std::min<double>((double)quota_asked, (double)own + allow);
  }
  bool quota_capped() const { return quota < quota_asked; }
  // Room for at least one context of `blocks` KV blocks (otherwise every spill fails: the server turns the tier off).
  bool fits(int blocks) const { return quota >= (size_t)blocks * bfile() + sfile() + tfile(blocks); }
  static size_t dir_bytes(const std::string& p) {
    size_t n = 0;
    std::error_code ec;
    for (auto& f : std::filesystem::directory_iterator(p, ec))
      if (f.is_regular_file(ec)) n += (size_t)f.file_size(ec);
    return n;
  }

  // SNAP_FOREIGN_DAYS for the Mac: run.sh gives each port its own SPILL_DIR (~/Library/Caches/inferd/spill-<port>), and
  // a server that was killed (not stopped) left its tier there. At start, each sibling spill-* directory of `base` whose
  // inferd-spill holds the owner marker, whose lock no running inferd holds, and whose newest file is older than
  // foreign_s is removed (its tier, its lock file, then the directory if that leaves it empty). Nothing else is touched.
  static tier_ttl::ForeignSweep sweep_siblings(const std::string& base, const tier_ttl::Policy& p, double t) {
    tier_ttl::ForeignSweep r;
    std::error_code ec;
    std::filesystem::path b = std::filesystem::path(base).lexically_normal();
    if (!b.has_filename()) b = b.parent_path();  // a trailing slash
    const std::filesystem::path parent = b.parent_path();
    const std::string self = b.filename().string();
    if (parent.empty() || p.foreign_s <= 0) return r;  // 0: other tiers are not even looked at
    for (auto& e : std::filesystem::directory_iterator(parent, ec)) {
      const std::string name = e.path().filename().string();
      if (name == self || name.compare(0, 6, "spill-") != 0 || e.is_symlink(ec) || !e.is_directory(ec)) continue;
      const std::string sib = e.path().string(), tier = sib + "/inferd-spill", lock = sib + "/inferd-spill.lock";
      struct stat st;
      if (lstat(tier.c_str(), &st) != 0 || !S_ISDIR(st.st_mode) || lstat((tier + "/.inferd-owner").c_str(), &st) != 0 ||
          !S_ISREG(st.st_mode))
        continue;
      int fd = open(lock.c_str(), O_RDWR | O_CLOEXEC | O_NOFOLLOW);
      if (fd >= 0 && flock(fd, LOCK_EX | LOCK_NB) != 0) {  // a running inferd holds it
        close(fd);
        continue;
      }
      double newest = tier_ttl::mtime(tier);
      size_t bytes = 0;
      for (auto& f : std::filesystem::directory_iterator(tier, ec)) {
        newest = std::max(newest, tier_ttl::mtime(f.path().string()));
        if (f.is_regular_file(ec)) bytes += (size_t)f.file_size(ec);
      }
      if (p.foreign_s > 0 && t - newest > p.foreign_s) {
        std::error_code rec;
        std::filesystem::remove_all(tier, rec);
        if (!rec) {
          unlink(lock.c_str());
          rmdir(sib.c_str());  // only if that left it empty
          r.removed++, r.removed_bytes += bytes;
        }
      } else {
        r.kept++, r.kept_bytes += bytes;
      }
      if (fd >= 0) close(fd);
    }
    return r;
  }

  // SNAP_TTL_H / SNAP_PIN_TTL_H: drop entries not used within the limit. owned(h): a named context or session still
  // refers to the entry (the scheduler's ssd_shared); such entries and prio-1 ones are pinned. The entry being
  // restored (pinned) is never dropped. Returns the number dropped.
  size_t expire(double t, const std::function<bool(uint64_t)>& owned = nullptr) {
    if (!pol.any()) return 0;
    std::vector<uint64_t> ids;
    for (auto& [h, e] : entries)
      if (h != pinned && pol.expired(e.prio > 0 || (owned && owned(h)), e.last_s, t)) ids.push_back(h);
    const size_t before = used;
    for (uint64_t h : ids)
      if (entries.count(h)) drop(h);
    n_expired += ids.size(), bytes_expired += before - used;
    if (!ids.empty())
      fprintf(stderr, "spill: %zu entries expired (%.2f GiB freed; %s); %zu left (%.2f GiB)\n", ids.size(),
              (before - used) / 1073741824.0, pol.describe().c_str(), entries.size(), used / 1073741824.0);
    return ids.size();
  }
  // a hit: last use now (and, with SPILL_PERSIST, the token file's mtime, which the next start reads)
  void used_now(Entry& e) {
    e.last_s = tier_ttl::now();
    if (persist) tier_ttl::touch(path('t', e.h), e.last_s);
  }
  // A clean stop (SIGTERM, server.mm): every queued write finished, then a non-persistent tier's files removed (the
  // destructor does the same, but the shutdown path ends in _exit). Returns the bytes removed.
  size_t stop_clean() {
    wait_all();
    if (persist) return 0;
    const size_t b = dir_bytes(dir);
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    entries.clear(), block_refs.clear(), used = 0;
    return ec ? 0 : b;
  }
  ~SpillTier() {
    if (writer.joinable()) {
      { std::lock_guard<std::mutex> l(jmu); wstop = true; }
      jcv.notify_all();
      writer.join();
    }
    if (!persist) std::filesystem::remove_all(dir);
    if (lock_fd >= 0) close(lock_fd);  // releases the flock
  }

  static std::string slurp(const std::string& p) {
    std::ifstream f(p, std::ios::binary);
    return f ? std::string(std::istreambuf_iterator<char>(f), {}) : std::string();
  }
  static size_t file_size(const std::string& p) {
    struct stat st;
    return stat(p.c_str(), &st) == 0 ? (size_t)st.st_size : SIZE_MAX;
  }
  // "<kind><16 hex digits>" -> the hash; false for anything else (recovery used to std::stoull, which throws).
  static bool parse_name(const std::string& n, char kind, uint64_t* h) {
    if (n.size() != 17 || n[0] != kind) return false;
    uint64_t v = 0;
    for (size_t i = 1; i < 17; i++) {
      int c = n[i], x = c >= '0' && c <= '9' ? c - '0' : c >= 'a' && c <= 'f' ? c - 'a' + 10 : -1;
      if (x < 0) return false;
      v = v << 4 | (uint64_t)x;
    }
    *h = v;
    return true;
  }
  // On-disk sizes, trailers included; token files exist only with SPILL_PERSIST.
  size_t bfile() const { return block_bytes() + kTrailer; }
  size_t sfile() const { return state_bytes() + kTrailer; }
  size_t tfile(int depth) const { return persist ? (size_t)depth * KV_BLOCK * 4 + kTrailer : 0; }
  // A whole small file (a token file) with a valid trailer -> its contents; empty on any mismatch.
  static std::string slurp_checked(const std::string& p) {
    std::string raw = slurp(p);
    if (raw.size() < kTrailer || memcmp(raw.data() + raw.size() - kTrailer, kMagic, 8)) return {};
    Sum64 h;
    h.add(raw.data(), raw.size() - kTrailer);
    uint64_t want;
    memcpy(&want, raw.data() + raw.size() - 8, 8);
    if (h.done() != want) return {};
    raw.resize(raw.size() - kTrailer);
    return raw;
  }

  // Rebuild the index from the token files; drop entries with a missing or short file, then files no entry uses.
  void recover() {
    std::vector<std::pair<uint64_t, std::vector<int>>> found;
    std::error_code ec;
    for (auto& f : std::filesystem::directory_iterator(dir, ec)) {
      const std::string n = f.path().filename().string();
      uint64_t th;
      if (!parse_name(n, 't', &th)) continue;
      std::string raw = slurp_checked(f.path().string());  // checksum-verified, or empty
      if (raw.empty() || raw.size() % (KV_BLOCK * 4)) continue;
      std::vector<int> toks(raw.size() / 4);
      memcpy(toks.data(), raw.data(), raw.size());
      found.push_back({th, std::move(toks)});
    }
    std::sort(found.begin(), found.end(), [](auto& a, auto& b) { return a.second.size() < b.second.size(); });
    for (auto& [h, toks] : found) {
      Entry e{(int)(toks.size() / KV_BLOCK), std::move(toks), {}, h, 0};
      uint64_t bh = kSeed;
      bool ok = file_size(path('s', h)) == sfile();
      for (int i = 0; i < e.depth && ok; i++) {
        bh = extend(bh, e.tokens.data() + (size_t)i * KV_BLOCK);
        e.bh.push_back(bh);
        ok = block_refs.count(bh) || file_size(path('b', bh)) == bfile();
      }
      if (!ok || bh != h) {
        unlink(path('t', h).c_str());
        continue;
      }
      used += sfile() + tfile(e.depth);
      for (uint64_t b : e.bh)
        if (block_refs[b]++ == 0) used += bfile();
      e.last = ++clock;  // shortest first: the deepest chains are the most recently useful guess
      e.last_s = tier_ttl::mtime(path('t', h));
      entries[h] = std::move(e);
    }
    for (auto& f : std::filesystem::directory_iterator(dir, ec)) {
      const std::string n = f.path().filename().string();
      if (n.size() == 21 && n.compare(17, 4, ".tmp") == 0) { unlink(f.path().c_str()); continue; }
      uint64_t h;
      if (!parse_name(n, n.empty() ? '?' : n[0], &h)) continue;
      if ((n[0] == 'b' && !block_refs.count(h)) || ((n[0] == 's' || n[0] == 't') && !entries.count(h)))
        unlink(f.path().c_str());
    }
    expire(tier_ttl::now());
    n_recovered = entries.size();
    while (used > quota && drop_oldest()) {}
  }

  // Hash of the first `depth` blocks of tokens, extended one block at a time by `extend`.
  static uint64_t extend(uint64_t h, const int* t) {
    for (int i = 0; i < KV_BLOCK; i++) h = (h ^ (uint32_t)t[i]) * 1099511628211ull;
    return h;
  }
  static constexpr uint64_t kSeed = 1469598103934665603ull;

  // Sizes from the model's cache layout (refactor P9, src/core/cache.h): every paged spec of a block, every slot spec of
  // a sequence's state, plus the drafter's context rings. For a uniform Qwen layout these equal the pre-P9 formulas
  // (KV pools x 2 x (K + scales); GDN layers x (conv + ssm)), so the manifest below is unchanged.
  size_t block_bytes() const { return m.layout().block_bytes(); }
  size_t state_bytes() const { return m.layout().slot_bytes() + (d ? d->slot_state_bytes() : 0); }

  bool has(uint64_t h) const { return entries.count(h) != 0; }
  std::string path(char kind, uint64_t h) const {
    char b[32];
    snprintf(b, sizeof b, "/%c%016llx", kind, (unsigned long long)h);
    return dir + b;
  }

  // The regions of one block (every paged cache, head-plane aware: core::CacheView::block_regions) and of one state
  // slot (every slot cache, then the drafter's rings), in file order: f(ptr, bytes).
  template <class F> void block_regions(int b, F&& f) { m.block_regions(b, f); }
  template <class F> void state_regions(int slot, F&& f) {
    m.slot_regions(slot, f);
    if (d) d->slot_regions(slot, f);  // DFlash2: each layer's K then V ring of the slot
  }

  // Write / read a file of regions through a 64 MiB staging buffer (large sequential I/O, no page cache). The file
  // ends in a trailer (magic + Sum64 of the contents); read_file verifies it and fails on a mismatch.
  static bool write_all(int fd, const char* p, size_t n) {
    while (n) {
      ssize_t w = write(fd, p, n);
      if (w < 0 && errno == EINTR) continue;
      if (w <= 0) return false;
      p += w, n -= (size_t)w;
    }
    return true;
  }
  static ssize_t read_some(int fd, char* p, size_t n) {
    for (;;) {
      ssize_t r = read(fd, p, n);
      if (r < 0 && errno == EINTR) continue;
      return r;
    }
  }
  template <class R> bool write_file(const std::string& p, R&& regions) {
    int fd = open(p.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
    if (fd < 0) return false;
    spill_os::no_cache_(fd);  // keep the page cache out of the way (on a 32 GB machine it competes with the GPU)
    static std::vector<char> buf(64 << 20);
    size_t fill = 0;
    bool ok = true;
    Sum64 sum;
    auto flush = [&]() {
      if (fill && ok) ok = write_all(fd, buf.data(), fill);
      fill = 0;
    };
    regions([&](const char* q, size_t n) {
      sum.add(q, n);
      while (n) {
        size_t c = std::min(n, buf.size() - fill);
        memcpy(buf.data() + fill, q, c);
        fill += c; q += c; n -= c;
        if (fill == buf.size()) flush();
      }
    });
    if (fill + kTrailer > buf.size()) flush();
    const uint64_t h = sum.done();
    memcpy(buf.data() + fill, kMagic, 8);
    memcpy(buf.data() + fill + 8, &h, 8);
    fill += kTrailer;
    flush();
    if (close(fd) != 0) ok = false;
    if (!ok) unlink(p.c_str());
    return ok;
  }
  template <class R> bool read_file(const std::string& p, R&& regions) {
    int fd = open(p.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) return false;
    spill_os::no_cache_(fd);
    static std::vector<char> buf(64 << 20);
    size_t have = 0, pos = 0;
    bool ok = true;
    Sum64 sum;
    auto take = [&](char* q, size_t n, bool hash) {
      while (n && ok) {
        if (pos == have) {
          pos = 0;
          ssize_t r = read_some(fd, buf.data(), buf.size());
          have = r > 0 ? (size_t)r : 0;
          if (r <= 0) { ok = false; return; }
        }
        size_t c = std::min(n, have - pos);
        memcpy(q, buf.data() + pos, c);
        if (hash) sum.add(q, c);
        q += c; pos += c; n -= c;
      }
    };
    regions([&](char* q, size_t n) { take(q, n, true); });
    char tr[kTrailer];
    take(tr, kTrailer, false);
    uint64_t want = 0;
    memcpy(&want, tr + 8, 8);
    if (ok && (memcmp(tr, kMagic, 8) || want != sum.done())) {
      fprintf(stderr, "spill: checksum mismatch in %s: discarding it\n", p.c_str());
      n_corrupt++;
      ok = false;
    }
    close(fd);
    return ok;
  }

  void drop(uint64_t h) {
    wait_all();  // SPILL_ASYNC: no file of a pending job is unlinked under the writer
    Entry& e = entries.at(h);
    unlink(path('t', h).c_str());  // first: without it a restart ignores the rest
    unlink(path('s', h).c_str());
    used -= sfile() + tfile(e.depth);
    for (uint64_t b : e.bh)
      if (--block_refs[b] == 0) {
        unlink(path('b', b).c_str());
        block_refs.erase(b);
        used -= bfile();
      }
    entries.erase(h);
  }
  uint64_t pinned = 0;  // an entry being restored (its hash): never dropped (Codex review F01)
  bool drop_oldest() {  // false when nothing can be dropped (empty, or only the pinned entry left)
    auto victim = entries.end();
    for (auto it = entries.begin(); it != entries.end(); ++it)
      if (it->first != pinned && (victim == entries.end() || it->second.prio < victim->second.prio ||
                                  (it->second.prio == victim->second.prio && it->second.last < victim->second.last)))
        victim = it;
    if (victim == entries.end()) return false;
    drop(victim->first);
    return true;
  }

  // Save a chain: tokens of blocks.size() blocks, their KV (blocks[i], in memory now), the state in `slot`.
  bool spill(uint64_t h, const std::vector<int>& tokens, const std::vector<int>& blocks, int slot, int prio = 0) {
    if (has(h)) {
      entries[h].last = ++clock;
      entries[h].prio = std::max(entries[h].prio, prio);
      used_now(entries[h]);
      return true;
    }
    auto t0 = std::chrono::steady_clock::now();
    Entry e{(int)blocks.size(), tokens, {}, h, 0};
    uint64_t bh = kSeed;
    size_t fresh = 0;
    for (size_t i = 0; i < blocks.size(); i++) {
      bh = extend(bh, tokens.data() + i * KV_BLOCK);
      e.bh.push_back(bh);
      if (!block_refs.count(bh)) fresh++;
    }
    (void)fresh;
    // What this chain still needs, recounted after every eviction: dropping an entry can delete block files this
    // chain was going to share (Codex review F07/R07: 262 bytes written against a 200-byte quota).
    auto need = [&] {
      size_t f = 0;
      for (uint64_t b : e.bh) f += !block_refs.count(b);
      return f * bfile() + sfile() + tfile(e.depth);
    };
    while (used + need() > quota && drop_oldest()) {}
    if (used + need() > quota) return false;
    size_t written = 0;
    std::vector<uint64_t> created;  // block files this call wrote, removed again if a later write fails
    auto rollback = [&] {
      for (uint64_t b : created) {
        unlink(path('b', b).c_str());
        block_refs.erase(b);
        used -= bfile();
      }
    };
    if (async) {  // SPILL_ASYNC: the index now, the files on the writer thread
      {
        std::unique_lock<std::mutex> l(jmu);
        if (jpending >= async_max) {
          auto tw = std::chrono::steady_clock::now();
          jcv.wait(l, [&] { return jpending < async_max; });
          async_wait_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - tw).count();
        }
      }
      Job* j = new Job;
      j->h = h;
      for (size_t i = 0; i < blocks.size(); i++) {
        if (block_refs.count(e.bh[i])) continue;
        std::vector<std::pair<const char*, size_t>> regs;
        block_regions(blocks[i], [&](const char* q, size_t n) { regs.push_back({q, n}); });
        j->files.push_back({path('b', e.bh[i]), std::move(regs)});
        j->pins.push_back(blocks[i]);
        block_refs[e.bh[i]] = 0;
        used += bfile();
        written += bfile();
      }
      j->state.reserve(state_bytes());
      state_regions(slot, [&](const char* q, size_t n) { j->state.insert(j->state.end(), q, q + n); });
      j->state_path = path('s', h);
      used += sfile();
      written += sfile();
      if (persist) {
        j->tok_path = path('t', h);
        j->tokens = tokens;
        used += tfile(e.depth);
        written += tfile(e.depth);
      }
      new_pins.insert(new_pins.end(), j->pins.begin(), j->pins.end());
      {
        std::lock_guard<std::mutex> l(jmu);
        jq.push_back(j);
        jpending++;
      }
      jcv.notify_all();
      for (uint64_t b : e.bh) block_refs[b]++;
      e.last = ++clock;
      e.prio = prio;
      e.last_s = tier_ttl::now();
      entries[h] = std::move(e);
      n_spilled++;
      bytes_w += written;
      spill_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      return true;
    }
    for (size_t i = 0; i < blocks.size(); i++) {
      if (block_refs.count(e.bh[i])) continue;
      if (!write_file(path('b', e.bh[i]), [&](auto f) { block_regions(blocks[i], f); })) { rollback(); return false; }
      block_refs[e.bh[i]] = 0;
      created.push_back(e.bh[i]);
      used += bfile();
      written += bfile();
    }
    if (!write_file(path('s', h), [&](auto f) { state_regions(slot, f); })) { rollback(); return false; }
    used += sfile();
    written += sfile();
    if (persist) {  // the token file last, renamed into place: its presence implies the state and blocks are complete
      const std::string t = path('t', h), tmp = t + ".tmp";
      if (!write_file(tmp, [&](auto f) { f((const char*)tokens.data(), tokens.size() * 4); }) || rename(tmp.c_str(), t.c_str())) {
        unlink(tmp.c_str());
        unlink(path('s', h).c_str());
        used -= sfile();
        rollback();
        return false;
      }
      used += tfile(e.depth);
      written += tfile(e.depth);
    }
    for (uint64_t b : e.bh) block_refs[b]++;
    e.last = ++clock;
    e.prio = prio;
    e.last_s = tier_ttl::now();
    entries[h] = std::move(e);
    n_spilled++;
    bytes_w += written;
    spill_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return true;
  }

  // The deepest spilled prefix of `t` with min_depth < depth <= max_depth, or nullptr.
  const Entry* lookup(const std::vector<int>& t, int min_depth, int max_depth, uint64_t* hash_out) {
    uint64_t h = kSeed;
    const Entry* best = nullptr;
    for (int dpt = 1; dpt <= max_depth; dpt++) {
      h = extend(h, t.data() + (size_t)(dpt - 1) * KV_BLOCK);
      if (dpt <= min_depth) continue;
      auto it = entries.find(h);
      if (it != entries.end() && it->second.depth == dpt &&
          std::equal(it->second.tokens.begin(), it->second.tokens.end(), t.begin())) {
        best = &it->second;
        *hash_out = h;
      }
    }
    return best;
  }

  // Read an entry into `blocks` (one per depth; -1 = still in memory, skip) and state slot `slot`.
  bool load(const Entry& e, const std::vector<int>& blocks, int slot) {
    wait_all();  // SPILL_ASYNC: its files (or block files it shares) may still be being written
    auto t0 = std::chrono::steady_clock::now();
    size_t read_bytes = 0;
    const uint64_t eh = e.h;
    for (size_t i = 0; i < blocks.size(); i++) {
      if (blocks[i] < 0) continue;
      if (!read_file(path('b', e.bh[i]), [&](auto f) { block_regions(blocks[i], f); })) {
        drop_users(e.bh[i]);  // a bad block file: every entry through it would restore wrong KV
        return false;
      }
      read_bytes += bfile();
    }
    if (!read_file(path('s', eh), [&](auto f) { state_regions(slot, f); })) {
      if (entries.count(eh)) drop(eh);
      return false;
    }
    read_bytes += sfile();
    entries.at(eh).last = ++clock;
    used_now(entries.at(eh));
    n_restored++;
    bytes_r += read_bytes;
    restore_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return true;
  }
  // Drop every entry whose chain uses block file `b` (after a failed read of it).
  void drop_users(uint64_t b) {
    std::vector<uint64_t> users;
    for (auto& [h, e] : entries)
      if (std::find(e.bh.begin(), e.bh.end(), b) != e.bh.end()) users.push_back(h);
    for (uint64_t h : users) drop(h);
  }
};

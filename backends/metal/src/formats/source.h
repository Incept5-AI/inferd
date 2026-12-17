// Checkpoint sources (refactor P17, loaders lane 28 Nov): where a model's tensors come from, whatever the container.
// TensorSource is the interface the loaders read through (src/weights.h `Checkpoint` wraps one); SafetensorsSource
// is today's safetensors indexer and reader, moved here unchanged (same validation, same reads, same messages), with a
// NameMap applied at index time (identity for MLX checkpoints) and a content id for the conversion cache.
// Host-only: no Metal.
#pragma once
#include <fcntl.h>
#include <unistd.h>
#include <dirent.h>
#include <sys/stat.h>
#include <sys/sysctl.h>
#include <mach/mach.h>
#include <CommonCrypto/CommonDigest.h>
#include <algorithm>
#include <cerrno>
#include <cmath>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>
#include "../core/json.h"
#include "../core/config.h"
#include "names.h"

struct TensorInfo {
  int fd;
  std::string dtype;
  std::vector<int64_t> shape;
  size_t off, nbytes;  // absolute file offset of the data
};

namespace formats {

// The index a loader sees: canonical name -> TensorInfo, the model config, and a read. A source that synthesises
// tensors (ConvertedSource, convert.h) gives them fd < 0 and fills them in read().
struct TensorSource {
  std::string dir;
  bool nocache = false;                 // read past the unified buffer cache (F_NOCACHE): see SafetensorsSource
  std::map<std::string, TensorInfo> t;  // canonical name (after the NameMap) -> where its bytes are
  json::Value cfg;
  virtual ~TensorSource() = default;
  const json::Value& config() const { return cfg; }
  const std::map<std::string, TensorInfo>& tensors() const { return t; }
  virtual void read(const TensorInfo& ti, void* dst) const = 0;  // exactly ti.nbytes into dst
  // A linear this source can write as MLX affine (codes, bf16 scales and biases; `bits` wide, groups of `gs`) without
  // reading it as bf16 first (Basalt's int8 rows: basalt.h). false: ConvertedSource quantises the bf16 read as usual.
  virtual bool affine_direct(const TensorInfo&, int /*bits*/, int /*gs*/, uint8_t*, uint16_t*, uint16_t*) const { return false; }
  virtual std::string id() const = 0;
  virtual std::string kind() const = 0;
  std::string note;  // a start-up line about how this source was opened (e.g. a conversion-cache hit), or empty
};

struct SafetensorsSource : TensorSource {
  NameMap names;
  std::vector<std::string> shard_ids;  // per shard: basename, size and header sha256 (id())

  static std::string slurp(const std::string& path) {
    std::ifstream f(path);
    if (!f) { fprintf(stderr, "cannot read %s\n", path.c_str()); exit(1); }
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
  }

  [[noreturn]] static void bad(const std::string& path, const std::string& what) {
    fprintf(stderr, "invalid safetensors file %s: %s\n", path.c_str(), what.c_str());
    exit(1);
  }
  static size_t dtype_size(const std::string& d) {
    static const std::map<std::string, size_t> sz = {
        {"BOOL", 1}, {"U8", 1}, {"I8", 1}, {"F8_E4M3", 1}, {"F8_E5M2", 1}, {"U16", 2}, {"I16", 2}, {"F16", 2},
        {"BF16", 2}, {"U32", 4}, {"I32", 4}, {"F32", 4}, {"U64", 8}, {"I64", 8}, {"F64", 8}};
    auto it = sz.find(d);
    return it == sz.end() ? 0 : it->second;
  }
  // Whole-range pread (EINTR and short reads retried); false at EOF or on error.
  static bool pread_all(int fd, void* dst, size_t n, size_t off) {
    for (size_t done = 0; done < n;) {
      ssize_t r = pread(fd, (char*)dst + done, std::min<size_t>(n - done, 1 << 28), off + done);
      if (r < 0 && errno == EINTR) continue;
      if (r <= 0) return false;
      done += r;
    }
    return true;
  }

  // The header is untrusted input (Codex review 2026-11-02, S07): its length is checked against the file, and every
  // tensor's dtype, shape and data_offsets against each other and the data section before anything is read.
  void index_file(const std::string& path) {
    int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) bad(path, strerror(errno));
    // INFERD_NOCACHE=1: read the checkpoint past the unified buffer cache (F_NOCACHE), so its pages are not held a
    // second time beside the Metal buffers they were copied into (2026-11-03, after TensorFold #1885).
    // Default (refactor P1, decided 20 Nov): on for every checkpoint (GLM-5.3 4-bit, 390 GiB on a 512 GB Studio: with the
    // pages cached the load was killed for low swap at 154 GiB compressed). INFERD_NOCACHE=0 caches (faster re-loads).
    if (nocache) { fcntl(fd, F_NOCACHE, 1); fcntl(fd, F_RDAHEAD, 0); }  // aligned reads: read_direct
    struct stat st;
    if (fstat(fd, &st) != 0) bad(path, strerror(errno));
    const uint64_t fsize = (uint64_t)st.st_size;
    uint64_t hlen = 0;
    if (fsize < 8 || !pread_all(fd, &hlen, 8, 0)) bad(path, "shorter than its 8-byte header length");
    if (hlen < 2 || hlen > (100ull << 20) || hlen > fsize - 8)
      bad(path, "header length " + std::to_string(hlen) + " does not fit the file (" + std::to_string(fsize) + " bytes)");
    std::string h(hlen, '\0');
    if (!pread_all(fd, h.data(), hlen, 8)) bad(path, "short read of the header");
    {
      unsigned char hd[CC_SHA256_DIGEST_LENGTH];
      CC_SHA256(h.data(), (CC_LONG)h.size(), hd);
      std::string sid = path.substr(path.rfind('/') + 1) + ":" + std::to_string(fsize) + ":";
      for (unsigned char c : hd) { char x[3]; snprintf(x, sizeof x, "%02x", c); sid += x; }
      shard_ids.push_back(sid);
    }
    json::Value hv;
    try {
      hv = json::parse(h);
    } catch (std::exception& e) {
      bad(path, std::string("header: ") + e.what());
    }
    if (hv.type != json::Value::Obj) bad(path, "header is not a JSON object");
    const uint64_t data = fsize - 8 - hlen;
    for (auto& [k, v] : hv.o) {
      if (k == "__metadata__" || names.dropped(k)) continue;
      try {
        if (v.type != json::Value::Obj || v["dtype"].type != json::Value::Str || v["shape"].type != json::Value::Arr ||
            v["data_offsets"].type != json::Value::Arr || v["data_offsets"].a.size() != 2)
          throw std::runtime_error("needs dtype, shape and two data_offsets");
        TensorInfo ti{fd, v["dtype"].s, {}, 0, 0};
        uint64_t elems = 1;
        for (auto& s : v["shape"].a) {
          int64_t d = s.i64();
          if (d < 0 || (d && elems > UINT64_MAX / (uint64_t)d)) throw std::runtime_error("bad shape");
          ti.shape.push_back(d);
          elems *= (uint64_t)d;
        }
        uint64_t b = v["data_offsets"][0].u64(), e = v["data_offsets"][1].u64();
        if (b > e || e > data) throw std::runtime_error("data_offsets [" + std::to_string(b) + ", " + std::to_string(e) +
                                                        ") outside the " + std::to_string(data) + "-byte data section");
        size_t es = dtype_size(ti.dtype);
        if (!es) throw std::runtime_error("unsupported dtype " + ti.dtype);
        if (elems > UINT64_MAX / es || elems * es != e - b)
          throw std::runtime_error(ti.dtype + " shape holds " + std::to_string(elems) + " elements but the range is " +
                                   std::to_string(e - b) + " bytes");
        ti.off = 8 + hlen + b;
        ti.nbytes = e - b;
        const std::string ck = names.identity() ? k : names.canonical(k);
        if (!names.identity() && t.count(ck)) throw std::runtime_error("maps to " + ck + ", which another tensor already has");
        t[ck] = ti;
      } catch (std::exception& ex) {
        bad(path, "tensor " + k + ": " + ex.what());
      }
    }
  }

  // One safetensors file with no config.json (LOOP's adapter sidecar, models/qwen4/loop.h): the same header checks and
  // reads; cfg stays empty, the read is cached (a small file).
  struct OneFile {};
  SafetensorsSource(OneFile, const std::string& path) : names(NameMap::mlx()) {
    dir = path.substr(0, path.rfind('/'));
    index_file(path);
  }
  explicit SafetensorsSource(const std::string& d, const NameMap& m = NameMap::mlx()) : names(m) {
    dir = d;
    try {
      cfg = json::parse(slurp(dir + "/config.json"));
    } catch (std::exception& e) {
      fprintf(stderr, "invalid %s/config.json: %s\n", dir.c_str(), e.what());
      exit(1);
    }
    std::vector<std::string> files;
    DIR* dp = opendir(dir.c_str());
    if (!dp) { fprintf(stderr, "cannot open %s\n", dir.c_str()); exit(1); }
    while (dirent* de = readdir(dp)) {
      std::string n = de->d_name;
      if (n.size() < 12 || n.substr(n.size() - 12) != ".safetensors") continue;
      files.push_back(dir + "/" + n);
    }
    closedir(dp);
    uint64_t total = 0, ram = 0;
    size_t rl = sizeof ram;
    sysctlbyname("hw.memsize", &ram, &rl, nullptr, 0);
    for (auto& f : files) { struct stat st; if (stat(f.c_str(), &st) == 0) total += (uint64_t)st.st_size; }
    const uint64_t avail = free_bytes();
    nocache = knob::on(KN::INFERD_NOCACHE);
    if (!nocache && cache_risky(total, ram, avail))
      fprintf(stderr, "warning: INFERD_NOCACHE=0 caches a %.1f GiB checkpoint (> 25%% of RAM, %.0f GiB, or > 50%% of free "
              "memory, %.1f GiB): the load holds it twice and may stall the machine\n", total / 1073741824.0,
              ram / 1073741824.0, avail / 1073741824.0);
    for (auto& f : files) index_file(f);
  }
  // Loads are uncached by default for every size (refactor D8, decided 20 Nov: 1x memory everywhere, predictable, and
  // the free-memory guards stay meaningful; a 27B re-load from SSD costs a few seconds). Caching is the opt-in
  // INFERD_NOCACHE=0, which warns when the checkpoint is more than 25% of RAM or more than 50% of free memory (the
  // wedge case: GLM-5.3 met 315 GiB of stale file cache from earlier loads).
  static bool cache_risky(uint64_t total, uint64_t ram, uint64_t avail) {
    return (ram && total > ram / 4) || (avail && total > avail / 2);
  }
  // Free memory now: free + purgeable pages (not inactive or speculative: those are mostly file cache), 0 if unknown.
  static uint64_t free_bytes() {
    vm_statistics64_data_t vs;
    mach_msg_type_number_t n = HOST_VM_INFO64_COUNT;
    if (host_statistics64(mach_host_self(), HOST_VM_INFO64, (host_info64_t)&vs, &n) != KERN_SUCCESS) return 0;
    vm_size_t page = 0;
    if (host_page_size(mach_host_self(), &page) != KERN_SUCCESS || !page) return 0;
    return ((uint64_t)vs.free_count + vs.purgeable_count) * page;
  }
  // Uncached reads (2026-11-20, second post-mortem in the GLM log): F_NOCACHE bypasses the unified buffer cache only
  // for page-aligned offset, length and buffer; safetensors tensors start anywhere, so plain preads of them were cached
  // (as read-ahead) and a 390 GiB load cost twice its size. Every read goes through a page-aligned 64 MiB bounce
  // buffer at aligned file offsets, then memcpy into the destination.
  // Refactor P1: the bounce buffer is per thread (was function-static: one loading thread only), and a short read is
  // retried from the last page boundary it reached (the old retry continued at an unaligned offset, which is cached).
  static char* bounce_buffer() {
    constexpr size_t A = 16384, CH = (size_t)64 << 20;
    struct BB { char* p = nullptr; ~BB() { free(p); } };
    thread_local BB bb;
    if (!bb.p && posix_memalign((void**)&bb.p, A, CH + A) != 0) { perror("posix_memalign"); exit(1); }
    return bb.p;
  }
  static void read_direct(int fd, char* dst, size_t n, size_t off) {
    constexpr size_t A = 16384, CH = (size_t)64 << 20;
    char* bb = bounce_buffer();
    for (size_t done = 0; done < n;) {
      const size_t o = off + done, a0 = o / A * A, lead = o - a0, want = std::min(n - done, CH - lead);
      const size_t len = (lead + want + A - 1) / A * A;
      size_t got = 0;
      int stalls = 0;
      while (got < lead + want) {
        ssize_t r = pread(fd, bb + got, len - got, a0 + got);
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) { perror("pread (checkpoint truncated or unreadable?)"); exit(1); }
        const size_t reached = got + (size_t)r;
        if (reached >= lead + want) break;
        // Short read: keep the whole pages and re-read from the last page boundary, so offset, length and buffer stay
        // aligned. A read that ends inside the page it started in (no progress after rounding) twice is a truncation.
        const size_t keep = reached / A * A;
        if (keep == got && ++stalls > 1) {
          fprintf(stderr, "pread: short reads at offset %zu (checkpoint truncated or unreadable?)\n", a0 + got);
          exit(1);
        }
        if (keep > got) stalls = 0;
        got = keep;
      }
      memcpy(dst + done, bb + lead, want);
      done += want;
    }
  }

  // The bytes of one indexed tensor into dst (the caller checked its capacity).
  void read(const TensorInfo& ti, void* dst) const override {
    if (nocache) { read_direct(ti.fd, (char*)dst, ti.nbytes, ti.off); return; }
    if (!pread_all(ti.fd, dst, ti.nbytes, ti.off)) { perror("pread (checkpoint truncated or unreadable?)"); exit(1); }
  }
  std::string kind() const override { return "safetensors"; }
  // Content id (conversion-cache key): sha256 over every shard's name, size and header, in name order. Shard order
  // and the name map do not change bytes, so the id names the files, not how they are read.
  std::string id() const override {
    std::vector<std::string> v = shard_ids;
    std::sort(v.begin(), v.end());
    std::string all;
    for (auto& s : v) all += s + "\n";
    unsigned char hd[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256(all.data(), (CC_LONG)all.size(), hd);
    std::string out;
    for (unsigned char c : hd) { char x[3]; snprintf(x, sizeof x, "%02x", c); out += x; }
    return out;
  }
};

}  // namespace formats

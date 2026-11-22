// Safetensors loader. Indexes every tensor across a checkpoint's shards and reads tensors
// (or row-concatenations of several) straight into Metal buffers with pread.
#pragma once
#include <fcntl.h>
#include <unistd.h>
#include <dirent.h>
#include <sys/stat.h>
#include <sys/sysctl.h>
#include <mach/mach.h>
#include <cerrno>
#include <cmath>
#include <fstream>
#include <sstream>
#include <vector>
#include "backend/metal/gpu.h"
#include "core/json.h"
#include "core/config.h"

struct TensorInfo {
  int fd;
  std::string dtype;
  std::vector<int64_t> shape;
  size_t off, nbytes;  // absolute file offset of the data
};

struct Checkpoint {
  std::string dir;
  bool nocache = false;  // read past the unified buffer cache (F_NOCACHE): see index_file
  std::map<std::string, TensorInfo> t;
  json::Value config;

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
    json::Value hv;
    try {
      hv = json::parse(h);
    } catch (std::exception& e) {
      bad(path, std::string("header: ") + e.what());
    }
    if (hv.type != json::Value::Obj) bad(path, "header is not a JSON object");
    const uint64_t data = fsize - 8 - hlen;
    for (auto& [k, v] : hv.o) {
      if (k == "__metadata__") continue;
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
        t[k] = ti;
      } catch (std::exception& ex) {
        bad(path, "tensor " + k + ": " + ex.what());
      }
    }
  }

  explicit Checkpoint(const std::string& d) : dir(d) {
    try {
      config = json::parse(slurp(dir + "/config.json"));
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

  const TensorInfo& info(const std::string& name) const {
    auto it = t.find(name);
    if (it == t.end()) { fprintf(stderr, "missing tensor %s\n", name.c_str()); exit(1); }
    return it->second;
  }
  bool has(const std::string& name) const { return t.count(name) > 0; }

  // Every copy names its destination's capacity (Codex review 2026-11-03, R01: a self-consistent I64 [32] tensor read
  // into NGram::mult's 24 bytes was a 256-byte heap overflow). A tensor larger than the destination is a malformed
  // checkpoint: refused before anything is copied.
  void read_into(const TensorInfo& ti, void* dst, size_t cap) const {
    if (ti.nbytes > cap) {
      fprintf(stderr, "invalid checkpoint %s: a %s tensor of %zu bytes does not fit its %zu-byte destination\n", dir.c_str(),
              ti.dtype.c_str(), ti.nbytes, cap);
      exit(1);
    }
    if (nocache) { read_direct(ti.fd, (char*)dst, ti.nbytes, ti.off); return; }
    if (!pread_all(ti.fd, dst, ti.nbytes, ti.off)) { perror("pread (checkpoint truncated or unreadable?)"); exit(1); }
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
  [[noreturn]] void reject(const std::string& name, const std::string& what) const {
    fprintf(stderr, "invalid checkpoint %s: tensor %s: %s\n", dir.c_str(), name.c_str(), what.c_str());
    exit(1);
  }
  // Dimension `axis` of a tensor that must have rank `rank`, in [lo, hi] (int-sized: loaders do int arithmetic on it).
  int dim(const std::string& name, int rank, int axis, int64_t lo = 1, int64_t hi = 1 << 30) const {
    auto& ti = info(name);
    if ((int)ti.shape.size() != rank) reject(name, "expected rank " + std::to_string(rank) + ", got " + std::to_string(ti.shape.size()));
    const int64_t v = ti.shape[axis];
    if (v < lo || v > hi) reject(name, "dimension " + std::to_string(axis) + " is " + std::to_string(v));
    return (int)v;
  }
  void need_dtype(const std::string& name, const char* dt) const {
    if (info(name).dtype != dt) reject(name, std::string("expected ") + dt + ", got " + info(name).dtype);
  }

  BufRef load(Gpu& g, const std::string& name) const {
    auto& ti = info(name);
    id<MTLBuffer> b = g.alloc(ti.nbytes);
    read_into(ti, b.contents, b.length);
    return BufRef(b);
  }
  // A 2-byte (bf16) vector of exactly `n` elements (norm weights and the like: kernels read n values, R01).
  BufRef load(Gpu& g, const std::string& name, int64_t n) const {
    auto& ti = info(name);
    if (ti.nbytes != (size_t)n * 2 || dtype_size(ti.dtype) != 2)
      reject(name, "expected " + std::to_string(n) + " 16-bit values, got " + ti.dtype + " of " + std::to_string(ti.nbytes) + " bytes");
    return load(g, name);
  }
  // A float tensor as bf16 (F32 sources are rounded; e.g. Qwen3.5-9B stores A_log in F32).
  BufRef load_bf16(Gpu& g, const std::string& name) const {
    auto& ti = info(name);
    if (ti.dtype != "F32") return load(g, name);
    std::vector<float> f(ti.nbytes / 4);
    read_into(ti, f.data(), f.size() * 4);
    id<MTLBuffer> b = g.alloc(f.size() * 2);
    uint16_t* d = (uint16_t*)b.contents;
    for (size_t i = 0; i < f.size(); i++) {
      uint32_t u; memcpy(&u, &f[i], 4);
      u += 0x7fff + ((u >> 16) & 1);
      d[i] = (uint16_t)(u >> 16);
    }
    return BufRef(b);
  }
};

// An affine-quantized (4- or 8-bit, group 64) linear layer [N, K]: one buffer holding [Wq | scales | biases].
struct QLinear {
  BufRef wq, s, b;
  int ldk = 0;     // a K-slice view (kslice_of): the full matrix's row length (MLX qmm only); 0 = K
  bool stile = false;    // WXA16T_STILE / WXA16T_64: scales and biases tile-major in the codes' tile order
  bool t64 = false;      // WXA16T_64: tile-major in 64-row tiles (a 32-row tail tile when N % 64 == 32)
  bool tiled = false;    // WXA16_TILED (prototype): 4-bit codes moved tile-major (kernels/linear/wxa16.metal); only wxa16t reads them
  bool flipped = false;  // W4A8/W8A8: values flipped in place to signed (4-bit q ^ 8, 8-bit q ^ 0x80); readers flip back
  BufRef r8, r8s;  // PF8 (large prefill steps): Hadamard-rotated int8 copy [N][K] and its per-row scales (kernels/linear/pf8.metal)
  int N = 0, K = 0, bits = 4;
  // FN_NATIVE_DEC: the parts of a widened (8-bit) fused linear at their native widths, for decode GEMVs (qmvs):
  // nat = each part's packed rows, segs = one int4 per part {row_end, bits, byte offset, group size}; nsegs 0 = none.
  BufRef nat, segs;
  int nsegs = 0;
  // FN_STILE (IDEAS #65): s / b copied tile-major, [N/8][K/64][8], for the decode GEMVs; st.buf nil = none.
  BufRef st, bt;
  // FN_STILE 2: st / bt hold each native part's scales at its own group size (segs[i].w: 64 or 128), segment-local
  // tiles [n_i/8][K/gs_i][8] one after another (qmvstn / qmvsthn); a group-128 part reads half the scale bytes.
  bool stn = false;
};

// Tile-major copies of a 4-/8-bit linear's scales and biases (FN_STILE): row n, group j at ((n / 8) * kg + j) * 8 + n % 8.
// Rows past N in the last tile stay zero (the GEMVs never read them).
inline void add_stile(Gpu& g, QLinear& q, bool native_groups = false) {
  if ((q.bits != 4 && q.bits != 8) || q.K % 64 || q.N < 8 || q.ldk) return;
  if (native_groups && q.nsegs && q.segs.buf != nil) {
    // Native-group copy (FN_STILE 2): only when some part is group 128 and every part is whole 8-row tiles.
    const int32_t* sg = q.segs.ptr<int32_t>();
    bool any128 = false, ok = true;
    for (int i = 0, st0 = 0; i < q.nsegs; st0 = sg[4 * i], i++) {
      const int n = sg[4 * i] - st0, gs = sg[4 * i + 3];
      if (n % 8 || (gs != 64 && gs != 128) || q.K % gs) ok = false;
      if (gs == 128) any128 = true;
    }
    if (ok && any128) {
      const int KG = q.K / 64;
      size_t tot = 0;
      for (int i = 0, st0 = 0; i < q.nsegs; st0 = sg[4 * i], i++) tot += (size_t)(sg[4 * i] - st0) * (q.K / sg[4 * i + 3]);
      id<MTLBuffer> buf = g.alloc(tot * 4);
      q.st = BufRef(buf, 0);
      q.bt = BufRef(buf, tot * 2);
      const uint16_t *S = q.s.ptr<uint16_t>(), *B = q.b.ptr<uint16_t>();
      uint16_t *ST = q.st.ptr<uint16_t>(), *BT = q.bt.ptr<uint16_t>();
      size_t off = 0;
      for (int i = 0, st0 = 0; i < q.nsegs; st0 = sg[4 * i], i++) {
        const int end = sg[4 * i], gs = sg[4 * i + 3], kg = q.K / gs, r64 = gs / 64;
        for (int n = st0; n < end; n++)
          for (int j = 0; j < kg; j++) {
            const int ln = n - st0;
            const size_t o = off + ((size_t)(ln / 8) * kg + j) * 8 + ln % 8;
            // the widened copy repeats a group-128 scale over its two 64-groups (load_qlinear_any): check, then keep one
            for (int t = 1; t < r64; t++)
              if (S[(size_t)n * KG + j * r64 + t] != S[(size_t)n * KG + j * r64] || B[(size_t)n * KG + j * r64 + t] != B[(size_t)n * KG + j * r64]) {
                fprintf(stderr, "FN_STILE 2: group-%d scales differ within a group\n", gs);
                exit(1);
              }
            ST[o] = S[(size_t)n * KG + j * r64];
            BT[o] = B[(size_t)n * KG + j * r64];
          }
        off += (size_t)(end - st0) * kg;
      }
      q.stn = true;
      return;
    }
  }
  const int N = q.N, kg = q.K / 64, NT = (N + 7) / 8;
  id<MTLBuffer> buf = g.alloc((size_t)NT * 8 * kg * 4);
  memset(buf.contents, 0, buf.length);
  q.st = BufRef(buf, 0);
  q.bt = BufRef(buf, (size_t)NT * 8 * kg * 2);
  const uint16_t *S = q.s.ptr<uint16_t>(), *B = q.b.ptr<uint16_t>();
  uint16_t *ST = q.st.ptr<uint16_t>(), *BT = q.bt.ptr<uint16_t>();
  for (int n = 0; n < N; n++)
    for (int j = 0; j < kg; j++) {
      const size_t o = ((size_t)(n / 8) * kg + j) * 8 + n % 8;
      ST[o] = S[(size_t)n * kg + j];
      BT[o] = B[(size_t)n * kg + j];
    }
}

// Output rows [lo, lo + n) of a linear, sharing its buffers (a view: nothing is copied or flipped again).
inline QLinear rows_of(const QLinear& q, int lo, int n) {
  if (q.tiled && (lo % (q.t64 ? 64 : 32) || (n % (q.t64 ? 64 : 32) && lo + n != q.N))) {
    fprintf(stderr, "rows_of: rows [%d, %d) of a %d-row tile-major linear are not tile-aligned\n", lo, lo + n, q.t64 ? 64 : 32);
    exit(1);
  }
  QLinear r = q;
  r.nsegs = 0;  // a row view has no native-width copy
  r.N = n;
  if (q.r8.buf != nil) { r.r8 = q.r8.at((size_t)lo * q.K); r.r8s = q.r8s.at((size_t)lo * 4); }
  if (q.bits == 16) { r.wq = q.wq.at((size_t)lo * q.K * 2); r.s = r.b = r.wq; return r; }
  r.wq = q.wq.at((size_t)lo * q.K * q.bits / 8);
  r.s = q.s.at((size_t)lo * (q.K / 64) * 2);
  r.b = q.b.at((size_t)lo * (q.K / 64) * 2);
  // a tile-major view starts on a whole tile ((lo / 8) * kg * 8 = lo * kg entries); otherwise none
  r.stn = false;
  if (q.st.buf != nil && !q.stn && lo % 8 == 0) { r.st = q.st.at((size_t)lo * (q.K / 64) * 2); r.bt = q.bt.at((size_t)lo * (q.K / 64) * 2); }
  else r.st = r.bt = BufRef();
  return r;
}

// Input columns [k0, k0 + kn) of a 4-bit/8-bit linear (k0, kn multiples of 64): a view only MLX's qmm reads (its rows
// keep the full matrix's length, `ldk`). The GPU's share of an FFN split with the Neural Engine (src/ane.h).
inline QLinear kslice_of(const QLinear& q, int k0, int kn) {
  QLinear r = q;
  r.nsegs = 0;
  r.ldk = q.ldk ? q.ldk : q.K;
  r.st = r.bt = BufRef();
  r.stn = false;
  r.K = kn;
  if (q.tiled) {  // 32-row tiles (WXA16_TILED): group g of a tile at g * 1 KB, its scales at g * 32 when tile-major; qmmt only
    if (q.t64 || q.ldk || k0 % 64) { fprintf(stderr, "kslice_of: K-slices of 64-row tiles or of a slice are not supported\n"); exit(1); }
    r.wq = q.wq.at((size_t)k0 / 64 * 1024);
    r.s = q.s.at((size_t)k0 / 64 * (q.stile ? 32 : 1) * 2);
    r.b = q.b.at((size_t)k0 / 64 * (q.stile ? 32 : 1) * 2);
    return r;
  }
  r.wq = q.wq.at((size_t)k0 * q.bits / 8);
  r.s = q.s.at((size_t)k0 / 64 * 2);
  r.b = q.b.at((size_t)k0 / 64 * 2);
  return r;
}

// Load several quantized linears that share K as one fused [sum N, K] layer (rows concatenated).
inline QLinear load_qlinear(Gpu& g, const Checkpoint& ck, const std::vector<std::string>& prefixes) {
  QLinear q;
  if (ck.info(prefixes[0] + ".weight").dtype == "BF16") {
    // Unquantized checkpoint: bits = 16, wq holds the bf16 rows [N, K] (s, b unused).
    q.bits = 16;
    size_t bytes = 0;
    for (auto& p : prefixes) {
      auto& w = ck.info(p + ".weight");
      const int n = ck.dim(p + ".weight", 2, 0), k = ck.dim(p + ".weight", 2, 1);
      if (w.dtype != "BF16" || (q.K && q.K != k)) { fprintf(stderr, "fused bf16 mismatch at %s\n", p.c_str()); exit(1); }
      if (q.N > (1 << 30) - n) ck.reject(p + ".weight", "fused rows overflow");
      q.K = k;
      q.N += n;
      bytes += w.nbytes;
    }
    q.wq = BufRef(g.alloc(bytes));
    size_t o = 0;
    for (auto& p : prefixes) {
      auto& w = ck.info(p + ".weight");
      ck.read_into(w, q.wq.ptr<char>() + o, bytes - o);
      o += w.nbytes;
    }
    q.s = q.b = q.wq;
    return q;
  }
  size_t wq_bytes = 0, s_bytes = 0;
  for (auto& p : prefixes) {
    auto& w = ck.info(p + ".weight");
    if (w.dtype != "U32") { fprintf(stderr, "%s: expected quantized U32 weights, got %s\n", p.c_str(), w.dtype.c_str()); exit(1); }
    auto &sc = ck.info(p + ".scales"), &bi = ck.info(p + ".biases");
    if (w.shape.size() != 2 || sc.shape.size() != 2 || sc.shape[1] < 1 || sc.shape[0] != w.shape[0] ||
        bi.shape != sc.shape || bi.nbytes != sc.nbytes) {
      fprintf(stderr, "%s: weight/scales/biases shapes do not match a group-64 quantized [N, K]\n", p.c_str());
      exit(1);
    }
    // The kernels read scales and biases as bf16 (R01: only byte lengths and shapes were checked).
    ck.need_dtype(p + ".scales", "BF16");
    ck.need_dtype(p + ".biases", "BF16");
    const int n = ck.dim(p + ".weight", 2, 0), wk = ck.dim(p + ".weight", 2, 1), G = ck.dim(p + ".scales", 2, 1, 1, (1 << 30) / 64);
    // group 64: K from the scales, bits from how many K values each uint32 row packs
    int K = G * 64, bits = (int)((int64_t)wk * 32 / K);
    if ((bits != 4 && bits != 8) || (int64_t)wk * 32 != (int64_t)K * bits) {
      fprintf(stderr, "%s: unsupported %d-bit weights\n", p.c_str(), bits);
      exit(1);
    }
    if (q.K && (q.K != K || q.bits != bits)) { fprintf(stderr, "fused K/bits mismatch at %s\n", p.c_str()); exit(1); }
    if (q.N > (1 << 30) - n) ck.reject(p + ".weight", "fused rows overflow");
    q.K = K;
    q.bits = bits;
    q.N += n;
    wq_bytes += w.nbytes;
    s_bytes += ck.info(p + ".scales").nbytes;
  }
  id<MTLBuffer> buf = g.alloc(wq_bytes + 2 * s_bytes);
  q.wq = BufRef(buf, 0);
  q.s = BufRef(buf, wq_bytes);
  q.b = BufRef(buf, wq_bytes + s_bytes);
  size_t ow = 0, os = 0;
  for (auto& p : prefixes) {
    auto& w = ck.info(p + ".weight");
    auto& s = ck.info(p + ".scales");
    auto& b = ck.info(p + ".biases");
    ck.read_into(w, q.wq.ptr<char>() + ow, wq_bytes - ow);
    ck.read_into(s, q.s.ptr<char>() + os, s_bytes - os);
    ck.read_into(b, q.b.ptr<char>() + os, s_bytes - os);
    ow += w.nbytes;
    os += s.nbytes;
  }
  return q;
}

static inline float bf16_to_f(uint16_t h) { uint32_t u = (uint32_t)h << 16; float f; memcpy(&f, &u, 4); return f; }
static inline uint16_t f_to_bf16(float f) {
  uint32_t u; memcpy(&u, &f, 4);
  u += 0x7fff + ((u >> 16) & 1);  // round to nearest even
  return (uint16_t)(u >> 16);
}

// Load bf16 linears [N_i, K] and quantize them (rows concatenated) to MLX affine 8-bit (or 4-bit), group 64:
// w = s*q + b with q in [0,2^bits-1]; element j of each uint32 in bits (bits*j).
inline QLinear load_qlinear_bf16_q8(Gpu& g, const Checkpoint& ck, const std::vector<std::string>& names, int bits = 8) {
  QLinear q;
  q.bits = bits;
  if (bits != 4 && bits != 8) { fprintf(stderr, "%s: %d-bit quantization is not supported\n", names[0].c_str(), bits); exit(1); }
  for (auto& n : names) {
    auto& t = ck.info(n);
    if (t.dtype != "BF16" || t.shape.size() != 2 || t.shape[1] % 64) {
      fprintf(stderr, "%s: expected a 2-D BF16 tensor with K a multiple of 64\n", n.c_str());
      exit(1);
    }
    const int rows = ck.dim(n, 2, 0), k = ck.dim(n, 2, 1);
    if (q.K && q.K != k) { fprintf(stderr, "fused K mismatch at %s\n", n.c_str()); exit(1); }
    if (q.N > (1 << 30) - rows) ck.reject(n, "fused rows overflow");
    q.K = k;
    q.N += rows;
  }
  const float levels = (float)((1 << bits) - 1);
  size_t wq_bytes = (size_t)q.N * q.K * bits / 8, s_bytes = (size_t)q.N * (q.K / 64) * 2;
  id<MTLBuffer> buf = g.alloc(wq_bytes + 2 * s_bytes);
  q.wq = BufRef(buf, 0);
  q.s = BufRef(buf, wq_bytes);
  q.b = BufRef(buf, wq_bytes + s_bytes);
  uint8_t* W = q.wq.ptr<uint8_t>();
  uint16_t *S = q.s.ptr<uint16_t>(), *Bz = q.b.ptr<uint16_t>();
  size_t row = 0;
  for (auto& n : names) {
    auto& t = ck.info(n);
    std::vector<uint16_t> src((size_t)t.shape[0] * q.K);
    ck.read_into(t, src.data(), src.size() * 2);
    int rows = (int)t.shape[0], K = q.K;
    const uint16_t* srcp = src.data();
    dispatch_apply(rows, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t r) {
      const uint16_t* w = srcp + r * K;
      size_t R = row + r;
      for (int g0 = 0; g0 < K; g0 += 64) {
        float lo = INFINITY, hi = -INFINITY;
        for (int i = 0; i < 64; i++) { float v = bf16_to_f(w[g0 + i]); lo = std::min(lo, v); hi = std::max(hi, v); }
        float sc = (hi - lo) / levels;
        if (sc == 0) sc = 1e-8f;
        uint16_t sb = f_to_bf16(sc), bb = f_to_bf16(lo);
        float scr = bf16_to_f(sb), lor = bf16_to_f(bb);
        S[R * (K / 64) + g0 / 64] = sb;
        Bz[R * (K / 64) + g0 / 64] = bb;
        for (int i = 0; i < 64; i++) {
          float v = (bf16_to_f(w[g0 + i]) - lor) / scr;
          uint8_t u = (uint8_t)std::min(levels, std::max(0.f, std::round(v)));
          if (bits == 8) W[R * K + g0 + i] = u;
          else if (i % 2 == 0) W[(R * K + g0 + i) / 2] = u;  // low nibble first
          else W[(R * K + g0 + i) / 2] |= u << 4;
        }
      }
    });
    row += rows;
  }
  return q;
}

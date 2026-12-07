// Virtual checkpoints: see vckpt.h. Build with -O3 -ffp-contract=off (no -ffast-math).
#include "vckpt.h"

#include <dirent.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <list>
#include <map>
#include <thread>

#include "gguf.h"
#include "numerics.h"

namespace fmt {

[[noreturn]] static void die(const std::string& m) {
  fprintf(stderr, "fatal: %s\n", m.c_str());
  abort();
}
static int envi(const char* k, int d) {
  const char* v = getenv(k);
  return v && *v ? atoi(v) : d;
}
static bool ends_with(const std::string& s, const std::string& e) {
  return s.size() >= e.size() && s.compare(s.size() - e.size(), e.size(), e) == 0;
}
static size_t dtype_size(const std::string& d) {
  if (d == "F32" || d == "I32" || d == "U32") return 4;
  if (d == "BF16" || d == "F16" || d == "I16" || d == "U16") return 2;
  if (d == "F64" || d == "I64" || d == "U64") return 8;
  return 1;  // F8_E4M3, F8_E5M2, U8, I8, BOOL
}

// ------------------------------------------------------------------------------------- safetensors shards (mmap)
struct STInfo {
  std::string dtype;
  std::vector<int64_t> shape;
  const uint8_t* data = nullptr;
  size_t bytes = 0;
  int shard = -1;
  int64_t numel() const { int64_t n = 1; for (auto s : shape) n *= s; return n; }
};

struct Shard {
  std::string path;
  int fd = -1;
  const uint8_t* base = nullptr;
  size_t size = 0;
};

// The header scanner of src/safetensors.h, with the lengths checked against the file.
static void parse_header(const std::string& path, const std::string& h, const uint8_t* data, size_t data_bytes, int shard,
                         std::map<std::string, STInfo>& out) {
  size_t i = 0;
  auto bad = [&](const char* w) { die("safetensors " + path + ": " + w + " at " + std::to_string(i)); };
  auto ws = [&] { while (i < h.size() && isspace((unsigned char)h[i])) i++; };
  auto str = [&]() {
    ws();
    if (i >= h.size() || h[i] != '"') bad("expected string");
    i++;
    std::string s;
    while (i < h.size() && h[i] != '"') { if (h[i] == '\\') i++; s += h[i++]; }
    i++;
    return s;
  };
  auto num = [&]() {
    ws();
    size_t j = i;
    while (i < h.size() && (isdigit((unsigned char)h[i]) || h[i] == '-')) i++;
    return (int64_t)strtoll(h.c_str() + j, nullptr, 10);
  };
  auto skip_value = [&]() {
    ws();
    int depth = 0;
    bool instr = false;
    do {
      if (i >= h.size()) bad("unterminated value");
      char c = h[i];
      if (instr) { if (c == '\\') i++; else if (c == '"') instr = false; }
      else if (c == '"') instr = true;
      else if (c == '{' || c == '[') depth++;
      else if (c == '}' || c == ']') depth--;
      i++;
    } while (depth > 0 || instr);
  };
  ws();
  i++;  // {
  while (true) {
    ws();
    if (i >= h.size()) bad("unterminated header");
    if (h[i] == '}') break;
    std::string name = str();
    ws();
    i++;  // :
    if (name == "__metadata__") { skip_value(); }
    else {
      STInfo s;
      int64_t o0 = 0, o1 = 0;
      ws();
      i++;  // {
      while (true) {
        ws();
        if (h[i] == '}') { i++; break; }
        std::string key = str();
        ws();
        i++;  // :
        if (key == "dtype") s.dtype = str();
        else if (key == "shape") {
          ws(); i++; ws();
          while (h[i] != ']') { s.shape.push_back(num()); ws(); if (h[i] == ',') i++; ws(); }
          i++;
        } else if (key == "data_offsets") {
          ws(); i++; o0 = num(); ws(); i++; o1 = num(); ws(); i++;
        } else skip_value();
        ws();
        if (h[i] == ',') i++;
      }
      if (o0 < 0 || o1 < o0 || (size_t)o1 > data_bytes) die("safetensors " + path + ": " + name + " outside the file");
      if ((size_t)(o1 - o0) != (size_t)s.numel() * dtype_size(s.dtype))
        die("safetensors " + path + ": " + name + " size does not match its dtype and shape");
      s.data = data + o0;
      s.bytes = (size_t)(o1 - o0);
      s.shard = shard;
      if (out.count(name)) die("safetensors: " + name + " appears in two shards");
      out[name] = s;
    }
    ws();
    if (h[i] == ',') i++;
  }
}

static void open_shard(const std::string& path, int idx, std::vector<Shard>& shards, std::map<std::string, STInfo>& out) {
  Shard sh;
  sh.path = path;
  sh.fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
  if (sh.fd < 0) die("open " + path + ": " + strerror(errno));
  struct stat st;
  fstat(sh.fd, &st);
  sh.size = (size_t)st.st_size;
  void* m = mmap(nullptr, sh.size, PROT_READ, MAP_PRIVATE, sh.fd, 0);
  if (m == MAP_FAILED) die("mmap " + path);
  sh.base = (const uint8_t*)m;
  if (sh.size < 8) die(path + ": too short");
  uint64_t hl;
  memcpy(&hl, sh.base, 8);
  if (hl > sh.size - 8 || hl > (100ull << 20)) die(path + ": header length does not fit the file");
  parse_header(path, std::string((const char*)sh.base + 8, hl), sh.base + 8 + hl, sh.size - 8 - hl, idx, out);
  shards.push_back(sh);
}

static void release_range(int fd, const uint8_t* base, const uint8_t* p, size_t n) {
  uintptr_t a = (uintptr_t)p & ~(uintptr_t)4095;
  size_t l = ((uintptr_t)p + n) - a;
  madvise((void*)a, l, MADV_DONTNEED);
#ifdef __linux__
  if (fd >= 0) posix_fadvise(fd, (off_t)(a - (uintptr_t)base), (off_t)l, POSIX_FADV_DONTNEED);
#else
  (void)fd; (void)base;
#endif
}

// ------------------------------------------------------------------------------------------------ the units
// A conversion unit is one FP8 linear (weight + scale) or one computed tensor (bf16 fill). Raw tensors point into
// the mmapped source and need no unit.
struct Lin {
  int64_t N = 0, K = 0;
  std::function<void(int64_t r, float* out)> row;  // fp32 values of output row r (thread-safe)
  std::function<void()> release;                   // drop the source's pages once converted
  std::string what;                                // e.g. "fp8-block", "bf16", "gguf Q8_0"
  bool fp4 = false;                                // NVFP4 (CONV_MLP=nvfp4) instead of per-channel FP8
  bool mx = false;                                 // MXFP8 (e4m3 + E8M0 per 32): Inkling experts from a GGUF
  float gin = 0.f;                                 // NVFP4: input_global_scale (from the calibration sidecar)
};
struct Fill {
  size_t bytes = 0;
  std::function<void(uint8_t* dst)> fill;
};

struct Entry {
  VT vt;
  enum Kind { Raw, LinW, LinS, Computed, Lin4G, Lin4I } kind = Raw;  // LinW / LinS: FP8 weight + scale, or NVFP4
  bool lin() const { return kind == LinW || kind == LinS || kind == Lin4G || kind == Lin4I; }   // packed + block scales
  int unit = -1;  // index into lins (LinW / LinS) or fills (Computed)
  size_t off = 0;  // byte offset into the unit's buffer (per-expert slices of a stacked [E, N, K] linear)
};

struct VCkpt::Impl {
  std::string path, kind_;
  std::vector<Shard> shards;
  std::map<std::string, STInfo> src;  // HF source tensors
  std::unique_ptr<GgufFile> gg;
  std::unique_ptr<std::vector<Shard>> kvsh;
  std::map<std::string, STInfo> kvsrc;
  std::map<std::string, Entry> e;
  std::vector<std::string> order;
  std::vector<Lin> lins;
  std::vector<Fill> fills;
  bool kv_default = false;
  int nthreads = 16;
  // owned buffers (LRU by unit key: lin i -> i, fill j -> -1 - j)
  struct Buf {
    std::vector<uint8_t> a, b, c, d;
    size_t size() const { return a.size() + b.size() + c.size() + d.size(); }
  };
  std::map<long, Buf> bufs;
  std::list<long> lru;
  size_t buf_bytes = 0, budget = 0;
  double conv_s = 0, conv_gb = 0;
  std::map<std::string, int> what_count;

  void add_raw(const std::string& name, const STInfo& s) {
    Entry en;
    en.vt.dtype = s.dtype;
    en.vt.shape = s.shape;
    en.vt.data = s.data;
    en.vt.bytes = s.bytes;
    en.kind = Entry::Raw;
    e[name] = en;
    order.push_back(name);
  }
  void add_lin(const std::string& base, Lin l) {
    const int u = (int)lins.size();
    what_count[l.what]++;
    Entry w, s;
    w.vt.dtype = "F8_E4M3";
    w.vt.shape = {l.N, l.K};
    w.vt.bytes = (size_t)l.N * l.K;
    w.kind = Entry::LinW;
    w.unit = u;
    s.vt.dtype = "BF16";
    s.vt.shape = {l.N, 1};
    s.vt.bytes = (size_t)l.N * 2;
    s.kind = Entry::LinS;
    s.unit = u;
    lins.push_back(std::move(l));
    e[base + ".weight"] = w;
    e[base + ".weight_scale"] = s;
    order.push_back(base + ".weight");
    order.push_back(base + ".weight_scale");
  }
  // a stacked linear of bases.size() experts (l.N = E * rows): one conversion unit, one entry pair per expert
  void add_lin_experts(const std::vector<std::string>& bases, Lin l) {
    const int u = (int)lins.size();
    const int64_t E = (int64_t)bases.size(), rows = l.N / E;
    what_count[l.what + " (experts)"]++;
    for (int64_t x = 0; x < E; x++) {
      Entry w, s;
      w.vt.dtype = "F8_E4M3";
      w.vt.shape = {rows, l.K};
      w.vt.bytes = (size_t)rows * l.K;
      w.kind = Entry::LinW;
      w.unit = u;
      w.off = (size_t)x * rows * l.K;
      s.vt.dtype = "BF16";
      s.vt.shape = {rows, 1};
      s.vt.bytes = (size_t)rows * 2;
      s.kind = Entry::LinS;
      s.unit = u;
      s.off = (size_t)x * rows * 2;
      e[bases[x] + ".weight"] = w;
      e[bases[x] + ".weight_scale"] = s;
      order.push_back(bases[x] + ".weight");
      order.push_back(bases[x] + ".weight_scale");
    }
    lins.push_back(std::move(l));
  }
  void add_fill(const std::string& name, const std::string& dtype, std::vector<int64_t> shape, std::function<void(uint8_t*)> f) {
    Entry en;
    en.vt.dtype = dtype;
    en.vt.shape = shape;
    size_t n = dtype_size(dtype);
    for (auto d : shape) n *= (size_t)d;
    en.vt.bytes = n;
    en.kind = Entry::Computed;
    en.unit = (int)fills.size();
    fills.push_back({n, std::move(f)});
    e[name] = en;
    order.push_back(name);
  }

  void parallel_rows(int64_t n, const std::function<void(int64_t, int64_t)>& fn) {
    const int T = (int)std::max<int64_t>(1, std::min<int64_t>(nthreads, (n + 63) / 64));
    if (T == 1) { fn(0, n); return; }
    std::vector<std::thread> th;
    const int64_t per = (n + T - 1) / T;
    for (int t = 0; t < T; t++) {
      const int64_t a = t * per, b = std::min(n, a + per);
      if (a < b) th.emplace_back([&fn, a, b] { fn(a, b); });
    }
    for (auto& x : th) x.join();
  }

  // NVFP4 (compressed-tensors nvfp4 "tensor_group", as unsloth/Qwen3.8-27B-NVFP4 stores it): global scale
  // gs = 448 * 6 / amax(W) (weight_global_scale; the engine multiplies by 1 / gs), per 16 values an e4m3 scale
  // s = e4m3(gs * amax_block / 6) (weight_scale), codes e2m1 = rne(x * gs / s) (weight_packed, even element in the low
  // nibble). Lossy on top of the source: a named option (CONV_MLP=nvfp4), judged by KL / NLL.
  static uint8_t e2m1(float x) {  // round to nearest, ties to even code; saturates at 6
    // levels 0, 0.5, 1, 1.5, 2, 3, 4, 6; midpoints 0.25 0.75 1.25 1.75 2.5 3.5 5, ties to the even code
    const float a = std::fabs(x);
    const int best = a <= 0.25f ? 0 : a < 0.75f ? 1 : a <= 1.25f ? 2 : a < 1.75f ? 3 : a <= 2.5f ? 4 : a < 3.5f ? 5 : a <= 5.f ? 6 : 7;
    return (uint8_t)(best | (x < 0 && best ? 8 : 0));
  }
  void nvfp4(Lin& l, Buf& b) {
    const int64_t N = l.N, K = l.K;
    if (K % 16) die("NVFP4: K not a multiple of 16");
    std::vector<float> rmax((size_t)N, 0.f);
    parallel_rows(N, [&](int64_t a, int64_t z) {
      std::vector<float> w((size_t)K);
      for (int64_t r = a; r < z; r++) {
        l.row(r, w.data());
        float m = 0.f;
        for (int64_t c = 0; c < K; c++) m = std::max(m, std::fabs(w[c]));
        rmax[r] = m;
      }
    });
    float amax = 0.f;
    for (float m : rmax) amax = std::max(amax, m);
    const float gs = amax > 0.f ? 448.f * 6.f / amax : 1.f;
    b.a.assign((size_t)N * K / 2, 0);
    b.b.resize((size_t)N * K / 16);
    b.c.resize(4);
    b.d.resize(4);
    memcpy(b.c.data(), &gs, 4);
    memcpy(b.d.data(), &l.gin, 4);
    parallel_rows(N, [&](int64_t a, int64_t z) {
      std::vector<float> w((size_t)K);
      for (int64_t r = a; r < z; r++) {
        l.row(r, w.data());
        for (int64_t k0 = 0; k0 < K; k0 += 16) {
          float bm = 0.f;
          for (int i = 0; i < 16; i++) bm = std::max(bm, std::fabs(w[k0 + i]));
          const float sv = std::min(gs * (bm / 6.f), 448.f);
          const uint8_t sb = f_e4m3(sv);
          b.b[(size_t)r * (K / 16) + k0 / 16] = sb;
          const float sf = e4m3_f(sb);
          for (int i = 0; i < 16; i++) {
            const uint8_t q = sf > 0.f ? e2m1(w[k0 + i] * gs / sf) : 0;
            b.a[((size_t)r * K + k0 + i) / 2] |= (uint8_t)(q << (((k0 + i) & 1) * 4));
          }
        }
      }
    });
    if (l.release) l.release();
    conv_gb += (double)b.a.size() / 1e9;
  }
  void add_lin4(const std::string& base, Lin l) {
    const std::string gn = base + ".input_global_scale";
    auto it = kvsrc.find(gn);
    if (it == kvsrc.end() || it->second.dtype != "F32")
      die("CONV_MLP=nvfp4 needs the activation scale " + gn + ": set KV_SCALES=<a checkpoint with NVFP4 MLPs, e.g. "
          "unsloth/Qwen3.8-27B-NVFP4> (calibration of input_global_scale is not implemented)");
    memcpy(&l.gin, it->second.data, 4);
    l.fp4 = true;
    const int u = (int)lins.size();
    what_count[l.what + " -> NVFP4"]++;
    auto put = [&](const std::string& n, const char* dt, std::vector<int64_t> sh, size_t bytes, Entry::Kind k) {
      Entry x;
      x.vt.dtype = dt;
      x.vt.shape = sh;
      x.vt.bytes = bytes;
      x.kind = k;
      x.unit = u;
      e[n] = x;
      order.push_back(n);
    };
    put(base + ".weight_packed", "U8", {l.N, l.K / 2}, (size_t)l.N * l.K / 2, Entry::LinW);
    put(base + ".weight_scale", "F8_E4M3", {l.N, l.K / 16}, (size_t)l.N * l.K / 16, Entry::LinS);
    put(base + ".weight_global_scale", "F32", {1}, 4, Entry::Lin4G);
    put(base + ".input_global_scale", "F32", {1}, 4, Entry::Lin4I);
    lins.push_back(std::move(l));
  }
  bool mlp_fp4() const {
    const char* c = getenv("CONV_MLP");  // read at open time
    return c && std::string(c) == "nvfp4";
  }
  // CONV_MLP=nvfp4 converts a dense MLP linear to NVFP4 where the sidecar has its activation scale, i.e. exactly the
  // layers the NVFP4 checkpoint itself keeps in NVFP4 (unsloth's 27B keeps some MLPs in FP8); the others stay FP8.
  bool want_fp4(const std::string& base) const {
    return mlp_fp4() && base.find(".mlp.") != std::string::npos && base.find(".experts.") == std::string::npos &&
           base.find(".shared_expert.") == std::string::npos && kvsrc.count(base + ".input_global_scale");
  }

  void touch(long key) {
    lru.remove(key);
    lru.push_front(key);
  }
  void evict(long keep) {
    while (buf_bytes > budget && lru.size() > 1) {
      long k = lru.back();
      if (k == keep) break;
      lru.pop_back();
      auto it = bufs.find(k);
      buf_bytes -= it->second.size();
      bufs.erase(it);
      // entries pointing at it are refilled on their next get()
      for (auto& [n, en] : e)
        if (en.lin() ? (long)en.unit == k : (en.kind == Entry::Computed && -1 - (long)en.unit == k))
          en.vt.data = nullptr;
    }
  }

  void materialise(Entry& en) {
    const long key = en.kind == Entry::Computed ? -1 - (long)en.unit : (long)en.unit;
    auto it = bufs.find(key);
    if (it == bufs.end()) {
      auto t0 = std::chrono::steady_clock::now();
      Buf b;
      if (en.kind == Entry::Computed) {
        b.a.resize(fills[en.unit].bytes);
        fills[en.unit].fill(b.a.data());
      } else if (lins[en.unit].mx) {
        mxfp8(lins[en.unit], b);
      } else if (lins[en.unit].fp4) {
        nvfp4(lins[en.unit], b);
      } else {
        Lin& l = lins[en.unit];
        b.a.resize((size_t)l.N * l.K);
        b.b.resize((size_t)l.N * 2);
        uint8_t* q = b.a.data();
        uint16_t* s = (uint16_t*)b.b.data();
        const int64_t K = l.K;
        parallel_rows(l.N, [&](int64_t a, int64_t z) {
          std::vector<float> w((size_t)K);
          for (int64_t r = a; r < z; r++) {
            l.row(r, w.data());
            fp8pc_row(w.data(), K, q + (size_t)r * K, s + r);
          }
        });
        if (l.release) l.release();
        conv_gb += (double)b.a.size() / 1e9;
      }
      conv_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      buf_bytes += b.size();
      it = bufs.emplace(key, std::move(b)).first;
    }
    touch(key);
    for (auto& [n, x] : e) {  // every entry of this unit
      const bool mine = x.kind != Entry::Raw && (x.kind == Entry::Computed) == (en.kind == Entry::Computed) && x.unit == en.unit;
      if (!mine) continue;
      const Buf& bb = it->second;
      x.vt.data = (x.kind == Entry::LinS ? bb.b.data() : x.kind == Entry::Lin4G ? bb.c.data() : x.kind == Entry::Lin4I ? bb.d.data() : bb.a.data()) + x.off;
    }
    evict(key);
  }

  // ---------------------------------------------------------------------------------------------- k_scale / v_scale
  void kv_scales(const std::string& attn_prefix) {  // attn_prefix = "...layers.N.self_attn."
    for (const char* nm : {"k_scale", "v_scale"}) {
      const std::string n = attn_prefix + nm;
      if (e.count(n)) continue;
      auto it = kvsrc.find(n);
      if (it != kvsrc.end()) {
        if (it->second.dtype != "BF16") die("KV_SCALES: " + n + " is " + it->second.dtype + ", expected BF16");
        add_raw(n, it->second);
        continue;
      }
      kv_default = true;
      add_fill(n, "BF16", {1}, [](uint8_t* d) { const uint16_t one = 0x3f80; memcpy(d, &one, 2); });
    }
  }
  void open_kv_sidecar() {
    const char* kv = getenv("KV_SCALES");
    if (!kv || !*kv) return;
    std::string p = kv;
    struct stat st;
    if (stat(p.c_str(), &st) == 0 && S_ISDIR(st.st_mode)) p += "/model.safetensors";
    kvsh.reset(new std::vector<Shard>);
    std::map<std::string, STInfo> all;
    open_shard(p, 0, *kvsh, all);
    for (auto& [k, v] : all)
      if (ends_with(k, ".k_scale") || ends_with(k, ".v_scale") || ends_with(k, ".input_global_scale")) kvsrc[k] = v;
    fprintf(stderr, "KV_SCALES: %zu k/v and activation scales from %s\n", kvsrc.size(), p.c_str());
  }

  // --------------------------------------------------------------------------------------------------- HF dirs
  static bool is_fp8_linear(const std::string& base) {
    if (base == "lm_head") return true;
    if (base.find("language_model.layers.") == std::string::npos) return false;
    static const char* suf[] = {"linear_attn.in_proj_qkv", "linear_attn.in_proj_z", "linear_attn.out_proj",
                                "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj"};
    for (auto s : suf)
      if (ends_with(base, s)) return true;
    // MLPs: dense (mlp.gate_proj), shared expert (mlp.shared_expert.gate_proj), routed (mlp.experts.N.gate_proj)
    if (base.find(".mlp.") != std::string::npos)
      for (auto s : {".gate_proj", ".up_proj", ".down_proj"})
        if (ends_with(base, s)) return true;
    return false;
  }

  void open_hf(const std::string& dir) {
    kind_ = "hf";
    std::vector<std::string> files;
    DIR* d = opendir(dir.c_str());
    if (!d) die("open " + dir);
    while (dirent* de = readdir(d)) {
      std::string n = de->d_name;
      if (ends_with(n, ".safetensors")) files.push_back(dir + "/" + n);
    }
    closedir(d);
    std::sort(files.begin(), files.end());
    if (files.empty()) die(dir + ": no .safetensors files");
    for (size_t i = 0; i < files.size(); i++) open_shard(files[i], (int)i, shards, src);
    open_kv_sidecar();
    for (auto& [name, s] : src) {
      if (ends_with(name, ".weight_scale_inv")) continue;  // consumed with its weight
      // CONV_FROM_NVFP4=1 (diagnostic): NVFP4 linears (weight_packed + e4m3 block scales + global scale) dequantised
      // and re-served as per-channel FP8, to price the FP8 path itself on an NVFP4 checkpoint
      if (envi("CONV_FROM_NVFP4", 0) && ends_with(name, ".weight_packed")) {
        const std::string base = name.substr(0, name.size() - 14);
        if (is_fp8_linear(base)) { add_lin(base, nvfp4_lin(base, s)); continue; }
      }
      if (envi("CONV_FROM_NVFP4", 0) && (ends_with(name, ".weight_global_scale") || ends_with(name, ".input_global_scale") ||
                                         (ends_with(name, ".weight_scale") && src.count(name.substr(0, name.size() - 13) + ".weight_packed"))))
        continue;
      if (ends_with(name, ".weight") && s.shape.size() == 2 && is_fp8_linear(name.substr(0, name.size() - 7))) {
        const std::string base = name.substr(0, name.size() - 7);
        const STInfo* sc = src.count(base + ".weight_scale_inv") ? &src.at(base + ".weight_scale_inv") : nullptr;
        const STInfo* pc = src.count(base + ".weight_scale") ? &src.at(base + ".weight_scale") : nullptr;
        if (s.dtype == "F8_E4M3" && pc && !sc) {  // already per-channel FP8: as stored
          add_raw(name, s);
          add_raw(base + ".weight_scale", *pc);
          continue;
        }
        if (want_fp4(base))
          add_lin4(base, hf_lin(base, s, sc));
        else
          add_lin(base, hf_lin(base, s, sc));
        continue;
      }
      if (ends_with(name, ".weight_scale") && src.count(name.substr(0, name.size() - 13) + ".weight") &&
          is_fp8_linear(name.substr(0, name.size() - 13)))
        continue;  // added with its weight
      if ((ends_with(name, ".k_scale") || ends_with(name, ".v_scale")) && kvsrc.count(name)) continue;  // KV_SCALES overrides
      add_raw(name, s);
    }
    if (!e.count("lm_head.weight")) {  // tied embeddings: the head from the embedding table
      const std::string emb = "model.language_model.embed_tokens.weight";
      if (src.count(emb)) add_lin("lm_head", hf_lin("lm_head", src.at(emb), nullptr));  // (not a Qwen layout: none)
    }
    for (auto& [name, s] : src)
      if (ends_with(name, ".self_attn.q_proj.weight") && name.find("language_model.layers.") != std::string::npos)
        kv_scales(name.substr(0, name.size() - std::string("q_proj.weight").size()));
  }

  Lin nvfp4_lin(const std::string& base, const STInfo& w) {
    const STInfo& sc = src.at(base + ".weight_scale");
    const STInfo& gs = src.at(base + ".weight_global_scale");
    Lin l;
    l.N = w.shape[0];
    l.K = w.shape[1] * 2;
    float g;
    memcpy(&g, gs.data, 4);
    const uint8_t* q = w.data;
    const uint8_t* sd = sc.data;
    const int64_t K = l.K;
    l.row = [q, sd, K, g](int64_t r, float* out) {
      static const float lv[8] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
      for (int64_t c = 0; c < K; c++) {
        const uint8_t n = (q[(size_t)r * K / 2 + c / 2] >> ((c & 1) * 4)) & 15;
        const float v = n & 8 ? -lv[n & 7] : lv[n & 7];
        out[c] = v * e4m3_f(sd[(size_t)r * (K / 16) + c / 16]) / g;
      }
    };
    l.what = "nvfp4";
    return l;
  }
  Lin hf_lin(const std::string& base, const STInfo& w, const STInfo* sinv) {
    Lin l;
    l.N = w.shape[0];
    l.K = w.shape[1];
    const int fd = shards[w.shard].fd;
    const uint8_t* sb = shards[w.shard].base;
    if (w.dtype == "F8_E4M3") {
      if (!sinv) die(base + ": F8_E4M3 without weight_scale or weight_scale_inv");
      if (sinv->shape.size() != 2) die(base + ": weight_scale_inv is not 2-D");
      const int64_t bn = (l.N + sinv->shape[0] - 1) / sinv->shape[0], bk = (l.K + sinv->shape[1] - 1) / sinv->shape[1];
      if (bn != 128 || bk != 128) fprintf(stderr, "note: %s: FP8 blocks of %lld x %lld\n", base.c_str(), (long long)bn, (long long)bk);
      const bool s32 = sinv->dtype == "F32";
      if (!s32 && sinv->dtype != "BF16") die(base + ": weight_scale_inv dtype " + sinv->dtype);
      const uint8_t* qd = w.data;
      const uint8_t* sd = sinv->data;
      const int64_t K = l.K, ncb = sinv->shape[1];
      static float lut[256];
      static bool lut_ok = false;
      if (!lut_ok) { for (int i = 0; i < 256; i++) lut[i] = e4m3_f((uint8_t)i); lut_ok = true; }
      l.row = [qd, sd, K, ncb, bn, bk, s32](int64_t r, float* out) {
        const uint8_t* q = qd + (size_t)r * K;
        const int64_t sr = r / bn;
        for (int64_t c0 = 0; c0 < K; c0 += bk) {
          const int64_t cb = c0 / bk;
          float s;
          if (s32) memcpy(&s, sd + ((size_t)sr * ncb + cb) * 4, 4);
          else { uint16_t h; memcpy(&h, sd + ((size_t)sr * ncb + cb) * 2, 2); s = bf16_f(h); }
          const int64_t c1 = std::min(K, c0 + bk);
          for (int64_t c = c0; c < c1; c++) out[c] = lut[q[c]] * s;
        }
      };
      l.what = s32 ? "fp8 block (f32 scales)" : "fp8 block";
      const STInfo sv = *sinv;
      const int sfd = shards[sinv->shard].fd;
      const uint8_t* ssb = shards[sinv->shard].base;
      l.release = [w, fd, sb, sv, sfd, ssb] { release_range(fd, sb, w.data, w.bytes); release_range(sfd, ssb, sv.data, sv.bytes); };
      return l;
    }
    const uint8_t* d = w.data;
    const int64_t K = l.K;
    if (w.dtype == "BF16") l.row = [d, K](int64_t r, float* out) { const uint16_t* p = (const uint16_t*)d + (size_t)r * K; for (int64_t c = 0; c < K; c++) out[c] = bf16_f(p[c]); };
    else if (w.dtype == "F16") l.row = [d, K](int64_t r, float* out) { const uint16_t* p = (const uint16_t*)d + (size_t)r * K; for (int64_t c = 0; c < K; c++) out[c] = f16_f(p[c]); };
    else if (w.dtype == "F32") l.row = [d, K](int64_t r, float* out) { memcpy(out, d + (size_t)r * K * 4, (size_t)K * 4); };
    else die(base + ": linear dtype " + w.dtype + " is not supported (F8_E4M3 block, BF16, F16, F32)");
    l.what = w.dtype;
    l.release = [w, fd, sb] { release_range(fd, sb, w.data, w.bytes); };
    return l;
  }

  // ------------------------------------------------------------------------------------------------------ GGUF
  // llama.cpp `qwen35` (Qwen3.5 / 3.6 / 3.8 dense) -> HF names and conventions. The transforms undo llama.cpp's
  // conversion as the Apple loader's gguf_qwen35.h does (V-head order, A_log, conv1d squeeze), plus one more for this
  // engine: norms are stored +1 (mlx / llama convention) and the engine applies (1 + w), so w = g - 1 (exact in fp32,
  // and exactly representable in bf16 since g is a bf16 value widened to F32).
  int nk = 0, nv = 0, dk = 0, dv = 0;
  enum class RP { None, Qkv, V, V1 };  // row permutations: q|k|v rows (V part), V-head rows (dv per head), 1 per head
  enum class CP { None, V, V1 };       // column permutations
  enum class Op { None, Minus1, Log };
  // grouped index of a tiled one (llama.cpp wrote grouped [k][r][d] as tiled [r][k][d]) and the inverse
  int64_t tiled_of_grouped(int64_t g, int64_t d) const {
    const int64_t R = nv / nk, unit = g / d, off = g % d, kk = unit / R, rr = unit % R;
    return (rr * nk + kk) * d + off;
  }
  int64_t src_row(RP p, int64_t r) const {
    const int64_t vstart = (int64_t)2 * nk * dk;
    switch (p) {
      case RP::Qkv: return r < vstart ? r : vstart + tiled_of_grouped(r - vstart, dv);
      case RP::V: return tiled_of_grouped(r, dv);
      case RP::V1: return tiled_of_grouped(r, 1);
      default: return r;
    }
  }
  std::function<void(int64_t, float*)> gg_row(const GgufTensor* g, RP rp, CP cp, Op op) {
    const GgufFile* f = gg.get();
    const int64_t K = g->K();
    return [this, f, g, rp, cp, op, K](int64_t r, float* out) {
      std::vector<float> tmp;
      float* y = out;
      if (cp != CP::None) { tmp.resize((size_t)K); y = tmp.data(); }
      f->row(*g, src_row(rp, r), y);
      if (cp != CP::None) {
        const int64_t d = cp == CP::V ? dv : 1;
        for (int64_t c = 0; c < K; c++) out[c] = tmp[(size_t)tiled_of_grouped(c, d)];
      }
      if (op == Op::Minus1) for (int64_t c = 0; c < K; c++) out[c] = out[c] - 1.0f;
      else if (op == Op::Log) for (int64_t c = 0; c < K; c++) out[c] = std::log(-out[c]);
    };
  }
  void gg_lin(const std::string& base, const std::string& gname, RP rp, CP cp) {
    const GgufTensor& g = gg->get(gname);
    if (g.shape.size() != 2) die("GGUF " + gname + " is not 2-D");
    Lin l;
    l.N = g.shape[0];
    l.K = g.shape[1];
    l.row = gg_row(&g, rp, cp, Op::None);
    const GgufFile* f = gg.get();
    const GgufTensor* gp = &g;
    l.release = [f, gp] { f->release(*gp); };
    l.what = std::string("gguf ") + gguf::type_info(g.type).name;
    if (want_fp4(base))
      add_lin4(base, std::move(l));
    else
      add_lin(base, std::move(l));
  }
  // CONV_GGUF_NORMS=<HF dir> (diagnostic): the zero-centred norms from an HF checkpoint of the same model instead of the
  // GGUF's (g - 1), to price the GGUF's own norm rounding (some converters store bf16(1 + w), losing w's low bits)
  std::vector<Shard> nshards;
  std::map<std::string, STInfo> nsrc;
  void gg_bf16(const std::string& name, const std::string& gname, RP rp, CP cp, Op op, std::vector<int64_t> shape = {}) {
    if (op == Op::Minus1 && getenv("CONV_GGUF_NORMS")) {
      if (nshards.empty()) {
        std::string d = getenv("CONV_GGUF_NORMS");
        DIR* dd = opendir(d.c_str());
        if (!dd) die("CONV_GGUF_NORMS: open " + d);
        std::vector<std::string> fs;
        while (dirent* de = readdir(dd)) { std::string n = de->d_name; if (ends_with(n, ".safetensors")) fs.push_back(d + "/" + n); }
        closedir(dd);
        std::sort(fs.begin(), fs.end());
        for (size_t i = 0; i < fs.size(); i++) open_shard(fs[i], (int)i, nshards, nsrc);
      }
      auto it = nsrc.find(name);
      if (it != nsrc.end() && it->second.dtype == "BF16") { add_raw(name, it->second); return; }
    }
    const GgufTensor& g = gg->get(gname);
    if (shape.empty()) shape = g.shape;
    const int64_t rows = g.rows(), K = g.K();
    auto rowf = gg_row(&g, rp, cp, op);
    const GgufFile* f = gg.get();
    const GgufTensor* gp = &g;
    add_fill(name, "BF16", shape, [this, rowf, rows, K, f, gp](uint8_t* dst) {
      uint16_t* o = (uint16_t*)dst;
      parallel_rows(rows, [&](int64_t a, int64_t z) {
        std::vector<float> w((size_t)K);
        for (int64_t r = a; r < z; r++) {
          rowf(r, w.data());
          for (int64_t c = 0; c < K; c++) o[(size_t)r * K + c] = f_bf16(w[c]);
        }
      });
      f->release(*gp);
    });
  }

  // MXFP8 (OCP MX, e4m3 elements, E8M0 scale per 32): scale 2^e with e = ceil(log2(amax / 448)) (no element
  // saturates), q = e4m3(x / 2^e), stored code e + 127. Rows of l.N, K % 32 == 0. a = codes [N, K], b = scales [N, K/32].
  void mxfp8(Lin& l, Buf& b) {
    const int64_t N = l.N, K = l.K;
    if (K % 32) die("MXFP8: K not a multiple of 32");
    b.a.resize((size_t)N * K);
    b.b.resize((size_t)N * K / 32);
    parallel_rows(N, [&](int64_t a0, int64_t z) {
      std::vector<float> w((size_t)K);
      for (int64_t r = a0; r < z; r++) {
        l.row(r, w.data());
        for (int64_t k0 = 0; k0 < K; k0 += 32) {
          float am = 0.f;
          for (int i = 0; i < 32; i++) am = std::max(am, std::fabs(w[k0 + i]));
          int e = -127;
          if (am > 0.f) {
            int ex;
            const float m = std::frexp(am / 448.f, &ex);  // am / 448 = m * 2^ex, m in [0.5, 1)
            e = m > 0.5f ? ex : ex - 1;                   // ceil(log2(am / 448))
            e = std::max(-127, std::min(127, e));
          }
          b.b[(size_t)r * (K / 32) + k0 / 32] = (uint8_t)(e + 127);
          for (int i = 0; i < 32; i++) {
            float y = std::ldexp(w[k0 + i], -e);
            y = y < -448.f ? -448.f : y > 448.f ? 448.f : y;
            b.a[(size_t)r * K + k0 + i] = f_e4m3(y);
          }
        }
      }
    });
    if (l.release) l.release();
    conv_gb += (double)b.a.size() / 1e9;
  }

  // ---- Inkling 2 Mini (llama.cpp `inkling2_loop`) -> the checkpoint's own names (model.llm.*), undoing upstream's
  // conversion/inkling2.py: w13 rows re-interleaved (gate_i, up_i), static conv weights un-flipped and transposed back,
  // rel_logits_proj transposed back, conv squeezes undone, the loop-message queries split back into q / kv. Experts
  // are served as MXFP8 (the checkpoint's own format for layers 20-23; near-lossless on top of a 4-bit GGUF); dense
  // weights as bf16. The DSpark draft (a separate GGUF, with its Markov head folded into the unembedding) is not read.
  std::vector<float> gall(const GgufTensor& t) {
    std::vector<float> v((size_t)t.rows() * t.K());
    for (int64_t r = 0; r < t.rows(); r++) gg->row(t, r, v.data() + (size_t)r * t.K());
    return v;
  }
  void ink_fill(const std::string& name, const std::string& dtype, std::vector<int64_t> shape,
                std::function<std::vector<float>()> make) {
    add_fill(name, dtype, shape, [make, dtype](uint8_t* dst) {
      std::vector<float> v = make();
      if (dtype == "F32") memcpy(dst, v.data(), v.size() * 4);
      else for (size_t i = 0; i < v.size(); i++) ((uint16_t*)dst)[i] = f_bf16(v[i]);
    });
  }
  void ink_t(const std::string& name, const std::string& gname, const std::string& dtype, std::vector<int64_t> shape = {}) {
    const GgufTensor& t = gg->get(gname);
    if (shape.empty()) shape = t.shape;
    const GgufTensor* tp = &t;
    if (dtype == "BF16" && t.rows() > 64) {  // big: rows in parallel, no whole fp32 copy
      gg_bf16(name, gname, RP::None, CP::None, Op::None, shape);
      return;
    }
    ink_fill(name, dtype, shape, [this, tp] { return gall(*tp); });
  }
  void open_inkling(const std::string& file) {
    const GgufFile& g = *gg;
    const std::string a = "inkling2_loop.";
    const int NLy = (int)g.mi(a + "block_count"), L0 = (int)g.mi(a + "loop.start"), L1 = (int)g.mi(a + "loop.end");
    const int E = (int)g.mi(a + "expert_count");
    fprintf(stderr, "GGUF %s: inkling2_loop, %d layers (loop %d-%d), %d experts\n", file.c_str(), NLy, L0, L1, E);
    const std::string P = "model.llm.";
    ink_t(P + "embed.weight", "token_embd.weight", "BF16");
    ink_t(P + "embed_norm.weight", "token_embd_norm.weight", "BF16");
    ink_t(P + "norm.weight", "output_norm.weight", "BF16");
    ink_t(P + "unembed.weight", "output.weight", "BF16");
    ink_t(P + "attn_res.output_query", "output_res_query.weight", "F32");
    {  // blk.(L0+i).loop_msg_query [4, D] = (q[2i], kv[2i], kv[2i+1], q[2i+1])
      const int n = L1 - L0;
      const int64_t D = g.get("blk." + std::to_string(L0) + ".loop_msg_query.weight").K();
      for (int kind = 0; kind < 2; kind++)
        ink_fill(P + (kind ? "middle_cycle_cross_pass_kv_queries" : "middle_cycle_cross_pass_queries"), "F32", {2 * n, D},
                 [this, n, D, L0, kind] {
                   std::vector<float> out((size_t)2 * n * D);
                   for (int i = 0; i < n; i++) {
                     auto m = gall(gg->get("blk." + std::to_string(L0 + i) + ".loop_msg_query.weight"));
                     const int r0 = kind ? 1 : 0, r1 = kind ? 2 : 3;  // q: rows 0, 3; kv: rows 1, 2
                     memcpy(&out[(size_t)(2 * i) * D], &m[(size_t)r0 * D], D * 4);
                     memcpy(&out[(size_t)(2 * i + 1) * D], &m[(size_t)r1 * D], D * 4);
                   }
                   return out;
                 });
    }
    for (int l = 0; l < NLy; l++) {
      const std::string b = "blk." + std::to_string(l) + ".", p = P + "layers." + std::to_string(l) + ".", at = p + "attn.";
      const bool global = g.has(b + "attn_k_conv_proj.weight");
      if (l > 0) ink_t(P + "attn_res.attn_queries." + std::to_string(l - 1), b + "attn_res_query.weight", "F32");
      ink_t(P + "attn_res.mlp_queries." + std::to_string(l), b + "ffn_res_query.weight", "F32");
      if (global) {
        ink_t(p + "q_input_norm.weight", b + "attn_q_inp_norm.weight", "BF16");
        ink_t(p + "k_input_norm.weight", b + "attn_k_inp_norm.weight", "BF16");
        ink_t(p + "v_input_norm.weight", b + "attn_v_inp_norm.weight", "BF16");
      } else {
        ink_t(p + "attn_norm.weight", b + "attn_norm.weight", "BF16");
      }
      ink_t(p + "mlp_norm.weight", b + "ffn_norm.weight", "BF16");
      ink_t(at + "wq_du.weight", b + "attn_q.weight", "BF16");
      ink_t(at + "gate_attn.weight", b + "attn_gate.weight", "BF16");
      ink_t(at + "wr_du.weight", b + "attn_rel.weight", "BF16");
      ink_t(at + "attn_sink_proj.weight", b + "attn_sink_proj.weight", "BF16");
      ink_t(at + "wk_dv.weight", b + "attn_k.weight", "BF16");
      ink_t(at + "wv_dv.weight", b + "attn_v.weight", "BF16");
      ink_t(at + "wo_ud.weight", b + "attn_output.weight", "BF16");
      ink_t(at + "q_l2_clip.scale", b + "attn_q_clip.weight", "BF16");
      ink_t(at + "rel_l2_clip.scale", b + "attn_rel_clip.weight", "BF16");
      {  // rel_logits_proj.proj [DR, REL] was written transposed ([REL, DR])
        const GgufTensor* t = &g.get(b + "attn_rel_bias.weight");
        const int64_t R0 = t->shape[0], C0 = t->shape[1];
        ink_fill(at + "rel_logits_proj.proj", "BF16", {C0, R0}, [this, t, R0, C0] {
          auto v = gall(*t);
          std::vector<float> o(v.size());
          for (int64_t i = 0; i < R0; i++) for (int64_t j = 0; j < C0; j++) o[(size_t)j * R0 + i] = v[(size_t)i * C0 + j];
          return o;
        });
      }
      for (const char* kv : {"k", "v"}) {
        const std::string gn = b + "attn_" + kv + "_conv.weight";
        const GgufTensor* t = &g.get(gn);
        const int64_t C = t->shape[0], Kc = t->shape[1];
        if (global) {  // static_w [Kc, C] was written as flip(0).T: [C, Kc] with taps reversed
          ink_fill(at + kv + "_sconv.static_w", "BF16", {Kc, C}, [this, t, C, Kc] {
            auto v = gall(*t);
            std::vector<float> o(v.size());
            for (int64_t c = 0; c < C; c++) for (int64_t k = 0; k < Kc; k++) o[(size_t)k * C + c] = v[(size_t)c * Kc + (Kc - 1 - k)];
            return o;
          });
          ink_t(at + kv + "_sconv.weight_proj", b + "attn_" + kv + "_conv_proj.weight", "BF16");
        } else {
          ink_t(at + kv + "_sconv.weight", gn, "BF16", {C, 1, Kc});
        }
      }
      {
        const GgufTensor& t1 = g.get(b + "attn_post_conv.weight");
        ink_t(p + "attn_sconv.weight", b + "attn_post_conv.weight", "BF16", {t1.shape[0], 1, t1.shape[1]});
        const GgufTensor& t2 = g.get(b + "ffn_post_conv.weight");
        ink_t(p + "mlp_sconv.weight", b + "ffn_post_conv.weight", "BF16", {t2.shape[0], 1, t2.shape[1]});
      }
      ink_t(p + "mlp.gate.weight", b + "ffn_gate_inp.weight", "BF16");
      ink_t(p + "mlp.gate.bias", b + "exp_probs_b.bias", "F32");
      for (int w13 = 1; w13 >= 0; w13--) {
        const GgufTensor& t = g.get(b + (w13 ? "ffn_gate_up_exps.weight" : "ffn_down_exps.weight"));
        if (t.shape.size() != 3 || t.shape[0] != E) die("GGUF " + t.name + ": expected [E, N, K]");
        const int64_t Nn = t.shape[1], K = t.shape[2], I = Nn / 2;
        Lin x;
        x.N = (int64_t)E * Nn;
        x.K = K;
        x.mx = true;
        const GgufFile* f = gg.get();
        const GgufTensor* tp = &t;
        // HF w13 row 2i + j (j: 0 gate, 1 up) of expert e is GGUF row j * I + i
        x.row = [f, tp, Nn, I, w13](int64_t r, float* out) {
          const int64_t e = r / Nn, rr = r % Nn;
          const int64_t src = w13 ? (rr % 2) * I + rr / 2 : rr;
          f->row(*tp, e * Nn + src, out);
        };
        x.release = [f, tp] { f->release(*tp); };
        x.what = std::string("gguf ") + gguf::type_info(t.type).name + " -> MXFP8 (experts)";
        const std::string base = p + "mlp.experts." + (w13 ? "w13" : "w2");
        const int u = (int)lins.size();
        what_count[x.what]++;
        Entry ew, es;
        ew.vt.dtype = "F8_E4M3"; ew.vt.shape = {E, Nn, K}; ew.vt.bytes = (size_t)E * Nn * K; ew.kind = Entry::LinW; ew.unit = u;
        es.vt.dtype = "U8"; es.vt.shape = {E, Nn, K / 32}; es.vt.bytes = (size_t)E * Nn * K / 32; es.kind = Entry::LinS; es.unit = u;
        lins.push_back(std::move(x));
        e[base + "_weight"] = ew;
        e[base + "_weight_scale"] = es;
        order.push_back(base + "_weight");
        order.push_back(base + "_weight_scale");
      }
      if (g.has(b + "loop_q_ctrl_down.weight")) {
        const char* gk[4] = {"q", "k", "v", "ffn"};
        const char* hk[4] = {"attn", "k", "v", "mlp"};
        for (int c = 0; c < 4; c++)
          for (const char* w : {"down", "forget", "gain"})
            ink_t(p + "controllers." + hk[c] + "." + w + "_weight", b + "loop_" + gk[c] + "_ctrl_" + w + ".weight", "BF16");
      }
    }
  }

  void open_gguf(const std::string& file) {
    kind_ = "gguf";
    gg.reset(new GgufFile(file));
    const GgufFile& g = *gg;
    const std::string arch = g.ms("general.architecture");
    if (arch == "inkling2_loop") { kind_ = "gguf"; open_inkling(file); return; }
    if (arch != "qwen35" && arch != "qwen35moe")
      die("GGUF " + file + ": architecture '" + arch + "'; this engine reads qwen35 (Qwen3.8-27B) and qwen35moe (Qwen3.6-35B-A3B) GGUFs");
    const bool moe = arch == "qwen35moe";
    const std::string a = arch + ".";
    const int blocks = (int)g.mi(a + "block_count");
    const int nextn = g.meta.count(a + "nextn_predict_layers") ? (int)g.mi(a + "nextn_predict_layers") : 0;
    const int layers = blocks - nextn, interval = (int)g.mi(a + "full_attention_interval");
    nk = (int)g.mi(a + "ssm.group_count");
    nv = (int)g.mi(a + "ssm.time_step_rank");
    dk = (int)g.mi(a + "ssm.state_size");
    dv = (int)(g.mi(a + "ssm.inner_size") / std::max(nv, 1));
    if (layers < 1 || interval < 1 || nk < 1 || nv % nk || dv < 1) die("GGUF: qwen35 geometry");
    fprintf(stderr, "GGUF %s: %s, %d layers (+%d MTP, not served), hidden %lld, full attention every %d, GDN %d/%d heads x %d/%d\n",
            file.c_str(), arch.c_str(), layers, nextn, g.mi(a + "embedding_length"), interval, nk, nv, dk, dv);
    open_kv_sidecar();
    const std::string P = "model.language_model.";
    gg_bf16(P + "embed_tokens.weight", "token_embd.weight", RP::None, CP::None, Op::None);
    gg_bf16(P + "norm.weight", "output_norm.weight", RP::None, CP::None, Op::Minus1);
    gg_lin("lm_head", g.has("output.weight") ? "output.weight" : "token_embd.weight", RP::None, CP::None);
    for (int l = 0; l < layers; l++) {
      const std::string b = "blk." + std::to_string(l) + ".", c = P + "layers." + std::to_string(l) + ".";
      gg_bf16(c + "input_layernorm.weight", b + "attn_norm.weight", RP::None, CP::None, Op::Minus1);
      gg_bf16(c + "post_attention_layernorm.weight", b + "post_attention_norm.weight", RP::None, CP::None, Op::Minus1);
      if ((l + 1) % interval) {
        const std::string la = c + "linear_attn.";
        gg_lin(la + "in_proj_qkv", b + "attn_qkv.weight", RP::Qkv, CP::None);
        gg_lin(la + "in_proj_z", b + "attn_gate.weight", RP::V, CP::None);
        gg_bf16(la + "in_proj_a.weight", b + "ssm_alpha.weight", RP::V1, CP::None, Op::None);
        gg_bf16(la + "in_proj_b.weight", b + "ssm_beta.weight", RP::V1, CP::None, Op::None);
        gg_lin(la + "out_proj", b + "ssm_out.weight", RP::None, CP::V);
        {
          const GgufTensor& cv = g.get(b + "ssm_conv1d.weight");
          gg_bf16(la + "conv1d.weight", b + "ssm_conv1d.weight", RP::Qkv, CP::None, Op::None, {cv.shape[0], 1, cv.shape[1]});
        }
        gg_bf16(la + "A_log", b + "ssm_a", RP::None, CP::V1, Op::Log, {nv});
        gg_bf16(la + "dt_bias", b + "ssm_dt.bias", RP::None, CP::V1, Op::None, {nv});
        gg_bf16(la + "norm.weight", b + "ssm_norm.weight", RP::None, CP::None, Op::None);
      } else {
        const std::string sa = c + "self_attn.";
        gg_lin(sa + "q_proj", b + "attn_q.weight", RP::None, CP::None);
        gg_lin(sa + "k_proj", b + "attn_k.weight", RP::None, CP::None);
        gg_lin(sa + "v_proj", b + "attn_v.weight", RP::None, CP::None);
        gg_lin(sa + "o_proj", b + "attn_output.weight", RP::None, CP::None);
        gg_bf16(sa + "q_norm.weight", b + "attn_q_norm.weight", RP::None, CP::None, Op::Minus1);
        gg_bf16(sa + "k_norm.weight", b + "attn_k_norm.weight", RP::None, CP::None, Op::Minus1);
        kv_scales(sa);
      }
      if (!moe) {
        gg_lin(c + "mlp.gate_proj", b + "ffn_gate.weight", RP::None, CP::None);
        gg_lin(c + "mlp.up_proj", b + "ffn_up.weight", RP::None, CP::None);
        gg_lin(c + "mlp.down_proj", b + "ffn_down.weight", RP::None, CP::None);
        continue;
      }
      // MoE (HF Qwen3_5Moe names): router, shared expert + its sigmoid gate, routed experts stacked [E, N, K] in GGUF
      const int E = (int)g.mi(a + "expert_count");
      gg_bf16(c + "mlp.gate.weight", b + "ffn_gate_inp.weight", RP::None, CP::None, Op::None);
      gg_bf16(c + "mlp.shared_expert_gate.weight", b + "ffn_gate_inp_shexp.weight", RP::None, CP::None, Op::None,
              {1, g.get(b + "ffn_gate_inp_shexp.weight").K()});
      gg_lin(c + "mlp.shared_expert.gate_proj", b + "ffn_gate_shexp.weight", RP::None, CP::None);
      gg_lin(c + "mlp.shared_expert.up_proj", b + "ffn_up_shexp.weight", RP::None, CP::None);
      gg_lin(c + "mlp.shared_expert.down_proj", b + "ffn_down_shexp.weight", RP::None, CP::None);
      for (auto [proj, gn] : {std::pair<const char*, const char*>{"gate_proj", "ffn_gate_exps"}, {"up_proj", "ffn_up_exps"},
                              {"down_proj", "ffn_down_exps"}}) {
        const GgufTensor& t3 = g.get(b + gn + ".weight");
        if (t3.shape.size() != 3 || t3.shape[0] != E) die("GGUF " + t3.name + ": expected [" + std::to_string(E) + ", N, K]");
        std::vector<std::string> bases;
        for (int x = 0; x < E; x++) bases.push_back(c + "mlp.experts." + std::to_string(x) + "." + proj);
        Lin l;
        l.N = t3.rows();
        l.K = t3.K();
        l.row = gg_row(&t3, RP::None, CP::None, Op::None);
        const GgufFile* f = gg.get();
        const GgufTensor* gp = &t3;
        l.release = [f, gp] { f->release(*gp); };
        l.what = std::string("gguf ") + gguf::type_info(t3.type).name;
        add_lin_experts(bases, std::move(l));
      }
    }
  }
};

VCkpt::VCkpt() : p(new Impl) {}
VCkpt::~VCkpt() {
  if (!p) return;
  for (auto& s : p->shards) { munmap((void*)s.base, s.size); ::close(s.fd); }
  if (p->kvsh) for (auto& s : *p->kvsh) { munmap((void*)s.base, s.size); ::close(s.fd); }
}

bool VCkpt::wants(const std::string& path) {
  if (ends_with(path, ".gguf") || envi("CONV_FROM_NVFP4", 0) || envi("CONV_FORCE", 0)) return true;  // CONV_FORCE: diagnostics
  // the engine's own layout (one file or shards): per-channel FP8 lm_head and no block-FP8 scales anywhere; anything
  // else (block FP8, bf16 / f16 / f32 linears) converts. Headers only.
  std::vector<std::string> files;
  if (DIR* d = opendir(path.c_str())) {
    while (dirent* de = readdir(d)) {
      std::string n = de->d_name;
      if (ends_with(n, ".safetensors") && n != "model_mtp.safetensors") files.push_back(path + "/" + n);
    }
    closedir(d);
  }
  if (files.empty()) die(path + ": neither a .gguf nor a directory of .safetensors");
  std::vector<Shard> sh;
  std::map<std::string, STInfo> t;
  for (size_t i = 0; i < files.size(); i++) open_shard(files[i], (int)i, sh, t);
  bool own = t.count("lm_head.weight_scale") && t.count("lm_head.weight") && t.at("lm_head.weight").dtype == "F8_E4M3";
  for (auto& [k, v] : t)
    if (ends_with(k, ".weight_scale_inv")) own = false;
  for (auto& s : sh) { munmap((void*)s.base, s.size); ::close(s.fd); }
  return !own;
}

void VCkpt::open(const std::string& path) {
  p->path = path;
  p->nthreads = envi("CONV_THREADS", (int)std::min(16u, std::max(1u, std::thread::hardware_concurrency())));
  p->budget = (size_t)envi("CONV_CACHE_MB", 4096) << 20;
  if (ends_with(path, ".gguf")) p->open_gguf(path);
  else p->open_hf(path);
}
bool VCkpt::has(const std::string& n) const { return p->e.count(n) > 0; }
const VT& VCkpt::info(const std::string& n) const {
  auto it = p->e.find(n);
  if (it == p->e.end()) die("missing tensor " + n + " in " + p->path);
  return it->second.vt;
}
const VT& VCkpt::get(const std::string& n) {
  auto it = p->e.find(n);
  if (it == p->e.end()) die("missing tensor " + n + " in " + p->path);
  if (!it->second.vt.data) p->materialise(it->second);
  return it->second.vt;
}
void VCkpt::release(const std::string& n) {
  auto it = p->e.find(n);
  if (it == p->e.end() || it->second.kind != Entry::Raw || !it->second.vt.data) return;
  for (auto* v : {&p->shards, p->kvsh.get()}) {
    if (!v) continue;
    for (auto& sh : *v)
      if (it->second.vt.data >= sh.base && it->second.vt.data < sh.base + sh.size)
        release_range(sh.fd, sh.base, it->second.vt.data, it->second.vt.bytes);
  }
}
void VCkpt::release_all() {
  for (auto* v : {&p->shards, p->kvsh.get()})
    if (v)
      for (auto& sh : *v) release_range(sh.fd, sh.base, sh.base, sh.size);
  if (p->gg) release_range(p->gg->fd, p->gg->base, p->gg->base, p->gg->size);
  p->bufs.clear();
  p->lru.clear();
  p->buf_bytes = 0;
  for (auto& [n, en] : p->e)
    if (en.kind != Entry::Raw) en.vt.data = nullptr;
}
std::vector<std::string> VCkpt::names() const { return p->order; }
std::string VCkpt::kind() const { return p->kind_; }
bool VCkpt::kv_scales_default() const { return p->kv_default; }
void VCkpt::stats(double& s, double& gb) const { s = p->conv_s; gb = p->conv_gb; }
std::string VCkpt::describe() const {
  std::string s = p->kind_ + " " + p->path + ": " + std::to_string(p->lins.size()) + " linears -> FP8 per-channel (";
  bool first = true;
  for (auto& [w, n] : p->what_count) { s += (first ? "" : ", ") + std::to_string(n) + " " + w; first = false; }
  s += "), " + std::to_string(p->fills.size()) + " computed, k/v scales " +
       (p->kv_default ? "1.0 (none in the source; set KV_SCALES)" : "from the source / KV_SCALES");
  return s;
}

}  // namespace fmt

// Fermion FV51MAC1 container reader (Neutrino-2, an Inkling-2-Mini-shaped model; Apache-2.0).
// Reads a FV51MAC1 .weights file (or a directory containing one) for models/inkling/model.h's native packed path.
//
// The file is untrusted input. Pack's constructor validates everything the Inkling loader and the fv51 kernels read
// before any of it is used, and refuses the file (message on stderr, exit status 1) otherwise:
//   - the header: its length against the file, at most kMaxHeader bytes, parsed by core/json.h (UTF-8, nesting <= 256,
//     range-checked integers);
//   - the tensor table: unique non-empty names, offset + nbytes inside the file (overflow-safe), at most kMaxEntries;
//   - the config: the dimensions the kernels hard-code are pinned (D 2304, I 1152, 24 x 128 query heads, 8 KV heads,
//     d_rel 16, conv 4), everything else is bounded, and local_layer_ids must name layers that exist;
//   - every tensor the loader reads must hold at least the bytes the loader and kernels read from it;
//   - table contents that become indices: the embedding's tier / row tables, the head's tier counts and permutation,
//     the experts' per-expert bit widths and payload offsets, attn_bits, embed_meta.tail_r.
// No typed pointer into the mapping is handed out: readers copy (memcpy) into aligned memory, so a tensor at an odd
// offset is read correctly. tools/fv51_test.cc exercises this on synthetic valid, truncated and corrupted files.
#pragma once

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#include <vector>
#include "../core/json.h"

namespace fv51 {

static constexpr uint64_t kMaxHeader = 256ull << 20;  // bytes of JSON header
static constexpr size_t kMaxEntries = 1u << 20;
static constexpr size_t kMaxName = 512;

struct Entry {
  size_t offset = 0;
  size_t nbytes = 0;
  std::string dtype;
  std::vector<int64_t> shape;
};

static inline bool has_magic(const std::string& path) {
  int fd = ::open(path.c_str(), O_RDONLY);
  if (fd < 0) return false;
  char magic[8] = {};
  ssize_t n = ::read(fd, magic, 8);
  ::close(fd);
  return n == 8 && memcmp(magic, "FV51MAC1", 8) == 0;
}

// Returns path to a FV51MAC1 .weights file if `path` is one or is a directory containing one; else "".
static inline std::string find_weights(const std::string& path) {
  struct stat st {};
  if (::stat(path.c_str(), &st) != 0) return {};
  if (S_ISREG(st.st_mode)) return has_magic(path) ? path : std::string{};
  if (!S_ISDIR(st.st_mode)) return {};
  // Prefer neutrino-2-mac.weights if present, else scan for any FV51MAC1 *.weights file.
  std::string preferred = path + "/neutrino-2-mac.weights";
  if (has_magic(preferred)) return preferred;
  DIR* d = ::opendir(path.c_str());
  if (!d) return {};
  std::string found;
  while (auto* de = ::readdir(d)) {
    std::string nm(de->d_name);
    if (nm.size() > 8 && nm.compare(nm.size() - 8, 8, ".weights") == 0) {
      std::string full = path + "/" + nm;
      if (has_magic(full)) { found = full; break; }
    }
  }
  ::closedir(d);
  return found;
}

// Half <-> float helpers (IEEE 754 binary16 via __fp16 on arm64).
static inline float f16_to_f32(uint16_t h) {
  __fp16 v;
  memcpy(&v, &h, 2);
  return (float)v;
}

static inline uint16_t f32_to_bf16(float x) {
  uint32_t u;
  memcpy(&u, &x, 4);
  // Round to nearest even
  uint32_t lsb = (u >> 16) & 1u;
  u += 0x7FFFu + lsb;
  return (uint16_t)(u >> 16);
}

// Exact Lloyd-Max Gaussian N(0,1) centroid tables used by FV51MAC1.
static constexpr float kNF3[8] = {
    -2.1519456f, -1.3439093f, -0.7560053f, -0.2450942f,
     0.2450942f,  0.7560053f,  1.3439093f,  2.1519456f,
};
static constexpr float kNF4[16] = {
    -2.7325895f, -2.0690172f, -1.6180464f, -1.2562312f,
    -0.9423405f, -0.6567591f, -0.3880483f, -0.1283950f,
     0.1283950f,  0.3880483f,  0.6567591f,  0.9423405f,
     1.2562312f,  1.6180464f,  2.0690172f,  2.7325895f,
};

// Build 65536 x 4 float codebook from 1024 x 4 int8 LUT.
static inline std::vector<float> build_cb64(const int8_t* lut_i8) {
  std::vector<float> cb(65536 * 4);
  for (uint32_t s = 0; s < 65536; s++) {
    uint32_t h = ((s ^ (s >> 8)) * 0x88b5u) & 0xFFFFu;
    h = ((h ^ (h >> 7)) * 0xdb2du) & 0xFFFFu;
    uint32_t idx = (h ^ (h >> 9)) & 0x3FFu;
    uint32_t rot = (h >> 14) & 3u;
    const int8_t* row = lut_i8 + idx * 4;
    float* dst = cb.data() + s * 4;
    for (int k = 0; k < 4; k++) {
      float v = (float)row[(rot + k) & 3] * (1.f / 36.f);
      dst[k] = (h & (1u << (10 + k))) ? -v : v;
    }
  }
  return cb;
}

// In-place normalized FWHT of power-of-two length M.
static inline void fwht_inplace(float* x, int M) {
  for (int len = 1; len < M; len <<= 1) {
    for (int i = 0; i < M; i += (len << 1)) {
      for (int j = 0; j < len; j++) {
        float a = x[i + j];
        float b = x[i + j + len];
        x[i + j] = a + b;
        x[i + j + len] = a - b;
      }
    }
  }
  float inv = 1.f / std::sqrt((float)M);
  for (int i = 0; i < M; i++) x[i] *= inv;
}

// Inverse rotation: out = ((W_rot @ Q) @ H_M) * sg, where W_rot has shape [B, M], Q is [B, B], sg is [B*M].
static inline void unrot_row(const float* src, float* dst, int B, int M, const float* Q, const float* sg) {
  for (int j = 0; j < B; j++) {
    float* dj = dst + j * M;
    for (int i = 0; i < M; i++) dj[i] = 0.f;
    for (int b = 0; b < B; b++) {
      float q = Q[b * B + j];
      const float* sb = src + b * M;
      for (int i = 0; i < M; i++) dj[i] += sb[i] * q;
    }
    fwht_inplace(dj, M);
    const float* sgj = sg + j * M;
    for (int i = 0; i < M; i++) dj[i] *= sgj[i];
  }
}

// The model dimensions, read from the header's config exactly as models/inkling/model.h's InkConfig reads them
// (same keys, same defaults), but range-checked. Inkling's FV51 constructor refuses a config whose InkConfig differs.
struct Dims {
  int D = 2304, L = 24, H = 24, Hkv = 8, Dh = 128, V = 201024, Vu = 200058, Dr = 16, rel_extent = 1024, window = 1024;
  int E = 128, K = 8, I = 1152, conv = 4, core_start = 6, core_end = 18, passes = 3, rank = 64, block = 6;
  std::vector<bool> global;
  int nloop() const { return core_end - core_start; }
};

// Fixed sizes of the FV51 layout (the kernels hard-code them): rotations are 9 blocks of 256 (D) or 128 (I) and
// 3 blocks of 1024 (the 3072 attention output), with Q [9][9] / [3][3] f32 and sg [K] f32; EoRA adapters are rank 32;
// trellis streams are 144 symbols of r bits (r in 4..8) and 4 values each, 576 values a stream.
static constexpr int kRotB = 9, kRotOB = 3, kEoraRank = 32, kMaxDyn = 32, kStreamVals = 576;

struct Pack {
  std::string path;
  int fd = -1;
  size_t file_size = 0;
  const uint8_t* base = nullptr;
  json::Value header;
  json::Value config;
  Dims dims;
  std::unordered_map<std::string, Entry> entries;
  std::unordered_map<std::string, int> attn_bits;
  int head_n4 = 0, head_n3 = 0, head_nt = 0, head_n0 = 0;
  int embed_tail_r = 7;
  std::vector<float> cb_vocab;

  [[noreturn]] void refuse(const std::string& what) const {
    fprintf(stderr, "fv51: %s: %s (refusing the file)\n", path.c_str(), what.c_str());
    exit(1);
  }

  explicit Pack(const std::string& weights_path) : path(weights_path) {
    fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) refuse("cannot open");
    struct stat st {};
    if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 16) refuse("not a regular file of at least 16 bytes");
    file_size = (size_t)st.st_size;
    void* p = ::mmap(nullptr, file_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (p == MAP_FAILED) refuse("mmap failed");
    base = (const uint8_t*)p;
    if (memcmp(base, "FV51MAC1", 8) != 0) refuse("bad magic");
    uint64_t hdr_len = 0;
    memcpy(&hdr_len, base + 8, 8);
    if (hdr_len > file_size - 16) refuse("header length " + std::to_string(hdr_len) + " runs past the end of the file");
    if (hdr_len > kMaxHeader) refuse("header length " + std::to_string(hdr_len) + " is over the limit");
    try {
      header = json::parse(std::string((const char*)(base + 16), (size_t)hdr_len));
      if (header.type != json::Value::Obj) refuse("header is not a JSON object");
      config = header["config"];
      if (config.type != json::Value::Obj) refuse("header has no config object");
      read_dims();
      read_table((size_t)(16 + hdr_len));
      read_meta();
    } catch (const std::exception& ex) {
      refuse(std::string("malformed header: ") + ex.what());
    }
    check_layout();
    cb_vocab = build_cb64((const int8_t*)bytes("vocab_lut_i8", 1024 * 4));
  }

  ~Pack() {
    if (base) ::munmap((void*)base, file_size);
    if (fd >= 0) ::close(fd);
  }
  Pack(const Pack&) = delete;
  Pack& operator=(const Pack&) = delete;

  bool has(const std::string& name) const { return entries.count(name) > 0; }
  const Entry& info(const std::string& name) const {
    auto it = entries.find(name);
    if (it == entries.end()) refuse("missing tensor '" + name + "'");
    return it->second;
  }
  // The tensor's bytes, refusing a tensor shorter than `need` bytes. Never cast the result to a wider type: copy.
  const uint8_t* bytes(const std::string& name, size_t need) const {
    const Entry& e = info(name);
    if (e.nbytes < need)
      refuse("tensor '" + name + "' holds " + std::to_string(e.nbytes) + " bytes, " + std::to_string(need) + " needed");
    return base + e.offset;
  }
  // `count` elements of T copied out of the mapping (alignment-free).
  template <class T> std::vector<T> vec(const std::string& name, size_t count) const {
    if (count > SIZE_MAX / sizeof(T)) refuse("tensor '" + name + "': element count overflows");
    const uint8_t* p = bytes(name, count * sizeof(T));
    std::vector<T> v(count);
    if (count) memcpy(v.data(), p, count * sizeof(T));
    return v;
  }
  // A tensor's element count as stored: 4-byte elements for "<f4", else 2-byte (f16 / bf16).
  size_t elem_bytes(const std::string& name) const { return info(name).dtype == "<f4" ? 4 : 2; }
  int64_t dim0(const std::string& name) const {
    const Entry& e = info(name);
    if (e.shape.empty()) refuse("tensor '" + name + "' has no shape");
    return e.shape[0];
  }

  // Bytes of a 4-bit g128 / 5-bit g64 GPU-tiled linear [N, K] and its f16 scales.
  static size_t nf4_pay(size_t N, size_t K) { return N * K / 2; }
  static size_t nf4_sc(size_t N, size_t K) { return N * (K / 128) * 2; }
  static size_t nf5_pay(size_t N, size_t K) { return N * K * 5 / 8; }
  static size_t nf5_sc(size_t N, size_t K) { return N * (K / 64) * 2; }
  // Bytes of one expert's trellis payload: N / 32 row blocks x (K / 576) streams, a stream 32 lanes x 144 r-bit
  // symbols (576 r bytes; the kernels' 9 * 64 * r).
  static size_t trellis_bytes(size_t N, size_t K, uint32_t r) { return N / 32 * (K / kStreamVals) * (size_t)kStreamVals * r; }
  static std::string layer_tag(int l) {
    char b[8];
    snprintf(b, sizeof b, "L%02d", l);
    return b;
  }

 private:
  static int ival(const json::Value& v, const char* what) {
    if (v.type != json::Value::Num) throw std::runtime_error(std::string(what) + " is not a number");
    return v.i();
  }
  void read_dims() {
    const json::Value& c = config.has("text_config") ? config["text_config"] : config;
    if (c.type != json::Value::Obj) refuse("config.text_config is not an object");
    Dims& d = dims;
    auto gi = [&](const char* k, int& v) { if (c.has(k)) v = ival(c[k], k); };
    gi("hidden_size", d.D); gi("num_hidden_layers", d.L); gi("num_attention_heads", d.H); gi("num_key_value_heads", d.Hkv);
    gi("head_dim", d.Dh); gi("vocab_size", d.V); gi("unpadded_vocab_size", d.Vu); gi("d_rel", d.Dr);
    gi("rel_extent", d.rel_extent); gi("sliding_window_size", d.window); gi("n_routed_experts", d.E);
    gi("num_experts_per_tok", d.K); gi("intermediate_size", d.I); gi("sconv_kernel_size", d.conv);
    gi("n_layers_per_attn_res_block", d.block);
    if (c.has("loop_config")) {
      const json::Value& l = c["loop_config"];
      if (l.type != json::Value::Obj) refuse("config loop_config is not an object");
      auto gl = [&](const char* k, int& v) { if (l.has(k)) v = ival(l[k], k); };
      gl("core_start", d.core_start); gl("core_end", d.core_end); gl("num_passes", d.passes); gl("gate_rank", d.rank);
    }
    auto pin = [&](const char* k, int v, int want) {
      if (v != want) refuse(std::string("config ") + k + " = " + std::to_string(v) + ": the FV51 kernels need " + std::to_string(want));
    };
    pin("hidden_size", d.D, 2304); pin("intermediate_size", d.I, 1152); pin("num_attention_heads", d.H, 24);
    pin("head_dim", d.Dh, 128); pin("num_key_value_heads", d.Hkv, 8); pin("d_rel", d.Dr, 16);
    pin("sconv_kernel_size", d.conv, 4);
    auto range = [&](const char* k, int v, int lo, int hi) {
      if (v < lo || v > hi) refuse(std::string("config ") + k + " = " + std::to_string(v) + " is outside [" + std::to_string(lo) + ", " + std::to_string(hi) + "]");
    };
    range("num_hidden_layers", d.L, 1, 64);
    range("core_start", d.core_start, 0, d.L);
    range("core_end", d.core_end, d.core_start, d.L);
    range("num_passes", d.passes, 1, 8);
    range("gate_rank", d.rank, 1, 1024);
    range("n_layers_per_attn_res_block", d.block, 1, d.L);
    range("n_routed_experts", d.E, 1, 1024);
    range("num_experts_per_tok", d.K, 1, std::min(d.E, 32));
    range("unpadded_vocab_size", d.Vu, 32, 1 << 20);
    range("vocab_size", d.V, d.Vu, 1 << 20);
    range("rel_extent", d.rel_extent, 1, 1 << 16);
    range("sliding_window_size", d.window, 1, 1 << 20);
    d.global.assign(d.L, true);
    if (c.has("local_layer_ids")) {
      const json::Value& ids = c["local_layer_ids"];
      if (ids.type != json::Value::Arr) refuse("config local_layer_ids is not an array");
      for (auto& v : ids.a) {
        const int l = ival(v, "local_layer_ids[]");
        range("local_layer_ids[]", l, 0, d.L - 1);
        d.global[l] = false;
      }
    } else {
      for (int i = 0; i < d.L; i++) d.global[i] = (i + 1) % 6 == 0;
    }
  }
  void read_table(size_t data_start) {
    const json::Value& ents = header["entries"];
    if (ents.type != json::Value::Arr) refuse("header has no entries array");
    if (ents.a.size() > kMaxEntries) refuse("too many entries");
    for (auto& ev : ents.a) {
      if (ev.type != json::Value::Obj) refuse("an entry is not an object");
      const json::Value& nm = ev["name"];
      if (nm.type != json::Value::Str || nm.s.empty() || nm.s.size() > kMaxName) refuse("an entry has no valid name");
      if (ev["offset"].type != json::Value::Num || ev["nbytes"].type != json::Value::Num)
        refuse("entry '" + nm.s + "' has no numeric offset / nbytes");
      const uint64_t off = ev["offset"].u64(), nb = ev["nbytes"].u64();
      // Offsets count from the start of the file; the data must not overlap the magic, length or header.
      if (off < data_start || off > file_size || nb > file_size - off)
        refuse("entry '" + nm.s + "' (offset " + std::to_string(off) + ", " + std::to_string(nb) + " bytes) is outside the data");
      Entry e;
      e.offset = (size_t)off;
      e.nbytes = (size_t)nb;
      if (ev.has("dtype")) {
        if (ev["dtype"].type != json::Value::Str || ev["dtype"].s.size() > 16) refuse("entry '" + nm.s + "' has a bad dtype");
        e.dtype = ev["dtype"].s;
      }
      if (ev.has("shape")) {
        const json::Value& sh = ev["shape"];
        if (sh.type != json::Value::Arr || sh.a.size() > 8) refuse("entry '" + nm.s + "' has a bad shape");
        for (auto& s : sh.a) {
          if (s.type != json::Value::Num) refuse("entry '" + nm.s + "' has a bad shape");
          const int64_t v = s.i64();
          if (v < 0 || v > (int64_t)1 << 40) refuse("entry '" + nm.s + "' has a bad shape");
          e.shape.push_back(v);
        }
      }
      if (!entries.emplace(nm.s, std::move(e)).second) refuse("duplicate entry '" + nm.s + "'");
    }
  }
  void read_meta() {
    if (header.has("attn_bits")) {
      const json::Value& ab = header["attn_bits"];
      if (ab.type != json::Value::Obj) refuse("attn_bits is not an object");
      for (auto& kv : ab.o) {
        const int b = ival(kv.second, "attn_bits");
        if (b != 4 && b != 5) refuse("attn_bits[" + kv.first + "] = " + std::to_string(b) + " (4 or 5)");
        attn_bits[kv.first] = b;
      }
    }
    if (!header.has("head_meta")) refuse("header has no head_meta");
    const json::Value& hm = header["head_meta"];
    if (hm.type != json::Value::Obj) refuse("head_meta is not an object");
    head_n4 = ival(hm["n4"], "head_meta.n4");
    head_n3 = ival(hm["n3"], "head_meta.n3");
    head_nt = ival(hm["nt"], "head_meta.nt");
    head_n0 = ival(hm["n0"], "head_meta.n0");
    if (header.has("embed_meta") && header["embed_meta"].has("tail_r")) embed_tail_r = ival(header["embed_meta"]["tail_r"], "embed_meta.tail_r");
    if (embed_tail_r < 4 || embed_tail_r > 8) refuse("embed_meta.tail_r = " + std::to_string(embed_tail_r) + " (4..8)");
  }
  // Byte sizes of everything the loader (models/inkling/model.h, load_fv51 / fv_decode_unembed_row) and the kernels
  // read, and the table contents that become indices.
  void check_layout() const {
    const Dims& d = dims;
    const size_t D = d.D, I = d.I, H = d.H, Vu = d.Vu, E = d.E, qcols = (size_t)d.H * d.Dh, kvC = (size_t)d.Hkv * d.Dh;
    const size_t rotQ = kRotB * kRotB * 4, rotOQ = kRotOB * kRotOB * 4;
    // Head: four row tiers that partition the vocabulary, a permutation onto it, and the payload of each tier.
    {
      const int64_t n4 = head_n4, n3 = head_n3, nt = head_nt, n0 = head_n0;
      if (n4 < 0 || n3 < 0 || nt < 0 || n0 < 0 || n4 % 32 || n3 % 32 || nt % 32 || n4 + n3 + nt + n0 != (int64_t)Vu)
        refuse("head_meta tiers (n4 " + std::to_string(n4) + ", n3 " + std::to_string(n3) + ", nt " + std::to_string(nt) +
               ", n0 " + std::to_string(n0) + ") must be multiples of 32 (n0 excepted) summing to the vocabulary " + std::to_string(Vu));
      bytes("head.t0_w", (size_t)n0 * D * 2);
      bytes("head.t1_pay", nf4_pay(n4, D));
      bytes("head.t1_sc", nf4_sc(n4, D));
      bytes("head.t2_pay", (size_t)n3 * D * 3 / 8);
      bytes("head.t2_sc", (size_t)n3 * (D / 128) * 2);
      bytes("head.t3_pay", (size_t)nt / 32 * 4 * 9 * 512);
      bytes("head.t3_al", (size_t)nt * 2);
      bytes("head.Q", rotQ);
      bytes("head.sg", D * 4);
      const std::vector<uint32_t> inv = vec<uint32_t>("head.inv_perm", Vu);
      std::vector<uint8_t> seen(Vu, 0);
      for (size_t t = 0; t < Vu; t++) {
        if (inv[t] >= Vu || seen[inv[t]]) refuse("head.inv_perm is not a permutation of the vocabulary");
        seen[inv[t]] = 1;
      }
    }
    // Embedding: per token a tier (0 nf4, 1 nf3, 2 trellis tail, 3 f32) and a row inside that tier's tables.
    {
      const int r = embed_tail_r;
      const size_t rows[4] = {
          std::min(info("embed.q4_q").nbytes / (D / 2), info("embed.q4_sc").nbytes / ((D / 128) * 2)),
          std::min(info("embed.q3_q").nbytes / (D * 3 / 8), info("embed.q3_sc").nbytes / ((D / 128) * 2)),
          std::min(info("embed.tail_p").nbytes / ((size_t)4 * 18 * r), info("embed.tail_al").nbytes / 2),
          info("embed.t0_w").nbytes / (D * 4)};
      const std::vector<uint8_t> tier = vec<uint8_t>("embed.tier_of_tok", Vu);
      const std::vector<uint32_t> row = vec<uint32_t>("embed.row_of_tok", Vu);
      for (size_t t = 0; t < Vu; t++)
        if (tier[t] > 3 || row[t] >= rows[tier[t]])
          refuse("embed: token " + std::to_string(t) + " names tier " + std::to_string(tier[t]) + " row " + std::to_string(row[t]) +
                 ", outside its table");
      bytes("embed.Q", rotQ);
      bytes("embed.sg", D * 4);
    }
    bytes("vocab_lut_i8", 1024 * 4);
    bytes("exp_cb128k", 16384 * 4 * 2);
    bytes("router_bias", (size_t)d.L * E * 4);
    auto b16 = [&](const std::string& n, size_t count) { bytes(n, count * elem_bytes(n)); };
    b16("side.embed_tokens.embed_norm.weight", D);
    b16("side.norm.weight", D);
    bytes("side.final_input.query", D * 4);
    bytes("side.message_input.query", (size_t)d.nloop() * 4 * D * 4);
    for (int l = 0; l < d.L; l++) {
      const std::string Lx = layer_tag(l), sp = "side.layers." + std::to_string(l) + ".";
      const bool global = d.global[l], loop = l >= d.core_start && l < d.core_end;
      if (l > 0) bytes(sp + "attention_input.query", (global ? 3 : 1) * D * 4);
      bytes(sp + "mlp_input.query", D * 4);
      if (global) {
        b16(sp + "q_input_layernorm.weight", D);
        b16(sp + "k_input_layernorm.weight", D);
        b16(sp + "v_input_layernorm.weight", D);
      } else {
        b16(sp + "input_layernorm.weight", D);
      }
      b16(sp + "post_attention_layernorm.weight", D);
      bytes(Lx + ".Q.attn_in", rotQ); bytes(Lx + ".sg.attn_in", D * 4);
      bytes(Lx + ".Q.o_in", rotOQ); bytes(Lx + ".sg.o_in", qcols * 4);
      bytes(Lx + ".Q.gu", rotQ); bytes(Lx + ".sg.gu", D * 4);
      bytes(Lx + ".Q.dn", rotQ); bytes(Lx + ".sg.dn", I * 4);
      auto nf4 = [&](const std::string& n, size_t N, size_t K) { bytes(n + ".pay", nf4_pay(N, K)); bytes(n + ".sc", nf4_sc(N, K)); };
      nf4(Lx + ".attn.q", qcols, D);
      nf4(Lx + ".attn.og", qcols, D);
      nf4(Lx + ".attn.rel", H * d.Dr, D);
      nf4(Lx + ".attn.o", D, qcols);
      for (const char* kv : {"k", "v"}) {
        auto it = attn_bits.find(Lx + "." + kv);
        const int bits = it == attn_bits.end() ? 4 : it->second;
        const std::string n = Lx + ".attn." + kv;
        if (bits == 5) { bytes(n + ".pay", nf5_pay(kvC, D)); bytes(n + ".sc", nf5_sc(kvC, D)); }
        else nf4(n, kvC, D);
      }
      if (has(Lx + ".attn.q.eora_A")) { bytes(Lx + ".attn.q.eora_A", qcols * kEoraRank * 2); bytes(Lx + ".attn.q.eora_B", kEoraRank * D * 2); }
      if (has(Lx + ".attn.o.eora_A")) { bytes(Lx + ".attn.o.eora_A", D * kEoraRank * 2); bytes(Lx + ".attn.o.eora_B", kEoraRank * qcols * 2); }
      b16(sp + "self_attn.sink_proj.weight", H * D);
      if (global) {
        const int64_t ndyn = dim0(sp + "self_attn.k_proj.sconv.weight_proj.weight");
        if (ndyn < 1 || ndyn > kMaxDyn) refuse("layer " + std::to_string(l) + ": " + std::to_string(ndyn) + " dynamic conv rows (1.." + std::to_string(kMaxDyn) + ")");
        b16(sp + "self_attn.k_proj.sconv.weight_proj.weight", (size_t)ndyn * D);
        b16(sp + "self_attn.v_proj.sconv.weight_proj.weight", (size_t)ndyn * D);
        bytes(sp + "self_attn.k_proj.sconv.static_weight", (size_t)d.conv * kvC * 4);
        bytes(sp + "self_attn.v_proj.sconv.static_weight", (size_t)d.conv * kvC * 4);
      } else {
        bytes(sp + "self_attn.k_proj.sconv.conv1d.weight", kvC * d.conv * 4);
        bytes(sp + "self_attn.v_proj.sconv.conv1d.weight", kvC * d.conv * 4);
      }
      b16(sp + "self_attn.q_proj.norm.scale", qcols);
      b16(sp + "self_attn.relative_position_bias.norm.scale", H * d.Dr);
      bytes(sp + "self_attn.relative_position_bias.proj", (size_t)d.Dr * d.rel_extent * 4);  // read as f32 by the loader
      bytes(sp + "post_attention_convolution.conv1d.weight", D * d.conv * 4);
      bytes(sp + "post_mlp_convolution.conv1d.weight", D * d.conv * 4);
      b16(sp + "mlp.gate.weight", E * D);
      // Experts: per expert {gu bits, dn bits, gu offset, dn offset} (uint32 x 4); each expert's payload in bounds.
      {
        const std::vector<uint32_t> meta = vec<uint32_t>(Lx + ".moe.meta", E * 4);
        const size_t gu_n = info(Lx + ".moe.gu_pay").nbytes, dn_n = info(Lx + ".moe.dn_pay").nbytes;
        for (size_t e = 0; e < E; e++) {
          const uint32_t rg = meta[e * 4 + 0], rd = meta[e * 4 + 1], og = meta[e * 4 + 2], od = meta[e * 4 + 3];
          if (rg < 4 || rg > 8 || rd < 4 || rd > 8) refuse(Lx + " expert " + std::to_string(e) + ": bit widths must be 4..8");
          const size_t bg = trellis_bytes(2 * I, D, rg), bd = trellis_bytes(D, I, rd);
          if (og > gu_n || bg > gu_n - og || od > dn_n || bd > dn_n - od)
            refuse(Lx + " expert " + std::to_string(e) + ": payload outside its tensor");
        }
        bytes(Lx + ".moe.gu_al", E * 2 * I * 2);
        bytes(Lx + ".moe.dn_al", E * D * 2);
      }
      if (loop)
        for (const char* gname : {"q_message_gate", "k_message_gate", "v_message_gate", "mlp_message_gate"}) {
          const std::string gp = sp + gname;
          b16(gp + ".down_proj.weight", (size_t)d.rank * 2 * D);
          b16(gp + ".forget_gate_proj.weight", D * d.rank);
          b16(gp + ".message_gate_proj.weight", D * d.rank);
        }
    }
  }
};

}  // namespace fv51

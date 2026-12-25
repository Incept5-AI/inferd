// Fermion FV51MAC1 container reader and dequantizer (Neutrino-2 / Inkling-2-Mini, Apache-2.0).
// Reads a FV51MAC1 .weights file (or a directory containing one) directly into Inkling's native
// bf16 linears/embed/head and MXFP8 routed experts (lossless wrt the sub-2-bit source weights).
#pragma once

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#include <vector>
#include "../core/json.h"

namespace fv51 {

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

// Half <-> float helpers (IEEE 754 binary16, round-to-nearest-even via __fp16 on arm64).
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

// Encode float -> OCP FP8 E4M3FN (finite codes only, max 448.0, no NaN 0x7F/0xFF).
static inline uint8_t f32_to_e4m3(float x) {
  uint32_t u;
  memcpy(&u, &x, 4);
  uint8_t sign = (u >> 24) & 0x80u;
  float ax = std::fabs(x);
  if (ax >= 448.f) return sign | 0x7Eu;  // clamp to max finite 448.0
  if (ax < 0.0009765625f) return sign;  // < 2^-10 -> rounds to 0 (smallest subnormal is 2^-9)
  if (ax < 0.015625f) {                 // subnormal: < 2^-6, step 2^-9
    int m = (int)std::lrintf(ax * 512.f);
    if (m <= 0) return sign;
    if (m >= 8) return sign | 0x08u;    // 2^-6 = exp 1, mant 0
    return sign | (uint8_t)m;
  }
  // Normal: exp in [1..15], bias 7 -> f32 exp - 120
  uint32_t au = u & 0x7FFFFFFFu;
  int e = (int)(au >> 23) - 120;
  uint32_t frac = au & 0x7FFFFFu;
  // Round 23-bit mantissa to 3 bits (round-to-nearest-even)
  uint32_t m = frac >> 20;
  uint32_t rem = frac & 0xFFFFFu;
  if (rem > 0x80000u || (rem == 0x80000u && (m & 1u))) {
    m++;
    if (m == 8u) { m = 0; e++; }
  }
  if (e >= 15 && m >= 7) return sign | 0x7Eu;  // avoid NaN (exp=15, m=7)
  if (e > 15) return sign | 0x7Eu;
  return sign | (uint8_t)((e << 3) | m);
}

// Quantize a row of K floats (K % 32 == 0) into OCP MXFP8: w[K] (F8_E4M3) + s[K/32] (E8M0).
static inline void quant_row_mxfp8(const float* src, int K, uint8_t* w_dst, uint8_t* s_dst) {
  const int G = K / 32;
  for (int g = 0; g < G; g++) {
    const float* x = src + g * 32;
    float amax = 0.f;
    for (int i = 0; i < 32; i++) amax = std::max(amax, std::fabs(x[i]));
    if (amax == 0.f) {
      s_dst[g] = 0;
      memset(w_dst + g * 32, 0, 32);
      continue;
    }
    // Choose E8M0 exponent e so that amax / 2^(e - 127) <= 448.0f
    // i.e. 2^(e - 127) >= amax / 448.0f -> e = ceil(log2(amax / 448.0f)) + 127
    float ratio = amax * (1.f / 448.f);
    int exp2 = 0;
    float mant = std::frexp(ratio, &exp2);  // ratio = mant * 2^exp2, mant in [0.5, 1.0)
    // If mant == 0.5, log2(ratio) = exp2 - 1 (exact power of 2); else ceil(log2(ratio)) = exp2.
    int e = (mant == 0.5f ? exp2 - 1 : exp2) + 127;
    if (e < 1) e = 1;
    if (e > 254) e = 254;
    s_dst[g] = (uint8_t)e;
    uint32_t inv_bits = (uint32_t)(254 - e) << 23;  // 2^(127 - e)
    float inv_scale;
    memcpy(&inv_scale, &inv_bits, 4);
    uint8_t* wd = w_dst + g * 32;
    for (int i = 0; i < 32; i++) wd[i] = f32_to_e4m3(x[i] * inv_scale);
  }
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
static inline void init_nf5(float out[32]) {
  static constexpr uint16_t kBits[32] = {
      0xC286, 0xC162, 0xC0A3, 0xC00F, 0xBF27, 0xBE4F, 0xBD8D, 0xBCDA,
      0xBC33, 0xBB2A, 0xB9FC, 0xB8D8, 0xB77A, 0xB54F, 0xB259, 0xAC39,
      0x2C39, 0x3259, 0x354F, 0x377A, 0x38D8, 0x39FC, 0x3B2A, 0x3C33,
      0x3CDA, 0x3D8D, 0x3E4F, 0x3F27, 0x400F, 0x40A3, 0x4162, 0x4286,
  };
  for (int i = 0; i < 32; i++) out[i] = f16_to_f32(kBits[i]);
}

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

// Helper: extract 16-bit trellis indices from a single GPU-tiled stream (9 steps x 32 lanes x 16 symbols/step = 144 4-vecs).
static inline void decode_hyb_stream_lane(const uint8_t* sbuf, int r, int lane, const float* cb64, float alpha, float* out) {
  const int step_bytes = 64 * r;
  // Reconstruct 144 symbols of r bits each (MSB-first within each step's words).
  // For any r in {4,5,6,7,8}, 16 symbols = 16*r bits <= 128 bits.
  uint8_t sym[144 + 4];
  const uint32_t mask = (1u << r) - 1u;
  const int pad = (r + 15) / r;  // 4,4,3,3,2 for r=4,5,6,7,8
  for (int step = 0; step < 9; step++) {
    const uint8_t* sb = sbuf + step * step_bytes;
    __uint128_t chunk = 0;
    if (r == 4) {
      uint32_t w0, w1;
      memcpy(&w0, sb + lane * 8, 4);
      memcpy(&w1, sb + lane * 8 + 4, 4);
      chunk = ((__uint128_t)w0 << 32) | w1;
    } else if (r == 5) {
      uint32_t w0, w1; uint16_t w2;
      memcpy(&w0, sb + lane * 8, 4);
      memcpy(&w1, sb + lane * 8 + 4, 4);
      memcpy(&w2, sb + 256 + lane * 2, 2);
      chunk = ((__uint128_t)w0 << 48) | ((__uint128_t)w1 << 16) | w2;
    } else if (r == 6) {
      uint32_t w0, w1, w2;
      memcpy(&w0, sb + lane * 8, 4);
      memcpy(&w1, sb + lane * 8 + 4, 4);
      memcpy(&w2, sb + 256 + lane * 4, 4);
      chunk = ((__uint128_t)w0 << 64) | ((__uint128_t)w1 << 32) | w2;
    } else if (r == 7) {
      uint32_t w0, w1, w2; uint16_t w3;
      memcpy(&w0, sb + lane * 8, 4);
      memcpy(&w1, sb + lane * 8 + 4, 4);
      memcpy(&w2, sb + 256 + lane * 4, 4);
      memcpy(&w3, sb + 384 + lane * 2, 2);
      chunk = ((__uint128_t)w0 << 80) | ((__uint128_t)w1 << 48) | ((__uint128_t)w2 << 16) | w3;
    } else {  // r == 8
      uint32_t w0, w1, w2, w3;
      memcpy(&w0, sb + lane * 16, 4);
      memcpy(&w1, sb + lane * 16 + 4, 4);
      memcpy(&w2, sb + lane * 16 + 8, 4);
      memcpy(&w3, sb + lane * 16 + 12, 4);
      chunk = ((__uint128_t)w0 << 96) | ((__uint128_t)w1 << 64) | ((__uint128_t)w2 << 32) | w3;
    }
    for (int k = 0; k < 16; k++) {
      int sh = (15 - k) * r;
      sym[pad + step * 16 + k] = (uint8_t)((chunk >> sh) & mask);
    }
  }
  // Tail-biting circular wrap
  for (int j = 0; j < pad; j++) sym[j] = sym[144 + j];
  for (int t = 0; t < 144; t++) {
    uint32_t st = 0;
    for (int j = 1; j <= pad; j++) st = (st << r) | sym[t + j];
    const float* v = cb64 + (st & 0xFFFFu) * 4;
    out[t * 4 + 0] = v[0] * alpha;
    out[t * 4 + 1] = v[1] * alpha;
    out[t * 4 + 2] = v[2] * alpha;
    out[t * 4 + 3] = v[3] * alpha;
  }
}

struct Pack {
  std::string path;
  int fd = -1;
  size_t file_size = 0;
  const uint8_t* base = nullptr;
  json::Value header;
  json::Value config;
  std::unordered_map<std::string, Entry> entries;
  std::unordered_map<std::string, int> attn_bits;
  int head_n4 = 0, head_n3 = 0, head_nt = 0, head_n0 = 0;
  int embed_tail_r = 7;
  float nf5[32] = {};
  std::vector<float> cb_exp;
  std::vector<float> cb_vocab;

  explicit Pack(const std::string& weights_path) : path(weights_path) {
    fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) { fprintf(stderr, "fv51: cannot open %s\n", path.c_str()); exit(1); }
    struct stat st {};
    if (::fstat(fd, &st) != 0 || st.st_size < 16) { fprintf(stderr, "fv51: invalid file %s\n", path.c_str()); exit(1); }
    file_size = (size_t)st.st_size;
    void* p = ::mmap(nullptr, file_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (p == MAP_FAILED) { fprintf(stderr, "fv51: mmap failed for %s\n", path.c_str()); exit(1); }
    base = (const uint8_t*)p;
    if (memcmp(base, "FV51MAC1", 8) != 0) { fprintf(stderr, "fv51: bad magic in %s\n", path.c_str()); exit(1); }
    uint64_t hdr_len = 0;
    memcpy(&hdr_len, base + 8, 8);
    if (16 + hdr_len > file_size) { fprintf(stderr, "fv51: truncated header in %s\n", path.c_str()); exit(1); }
    std::string hdr_str((const char*)(base + 16), (size_t)hdr_len);
    header = json::parse(hdr_str);
    config = header["config"];
    if (header.has("attn_bits")) {
      for (auto& kv : header["attn_bits"].o) attn_bits[kv.first] = (int)kv.second.n;
    }
    if (header.has("head_meta")) {
      auto& hm = header["head_meta"];
      head_n4 = (int)hm["n4"].n;
      head_n3 = (int)hm["n3"].n;
      head_nt = (int)hm["nt"].n;
      head_n0 = (int)hm["n0"].n;
    }
    if (header.has("embed_meta") && header["embed_meta"].has("tail_r")) {
      embed_tail_r = (int)header["embed_meta"]["tail_r"].n;
    }
    for (auto& ev : header["entries"].a) {
      Entry e;
      e.offset = (size_t)ev["offset"].n;
      e.nbytes = (size_t)ev["nbytes"].n;
      e.dtype = ev["dtype"].s;
      for (auto& s : ev["shape"].a) e.shape.push_back((int64_t)s.n);
      entries[ev["name"].s] = std::move(e);
    }
    init_nf5(nf5);
    cb_exp = build_cb64(ptr<int8_t>("exp_lut_i8"));
    cb_vocab = build_cb64(ptr<int8_t>("vocab_lut_i8"));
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
    if (it == entries.end()) { fprintf(stderr, "fv51: missing tensor '%s'\n", name.c_str()); exit(1); }
    return it->second;
  }
  template <class T> const T* ptr(const std::string& name) const {
    return (const T*)(base + info(name).offset);
  }

  // Decode a 4-bit g128 GPU-tiled linear [N, K] into unrotated f32 [N, K].
  // pay: [N/32, K/32, 32, 16] bytes; sc: [N/32, K/128, 32] f16.
  void decode_nf4_g128(const std::string& pay_name, const std::string& sc_name, int N, int K,
                       int B, int M, const float* Q, const float* sg, float* dst) const {
    const uint8_t* pay = ptr<uint8_t>(pay_name);
    const uint16_t* sc = ptr<uint16_t>(sc_name);
    const int nblk = N / 32, ksteps = K / 32, ng = K / 128;
    std::vector<float> tmp(K);
    for (int blk = 0; blk < nblk; blk++) {
      const uint8_t* pb = pay + (size_t)blk * ksteps * 32 * 16;
      const uint16_t* sb = sc + (size_t)blk * ng * 32;
      for (int lane = 0; lane < 32; lane++) {
        for (int ks = 0; ks < ksteps; ks++) {
          const int g = ks / 4;
          const float scale = f16_to_f32(sb[g * 32 + lane]);
          const uint8_t* p = pb + ((size_t)ks * 32 + lane) * 16;
          float* t = tmp.data() + ks * 32;
          for (int i = 0; i < 16; i++) {
            uint8_t b = p[i];
            t[2 * i + 0] = kNF4[b & 0xFu] * scale;
            t[2 * i + 1] = kNF4[(b >> 4) & 0xFu] * scale;
          }
        }
        unrot_row(tmp.data(), dst + (size_t)(blk * 32 + lane) * K, B, M, Q, sg);
      }
    }
  }

  // Decode a 5-bit g64 GPU-tiled linear [N, K] into unrotated f32 [N, K].
  // pay: [N/32, K/64, 1280] bytes; sc: [N/32, K/64, 32] f16.
  void decode_nf5_g64(const std::string& pay_name, const std::string& sc_name, int N, int K,
                      int B, int M, const float* Q, const float* sg, float* dst) const {
    const uint8_t* pay = ptr<uint8_t>(pay_name);
    const uint16_t* sc = ptr<uint16_t>(sc_name);
    const int nblk = N / 32, ng = K / 64;
    std::vector<float> tmp(K);
    for (int blk = 0; blk < nblk; blk++) {
      const uint8_t* pb = pay + (size_t)blk * ng * 1280;
      const uint16_t* sb = sc + (size_t)blk * ng * 32;
      for (int lane = 0; lane < 32; lane++) {
        for (int g = 0; g < ng; g++) {
          const float scale = f16_to_f32(sb[g * 32 + lane]);
          const uint8_t* pg = pb + (size_t)g * 1280;
          const uint8_t* lo_a = pg + lane * 16;
          const uint8_t* lo_b = pg + 512 + lane * 16;
          const uint8_t* hi = pg + 1024 + lane * 8;
          float* t = tmp.data() + g * 64;
          for (int i = 0; i < 16; i++) {
            uint8_t b = lo_a[i];
            int idx0 = 2 * i, idx1 = 2 * i + 1;
            int h0 = (hi[idx0 >> 3] >> (idx0 & 7)) & 1;
            int h1 = (hi[idx1 >> 3] >> (idx1 & 7)) & 1;
            t[idx0] = nf5[(b & 0xFu) | (h0 << 4)] * scale;
            t[idx1] = nf5[((b >> 4) & 0xFu) | (h1 << 4)] * scale;
          }
          for (int i = 0; i < 16; i++) {
            uint8_t b = lo_b[i];
            int idx0 = 32 + 2 * i, idx1 = 32 + 2 * i + 1;
            int h0 = (hi[idx0 >> 3] >> (idx0 & 7)) & 1;
            int h1 = (hi[idx1 >> 3] >> (idx1 & 7)) & 1;
            t[idx0] = nf5[(b & 0xFu) | (h0 << 4)] * scale;
            t[idx1] = nf5[((b >> 4) & 0xFu) | (h1 << 4)] * scale;
          }
        }
        unrot_row(tmp.data(), dst + (size_t)(blk * 32 + lane) * K, B, M, Q, sg);
      }
    }
  }

  // Add unrotated EoRA adapter (A [N, R] f16 @ B [R, K] f16) into dst [N, K] f32.
  void add_eora(const std::string& a_name, const std::string& b_name, int N, int K, float* dst) const {
    if (!has(a_name)) return;
    const auto& ea = info(a_name);
    const int R = (int)ea.shape[1];
    const uint16_t* A = ptr<uint16_t>(a_name);
    const uint16_t* B = ptr<uint16_t>(b_name);
    std::vector<float> Bf((size_t)R * K);
    for (size_t i = 0; i < Bf.size(); i++) Bf[i] = f16_to_f32(B[i]);
    for (int n = 0; n < N; n++) {
      float* dn = dst + (size_t)n * K;
      for (int r = 0; r < R; r++) {
        float a = f16_to_f32(A[(size_t)n * R + r]);
        const float* br = Bf.data() + (size_t)r * K;
        for (int k = 0; k < K; k++) dn[k] += a * br[k];
      }
    }
  }
};

}  // namespace fv51

// HashedEmbedding: the host half of Hy4-flash's Engram layer (HYV4FlashEngramLayer up to the concatenated, normalised
// lookups), a `Derived` cache kind in refactor/01-model-runtime.md §2.2: nothing is stored per sequence beyond its last
// max_ngram - 1 token ids. Backend-neutral (host code; the table is mmapped and read row by row).
//
// Per row (token t at position p, previous tokens t1, t2; positions before 0 read as the pad id):
//   c = lookup_table[id] (ids >= the table read as pad); m_k = c_k * mult_k (int64, odd multipliers drawn from
//   numpy.random.default_rng(seed + 10007 * layer_id), layer_id 1-based, bounded by the compressed vocab max + 1);
//   n-gram n = 2, 3: h = m_0 ^ ... ^ m_{n-1}; head j of order n: row = h % prime_j + offset_j (n-gram-major heads);
//   e = dequant(row) (affine 4-bit group 32, as mx.dequantize: bf16 result); per head of 96: fp8 e4m3 round trip
//   scaled by amax / 448 (x + (q - x) in fp32, as the reference's straight-through form); RMSNorm (eps FLT_EPSILON,
//   torch nn.RMSNorm's default for fp32) times the head's weight; 16 heads concatenated -> [1536] f32.
#pragma once
#include <sys/mman.h>
#include <dispatch/dispatch.h>
#include <cfloat>
#include <cstdint>
#include <string>
#include <vector>
#include "base.h"

namespace ops {

// numpy's Generator(PCG64(SeedSequence(seed))).integers(0, high, size=n, dtype=int64), reproduced bit for bit
// (numpy/random/bit_generator.pyx SeedSequence, pcg64.h, distributions.c bounded_lemire_uint64). Checked against
// numpy in tools/hy4_test.mm `mult`.
struct NumpyPcg64 {
  using u128 = unsigned __int128;
  u128 state = 0, inc = 0;
  static constexpr uint32_t INIT_A = 0x43b0d7e5, MULT_A = 0x931e8875, INIT_B = 0x8b51f9dd, MULT_B = 0x58f38ded,
                            MIX_MULT_L = 0xca01f9dd, MIX_MULT_R = 0x4973f715;
  explicit NumpyPcg64(uint64_t seed) {
    std::vector<uint32_t> ent;
    if (seed == 0) ent.push_back(0);
    while (seed) { ent.push_back((uint32_t)seed); seed >>= 32; }
    uint32_t pool[4];
    uint32_t hc = INIT_A;
    auto hashmix = [&](uint32_t v) {
      v ^= hc;
      hc *= MULT_A;
      v *= hc;
      v ^= v >> 16;
      return v;
    };
    auto mix = [](uint32_t x, uint32_t y) {
      uint32_t r = MIX_MULT_L * x - MIX_MULT_R * y;
      return r ^ (r >> 16);
    };
    for (int i = 0; i < 4; i++) pool[i] = hashmix(i < (int)ent.size() ? ent[i] : 0);
    for (int s = 0; s < 4; s++)
      for (int d = 0; d < 4; d++)
        if (s != d) pool[d] = mix(pool[d], hashmix(pool[s]));
    for (size_t s = 4; s < ent.size(); s++)
      for (int d = 0; d < 4; d++) pool[d] = mix(pool[d], hashmix(ent[s]));
    // generate_state(4, uint64): 8 u32 words from the pool cycled, paired little-endian.
    uint32_t w[8];
    uint32_t hb = INIT_B;
    for (int i = 0; i < 8; i++) {
      uint32_t v = pool[i % 4];
      v ^= hb;
      hb *= MULT_B;
      v *= hb;
      v ^= v >> 16;
      w[i] = v;
    }
    uint64_t s64[4];
    for (int i = 0; i < 4; i++) s64[i] = (uint64_t)w[2 * i] | ((uint64_t)w[2 * i + 1] << 32);
    const u128 initstate = ((u128)s64[0] << 64) | s64[1], initseq = ((u128)s64[2] << 64) | s64[3];
    state = 0;
    inc = (initseq << 1) | 1;
    step();
    state += initstate;
    step();
  }
  void step() {
    static const u128 MUL = ((u128)2549297995355413924ULL << 64) | 4865540595714422341ULL;
    state = state * MUL + inc;
  }
  uint64_t next64() {
    step();
    const uint64_t hi = (uint64_t)(state >> 64), lo = (uint64_t)state;
    const unsigned rot = (unsigned)(state >> 122);
    const uint64_t v = hi ^ lo;
    return (v >> rot) | (v << ((64 - rot) & 63));
  }
  // integers(0, high) for a 64-bit range above 2^32 (bounded_lemire_uint64 with rng = high - 1).
  uint64_t bounded(uint64_t high) {
    const uint64_t rng = high - 1, excl = high;
    u128 m = (u128)next64() * excl;
    uint64_t left = (uint64_t)m;
    if (left < excl) {
      const uint64_t thr = (UINT64_MAX - rng) % excl;
      while (left < thr) {
        m = (u128)next64() * excl;
        left = (uint64_t)m;
      }
    }
    return (uint64_t)(m >> 64);
  }
};

inline std::vector<int64_t> engram_multipliers(int seed, int layer_id, int64_t compressed_vocab, int n) {
  const int64_t half = std::max<int64_t>(1, INT64_MAX / compressed_vocab / 2);
  if ((uint64_t)half - 1 <= 0xFFFFFFFFull) { fprintf(stderr, "engram: multiplier bound below 2^32 not implemented\n"); exit(1); }
  NumpyPcg64 g((uint64_t)seed + 10007ull * (uint64_t)layer_id);
  std::vector<int64_t> m(n);
  for (int i = 0; i < n; i++) m[i] = (int64_t)g.bounded((uint64_t)half) * 2 + 1;
  return m;
}

// fp8 e4m3fn (max 448, min normal 2^-6, subnormal step 2^-9), round to nearest even; |x| <= 448 on input.
inline float e4m3_round(float x) {
  const float a = fabsf(x);
  if (a == 0.f) return x;
  int e;
  frexpf(a, &e);  // a = f * 2^e, f in [0.5, 1): exponent of the leading bit is e - 1
  const int lead = std::max(e - 1, -6);
  const float q = ldexpf(1.f, lead - 3);
  return copysignf(rintf(a / q) * q, x);
}

struct EngramSpec {
  int layer_id = 0;          // 1-based config id
  int heads = 16, head_dim = 96, max_ngram = 3, per_ngram = 8;
  int pad_id = 120002, image_id = 120120, video_id = 120124;
  int seed = 0;
  bool fp8 = true;
  float eps = FLT_EPSILON;
};

class HashedEmbedding {
 public:
  EngramSpec sp;
  std::vector<int32_t> lt;      // lookup_table
  std::vector<int64_t> mult;    // hash multipliers [max_ngram]
  std::vector<int64_t> prime, off;  // per head
  std::vector<float> norm_w;    // [heads][head_dim]
  const uint8_t* wq = nullptr;  // mmapped rows: [rows][head_dim / 8] u32, scales / biases [rows][head_dim / 32] bf16
  const uint16_t *sc = nullptr, *bi = nullptr;
  int64_t rows = 0;
  int wbytes = 0, groups = 0;
  std::vector<std::pair<void*, size_t>> maps;

  HashedEmbedding(const Checkpoint& ck, const std::string& p, const EngramSpec& s, const std::vector<int64_t>& primes)
      : sp(s), prime(primes) {
    auto& ti = ck.info(p + "lookup_table");
    if (ti.dtype != "I32") ck.reject(p + "lookup_table", "expected I32");
    lt.resize(ti.nbytes / 4);
    ck.read_into(ti, lt.data(), ti.nbytes);
    int64_t vmax = 0;
    for (int32_t v : lt) vmax = std::max<int64_t>(vmax, v);
    mult = engram_multipliers(sp.seed, sp.layer_id, vmax + 1, sp.max_ngram);
    if ((int)prime.size() != sp.heads) { fprintf(stderr, "engram: %zu primes for %d heads\n", prime.size(), sp.heads); exit(1); }
    off.resize(sp.heads);
    int64_t o = 0;
    for (int j = 0; j < sp.heads; j++) { off[j] = o; o += prime[j]; }
    const std::string e = p + "multi_head_embedding.embedding";
    auto& w = ck.info(e + ".weight");
    rows = w.shape[0];
    if (rows != o) ck.reject(e + ".weight", "rows " + std::to_string(rows) + " != sum of head primes " + std::to_string(o));
    wbytes = (int)w.shape[1] * 4;
    groups = (int)ck.info(e + ".scales").shape[1];
    if (wbytes * 2 != sp.head_dim || groups * 32 != sp.head_dim) ck.reject(e + ".weight", "expected 4-bit group 32 rows of " + std::to_string(sp.head_dim));
    // HY_ENGRAM_RESIDENT=1: read the table into anonymous memory once (the same bytes; ~9.9 GiB a layer at 4-bit g32),
    // so no lookup ever waits on the disk; default: a read-only mapping (pages come in on first touch).
    static const bool resident = getenv("HY_ENGRAM_RESIDENT") && atoi(getenv("HY_ENGRAM_RESIDENT"));
    auto get = [&](const std::string& n) -> const void* { return resident ? load(ck, ck.info(n)) : map(ck.info(n)); };
    wq = (const uint8_t*)get(e + ".weight");
    sc = (const uint16_t*)get(e + ".scales");
    bi = (const uint16_t*)get(e + ".biases");
    norm_w.resize((size_t)sp.heads * sp.head_dim);
    for (int j = 0; j < sp.heads; j++) {
      auto f = read_f32(ck, p + "lookup_per_head_norms." + std::to_string(j) + ".weight");
      memcpy(&norm_w[(size_t)j * sp.head_dim], f.data(), sp.head_dim * 4);
    }
  }
  std::vector<void*> owned;
  ~HashedEmbedding() {
    for (auto& [a, n] : maps) munmap(a, n);
    for (void* p : owned) free(p);
  }
  const void* load(const Checkpoint& ck, const TensorInfo& ti) {
    void* p = nullptr;
    if (posix_memalign(&p, 16384, ti.nbytes) != 0) { perror("engram table"); exit(1); }
    ck.read_into(ti, p, ti.nbytes);  // the checkpoint's uncached aligned reads (1x)
    owned.push_back(p);
    return p;
  }
  // Read-only shared mapping of one tensor (page-aligned around its file range): resident pages are file cache, not
  // wired memory, as llama.cpp's lazily mapped table.
  const void* map(const TensorInfo& ti) {
    const size_t pg = (size_t)getpagesize(), a0 = ti.off / pg * pg, len = ti.off + ti.nbytes - a0;
    void* m = mmap(nullptr, len, PROT_READ, MAP_SHARED, ti.fd, (off_t)a0);
    if (m == MAP_FAILED) { perror("engram mmap"); exit(1); }
    maps.push_back({m, len});
    return (const char*)m + (ti.off - a0);
  }

  int compressed(int id) const {
    const int n = (int)lt.size();
    return id < n && id >= 0 ? lt[id] : lt[sp.pad_id];
  }
  bool masked(int id) const { return id == sp.pad_id || id == sp.image_id || id == sp.video_id; }

  // Fault in the pages of the rows the token at position p will read (weights, scales, biases), so a later lookup
  // finds them in the file cache: a step prefetches every Engram layer's rows while the GPU runs the layers before.
  int prefetch(const int* toks, int p) const {
    int64_t m[4];
    for (int k = 0; k < sp.max_ngram; k++) m[k] = (int64_t)compressed(p - k >= 0 ? toks[p - k] : sp.pad_id) * mult[k];
    int j = 0, sum = 0;
    for (int n = 2; n <= sp.max_ngram; n++) {
      int64_t h = m[0];
      for (int k = 1; k < n; k++) h ^= m[k];
      for (int i = 0; i < sp.per_ngram; i++, j++) {
        const int64_t r = (int64_t)((uint64_t)h % (uint64_t)prime[j]) + off[j];
        sum += *(volatile const uint8_t*)(wq + (size_t)r * wbytes) + *(volatile const uint8_t*)(wq + (size_t)r * wbytes + wbytes - 1);
        sum += *(volatile const uint16_t*)(sc + (size_t)r * groups) + *(volatile const uint16_t*)(bi + (size_t)r * groups);
      }
    }
    return sum;
  }
  // out [heads * head_dim] f32 for the token at position p of `toks` (toks[0..p] are the sequence's ids).
  void lookup(const int* toks, int p, float* out) const {
    int64_t m[4];
    for (int k = 0; k < sp.max_ngram; k++) {
      const int id = p - k >= 0 ? toks[p - k] : sp.pad_id;
      m[k] = (int64_t)compressed(id) * mult[k];
    }
    int j = 0;
    for (int n = 2; n <= sp.max_ngram; n++) {
      int64_t h = m[0];
      for (int k = 1; k < n; k++) h ^= m[k];
      for (int i = 0; i < sp.per_ngram; i++, j++) row(j, (uint64_t)h % (uint64_t)prime[j] + off[j], out + (size_t)j * sp.head_dim);
    }
  }

 private:
  void row(int head, int64_t r, float* o) const {
    const int D = sp.head_dim;
    const uint32_t* w = (const uint32_t*)(wq + (size_t)r * wbytes);
    float x[256];
    float amax = 0;
    for (int i = 0; i < D; i++) {
      const float s = bf16_to_f(sc[(size_t)r * groups + i / 32]), b = bf16_to_f(bi[(size_t)r * groups + i / 32]);
      const float q = (float)((w[i / 8] >> (4 * (i % 8))) & 15u);
      // mx.dequantize in bf16: bf16(bf16(s * q) + b)
      x[i] = bf16_to_f(f_to_bf16(bf16_to_f(f_to_bf16(s * q)) + b));
      amax = std::max(amax, fabsf(x[i]));
    }
    if (sp.fp8) {
      const float scale = std::max(amax, 1e-12f) / 448.f;
      for (int i = 0; i < D; i++) {
        const float y = std::min(std::max(x[i] / scale, -448.f), 448.f);
        const float q = e4m3_round(y) * scale;
        x[i] = x[i] + (q - x[i]);
      }
    }
    float ss = 0;
    for (int i = 0; i < D; i++) ss += x[i] * x[i];
    const float rs = 1.f / sqrtf(ss / D + sp.eps);
    const float* nw = &norm_w[(size_t)head * D];
    for (int i = 0; i < D; i++) o[i] = (x[i] * rs) * nw[i];
  }
};

}  // namespace ops

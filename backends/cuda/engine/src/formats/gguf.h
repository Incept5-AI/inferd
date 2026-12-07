// GGUF on the Spark (sparkload lane, 29 Nov 2026): container reader + host dequantisation. Plain C++, no CUDA.
//
// `namespace gguf` below (types, the IQ4_NL / IQ3_S tables, scale_min_k4, dequant()) is copied verbatim from the Apple
// engine's loader (Incept5-AI/inferd, branch refactor @ fbfb4c9, engine/src/formats/gguf.h), where tools/gguf_test.py
// checked every type float for float against gguf-py's dequantize() on real files. It carries ggml's IQ3_S grid and
// IQ4_NL value table and follows the ggml block layouts (llama.cpp / gguf-py, MIT, (c) the ggml authors; the licence
// note is in that repo's NOTICE). Only the helper names it calls (f16_f, bf16_f) come from numerics.h here.
// The container reader (GgufFile) is new: the Mac one is tied to its TensorSource / JSON / libdispatch; this one mmaps
// the file, keeps scalar metadata only, and validates every length against the file like the Mac one.
#pragma once
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <string>
#include <vector>
#include "numerics.h"

namespace fmt {
namespace gguf {

enum Type : uint32_t {
  F32 = 0, F16 = 1, Q4_0 = 2, Q4_1 = 3, Q5_0 = 6, Q5_1 = 7, Q8_0 = 8, Q8_1 = 9, Q2_K = 10, Q3_K = 11, Q4_K = 12, Q5_K = 13,
  Q6_K = 14, Q8_K = 15, IQ2_XXS = 16, IQ2_XS = 17, IQ3_XXS = 18, IQ1_S = 19, IQ4_NL = 20, IQ3_S = 21, IQ2_S = 22, IQ4_XS = 23,
  I8 = 24, I16 = 25, I32 = 26, I64 = 27, F64 = 28, IQ1_M = 29, BF16 = 30, MXFP4 = 39, NVFP4 = 40
};
struct TypeInfo { const char* name; int block; int bytes; bool supported; };
inline TypeInfo type_info(uint32_t t) {
  switch (t) {
    case F32: return {"F32", 1, 4, true};
    case F16: return {"F16", 1, 2, true};
    case BF16: return {"BF16", 1, 2, true};
    case Q8_0: return {"Q8_0", 32, 34, true};
    case Q4_0: return {"Q4_0", 32, 18, true};
    case Q4_K: return {"Q4_K", 256, 144, true};
    case Q5_K: return {"Q5_K", 256, 176, true};
    case Q6_K: return {"Q6_K", 256, 210, true};
    case Q3_K: return {"Q3_K", 256, 110, true};
    case IQ4_NL: return {"IQ4_NL", 32, 18, true};
    case IQ4_XS: return {"IQ4_XS", 256, 136, true};
    case IQ3_S: return {"IQ3_S", 256, 110, true};
    case Q4_1: return {"Q4_1", 32, 20, false};
    case Q5_0: return {"Q5_0", 32, 22, false};
    case Q5_1: return {"Q5_1", 32, 24, false};
    case Q2_K: return {"Q2_K", 256, 84, false};
    case MXFP4: return {"MXFP4", 32, 17, false};
    default: return {"unsupported", 0, 0, false};
  }
}

inline const int8_t kIQ4NL[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

// IQ3_S grid: 512 entries of 4 values from {1, 3, ..., 15}, two 3-bit codes per byte (low nibble first), as ggml's
// iq3s_grid (MIT, the ggml authors; the same table gguf-py carries as hex).
inline const uint8_t* iq3s_grid() {
  static uint8_t g[512 * 4];
  static bool init = false;
  if (init) return g;
  static const char* hex =
      "0000010002000500070010001100120014001600200021002500330040004200"
      "4500470051005300600062007100740077000001010102010401100111011501"
      "2001230127013101350144016101650172010002010205020702100213021602"
      "2102250230023402420245024702510253027002730203031103150320032203"
      "3103330336034403500352036703710375030004130417042104240432044004"
      "4304510470040205040520052205260533054105450547056605730506061106"
      "1306310652067106000702070407200722072607330750075407001001100210"
      "0410101011101310151017102010221031103410361054105610611072100011"
      "0111031106111011141121113011331141115011521170117611001212121512"
      "1712201224123212401243125512601272120113041307131013131321132713"
      "3013341341136213701303140514121414143114331442144614501454140115"
      "1015131521153015321551152016241627164416461601170317101712172117"
      "3517411762177017002001200320052007201020122014201620212023202720"
      "3020322041204320452050205220672070207320752000210221102113211721"
      "2221252131213421422151210122042207222122232230223722412253225722"
      "7122742200230223052311232223242331233323422350236623012407242024"
      "2324322435244124722475240425112522253725402553257025002602260726"
      "2126552661260527112726273027432750270230113013301530173022303130"
      "3330353042304430473051306330713001310331053114312131233140316031"
      "7231763100321232203232323432503201331033143321332333273330334133"
      "4333473355337333033411341634223431345234603464340135103512352535"
      "3235443556357335163641360137033720372237353700400440124020402440"
      "2740324041405040704002410741114113412241304135414341514155410142"
      "0342104215422142334240425742624270420443114313432043224331433543"
      "0044024424443744404471440545074521456245134634466046104715473047"
      "4347514702501050145022504050445047505250665074500151035105511251"
      "2151325172510052115223523052365253520253075310532753445351536553"
      "7353015404542054325446541255265551555355425602570457225711601360"
      "1560316033606060006120612761646112623462426255626262706200631463"
      "2163406325644364626400650365346560650566406611671367007004700770"
      "2070227036704070547062700271117124714371457101720472107216722172"
      "3072517202733273357353730174057413742074507422754275027631760077";
  auto nib = [](char c) { return (uint8_t)(c >= 'a' ? c - 'a' + 10 : c >= 'A' ? c - 'A' + 10 : c - '0'); };
  for (int i = 0; i < 1024; i++) {
    const uint8_t b = (uint8_t)(nib(hex[2 * i]) << 4 | nib(hex[2 * i + 1]));
    g[2 * i] = (uint8_t)(2 * (b & 7) + 1);
    g[2 * i + 1] = (uint8_t)(2 * ((b >> 4) & 7) + 1);
  }
  init = true;
  return g;
}

inline void scale_min_k4(const uint8_t* s, int j, uint8_t* sc, uint8_t* m) {  // Q4_K / Q5_K 6-bit scale and min j
  if (j < 4) { *sc = s[j] & 63; *m = s[j + 4] & 63; }
  else { *sc = (uint8_t)((s[j + 4] & 0xF) | ((s[j - 4] >> 6) << 4)); *m = (uint8_t)((s[j + 4] >> 4) | ((s[j] >> 6) << 4)); }
}

// n elements (a whole number of blocks) of type t from src -> fp32 out.
inline void dequant(uint32_t t, const uint8_t* src, size_t n, float* out) {
  const TypeInfo ti = type_info(t);
  const size_t nb = n / ti.block;
  for (size_t bi = 0; bi < nb; bi++) {
    const uint8_t* b = src + bi * ti.bytes;
    float* y = out + bi * ti.block;
    switch (t) {
      case F32: memcpy(y, b, 4); break;
      case F16: { uint16_t h; memcpy(&h, b, 2); y[0] = f16_f(h); break; }
      case BF16: { uint16_t h; memcpy(&h, b, 2); y[0] = bf16_f(h); break; }
      case Q8_0: {
        uint16_t h; memcpy(&h, b, 2);
        const float d = f16_f(h);
        for (int i = 0; i < 32; i++) y[i] = (float)(int8_t)b[2 + i] * d;
        break;
      }
      case Q4_0: {
        uint16_t h; memcpy(&h, b, 2);
        const float d = f16_f(h);
        for (int i = 0; i < 16; i++) {
          y[i] = d * (float)((int)(b[2 + i] & 0xF) - 8);
          y[i + 16] = d * (float)((int)(b[2 + i] >> 4) - 8);
        }
        break;
      }
      case IQ4_NL: {
        uint16_t h; memcpy(&h, b, 2);
        const float d = f16_f(h);
        for (int i = 0; i < 16; i++) { y[i] = d * (float)kIQ4NL[b[2 + i] & 0xF]; y[i + 16] = d * (float)kIQ4NL[b[2 + i] >> 4]; }
        break;
      }
      case Q4_K: case Q5_K: {
        uint16_t h0, h1; memcpy(&h0, b, 2); memcpy(&h1, b + 2, 2);
        const float d = f16_f(h0), dmin = f16_f(h1);
        const uint8_t* sc = b + 4;
        const uint8_t* qh = t == Q5_K ? b + 16 : nullptr;
        const uint8_t* qs = t == Q5_K ? b + 48 : b + 16;
        for (int j = 0; j < 8; j++) {  // 8 sub-blocks of 32: low nibbles of 32 bytes, then their high nibbles
          uint8_t s, m;
          scale_min_k4(sc, j, &s, &m);
          const float dl = d * (float)s, ml = dmin * (float)m;
          const uint8_t* q = qs + (j / 2) * 32;
          for (int l = 0; l < 32; l++) {
            int v = j % 2 ? q[l] >> 4 : q[l] & 0xF;
            if (qh) v |= ((qh[l] >> j) & 1) << 4;
            const float p = dl * (float)v;
            y[j * 32 + l] = p - ml;
          }
        }
        break;
      }
      case Q6_K: {
        const uint8_t *ql = b, *qh = b + 128;
        const int8_t* sc = (const int8_t*)(b + 192);
        uint16_t h; memcpy(&h, b + 208, 2);
        const float d = f16_f(h);
        // element e: half = e / 128, within it group g = (e % 128) / 32 (0..3), l = e % 32;
        // low 4 bits: ql[half*64 + (g & 1) * 32 + l] nibble g / 2; high 2 bits: qh[half*32 + l] >> (2 g)
        for (int e = 0; e < 256; e++) {
          const int half = e / 128, g = (e % 128) / 32, l = e % 32;
          const uint8_t lo = ql[half * 64 + (g & 1) * 32 + l];
          const int v = ((g / 2 ? lo >> 4 : lo & 0xF) | (((qh[half * 32 + l] >> (2 * g)) & 3) << 4)) - 32;
          const float dl = d * (float)sc[e / 16];
          y[e] = dl * (float)v;
        }
        break;
      }
      case Q3_K: {
        const uint8_t *hm = b, *qs = b + 32, *s = b + 96;
        uint16_t h; memcpy(&h, b + 108, 2);
        const float d = f16_f(h);
        int8_t scl[16];
        for (int j = 0; j < 16; j++) {
          const int lo = j < 8 ? s[j] & 0xF : s[j - 8] >> 4;
          const int hi = (s[8 + j % 4] >> (2 * (j / 4))) & 3;
          scl[j] = (int8_t)((lo | (hi << 4)) - 32);
        }
        // element e: chunk c = e / 128, shift k = (e % 128) / 32, l = e % 32; low 2 bits qs[c*32 + l] >> 2k;
        // hmask bit (c*4 + k) of hm[l]: set -> no offset, clear -> -4
        for (int e = 0; e < 256; e++) {
          const int c = e / 128, k = (e % 128) / 32, l = e % 32;
          const int lo = (qs[c * 32 + l] >> (2 * k)) & 3, hb = (hm[l] >> (c * 4 + k)) & 1;
          const float dl = d * (float)scl[e / 16];
          y[e] = dl * (float)(lo - (hb ? 0 : 4));
        }
        break;
      }
      case IQ4_XS: {
        uint16_t h, sh; memcpy(&h, b, 2); memcpy(&sh, b + 2, 2);
        const float d = f16_f(h);
        const uint8_t *sl = b + 4, *qs = b + 8;
        for (int j = 0; j < 8; j++) {
          const int lo = (sl[j / 2] >> (4 * (j % 2))) & 0xF, hi = (sh >> (2 * j)) & 3;
          const float dl = d * (float)((lo | (hi << 4)) - 32);
          for (int i = 0; i < 16; i++) {
            y[j * 32 + i] = dl * (float)kIQ4NL[qs[j * 16 + i] & 0xF];
            y[j * 32 + 16 + i] = dl * (float)kIQ4NL[qs[j * 16 + i] >> 4];
          }
        }
        break;
      }
      case IQ3_S: {
        uint16_t h; memcpy(&h, b, 2);
        const float d = f16_f(h);
        const uint8_t *qs = b + 2, *qh = b + 66, *sg = b + 74, *scs = b + 106;
        const uint8_t* grid = iq3s_grid();
        for (int i = 0; i < 64; i++) {  // 64 grid indices of 9 bits, 4 values each
          const int idx = qs[i] | (((qh[i / 8] >> (i % 8)) & 1) << 8), sub = i / 8;
          const float db = d * (float)(1 + 2 * ((scs[sub / 2] >> (4 * (sub % 2))) & 0xF));
          for (int c = 0; c < 4; c++) {
            const int e = 4 * i + c;
            const float sign = ((sg[e / 8] >> (e % 8)) & 1) ? -1.f : 1.f;
            const float p = db * (float)grid[idx * 4 + c];
            y[e] = p * sign;
          }
        }
        break;
      }
      default: break;
    }
  }
}

}  // namespace gguf

// ---------------------------------------------------------------------------------------------- container
struct GgufTensor {
  std::string name;
  std::vector<int64_t> shape;  // canonical (slowest first): ne reversed, so a matrix is [N, K]
  uint32_t type = 0;
  const uint8_t* data = nullptr;
  uint64_t bytes = 0;
  int64_t rows() const { int64_t r = 1; for (size_t i = 0; i + 1 < shape.size(); i++) r *= shape[i]; return r; }
  int64_t K() const { return shape.back(); }
  size_t row_bytes() const { const gguf::TypeInfo ti = gguf::type_info(type); return (size_t)K() / ti.block * ti.bytes; }
};

struct GgufMeta {  // scalar metadata (arrays are skipped)
  enum Kind { Int, Flt, Str, Bool } kind = Int;
  long long i = 0;
  double f = 0;
  std::string s;
};

class GgufFile {
 public:
  std::string path;
  uint32_t version = 0;
  uint64_t alignment = 32;
  std::map<std::string, GgufMeta> meta;
  std::map<std::string, GgufTensor> t;
  const uint8_t* base = nullptr;
  size_t size = 0;
  int fd = -1;

  [[noreturn]] void bad(const std::string& w) const {
    fprintf(stderr, "fatal: invalid GGUF file %s: %s\n", path.c_str(), w.c_str());
    abort();
  }
  explicit GgufFile(const std::string& p) : path(p) {
    fd = ::open(p.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) bad(strerror(errno));
    struct stat st;
    if (fstat(fd, &st)) bad(strerror(errno));
    size = (size_t)st.st_size;
    void* m = mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (m == MAP_FAILED) bad("mmap failed");
    base = (const uint8_t*)m;
    uint64_t pos = 0;
    auto need = [&](uint64_t n) { if (n > size || pos > size - n) bad("truncated header"); };
    auto u8 = [&] { need(1); return base[pos++]; };
    auto u32 = [&] { need(4); uint32_t v; memcpy(&v, base + pos, 4); pos += 4; return v; };
    auto u64 = [&] { need(8); uint64_t v; memcpy(&v, base + pos, 8); pos += 8; return v; };
    auto str = [&] {
      const uint64_t n = u64();
      if (n > (1u << 24)) bad("string longer than 16 MiB");
      need(n);
      std::string s((const char*)base + pos, n);
      pos += n;
      return s;
    };
    // value of type ty; arrays are walked (and dropped)
    std::function<GgufMeta(uint32_t, int)> value = [&](uint32_t ty, int depth) -> GgufMeta {
      GgufMeta v;
      auto I = [&](long long x) { v.kind = GgufMeta::Int; v.i = x; v.f = (double)x; return v; };
      switch (ty) {
        case 0: return I(u8());
        case 1: return I((int8_t)u8());
        case 2: { need(2); uint16_t x; memcpy(&x, base + pos, 2); pos += 2; return I(x); }
        case 3: { need(2); int16_t x; memcpy(&x, base + pos, 2); pos += 2; return I(x); }
        case 4: return I(u32());
        case 5: return I((int32_t)u32());
        case 6: { uint32_t x = u32(); float f; memcpy(&f, &x, 4); v.kind = GgufMeta::Flt; v.f = f; v.i = (long long)f; return v; }
        case 7: v.kind = GgufMeta::Bool; v.i = u8() != 0; return v;
        case 8: v.kind = GgufMeta::Str; v.s = str(); return v;
        case 9: {
          if (depth > 2) bad("nested arrays");
          const uint32_t et = u32();
          const uint64_t n = u64();
          if (n > size) bad("array longer than the file");
          for (uint64_t i = 0; i < n; i++) value(et, depth + 1);
          v.kind = GgufMeta::Int; v.i = (long long)n;  // arrays: their length only
          return v;
        }
        case 10: return I((long long)u64());
        case 11: return I((long long)(int64_t)u64());
        case 12: { uint64_t x = u64(); double f; memcpy(&f, &x, 8); v.kind = GgufMeta::Flt; v.f = f; v.i = (long long)f; return v; }
        default: bad("metadata value type " + std::to_string(ty));
      }
    };
    if (u32() != 0x46554747u) bad("not a GGUF file (magic)");
    version = u32();
    if (version != 2 && version != 3) bad("GGUF version " + std::to_string(version));
    const uint64_t nt = u64(), nkv = u64();
    if (nt > (1u << 24) || nkv > (1u << 24)) bad("tensor or metadata count out of range");
    for (uint64_t i = 0; i < nkv; i++) {
      const std::string k = str();
      const uint32_t ty = u32();
      meta[k] = value(ty, 0);
    }
    if (meta.count("general.alignment")) alignment = (uint64_t)meta["general.alignment"].i;
    if (!alignment || (alignment & (alignment - 1))) bad("general.alignment must be a power of two");
    struct Info { std::string name; std::vector<int64_t> ne; uint32_t type; uint64_t off; };
    std::vector<Info> infos;
    for (uint64_t i = 0; i < nt; i++) {
      Info in;
      in.name = str();
      const uint32_t nd = u32();
      if (nd < 1 || nd > 4) bad(in.name + ": " + std::to_string(nd) + " dimensions");
      for (uint32_t j = 0; j < nd; j++) {
        const uint64_t d = u64();
        if (d == 0 || d > (1ull << 32)) bad(in.name + ": dimension " + std::to_string(d));
        in.ne.push_back((int64_t)d);
      }
      in.type = u32();
      in.off = u64();
      infos.push_back(in);
    }
    const uint64_t data_off = (pos + alignment - 1) / alignment * alignment;
    for (auto& in : infos) {
      const gguf::TypeInfo ty = gguf::type_info(in.type);
      if (!ty.block) bad(in.name + ": ggml type " + std::to_string(in.type));
      uint64_t elems = 1;
      for (auto d : in.ne) { if (elems > (1ull << 40) / (uint64_t)d) bad(in.name + ": too large"); elems *= (uint64_t)d; }
      if (in.ne[0] % ty.block) bad(in.name + ": row of " + std::to_string(in.ne[0]) + " is not whole " + ty.name + " blocks");
      const uint64_t nbytes = elems / ty.block * ty.bytes;
      if (in.off % alignment || in.off > size - data_off || nbytes > size - data_off - in.off) bad(in.name + ": data outside the file");
      if (t.count(in.name)) bad(in.name + ": appears twice");
      GgufTensor g;
      g.name = in.name;
      g.shape.assign(in.ne.rbegin(), in.ne.rend());
      g.type = in.type;
      g.data = base + data_off + in.off;
      g.bytes = nbytes;
      t[in.name] = g;
    }
  }
  ~GgufFile() {
    if (base) munmap((void*)base, size);
    if (fd >= 0) ::close(fd);
  }
  bool has(const std::string& k) const { return t.count(k) > 0; }
  const GgufTensor& get(const std::string& k) const {
    auto it = t.find(k);
    if (it == t.end()) bad("tensor " + k + " missing");
    return it->second;
  }
  long long mi(const std::string& k) const {
    auto it = meta.find(k);
    if (it == meta.end()) bad("metadata " + k + " missing");
    return it->second.i;
  }
  double mf(const std::string& k) const {
    auto it = meta.find(k);
    if (it == meta.end()) bad("metadata " + k + " missing");
    return it->second.f;
  }
  std::string ms(const std::string& k) const { auto it = meta.find(k); return it == meta.end() ? "" : it->second.s; }
  // fp32 values of row r of tensor g (K values)
  void row(const GgufTensor& g, int64_t r, float* out) const {
    const gguf::TypeInfo ti = gguf::type_info(g.type);
    if (!ti.supported) bad(g.name + " is " + ti.name + ", which this reader does not dequantise");
    gguf::dequant(g.type, g.data + (size_t)r * g.row_bytes(), (size_t)g.K(), out);
  }
  // drop the page cache behind a tensor once converted (unified memory)
  void release(const GgufTensor& g) const {
    uintptr_t a = (uintptr_t)g.data & ~(uintptr_t)4095;
    madvise((void*)a, ((uintptr_t)g.data + g.bytes) - a, MADV_DONTNEED);
#ifdef __linux__
    posix_fadvise(fd, (off_t)(a - (uintptr_t)base), (off_t)(((uintptr_t)g.data + g.bytes) - a), POSIX_FADV_DONTNEED);
#endif
  }
};

}  // namespace fmt

// GGUF checkpoints (refactor P28, loaders lane 28 Nov): the container reader and host dequantisation of the ggml block
// formats a GGUF release of the models we serve uses. Written from the GGUF file format (llama.cpp docs/gguf.md) and
// the ggml block layouts; the bit layouts follow ggml / gguf-py's reference dequantisers (MIT, (c) the ggml authors,
// see NOTICE), and tools/gguf_test.py checks every type here against gguf-py's dequantize() on real files, float for
// float. Host-only.
//   container: magic "GGUF", version 3 (2 accepted), tensor count, metadata kv count, metadata (typed values, arrays),
//   tensor infos (name, dims ne[0] fastest, ggml type, offset), data at general.alignment (default 32).
//   formats: F32, F16, BF16, Q8_0, Q4_0, Q4_1, Q5_0, Q5_1, Q4_K, Q5_K, Q6_K, Q3_K, IQ4_NL, IQ4_XS, IQ3_S (others are refused by name).
// Every dequantiser computes in fp32 in the reference's operation order (build with -ffp-contract=off semantics: the
// code writes each product and difference as its own statement), so its floats equal gguf-py's.
#pragma once
#include <dispatch/dispatch.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/stat.h>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <algorithm>
#include <map>
#include <set>
#include <string>
#include <vector>
#include "affine.h"
#include "source.h"

namespace formats {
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
    case Q4_1: return {"Q4_1", 32, 20, true};
    case Q5_0: return {"Q5_0", 32, 22, true};
    case Q5_1: return {"Q5_1", 32, 24, true};
    case Q2_K: return {"Q2_K", 256, 84, false};
    case MXFP4: return {"MXFP4", 32, 17, false};
    case 100: return {"NVFP4 (type 100 rows)", 256, 144, false};  // inferd native rows (nvfp4.h; + a 16-byte row header)
    case 101: return {"NVFP4 (type 101 rows)", 256, 144, false};  // the same without the header (nvfp4.h side table)
    case 1001: return {"I8 rows", 1, 1, true};   // Basalt int8 rows + fp32 row scale (basalt.h)
    case 1002: return {"FP8 rows", 1, 1, true};  // Basalt E4M3 rows + bf16 row scale (basalt.h)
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
      // ggml's legacy 32-element blocks with a minimum (Q4_1, Q5_1) or a fifth bit (Q5_0, Q5_1); dequantize_row_* in
      // ggml-quants.c: elements j and j + 16 share byte qs[j]; Q5's fifth bits come from the 32-bit qh word
      case Q4_1: {
        uint16_t h, hm; memcpy(&h, b, 2); memcpy(&hm, b + 2, 2);
        const float d = f16_f(h), m = f16_f(hm);
        for (int i = 0; i < 16; i++) { y[i] = d * (float)(b[4 + i] & 0xF) + m; y[i + 16] = d * (float)(b[4 + i] >> 4) + m; }
        break;
      }
      case Q5_0: case Q5_1: {
        const bool one = t == Q5_1;
        uint16_t h, hm = 0; memcpy(&h, b, 2); if (one) memcpy(&hm, b + 2, 2);
        const float d = f16_f(h), m = one ? f16_f(hm) : 0.f;
        uint32_t qh; memcpy(&qh, b + (one ? 4 : 2), 4);
        const uint8_t* qs = b + (one ? 8 : 6);
        for (int j = 0; j < 16; j++) {
          const int x0 = (qs[j] & 0xF) | (int)(((qh >> j) << 4) & 0x10);
          const int x1 = (qs[j] >> 4) | (int)((qh >> (j + 12)) & 0x10);
          y[j] = one ? d * (float)x0 + m : d * (float)(x0 - 16);
          y[j + 16] = one ? d * (float)x1 + m : d * (float)(x1 - 16);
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

// A GGUF file as a TensorSource. Names are the file's (blk.N.attn_q.weight: the per-architecture map to canonical
// names is the next slice); shapes are canonical order (ne reversed: [N, K]). F32 / F16 / BF16 tensors read as they are
// stored; block-quantised ones are presented as BF16 and dequantised in read() (every value rounded once to bf16: the
// `bf16` route). `gtype` keeps each tensor's ggml type for tools and the planner.
struct GgufSource : TensorSource {
  int fd = -1;
  uint32_t version = 0;
  uint64_t alignment = 32, data_off = 0;
  std::map<std::string, uint32_t> gtype;      // tensor name -> ggml type
  std::map<std::string, uint64_t> raw_bytes;  // tensor name -> bytes in the file
  std::string sha;

  [[noreturn]] void bad(const std::string& what) const {
    fprintf(stderr, "invalid GGUF file %s: %s\n", dir.c_str(), what.c_str());
    exit(1);
  }
  struct Bare {};
  explicit GgufSource(Bare) {}  // a subclass that fills the index itself (BasaltShard, basalt.h)
  explicit GgufSource(const std::string& path) {
    dir = path;
    fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) bad(strerror(errno));
    struct stat st;
    if (fstat(fd, &st) != 0) bad(strerror(errno));
    const uint64_t fsize = (uint64_t)st.st_size;
    // the header (metadata + tensor infos) is read through a growing window: it is untrusted, so every length is
    // checked against the file before use
    uint64_t pos = 0;
    std::vector<uint8_t> buf;
    auto need = [&](uint64_t n) {
      if (n > fsize || pos > fsize - n) bad("truncated header");
      if (pos + n > buf.size()) {
        const uint64_t want = std::min<uint64_t>(fsize, std::max<uint64_t>(pos + n, buf.size() * 2 + (1 << 20)));
        const size_t old = buf.size();
        buf.resize(want);
        if (!SafetensorsSource::pread_all(fd, buf.data() + old, want - old, old)) bad("short read");
      }
    };
    auto u32 = [&] { need(4); uint32_t v; memcpy(&v, &buf[pos], 4); pos += 4; return v; };
    auto u64 = [&] { need(8); uint64_t v; memcpy(&v, &buf[pos], 8); pos += 8; return v; };
    auto str = [&] {
      const uint64_t n = u64();
      if (n > (1u << 24)) bad("string longer than 16 MiB");
      need(n);
      std::string s((const char*)&buf[pos], n);
      pos += n;
      return s;
    };
    auto num = [](double x) { json::Value v; v.type = json::Value::Num; v.n = x; if (x == std::floor(x) && std::fabs(x) < 9e18) { v.ll = (long long)x; v.exact = true; } return v; };
    std::function<json::Value(uint32_t, int)> value = [&](uint32_t ty, int depth) -> json::Value {
      json::Value v;
      switch (ty) {
        case 0: need(1); return num(buf[pos++]);
        case 1: need(1); return num((int8_t)buf[pos++]);
        case 2: { need(2); uint16_t x; memcpy(&x, &buf[pos], 2); pos += 2; return num(x); }
        case 3: { need(2); int16_t x; memcpy(&x, &buf[pos], 2); pos += 2; return num(x); }
        case 4: return num(u32());
        case 5: return num((int32_t)u32());
        case 6: { uint32_t x = u32(); float f; memcpy(&f, &x, 4); return num(f); }
        case 7: need(1); v.type = json::Value::Bool; v.b = buf[pos++] != 0; return v;
        case 8: v.type = json::Value::Str; v.s = str(); return v;
        case 9: {
          if (depth > 2) bad("nested arrays");
          const uint32_t et = u32();
          const uint64_t n = u64();
          if (n > fsize || n > (1u << 24)) bad("array of more than 16M elements");  // memory cap (GGUF-THREATS 6.2)
          v.type = json::Value::Arr;
          v.a.reserve(std::min<uint64_t>(n, 1 << 20));
          for (uint64_t i = 0; i < n; i++) v.a.push_back(value(et, depth + 1));
          return v;
        }
        case 10: return num((double)u64());
        case 11: return num((double)(int64_t)u64());
        case 12: { uint64_t x = u64(); double f; memcpy(&f, &x, 8); return num(f); }
        default: bad("metadata value type " + std::to_string(ty));
      }
    };
    if (u32() != 0x46554747u) bad("not a GGUF file (magic)");
    version = u32();
    if (version != 2 && version != 3) bad("GGUF version " + std::to_string(version));
    const uint64_t nt = u64(), nkv = u64();
    if (nt > (1u << 24) || nkv > (1u << 24)) bad("tensor or metadata count out of range");
    cfg.type = json::Value::Obj;
    std::set<std::string> seen_keys;
    for (uint64_t i = 0; i < nkv; i++) {
      const std::string k = str();
      const uint32_t ty = u32();
      json::Value v = value(ty, 0);
      if (!seen_keys.insert(k).second) bad("metadata key " + k + " appears twice");
      if (k.rfind("tokenizer.", 0) == 0 && v.type == json::Value::Arr) continue;  // vocab tables: not config
      cfg.o[k] = v;
    }
    if (cfg.has("general.alignment")) {  // a number in a small range before it is read as one (GGUF-THREATS 6.3)
      const json::Value& al = cfg["general.alignment"];
      if (al.type != json::Value::Num || !(al.n >= 1 && al.n <= 65536)) bad("general.alignment out of range");
      alignment = (uint64_t)al.n;
    }
    if (!alignment || (alignment & (alignment - 1)) || alignment > 65536) bad("general.alignment must be a power of two <= 65536");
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
    data_off = (pos + alignment - 1) / alignment * alignment;
    struct Ext { uint64_t off, n; std::string name; };
    std::vector<Ext> extents;
    for (auto& in : infos) {
      const gguf::TypeInfo ty = gguf::type_info(in.type);
      if (!ty.block) bad(in.name + ": ggml type " + std::to_string(in.type));
      uint64_t elems = 1;
      for (auto d : in.ne) { if (elems > (1ull << 40) / (uint64_t)d) bad(in.name + ": too large"); elems *= (uint64_t)d; }
      if (in.ne[0] % ty.block) bad(in.name + ": row of " + std::to_string(in.ne[0]) + " is not whole " + ty.name + " blocks");
      const uint64_t nbytes = elems / ty.block * ty.bytes;
      if (data_off > fsize || in.off % alignment || in.off > fsize - data_off || nbytes > fsize - data_off - in.off) bad(in.name + ": data outside the file");
      extents.push_back({in.off, nbytes, in.name});
      std::vector<int64_t> shape(in.ne.rbegin(), in.ne.rend());  // canonical: slowest first ([N, K])
      const bool native = in.type == gguf::F32 || in.type == gguf::F16 || in.type == gguf::BF16;
      TensorInfo ti{native ? fd : -1 - (int)gtype.size(), native ? ty.name : "BF16", shape, (size_t)(data_off + in.off),
                    native ? (size_t)nbytes : (size_t)elems * 2};
      if (t.count(in.name)) bad(in.name + ": appears twice");
      t[in.name] = ti;
      gtype[in.name] = in.type;
      raw_bytes[in.name] = nbytes;
      raw_off[in.name] = data_off + in.off;
    }
    std::sort(extents.begin(), extents.end(), [](const Ext& a, const Ext& b) { return a.off < b.off; });
    for (size_t i = 1; i < extents.size(); i++)  // offsets and sizes are bounded by the file above: no wrap
      if (extents[i - 1].off + extents[i - 1].n > extents[i].off) bad(extents[i - 1].name + " and " + extents[i].name + ": data overlap");
    // content id: sha256 of the header bytes and the file size
    unsigned char hd[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256(buf.data(), (CC_LONG)std::min<uint64_t>(pos, buf.size()), hd);
    for (unsigned char c : hd) { char x[3]; snprintf(x, sizeof x, "%02x", c); sha += x; }
    sha += ":" + std::to_string(fsize);
  }
  ~GgufSource() override { if (fd >= 0) close(fd); }
  std::map<std::string, uint64_t> raw_off;

  // fp32 values of tensor `name`, rows [r0, r0 + nr) of its canonical [.., K] layout (nr < 0: all)
  virtual std::vector<float> dequant_rows(const std::string& name, int64_t r0 = 0, int64_t nr = -1) const {
    const TensorInfo& ti = t.at(name);
    const uint32_t ty = gtype.at(name);
    const gguf::TypeInfo inf = gguf::type_info(ty);
    if (!inf.supported) { fprintf(stderr, "GGUF %s: tensor %s is %s, which this reader does not dequantise\n", dir.c_str(), name.c_str(), inf.name); exit(1); }
    const int64_t K = ti.shape.back();
    int64_t rows = 1;
    for (size_t i = 0; i + 1 < ti.shape.size(); i++) rows *= ti.shape[i];
    if (nr < 0) nr = rows - r0;
    const size_t rb = (size_t)K / inf.block * inf.bytes;
    std::vector<uint8_t> raw((size_t)nr * rb);
    if (!SafetensorsSource::pread_all(fd, raw.data(), raw.size(), raw_off.at(name) + (size_t)r0 * rb)) { perror("pread"); exit(1); }
    std::vector<float> out((size_t)nr * K);
    // rows in parallel (each row is whole blocks): the dequantisers are per block, so the bytes do not depend on it
    const int64_t per = std::max<int64_t>(1, (1 << 20) / std::max<int64_t>(K, 1)), nch = (nr + per - 1) / per;
    const uint8_t* rp = raw.data();
    float* op = out.data();
    const int64_t KK = K;
    dispatch_apply((size_t)nch, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t c) {
      const int64_t r0 = (int64_t)c * per, n = std::min(per, nr - r0);
      gguf::dequant(ty, rp + (size_t)r0 * rb, (size_t)n * KK, op + (size_t)r0 * KK);
    });
    return out;
  }
  // The stored blocks of rows [r0, r0 + nr) of tensor `name` (canonical [.., K] layout), copied as they are into dst
  // (nr x row_bytes bytes): the native-block path (GGUF_NATIVE). Every bound is checked here again, not only at parse.
  virtual size_t row_bytes(const std::string& name) const {
    const TensorInfo& ti = t.at(name);
    const gguf::TypeInfo inf = gguf::type_info(gtype.at(name));
    if (!inf.block || ti.shape.back() % inf.block) bad(name + ": rows are not whole blocks");
    return (size_t)(ti.shape.back() / inf.block) * (size_t)inf.bytes;
  }
  int64_t rows_of(const std::string& name) const {
    const TensorInfo& ti = t.at(name);
    int64_t rows = 1;
    for (size_t i = 0; i + 1 < ti.shape.size(); i++) rows *= ti.shape[i];
    return rows;
  }
  virtual void read_raw_rows(const std::string& name, int64_t r0, int64_t nr, void* dst, size_t cap) const {
    const size_t rb = row_bytes(name);
    const int64_t rows = rows_of(name);
    if (r0 < 0 || nr < 0 || r0 > rows || nr > rows - r0) bad(name + ": raw row range");
    if ((size_t)nr > cap / std::max<size_t>(rb, 1)) bad(name + ": raw rows larger than the destination");
    if ((uint64_t)rows * rb != raw_bytes.at(name)) bad(name + ": raw size");
    if (!SafetensorsSource::pread_all(fd, dst, (size_t)nr * rb, raw_off.at(name) + (size_t)r0 * rb)) bad(name + ": short read");
  }
  void read(const TensorInfo& ti, void* dst) const override {
    if (ti.fd >= 0) {
      if (!SafetensorsSource::pread_all(ti.fd, dst, ti.nbytes, ti.off)) { perror("pread (GGUF truncated?)"); exit(1); }
      return;
    }
    for (auto& [k, v] : t)
      if (v.fd == ti.fd) {
        std::vector<float> f = dequant_rows(k);
        uint16_t* o = (uint16_t*)dst;
        for (size_t i = 0; i < f.size(); i++) o[i] = f_bf16(f[i]);
        return;
      }
  }
  std::string id() const override { return sha; }
  std::string kind() const override { return "gguf"; }
};

}  // namespace formats

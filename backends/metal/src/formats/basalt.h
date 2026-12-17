// Basalt's model file (github.com/jesdga95/basalt, MIT; include/basalt/core/model_format.hpp, docs/model-file.md),
// read as one GGUF shard (lane basalt, 17 Dec 2026). The pack's tensors carry llama.cpp's GGUF names, layouts and
// value transforms (V-head order, ssm_a = -exp(A_log), norms stored + 1, squeezed conv), so GgufQwen4Source maps them
// to the canonical checkpoint exactly as it maps a llama.cpp qwen4exp GGUF. What this shard adds is the pack's own
// storage of the tensors a GGUF would hold:
//   container  64 KiB header: magic BASALTMF, version 2 (one file), n_sections, file bytes, then SectionEntry records
//              {char name[64]; u64 offset; u64 bytes; u8 sha256[32]; u8 part; u8 reserved[15]} (128 B), sections 2 MiB
//              aligned. Only one-file packs (version 2, part 0) are read.
//   meta       JSON: gguf_kv (the GGUF metadata: the model config), tensors (the `gguf` section: token_embd Q8_0,
//              per_layer_token_embd IQ4_NL), dense_i8 / head_i8 / hc_fp8 (their tensors' offsets)
//   dense      the small tensors (norms, conv, ssm_a / dt, router, shared-expert gate, hc inject, PLE key / value,
//              indexer projections in BF16), indexed by `dense.index` (v3: name, 0, kind 2 F32 / 3 F32 / 4 BF16 / 5 F16,
//              offset, bytes, pool offset, pool bytes, ne0, ne1, ...). Kind 0 rows are served from another section.
//   dense_i8   attention, GDN, QSA, shared-expert and indexer q / k projections: int8 codes [out][in] + fp32 [out]
//              (amax / 127 per row). The indexer q / k are also BF16 in `dense`; Basalt computes with the int8 rows, so
//              this reader takes those (the reader check compares both against Qwen's bf16).
//   head_i8    lm_head as int8 rows + fp32 row scales (output.weight)
//   hc_fp8     hyper-connection down / up matrices: E4M3 codes [rows][cols] + BF16 [rows] scales
//   experts    per layer 256 blobs [gate | up | down] of ggml NVFP4 blocks (64 values in 36 B: four UE4M3 scales of 16
//              values, then qs[32], qs[8 s + j] = value 16 s + j in the low nibble and 16 s + j + 8 in the high one),
//              then an FP32 tail {s_gate, s_up, s_down, 0}; `experts.layout` v6 gives each layer's offset and blob size.
//              Rows are repacked to inferd's type-100 rows (formats/nvfp4.h: the per-matrix fp32 scale in each row's
//              header, 256-value blocks of ModelOpt-order codes then scales): bytes move, no value changes.
// Pseudo GGUF types for the gguf_qwen4 map: kI8Row (int8 codes + fp32 row scale; affine_direct writes them to MLX
// affine 8-bit with code + 128 and the row scale, no re-rounding of the values beyond bf16(scale)) and kF8Row (E4M3 x
// BF16 row scale; dequantised exactly in fp32). The n-gram table (IQ4_NL) is read per step on the host from the
// mapped pack (PleTable::load_iq4), never re-quantised. The MTP drafter, the DFlash 2 drafter and the vision projector
// sections are not read here (vision/mmproj is a whole GGUF that frontend/gguf_view.py hands to the vision tower).
// The file is untrusted input: every offset and size is checked against its section and the file. Host-only.
#pragma once
#include <fcntl.h>
#include <unistd.h>
#include <sys/stat.h>
#include <cstdint>
#include <cstring>
#include <map>
#include <mutex>
#include <sstream>
#include <string>
#include <vector>
#include "gguf.h"
#include "nvfp4.h"

namespace formats {
namespace basalt {
constexpr uint32_t kI8Row = 1001, kF8Row = 1002;  // reader-only GGUF type ids (never in a file)
constexpr uint64_t kHeader = 64 << 10;
inline bool is_pack(const std::string& path) {
  int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
  if (fd < 0) return false;
  char m[8] = {0};
  const bool ok = pread(fd, m, 8, 0) == 8 && memcmp(m, "BASALTMF", 8) == 0;
  close(fd);
  return ok;
}
}  // namespace basalt

struct BasaltShard : GgufSource {
  struct Sec { uint64_t off = 0, bytes = 0; };
  std::map<std::string, Sec> sec;
  struct RowQ { uint64_t codes = 0, scales = 0; };  // absolute offsets of a kI8Row / kF8Row tensor's codes and scales
  std::map<std::string, RowQ> rowq;
  struct Layer { uint64_t off = 0; size_t blob = 0; };  // absolute offset of a layer's expert blobs
  std::map<std::string, std::pair<int, int>> expert_role;  // stack name -> (layer, role 0 gate / 1 up / 2 down)
  std::map<int, Layer> layers;
  int E = 0, H = 0, FF = 0;
  uint64_t fsize = 0;
  std::string pack_sha;
  json::Value meta;
  // the n-gram table as the pack stores it (IQ4_NL rows of W values)
  uint64_t ple_off = 0;
  int64_t ple_rows = 0, ple_W = 0;

  [[noreturn]] void bad(const std::string& w) const { fprintf(stderr, "Basalt pack %s: %s\n", dir.c_str(), w.c_str()); exit(1); }
  const Sec& need_sec(const std::string& n) const {
    auto it = sec.find(n);
    if (it == sec.end()) bad("section " + n + " missing");
    return it->second;
  }
  std::string sec_text(const std::string& n) const {
    const Sec& s = need_sec(n);
    if (s.bytes > (64ull << 20)) bad("section " + n + " larger than 64 MiB");
    std::string b(s.bytes, '\0');
    if (!SafetensorsSource::pread_all(fd, b.data(), b.size(), s.off)) bad("short read of " + n);
    while (!b.empty() && b.back() == '\0') b.pop_back();
    return b;
  }
  // a tensor's bytes [rel, rel + n) inside section s, as an absolute offset (checked)
  uint64_t in_sec(const Sec& s, uint64_t rel, uint64_t n, const std::string& what) const {
    if (rel > s.bytes || n > s.bytes - rel) bad(what + ": outside its section");
    return s.off + rel;
  }
  void add(const std::string& name, uint32_t ty, std::vector<int64_t> shape, uint64_t off, uint64_t nbytes) {
    if (t.count(name)) bad(name + " appears twice");
    size_t elems = 1;
    for (auto d : shape) { if (d < 1 || d > (1ll << 32)) bad(name + ": shape"); elems *= (size_t)d; }
    const bool flt = ty == gguf::F32 || ty == gguf::F16 || ty == gguf::BF16;
    TensorInfo ti{flt ? fd : -1 - (int)gtype.size(), flt ? gguf::type_info(ty).name : "BF16", shape, (size_t)off,
                  flt ? (size_t)nbytes : elems * 2};
    t[name] = ti;
    gtype[name] = ty;
    raw_bytes[name] = nbytes;
    raw_off[name] = off;
  }

  explicit BasaltShard(const std::string& path) : GgufSource(Bare{}) {
    dir = path;
    fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) bad(strerror(errno));
    struct stat st;
    if (fstat(fd, &st) != 0) bad(strerror(errno));
    fsize = (uint64_t)st.st_size;
    if (fsize < basalt::kHeader) bad("shorter than its 64 KiB header");
    std::vector<uint8_t> h(basalt::kHeader);
    if (!SafetensorsSource::pread_all(fd, h.data(), h.size(), 0)) bad("short read of the header");
    if (memcmp(h.data(), "BASALTMF", 8) != 0) bad("not a Basalt pack (magic)");
    uint32_t ver, ns;
    uint64_t fb;
    memcpy(&ver, &h[8], 4); memcpy(&ns, &h[12], 4); memcpy(&fb, &h[16], 8);
    if (ver != 2 && ver != 3) bad("file version " + std::to_string(ver));
    if (h[24] != 0 || h[25] != 0) bad("a pack in parts (only one-file packs are read)");
    if (fb != fsize) bad("file is " + std::to_string(fsize) + " bytes, the header says " + std::to_string(fb));
    if ((uint64_t)ns > (basalt::kHeader - 64) / 128) bad("section count");
    {
      unsigned char hd[CC_SHA256_DIGEST_LENGTH];
      CC_SHA256(h.data(), (CC_LONG)(64 + 128ull * ns), hd);  // the section table holds every section's sha256
      for (unsigned char c : hd) { char x[3]; snprintf(x, sizeof x, "%02x", c); pack_sha += x; }
      pack_sha += ":" + std::to_string(fsize);
      sha = "basalt-" + pack_sha;
    }
    for (uint32_t i = 0; i < ns; i++) {
      const uint8_t* e = &h[64 + 128ull * i];
      std::string n((const char*)e, strnlen((const char*)e, 64));
      Sec s;
      memcpy(&s.off, e + 64, 8); memcpy(&s.bytes, e + 72, 8);
      if (e[112] != 0) bad("section " + n + " in another part");
      if (s.off < basalt::kHeader || s.off > fsize || s.bytes > fsize - s.off) bad("section " + n + " outside the file");
      if (sec.count(n)) bad("section " + n + " twice");
      sec[n] = s;
    }
    try { meta = json::parse(sec_text("meta")); } catch (const std::exception& ex) { bad(std::string("meta: ") + ex.what()); }
    if (meta["format"].s != "basalt") bad("meta.format is not basalt");
    cfg = meta["gguf_kv"];
    if (cfg.type != json::Value::Obj || !cfg.has("general.architecture") || cfg["general.architecture"].s != "qwen4exp")
      bad("not a qwen4exp pack (meta.gguf_kv general.architecture)");
    auto kvi = [&](const std::string& k) {
      if (!cfg.has(k)) bad("metadata " + k + " missing");
      const int64_t v = cfg[k].i64();
      if (v < 1 || v > (1 << 20)) bad("metadata " + k + " out of range");
      return (int)v;
    };
    E = kvi("qwen4exp.expert_count"), H = kvi("qwen4exp.embedding_length"), FF = kvi("qwen4exp.expert_feed_forward_length");
    // ---- the `gguf` section: GGUF tensors as llama.cpp stores them
    const Sec& gs = need_sec("gguf");
    for (auto& [n, v] : meta["tensors"].o) {
      const uint32_t ty = (uint32_t)v["type_id"].i64();
      const gguf::TypeInfo inf = gguf::type_info(ty);
      if (!inf.block || !inf.supported) bad(n + ": ggml type " + std::to_string(ty));
      std::vector<int64_t> ne;
      for (auto& d : v["shape"].a) ne.push_back(d.i64());
      if (ne.empty() || ne[0] % inf.block) bad(n + ": shape");
      uint64_t el = 1;
      for (auto d : ne) el *= (uint64_t)d;
      const uint64_t nb = el / inf.block * inf.bytes;
      if (nb != v["bytes"].u64()) bad(n + ": byte count");
      add(n, ty, std::vector<int64_t>(ne.rbegin(), ne.rend()), in_sec(gs, v["offset"].u64(), nb, n), nb);
    }
    // ---- int8 rows: dense_i8 (layers) and head_i8 (output.weight)
    std::map<std::string, bool> i8;
    {
      const Sec& s = need_sec("dense_i8");
      for (auto& [n, v] : meta["dense_i8"]["tensors"].o) {
        if (n.rfind("mtp.", 0) == 0) continue;  // the MTP drafter: not read here
        const int64_t K = v["in"].i64(), N = v["out"].i64();
        if (v.has("scales_zero") && v["scales_zero"].i64() != 0) bad(n + ": scales_zero");
        RowQ r{in_sec(s, v["offset"].u64(), (uint64_t)N * K, n), in_sec(s, v["scales_offset"].u64(), (uint64_t)N * 4, n)};
        add(n, basalt::kI8Row, {N, K}, r.codes, (uint64_t)N * K);
        rowq[n] = r;
        i8[n] = true;
      }
      const Sec& hs = need_sec("head_i8");
      const json::Value& hv = meta["head_i8"];
      const int64_t K = hv["in"].i64(), N = hv["out"].i64();
      RowQ r{in_sec(hs, 0, (uint64_t)N * K, "head_i8"), in_sec(hs, hv["scales_offset"].u64(), (uint64_t)N * 4, "head_i8")};
      add("output.weight", basalt::kI8Row, {N, K}, r.codes, (uint64_t)N * K);
      rowq["output.weight"] = r;
    }
    // ---- FP8 rows: the hyper-connections' down / up matrices
    {
      const Sec& s = need_sec("hc_fp8");
      for (auto& [n, v] : meta["hc_fp8"]["tensors"].o) {
        if (n.rfind("mtp.", 0) == 0) continue;
        const int64_t R = v["rows"].i64(), C = v["cols"].i64();
        RowQ r{in_sec(s, v["codes"].u64(), (uint64_t)R * C, n), in_sec(s, v["scales"].u64(), (uint64_t)R * 2, n)};
        add(n, basalt::kF8Row, {R, C}, r.codes, (uint64_t)R * C);
        rowq[n] = r;
      }
    }
    // ---- the small tensors (dense.index v3)
    {
      const Sec& s = need_sec("dense");
      std::istringstream in(sec_text("dense.index"));
      std::string line;
      std::getline(in, line);
      if (line.rfind("# dense index v3", 0) != 0) bad("dense.index is not v3");
      while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream ls(line);
        std::string n;
        int64_t c[18] = {0};
        ls >> n;
        for (int i = 0; i < 18 && ls; i++) ls >> c[i];
        const int kind = (int)c[1];
        if (kind == 0 || i8.count(n)) continue;  // served from another section (or the int8 copy Basalt computes with)
        const int64_t ne0 = c[6], ne1 = c[7];
        uint32_t ty;
        switch (kind) {
          case 2: case 3: ty = gguf::F32; break;  // 3: stored F32 (Basalt narrows to F16 at load; read here as stored)
          case 4: ty = gguf::BF16; break;
          case 5: ty = gguf::F16; break;
          default: bad(n + ": dense kind " + std::to_string(kind));
        }
        const std::vector<int64_t> shape = ne1 ? std::vector<int64_t>{ne1, ne0} : std::vector<int64_t>{ne0};
        uint64_t el = (uint64_t)ne0 * (uint64_t)(ne1 ? ne1 : 1);
        const uint64_t nb = el * gguf::type_info(ty).bytes;
        if ((uint64_t)c[3] != nb) bad(n + ": dense bytes " + std::to_string(c[3]) + " != " + std::to_string(nb));
        add(n, ty, shape, in_sec(s, (uint64_t)c[2], nb, n), nb);
      }
    }
    // ---- routed experts (experts.layout v6)
    {
      const Sec& s = need_sec("experts");
      std::istringstream in(sec_text("experts.layout"));
      std::string line;
      std::getline(in, line);
      if (line.rfind("# experts v6", 0) != 0) bad("experts.layout is not v6");
      const size_t rbH = (size_t)H / 64 * 36, rbF = (size_t)FF / 64 * 36, want = 2 * (size_t)FF * rbH + (size_t)H * rbF + 16;
      while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream ls(line);
        int64_t l, gt, dt, off, blob;
        if (!(ls >> l >> gt >> dt >> off >> blob)) bad("experts.layout line: " + line);
        if (gt != gguf::NVFP4 || dt != gguf::NVFP4) bad("layer " + std::to_string(l) + ": experts are not NVFP4");
        if ((size_t)blob != want) bad("layer " + std::to_string(l) + ": blob of " + std::to_string(blob) + " bytes, NVFP4 wants " + std::to_string(want));
        if (l < 0 || l > 4096 || layers.count((int)l)) bad("experts.layout layer " + std::to_string(l));
        layers[(int)l] = {in_sec(s, (uint64_t)off, (uint64_t)blob * E, "experts layer " + std::to_string(l)), (size_t)blob};
        const char* role[3] = {"gate", "up", "down"};
        for (int r = 0; r < 3; r++) {
          const std::string n = "blk." + std::to_string(l) + ".ffn_" + role[r] + "_exps.weight";
          const int64_t N = r < 2 ? FF : H, K = r < 2 ? H : FF;
          add(n, nvfp4::kType, {E, N, K}, layers[(int)l].off, (uint64_t)E * N * nvfp4::row_bytes(K));
          expert_role[n] = {(int)l, r};
        }
      }
    }
    // ---- the n-gram table: read per step from the mapped pack
    if (t.count("per_layer_token_embd.weight")) {
      if (gtype.at("per_layer_token_embd.weight") != gguf::IQ4_NL) bad("per_layer_token_embd is not IQ4_NL");
      const TensorInfo& pe = t.at("per_layer_token_embd.weight");
      ple_rows = pe.shape[0], ple_W = pe.shape[1], ple_off = raw_off.at("per_layer_token_embd.weight");
    }
  }

  // fp32 values of rows [r0, r0 + nr): the reader-only types here, everything else as GgufSource reads it
  std::vector<float> dequant_rows(const std::string& name, int64_t r0 = 0, int64_t nr = -1) const override {
    const uint32_t ty = gtype.at(name);
    if (ty != basalt::kI8Row && ty != basalt::kF8Row) {
      if (ty == nvfp4::kType) bad(name + ": an NVFP4 expert stack is read natively only");
      return GgufSource::dequant_rows(name, r0, nr);
    }
    const TensorInfo& ti = t.at(name);
    const int64_t N = ti.shape[0], K = ti.shape[1];
    if (nr < 0) nr = N - r0;
    if (r0 < 0 || nr < 0 || r0 + nr > N) bad(name + ": row range");
    std::vector<int8_t> c;
    std::vector<float> sc;
    read_rowq(name, r0, nr, c, sc);
    std::vector<float> out((size_t)nr * K);
    for (int64_t r = 0; r < nr; r++)
      for (int64_t k = 0; k < K; k++) {
        const size_t i = (size_t)r * K + k;
        out[i] = ty == basalt::kI8Row ? (float)c[i] * sc[r] : (float)nvfp4::e4m3((uint8_t)c[i]) * sc[r];  // exact in fp32
      }
    return out;
  }
  // codes and fp32 row scales of rows [r0, r0 + nr) of a kI8Row / kF8Row tensor
  void read_rowq(const std::string& name, int64_t r0, int64_t nr, std::vector<int8_t>& c, std::vector<float>& sc) const {
    const TensorInfo& ti = t.at(name);
    const RowQ& q = rowq.at(name);
    const int64_t K = ti.shape[1];
    c.resize((size_t)nr * K);
    sc.resize((size_t)nr);
    if (!SafetensorsSource::pread_all(fd, c.data(), c.size(), q.codes + (uint64_t)r0 * K)) bad(name + ": short read");
    if (gtype.at(name) == basalt::kI8Row) {
      if (!SafetensorsSource::pread_all(fd, sc.data(), (size_t)nr * 4, q.scales + (uint64_t)r0 * 4)) bad(name + ": short read");
    } else {
      std::vector<uint16_t> b((size_t)nr);
      if (!SafetensorsSource::pread_all(fd, b.data(), b.size() * 2, q.scales + (uint64_t)r0 * 2)) bad(name + ": short read");
      for (int64_t r = 0; r < nr; r++) sc[r] = bf16_f(b[r]);
    }
    for (int64_t r = 0; r < nr; r++)
      if (!std::isfinite(sc[r])) bad(name + ": a row scale that is not finite");
  }
  size_t row_bytes(const std::string& name) const override {
    if (gtype.at(name) == nvfp4::kType) return nvfp4::row_bytes(t.at(name).shape.back());
    return GgufSource::row_bytes(name);
  }
  // A native expert stack's rows [r0, r0 + nr) of [E * N] as type-100 rows. The layer's blobs are read once (the last
  // layer is kept: gate, up and down are read one after another).
  mutable std::mutex lmu;
  mutable int cached_layer = -1;
  mutable std::vector<uint8_t> lbuf;
  void read_raw_rows(const std::string& name, int64_t r0, int64_t nr, void* dst, size_t cap) const override {
    if (gtype.at(name) != nvfp4::kType) return GgufSource::read_raw_rows(name, r0, nr, dst, cap);
    read_nv_rows(name, r0, nr, dst, cap, true, nullptr);
  }
  // The same rows as type-100 rows (hdr) or type-101 rows (no header; s2e[e] = expert e's weight_scale_2 of this
  // stack, all E experts, when s2e is given).
  void read_nv_rows(const std::string& name, int64_t r0, int64_t nr, void* dst, size_t cap, bool hdr, float* s2e) const {
    if (gtype.at(name) != nvfp4::kType) bad(name + ": not an NVFP4 expert stack");
    const int l = expert_role.at(name).first, role = expert_role.at(name).second;
    const Layer& L = layers.at(l);
    const int64_t N = role < 2 ? FF : H, K = role < 2 ? H : FF;
    const size_t orb = nvfp4::row_bytes(K, hdr), brb = (size_t)K / 64 * 36, rbH = (size_t)H / 64 * 36;
    if (r0 < 0 || nr < 0 || r0 + nr > (int64_t)E * N) bad(name + ": raw row range");
    if ((size_t)nr > cap / orb) bad(name + ": raw rows larger than the destination");
    std::lock_guard<std::mutex> g(lmu);
    if (cached_layer != l) {
      lbuf.resize(L.blob * E);
      if (!SafetensorsSource::pread_all(fd, lbuf.data(), lbuf.size(), L.off)) bad(name + ": short read");
      cached_layer = l;
    }
    const size_t role_off = role == 0 ? 0 : role == 1 ? (size_t)FF * rbH : 2 * (size_t)FF * rbH;
    const size_t tail = 2 * (size_t)FF * rbH + (size_t)H * ((size_t)FF / 64 * 36);
    const uint8_t* base = lbuf.data();
    uint8_t* out = (uint8_t*)dst;
    const size_t blob = L.blob;
    dispatch_apply((size_t)nr, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t i) {
      const int64_t rr = r0 + (int64_t)i, e = rr / N, j = rr % N;
      const uint8_t* b = base + (size_t)e * blob;
      float s2;
      memcpy(&s2, b + tail + 4 * role, 4);
      repack_row(b + role_off + (size_t)j * brb, K, s2, out + i * orb, hdr);
    });
    // every s2 must be finite and positive (Basalt's own check)
    for (int e = 0; e < E; e++) {
      float s2;
      memcpy(&s2, base + (size_t)e * blob + tail + 4 * role, 4);
      if (!(std::isfinite(s2) && s2 > 0)) bad(name + ": an expert scale that is not finite and positive");
      if (s2e) s2e[e] = s2;
    }
  }
  // One row of ggml NVFP4 blocks (K / 64 x 36 B) -> a type-100 row: header {s2}, then per 256 values the ModelOpt-order
  // codes (value v: byte v / 2, low nibble for even v) and the 16 UE4M3 scales in order. Bytes move; nothing is rounded.
  // hdr false: a type-101 row (the same blocks, no header).
  static void repack_row(const uint8_t* src, int64_t K, float s2, uint8_t* out, bool hdr = true) {
    if (hdr) {
      memset(out, 0, nvfp4::kHeader);
      memcpy(out, &s2, 4);
    }
    for (int64_t b64 = 0; b64 < K / 64; b64++) {
      const uint8_t* blk = src + b64 * 36;
      const int64_t v0 = b64 * 64, ob = v0 / nvfp4::kBlock, vin = v0 % nvfp4::kBlock;
      uint8_t* o = out + (hdr ? nvfp4::kHeader : 0) + ob * nvfp4::kBlockBytes;
      for (int s = 0; s < 4; s++) o[nvfp4::kBlock / 2 + (vin + 16 * s) / 16] = blk[s];
      for (int s = 0; s < 4; s++)
        for (int tt = 0; tt < 16; tt++) {
          const uint8_t q = blk[4 + 8 * s + (tt & 7)];
          const int code = tt < 8 ? (q & 15) : (q >> 4);
          const int64_t v = vin + 16 * s + tt;
          uint8_t& d = o[v / 2];
          d = (v & 1) ? (uint8_t)((d & 0x0F) | (code << 4)) : (uint8_t)((d & 0xF0) | code);
        }
    }
  }
  std::string kind() const override { return "basalt"; }
};

}  // namespace formats

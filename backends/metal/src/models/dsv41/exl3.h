// EXL3 (exllamav3 trellis, mul1) DeepSeek-V4.1 checkpoints on Metal (lane ds-256, 15 Dec 2026): the Mia-AiLab 1214
// pack the DGX Spark serves. Format and arithmetic: backends/cuda/engine/src/ds_exl3.h (the reference, with its host
// decoder ported below for the tests). Kernels: kernels/model/ds_exl3.metal.
//
// What runs how:
//   routed experts (184 GiB): stay EXL3; X3Experts + x3_had_in / x3_mm_<hb> / x3_had_out over a tile list
//   dense EXL3 linears (attention, shared experts, indexer wq_b, head, wo_a slices): folded at load to bf16
//     W_eff = diag(suh) H Wq H diag(svh) (out x in), then the engine's bf16 paths
//   F16 linears / router: converted at load (F16 -> BF16 is exact for the packs' values, which were BF16 / FP8 in the
//     release; the router bias F16 -> F32)
// Names: the packs use the release's spelling (layers.N..., embed, norm, head); ds_exl3_names maps them onto the MLX
// spelling the model loads (language_model.*). Engram tables are not in the packs: DS_ENGRAM_FP8 (the release's).
#pragma once
#include <cmath>
#include <cstring>
#include <string>
#include <vector>
#include "../../backend/metal/gpu.h"
#include "../../core/config.h"
#include "../../core/json.h"
#include "../../formats/names.h"
#include "../../weights.h"

// The checkpoint is an EXL3 pack (config.json quantization_config.quant_method == "exl3").
inline bool ds_is_exl3(const std::string& dir) {
  try {
    json::Value c = json::parse(Checkpoint::slurp(dir + "/config.json"));
    return c.has("quantization_config") && c["quantization_config"].has("quant_method") &&
           c["quantization_config"]["quant_method"].s == "exl3";
  } catch (...) {
    return false;
  }
}
inline formats::NameMap ds_exl3_names() {
  formats::NameMap m;
  m.name = "ds-exl3";
  m.prefix = {{"layers.", "language_model.layers."}, {"embed.", "language_model.embed."},
              {"norm.", "language_model.norm."}, {"head.", "language_model.head."}};
  m.drop = {"mtp."};  // DSpark: the Mac engine has no DeepSeek drafter
  return m;
}
// The name map a DeepSeek checkpoint folder needs (identity for MLX folders).
inline formats::NameMap ds_names(const std::string& dir) { return ds_is_exl3(dir) ? ds_exl3_names() : formats::NameMap::mlx(); }

// ---------------------------------------------------------------------------------------------- host reference
inline double x3_h2f(uint16_t h) {
  const int s = h >> 15, e = (h >> 10) & 31, m = h & 1023;
  const double v = e == 0 ? std::ldexp((double)m, -24) : e == 31 ? (m ? NAN : INFINITY) : std::ldexp(1024.0 + m, e - 25);
  return s ? -v : v;
}
inline uint16_t x3_f2h(double v) {  // round to nearest even fp16 (finite inputs)
  _Float16 h = (_Float16)v;
  uint16_t b;
  memcpy(&b, &h, 2);
  return b;
}
// exllamav3's decode of one 16x16 tile (hb = half-bits per weight), as x3_host_decode_tile in ds_exl3.cu.
// out[row * 16 + col] fp16 bits, row = k within the tile, col = n.
inline bool x3_host_decode_tile(const uint32_t* tile, int hb, uint16_t out[256]) {
  const int ring = 128 * hb;
  std::vector<int> ends(256);
  for (int p = 0, s = 0; p < 256; p++) ends[p] = s += (hb & 1) ? hb / 2 + ((0xAAAA >> (p & 15)) & 1) : hb / 2;
  if (ends[255] != ring) return false;
  auto bit = [&](int i) -> uint32_t { return (tile[i / 32] >> (31 - (i % 32))) & 1u; };
  const double scale = x3_h2f(0x1eee), bias = x3_h2f(0xc931);
  for (int p = 0; p < 256; p++) {
    const int start = (ends[p] - 16 + ring) % ring;
    uint32_t s = 0;
    for (int b = 0; b < 16; b++) s = (s << 1) | bit((start + b) % ring);
    const uint32_t x = s * 0x83DCD12Du;
    const double h = 1024 + (x & 255) + ((x >> 8) & 255) + ((x >> 16) & 255) + ((x >> 24) & 255);
    const int lane = p / 8, j = p % 8;
    const int row = 2 * (lane % 4) + (j & 1) + 8 * ((j >> 1) & 1), col = lane / 4 + 8 * (j >> 2);
    out[row * 16 + col] = x3_f2h(h * scale + bias);
  }
  return true;
}

// ---------------------------------------------------------------------------------------------- loading
struct X3Experts {
  BufRef tr, suh, svh;  // tiles [E][K/16][N/16][4 hb] u32; suh [E][K] f16; svh [E][N] f16
  int E = 0, K = 0, N = 0, hb = 0;
  size_t estride = 0;  // u32 words per expert
  explicit operator bool() const { return E > 0; }
};
// Shape of one EXL3 linear (prefix.trellis I16 [K/16, N/16, 8 hb]); false if it is not one.
inline bool x3_shape(const Checkpoint& ck, const std::string& p, int& K, int& N, int& hb) {
  if (!ck.has(p + ".trellis")) return false;
  const TensorInfo& t = ck.info(p + ".trellis");
  if (t.dtype != "I16" || t.shape.size() != 3 || t.shape[2] % 8) ck.reject(p + ".trellis", "expected I16 [K/16, N/16, 8 hb]");
  if (!ck.has(p + ".mul1")) ck.reject(p + ".trellis", "only the mul1 codebook is supported");
  K = (int)t.shape[0] * 16; N = (int)t.shape[1] * 16; hb = (int)t.shape[2] / 8;
  if (hb != 4 && hb != 5 && hb != 6 && hb != 8 && hb != 10 && hb != 12 && hb != 16) ck.reject(p + ".trellis", "unsupported rate " + std::to_string(hb) + " half-bits");
  if (K % 128 || N % 128) ck.reject(p + ".trellis", "K and N must be multiples of 128");
  return true;
}
// Layer prefix "...ffn.experts", projection "w1": the E experts' tensors stacked.
inline X3Experts load_x3_experts(Gpu& g, const Checkpoint& ck, const std::string& pre, const std::string& proj, int E) {
  X3Experts x;
  int K, N, hb;
  if (!x3_shape(ck, pre + ".0." + proj, K, N, hb)) return x;
  x.E = E; x.K = K; x.N = N; x.hb = hb;
  x.estride = (size_t)(K / 16) * (N / 16) * 4 * hb;
  x.tr = g.alloc(x.estride * 4 * E); x.suh = g.alloc((size_t)E * K * 2); x.svh = g.alloc((size_t)E * N * 2);
  for (int e = 0; e < E; e++) {
    const std::string p = pre + "." + std::to_string(e) + "." + proj;
    int k2, n2, h2;
    if (!x3_shape(ck, p, k2, n2, h2) || k2 != K || n2 != N || h2 != hb) ck.reject(p + ".trellis", "differs from expert 0 of its layer");
    ck.read_into(ck.info(p + ".trellis"), x.tr.ptr<char>() + x.estride * 4 * e, x.estride * 4);
    const TensorInfo &su = ck.info(p + ".suh"), &sv = ck.info(p + ".svh");
    if (su.dtype != "F16" || sv.dtype != "F16" || su.nbytes != (size_t)K * 2 || sv.nbytes != (size_t)N * 2) ck.reject(p + ".suh", "expected F16 [K] / [N]");
    ck.read_into(su, x.suh.ptr<char>() + (size_t)e * K * 2, (size_t)K * 2);
    ck.read_into(sv, x.svh.ptr<char>() + (size_t)e * N * 2, (size_t)N * 2);
  }
  return x;
}
// One EXL3 linear by its full prefix, as an X3Experts of E = 1 (tests; the expert kernels on a dense linear).
inline X3Experts load_x3_linear(Gpu& g, const Checkpoint& ck, const std::string& p) {
  X3Experts x;
  int K, N, hb;
  if (!x3_shape(ck, p, K, N, hb)) return x;
  x.E = 1; x.K = K; x.N = N; x.hb = hb;
  x.estride = (size_t)(K / 16) * (N / 16) * 4 * hb;
  x.tr = g.alloc(x.estride * 4); x.suh = g.alloc((size_t)K * 2); x.svh = g.alloc((size_t)N * 2);
  ck.read_into(ck.info(p + ".trellis"), x.tr.ptr<char>(), x.estride * 4);
  ck.read_into(ck.info(p + ".suh"), x.suh.ptr<char>(), (size_t)K * 2);
  ck.read_into(ck.info(p + ".svh"), x.svh.ptr<char>(), (size_t)N * 2);
  return x;
}
// One dense EXL3 linear folded to bf16 W_eff [N][K] (out x in) into dst (N * K * 2 bytes), on the GPU.
inline void x3_fold_into(Gpu& g, const Checkpoint& ck, const std::string& p, const BufRef& dst, int& K, int& N) {
  int hb;
  if (!x3_shape(ck, p, K, N, hb)) ck.reject(p + ".trellis", "not an EXL3 linear");
  const TensorInfo& t = ck.info(p + ".trellis");
  BufRef tr = g.alloc(t.nbytes), su = g.alloc((size_t)K * 2), sv = g.alloc((size_t)N * 2), W = g.alloc((size_t)K * N * 4);
  ck.read_into(t, tr.ptr<char>(), t.nbytes);
  const TensorInfo &tsu = ck.info(p + ".suh"), &tsv = ck.info(p + ".svh");
  if (tsu.dtype != "F16" || tsv.dtype != "F16") ck.reject(p + ".suh", "expected F16");
  ck.read_into(tsu, su.ptr<char>(), (size_t)K * 2);
  ck.read_into(tsv, sv.ptr<char>(), (size_t)N * 2);
  struct { int K, N; } a{K, N};
  id<MTLCommandBuffer> cb = [g.queue commandBuffer];
  {
    Enc e(g, cb);
    char name[32];
    snprintf(name, sizeof name, "x3_recon_f32_%d", hb);
    const size_t th = (size_t)(K / 16) * (N / 16) * 32;
    e.k(name).buf(0, tr).buf(1, W).args(2, a);
    e.threads(MTLSizeMake(th, 1, 1), MTLSizeMake(256, 1, 1));
    e.k("x3_fold_k").buf(0, W).buf(1, su).args(2, a);
    e.groups(MTLSizeMake(N, K / 128, 1), MTLSizeMake(32, 1, 1));
    e.k("x3_fold_n").buf(0, W).buf(1, sv).buf(2, dst).args(3, a);
    e.groups(MTLSizeMake(N / 128, K, 1), MTLSizeMake(32, 1, 1));
    e.end();
  }
  [cb commit];
  [cb waitUntilCompleted];
  if (cb.error) { fprintf(stderr, "x3 fold %s: %s\n", p.c_str(), cb.error.localizedDescription.UTF8String); exit(1); }
}
inline BufRef x3_fold(Gpu& g, const Checkpoint& ck, const std::string& p, int& K, int& N) {
  int hb;
  if (!x3_shape(ck, p, K, N, hb)) ck.reject(p + ".trellis", "not an EXL3 linear");
  BufRef out = g.alloc((size_t)K * N * 2);
  x3_fold_into(g, ck, p, out, K, N);
  return out;
}
// An F16 tensor as BF16 (to = "BF16") or F32 ("F32"), converted on the host.
inline BufRef x3_load_f16_as(Gpu& g, const Checkpoint& ck, const std::string& name, const char* to) {
  const TensorInfo& t = ck.info(name);
  if (t.dtype != "F16") ck.reject(name, "expected F16");
  const size_t n = t.nbytes / 2;
  std::vector<uint16_t> h(n);
  ck.read_into(t, h.data(), t.nbytes);
  const bool f32 = std::string(to) == "F32";
  BufRef b = g.alloc(n * (f32 ? 4 : 2));
  for (size_t i = 0; i < n; i++) {
    const float f = (float)x3_h2f(h[i]);
    if (f32) b.ptr<float>()[i] = f;
    else {
      uint32_t u; memcpy(&u, &f, 4);
      u += 0x7fffu + ((u >> 16) & 1u);  // round to nearest even (F16 values of BF16 / FP8 origin are exact anyway)
      b.ptr<uint16_t>()[i] = (uint16_t)(u >> 16);
    }
  }
  return b;
}
// A tensor the MLX checkpoints store as BF16 (F32 for `f32`), whatever the pack stored.
inline BufRef ds_load_as(Gpu& g, const Checkpoint& ck, const std::string& name, bool f32 = false) {
  const TensorInfo& t = ck.info(name);
  if (t.dtype == "F16") return x3_load_f16_as(g, ck, name, f32 ? "F32" : "BF16");
  return ck.load(g, name);
}

// ---------------------------------------------------------------------------------------------- encoding
// Scratch for one MoE block's routed experts (sized by the model at load).
struct X3Scratch {
  BufRef xa, xb, part, tiles, tcount;
  BufRef part2;  // DS_X3_GLU: the up expert's fp32 partials beside the gate's (part)
  int max_tiles = 0;
  size_t part_floats = 0;  // the part buffer's size: K-split partials need ksplit x rows x N
  int ksplit_max = 8;
  bool nax = false;  // prefill tiles on matmul2d (x3_mm64n) instead of 8x8 simdgroup matrices (x3_mm64)
};
// out[tile rows] = (x[rowmap[row]] @ W_e) for every tile (row0, e, rows); x bf16 rows of stride ldx.
// bm: the tile list's most rows a tile (8: x3_mm, decoded per 8 rows; 64: x3_mm64, simdgroup matrices).
// stages (DS_X3_GLU): 1 = x3_had_in, 2 = the trellis GEMM (into part, s.part when null), 4 = x3_had_out.
inline void x3_run(Enc& e, const X3Scratch& s, const X3Experts& W, const BufRef& x, int ldx, const BufRef& rowmap,
                   const BufRef& xh, const BufRef& out, int ldo, int max_tiles, int bm = 8, int rows = 0,
                   int stages = 7, const BufRef* part = nullptr) {
  if (rows <= 0) rows = max_tiles * bm;  // rows the tiles cover (row0 + n <= rows)
  const BufRef& pt = part ? *part : s.part;
  struct { int K, ldx, max_tiles; } ia{W.K, ldx, max_tiles};
  if (stages & 1) {
    e.k("x3_had_in").buf(0, x).buf(1, rowmap).buf(2, W.suh).buf(3, xh).buf(4, s.tiles).buf(5, s.tcount).args(6, ia);
    e.groups(MTLSizeMake(W.K / 128, bm, max_tiles), MTLSizeMake(32, 1, 1));
  }
  char name[24];
  snprintf(name, sizeof name, bm > 64 ? "x3_mm128n_%d" : bm > 8 ? (s.nax ? "x3_mm64n_%d" : "x3_mm64_%d") : "x3_mm_%d", W.hb);
  static const int x3_diag = knob::i(KN::DS_X3_DIAG);  // timing only (pf082m): wrong outputs
  if (x3_diag > 0 && bm > 8 && bm <= 64 && s.nax && (W.hb == 5 || W.hb == 6))
    snprintf(name, sizeof name, "x3_mm64n_%d_d%d", W.hb, x3_diag);
  // DS_X3_BN=128 (pf082m, same matmul2d calls): 128-column strips on NAX prefill tiles (x3_mm64w)
  static const int x3_bn = knob::i(KN::DS_X3_BN);
  const bool wide = x3_bn == 128 && x3_diag == 0 && bm > 8 && bm <= 64 && s.nax;
  if (wide) snprintf(name, sizeof name, "x3_mm64w_%d", W.hb);
  // DS_X3_XDEV=1 (pf082m): xh read by matmul2d from device memory, no threadgroup barriers (x3_mm64d); K % 64 == 0
  static const bool x3_xdev = knob::on(KN::DS_X3_XDEV);
  if (x3_xdev && !wide && x3_diag == 0 && bm > 8 && bm <= 64 && s.nax && W.K % 64 == 0)
    snprintf(name, sizeof name, "x3_mm64d_%d", W.hb);
  // split-K for few tiles (decode): enough threadgroups to fill the GPU; partials of max_tiles rows each
  const int strips = wide ? (W.N / 16 + 7) / 8 : (W.N / 16 + 3) / 4, KT = W.K / 16;
  int ks = 1;
  if (bm <= 8) {
    if (strips * max_tiles < 1024) ks = std::max(1, std::min({s.ksplit_max, KT / 8, (2048 + strips * max_tiles - 1) / (strips * max_tiles)}));
    while (ks > 1 && (size_t)ks * rows * W.N > s.part_floats) ks--;
  }
  const uint64_t pss = (uint64_t)rows * W.N;
  struct { int K, N; uint64_t estride; int ksplit; uint64_t pss; } ma{W.K, W.N, (uint64_t)W.estride, ks, pss};
  if (stages & 2) {
    e.k(name).buf(0, xh).buf(1, W.tr).buf(2, pt).buf(3, s.tiles).buf(4, s.tcount).args(5, ma);
    e.groups(MTLSizeMake(strips, max_tiles, bm > 8 ? 1 : ks), MTLSizeMake(128, 1, 1));
  }
  if (stages & 4) {
    struct { int N, ldo, ksplit; uint64_t pss; } oa{W.N, ldo, bm > 8 ? 1 : ks, pss};
    e.k("x3_had_out").buf(0, pt).buf(1, W.svh).buf(2, out).buf(3, s.tiles).buf(4, s.tcount).args(5, oa);
    e.groups(MTLSizeMake(W.N / 128, bm, max_tiles), MTLSizeMake(32, 1, 1));
  }
}
// DS_X3_GLU (pf082m): gate / up partials (s.part, s.part2; prefill tiles, one K split) -> the down expert's xh.
inline void x3_glu_had(Enc& e, const X3Scratch& s, const X3Experts& Wg, const X3Experts& Wu, const X3Experts& Wd,
                       const BufRef& xh, int max_tiles, int bm, float limit) {
  struct { int I; float limit; } ga{Wg.N, limit};
  e.k("x3_glu_had").buf(0, s.part).buf(1, s.part2).buf(2, Wg.svh).buf(3, Wu.svh).buf(4, Wd.suh).buf(5, xh)
      .buf(6, s.tiles).buf(7, s.tcount).args(8, ga);
  e.groups(MTLSizeMake(Wg.N / 128, bm, max_tiles), MTLSizeMake(32, 1, 1));
}
